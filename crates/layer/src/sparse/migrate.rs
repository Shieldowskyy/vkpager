//! Timeline-semaphore synchronization, scratch-buffered migration executor,
//! and background worker thread.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::{AllocId, Move, PageLoc, PoolId};

use crate::ffi;
use crate::memory::cast_fn;
use crate::safety::Watchdog;
use crate::sparse::arena::{SlabArena, PAGE_SIZE};
use crate::sparse::caps::QueuePlan;
use crate::sparse::resource::{ImageBlock, SparseKind, SparseResource};
use crate::tracker::LayoutTransition;

/// Maximum number of 64 KiB page moves per migration batch (scratch = 4 MiB).
pub const MAX_BATCH_MOVES: usize = 64;
/// Scratch buffer byte size per ring slot (4 MiB).
const SCRATCH_SIZE: u64 = PAGE_SIZE * MAX_BATCH_MOVES as u64;
/// Number of pipelined command-buffer + scratch slots kept in flight.
pub const RING_SLOTS: usize = 4;
/// Per-submit rebalance page-move budget (16 MiB).
pub const REBALANCE_BUDGET: usize = 256;

/// Optional timeline semaphore functions (Vulkan 1.2 core or KHR extension).
#[derive(Clone, Copy)]
pub struct TimelineFns {
    /// `vkGetSemaphoreCounterValue` / `KHR`.
    pub get_counter: vk::PFN_vkGetSemaphoreCounterValue,
    /// `vkWaitSemaphores` / `KHR`.
    pub wait_semaphores: vk::PFN_vkWaitSemaphores,
}

impl TimelineFns {
    /// Resolves timeline semaphore functions through the device link.
    pub fn resolve(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Option<Self> {
        let get = |a: &std::ffi::CStr, b: &std::ffi::CStr| {
            // SAFETY: valid device and NUL-terminated names.
            unsafe {
                let p = gdpa(device, a.as_ptr());
                if p.is_some() {
                    p
                } else {
                    gdpa(device, b.as_ptr())
                }
            }
        };
        // SAFETY: paired with exact function signatures.
        unsafe {
            let get_counter = cast_fn(get(
                c"vkGetSemaphoreCounterValue",
                c"vkGetSemaphoreCounterValueKHR",
            ))?;
            let wait_semaphores = cast_fn(get(c"vkWaitSemaphores", c"vkWaitSemaphoresKHR"))?;
            Some(Self {
                get_counter,
                wait_semaphores,
            })
        }
    }
}

/// Per-resource synchronization state kept under `submit_gate` (Lock 2).
#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceSync {
    /// Latest `app_timeline` serial that used this resource.
    pub last_submitted_serial: u64,
    /// Latest `mig_timeline` serial that bound/migrated this resource.
    pub ready_mig_serial: u64,
}

/// Per-subresource layout and queue-family ownership state for a sparse image.
#[derive(Debug, Clone)]
pub struct ImageLayoutState {
    mip_levels: u32,
    array_layers: u32,
    /// True when the image uses `VK_SHARING_MODE_EXCLUSIVE`.
    pub exclusive: bool,
    /// Queue family currently owning this `EXCLUSIVE` image, if known.
    pub owner_queue_family: Option<u32>,
    /// Flattened `[layer * mip_levels + mip]` raw `VkImageLayout` values.
    subresources: Vec<i32>,
}

impl ImageLayoutState {
    /// Initializes all `(mip, layer)` subresources to `VK_IMAGE_LAYOUT_UNDEFINED` (0).
    #[must_use]
    pub fn new(mip_levels: u32, array_layers: u32, exclusive: bool) -> Self {
        let count = (mip_levels as usize).saturating_mul(array_layers as usize);
        Self {
            mip_levels,
            array_layers,
            exclusive,
            owner_queue_family: None,
            subresources: vec![vk::ImageLayout::UNDEFINED.as_raw(); count],
        }
    }

    /// Applies one `LayoutTransition` to the matching `(mip, layer)` range and
    /// updates `EXCLUSIVE` queue-family ownership.
    pub fn apply_transition(&mut self, tr: &LayoutTransition, submit_queue_family: Option<u32>) {
        if tr.new_layout != vk::ImageLayout::UNDEFINED.as_raw() {
            let max_mips = self.mip_levels;
            let max_layers = self.array_layers;
            let mip_start = tr.base_mip.min(max_mips);
            let mip_end = if tr.level_count == vk::REMAINING_MIP_LEVELS {
                max_mips
            } else {
                mip_start.saturating_add(tr.level_count).min(max_mips)
            };
            let layer_start = tr.base_layer.min(max_layers);
            let layer_end = if tr.layer_count == vk::REMAINING_ARRAY_LAYERS {
                max_layers
            } else {
                layer_start.saturating_add(tr.layer_count).min(max_layers)
            };
            for layer in layer_start..layer_end {
                let base = (layer as usize).saturating_mul(max_mips as usize);
                for mip in mip_start..mip_end {
                    if let Some(slot) = self.subresources.get_mut(base + mip as usize) {
                        *slot = tr.new_layout;
                    }
                }
            }
        }
        if self.exclusive {
            if tr.dst_queue_family != vk::QUEUE_FAMILY_IGNORED {
                self.owner_queue_family = Some(tr.dst_queue_family);
            } else if self.owner_queue_family.is_none() {
                self.owner_queue_family = submit_queue_family;
            }
        }
    }

    /// Queries the current raw `VkImageLayout` of `(mip, layer)`.
    #[must_use]
    pub fn layout_of(&self, mip: u32, layer: u32) -> i32 {
        if mip >= self.mip_levels || layer >= self.array_layers {
            return vk::ImageLayout::UNDEFINED.as_raw();
        }
        let idx = (layer as usize)
            .saturating_mul(self.mip_levels as usize)
            .saturating_add(mip as usize);
        self.subresources
            .get(idx)
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED.as_raw())
    }

    /// Whether any subresource has initialized data (`layout != UNDEFINED && != PREINITIALIZED`).
    #[must_use]
    pub fn has_copyable_subresources(&self) -> bool {
        self.subresources.iter().any(|&l| is_copyable_layout(l))
    }

    /// Whether the migrator on `transfer_family` may legally run layout barriers
    /// and copies on this image without violating `EXCLUSIVE` queue-family ownership.
    #[must_use]
    pub fn is_migratable_on(&self, transfer_family: u32) -> bool {
        if !self.exclusive || !self.has_copyable_subresources() {
            return true;
        }
        self.owner_queue_family
            .map_or(true, |fam| fam == transfer_family)
    }
}

/// Lock 2 state: serializes `vkQueueSubmit`, `vkQueueBindSparse`, and
/// `vkDeviceWaitIdle`. Never acquire Lock 1 (`engine`) while holding this lock.
pub struct SubmitGate {
    /// Next `app_timeline` serial to signal (incremented on each submit).
    pub app_serial: u64,
    /// Next `mig_timeline` serial to signal (incremented on each GPU migration op).
    pub mig_serial: u64,
    /// Raw buffer handle -> `AllocId` (populated once bound).
    pub buffer_to_alloc: HashMap<u64, AllocId>,
    /// Raw image handle -> `AllocId` (populated once bound).
    pub image_to_alloc: HashMap<u64, AllocId>,
    /// `AllocId` -> synchronization serials.
    pub sync: HashMap<AllocId, ResourceSync>,
    /// Raw sparse `VkImage` handle -> per-subresource layout & QFOT state.
    pub image_states: HashMap<u64, ImageLayoutState>,
    /// Raw application `VkQueue` handle -> queue family index.
    pub queue_families: HashMap<u64, u32>,
    /// Whether `vkGetDescriptorEXT` has been observed on this device.
    pub observed_get_descriptor: bool,
    /// Sparse `AllocId`s whose views have been written via `vkGetDescriptorEXT`.
    pub desc_exposed_allocs: HashSet<AllocId>,
    /// Unbound sparse `VkImage` handles already referenced by `vkGetDescriptorEXT`.
    pub pending_desc_images: HashSet<u64>,
    /// Newly written descriptor-buffer `AllocId`s to touch on the next submit.
    pub pending_desc_touches: Vec<AllocId>,
    /// Last application `VkQueue` raw handle that signaled `app_timeline`.
    pub last_app_queue: Option<u64>,
}

impl SubmitGate {
    /// Creates an empty submit gate.
    #[must_use]
    pub fn new() -> Self {
        Self {
            app_serial: 0,
            mig_serial: 0,
            buffer_to_alloc: HashMap::new(),
            image_to_alloc: HashMap::new(),
            sync: HashMap::new(),
            image_states: HashMap::new(),
            queue_families: HashMap::new(),
            observed_get_descriptor: false,
            desc_exposed_allocs: HashSet::new(),
            pending_desc_images: HashSet::new(),
            pending_desc_touches: Vec::new(),
            last_app_queue: None,
        }
    }

    /// Registers a newly created sparse image for per-subresource layout tracking.
    pub fn register_image(
        &mut self,
        raw_image: u64,
        mip_levels: u32,
        array_layers: u32,
        exclusive: bool,
    ) {
        self.image_states.insert(
            raw_image,
            ImageLayoutState::new(mip_levels, array_layers, exclusive),
        );
    }

    /// Queries the latest known layout of `(raw_image, mip, layer)`.
    #[must_use]
    pub fn subresource_layout(&self, raw_image: u64, mip: u32, layer: u32) -> i32 {
        self.image_states
            .get(&raw_image)
            .map_or(vk::ImageLayout::UNDEFINED.as_raw(), |s| {
                s.layout_of(mip, layer)
            })
    }

    /// Whether `raw_image` may be migrated on `transfer_family` without violating QFOT.
    #[must_use]
    pub fn is_image_migratable(&self, raw_image: u64, transfer_family: u32) -> bool {
        self.image_states
            .get(&raw_image)
            .map_or(true, |s| s.is_migratable_on(transfer_family))
    }

    /// Computes the maximum `(app_serial, mig_serial)` across `allocs`.
    #[must_use]
    pub fn wait_serials(&self, allocs: &[AllocId]) -> (u64, u64) {
        let mut wa = 0u64;
        let mut wm = 0u64;
        for a in allocs {
            if let Some(s) = self.sync.get(a) {
                wa = wa.max(s.last_submitted_serial);
                wm = wm.max(s.ready_mig_serial);
            }
        }
        (wa, wm)
    }
}

/// Messages sent to the background migration worker.
pub enum WorkerMsg {
    /// Application submit finished queuing work on `app_timeline = serial`.
    Submit {
        /// Serial signaled on `app_timeline`.
        serial: u64,
        /// Sparse allocations referenced by the submit.
        touched: Vec<AllocId>,
    },
    /// Terminate the worker cleanly before device teardown.
    Shutdown,
}

struct BatchSlot {
    cmd_pre: vk::CommandBuffer,
    cmd_post: vk::CommandBuffer,
    scratch_mem: vk::DeviceMemory,
    scratch_buf: vk::Buffer,
    in_flight_mig: AtomicU64,
}

/// GPU objects owned by the migrator for executing pipelined page moves and binds.
pub struct Migrator {
    pub device: vk::Device,
    pub fp: ash::DeviceFnV1_0,
    pub tl: TimelineFns,
    pub transfer_family: u32,
    pub transfer_queue: vk::Queue,
    pub sparse_queue: vk::Queue,
    pub app_timeline: vk::Semaphore,
    pub mig_timeline: vk::Semaphore,
    cmd_pool: vk::CommandPool,
    slots: Vec<BatchSlot>,
    next_slot: AtomicUsize,
    pub migrated_bytes: AtomicU64,
    pub batches: AtomicU64,
    /// Bytes of `DEVICE_LOCAL` VRAM consumed by the migrator's scratch ring.
    pub vram_scratch_bytes: u64,
}

// SAFETY: Vulkan device, queues, semaphores, command pool, and buffers are
// synchronized exclusively through `gpu_serial` + `engine` + `submit_gate` mutexes.
unsafe impl Send for Migrator {}
// SAFETY: all mutable GPU operations require holding the mutexes.
unsafe impl Sync for Migrator {}

impl Migrator {
    /// Creates timeline semaphores, private command pool/buffers, and pipelined scratch slots.
    /// Prefers `preferred_scratch_type` (e.g. `DEVICE_LOCAL` VRAM to avoid PCIe round-trips
    /// on image migration and VRAM compaction), falling back per slot to `fallback_scratch_type`.
    ///
    /// # Safety
    /// `device`, `fp`, and `queues` must match the created device.
    pub unsafe fn new(
        device: vk::Device,
        fp: ash::DeviceFnV1_0,
        tl: TimelineFns,
        queues: &QueuePlan,
        preferred_scratch_type: u32,
        fallback_scratch_type: Option<u32>,
        prefer_is_vram: bool,
    ) -> Result<Self, vk::Result> {
        let mut transfer_queue = vk::Queue::null();
        let mut sparse_queue = vk::Queue::null();
        // SAFETY: private queues were reserved in `create_augmented_device`.
        unsafe {
            (fp.get_device_queue)(
                device,
                queues.transfer.0,
                queues.transfer.1,
                &mut transfer_queue,
            );
            ffi::init_child_dispatch(device, vk::Handle::as_raw(transfer_queue) as usize);
            if queues.shared_queue {
                sparse_queue = transfer_queue;
            } else {
                (fp.get_device_queue)(device, queues.sparse.0, queues.sparse.1, &mut sparse_queue);
                ffi::init_child_dispatch(device, vk::Handle::as_raw(sparse_queue) as usize);
            }
        }

        let app_timeline = unsafe { create_timeline_semaphore(device, &fp)? };
        let mig_timeline = match unsafe { create_timeline_semaphore(device, &fp) } {
            Ok(s) => s,
            Err(e) => {
                unsafe { (fp.destroy_semaphore)(device, app_timeline, std::ptr::null()) };
                return Err(e);
            }
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queues.transfer.0);
        let mut cmd_pool = vk::CommandPool::null();
        let res = unsafe {
            (fp.create_command_pool)(device, &pool_info, std::ptr::null(), &mut cmd_pool)
        };
        if res != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_semaphore)(device, mig_timeline, std::ptr::null());
                (fp.destroy_semaphore)(device, app_timeline, std::ptr::null());
            }
            return Err(res);
        }

        let cmd_count = u32::try_from(RING_SLOTS * 2).unwrap_or(2);
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(cmd_count);
        let mut cmds = vec![vk::CommandBuffer::null(); RING_SLOTS * 2];
        let res = unsafe { (fp.allocate_command_buffers)(device, &alloc_info, cmds.as_mut_ptr()) };
        if res != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_command_pool)(device, cmd_pool, std::ptr::null());
                (fp.destroy_semaphore)(device, mig_timeline, std::ptr::null());
                (fp.destroy_semaphore)(device, app_timeline, std::ptr::null());
            }
            return Err(res);
        }
        for &cmd in &cmds {
            // SAFETY: valid device and freshly allocated command buffer.
            unsafe { ffi::init_child_dispatch(device, vk::Handle::as_raw(cmd) as usize) };
        }

        let mut slots = Vec::with_capacity(RING_SLOTS);
        let mut vram_scratch_bytes = 0u64;
        for i in 0..RING_SLOTS {
            match unsafe {
                create_scratch(
                    device,
                    &fp,
                    preferred_scratch_type,
                    fallback_scratch_type,
                    prefer_is_vram,
                )
            } {
                Ok((scratch_mem, scratch_buf, alloc_bytes, in_vram)) => {
                    if in_vram {
                        vram_scratch_bytes = vram_scratch_bytes.saturating_add(alloc_bytes);
                    }
                    slots.push(BatchSlot {
                        cmd_pre: cmds[i * 2],
                        cmd_post: cmds[i * 2 + 1],
                        scratch_mem,
                        scratch_buf,
                        in_flight_mig: AtomicU64::new(0),
                    });
                }
                Err(e) => {
                    for s in slots {
                        // SAFETY: cleaning up partially constructed ring slots.
                        unsafe {
                            (fp.destroy_buffer)(device, s.scratch_buf, std::ptr::null());
                            (fp.free_memory)(device, s.scratch_mem, std::ptr::null());
                        }
                    }
                    unsafe {
                        (fp.destroy_command_pool)(device, cmd_pool, std::ptr::null());
                        (fp.destroy_semaphore)(device, mig_timeline, std::ptr::null());
                        (fp.destroy_semaphore)(device, app_timeline, std::ptr::null());
                    }
                    return Err(e);
                }
            }
        }

        Ok(Self {
            device,
            fp,
            tl,
            transfer_family: queues.transfer.0,
            transfer_queue,
            sparse_queue,
            app_timeline,
            mig_timeline,
            cmd_pool,
            slots,
            next_slot: AtomicUsize::new(0),
            migrated_bytes: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            vram_scratch_bytes,
        })
    }

    /// Picks the next command/scratch ring slot and waits (outside `state` and
    /// `submit_gate`) only if that slot's previous batch is still in flight.
    pub fn acquire_slot(&self, watchdog: &Watchdog) -> Result<usize, vk::Result> {
        let idx = self.next_slot.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let target = self.slots[idx].in_flight_mig.load(Ordering::Acquire);
        if target > 0 {
            self.wait_mig_guarded(target, watchdog)?;
        }
        Ok(idx)
    }

    /// Waits on the CPU until `mig_timeline >= target` using [`Watchdog::evaluate_wait`]
    /// so heavy loading/shader-compile dispatches extend the wait while the GPU
    /// makes progress or stays within the consecutive stall budget.
    ///
    /// Must be called WITHOUT holding `state` (and outside `submit_gate` unless
    /// `target` and all `app_timeline` dependencies were already submitted).
    pub fn wait_mig_guarded(&self, target: u64, watchdog: &Watchdog) -> Result<(), vk::Result> {
        if target == 0 {
            return Ok(());
        }
        let mut prev_mig = self.query_counter(self.mig_timeline);
        if prev_mig >= target {
            return Ok(());
        }
        let mut prev_app = self.query_counter(self.app_timeline);
        let mut ext = 0u32;
        loop {
            let wr = self.wait_counter(self.mig_timeline, target, watchdog.timeout_ns());
            let cur_mig = self.query_counter(self.mig_timeline);
            let cur_app = self.query_counter(self.app_timeline);
            match watchdog.evaluate_wait(wr, target, (prev_app, prev_mig), (cur_app, cur_mig), ext)
            {
                crate::safety::WaitOutcome::Ready => return Ok(()),
                crate::safety::WaitOutcome::Retry => {
                    prev_app = cur_app;
                    prev_mig = cur_mig;
                    ext = ext.saturating_add(1);
                }
                crate::safety::WaitOutcome::Tripped(err) => return Err(err),
            }
        }
    }

    /// Reads the current GPU counter value of `sem`.
    #[must_use]
    pub fn query_counter(&self, sem: vk::Semaphore) -> u64 {
        let mut val = 0u64;
        // SAFETY: `sem` is a valid timeline semaphore created by this migrator.
        let _ = unsafe { (self.tl.get_counter)(self.device, sem, &mut val) };
        val
    }

    /// Waits on the CPU until `sem >= value` or `timeout_ns` elapses.
    /// Must be called WITHOUT holding `state` or `submit_gate`.
    pub fn wait_counter(&self, sem: vk::Semaphore, value: u64, timeout_ns: u64) -> vk::Result {
        if value == 0 {
            return vk::Result::SUCCESS;
        }
        let sems = [sem];
        let vals = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: `sem` is a valid timeline semaphore; caller holds no data locks.
        unsafe { (self.tl.wait_semaphores)(self.device, &info, timeout_ns) }
    }

    /// Destroys all owned Vulkan objects.
    ///
    /// # Safety
    /// The device must be idle and the worker thread joined.
    pub unsafe fn destroy(&self) {
        // SAFETY: device is idle during teardown.
        unsafe {
            for s in &self.slots {
                (self.fp.destroy_buffer)(self.device, s.scratch_buf, std::ptr::null());
                (self.fp.free_memory)(self.device, s.scratch_mem, std::ptr::null());
            }
            (self.fp.destroy_command_pool)(self.device, self.cmd_pool, std::ptr::null());
            (self.fp.destroy_semaphore)(self.device, self.mig_timeline, std::ptr::null());
            (self.fp.destroy_semaphore)(self.device, self.app_timeline, std::ptr::null());
        }
    }
}

unsafe fn create_timeline_semaphore(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
) -> Result<vk::Semaphore, vk::Result> {
    let mut ty = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
    let mut sem = vk::Semaphore::null();
    // SAFETY: valid device and semaphore create info chain.
    let res = unsafe { (fp.create_semaphore)(device, &info, std::ptr::null(), &mut sem) };
    if res == vk::Result::SUCCESS {
        Ok(sem)
    } else {
        Err(res)
    }
}

unsafe fn create_scratch(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    preferred_type: u32,
    fallback_type: Option<u32>,
    prefer_is_vram: bool,
) -> Result<(vk::DeviceMemory, vk::Buffer, u64, bool), vk::Result> {
    let buf_info = vk::BufferCreateInfo::default()
        .size(SCRATCH_SIZE)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut buf = vk::Buffer::null();
    // SAFETY: valid create info.
    let res = unsafe { (fp.create_buffer)(device, &buf_info, std::ptr::null(), &mut buf) };
    if res != vk::Result::SUCCESS {
        return Err(res);
    }
    let mut req = vk::MemoryRequirements::default();
    // SAFETY: `buf` is valid.
    unsafe { (fp.get_buffer_memory_requirements)(device, buf, &mut req) };
    let size = req.size.max(SCRATCH_SIZE);

    let mut candidates = [(preferred_type, prefer_is_vram), (0, false)];
    let candidate_len = if let Some(fb) = fallback_type.filter(|&f| f != preferred_type) {
        candidates[1] = (fb, false);
        2
    } else {
        1
    };

    let mut last_err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
    for &(mem_type, in_vram) in &candidates[..candidate_len] {
        if mem_type < 32 && (req.memory_type_bits & (1u32 << mem_type)) == 0 {
            continue;
        }
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(mem_type);
        let mut mem = vk::DeviceMemory::null();
        // SAFETY: valid allocate info.
        let res = unsafe { (fp.allocate_memory)(device, &alloc, std::ptr::null(), &mut mem) };
        if res == vk::Result::SUCCESS {
            // SAFETY: binding offset 0 to dedicated scratch memory.
            let bind_res = unsafe { (fp.bind_buffer_memory)(device, buf, mem, 0) };
            if bind_res == vk::Result::SUCCESS {
                return Ok((mem, buf, size, in_vram));
            }
            unsafe { (fp.free_memory)(device, mem, std::ptr::null()) };
            last_err = bind_res;
        } else {
            last_err = res;
        }
    }
    unsafe { (fp.destroy_buffer)(device, buf, std::ptr::null()) };
    Err(last_err)
}

/// Splits a sequence of moves into scratch-sized chunks with no intra-chunk
/// `(alloc, page_index)` duplicates or `from == earlier_to` page-reuse hazards.
#[must_use]
pub fn chunk_moves(moves: &[Move]) -> Vec<&[Move]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut seen_pages: HashSet<(AllocId, usize)> = HashSet::new();
    let mut written_locs: HashSet<(PoolId, u32)> = HashSet::new();

    for (i, m) in moves.iter().enumerate() {
        let conflict = i - start >= MAX_BATCH_MOVES
            || seen_pages.contains(&(m.alloc, m.page_index))
            || written_locs.contains(&(m.from.pool, m.from.page));
        if conflict && i > start {
            chunks.push(&moves[start..i]);
            start = i;
            seen_pages.clear();
            written_locs.clear();
        }
        seen_pages.insert((m.alloc, m.page_index));
        written_locs.insert((m.to.pool, m.to.page));
    }
    if start < moves.len() {
        chunks.push(&moves[start..]);
    }
    chunks
}

/// Splits `moves` into `(runnable, deferred)` while preserving rollback safety:
/// any move whose allocation fails `can_migrate`, or whose destination page was
/// freed by an earlier deferred move, or whose allocation already has a deferred
/// move, is placed in `deferred` so `Tiering::revert_moves(&deferred)` always
/// succeeds cleanly.
#[must_use]
pub fn partition_migratable_moves(
    moves: Vec<Move>,
    mut can_migrate: impl FnMut(AllocId) -> bool,
) -> (Vec<Move>, Vec<Move>) {
    let mut runnable = Vec::with_capacity(moves.len());
    let mut deferred = Vec::new();
    let mut deferred_freed: HashSet<(PoolId, u32)> = HashSet::new();
    let mut deferred_allocs: HashSet<AllocId> = HashSet::new();

    for m in moves {
        let blocked = deferred_allocs.contains(&m.alloc)
            || deferred_freed.contains(&(m.to.pool, m.to.page))
            || !can_migrate(m.alloc);
        if blocked {
            deferred_allocs.insert(m.alloc);
            deferred_freed.insert((m.from.pool, m.from.page));
            deferred.push(m);
        } else {
            runnable.push(m);
        }
    }
    (runnable, deferred)
}

/// One initial sparse bind of a newly bound resource.
pub struct InitialBind {
    pub alloc: AllocId,
    pub pages: Vec<PageLoc>,
}

/// Computes for each move whether a buffer copy may write `to` directly without
/// staging through scratch (true iff no move in the chunk reads from `to`).
#[must_use]
pub fn direct_buffer_copy_flags(moves: &[Move]) -> Vec<bool> {
    let read_locs: HashSet<(PoolId, u32)> =
        moves.iter().map(|m| (m.from.pool, m.from.page)).collect();
    moves
        .iter()
        .map(|m| !read_locs.contains(&(m.to.pool, m.to.page)))
        .collect()
}

/// Resolved copy/bind description of one move in a chunk.
enum ResolvedMove {
    Buffer {
        buf: vk::Buffer,
        page_index: usize,
        src_buf: vk::Buffer,
        src_off: u64,
        dst_buf: vk::Buffer,
        dst_off: u64,
        dst_mem: vk::DeviceMemory,
        scratch_off: u64,
        direct_copy: bool,
        from: PageLoc,
    },
    Image {
        img: vk::Image,
        block: ImageBlock,
        layout: i32,
        dst_mem: vk::DeviceMemory,
        dst_off: u64,
        scratch_off: u64,
        from: PageLoc,
    },
}

/// Executes one chunk of moves plus optional initial binds using ring slot
/// `slot_idx`, returning the `mig_timeline` serial `M_done` that completes all work.
///
/// Caller holds `gpu_serial` (Lock 0) and `engine` (Lock 1), has already ensured
/// `slot_idx` is idle via `Migrator::acquire_slot` (when `!moves.is_empty()`),
/// and passes `&submit_gate` (Lock 2) so strict lock ordering is preserved.
#[allow(clippy::too_many_arguments)]
pub fn execute_batch(
    mig: &Migrator,
    slot_idx: usize,
    arena: &mut SlabArena,
    resources: &HashMap<AllocId, SparseResource>,
    gate: &Mutex<SubmitGate>,
    moves: &[Move],
    initial: &[InitialBind],
) -> Result<u64, vk::Result> {
    if moves.is_empty() && initial.is_empty() {
        return Ok(0);
    }

    // Ensure backing slabs exist for every page touched by moves and initial binds.
    for m in moves {
        // SAFETY: migrator device/fp are valid.
        unsafe {
            arena.ensure_page(mig.device, &mig.fp, m.from.pool, m.from.page)?;
            arena.ensure_page(mig.device, &mig.fp, m.to.pool, m.to.page)?;
        }
    }
    for ib in initial {
        for loc in &ib.pages {
            unsafe {
                arena.ensure_page(mig.device, &mig.fp, loc.pool, loc.page)?;
            }
        }
    }

    // Collect affected AllocIds and physical page busy serials.
    let mut affected: BTreeSet<AllocId> = BTreeSet::new();
    let mut page_wait_app = 0u64;
    let mut page_wait_mig = 0u64;
    for m in moves {
        affected.insert(m.alloc);
        let b_from = arena.busy_of(m.from.pool, m.from.page);
        let b_to = arena.busy_of(m.to.pool, m.to.page);
        page_wait_app = page_wait_app.max(b_from.app_serial).max(b_to.app_serial);
        page_wait_mig = page_wait_mig.max(b_from.mig_serial).max(b_to.mig_serial);
    }
    for ib in initial {
        affected.insert(ib.alloc);
        for loc in &ib.pages {
            let b = arena.busy_of(loc.pool, loc.page);
            page_wait_app = page_wait_app.max(b.app_serial);
            page_wait_mig = page_wait_mig.max(b.mig_serial);
        }
    }
    let affected_vec: Vec<AllocId> = affected.into_iter().collect();

    // Snapshot per-subresource image layouts for all image moves in this chunk.
    let move_layouts: Vec<i32> = {
        let g = gate.lock();
        moves
            .iter()
            .map(|m| {
                let Some(res) = resources.get(&m.alloc) else {
                    return vk::ImageLayout::UNDEFINED.as_raw();
                };
                match &res.kind {
                    SparseKind::Image2D { handle, blocks, .. } => {
                        let Some(&block) = blocks.get(m.page_index) else {
                            return vk::ImageLayout::UNDEFINED.as_raw();
                        };
                        g.subresource_layout(*handle, block.mip_level, block.array_layer)
                    }
                    SparseKind::Buffer { .. } => vk::ImageLayout::UNDEFINED.as_raw(),
                }
            })
            .collect()
    };

    // Resolve moves into scratch slots 0..k (non-colliding buffer moves copy directly).
    let direct_flags = direct_buffer_copy_flags(moves);
    let mut resolved = Vec::with_capacity(moves.len());
    for (slot, ((m, &layout), &direct_copy)) in moves
        .iter()
        .zip(&move_layouts)
        .zip(&direct_flags)
        .enumerate()
    {
        let Some(res) = resources.get(&m.alloc) else {
            continue;
        };
        let Some((src_slab, src_off)) = arena.lookup(m.from.pool, m.from.page) else {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };
        let Some((dst_slab, dst_off)) = arena.lookup(m.to.pool, m.to.page) else {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };
        let scratch_off = slot as u64 * PAGE_SIZE;
        match &res.kind {
            SparseKind::Buffer { handle, .. } => {
                let src_buf = src_slab.copy_buffer.ok_or(vk::Result::ERROR_UNKNOWN)?;
                let dst_buf = dst_slab.copy_buffer.ok_or(vk::Result::ERROR_UNKNOWN)?;
                resolved.push(ResolvedMove::Buffer {
                    buf: vk::Handle::from_raw(*handle),
                    page_index: m.page_index,
                    src_buf,
                    src_off,
                    dst_buf,
                    dst_off,
                    dst_mem: dst_slab.memory,
                    scratch_off,
                    direct_copy,
                    from: m.from,
                });
            }
            SparseKind::Image2D { handle, blocks, .. } => {
                let Some(&block) = blocks.get(m.page_index) else {
                    continue;
                };
                resolved.push(ResolvedMove::Image {
                    img: vk::Handle::from_raw(*handle),
                    block,
                    layout,
                    dst_mem: dst_slab.memory,
                    dst_off,
                    scratch_off,
                    from: m.from,
                });
            }
        }
    }

    // Active image moves need content copy via scratch (layout != UNDEFINED && != PREINITIALIZED).
    let active_img_count = resolved
        .iter()
        .filter(|r| matches!(r, ResolvedMove::Image { layout, .. } if is_copyable_layout(*layout)))
        .count();
    let has_buf_moves = resolved
        .iter()
        .any(|r| matches!(r, ResolvedMove::Buffer { .. }));
    let need_pre = has_buf_moves || active_img_count > 0;
    let need_post = active_img_count > 0;
    let ring_slot = &mig.slots[slot_idx % mig.slots.len()];

    if need_pre {
        // SAFETY: `ring_slot` was acquired idle via `acquire_slot`.
        unsafe { record_cmd_pre(mig, ring_slot, &resolved)? };
    }
    if need_post {
        // SAFETY: `ring_slot` was acquired idle via `acquire_slot`.
        unsafe { record_cmd_post(mig, ring_slot, &resolved)? };
    }

    // Build sparse bind descriptors for both moves and initial binds.
    let mut buf_bind_vecs: HashMap<u64, Vec<vk::SparseMemoryBind>> = HashMap::new();
    let mut img_bind_vecs: HashMap<u64, Vec<vk::SparseImageMemoryBind>> = HashMap::new();
    let mut opaque_bind_vecs: HashMap<u64, Vec<vk::SparseMemoryBind>> = HashMap::new();

    for r in &resolved {
        match *r {
            ResolvedMove::Buffer {
                buf,
                page_index,
                dst_mem,
                dst_off,
                ..
            } => {
                buf_bind_vecs
                    .entry(vk::Handle::as_raw(buf))
                    .or_default()
                    .push(vk::SparseMemoryBind {
                        resource_offset: page_index as u64 * PAGE_SIZE,
                        size: PAGE_SIZE,
                        memory: dst_mem,
                        memory_offset: dst_off,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
            }
            ResolvedMove::Image {
                img,
                block,
                dst_mem,
                dst_off,
                ..
            } => {
                img_bind_vecs
                    .entry(vk::Handle::as_raw(img))
                    .or_default()
                    .push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: block.mip_level,
                            array_layer: block.array_layer,
                        },
                        offset: block.offset,
                        extent: block.extent,
                        memory: dst_mem,
                        memory_offset: dst_off,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
            }
        }
    }

    for ib in initial {
        let Some(res) = resources.get(&ib.alloc) else {
            continue;
        };
        match &res.kind {
            SparseKind::Buffer { handle, .. } => {
                let entry = buf_bind_vecs.entry(*handle).or_default();
                for (page_index, loc) in ib.pages.iter().enumerate() {
                    let Some((slab, off)) = arena.lookup(loc.pool, loc.page) else {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
                    };
                    entry.push(vk::SparseMemoryBind {
                        resource_offset: page_index as u64 * PAGE_SIZE,
                        size: PAGE_SIZE,
                        memory: slab.memory,
                        memory_offset: off,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                }
            }
            SparseKind::Image2D {
                handle,
                blocks,
                mip_tail_size,
                mip_tail_offset,
                mip_tail_stride,
                single_mip_tail,
                array_layers,
                mip_tail_memory,
                ..
            } => {
                let entry = img_bind_vecs.entry(*handle).or_default();
                for (idx, loc) in ib.pages.iter().enumerate() {
                    let Some(&block) = blocks.get(idx) else {
                        continue;
                    };
                    let Some((slab, off)) = arena.lookup(loc.pool, loc.page) else {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
                    };
                    entry.push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: block.mip_level,
                            array_layer: block.array_layer,
                        },
                        offset: block.offset,
                        extent: block.extent,
                        memory: slab.memory,
                        memory_offset: off,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                }
                if let Some(tail_mem) = *mip_tail_memory {
                    let oentry = opaque_bind_vecs.entry(*handle).or_default();
                    if *single_mip_tail {
                        oentry.push(vk::SparseMemoryBind {
                            resource_offset: *mip_tail_offset,
                            size: *mip_tail_size,
                            memory: tail_mem,
                            memory_offset: 0,
                            flags: vk::SparseMemoryBindFlags::empty(),
                        });
                    } else {
                        for layer in 0..*array_layers {
                            oentry.push(vk::SparseMemoryBind {
                                resource_offset: *mip_tail_offset
                                    + u64::from(layer) * *mip_tail_stride,
                                size: *mip_tail_size,
                                memory: tail_mem,
                                memory_offset: u64::from(layer) * *mip_tail_size,
                                flags: vk::SparseMemoryBindFlags::empty(),
                            });
                        }
                    }
                }
            }
        }
    }

    let buf_infos: Vec<vk::SparseBufferMemoryBindInfo<'_>> = buf_bind_vecs
        .iter()
        .map(|(&h, binds)| vk::SparseBufferMemoryBindInfo {
            buffer: vk::Handle::from_raw(h),
            bind_count: u32::try_from(binds.len()).unwrap_or(0),
            p_binds: binds.as_ptr(),
            _marker: std::marker::PhantomData,
        })
        .collect();
    let img_infos: Vec<vk::SparseImageMemoryBindInfo<'_>> = img_bind_vecs
        .iter()
        .map(|(&h, binds)| vk::SparseImageMemoryBindInfo {
            image: vk::Handle::from_raw(h),
            bind_count: u32::try_from(binds.len()).unwrap_or(0),
            p_binds: binds.as_ptr(),
            _marker: std::marker::PhantomData,
        })
        .collect();
    let opaque_infos: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = opaque_bind_vecs
        .iter()
        .map(|(&h, binds)| vk::SparseImageOpaqueMemoryBindInfo {
            image: vk::Handle::from_raw(h),
            bind_count: u32::try_from(binds.len()).unwrap_or(0),
            p_binds: binds.as_ptr(),
            _marker: std::marker::PhantomData,
        })
        .collect();

    // Acquire submit_gate (Lock 2) to submit pre -> bindSparse -> post atomically
    // relative to application submits.
    let m_done = {
        let mut g = gate.lock();
        let (res_wa, res_wm) = g.wait_serials(&affected_vec);
        let wait_app = res_wa.max(page_wait_app);
        // `mig_timeline` is shared across `transfer_queue` and `sparse_queue`;
        // Vulkan requires timeline semaphore signal operations across distinct
        // queues to execute in strictly increasing value order (`VUID-03242` /
        // `VUID-03245`), so every batch must order after `g.mig_serial`.
        let wait_mig = g.mig_serial.max(res_wm).max(page_wait_mig);
        let cur_app = mig.query_counter(mig.app_timeline);
        let cur_mig = mig.query_counter(mig.mig_timeline);
        log::trace!(
            "execute_batch: {} moves, {} init, need_pre={need_pre}, need_post={need_post}, wait_app={wait_app}(cur={cur_app}), wait_mig={wait_mig}(cur={cur_mig})",
            moves.len(),
            initial.len()
        );

        let mut base_wait_sems = Vec::with_capacity(2);
        let mut base_wait_vals = Vec::with_capacity(2);
        let mut base_wait_stages = Vec::with_capacity(2);
        if wait_app > cur_app {
            base_wait_sems.push(mig.app_timeline);
            base_wait_vals.push(wait_app);
            base_wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
        }
        if wait_mig > cur_mig {
            base_wait_sems.push(mig.mig_timeline);
            base_wait_vals.push(wait_mig);
            base_wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
        }

        let mut bind_wait_sems = base_wait_sems.clone();
        let mut bind_wait_vals = base_wait_vals.clone();

        if need_pre {
            let m1 = g.mig_serial + 1;
            let sig_sems = [mig.mig_timeline];
            let sig_vals = [m1];
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&base_wait_vals)
                .signal_semaphore_values(&sig_vals);
            let cmds = [ring_slot.cmd_pre];
            let submit = vk::SubmitInfo::default()
                .push_next(&mut tl_info)
                .wait_semaphores(&base_wait_sems)
                .wait_dst_stage_mask(&base_wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&sig_sems);
            // SAFETY: valid queue, cmd_pre, and timeline semaphore chain.
            let res =
                unsafe { (mig.fp.queue_submit)(mig.transfer_queue, 1, &submit, vk::Fence::null()) };
            if res != vk::Result::SUCCESS {
                return Err(res);
            }
            g.mig_serial = m1;
            bind_wait_sems = vec![mig.mig_timeline];
            bind_wait_vals = vec![m1];
        }

        let m2 = g.mig_serial + 1;
        let sig_sems = [mig.mig_timeline];
        let sig_vals = [m2];
        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&bind_wait_vals)
            .signal_semaphore_values(&sig_vals);
        let bind_info = vk::BindSparseInfo::default()
            .push_next(&mut tl_info)
            .wait_semaphores(&bind_wait_sems)
            .buffer_binds(&buf_infos)
            .image_binds(&img_infos)
            .image_opaque_binds(&opaque_infos)
            .signal_semaphores(&sig_sems);
        // SAFETY: valid sparse queue and bind descriptors.
        let res = unsafe {
            (mig.fp.queue_bind_sparse)(mig.sparse_queue, 1, &bind_info, vk::Fence::null())
        };
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
        g.mig_serial = m2;

        let mut done = m2;
        if need_post {
            let m3 = g.mig_serial + 1;
            let w_sems = [mig.mig_timeline];
            let w_vals = [m2];
            let w_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let s_sems = [mig.mig_timeline];
            let s_vals = [m3];
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&w_vals)
                .signal_semaphore_values(&s_vals);
            let cmds = [ring_slot.cmd_post];
            let submit = vk::SubmitInfo::default()
                .push_next(&mut tl_info)
                .wait_semaphores(&w_sems)
                .wait_dst_stage_mask(&w_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&s_sems);
            // SAFETY: valid queue, cmd_post, and timeline semaphore chain.
            let res =
                unsafe { (mig.fp.queue_submit)(mig.transfer_queue, 1, &submit, vk::Fence::null()) };
            if res != vk::Result::SUCCESS {
                return Err(res);
            }
            g.mig_serial = m3;
            done = m3;
        }

        for id in &affected_vec {
            let entry = g.sync.entry(*id).or_default();
            entry.ready_mig_serial = entry.ready_mig_serial.max(done);
        }
        done
    };

    if need_pre || need_post {
        ring_slot.in_flight_mig.store(m_done, Ordering::Release);
    }

    for r in &resolved {
        let from = match *r {
            ResolvedMove::Buffer { from, .. } | ResolvedMove::Image { from, .. } => from,
        };
        arena.mark_busy(from.pool, from.page, 0, m_done);
    }

    if !moves.is_empty() {
        mig.migrated_bytes
            .fetch_add(moves.len() as u64 * PAGE_SIZE, Ordering::Relaxed);
        mig.batches.fetch_add(1, Ordering::Relaxed);
    }
    Ok(m_done)
}

fn is_copyable_layout(layout: i32) -> bool {
    layout != vk::ImageLayout::UNDEFINED.as_raw()
        && layout != vk::ImageLayout::PREINITIALIZED.as_raw()
}

unsafe fn record_cmd_pre(
    mig: &Migrator,
    slot: &BatchSlot,
    moves: &[ResolvedMove],
) -> Result<(), vk::Result> {
    let fp = &mig.fp;
    let cmd = slot.cmd_pre;
    // SAFETY: `slot` was acquired idle via `acquire_slot`.
    unsafe {
        let res = (fp.reset_command_buffer)(cmd, vk::CommandBufferResetFlags::empty());
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let res = (fp.begin_command_buffer)(cmd, &begin);
        if res != vk::Result::SUCCESS {
            return Err(res);
        }

        // 1. Transition active image subresources: known_layout -> TRANSFER_SRC_OPTIMAL.
        let img_barriers = collect_subresource_barriers(moves, |layout| {
            (
                vk::ImageLayout::from_raw(layout),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            )
        });
        if !img_barriers.is_empty() {
            (fp.cmd_pipeline_barrier)(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                u32::try_from(img_barriers.len()).unwrap_or(0),
                img_barriers.as_ptr(),
            );
        }

        // 2. Copy non-colliding buffer pages directly src -> dst (1x bandwidth);
        //    stage WAR-colliding buffer pages and active image blocks into scratch.
        let mut has_staged_buf = false;
        for r in moves {
            match *r {
                ResolvedMove::Buffer {
                    src_buf,
                    src_off,
                    dst_buf,
                    dst_off,
                    direct_copy: true,
                    ..
                } => {
                    let region = vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: dst_off,
                        size: PAGE_SIZE,
                    };
                    (fp.cmd_copy_buffer)(cmd, src_buf, dst_buf, 1, &region);
                }
                ResolvedMove::Buffer {
                    src_buf,
                    src_off,
                    scratch_off,
                    direct_copy: false,
                    ..
                } => {
                    has_staged_buf = true;
                    let region = vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: scratch_off,
                        size: PAGE_SIZE,
                    };
                    (fp.cmd_copy_buffer)(cmd, src_buf, slot.scratch_buf, 1, &region);
                }
                ResolvedMove::Image {
                    img,
                    block,
                    layout,
                    scratch_off,
                    ..
                } if is_copyable_layout(layout) => {
                    let region = vk::BufferImageCopy {
                        buffer_offset: scratch_off,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: block.mip_level,
                            base_array_layer: block.array_layer,
                            layer_count: 1,
                        },
                        image_offset: block.offset,
                        image_extent: block.extent,
                    };
                    (fp.cmd_copy_image_to_buffer)(
                        cmd,
                        img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        slot.scratch_buf,
                        1,
                        &region,
                    );
                }
                ResolvedMove::Image { .. } => {}
            }
        }

        // 3. Barrier: all reads into scratch complete before writing staged buffer
        //    destinations and before transitioning images to TRANSFER_DST_OPTIMAL.
        let dst_barriers = collect_subresource_barriers(moves, |_| {
            (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        });
        if has_staged_buf || !dst_barriers.is_empty() {
            let mem_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            (fp.cmd_pipeline_barrier)(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                1,
                &mem_barrier,
                0,
                std::ptr::null(),
                u32::try_from(dst_barriers.len()).unwrap_or(0),
                dst_barriers.as_ptr(),
            );
        }

        // 4. Copy staged (WAR-colliding) buffer destinations out of scratch.
        if has_staged_buf {
            for r in moves {
                if let ResolvedMove::Buffer {
                    dst_buf,
                    dst_off,
                    scratch_off,
                    direct_copy: false,
                    ..
                } = *r
                {
                    let region = vk::BufferCopy {
                        src_offset: scratch_off,
                        dst_offset: dst_off,
                        size: PAGE_SIZE,
                    };
                    (fp.cmd_copy_buffer)(cmd, slot.scratch_buf, dst_buf, 1, &region);
                }
            }
        }

        let res = (fp.end_command_buffer)(cmd);
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
    }
    Ok(())
}

unsafe fn record_cmd_post(
    mig: &Migrator,
    slot: &BatchSlot,
    moves: &[ResolvedMove],
) -> Result<(), vk::Result> {
    let fp = &mig.fp;
    let cmd = slot.cmd_post;
    // SAFETY: `slot` was acquired idle via `acquire_slot`.
    unsafe {
        let res = (fp.reset_command_buffer)(cmd, vk::CommandBufferResetFlags::empty());
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let res = (fp.begin_command_buffer)(cmd, &begin);
        if res != vk::Result::SUCCESS {
            return Err(res);
        }

        for r in moves {
            if let ResolvedMove::Image {
                img,
                block,
                layout,
                scratch_off,
                ..
            } = *r
            {
                if !is_copyable_layout(layout) {
                    continue;
                }
                let region = vk::BufferImageCopy {
                    buffer_offset: scratch_off,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: block.mip_level,
                        base_array_layer: block.array_layer,
                        layer_count: 1,
                    },
                    image_offset: block.offset,
                    image_extent: block.extent,
                };
                (fp.cmd_copy_buffer_to_image)(
                    cmd,
                    slot.scratch_buf,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    1,
                    &region,
                );
            }
        }

        let restore = collect_subresource_barriers(moves, |layout| {
            (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::from_raw(layout),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            )
        });
        if !restore.is_empty() {
            (fp.cmd_pipeline_barrier)(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                u32::try_from(restore.len()).unwrap_or(0),
                restore.as_ptr(),
            );
        }

        let res = (fp.end_command_buffer)(cmd);
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
    }
    Ok(())
}

/// Deduplicates image subresource barriers by `(image, mip_level, array_layer)`.
fn collect_subresource_barriers<'a>(
    moves: &[ResolvedMove],
    make: impl Fn(
        i32,
    ) -> (
        vk::ImageLayout,
        vk::ImageLayout,
        vk::AccessFlags,
        vk::AccessFlags,
    ),
) -> Vec<vk::ImageMemoryBarrier<'a>> {
    let mut seen: HashSet<(u64, u32, u32)> = HashSet::new();
    let mut out = Vec::new();
    for r in moves {
        if let ResolvedMove::Image {
            img, block, layout, ..
        } = *r
        {
            if !is_copyable_layout(layout) {
                continue;
            }
            let raw = vk::Handle::as_raw(img);
            if !seen.insert((raw, block.mip_level, block.array_layer)) {
                continue;
            }
            let (old_layout, new_layout, src_access_mask, dst_access_mask) = make(layout);
            out.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access_mask)
                    .dst_access_mask(dst_access_mask)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: block.mip_level,
                        level_count: 1,
                        base_array_layer: block.array_layer,
                        layer_count: 1,
                    }),
            );
        }
    }
    out
}

/// Background worker loop that consumes submit usage notifications and runs
/// asynchronous promotion/eviction batches.
pub fn run_worker(
    rx: mpsc::Receiver<WorkerMsg>,
    engine: std::sync::Arc<crate::sparse::SparseEngine>,
) {
    const STATUS_PERIOD: std::time::Duration = std::time::Duration::from_secs(1);
    let status_path = std::env::var_os("VKPAGER_STATUS_FILE").filter(|p| !p.is_empty());
    let mut last_status = std::time::Instant::now();
    loop {
        if let Some(path) = &status_path {
            if last_status.elapsed() >= STATUS_PERIOD {
                engine.write_status(std::path::Path::new(path));
                last_status = std::time::Instant::now();
            }
        }
        let msg = match rx.recv_timeout(STATUS_PERIOD) {
            Ok(msg) => msg,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let mut submits = Vec::new();
        match msg {
            WorkerMsg::Shutdown => return,
            WorkerMsg::Submit { serial, touched } => submits.push((serial, touched)),
        }
        let mut shutdown = false;
        while let Ok(more) = rx.try_recv() {
            match more {
                WorkerMsg::Shutdown => {
                    shutdown = true;
                    break;
                }
                WorkerMsg::Submit { serial, touched } => submits.push((serial, touched)),
            }
        }
        engine.process_submits(&submits);
        if shutdown {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(alloc: u64, idx: usize, from: (PoolId, u32), to: (PoolId, u32)) -> Move {
        Move {
            alloc: AllocId(alloc),
            page_index: idx,
            from: PageLoc {
                pool: from.0,
                page: from.1,
            },
            to: PageLoc {
                pool: to.0,
                page: to.1,
            },
        }
    }

    #[test]
    fn chunks_respect_max_size_and_split_reuse_hazards() {
        let mut moves = Vec::new();
        let total = MAX_BATCH_MOVES as u32 + 4;
        for i in 0..total {
            moves.push(mv(1, i as usize, (PoolId::Vram, i), (PoolId::Host, i)));
        }
        let chunks = chunk_moves(&moves);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), MAX_BATCH_MOVES);
        assert_eq!(chunks[1].len(), 4);

        // Reuse hazard: move 1 reads Host page 0 which move 0 writes.
        let hazard = [
            mv(1, 0, (PoolId::Vram, 0), (PoolId::Host, 0)),
            mv(2, 0, (PoolId::Host, 0), (PoolId::Vram, 1)),
        ];
        let chunks = chunk_moves(&hazard);
        assert_eq!(chunks.len(), 2);
    }

    #[test]
    fn image_layout_state_tracks_subresources_and_qfot() {
        let mut st = ImageLayoutState::new(4, 2, true);
        assert_eq!(st.layout_of(0, 0), vk::ImageLayout::UNDEFINED.as_raw());
        // Undefined image can still bind-sparse regardless of family.
        assert!(st.is_migratable_on(0));

        // Transition mip 0 of layer 0 to TRANSFER_DST on transfer family 2.
        st.apply_transition(
            &LayoutTransition {
                image: 1,
                base_mip: 0,
                level_count: 1,
                base_layer: 0,
                layer_count: 1,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL.as_raw(),
                dst_queue_family: vk::QUEUE_FAMILY_IGNORED,
            },
            Some(2),
        );
        assert_eq!(
            st.layout_of(0, 0),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL.as_raw()
        );
        assert_eq!(st.layout_of(1, 0), vk::ImageLayout::UNDEFINED.as_raw());
        assert_eq!(st.layout_of(0, 1), vk::ImageLayout::UNDEFINED.as_raw());
        assert!(!st.is_migratable_on(0));
        assert!(st.is_migratable_on(2));

        // Transfer remaining mips & layers to SHADER_READ_ONLY and hand off to family 0.
        st.apply_transition(
            &LayoutTransition {
                image: 1,
                base_mip: 0,
                level_count: vk::REMAINING_MIP_LEVELS,
                base_layer: 0,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw(),
                dst_queue_family: 0,
            },
            Some(2),
        );
        assert_eq!(
            st.layout_of(3, 1),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw()
        );
        assert!(st.is_migratable_on(0));
        assert!(!st.is_migratable_on(2));
    }

    #[test]
    fn partition_migratable_defers_dependent_reuses() {
        // Move 0 (alloc 1, foreign) frees VRAM 5.
        // Move 1 (alloc 2, local) reuses VRAM 5 -> must also be deferred!
        // Move 2 (alloc 3, local) uses VRAM 6 -> runnable.
        let moves = vec![
            mv(1, 0, (PoolId::Vram, 5), (PoolId::Host, 0)),
            mv(2, 0, (PoolId::Host, 1), (PoolId::Vram, 5)),
            mv(3, 0, (PoolId::Vram, 6), (PoolId::Host, 2)),
        ];
        let (runnable, deferred) = partition_migratable_moves(moves, |id| id != AllocId(1));
        assert_eq!(runnable.len(), 1);
        assert_eq!(runnable[0].alloc, AllocId(3));
        assert_eq!(deferred.len(), 2);
        assert_eq!(deferred[0].alloc, AllocId(1));
        assert_eq!(deferred[1].alloc, AllocId(2));
    }

    #[test]
    fn direct_buffer_copy_flags_bypass_scratch_except_on_war_collision() {
        let moves = [
            // Move 0 frees VRAM 5 -> Host 0 (Host 0 is not read in chunk -> direct).
            mv(1, 0, (PoolId::Vram, 5), (PoolId::Host, 0)),
            // Move 1 writes VRAM 5 which Move 0 reads -> WAR collision -> must stage via scratch.
            mv(2, 0, (PoolId::Host, 1), (PoolId::Vram, 5)),
            // Move 2 writes VRAM 8 (unread in chunk) -> direct.
            mv(3, 0, (PoolId::Host, 2), (PoolId::Vram, 8)),
        ];
        assert_eq!(direct_buffer_copy_flags(&moves), vec![true, false, true]);
    }
}

//! Timeline-semaphore synchronization, scratch-buffered migration executor,
//! and background worker thread.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::{AllocId, Move, PageLoc, PoolId};

use crate::ffi;
use crate::memory::cast_fn;
use crate::sparse::arena::{SlabArena, PAGE_SIZE};
use crate::sparse::caps::QueuePlan;
use crate::sparse::resource::{ImageBlock, SparseKind, SparseResource};

/// Maximum number of 64 KiB page moves per migration batch (scratch = 1 MiB).
pub const MAX_BATCH_MOVES: usize = 16;
/// Scratch buffer byte size (1 MiB).
const SCRATCH_SIZE: u64 = PAGE_SIZE * MAX_BATCH_MOVES as u64;
/// Per-submit rebalance page-move budget.
pub const REBALANCE_BUDGET: usize = 64;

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
    /// Last known `VkImageLayout` (images only; 0 = UNDEFINED).
    pub known_layout: i32,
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
    /// `AllocId` -> synchronization serials and image layout.
    pub sync: HashMap<AllocId, ResourceSync>,
    /// Raw `VkImage` handle -> `AllocId` (for layout updates even before bind).
    pub image_layouts: HashMap<u64, i32>,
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
            image_layouts: HashMap::new(),
        }
    }

    /// Queries the latest known layout of an image.
    #[must_use]
    pub fn layout_of(&self, alloc: AllocId, raw_image: u64) -> i32 {
        self.sync
            .get(&alloc)
            .map(|s| s.known_layout)
            .filter(|&l| l != 0)
            .or_else(|| self.image_layouts.get(&raw_image).copied())
            .unwrap_or(0)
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

/// GPU objects owned by the migrator for executing page moves and binds.
pub struct Migrator {
    pub device: vk::Device,
    pub fp: ash::DeviceFnV1_0,
    pub tl: TimelineFns,
    pub transfer_queue: vk::Queue,
    pub sparse_queue: vk::Queue,
    pub app_timeline: vk::Semaphore,
    pub mig_timeline: vk::Semaphore,
    cmd_pool: vk::CommandPool,
    cmd_pre: vk::CommandBuffer,
    cmd_post: vk::CommandBuffer,
    scratch_mem: vk::DeviceMemory,
    scratch_buf: vk::Buffer,
    pub migrated_bytes: AtomicU64,
    pub batches: AtomicU64,
}

// SAFETY: Vulkan device, queues, semaphores, command pool, and buffers are
// synchronized exclusively through `engine` + `submit_gate` mutexes.
unsafe impl Send for Migrator {}
// SAFETY: all mutable GPU operations require holding the mutexes.
unsafe impl Sync for Migrator {}

impl Migrator {
    /// Creates timeline semaphores, private command pool/buffers, and scratch buffer.
    ///
    /// # Safety
    /// `device`, `fp`, and `queues` must match the created device.
    pub unsafe fn new(
        device: vk::Device,
        fp: ash::DeviceFnV1_0,
        tl: TimelineFns,
        queues: &QueuePlan,
        scratch_mem_type: u32,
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

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(2);
        let mut cmds = [vk::CommandBuffer::null(); 2];
        let res = unsafe { (fp.allocate_command_buffers)(device, &alloc_info, cmds.as_mut_ptr()) };
        if res != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_command_pool)(device, cmd_pool, std::ptr::null());
                (fp.destroy_semaphore)(device, mig_timeline, std::ptr::null());
                (fp.destroy_semaphore)(device, app_timeline, std::ptr::null());
            }
            return Err(res);
        }
        unsafe {
            ffi::init_child_dispatch(device, vk::Handle::as_raw(cmds[0]) as usize);
            ffi::init_child_dispatch(device, vk::Handle::as_raw(cmds[1]) as usize);
        }

        let (scratch_mem, scratch_buf) =
            match unsafe { create_scratch(device, &fp, scratch_mem_type) } {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        (fp.destroy_command_pool)(device, cmd_pool, std::ptr::null());
                        (fp.destroy_semaphore)(device, mig_timeline, std::ptr::null());
                        (fp.destroy_semaphore)(device, app_timeline, std::ptr::null());
                    }
                    return Err(e);
                }
            };

        Ok(Self {
            device,
            fp,
            tl,
            transfer_queue,
            sparse_queue,
            app_timeline,
            mig_timeline,
            cmd_pool,
            cmd_pre: cmds[0],
            cmd_post: cmds[1],
            scratch_mem,
            scratch_buf,
            migrated_bytes: AtomicU64::new(0),
            batches: AtomicU64::new(0),
        })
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
            (self.fp.destroy_buffer)(self.device, self.scratch_buf, std::ptr::null());
            (self.fp.free_memory)(self.device, self.scratch_mem, std::ptr::null());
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
    mem_type: u32,
) -> Result<(vk::DeviceMemory, vk::Buffer), vk::Result> {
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
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(mem_type);
    let mut mem = vk::DeviceMemory::null();
    // SAFETY: valid allocate info.
    let res = unsafe { (fp.allocate_memory)(device, &alloc, std::ptr::null(), &mut mem) };
    if res != vk::Result::SUCCESS {
        unsafe { (fp.destroy_buffer)(device, buf, std::ptr::null()) };
        return Err(res);
    }
    // SAFETY: binding offset 0 to dedicated scratch memory.
    let res = unsafe { (fp.bind_buffer_memory)(device, buf, mem, 0) };
    if res != vk::Result::SUCCESS {
        unsafe {
            (fp.destroy_buffer)(device, buf, std::ptr::null());
            (fp.free_memory)(device, mem, std::ptr::null());
        }
        return Err(res);
    }
    Ok((mem, buf))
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

/// One initial sparse bind of a newly bound resource.
pub struct InitialBind {
    pub alloc: AllocId,
    pub pages: Vec<PageLoc>,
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

/// Executes one chunk of moves plus optional initial binds, returning the
/// `mig_timeline` serial `M_done` that completes all work.
///
/// Caller holds `engine` (Lock 1) and passes `&submit_gate` (Lock 2) so strict
/// lock ordering (`engine` -> `submit_gate`) is preserved.
pub fn execute_batch(
    mig: &Migrator,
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

    // Snapshot image layouts (only active non-UNDEFINED/non-PREINITIALIZED images are copied).
    let layout_snapshot: HashMap<AllocId, i32> = {
        let g = gate.lock();
        affected_vec
            .iter()
            .filter_map(|&id| {
                let res = resources.get(&id)?;
                if let SparseKind::Image2D { handle, .. } = res.kind {
                    Some((id, g.layout_of(id, handle)))
                } else {
                    None
                }
            })
            .collect()
    };

    // Resolve moves into scratch slots 0..k.
    let mut resolved = Vec::with_capacity(moves.len());
    for (slot, m) in moves.iter().enumerate() {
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
                    from: m.from,
                });
            }
            SparseKind::Image2D { handle, blocks, .. } => {
                let Some(&block) = blocks.get(m.page_index) else {
                    continue;
                };
                let layout = layout_snapshot.get(&m.alloc).copied().unwrap_or(0);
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

    if need_pre {
        // SAFETY: cmd_pre is idle (previous batch waited for completion).
        unsafe { record_cmd_pre(mig, &resolved)? };
    }
    if need_post {
        // SAFETY: cmd_post is idle (previous batch waited for completion).
        unsafe { record_cmd_post(mig, &resolved)? };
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
        let wait_mig = res_wm.max(page_wait_mig);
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
            g.mig_serial += 1;
            let m1 = g.mig_serial;
            let sig_sems = [mig.mig_timeline];
            let sig_vals = [m1];
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&base_wait_vals)
                .signal_semaphore_values(&sig_vals);
            let cmds = [mig.cmd_pre];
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
            bind_wait_sems = vec![mig.mig_timeline];
            bind_wait_vals = vec![m1];
        }

        g.mig_serial += 1;
        let m2 = g.mig_serial;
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

        let mut done = m2;
        if need_post {
            g.mig_serial += 1;
            let m3 = g.mig_serial;
            let w_sems = [mig.mig_timeline];
            let w_vals = [m2];
            let w_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let s_sems = [mig.mig_timeline];
            let s_vals = [m3];
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&w_vals)
                .signal_semaphore_values(&s_vals);
            let cmds = [mig.cmd_post];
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
            done = m3;
        }

        for id in &affected_vec {
            let entry = g.sync.entry(*id).or_default();
            entry.ready_mig_serial = entry.ready_mig_serial.max(done);
        }
        done
    };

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

unsafe fn record_cmd_pre(mig: &Migrator, moves: &[ResolvedMove]) -> Result<(), vk::Result> {
    let fp = &mig.fp;
    let cmd = mig.cmd_pre;
    // SAFETY: cmd_pre is idle; caller waits for each batch.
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

        // 2. Copy all `from` pages (images and buffers) into the scratch buffer.
        for r in moves {
            match *r {
                ResolvedMove::Buffer {
                    src_buf,
                    src_off,
                    scratch_off,
                    ..
                } => {
                    let region = vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: scratch_off,
                        size: PAGE_SIZE,
                    };
                    (fp.cmd_copy_buffer)(cmd, src_buf, mig.scratch_buf, 1, &region);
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
                        mig.scratch_buf,
                        1,
                        &region,
                    );
                }
                ResolvedMove::Image { .. } => {}
            }
        }

        // 3. Barrier: all reads into scratch complete before writing buffer destinations
        //    and before transitioning images to TRANSFER_DST_OPTIMAL.
        let mem_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let dst_barriers = collect_subresource_barriers(moves, |_| {
            (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        });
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

        // 4. Copy buffer destinations out of scratch into their new physical pages.
        for r in moves {
            if let ResolvedMove::Buffer {
                dst_buf,
                dst_off,
                scratch_off,
                ..
            } = *r
            {
                let region = vk::BufferCopy {
                    src_offset: scratch_off,
                    dst_offset: dst_off,
                    size: PAGE_SIZE,
                };
                (fp.cmd_copy_buffer)(cmd, mig.scratch_buf, dst_buf, 1, &region);
            }
        }

        let res = (fp.end_command_buffer)(cmd);
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
    }
    Ok(())
}

unsafe fn record_cmd_post(mig: &Migrator, moves: &[ResolvedMove]) -> Result<(), vk::Result> {
    let fp = &mig.fp;
    let cmd = mig.cmd_post;
    // SAFETY: cmd_post is idle; caller waits for each batch.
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
                    mig.scratch_buf,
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
        for i in 0..20u32 {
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
}

//! Sparse-backed page migration engine (milestone M6).
//!
//! Coordinates capability detection, `vkCreateDevice` augmentation, lazy
//! 64 KiB page slab arenas, virtual `VkDeviceMemory` handles, timeline-
//! semaphore synchronization, and the background migration worker.

pub mod arena;
pub mod caps;
pub mod migrate;
pub mod resource;

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::{AllocId, Clock, Config as CoreConfig, Move, ResourceClass, Tiering};

use crate::config::LayerConfig;
use crate::memory::{cast_fn, BudgetProber};
use crate::registry::InstanceData;
use crate::safety::Watchdog;
use crate::sparse::arena::{probe_memory_types, SlabArena, PAGES_PER_SLAB, PAGE_SIZE, SLAB_SIZE};
use crate::sparse::caps::{AppQueueCounts, SparseCaps};
use crate::sparse::migrate::{
    chunk_moves, execute_batch, partition_migratable_moves, run_worker, InitialBind, Migrator,
    SubmitGate, TimelineFns, WorkerMsg, MAX_BATCH_MOVES, REBALANCE_BUDGET,
};
use crate::sparse::resource::{
    buffer_page_count, build_image_blocks, clear_dedicated_requirements, is_buffer_eligible,
    is_image_eligible, make_vmem_handle, SparseKind, SparseResource, SubBacking, VirtualMem,
};
use crate::tier::Tier;
use crate::tracker::SubmitAccess;

struct MonotonicClock(Instant);

impl Clock for MonotonicClock {
    fn now_ns(&self) -> u64 {
        u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }
}

/// Optional physical-device / device functions used by sparse image creation.
#[derive(Clone, Copy)]
pub struct SparseFns {
    get_img_sparse_reqs: vk::PFN_vkGetImageSparseMemoryRequirements,
    get_pd_img_fmt_props: vk::PFN_vkGetPhysicalDeviceImageFormatProperties,
    get_pd_sparse_img_fmt_props: vk::PFN_vkGetPhysicalDeviceSparseImageFormatProperties,
}

impl SparseFns {
    fn resolve(
        instance: &InstanceData,
        gdpa: vk::PFN_vkGetDeviceProcAddr,
        device: vk::Device,
    ) -> Option<Self> {
        // SAFETY: valid device/instance handles and NUL-terminated names.
        unsafe {
            let get_img_sparse_reqs =
                cast_fn(gdpa(device, c"vkGetImageSparseMemoryRequirements".as_ptr()))?;
            let get_pd_img_fmt_props = cast_fn((instance.next_get_instance_proc_addr)(
                instance.instance.handle(),
                c"vkGetPhysicalDeviceImageFormatProperties".as_ptr(),
            ))?;
            let get_pd_sparse_img_fmt_props = cast_fn((instance.next_get_instance_proc_addr)(
                instance.instance.handle(),
                c"vkGetPhysicalDeviceSparseImageFormatProperties".as_ptr(),
            ))?;
            Some(Self {
                get_img_sparse_reqs,
                get_pd_img_fmt_props,
                get_pd_sparse_img_fmt_props,
            })
        }
    }
}

/// Lock 1 state: owns `Tiering`, `SlabArena`, virtual memories, and sparse resources.
pub struct EngineState {
    pub tiering: Tiering,
    pub arena: SlabArena,
    pub vram_limit_pages: u64,
    pub host_limit_pages: u64,
    pub pinned_vram_bytes: u64,
    pub vmems: HashMap<u64, VirtualMem>,
    pub resources: HashMap<AllocId, SparseResource>,
    pub pending_buffers: HashMap<u64, SparseResource>,
    pub pending_images: HashMap<u64, SparseResource>,
    pub buffer_to_alloc: HashMap<u64, AllocId>,
    pub image_to_alloc: HashMap<u64, AllocId>,
    /// Tracks mip-tail bytes per alloc so freeing releases the pinned reservation.
    pub mip_tail_bytes: HashMap<AllocId, u64>,
    /// Non-sparse images created with `VK_IMAGE_CREATE_ALIAS_BIT`.
    pub aliasing_images: HashSet<u64>,
    /// Non-sparse Ray Tracing buffers (`ACCELERATION_STRUCTURE_*` / `SHADER_BINDING_TABLE` /
    /// `MICROMAP_STORAGE`) that must stay in physical VRAM and never spill to host memory.
    pub rt_vram_only_buffers: HashSet<u64>,
    /// Non-sparse per-frame images (`COLOR_ATTACHMENT` / `DEPTH_STENCIL_ATTACHMENT` /
    /// `STORAGE`, e.g. FSR FrameGen optical flow & RT denoiser UAVs) pinned to physical VRAM.
    pub vram_only_images: HashSet<u64>,
    /// Monotonic sequence generating unique IDs for `SubBacking` records.
    pub next_sub_backing_id: u64,
    /// `sub_id -> SubBacking` for non-sparse sub-allocations bound to a `vmem`.
    pub sub_backings: HashMap<u64, SubBacking>,
    /// `(is_buffer, raw_handle) -> sub_id` reverse lookup for resource teardown.
    pub owner_to_sub_backing: HashMap<(bool, u64), u64>,
    /// Pinned mip-tail allocations deferred when a resource is destroyed after a
    /// watchdog timeout (freed during `vkDestroyDevice` once idle).
    pub deferred_mip_tails: Vec<vk::DeviceMemory>,
    /// `DEVICE_ADDRESS` sub-backings deferred on `vkDestroyBuffer`/`vkDestroyImage`
    /// until `app_timeline >= app_serial` so in-flight GPU reads finish safely:
    /// `(memory, size, app_serial, in_vram)`.
    pub deferred_sub_backings: Vec<(vk::DeviceMemory, u64, u64, bool)>,
}

impl EngineState {
    fn recompute_limits(&mut self) {
        let pinned_pages = self.pinned_vram_bytes.div_ceil(PAGE_SIZE);
        let eff_vram = self.vram_limit_pages.saturating_sub(pinned_pages);
        self.tiering.set_limits(eff_vram, self.host_limit_pages);
    }
}

/// Per-device sparse migration engine.
pub struct SparseEngine {
    pub physical_device: vk::PhysicalDevice,
    pub sparse_buffers: bool,
    pub sparse_images: bool,
    pub sparse_images_3d: bool,
    pub sparse_min_bytes: u64,
    /// When true, `VK_EXT_descriptor_buffer` is enabled so GPU submit waits
    /// and busy serials conservatively cover all live sparse resources on
    /// submits that bind descriptor buffers.
    pub has_descriptor_buffer: bool,
    high_watermark_pct: u8,
    pacer: Mutex<MigratePacer>,
    pub app_queues: AppQueueCounts,
    /// Queue families used to upgrade `EXCLUSIVE` sparse images to `CONCURRENT`.
    pub concurrent_families: Vec<u32>,
    pub fns: Option<SparseFns>,
    pub migrator: Migrator,
    pub watchdog: Watchdog,
    tier: Arc<Tier>,
    budget_prober: Option<BudgetProber>,
    heap_sizes: Vec<u64>,
    host_ram_pressured: AtomicBool,
    last_budget_poll: Mutex<Instant>,
    last_progress_log: Mutex<(Instant, u64)>,
    reclaimed_slabs: AtomicU64,
    /// Lock 0: serializes `Migrator`'s `cmd_pre`/`cmd_post` across waits.
    /// Strict lock order: `gpu_serial` (0) -> `state` (1) -> `submit_gate` (2).
    pub(crate) gpu_serial: Mutex<()>,
    /// Lock 1: always lock after `gpu_serial` and before `submit_gate`.
    pub state: Mutex<EngineState>,
    /// Lock 2: serializes `vkQueueSubmit`, `vkQueueBindSparse`, and `vkDeviceWaitIdle`.
    pub submit_gate: Mutex<SubmitGate>,
    vmem_seq: AtomicU64,
    worker_tx: Mutex<Option<mpsc::Sender<WorkerMsg>>>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

/// Token-bucket pacer limiting steady-state migration throughput to
/// `VKPAGER_MIGRATE_MBPS` (in 64 KiB pages/s) so multi-submit frames do not
/// flood PCIe. Emergency evictions above `high_watermark` bypass pacing.
struct MigratePacer {
    /// Refill rate in 64 KiB pages/s (`0.0` = unlimited).
    pages_per_sec: f64,
    /// Maximum burst in pages (`REBALANCE_BUDGET`).
    burst_pages: f64,
    /// Currently accumulated tokens in pages.
    tokens: f64,
    last_refill: Instant,
}

impl MigratePacer {
    fn new(migrate_mbps: u64, now: Instant) -> Self {
        let pages_per_sec = migrate_mbps.saturating_mul(16) as f64;
        let burst_pages = REBALANCE_BUDGET as f64;
        Self {
            pages_per_sec,
            burst_pages,
            tokens: burst_pages,
            last_refill: now,
        }
    }

    fn refill(&mut self, now: Instant) {
        if self.pages_per_sec <= 0.0 {
            return;
        }
        let dt = now
            .saturating_duration_since(self.last_refill)
            .as_secs_f64();
        if dt > 0.0 {
            self.tokens = (self.tokens + dt * self.pages_per_sec).min(self.burst_pages);
            self.last_refill = now;
        }
    }

    fn available(&mut self, max_pages: usize, now: Instant) -> usize {
        if self.pages_per_sec <= 0.0 {
            return max_pages;
        }
        self.refill(now);
        let whole = if self.tokens <= 0.0 {
            0
        } else {
            self.tokens.floor() as usize
        };
        whole.min(max_pages)
    }

    fn consume(&mut self, pages: usize, now: Instant) {
        if self.pages_per_sec <= 0.0 || pages == 0 {
            return;
        }
        self.refill(now);
        self.tokens = (self.tokens - pages as f64).max(0.0);
    }
}

impl SparseEngine {
    /// Initializes the sparse engine after `create_augmented_device` succeeded.
    /// Returns `None` to fall back gracefully to M4 `tier` mode.
    ///
    /// # Safety
    /// `device`, `fp`, and `instance` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        cfg: &LayerConfig,
        instance: &InstanceData,
        pd: vk::PhysicalDevice,
        device: vk::Device,
        fp: ash::DeviceFnV1_0,
        gdpa: vk::PFN_vkGetDeviceProcAddr,
        caps: &SparseCaps,
        app_queues: AppQueueCounts,
        tier: Arc<Tier>,
        budget_prober: Option<BudgetProber>,
    ) -> Option<Arc<Self>> {
        let tl = TimelineFns::resolve(gdpa, device).or_else(|| {
            log::info!("timeline semaphore functions missing; falling back to tier");
            None
        })?;
        // SAFETY: valid physical device.
        let mem_props = unsafe { instance.instance.get_physical_device_memory_properties(pd) };
        let probed = unsafe {
            probe_memory_types(
                device,
                &fp,
                &mem_props,
                caps.sparse_buffers,
                caps.sparse_images,
                caps.sparse_images_3d,
            )
        }
        .or_else(|| {
            log::info!("no compatible sparse memory types found; falling back to tier");
            None
        })?;
        let host_scratch_type = probed.scratch_type;
        let phys_vram_bytes: u64 = tier
            .vram_heaps()
            .into_iter()
            .filter_map(|h| mem_props.memory_heaps.get(h as usize).map(|mh| mh.size))
            .sum();
        let prefer_vram_scratch = phys_vram_bytes >= 256 * 1024 * 1024;
        let (preferred_scratch, fallback_scratch, prefer_is_vram) = if prefer_vram_scratch {
            (probed.vram_type, host_scratch_type, true)
        } else {
            let Some(hs) = host_scratch_type else {
                log::info!("no host-visible scratch memory type found; falling back to tier");
                return None;
            };
            (hs, Some(probed.vram_type), false)
        };

        let migrator = unsafe {
            Migrator::new(
                device,
                fp,
                tl,
                &caps.queues,
                preferred_scratch,
                fallback_scratch,
                prefer_is_vram,
            )
        }
        .map_err(|e| {
            log::warn!("failed to create sparse migrator ({e:?}); falling back to tier");
        })
        .ok()?;

        let vram_limit_pages = (tier.vram_limit_bytes() / PAGE_SIZE).max(1);
        let host_limit_pages = (tier.host_limit_bytes() / PAGE_SIZE).max(1);
        let core_cfg = CoreConfig {
            page_size: PAGE_SIZE,
            vram_pages: vram_limit_pages,
            host_pages: host_limit_pages,
            use_window: 8,
        };
        let mut tiering = Tiering::new(&core_cfg, Box::new(MonotonicClock(Instant::now())));
        tiering.set_watermarks(cfg.low_watermark_pct, cfg.high_watermark_pct);
        // Non-VRAM heaps are zeroed so the dynamic budget ignores system RAM.
        let vram_heaps = tier.vram_heaps();
        let heap_sizes: Vec<u64> = (0..mem_props.memory_heap_count)
            .map(|i| {
                if vram_heaps.contains(&i) {
                    mem_props.memory_heaps[i as usize].size
                } else {
                    0
                }
            })
            .collect();
        let fns = SparseFns::resolve(instance, gdpa, device);
        let sparse_buffers = probed.sparse_buffers;
        let sparse_images = probed.sparse_images && fns.is_some();
        let sparse_images_3d = probed.sparse_images_3d && fns.is_some();
        if !sparse_buffers && !sparse_images && !sparse_images_3d {
            log::info!("no usable sparse resource class after probing; falling back to tier");
            // SAFETY: device is unused so far; destroy migrator before returning None.
            unsafe { migrator.destroy() };
            return None;
        }

        // Account VRAM scratch against the pool budget in real workloads (>= 256 MiB);
        // keep tiny synthetic `VKPAGER_VRAM_LIMIT_MB` test caps (48/64 MiB) unshrunk.
        let accounted_scratch = if tier.vram_limit_bytes() >= 256 * 1024 * 1024 {
            migrator.vram_scratch_bytes
        } else {
            0
        };
        let mut init_state = EngineState {
            tiering,
            arena: SlabArena::new(&probed, host_limit_pages),
            vram_limit_pages,
            host_limit_pages,
            pinned_vram_bytes: accounted_scratch,
            vmems: HashMap::new(),
            resources: HashMap::new(),
            pending_buffers: HashMap::new(),
            pending_images: HashMap::new(),
            buffer_to_alloc: HashMap::new(),
            image_to_alloc: HashMap::new(),
            mip_tail_bytes: HashMap::new(),
            aliasing_images: HashSet::new(),
            rt_vram_only_buffers: HashSet::new(),
            vram_only_images: HashSet::new(),
            next_sub_backing_id: 1,
            sub_backings: HashMap::new(),
            owner_to_sub_backing: HashMap::new(),
            deferred_mip_tails: Vec::new(),
            deferred_sub_backings: Vec::new(),
        };
        init_state.recompute_limits();

        let (tx, rx) = mpsc::channel();
        let engine = Arc::new(Self {
            physical_device: pd,
            sparse_buffers,
            sparse_images,
            sparse_images_3d,
            sparse_min_bytes: cfg.sparse_min_kb.saturating_mul(1024),
            has_descriptor_buffer: caps.has_descriptor_buffer,
            high_watermark_pct: cfg.high_watermark_pct,
            pacer: Mutex::new(MigratePacer::new(cfg.migrate_mbps, Instant::now())),
            app_queues,
            concurrent_families: caps.concurrent_families.clone(),
            fns,
            migrator,
            watchdog: Watchdog::new(cfg.watchdog_ms),
            tier,
            budget_prober,
            heap_sizes,
            host_ram_pressured: AtomicBool::new(false),
            last_budget_poll: Mutex::new(Instant::now()),
            last_progress_log: Mutex::new((Instant::now(), 0)),
            reclaimed_slabs: AtomicU64::new(0),
            gpu_serial: Mutex::new(()),
            state: Mutex::new(init_state),
            submit_gate: Mutex::new(SubmitGate::new()),
            vmem_seq: AtomicU64::new(1),
            worker_tx: Mutex::new(Some(tx)),
            worker_handle: Mutex::new(None),
        });

        let worker_engine = Arc::clone(&engine);
        match std::thread::Builder::new()
            .name("vkpager-migrate".into())
            .spawn(move || run_worker(rx, worker_engine))
        {
            Ok(h) => {
                *engine.worker_handle.lock() = Some(h);
            }
            Err(e) => {
                log::warn!("failed to spawn migration worker ({e}); falling back to tier");
                // SAFETY: device is unused so far; destroy migrator before returning None.
                unsafe { engine.migrator.destroy() };
                return None;
            }
        }

        log::info!(
            "sparse mode active: buffers={}, images2d={}, images3d={}, gpu_vram={} MiB, vram_pool={} MiB, host_pool={} MiB, vram_type={}, host_type={}, transfer_q={:?}, sparse_q={:?}",
            engine.sparse_buffers,
            engine.sparse_images,
            engine.sparse_images_3d,
            phys_vram_bytes >> 20,
            (vram_limit_pages * PAGE_SIZE) >> 20,
            (host_limit_pages * PAGE_SIZE) >> 20,
            probed.vram_type,
            probed.host_type,
            caps.queues.transfer,
            caps.queues.sparse,
        );
        Some(engine)
    }

    /// Returns whether `(family, flags, index)` is a hidden layer-owned queue.
    #[must_use]
    pub fn is_hidden_queue(
        &self,
        family: u32,
        flags: vk::DeviceQueueCreateFlags,
        index: u32,
    ) -> bool {
        let count = self.app_queues.get(&(family, flags)).copied().unwrap_or(0);
        index >= count
    }

    /// Records an application queue's family index for `EXCLUSIVE` QFOT tracking.
    pub fn register_app_queue(&self, queue: vk::Queue, family: u32) {
        self.submit_gate
            .lock()
            .queue_families
            .insert(vk::Handle::as_raw(queue), family);
    }

    /// Whether `queue` shares a raw Vulkan handle with the migrator's private queues.
    #[must_use]
    pub fn shares_migrator_queue(&self, queue: vk::Queue) -> bool {
        let q = vk::Handle::as_raw(queue);
        q != 0
            && (q == vk::Handle::as_raw(self.migrator.transfer_queue)
                || q == vk::Handle::as_raw(self.migrator.sparse_queue))
    }

    /// Marks an image created with `VK_IMAGE_CREATE_ALIAS_BIT` so binding it to
    /// a `vmem` uses a shared full-size driver backing rather than a sub-backing.
    pub fn note_aliasing_image(&self, raw_image: u64) {
        self.state.lock().aliasing_images.insert(raw_image);
    }

    /// Records non-sparse Ray Tracing buffers (`ACCELERATION_STRUCTURE_*`,
    /// `SHADER_BINDING_TABLE`, `MICROMAP_STORAGE`) so materialization keeps
    /// them strictly in physical VRAM.
    pub fn note_non_sparse_buffer(&self, raw_buffer: u64, usage: vk::BufferUsageFlags) {
        const RT_VRAM_ONLY_USAGE: u32 = 0x0000_0400 // VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR
            | 0x0008_0000 // VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
            | 0x0010_0000 // VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
            | 0x0100_0000; // VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT
        if (usage.as_raw() & RT_VRAM_ONLY_USAGE) != 0 {
            self.state.lock().rt_vram_only_buffers.insert(raw_buffer);
        }
    }

    /// Records non-sparse per-frame images (`COLOR_ATTACHMENT`, `DEPTH_STENCIL_ATTACHMENT`,
    /// or `STORAGE` UAVs used by FSR FrameGen / RT denoisers) so they stay in physical VRAM.
    pub fn note_non_sparse_image(&self, raw_image: u64, usage: vk::ImageUsageFlags) {
        let vram_only = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE;
        if usage.intersects(vram_only) {
            self.state.lock().vram_only_images.insert(raw_image);
        }
    }

    /// Returns whether a buffer is sparse-managed (pending bind or already bound).
    #[must_use]
    pub fn is_sparse_buffer(&self, raw: u64) -> bool {
        let st = self.state.lock();
        st.pending_buffers.contains_key(&raw) || st.buffer_to_alloc.contains_key(&raw)
    }

    /// Returns whether an image is sparse-managed (pending bind or already bound).
    #[must_use]
    pub fn is_sparse_image(&self, raw: u64) -> bool {
        let st = self.state.lock();
        st.pending_images.contains_key(&raw) || st.image_to_alloc.contains_key(&raw)
    }

    /// Clears dedicated-allocation hints for sparse resources in `requirements2`.
    ///
    /// # Safety
    /// `out` must be a valid `VkMemoryRequirements2` pointer.
    pub unsafe fn adjust_buffer_requirements2(
        &self,
        buf: u64,
        out: *mut vk::MemoryRequirements2<'_>,
    ) {
        if self.is_sparse_buffer(buf) {
            unsafe { clear_dedicated_requirements(out) };
        }
    }

    /// Clears dedicated-allocation hints for sparse images in `requirements2`.
    ///
    /// # Safety
    /// `out` must be a valid `VkMemoryRequirements2` pointer.
    pub unsafe fn adjust_image_requirements2(
        &self,
        img: u64,
        out: *mut vk::MemoryRequirements2<'_>,
    ) {
        if self.is_sparse_image(img) {
            unsafe { clear_dedicated_requirements(out) };
        }
    }

    /// Attempts to create an eligible buffer with `SPARSE_BINDING | SPARSE_RESIDENCY`.
    /// Returns `Some(vk::Result)` if handled; `None` means forward unmodified.
    ///
    /// # Safety
    /// Called by the `vkCreateBuffer` hook with valid arguments.
    pub unsafe fn create_buffer(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        info: *const vk::BufferCreateInfo<'_>,
        alloc: *const vk::AllocationCallbacks<'_>,
        out: *mut vk::Buffer,
    ) -> Option<vk::Result> {
        if !self.sparse_buffers || self.watchdog.is_tripped() || info.is_null() {
            return None;
        }
        // SAFETY: `info` is valid for this call.
        let orig = unsafe { &*info };
        if !is_buffer_eligible(orig, self.sparse_min_bytes) {
            return None;
        }
        let mut sparse_info = *orig;
        sparse_info.flags |=
            vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        sparse_info.usage |= vk::BufferUsageFlags::TRANSFER_SRC;
        // SAFETY: forwarding modified create info.
        let res = unsafe { (fp.create_buffer)(device, &sparse_info, alloc, out) };
        if res != vk::Result::SUCCESS {
            return None;
        }
        let handle = vk::Handle::as_raw(unsafe { *out });
        let page_count = buffer_page_count(orig.size);
        let sr = SparseResource {
            kind: SparseKind::Buffer {
                handle,
                size: orig.size,
                page_count,
            },
            alloc_id: None,
            vmem_handle: None,
            ready_mig_serial: 0,
        };
        self.state.lock().pending_buffers.insert(handle, sr);
        Some(vk::Result::SUCCESS)
    }

    /// Returns whether `info` describes a buffer that `create_buffer` will turn sparse.
    #[must_use]
    pub fn will_be_sparse_buffer(&self, info: &vk::BufferCreateInfo<'_>) -> bool {
        self.sparse_buffers
            && !self.watchdog.is_tripped()
            && is_buffer_eligible(info, self.sparse_min_bytes)
    }

    /// Runs physical-device sparse format pre-flight checks for a 2D/3D image.
    /// Returns `Some((sparse_flags, sparse_usage))` if supported.
    fn image_sparse_format_supported(
        &self,
        fns: SparseFns,
        orig: &vk::ImageCreateInfo<'_>,
    ) -> Option<(vk::ImageCreateFlags, vk::ImageUsageFlags)> {
        if !is_image_eligible(
            orig,
            self.sparse_min_bytes,
            self.sparse_images,
            self.sparse_images_3d,
        ) {
            return None;
        }
        let sparse_flags = (orig.flags & !vk::ImageCreateFlags::ALIAS)
            | vk::ImageCreateFlags::SPARSE_BINDING
            | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        let sparse_usage =
            orig.usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;

        let mut fmt_props = vk::ImageFormatProperties::default();
        // SAFETY: valid physical device and format query.
        let ok = unsafe {
            (fns.get_pd_img_fmt_props)(
                self.physical_device,
                orig.format,
                orig.image_type,
                orig.tiling,
                sparse_usage,
                sparse_flags,
                &mut fmt_props,
            )
        };
        if ok != vk::Result::SUCCESS {
            return None;
        }
        let mut sfmt_count = 0u32;
        // SAFETY: valid physical device and format query.
        unsafe {
            (fns.get_pd_sparse_img_fmt_props)(
                self.physical_device,
                orig.format,
                orig.image_type,
                orig.samples,
                sparse_usage,
                orig.tiling,
                &mut sfmt_count,
                std::ptr::null_mut(),
            );
        }
        if sfmt_count != 1 {
            return None;
        }
        let mut sfmt = vk::SparseImageFormatProperties::default();
        // SAFETY: `sfmt_count == 1` and `sfmt` is valid.
        unsafe {
            (fns.get_pd_sparse_img_fmt_props)(
                self.physical_device,
                orig.format,
                orig.image_type,
                orig.samples,
                sparse_usage,
                orig.tiling,
                &mut sfmt_count,
                &mut sfmt,
            );
        }
        if sfmt.aspect_mask != vk::ImageAspectFlags::COLOR
            || sfmt
                .flags
                .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
        {
            return None;
        }
        Some((sparse_flags, sparse_usage))
    }

    /// Returns whether `info` describes a 2D/3D image that `create_image` will turn sparse.
    #[must_use]
    pub fn will_be_sparse_image(&self, info: &vk::ImageCreateInfo<'_>) -> bool {
        let Some(fns) = self.fns else {
            return false;
        };
        (self.sparse_images || self.sparse_images_3d)
            && !self.watchdog.is_tripped()
            && self.image_sparse_format_supported(fns, info).is_some()
    }

    /// Returns `None` if `memory` is not a virtual handle; otherwise `Some(real_backing)`
    /// (including a sole offset-0 `SubBacking` for capture-address queries).
    #[must_use]
    pub fn real_backing_of(&self, memory: vk::DeviceMemory) -> Option<Option<vk::DeviceMemory>> {
        let raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(raw) {
            return None;
        }
        let st = self.state.lock();
        let Some(vm) = st.vmems.get(&raw) else {
            return Some(None);
        };
        if let Some((m, _)) = vm.real_backing {
            return Some(Some(m));
        }
        if vm.sub_backing_ids.len() == 1 {
            if let Some(sb) = st.sub_backings.get(&vm.sub_backing_ids[0]) {
                if sb.vmem_offset == 0 {
                    return Some(Some(sb.memory));
                }
            }
        }
        Some(None)
    }

    /// Returns `None` if `memory` is not a virtual handle; otherwise all driver
    /// `VkDeviceMemory` objects currently backing resources under this `vmem`.
    #[must_use]
    pub fn all_real_backings_of(&self, memory: vk::DeviceMemory) -> Option<Vec<vk::DeviceMemory>> {
        let raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(raw) {
            return None;
        }
        let st = self.state.lock();
        let mut out = Vec::new();
        if let Some(vm) = st.vmems.get(&raw) {
            if let Some((real, _)) = vm.real_backing {
                out.push(real);
            }
            for id in &vm.sub_backing_ids {
                if let Some(sb) = st.sub_backings.get(id) {
                    out.push(sb.memory);
                }
            }
        }
        Some(out)
    }

    /// Attempts to create an eligible 2D image with `SPARSE_BINDING | SPARSE_RESIDENCY`.
    /// Returns `Some(vk::Result)` if handled; `None` means forward unmodified.
    ///
    /// # Safety
    /// Called by the `vkCreateImage` hook with valid arguments.
    pub unsafe fn create_image(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        info: *const vk::ImageCreateInfo<'_>,
        alloc: *const vk::AllocationCallbacks<'_>,
        out: *mut vk::Image,
    ) -> Option<vk::Result> {
        let fns = self.fns?;
        if !(self.sparse_images || self.sparse_images_3d)
            || self.watchdog.is_tripped()
            || info.is_null()
        {
            return None;
        }
        // SAFETY: `info` is valid for this call.
        let orig = unsafe { &*info };
        if orig.sharing_mode == vk::SharingMode::CONCURRENT {
            let families =
                if orig.p_queue_family_indices.is_null() || orig.queue_family_index_count == 0 {
                    &[]
                } else {
                    // SAFETY: `orig` specifies `queue_family_index_count` valid elements.
                    unsafe {
                        std::slice::from_raw_parts(
                            orig.p_queue_family_indices,
                            orig.queue_family_index_count as usize,
                        )
                    }
                };
            if !families.contains(&self.migrator.transfer_family) {
                return None;
            }
        }
        let (sparse_flags, sparse_usage) = self.image_sparse_format_supported(fns, orig)?;

        let mut sparse_info = *orig;
        sparse_info.flags = sparse_flags;
        sparse_info.usage = sparse_usage;
        // Upgrade EXCLUSIVE sparse images to CONCURRENT across all active app
        // queue families + `transfer_family` (when >= 2 distinct families exist)
        // so neither async compute/transfer (vkd3d-proton) nor fallback transfer
        // families (UE5) cause QFOT eviction blocks.
        let upgraded_concurrent =
            orig.sharing_mode == vk::SharingMode::EXCLUSIVE && self.concurrent_families.len() >= 2;
        if upgraded_concurrent {
            sparse_info.sharing_mode = vk::SharingMode::CONCURRENT;
            sparse_info.queue_family_index_count =
                u32::try_from(self.concurrent_families.len()).unwrap_or(0);
            sparse_info.p_queue_family_indices = self.concurrent_families.as_ptr();
        }
        let res = unsafe { (fp.create_image)(device, &sparse_info, alloc, out) };
        if res != vk::Result::SUCCESS {
            return None;
        }
        let img = unsafe { *out };
        let handle = vk::Handle::as_raw(img);

        let mut req_count = 0u32;
        unsafe {
            (fns.get_img_sparse_reqs)(device, img, &mut req_count, std::ptr::null_mut());
        }
        if req_count != 1 {
            unsafe { (fp.destroy_image)(device, img, alloc) };
            return None;
        }
        let mut sreq = vk::SparseImageMemoryRequirements::default();
        unsafe {
            (fns.get_img_sparse_reqs)(device, img, &mut req_count, &mut sreq);
        }
        if sreq.image_mip_tail_first_lod == 0 {
            // Whole image resides in the opaque mip tail; keep it pinned non-sparse.
            unsafe { (fp.destroy_image)(device, img, alloc) };
            return None;
        }

        let mut mreq = vk::MemoryRequirements::default();
        unsafe { (fp.get_image_memory_requirements)(device, img, &mut mreq) };
        let blocks = build_image_blocks(
            orig.extent,
            orig.mip_levels,
            orig.array_layers,
            sreq.image_mip_tail_first_lod,
            sreq.format_properties.image_granularity,
        );
        if blocks.is_empty() {
            unsafe { (fp.destroy_image)(device, img, alloc) };
            return None;
        }
        let single_mip_tail = sreq
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);

        let sr = SparseResource {
            kind: SparseKind::Image2D {
                handle,
                format: orig.format,
                blocks,
                mip_tail_first_lod: sreq.image_mip_tail_first_lod,
                mip_levels: orig.mip_levels,
                array_layers: orig.array_layers,
                mip_tail_size: sreq.image_mip_tail_size,
                mip_tail_offset: sreq.image_mip_tail_offset,
                mip_tail_stride: sreq.image_mip_tail_stride,
                single_mip_tail,
                memory_type_bits: mreq.memory_type_bits,
                mip_tail_memory: None,
                is_storage: orig.usage.contains(vk::ImageUsageFlags::STORAGE),
            },
            alloc_id: None,
            vmem_handle: None,
            ready_mig_serial: 0,
        };
        self.state.lock().pending_images.insert(handle, sr);
        self.submit_gate.lock().register_image(
            handle,
            orig.mip_levels,
            orig.array_layers,
            !upgraded_concurrent && orig.sharing_mode == vk::SharingMode::EXCLUSIVE,
        );
        Some(vk::Result::SUCCESS)
    }

    /// Mints a virtual `VkDeviceMemory` handle for a pure `DEVICE_LOCAL` allocation
    /// whose `pNext` is empty, priority-only, allowed `VkMemoryAllocateFlagsInfo`,
    /// or dedicated to a sparse resource.
    ///
    /// # Safety
    /// `info` and `out` must be valid.
    pub unsafe fn try_virtual_allocate(
        &self,
        tier: &Tier,
        info: &vk::MemoryAllocateInfo<'_>,
        out: *mut vk::DeviceMemory,
    ) -> bool {
        if self.watchdog.is_tripped() || !tier.is_pure_device_local(info.memory_type_index) {
            return false;
        }
        // SAFETY: `info.p_next` is a valid chain.
        let Some(alloc_flags) = (unsafe { self.parse_vmem_chain(info.p_next) }) else {
            return false;
        };
        let seq = self.vmem_seq.fetch_add(1, Ordering::Relaxed);
        let handle = make_vmem_handle(seq);
        self.state.lock().vmems.insert(
            vk::Handle::as_raw(handle),
            VirtualMem {
                size: info.allocation_size,
                memory_type_index: info.memory_type_index,
                alloc_flags,
                force_real_backing: false,
                real_backing: None,
                bound_allocs: Vec::new(),
                sub_backing_ids: Vec::new(),
            },
        );
        // SAFETY: `out` is a valid writable output pointer.
        unsafe { *out = handle };
        true
    }

    unsafe fn parse_vmem_chain(
        &self,
        mut next: *const std::ffi::c_void,
    ) -> Option<vk::MemoryAllocateFlags> {
        const PRIORITY: vk::StructureType = vk::StructureType::from_raw(1_000_238_001);
        const DEDICATED: vk::StructureType = vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO;
        const FLAGS: vk::StructureType = vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO;
        let mut alloc_flags = vk::MemoryAllocateFlags::empty();
        while !next.is_null() {
            let base = next.cast::<vk::BaseInStructure<'_>>();
            // SAFETY: valid pNext chain.
            let (s_type, following) = unsafe { ((*base).s_type, (*base).p_next) };
            match s_type {
                s if s == PRIORITY => {}
                s if s == FLAGS => {
                    // SAFETY: matched sType.
                    let fi = unsafe { &*next.cast::<vk::MemoryAllocateFlagsInfo<'_>>() };
                    if fi.device_mask != 0
                        || !(fi.flags & !vk::MemoryAllocateFlags::DEVICE_ADDRESS).is_empty()
                    {
                        return None;
                    }
                    alloc_flags |= fi.flags;
                }
                s if s == DEDICATED => {
                    // SAFETY: matched sType.
                    let ded = unsafe { &*next.cast::<vk::MemoryDedicatedAllocateInfo<'_>>() };
                    let b = vk::Handle::as_raw(ded.buffer);
                    let i = vk::Handle::as_raw(ded.image);
                    let ok =
                        (b != 0 && self.is_sparse_buffer(b)) || (i != 0 && self.is_sparse_image(i));
                    if !ok {
                        return None;
                    }
                }
                _ => return None,
            }
            next = following.cast();
        }
        Some(alloc_flags)
    }

    /// Materializes real driver backing for a non-sparse buffer bound to `vmem`,
    /// returning `Ok((real, real_offset))` so callers can preserve `BindBufferMemoryInfo::p_next`.
    pub fn materialize_for_buffer(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
    ) -> Result<(vk::DeviceMemory, vk::DeviceSize), vk::Result> {
        let mut req = vk::MemoryRequirements::default();
        // SAFETY: `buffer` is valid.
        unsafe { (fp.get_buffer_memory_requirements)(device, buffer, &mut req) };
        self.materialize_non_sparse(
            device,
            fp,
            tier,
            true,
            vk::Handle::as_raw(buffer),
            vk::Handle::as_raw(memory),
            offset,
            req,
            false,
        )
    }

    /// Materializes real driver backing for a non-sparse image bound to `vmem`,
    /// returning `Ok((real, real_offset))` so callers can preserve `BindImageMemoryInfo::p_next`.
    pub fn materialize_for_image(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        image: vk::Image,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
    ) -> Result<(vk::DeviceMemory, vk::DeviceSize), vk::Result> {
        let mut req = vk::MemoryRequirements::default();
        // SAFETY: `image` is valid.
        unsafe { (fp.get_image_memory_requirements)(device, image, &mut req) };
        let img_raw = vk::Handle::as_raw(image);
        let is_aliasing = self.state.lock().aliasing_images.contains(&img_raw);
        self.materialize_non_sparse(
            device,
            fp,
            tier,
            false,
            img_raw,
            vk::Handle::as_raw(memory),
            offset,
            req,
            is_aliasing,
        )
    }

    /// Binds a sparse buffer directly; returns `None` for non-sparse buffers.
    pub fn try_bind_sparse_buffer(
        &self,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) -> Option<vk::Result> {
        let buf_raw = vk::Handle::as_raw(buffer);
        self.is_sparse_buffer(buf_raw)
            .then(|| self.bind_sparse_resource(true, buf_raw, vk::Handle::as_raw(memory)))
    }

    /// Binds a sparse image directly; returns `None` for non-sparse images.
    pub fn try_bind_sparse_image(
        &self,
        image: vk::Image,
        memory: vk::DeviceMemory,
    ) -> Option<vk::Result> {
        let img_raw = vk::Handle::as_raw(image);
        self.is_sparse_image(img_raw)
            .then(|| self.bind_sparse_resource(false, img_raw, vk::Handle::as_raw(memory)))
    }

    /// Handles `vkBindBufferMemory` for sparse buffers and/or virtual memory handles.
    /// Returns `Some(vk::Result)` if handled; `None` means forward unchanged.
    pub fn bind_buffer(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
    ) -> Option<vk::Result> {
        if let Some(res) = self.try_bind_sparse_buffer(buffer, memory) {
            return Some(res);
        }
        if resource::is_vmem(vk::Handle::as_raw(memory)) {
            let (real, real_offset) =
                match self.materialize_for_buffer(device, fp, tier, buffer, memory, offset) {
                    Ok(pair) => pair,
                    Err(e) => return Some(e),
                };
            // SAFETY: forwarding non-sparse bind with materialized driver backing.
            return Some(unsafe { (fp.bind_buffer_memory)(device, buffer, real, real_offset) });
        }
        None
    }

    /// Handles `vkBindImageMemory` for sparse images and/or virtual memory handles.
    /// Returns `Some(vk::Result)` if handled; `None` means forward unchanged.
    pub fn bind_image(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        image: vk::Image,
        memory: vk::DeviceMemory,
        offset: vk::DeviceSize,
    ) -> Option<vk::Result> {
        if let Some(res) = self.try_bind_sparse_image(image, memory) {
            return Some(res);
        }
        if resource::is_vmem(vk::Handle::as_raw(memory)) {
            let (real, real_offset) =
                match self.materialize_for_image(device, fp, tier, image, memory, offset) {
                    Ok(pair) => pair,
                    Err(e) => return Some(e),
                };
            // SAFETY: forwarding non-sparse bind with materialized driver backing.
            return Some(unsafe { (fp.bind_image_memory)(device, image, real, real_offset) });
        }
        None
    }

    /// Executes `moves` across the migrator's pipelined ring slots.
    /// Caller must hold `gpu_serial` (Lock 0) and must NOT hold `state` (Lock 1).
    /// Returns `Ok(last_mig_serial)` on full success, or `Err((result, executed_move_count))`
    /// so the caller can revert `&moves[executed_move_count..]` cleanly.
    fn execute_moves_pipelined(&self, moves: &[Move]) -> Result<u64, (vk::Result, usize)> {
        let mut last_m = 0u64;
        let mut executed = 0usize;
        for chunk in chunk_moves(moves) {
            if self.watchdog.is_tripped() {
                return Err((vk::Result::ERROR_DEVICE_LOST, executed));
            }
            let slot_idx = match self.migrator.acquire_slot(&self.watchdog) {
                Ok(idx) => idx,
                Err(e) => return Err((e, executed)),
            };
            let m = {
                let mut st = self.state.lock();
                let EngineState {
                    ref mut arena,
                    ref resources,
                    ..
                } = *st;
                match execute_batch(
                    &self.migrator,
                    slot_idx,
                    arena,
                    resources,
                    &self.submit_gate,
                    chunk,
                    &[],
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            self.watchdog.mark_device_lost("migration batch");
                        }
                        return Err((e, executed));
                    }
                }
            };
            last_m = last_m.max(m);
            executed += chunk.len();
        }
        Ok(last_m)
    }

    /// Removes a newly-registered sparse allocation on bind failure and reverts
    /// any unexecuted eviction moves so `Tiering` remains invariant-clean.
    fn rollback_failed_bind(
        &self,
        is_buffer: bool,
        raw_res: u64,
        alloc_id: AllocId,
        unexecuted_evictions: &[Move],
    ) {
        let mip_tail = {
            let mut st = self.state.lock();
            if is_buffer {
                st.buffer_to_alloc.remove(&raw_res);
            } else {
                st.image_to_alloc.remove(&raw_res);
            }
            {
                let mut g = self.submit_gate.lock();
                if is_buffer {
                    g.buffer_to_alloc.remove(&raw_res);
                } else {
                    g.image_to_alloc.remove(&raw_res);
                }
                g.sync.remove(&alloc_id);
            }
            let _ = st.tiering.free(alloc_id);
            if !unexecuted_evictions.is_empty() {
                let _ = st.tiering.revert_moves(unexecuted_evictions);
            }
            let mut tail = None;
            if let Some(sr) = st.resources.remove(&alloc_id) {
                if let SparseKind::Image2D {
                    mip_tail_memory, ..
                } = sr.kind
                {
                    tail = mip_tail_memory;
                }
                if let Some(vmh) = sr.vmem_handle {
                    if let Some(vm) = st.vmems.get_mut(&vmh) {
                        vm.bound_allocs.retain(|&id| id != alloc_id);
                    }
                }
            }
            if let Some(bytes) = st.mip_tail_bytes.remove(&alloc_id) {
                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(bytes);
                st.recompute_limits();
            }
            tail
        };
        if let Some(mem) = mip_tail {
            // SAFETY: failed initial bind never submitted this mip tail to the GPU.
            unsafe {
                (self.migrator.fp.free_memory)(self.migrator.device, mem, std::ptr::null());
            }
        }
    }

    fn bind_sparse_resource(&self, is_buffer: bool, raw_res: u64, mem_raw: u64) -> vk::Result {
        // Acquire Lock 0 (`gpu_serial`) before Lock 1 (`state`) so we can wait
        // on ring slots without holding `state`.
        let _gpu = self.gpu_serial.lock();
        let (alloc_id, evictions, pages) = {
            let mut st = self.state.lock();
            let mut res = if is_buffer {
                let Some(r) = st.pending_buffers.remove(&raw_res) else {
                    return vk::Result::SUCCESS;
                };
                r
            } else {
                let Some(r) = st.pending_images.remove(&raw_res) else {
                    return vk::Result::SUCCESS;
                };
                r
            };

            // Allocate pinned VRAM mip tail if the image has one.
            let mut tail_bytes = 0u64;
            if let SparseKind::Image2D {
                mip_levels,
                mip_tail_first_lod,
                mip_tail_size,
                single_mip_tail,
                array_layers,
                memory_type_bits,
                ref mut mip_tail_memory,
                ..
            } = res.kind
            {
                if mip_levels > mip_tail_first_lod && mip_tail_size > 0 {
                    let total = if single_mip_tail {
                        mip_tail_size
                    } else {
                        mip_tail_size.saturating_mul(u64::from(array_layers))
                    };
                    match unsafe {
                        st.arena.alloc_pinned_vram(
                            self.migrator.device,
                            &self.migrator.fp,
                            total,
                            memory_type_bits,
                        )
                    } {
                        Ok((m, in_vram)) => {
                            *mip_tail_memory = Some(m);
                            if in_vram {
                                tail_bytes = total;
                                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(total);
                                st.recompute_limits();
                            } else {
                                log::info!(
                                    "mip tail ({total} B) spilled to host RAM after VRAM OOM"
                                );
                            }
                        }
                        Err(e) => {
                            log::warn!("failed to allocate mip tail ({total} B): {e:?}");
                            return e;
                        }
                    }
                }
            }

            let pages_needed = res.kind.page_count();
            // Storage/UAV sparse images (UE5 Lumen 2D/3D caches, VSM page pools)
            // get higher eviction resistance (`GeometryBuffer` rank 2) so ordinary
            // sampled textures (`Texture` rank 1) are evicted to host RAM first.
            let class = match &res.kind {
                SparseKind::Buffer { .. } => ResourceClass::GeometryBuffer,
                SparseKind::Image2D {
                    is_storage: true, ..
                } => ResourceClass::GeometryBuffer,
                SparseKind::Image2D {
                    is_storage: false, ..
                } => ResourceClass::Texture,
            };
            // Filter eviction victims up front for QFOT safety so images owned
            // by a foreign queue family are skipped (and remaining pages spill
            // directly to host RAM instead of failing with OOM).
            let mut alloc_res = {
                let st = &mut *st;
                let resources = &st.resources;
                let g = self.submit_gate.lock();
                st.tiering
                    .allocate_with_filter(pages_needed as u64 * PAGE_SIZE, class, |id| {
                        match resources.get(&id) {
                            Some(sr) => match sr.kind {
                                SparseKind::Buffer { .. } => true,
                                SparseKind::Image2D { handle, .. } => {
                                    g.is_image_migratable(handle, self.migrator.transfer_family)
                                }
                            },
                            None => true,
                        }
                    })
            };
            if matches!(alloc_res, Err(vkpager_core::Error::OutOfMemory { .. })) {
                // Never fail an application's `vkBindImageMemory` / `vkBindBufferMemory`
                // purely because our soft `host_limit_pages` shrank under transient RAM
                // pressure: expand the soft host cap by the exact deficit and let the
                // real Vulkan driver / OS decide whether memory is truly exhausted.
                let stats = st.tiering.stats();
                let vram_free = stats.vram_limit.saturating_sub(stats.vram_used);
                let host_free = stats.host_limit.saturating_sub(stats.host_used);
                let deficit = (pages_needed as u64)
                    .saturating_sub(vram_free.saturating_add(host_free))
                    .max(1);
                st.host_limit_pages = st
                    .host_limit_pages
                    .max(stats.host_used)
                    .saturating_add(deficit);
                st.recompute_limits();
                log::info!(
                    "expanding sparse host pool by {} MiB ({deficit} pages) to admit {pages_needed}-page bind",
                    (deficit * PAGE_SIZE).div_ceil(1 << 20),
                );
                let st = &mut *st;
                let resources = &st.resources;
                let g = self.submit_gate.lock();
                alloc_res =
                    st.tiering
                        .allocate_with_filter(pages_needed as u64 * PAGE_SIZE, class, |id| {
                            match resources.get(&id) {
                                Some(sr) => match sr.kind {
                                    SparseKind::Buffer { .. } => true,
                                    SparseKind::Image2D { handle, .. } => {
                                        g.is_image_migratable(handle, self.migrator.transfer_family)
                                    }
                                },
                                None => true,
                            }
                        });
            }
            let (alloc_id, evictions) = match alloc_res {
                Ok(pair) => pair,
                Err(e) => {
                    log::warn!("sparse tiering allocate failed ({pages_needed} pages): {e}");
                    if let SparseKind::Image2D {
                        mip_tail_memory: Some(m),
                        ..
                    } = res.kind
                    {
                        unsafe {
                            st.arena
                                .free_pinned_vram(self.migrator.device, &self.migrator.fp, m);
                        }
                        st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(tail_bytes);
                        st.recompute_limits();
                    }
                    return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
                }
            };

            let pages = match st.tiering.allocation(alloc_id) {
                Ok(a) => a.pages.clone(),
                Err(_) => return vk::Result::ERROR_UNKNOWN,
            };
            res.alloc_id = Some(alloc_id);
            if resource::is_vmem(mem_raw) {
                res.vmem_handle = Some(mem_raw);
                if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                    vm.bound_allocs.push(alloc_id);
                }
            }
            if tail_bytes > 0 {
                st.mip_tail_bytes.insert(alloc_id, tail_bytes);
            }
            if is_buffer {
                st.buffer_to_alloc.insert(raw_res, alloc_id);
            } else {
                st.image_to_alloc.insert(raw_res, alloc_id);
            }
            st.resources.insert(alloc_id, res);

            {
                let mut g = self.submit_gate.lock();
                if is_buffer {
                    g.buffer_to_alloc.insert(raw_res, alloc_id);
                } else {
                    g.image_to_alloc.insert(raw_res, alloc_id);
                    if g.pending_desc_images.remove(&raw_res) {
                        g.desc_exposed_allocs.insert(alloc_id);
                        g.pending_desc_touches.push(alloc_id);
                    }
                }
            }
            (alloc_id, evictions, pages)
        };

        let mut last_m = match self.execute_moves_pipelined(&evictions) {
            Ok(m) => m,
            Err((e, executed)) => {
                log::warn!("eviction during bind failed after {executed} move(s): {e:?}");
                self.rollback_failed_bind(is_buffer, raw_res, alloc_id, &evictions[executed..]);
                return e;
            }
        };

        let mut init = [InitialBind {
            alloc: alloc_id,
            pages,
        }];
        let bind_m = {
            let mut st = self.state.lock();
            let first_res = {
                let EngineState {
                    ref mut arena,
                    ref resources,
                    ..
                } = *st;
                execute_batch(
                    &self.migrator,
                    0,
                    arena,
                    resources,
                    &self.submit_gate,
                    &[],
                    &init,
                )
            };
            let res = match first_res {
                Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {
                    // Physical VRAM is full: move this brand-new unbound resource's
                    // VRAM pages directly to host RAM (no GPU copy needed) and retry.
                    let mut moved_any = false;
                    let page_count = init[0].pages.len();
                    for (idx, page) in init[0].pages.iter().enumerate() {
                        if page.pool == vkpager_core::PoolId::Vram
                            && st
                                .tiering
                                .move_page(alloc_id, idx, vkpager_core::PoolId::Host)
                                .is_ok()
                        {
                            moved_any = true;
                        }
                    }
                    if moved_any {
                        if let Ok(a) = st.tiering.allocation(alloc_id) {
                            init[0].pages = a.pages.clone();
                        }
                        log::info!(
                            "initial sparse bind hit VRAM OOM; retrying directly in host RAM ({page_count} pages)"
                        );
                        let EngineState {
                            ref mut arena,
                            ref resources,
                            ..
                        } = *st;
                        execute_batch(
                            &self.migrator,
                            0,
                            arena,
                            resources,
                            &self.submit_gate,
                            &[],
                            &init,
                        )
                    } else {
                        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                    }
                }
                other => other,
            };
            match res {
                Ok(m) => m,
                Err(e) => {
                    log::warn!("initial sparse bind failed: {e:?}");
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        self.watchdog.mark_device_lost("initial sparse bind");
                    }
                    drop(st);
                    self.rollback_failed_bind(is_buffer, raw_res, alloc_id, &[]);
                    return e;
                }
            }
        };
        last_m = last_m.max(bind_m);
        if let Some(r) = self.state.lock().resources.get_mut(&alloc_id) {
            r.ready_mig_serial = last_m;
        }
        // No synchronous CPU wait here: `execute_batch` already updated
        // `submit_gate.sync[alloc_id].ready_mig_serial = last_m`, so the next
        // `vkQueueSubmit` touching this resource GPU-waits on `mig_timeline`,
        // and `on_destroy_resource` CPU-waits before destroying the handle.
        vk::Result::SUCCESS
    }

    /// Proactively evicts cold sparse pages (preferring `SAMPLED` textures first)
    /// from VRAM to host RAM when a non-sparse VRAM-critical allocation (Render
    /// Target, Ray Tracing BVH/SBT, Nanite/Lumen BDA buffer, or ReBAR buffer)
    /// needs `needed_bytes` of physical VRAM.
    pub fn evict_for_vram_need(&self, needed_bytes: u64) {
        if needed_bytes == 0 || self.watchdog.is_tripped() {
            return;
        }
        let need_evict = {
            let st = self.state.lock();
            let stats = st.tiering.stats();
            let used = st
                .pinned_vram_bytes
                .saturating_add(stats.vram_used.saturating_mul(PAGE_SIZE));
            let cap = st.vram_limit_pages.saturating_mul(PAGE_SIZE);
            used.saturating_add(needed_bytes) > cap && stats.vram_used > 0
        };
        if !need_evict {
            return;
        }

        let _gpu = self.gpu_serial.lock();
        let moves = {
            let mut st = self.state.lock();
            let stats = st.tiering.stats();
            let used = st
                .pinned_vram_bytes
                .saturating_add(stats.vram_used.saturating_mul(PAGE_SIZE));
            let cap = st.vram_limit_pages.saturating_mul(PAGE_SIZE);
            let deficit_bytes = used.saturating_add(needed_bytes).saturating_sub(cap);
            if deficit_bytes == 0 || stats.vram_used == 0 {
                return;
            }
            let want_pages = deficit_bytes.div_ceil(PAGE_SIZE);
            let st = &mut *st;
            let resources = &st.resources;
            let g = self.submit_gate.lock();
            st.tiering
                .evict_vram_pages_with_filter(want_pages, |id| match resources.get(&id) {
                    Some(sr) => match sr.kind {
                        SparseKind::Buffer { .. } => true,
                        SparseKind::Image2D { handle, .. } => {
                            g.is_image_migratable(handle, self.migrator.transfer_family)
                        }
                    },
                    None => false,
                })
        };
        if moves.is_empty() {
            return;
        }
        match self.execute_moves_pipelined(&moves) {
            Ok(last_m) if last_m > 0 => {
                let mut st = self.state.lock();
                for m in &moves {
                    if let Some(r) = st.resources.get_mut(&m.alloc) {
                        r.ready_mig_serial = r.ready_mig_serial.max(last_m);
                    }
                }
                let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
                let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
                let EngineState {
                    ref mut arena,
                    ref tiering,
                    ..
                } = *st;
                let _ = unsafe {
                    arena.reclaim_empty_vram_slabs(
                        self.migrator.device,
                        &self.migrator.fp,
                        tiering,
                        0,
                        cur_app,
                        cur_mig,
                    )
                };
            }
            Ok(_) => {}
            Err((e, done)) => {
                log::warn!("proactive VRAM eviction failed after {done} move(s): {e:?}");
                if done < moves.len() {
                    let _ = self.state.lock().tiering.revert_moves(&moves[done..]);
                }
            }
        }
    }

    /// Frees any deferred `DEVICE_ADDRESS` sub-backings whose `app_serial` has
    /// already completed on the GPU, returning physical VRAM bytes reclaimed.
    fn drain_deferred_sub_backings(&self) -> u64 {
        let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
        let (ready, freed_vram) = {
            let mut st = self.state.lock();
            if st.deferred_sub_backings.is_empty() {
                return 0;
            }
            let mut ready = Vec::new();
            let mut kept = Vec::new();
            let mut vram_freed = 0u64;
            for entry in st.deferred_sub_backings.drain(..) {
                if entry.2 <= cur_app {
                    if entry.3 {
                        vram_freed = vram_freed.saturating_add(entry.1);
                    }
                    ready.push(entry.0);
                } else {
                    kept.push(entry);
                }
            }
            st.deferred_sub_backings = kept;
            if vram_freed > 0 {
                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(vram_freed);
                st.recompute_limits();
            }
            (ready, vram_freed)
        };
        for mem in ready {
            let raw = vk::Handle::as_raw(mem);
            self.tier.release_handle(raw);
            // SAFETY: `app_timeline >= entry.2`, so all in-flight GPU work referencing
            // this `SubBacking` has completed.
            unsafe {
                (self.migrator.fp.free_memory)(self.migrator.device, mem, std::ptr::null());
                self.tier.post_free_driver_memory(raw);
            }
        }
        freed_vram
    }

    /// Synchronously evicts, compacts, waits for GPU completion, and frees empty
    /// 16 MiB VRAM slabs after a real `VK_ERROR_OUT_OF_DEVICE_MEMORY` so the caller
    /// can retry its VRAM allocation (critical for pinned/RT/dedicated allocations).
    /// Returns the number of physical VRAM bytes reclaimed.
    pub fn emergency_reclaim_vram(&self, needed_bytes: u64) -> u64 {
        if needed_bytes == 0 || self.watchdog.is_tripped() {
            return 0;
        }
        let deferred_vram = self.drain_deferred_sub_backings();
        if deferred_vram >= needed_bytes {
            return deferred_vram;
        }
        let _gpu = self.gpu_serial.lock();
        let mut total_slabs = 0usize;

        // Fast path: reclaim any already-empty idle VRAM slabs first.
        {
            let mut st = self.state.lock();
            let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
            let EngineState {
                ref mut arena,
                ref tiering,
                ..
            } = *st;
            // SAFETY: device/fp valid; reclaim verifies pages are free and GPU-idle.
            let freed = unsafe {
                arena.reclaim_empty_vram_slabs(
                    self.migrator.device,
                    &self.migrator.fp,
                    tiering,
                    0,
                    cur_app,
                    cur_mig,
                )
            };
            total_slabs += freed;
        }
        if (total_slabs as u64).saturating_mul(SLAB_SIZE) >= needed_bytes {
            self.reclaimed_slabs
                .fetch_add(total_slabs as u64, Ordering::Relaxed);
            return (total_slabs as u64).saturating_mul(SLAB_SIZE);
        }

        // Up to 6 eviction + compaction rounds to empty enough whole 16 MiB VRAM slabs
        // (stops immediately once `needed_bytes` is reclaimed or no progress can be made).
        for round in 0..6u64 {
            if self.watchdog.is_tripped() {
                break;
            }
            let remaining =
                needed_bytes.saturating_sub((total_slabs as u64).saturating_mul(SLAB_SIZE));
            let want_pages = remaining
                .max(2 * SLAB_SIZE)
                .saturating_mul(round + 1)
                .div_ceil(PAGE_SIZE);
            let evict_moves = {
                let mut st = self.state.lock();
                if st.tiering.stats().vram_used == 0 {
                    Vec::new()
                } else {
                    let st = &mut *st;
                    let resources = &st.resources;
                    let g = self.submit_gate.lock();
                    st.tiering.evict_vram_pages_with_filter(want_pages, |id| {
                        match resources.get(&id) {
                            Some(sr) => match sr.kind {
                                SparseKind::Buffer { .. } => true,
                                SparseKind::Image2D { handle, .. } => {
                                    g.is_image_migratable(handle, self.migrator.transfer_family)
                                }
                            },
                            None => false,
                        }
                    })
                }
            };
            let mut last_m = 0u64;
            if !evict_moves.is_empty() {
                match self.execute_moves_pipelined(&evict_moves) {
                    Ok(m) => {
                        last_m = last_m.max(m);
                        let mut st = self.state.lock();
                        for mv in &evict_moves {
                            if let Some(r) = st.resources.get_mut(&mv.alloc) {
                                r.ready_mig_serial = r.ready_mig_serial.max(m);
                            }
                        }
                    }
                    Err((_, done)) => {
                        if done < evict_moves.len() {
                            let _ = self.state.lock().tiering.revert_moves(&evict_moves[done..]);
                        }
                    }
                }
            }

            // `execute_moves_pipelined` chunks arbitrarily large move lists into
            // `MAX_BATCH_MOVES` (64-page) batches, so compact enough pages to drain
            // multiple full 16 MiB (256-page) upper slabs in one round.
            let compact_budget = usize::try_from(want_pages.max(u64::from(PAGES_PER_SLAB) * 4))
                .unwrap_or(1024)
                .min(4096);
            let compact_moves = {
                let mut st = self.state.lock();
                let raw = st.tiering.compact_vram(PAGES_PER_SLAB, compact_budget);
                let (runnable, deferred) = {
                    let g = self.submit_gate.lock();
                    partition_migratable_moves(raw, |id| match st.resources.get(&id) {
                        Some(sr) => match sr.kind {
                            SparseKind::Buffer { .. } => true,
                            SparseKind::Image2D { handle, .. } => {
                                g.is_image_migratable(handle, self.migrator.transfer_family)
                            }
                        },
                        None => false,
                    })
                };
                if !deferred.is_empty() {
                    let _ = st.tiering.revert_moves(&deferred);
                }
                runnable
            };
            if !compact_moves.is_empty() {
                match self.execute_moves_pipelined(&compact_moves) {
                    Ok(m) => {
                        last_m = last_m.max(m);
                        let mut st = self.state.lock();
                        for mv in &compact_moves {
                            if let Some(r) = st.resources.get_mut(&mv.alloc) {
                                r.ready_mig_serial = r.ready_mig_serial.max(m);
                            }
                        }
                    }
                    Err((_, done)) => {
                        if done < compact_moves.len() {
                            let _ = self
                                .state
                                .lock()
                                .tiering
                                .revert_moves(&compact_moves[done..]);
                        }
                    }
                }
            }

            if last_m > 0 {
                let _ = self.migrator.wait_mig_guarded(last_m, &self.watchdog);
            }

            let freed = {
                let mut st = self.state.lock();
                let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
                let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
                let EngineState {
                    ref mut arena,
                    ref tiering,
                    ..
                } = *st;
                // SAFETY: device/fp valid; reclaim verifies pages are free and GPU-idle.
                unsafe {
                    arena.reclaim_empty_vram_slabs(
                        self.migrator.device,
                        &self.migrator.fp,
                        tiering,
                        0,
                        cur_app,
                        cur_mig,
                    )
                }
            };
            total_slabs += freed;
            if (total_slabs as u64).saturating_mul(SLAB_SIZE) >= needed_bytes
                || (evict_moves.is_empty() && compact_moves.is_empty() && freed == 0)
            {
                break;
            }
        }

        let freed_bytes = (total_slabs as u64)
            .saturating_mul(SLAB_SIZE)
            .saturating_add(deferred_vram);
        if total_slabs > 0 {
            self.reclaimed_slabs
                .fetch_add(total_slabs as u64, Ordering::Relaxed);
            log::info!(
                "emergency VRAM reclaim freed {} MiB ({total_slabs} slab(s)) for {} MiB request",
                freed_bytes >> 20,
                needed_bytes.div_ceil(1 << 20),
            );
        }
        freed_bytes
    }

    /// Allocates real driver memory (preferring host RAM when `prefer_host` and
    /// `allow_host_spill` and `req_type_bits` permit it), returning `(handle, actual_mem_type, in_vram)`.
    #[allow(clippy::too_many_arguments)]
    fn alloc_driver_backing(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        size: u64,
        req_type_bits: u32,
        orig_mem_type: u32,
        alloc_flags: vk::MemoryAllocateFlags,
        prefer_host: bool,
        allow_host_spill: bool,
    ) -> Result<(vk::DeviceMemory, u32, bool), vk::Result> {
        let host_type_opt = tier.pick_host_type_for_bits(req_type_bits);
        let vram_heap = tier.vram_heaps().first().copied().unwrap_or(0);
        // Never back `DEVICE_ADDRESS` (BDA / Ray Tracing / Lumen) allocations
        // with `VK_EXT_external_memory_host` imported host pointers.
        let allow_huge_import = !alloc_flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS);

        let try_host_alloc = |host_type: u32| -> Option<(vk::DeviceMemory, u32)> {
            if allow_huge_import && (tier.host_visible_mask() & (1u32 << host_type)) != 0 {
                if let Some(imp) = tier.huge_importer() {
                    if let Some((huge_mem, chosen_type)) = unsafe {
                        imp.try_alloc(
                            device,
                            fp,
                            size,
                            req_type_bits,
                            tier.host_visible_mask(),
                            host_type,
                            alloc_flags,
                        )
                    } {
                        return Some((huge_mem, chosen_type));
                    }
                }
            }
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(alloc_flags);
            let mut hinfo = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(host_type);
            if !alloc_flags.is_empty() {
                hinfo = hinfo.push_next(&mut flags_info);
            }
            let mut out = vk::DeviceMemory::null();
            // SAFETY: `hinfo` and `flags_info` live for the call.
            let r = unsafe { (fp.allocate_memory)(device, &hinfo, std::ptr::null(), &mut out) };
            (r == vk::Result::SUCCESS).then_some((out, host_type))
        };

        if prefer_host && allow_host_spill {
            if let Some(host_type) = host_type_opt {
                if tier.host_reserve(size) {
                    if let Some((real, actual_host)) = try_host_alloc(host_type) {
                        tier.commit(vk::Handle::as_raw(real), size, crate::tier::Pool::Host);
                        log::debug!(
                            "spilled non-sparse {} KiB to host memory type {actual_host}",
                            size >> 10
                        );
                        return Ok((real, actual_host, false));
                    }
                    tier.host_release(size);
                }
            }
        }

        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(alloc_flags);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(orig_mem_type);
        if !alloc_flags.is_empty() {
            info = info.push_next(&mut flags_info);
        }
        let mut real = vk::DeviceMemory::null();
        // SAFETY: `info` and `flags_info` live for the call.
        let mut r = unsafe { (fp.allocate_memory)(device, &info, std::ptr::null(), &mut real) };
        if r == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY && self.emergency_reclaim_vram(size) > 0 {
            // SAFETY: retrying VRAM allocation after synchronously reclaiming empty sparse slabs.
            r = unsafe { (fp.allocate_memory)(device, &info, std::ptr::null(), &mut real) };
        }
        if r == vk::Result::SUCCESS {
            tier.force_vram(vram_heap, size);
            tier.commit(
                vk::Handle::as_raw(real),
                size,
                crate::tier::Pool::Vram(vram_heap),
            );
            return Ok((real, orig_mem_type, true));
        }

        if r == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY && allow_host_spill {
            if let Some(host_type) = host_type_opt {
                // Real VRAM OOM already happened: bypass the soft host pool cap so the
                // OS/driver can satisfy the spill instead of crashing the app.
                tier.force_host(size);
                if let Some((spilled, actual_host)) = try_host_alloc(host_type) {
                    tier.commit(vk::Handle::as_raw(spilled), size, crate::tier::Pool::Host);
                    log::info!(
                        "spilled non-sparse {} KiB to host memory type {actual_host} (after OOM)",
                        size >> 10
                    );
                    return Ok((spilled, actual_host, false));
                }
                tier.host_release(size);
            }
        }

        Err(r)
    }

    /// Pre-scans a batched `vkBindBufferMemory2` or `vkBindImageMemory2` call for
    /// overlapping non-sparse `vmem` byte intervals (or aliasing images) so the
    /// parent `VirtualMem` switches to `force_real_backing` before the first
    /// resource in the batch is materialized.
    pub fn precheck_batch_aliasing(&self, vmem_ranges: &[(u64, u64, u64, bool)]) {
        if vmem_ranges.is_empty() {
            return;
        }
        let mut by_vmem: HashMap<u64, (bool, Vec<(u64, u64)>)> = HashMap::new();
        for &(vmem_raw, off, sz, explicit_alias) in vmem_ranges {
            if !resource::is_vmem(vmem_raw) {
                continue;
            }
            let entry = by_vmem
                .entry(vmem_raw)
                .or_insert_with(|| (false, Vec::new()));
            entry.0 |= explicit_alias;
            entry.1.push((off, sz));
        }
        if by_vmem.is_empty() {
            return;
        }
        let mut st = self.state.lock();
        for (vmem_raw, (explicit_alias, mut ranges)) in by_vmem {
            let existing_ranges: Vec<(u64, u64)> = st
                .vmems
                .get(&vmem_raw)
                .map(|vm| {
                    vm.sub_backing_ids
                        .iter()
                        .filter_map(|id| {
                            st.sub_backings.get(id).map(|sb| (sb.vmem_offset, sb.size))
                        })
                        .collect()
                })
                .unwrap_or_default();
            ranges.extend(existing_ranges);
            if explicit_alias || resource::has_overlapping_ranges(&ranges) {
                if let Some(vm) = st.vmems.get_mut(&vmem_raw) {
                    vm.force_real_backing = true;
                }
            }
        }
    }

    /// Ensures a virtual `VkDeviceMemory` passed to an application's own
    /// `vkQueueBindSparse` call has a full-size driver `real_backing` compatible
    /// with `req_type_bits`, returning the real `VkDeviceMemory` handle.
    pub fn materialize_for_external_sparse(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        memory: vk::DeviceMemory,
        req_type_bits: u32,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let mem_raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(mem_raw) {
            return Ok(memory);
        }
        let (vm_size, mem_type, alloc_flags, vram_used_bytes, vram_cap_bytes) = {
            let mut st = self.state.lock();
            let vram_used = st
                .pinned_vram_bytes
                .saturating_add(st.tiering.stats().vram_used.saturating_mul(PAGE_SIZE));
            let vram_cap = st.vram_limit_pages.saturating_mul(PAGE_SIZE);
            let vm = st
                .vmems
                .get_mut(&mem_raw)
                .ok_or(vk::Result::ERROR_UNKNOWN)?;
            vm.force_real_backing = true;
            if let Some((real, actual_type)) = vm.real_backing {
                if req_type_bits == 0 || (req_type_bits & (1u32 << actual_type)) != 0 {
                    return Ok(real);
                }
            }
            (
                vm.size.max(1),
                vm.memory_type_index,
                vm.alloc_flags,
                vram_used,
                vram_cap,
            )
        };
        let eff_bits = if req_type_bits == 0 {
            u32::MAX
        } else {
            req_type_bits
        };
        let vram_critical = alloc_flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
            || (eff_bits & (1u32 << tier.fallback_type())) == 0;
        if vram_critical {
            self.evict_for_vram_need(vm_size);
        }
        let prefer_host =
            !vram_critical && vram_used_bytes.saturating_add(vm_size) > vram_cap_bytes;
        let (real, actual_type, in_vram) = self.alloc_driver_backing(
            device,
            fp,
            tier,
            vm_size,
            eff_bits,
            mem_type,
            alloc_flags,
            prefer_host,
            true,
        )?;
        let mut duplicate = None;
        let winning = {
            let mut st = self.state.lock();
            if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                if let Some((existing, existing_type)) = vm.real_backing {
                    if (eff_bits & (1u32 << existing_type)) != 0 {
                        duplicate = Some(real);
                        existing
                    } else {
                        real
                    }
                } else {
                    vm.real_backing = Some((real, actual_type));
                    if in_vram {
                        st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(vm_size);
                        st.recompute_limits();
                    }
                    real
                }
            } else {
                duplicate = Some(real);
                real
            }
        };
        if let Some(dup) = duplicate {
            let raw_dup = vk::Handle::as_raw(dup);
            tier.release_handle(raw_dup);
            // SAFETY: `dup` was never exposed to the application.
            unsafe {
                (fp.free_memory)(device, dup, std::ptr::null());
                tier.post_free_driver_memory(raw_dup);
            }
        }
        Ok(winning)
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_non_sparse(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        is_buffer: bool,
        raw_res: u64,
        mem_raw: u64,
        offset: vk::DeviceSize,
        req: vk::MemoryRequirements,
        is_aliasing: bool,
    ) -> Result<(vk::DeviceMemory, vk::DeviceSize), vk::Result> {
        let sub_size = req.size.max(1);
        let (vm_size, mem_type, alloc_flags, use_real_backing, is_vram_only) = {
            let mut st = self.state.lock();
            let is_vram_only = if is_buffer {
                st.rt_vram_only_buffers.contains(&raw_res)
            } else {
                st.vram_only_images.contains(&raw_res)
            };
            let (vm_size, mem_type, alloc_flags, force_real, real_backing, sub_ids, no_sparse) = {
                let vm = st.vmems.get(&mem_raw).ok_or(vk::Result::ERROR_UNKNOWN)?;
                (
                    vm.size,
                    vm.memory_type_index,
                    vm.alloc_flags,
                    vm.force_real_backing,
                    vm.real_backing,
                    vm.sub_backing_ids.clone(),
                    vm.bound_allocs.is_empty(),
                )
            };
            if let Some((real, actual_type)) = real_backing {
                let type_ok =
                    actual_type < 32 && (req.memory_type_bits & (1u32 << actual_type)) != 0;
                if type_ok && offset.saturating_add(req.size) <= vm_size {
                    return Ok((real, offset));
                }
            }

            // Check whether `[offset, offset + req.size)` lies completely inside an
            // existing compatible `SubBacking` on this `vmem` (handles sequential
            // D3D12 `CreatePlacedResource` buffer/image aliasing where a larger or
            // equal-sized container resource was bound first).
            let mut contained_match = None;
            let mut overlaps_existing = false;
            for &sub_id in &sub_ids {
                let Some(sb) = st.sub_backings.get(&sub_id) else {
                    continue;
                };
                if resource::range_contains(sb.vmem_offset, sb.size, offset, req.size) {
                    let rel_off = offset - sb.vmem_offset;
                    let align_ok = req.alignment <= 1 || rel_off % req.alignment == 0;
                    let type_ok = sb.memory_type_index < 32
                        && (req.memory_type_bits & (1u32 << sb.memory_type_index)) != 0;
                    if align_ok && type_ok {
                        contained_match = Some((sub_id, sb.memory, rel_off));
                        break;
                    }
                }
                if resource::ranges_overlap(sb.vmem_offset, sb.size, offset, req.size) {
                    overlaps_existing = true;
                }
            }
            if let Some((sub_id, shared_mem, rel_off)) = contained_match {
                let key = (is_buffer, raw_res);
                if let Some(prev_id) = st.owner_to_sub_backing.insert(key, sub_id) {
                    if prev_id != sub_id {
                        if let Some(prev_sb) = st.sub_backings.get_mut(&prev_id) {
                            prev_sb.owners.retain(|&k| k != key);
                        }
                    }
                }
                if let Some(sb) = st.sub_backings.get_mut(&sub_id) {
                    if !sb.owners.contains(&key) {
                        sb.owners.push(key);
                    }
                }
                return Ok((shared_mem, rel_off));
            }

            // Full-coverage single-resource binds (e.g. VKD3D-Proton `ID3D12Heap`
            // full-heap buffers or dedicated `vmem`s) populate `real_backing`
            // directly at zero extra memory cost so subsequent placed buffers/images
            // at arbitrary offsets share the exact same backing.
            let covers_entire_vmem =
                offset == 0 && req.size >= vm_size && no_sparse && sub_ids.is_empty();
            if is_aliasing || overlaps_existing {
                if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                    vm.force_real_backing = true;
                }
            }
            let use_real = is_aliasing || force_real || overlaps_existing || covers_entire_vmem;
            let full_bytes = vm_size.max(offset.saturating_add(sub_size));
            (full_bytes, mem_type, alloc_flags, use_real, is_vram_only)
        };

        // For VRAM-critical non-sparse resources (optimal images/attachments and
        // BDA / Ray Tracing / FSR FrameGen / Lumen / Nanite buffers), evict cold
        // sparse textures from VRAM first and never proactively spill them to host RAM.
        let vram_critical = !is_buffer
            || is_vram_only
            || alloc_flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
            || (req.memory_type_bits & (1u32 << tier.fallback_type())) == 0;
        let allow_host_spill = !is_vram_only;
        let target_bytes = if use_real_backing { vm_size } else { sub_size };
        if vram_critical {
            self.evict_for_vram_need(target_bytes);
        }

        let (vram_used_bytes, vram_cap_bytes) = {
            let st = self.state.lock();
            let vram_used_bytes = st
                .pinned_vram_bytes
                .saturating_add(st.tiering.stats().vram_used.saturating_mul(PAGE_SIZE));
            let vram_cap_bytes = st.vram_limit_pages.saturating_mul(PAGE_SIZE);
            (vram_used_bytes, vram_cap_bytes)
        };

        if use_real_backing {
            let prefer_host =
                !vram_critical && vram_used_bytes.saturating_add(vm_size) > vram_cap_bytes;
            let (real, actual_type, in_vram) = self.alloc_driver_backing(
                device,
                fp,
                tier,
                vm_size,
                req.memory_type_bits,
                mem_type,
                alloc_flags,
                prefer_host,
                allow_host_spill,
            )?;
            let mut duplicate = None;
            let mut use_sub = false;
            let winning = {
                let mut st = self.state.lock();
                let has_vm = st.vmems.contains_key(&mem_raw);
                if has_vm {
                    let existing_opt = st.vmems.get(&mem_raw).and_then(|vm| vm.real_backing);
                    if let Some((existing, existing_type)) = existing_opt {
                        if existing_type < 32
                            && (req.memory_type_bits & (1u32 << existing_type)) != 0
                        {
                            duplicate = Some(real);
                            existing
                        } else {
                            // Existing backing has an incompatible memory type; keep ours as a SubBacking.
                            use_sub = true;
                            let sub_id = st.next_sub_backing_id;
                            st.next_sub_backing_id = st.next_sub_backing_id.saturating_add(1);
                            let key = (is_buffer, raw_res);
                            if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                                vm.sub_backing_ids.push(sub_id);
                            }
                            st.owner_to_sub_backing.insert(key, sub_id);
                            st.sub_backings.insert(
                                sub_id,
                                SubBacking {
                                    memory: real,
                                    memory_type_index: actual_type,
                                    vmem_offset: 0,
                                    size: vm_size,
                                    in_vram,
                                    vmem_handle: mem_raw,
                                    owners: vec![key],
                                },
                            );
                            if in_vram {
                                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(vm_size);
                                st.recompute_limits();
                            }
                            real
                        }
                    } else {
                        if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                            vm.real_backing = Some((real, actual_type));
                            vm.size = vm.size.max(vm_size);
                        }
                        if in_vram {
                            st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(vm_size);
                            st.recompute_limits();
                        }
                        real
                    }
                } else {
                    duplicate = Some(real);
                    real
                }
            };
            if let Some(dup) = duplicate {
                let raw_dup = vk::Handle::as_raw(dup);
                tier.release_handle(raw_dup);
                // SAFETY: `dup` was never exposed to the application.
                unsafe {
                    (fp.free_memory)(device, dup, std::ptr::null());
                    tier.post_free_driver_memory(raw_dup);
                }
            }
            return Ok((winning, if use_sub { 0 } else { offset }));
        }

        // Non-aliasing non-sparse resource sharing a sub-allocator `vmem`: allocate
        // an exact-sized `SubBacking` bound at offset 0 so sparse textures in the
        // same `vmem` chunk are never double-allocated.
        let prefer_host =
            !vram_critical && vram_used_bytes.saturating_add(sub_size) > vram_cap_bytes;
        let (real, actual_type, in_vram) = self.alloc_driver_backing(
            device,
            fp,
            tier,
            sub_size,
            req.memory_type_bits,
            mem_type,
            alloc_flags,
            prefer_host,
            allow_host_spill,
        )?;
        let (orphan, prev_freed) = {
            let mut st = self.state.lock();
            if st.vmems.contains_key(&mem_raw) {
                let sub_id = st.next_sub_backing_id;
                st.next_sub_backing_id = st.next_sub_backing_id.saturating_add(1);
                let key = (is_buffer, raw_res);
                let mut prev_to_free = None;
                if let Some(old_id) = st.owner_to_sub_backing.insert(key, sub_id) {
                    let empty = if let Some(old_sb) = st.sub_backings.get_mut(&old_id) {
                        old_sb.owners.retain(|&k| k != key);
                        old_sb.owners.is_empty()
                    } else {
                        false
                    };
                    if empty {
                        if let Some(old_sb) = st.sub_backings.remove(&old_id) {
                            if let Some(old_vm) = st.vmems.get_mut(&old_sb.vmem_handle) {
                                old_vm.sub_backing_ids.retain(|&id| id != old_id);
                            }
                            if old_sb.in_vram {
                                st.pinned_vram_bytes =
                                    st.pinned_vram_bytes.saturating_sub(old_sb.size);
                            }
                            prev_to_free = Some(old_sb.memory);
                        }
                    }
                }
                if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                    vm.sub_backing_ids.push(sub_id);
                }
                st.sub_backings.insert(
                    sub_id,
                    SubBacking {
                        memory: real,
                        memory_type_index: actual_type,
                        vmem_offset: offset,
                        size: sub_size,
                        in_vram,
                        vmem_handle: mem_raw,
                        owners: vec![key],
                    },
                );
                if in_vram {
                    st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(sub_size);
                }
                st.recompute_limits();
                (None, prev_to_free)
            } else {
                (Some(real), None)
            }
        };
        if let Some(old) = prev_freed {
            let raw_old = vk::Handle::as_raw(old);
            tier.release_handle(raw_old);
            // SAFETY: unreferenced previous sub-backing handle.
            unsafe {
                (fp.free_memory)(device, old, std::ptr::null());
                tier.post_free_driver_memory(raw_old);
            }
        }
        if let Some(orph) = orphan {
            let raw_orph = vk::Handle::as_raw(orph);
            tier.release_handle(raw_orph);
            // SAFETY: `vmem` was concurrently freed; `orph` was never exposed.
            unsafe {
                (fp.free_memory)(device, orph, std::ptr::null());
                tier.post_free_driver_memory(raw_orph);
            }
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        Ok((real, 0))
    }

    /// Cleans up sparse state when a buffer or image is about to be destroyed.
    pub fn on_destroy_resource(&self, is_buffer: bool, raw: u64) {
        let (wait_mig, mip_tail) = {
            let mut st = self.state.lock();
            if is_buffer {
                if st.pending_buffers.remove(&raw).is_some() {
                    return;
                }
            } else if st.pending_images.remove(&raw).is_some() {
                self.submit_gate.lock().image_states.remove(&raw);
                return;
            }
            let alloc_opt = if is_buffer {
                st.buffer_to_alloc.remove(&raw)
            } else {
                st.image_to_alloc.remove(&raw)
            };
            let Some(alloc_id) = alloc_opt else {
                return;
            };
            let (wait_app, wait_mig) = {
                let mut g = self.submit_gate.lock();
                if is_buffer {
                    g.buffer_to_alloc.remove(&raw);
                } else {
                    g.image_to_alloc.remove(&raw);
                    g.image_states.remove(&raw);
                    g.pending_desc_images.remove(&raw);
                }
                g.desc_exposed_allocs.remove(&alloc_id);
                let s = g.sync.remove(&alloc_id).unwrap_or_default();
                (s.last_submitted_serial, s.ready_mig_serial)
            };
            if let Ok(a) = st.tiering.allocation(alloc_id) {
                let pages = a.pages.clone();
                for p in pages {
                    st.arena.mark_busy(p.pool, p.page, wait_app, wait_mig);
                }
            }
            let _ = st.tiering.free(alloc_id);
            let mut tail = None;
            if let Some(sr) = st.resources.remove(&alloc_id) {
                if let SparseKind::Image2D {
                    mip_tail_memory, ..
                } = sr.kind
                {
                    tail = mip_tail_memory;
                }
                if let Some(vmh) = sr.vmem_handle {
                    if let Some(vm) = st.vmems.get_mut(&vmh) {
                        vm.bound_allocs.retain(|&id| id != alloc_id);
                    }
                }
            }
            if let Some(bytes) = st.mip_tail_bytes.remove(&alloc_id) {
                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(bytes);
                st.recompute_limits();
            }
            (wait_mig, tail)
        };
        if wait_mig > 0 && !self.watchdog.is_device_lost() {
            let _ = self.migrator.wait_mig_guarded(wait_mig, &self.watchdog);
        }
        if let Some(mem) = mip_tail {
            if self.watchdog.is_tripped() {
                self.state.lock().deferred_mip_tails.push(mem);
            } else {
                unsafe {
                    (self.migrator.fp.free_memory)(self.migrator.device, mem, std::ptr::null());
                }
            }
        }
    }

    /// Releases a destroyed resource's reference to any `SubBacking`, freeing
    /// the underlying driver memory once its last owner is destroyed.
    pub fn free_sub_backing(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        is_buffer: bool,
        raw: u64,
    ) {
        let removed = {
            let mut st = self.state.lock();
            if is_buffer {
                st.rt_vram_only_buffers.remove(&raw);
            } else {
                st.aliasing_images.remove(&raw);
                st.vram_only_images.remove(&raw);
            }
            let key = (is_buffer, raw);
            let Some(sub_id) = st.owner_to_sub_backing.remove(&key) else {
                return;
            };
            let (empty, vmem_handle) = if let Some(sb) = st.sub_backings.get_mut(&sub_id) {
                sb.owners.retain(|&k| k != key);
                (sb.owners.is_empty(), Some(sb.vmem_handle))
            } else {
                (false, None)
            };
            // Defer freeing `DEVICE_ADDRESS` sub-backings until `app_timeline`
            // passes the current submit serial so in-flight GPU `VkDeviceAddress`
            // reads finish safely without leaking VRAM until `vkFreeMemory(vmem)`.
            let defer_until_gpu_idle = vmem_handle.is_some_and(|vh| {
                st.vmems.get(&vh).is_some_and(|vm| {
                    vm.alloc_flags
                        .contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
                })
            });
            if empty {
                let sb = st.sub_backings.remove(&sub_id);
                if let Some(ref sb) = sb {
                    if let Some(vm) = st.vmems.get_mut(&sb.vmem_handle) {
                        vm.sub_backing_ids.retain(|&id| id != sub_id);
                    }
                    if defer_until_gpu_idle {
                        let serial = self.submit_gate.lock().app_serial;
                        st.deferred_sub_backings
                            .push((sb.memory, sb.size, serial, sb.in_vram));
                    } else if sb.in_vram {
                        st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(sb.size);
                        st.recompute_limits();
                    }
                }
                if defer_until_gpu_idle {
                    None
                } else {
                    sb
                }
            } else {
                None
            }
        };
        if let Some(sb) = removed {
            let raw_sb = vk::Handle::as_raw(sb.memory);
            tier.release_handle(raw_sb);
            // SAFETY: last resource owning this `SubBacking` was just destroyed by the driver.
            unsafe {
                (fp.free_memory)(device, sb.memory, std::ptr::null());
                tier.post_free_driver_memory(raw_sb);
            }
        }
        self.drain_deferred_sub_backings();
    }

    /// Handles `vkFreeMemory` for a virtual handle. Returns `true` if handled.
    pub fn free_memory(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        memory: vk::DeviceMemory,
        alloc: *const vk::AllocationCallbacks<'_>,
    ) -> bool {
        let raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(raw) {
            return false;
        }
        let (real_backing, vm_size, subs) = {
            let mut st = self.state.lock();
            let Some(vm) = st.vmems.remove(&raw) else {
                return true;
            };
            let mut subs = Vec::with_capacity(vm.sub_backing_ids.len());
            let mut freed_vram = 0u64;
            for sub_id in vm.sub_backing_ids {
                if let Some(sb) = st.sub_backings.remove(&sub_id) {
                    for owner in sb.owners {
                        st.owner_to_sub_backing.remove(&owner);
                    }
                    if sb.in_vram {
                        freed_vram = freed_vram.saturating_add(sb.size);
                    }
                    subs.push(sb.memory);
                }
            }
            if freed_vram > 0 {
                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(freed_vram);
                st.recompute_limits();
            }
            (vm.real_backing.map(|(m, _)| m), vm.size, subs)
        };
        if let Some(real) = real_backing {
            let real_raw = vk::Handle::as_raw(real);
            if let Some(crate::tier::Pool::Vram(_)) = tier.pool_of(real_raw) {
                let mut st = self.state.lock();
                st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(vm_size);
                st.recompute_limits();
            }
            tier.release_handle(real_raw);
            // SAFETY: app is freeing the owning `vmem`.
            unsafe {
                (fp.free_memory)(device, real, alloc);
                tier.post_free_driver_memory(real_raw);
            }
        }
        for sub_mem in subs {
            let raw_sub = vk::Handle::as_raw(sub_mem);
            tier.release_handle(raw_sub);
            // SAFETY: app is freeing the owning `vmem`.
            unsafe {
                (fp.free_memory)(device, sub_mem, std::ptr::null());
                tier.post_free_driver_memory(raw_sub);
            }
        }
        true
    }

    /// Returns committed byte count for a virtual handle, if `memory` is `vmem`.
    #[must_use]
    pub fn memory_commitment(&self, memory: vk::DeviceMemory) -> Option<u64> {
        let raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(raw) {
            return None;
        }
        Some(self.state.lock().vmems.get(&raw).map_or(0, |v| v.size))
    }

    /// Records that `raw_image` was written into a `VK_EXT_descriptor_buffer`
    /// via `vkGetDescriptorEXT`, exposing it for scoped bindless sync and LRU touch.
    pub fn note_descriptor_image(&self, raw_image: u64) {
        let mut g = self.submit_gate.lock();
        g.observed_get_descriptor = true;
        if let Some(&alloc_id) = g.image_to_alloc.get(&raw_image) {
            g.desc_exposed_allocs.insert(alloc_id);
            if g.pending_desc_touches.len() < 4096 && !g.pending_desc_touches.contains(&alloc_id) {
                g.pending_desc_touches.push(alloc_id);
            }
        } else {
            g.pending_desc_images.insert(raw_image);
        }
    }

    fn record_submit_state(
        &self,
        g: &mut SubmitGate,
        queue: vk::Queue,
        access: &SubmitAccess,
    ) -> (u64, u64, Vec<AllocId>) {
        let submit_family = g.queue_families.get(&vk::Handle::as_raw(queue)).copied();
        for tr in &access.image_layouts {
            if let Some(img_state) = g.image_states.get_mut(&tr.image) {
                img_state.apply_transition(tr, submit_family);
            }
        }
        let mut touched_set = Vec::new();
        for &b in &access.buffers {
            if let Some(&id) = g.buffer_to_alloc.get(&b) {
                touched_set.push(id);
            }
        }
        for &i in &access.images {
            if let Some(img_state) = g.image_states.get_mut(&i) {
                if img_state.exclusive && img_state.owner_queue_family.is_none() {
                    img_state.owner_queue_family = submit_family;
                }
            }
            if let Some(&id) = g.image_to_alloc.get(&i) {
                touched_set.push(id);
            }
        }
        let desc_buf_sync = self.has_descriptor_buffer && access.uses_descriptor_buffer;
        if desc_buf_sync && !g.pending_desc_touches.is_empty() {
            for id in g.pending_desc_touches.drain(..) {
                if !touched_set.contains(&id) {
                    touched_set.push(id);
                }
            }
        }
        let (_, needed_mig) = if desc_buf_sync {
            if g.observed_get_descriptor {
                let mut max_m = 0u64;
                for &id in g.desc_exposed_allocs.iter().chain(touched_set.iter()) {
                    if let Some(s) = g.sync.get(&id) {
                        max_m = max_m.max(s.ready_mig_serial);
                    }
                }
                (0, max_m)
            } else {
                let m = g
                    .sync
                    .values()
                    .map(|s| s.ready_mig_serial)
                    .max()
                    .unwrap_or(0);
                (0, m)
            }
        } else {
            g.wait_serials(&touched_set)
        };
        g.app_serial += 1;
        let serial = g.app_serial;
        if desc_buf_sync {
            if g.observed_get_descriptor {
                for &id in &g.desc_exposed_allocs {
                    g.sync.entry(id).or_default().last_submitted_serial = serial;
                }
                for &id in &touched_set {
                    g.sync.entry(id).or_default().last_submitted_serial = serial;
                }
            } else {
                for s in g.sync.values_mut() {
                    s.last_submitted_serial = serial;
                }
            }
        } else {
            for &id in &touched_set {
                g.sync.entry(id).or_default().last_submitted_serial = serial;
            }
        }
        (serial, needed_mig, touched_set)
    }

    fn notify_worker(&self, app_serial: u64, touched: Vec<AllocId>, uses_descriptor_buffer: bool) {
        // Wake the worker on every sparse touch, on descriptor-buffer submits,
        // and periodically on non-sparse submits so dynamic budget polling,
        // watermark trimming, and slab reclamation never starve.
        let should_notify = !touched.is_empty()
            || (self.has_descriptor_buffer && uses_descriptor_buffer)
            || app_serial % 8 == 0;
        if should_notify && !self.watchdog.is_tripped() {
            if let Some(tx) = self.worker_tx.lock().as_ref() {
                let _ = tx.send(WorkerMsg::Submit {
                    serial: app_serial,
                    touched,
                });
            }
        }
    }

    /// Wraps `vkQueueSubmit` with spec-compliant timeline waits injected into
    /// each non-empty `VkSubmitInfo` batch and a trailing `app_timeline` signal,
    /// then notifies the background worker.
    ///
    /// # Safety
    /// Caller passes valid `vkQueueSubmit` arguments.
    pub unsafe fn wrap_queue_submit(
        &self,
        next: vk::PFN_vkQueueSubmit,
        queue: vk::Queue,
        count: u32,
        submits: *const vk::SubmitInfo<'_>,
        fence: vk::Fence,
        access: &SubmitAccess,
    ) -> vk::Result {
        let (app_serial, touched) = {
            let mut g = self.submit_gate.lock();
            let (serial, needed_mig, touched_set) = self.record_submit_state(&mut g, queue, access);
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
            log::trace!(
                "wrap_queue_submit: serial={serial}, touched={}, needed_mig={needed_mig}(cur={cur_mig})",
                touched_set.len()
            );

            let orig = if submits.is_null() || count == 0 {
                &[]
            } else {
                // SAFETY: caller guarantees `count` valid `VkSubmitInfo` elements.
                unsafe { std::slice::from_raw_parts(submits, count as usize) }
            };

            let mut need_gpu_wait = needed_mig > cur_mig;
            if need_gpu_wait {
                let has_deep_tl = orig.iter().any(|s| {
                    s.command_buffer_count > 0
                        && matches!(
                            unsafe { find_timeline_info(s.p_next) },
                            TimelineChainPos::Deep
                        )
                });
                if has_deep_tl {
                    // Existing `VkTimelineSemaphoreSubmitInfo` is nested past node 0 in `pNext`;
                    // finish the migration wait on CPU to avoid mutating caller `pNext` chains.
                    // Safe under `submit_gate`: `needed_mig` and every `app_timeline` serial it
                    // depends on were already submitted to the GPU.
                    let _ = self.migrator.wait_mig_guarded(needed_mig, &self.watchdog);
                    need_gpu_wait = false;
                }
            }

            // Pass 1: build fixed-address storage for patched wait arrays and timeline chains.
            let mut storage: Vec<Option<SubmitWaitStorage>> = Vec::with_capacity(orig.len());
            if need_gpu_wait {
                for s in orig {
                    if s.command_buffer_count == 0 {
                        storage.push(None);
                        continue;
                    }
                    let orig_wait_count = s.wait_semaphore_count as usize;
                    let mut sems = Vec::with_capacity(orig_wait_count + 1);
                    let mut stages = Vec::with_capacity(orig_wait_count + 1);
                    if orig_wait_count > 0 && !s.p_wait_semaphores.is_null() {
                        // SAFETY: caller provides `orig_wait_count` wait semaphores.
                        sems.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(s.p_wait_semaphores, orig_wait_count)
                        });
                    }
                    if orig_wait_count > 0 && !s.p_wait_dst_stage_mask.is_null() {
                        // SAFETY: caller provides `orig_wait_count` stage masks.
                        stages.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(s.p_wait_dst_stage_mask, orig_wait_count)
                        });
                    }
                    sems.push(self.migrator.mig_timeline);
                    stages.push(vk::PipelineStageFlags::ALL_COMMANDS);

                    let mut vals = Vec::with_capacity(orig_wait_count + 1);
                    let mut tl = vk::TimelineSemaphoreSubmitInfo::default();
                    match unsafe { find_timeline_info(s.p_next) } {
                        TimelineChainPos::None => {
                            vals.resize(orig_wait_count, 0);
                            vals.push(needed_mig);
                            tl.p_next = s.p_next;
                        }
                        TimelineChainPos::Head(head_ptr) => {
                            // SAFETY: `head_ptr` matched `TIMELINE_SEMAPHORE_SUBMIT_INFO`.
                            let head = unsafe { &*head_ptr };
                            if head.wait_semaphore_value_count > 0
                                && !head.p_wait_semaphore_values.is_null()
                            {
                                let n =
                                    (head.wait_semaphore_value_count as usize).min(orig_wait_count);
                                // SAFETY: `n` valid wait values.
                                vals.extend_from_slice(unsafe {
                                    std::slice::from_raw_parts(head.p_wait_semaphore_values, n)
                                });
                            }
                            vals.resize(orig_wait_count, 0);
                            vals.push(needed_mig);
                            tl.p_next = head.p_next;
                            tl.signal_semaphore_value_count = head.signal_semaphore_value_count;
                            tl.p_signal_semaphore_values = head.p_signal_semaphore_values;
                        }
                        TimelineChainPos::Deep => unreachable!("handled above"),
                    }
                    storage.push(Some(SubmitWaitStorage {
                        sems,
                        stages,
                        vals,
                        tl,
                    }));
                }
            }

            // Pass 2: wire stable pointers from `storage` into `wrapped` (storage never reallocates).
            // If the application switches between multiple queues (e.g. Graphics + Async Compute),
            // chain the trailing `app_timeline` signal after `prev_app` to satisfy VUID-03242.
            let prev_app = serial.saturating_sub(1);
            let raw_queue = vk::Handle::as_raw(queue);
            let need_app_order = g.last_app_queue.is_some_and(|q| q != raw_queue)
                && prev_app > self.migrator.query_counter(self.migrator.app_timeline);
            let sig_wait_sems = [self.migrator.app_timeline];
            let sig_wait_vals = [prev_app];
            let sig_wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let sig_sems = [self.migrator.app_timeline];
            let sig_vals = [serial];
            let mut sig_tl =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
            if need_app_order {
                sig_tl = sig_tl.wait_semaphore_values(&sig_wait_vals);
            }
            let mut wrapped: Vec<vk::SubmitInfo<'_>> = Vec::with_capacity(orig.len() + 1);
            if need_gpu_wait {
                for (orig_s, slot_opt) in orig.iter().zip(storage.iter_mut()) {
                    if let Some(slot) = slot_opt {
                        slot.tl.wait_semaphore_value_count =
                            u32::try_from(slot.vals.len()).unwrap_or(0);
                        slot.tl.p_wait_semaphore_values = slot.vals.as_ptr();
                        let mut patched = *orig_s;
                        patched.p_next = std::ptr::from_ref(&slot.tl).cast();
                        patched.wait_semaphore_count = u32::try_from(slot.sems.len()).unwrap_or(0);
                        patched.p_wait_semaphores = slot.sems.as_ptr();
                        patched.p_wait_dst_stage_mask = slot.stages.as_ptr();
                        wrapped.push(patched);
                    } else {
                        wrapped.push(*orig_s);
                    }
                }
            } else {
                wrapped.extend_from_slice(orig);
            }
            let mut trail = vk::SubmitInfo::default()
                .push_next(&mut sig_tl)
                .signal_semaphores(&sig_sems);
            if need_app_order {
                trail = trail
                    .wait_semaphores(&sig_wait_sems)
                    .wait_dst_stage_mask(&sig_wait_stages);
            }
            wrapped.push(trail);

            // SAFETY: `storage`, `sig_*`, and `sig_tl` stay alive across `next`.
            let res = unsafe {
                next(
                    queue,
                    u32::try_from(wrapped.len()).unwrap_or(0),
                    wrapped.as_ptr(),
                    fence,
                )
            };
            drop(wrapped);
            drop(storage);
            if res == vk::Result::ERROR_DEVICE_LOST {
                self.watchdog.mark_device_lost("vkQueueSubmit");
                return res;
            }
            if res != vk::Result::SUCCESS {
                g.app_serial = prev_app;
                return res;
            }
            g.last_app_queue = Some(raw_queue);
            (serial, touched_set)
        };

        self.notify_worker(app_serial, touched, access.uses_descriptor_buffer);
        vk::Result::SUCCESS
    }

    /// Wraps `vkQueueSubmit2` / `KHR` with spec-compliant timeline waits injected
    /// into each non-empty `VkSubmitInfo2` batch and a trailing `app_timeline` signal.
    ///
    /// # Safety
    /// Caller passes valid `vkQueueSubmit2` arguments.
    pub unsafe fn wrap_queue_submit2(
        &self,
        next: vk::PFN_vkQueueSubmit2,
        queue: vk::Queue,
        count: u32,
        submits: *const vk::SubmitInfo2<'_>,
        fence: vk::Fence,
        access: &SubmitAccess,
    ) -> vk::Result {
        let (app_serial, touched) = {
            let mut g = self.submit_gate.lock();
            let (serial, needed_mig, touched_set) = self.record_submit_state(&mut g, queue, access);
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
            log::trace!(
                "wrap_queue_submit2: serial={serial}, touched={}, needed_mig={needed_mig}(cur={cur_mig})",
                touched_set.len()
            );

            let orig = if submits.is_null() || count == 0 {
                &[]
            } else {
                // SAFETY: caller guarantees `count` valid `VkSubmitInfo2` elements.
                unsafe { std::slice::from_raw_parts(submits, count as usize) }
            };

            let need_gpu_wait = needed_mig > cur_mig;
            let mut wait_storage: Vec<Option<Vec<vk::SemaphoreSubmitInfo<'_>>>> =
                Vec::with_capacity(orig.len());
            if need_gpu_wait {
                let mig_wait = vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.migrator.mig_timeline)
                    .value(needed_mig)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                for s in orig {
                    if s.command_buffer_info_count == 0 {
                        wait_storage.push(None);
                        continue;
                    }
                    let orig_n = s.wait_semaphore_info_count as usize;
                    let mut waits = Vec::with_capacity(orig_n + 1);
                    if orig_n > 0 && !s.p_wait_semaphore_infos.is_null() {
                        // SAFETY: caller provides `orig_n` valid wait semaphore infos.
                        waits.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(s.p_wait_semaphore_infos, orig_n)
                        });
                    }
                    waits.push(mig_wait);
                    wait_storage.push(Some(waits));
                }
            }

            let prev_app = serial.saturating_sub(1);
            let raw_queue = vk::Handle::as_raw(queue);
            let need_app_order = g.last_app_queue.is_some_and(|q| q != raw_queue)
                && prev_app > self.migrator.query_counter(self.migrator.app_timeline);
            let sig_wait_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.migrator.app_timeline)
                .value(prev_app)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let sig_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.migrator.app_timeline)
                .value(serial)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let mut wrapped: Vec<vk::SubmitInfo2<'_>> = Vec::with_capacity(orig.len() + 1);
            if need_gpu_wait {
                for (orig_s, waits_opt) in orig.iter().zip(wait_storage.iter()) {
                    if let Some(waits) = waits_opt {
                        let mut patched = *orig_s;
                        patched.wait_semaphore_info_count = u32::try_from(waits.len()).unwrap_or(0);
                        patched.p_wait_semaphore_infos = waits.as_ptr();
                        wrapped.push(patched);
                    } else {
                        wrapped.push(*orig_s);
                    }
                }
            } else {
                wrapped.extend_from_slice(orig);
            }
            let mut trail2 = vk::SubmitInfo2::default().signal_semaphore_infos(&sig_info);
            if need_app_order {
                trail2 = trail2.wait_semaphore_infos(&sig_wait_info);
            }
            wrapped.push(trail2);

            // SAFETY: `wait_storage`, `sig_wait_info`, and `sig_info` stay alive across `next`.
            let res = unsafe {
                next(
                    queue,
                    u32::try_from(wrapped.len()).unwrap_or(0),
                    wrapped.as_ptr(),
                    fence,
                )
            };
            drop(wrapped);
            drop(wait_storage);
            if res == vk::Result::ERROR_DEVICE_LOST {
                self.watchdog.mark_device_lost("vkQueueSubmit2");
                return res;
            }
            if res != vk::Result::SUCCESS {
                g.app_serial = prev_app;
                return res;
            }
            g.last_app_queue = Some(raw_queue);
            (serial, touched_set)
        };

        self.notify_worker(app_serial, touched, access.uses_descriptor_buffer);
        vk::Result::SUCCESS
    }

    /// Processes queued submits on the background worker thread and executes
    /// pipelined promotion/eviction batches, dynamic budget updates, upper-slab
    /// compaction, and empty VRAM/host slab reclamation.
    pub fn process_submits(&self, submits: &[(u64, Vec<AllocId>)]) {
        if self.watchdog.is_tripped() {
            return;
        }
        // Acquire Lock 0 (`gpu_serial`) so we can wait on ring slots without
        // holding Lock 1 (`state`).
        let _gpu = self.gpu_serial.lock();

        // Poll VK_EXT_memory_budget at most every 500 ms.
        self.maybe_refresh_budget();

        let moves = {
            let mut st = self.state.lock();
            for (serial, touched) in submits {
                if st.tiering.begin_submit(*serial).is_err() {
                    continue;
                }
                for &id in touched {
                    let _ = st.tiering.touch(id);
                }
            }
            let stats = st.tiering.stats();
            let high_pages = stats
                .vram_limit
                .saturating_mul(u64::from(self.high_watermark_pct))
                / 100;
            let budget = if stats.vram_used > high_pages {
                // Emergency over-budget drain: move up to 4x (64 MiB) per submit so
                // VRAM stays below physical saturation during sudden RT/scene spikes.
                REBALANCE_BUDGET * 4
            } else {
                self.pacer
                    .lock()
                    .available(REBALANCE_BUDGET, Instant::now())
            };
            if budget > 0 {
                let st = &mut *st;
                let resources = &st.resources;
                let g = self.submit_gate.lock();
                let planned =
                    st.tiering
                        .rebalance_with_filter(budget, |id| match resources.get(&id) {
                            Some(sr) => match sr.kind {
                                SparseKind::Buffer { .. } => true,
                                SparseKind::Image2D { handle, .. } => {
                                    g.is_image_migratable(handle, self.migrator.transfer_family)
                                }
                            },
                            None => false,
                        });
                if planned.is_empty() && stats.vram_used > high_pages {
                    static LAST_STALL: Mutex<Option<Instant>> = Mutex::new(None);
                    let now = Instant::now();
                    let mut last = LAST_STALL.lock();
                    if last.map_or(true, |t| now.duration_since(t) >= Duration::from_secs(10)) {
                        *last = Some(now);
                        drop(last);
                        let (mut tex_p, mut storage_p, mut qfot_p) = (0u64, 0u64, 0u64);
                        for (&id, sr) in resources {
                            let Ok(a) = st.tiering.allocation(id) else {
                                continue;
                            };
                            let vp = a
                                .pages
                                .iter()
                                .filter(|p| p.pool == vkpager_core::PoolId::Vram)
                                .count() as u64;
                            if vp == 0 {
                                continue;
                            }
                            if let SparseKind::Image2D {
                                handle, is_storage, ..
                            } = sr.kind
                            {
                                if !g.is_image_migratable(handle, self.migrator.transfer_family) {
                                    qfot_p += vp;
                                } else if is_storage {
                                    storage_p += vp;
                                } else {
                                    tex_p += vp;
                                }
                            }
                        }
                        let host_free = stats.host_limit.saturating_sub(stats.host_used);
                        log::info!(
                            "sparse eviction stalled ({}/{} MiB > high {} MiB): tex={} MiB, storage={} MiB, qfot_blocked={} MiB, host_free={} MiB",
                            stats.vram_used.saturating_mul(PAGE_SIZE) >> 20,
                            stats.vram_limit.saturating_mul(PAGE_SIZE) >> 20,
                            high_pages.saturating_mul(PAGE_SIZE) >> 20,
                            tex_p.saturating_mul(PAGE_SIZE) >> 20,
                            storage_p.saturating_mul(PAGE_SIZE) >> 20,
                            qfot_p.saturating_mul(PAGE_SIZE) >> 20,
                            host_free.saturating_mul(PAGE_SIZE) >> 20,
                        );
                    }
                }
                planned
            } else {
                Vec::new()
            }
        };

        let (last_m, executed) = match self.execute_moves_pipelined(&moves) {
            Ok(m) => (m, moves.len()),
            Err((e, done)) => {
                log::warn!("migration batch failed after {done} move(s): {e:?}");
                if done < moves.len() {
                    let _ = self.state.lock().tiering.revert_moves(&moves[done..]);
                }
                (0, done)
            }
        };
        if executed > 0 {
            self.pacer.lock().consume(executed, Instant::now());
        }

        if last_m > 0 && !self.watchdog.is_tripped() {
            let total_migrated = self.migrator.migrated_bytes.load(Ordering::Relaxed);
            let stats = {
                let mut st = self.state.lock();
                let stats = st.tiering.stats();
                log::debug!(
                    "sparse migration: {executed} page move(s); pages vram={}/{} host={}/{}; total {} MiB",
                    stats.vram_used,
                    stats.vram_limit,
                    stats.host_used,
                    stats.host_limit,
                    total_migrated >> 20,
                );
                for m in &moves[..executed] {
                    if let Some(r) = st.resources.get_mut(&m.alloc) {
                        r.ready_mig_serial = r.ready_mig_serial.max(last_m);
                    }
                }
                stats
            };
            let now = Instant::now();
            let mut progress = self.last_progress_log.lock();
            let delta = total_migrated.saturating_sub(progress.1);
            if delta > 0
                && now.saturating_duration_since(progress.0) >= std::time::Duration::from_secs(5)
            {
                *progress = (now, total_migrated);
                drop(progress);
                let (tier_vram, tier_host, _) = self.tier.usage();
                let sparse_vram = stats.vram_used.saturating_mul(PAGE_SIZE);
                let sparse_ram = stats.host_used.saturating_mul(PAGE_SIZE);
                let phys_vram = self.tier.phys_vram_bytes();
                let gpu_used = self
                    .tier
                    .external_vram_bytes()
                    .saturating_add(
                        self.tier
                            .driver_process_vram_bytes()
                            .max(sparse_vram.saturating_add(tier_vram)),
                    )
                    .min(phys_vram);
                log::info!(
                    "sparse status: gpu_vram={}/{} MiB (sparse={}/{} MiB), ram={}/{} MiB, migrated={} MiB (+{} MiB)",
                    gpu_used >> 20,
                    phys_vram >> 20,
                    sparse_vram >> 20,
                    stats.vram_limit.saturating_mul(PAGE_SIZE) >> 20,
                    sparse_ram.saturating_add(tier_host) >> 20,
                    stats.host_limit.saturating_mul(PAGE_SIZE).saturating_add(tier_host) >> 20,
                    total_migrated >> 20,
                    delta.div_ceil(1 << 20),
                );
            }
        }

        if self.watchdog.is_tripped() {
            return;
        }

        // Reclaim empty VRAM and host slabs even on quiet submits, and compact
        // upper VRAM slabs when physical slab footprint exceeds the target limit.
        let _ = self.drain_deferred_sub_backings();
        let compact_moves = {
            let mut st = self.state.lock();
            let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
            let stats = st.tiering.stats();
            let eff_vram_bytes = stats.vram_limit.saturating_mul(PAGE_SIZE);
            let target_vram_slabs =
                usize::try_from(eff_vram_bytes.div_ceil(SLAB_SIZE)).unwrap_or(0);
            if st.arena.vram_allocated_bytes() > eff_vram_bytes.saturating_add(SLAB_SIZE) {
                let EngineState {
                    ref mut arena,
                    ref tiering,
                    ..
                } = *st;
                // SAFETY: device/fp valid; reclaim checks range free and GPU idle.
                let freed = unsafe {
                    arena.reclaim_empty_vram_slabs(
                        self.migrator.device,
                        &self.migrator.fp,
                        tiering,
                        target_vram_slabs,
                        cur_app,
                        cur_mig,
                    )
                };
                if freed > 0 {
                    self.reclaimed_slabs
                        .fetch_add(freed as u64, Ordering::Relaxed);
                    log::debug!("reclaimed {freed} empty VRAM slab(s)");
                }
            }

            // Reclaim excess empty host slabs (keep 2 slabs hysteresis in normal
            // operation; drop hysteresis to 0 when system RAM is under pressure).
            let host_hysteresis = if self.host_ram_pressured.load(Ordering::Relaxed) {
                0
            } else {
                2
            };
            let host_slab_bytes = st.arena.host_slab_size();
            let host_used_bytes = stats.host_used.saturating_mul(PAGE_SIZE);
            let target_host_slabs = usize::try_from(host_used_bytes.div_ceil(host_slab_bytes))
                .unwrap_or(0)
                .saturating_add(host_hysteresis);
            let host_slab_cap = (target_host_slabs as u64).saturating_mul(host_slab_bytes);
            if st.arena.host_allocated_bytes() > host_slab_cap {
                let EngineState {
                    ref mut arena,
                    ref tiering,
                    ..
                } = *st;
                // SAFETY: device/fp valid; reclaim checks range free and GPU idle.
                let freed = unsafe {
                    arena.reclaim_empty_host_slabs(
                        self.migrator.device,
                        &self.migrator.fp,
                        tiering,
                        target_host_slabs,
                        cur_app,
                        cur_mig,
                    )
                };
                if freed > 0 {
                    self.reclaimed_slabs
                        .fetch_add(freed as u64, Ordering::Relaxed);
                    log::debug!("reclaimed {freed} empty host slab(s)");
                }
            }

            // If VRAM slab footprint still exceeds target after reclaiming empty slabs,
            // pack upper-slab pages down into lower free holes so upper slabs drain.
            let compact_budget = self.pacer.lock().available(MAX_BATCH_MOVES, Instant::now());
            if compact_budget > 0
                && executed < REBALANCE_BUDGET
                && st.arena.vram_allocated_bytes() > eff_vram_bytes.saturating_add(SLAB_SIZE)
            {
                let raw_compact = st.tiering.compact_vram(PAGES_PER_SLAB, compact_budget);
                let (runnable, deferred) = {
                    let g = self.submit_gate.lock();
                    partition_migratable_moves(raw_compact, |id| match st.resources.get(&id) {
                        Some(sr) => match sr.kind {
                            SparseKind::Buffer { .. } => true,
                            SparseKind::Image2D { handle, .. } => {
                                g.is_image_migratable(handle, self.migrator.transfer_family)
                            }
                        },
                        None => false,
                    })
                };
                if !deferred.is_empty() {
                    let _ = st.tiering.revert_moves(&deferred);
                }
                runnable
            } else {
                Vec::new()
            }
        };

        if !compact_moves.is_empty() {
            match self.execute_moves_pipelined(&compact_moves) {
                Ok(cm) if cm > 0 => {
                    self.pacer
                        .lock()
                        .consume(compact_moves.len(), Instant::now());
                    let mut st = self.state.lock();
                    for m in &compact_moves {
                        if let Some(r) = st.resources.get_mut(&m.alloc) {
                            r.ready_mig_serial = r.ready_mig_serial.max(cm);
                        }
                    }
                }
                Ok(_) => {}
                Err((e, done)) => {
                    if done > 0 {
                        self.pacer.lock().consume(done, Instant::now());
                    }
                    log::warn!("VRAM compaction batch failed after {done} move(s): {e:?}");
                    if done < compact_moves.len() {
                        let _ = self
                            .state
                            .lock()
                            .tiering
                            .revert_moves(&compact_moves[done..]);
                    }
                }
            }
        }
    }

    /// Writes a small human-readable snapshot, replacing the file atomically.
    pub fn write_status(&self, path: &std::path::Path) {
        const MIB: u64 = 1024 * 1024;
        let (limit_pages, stats) = {
            let st = self.state.lock();
            (st.vram_limit_pages, st.tiering.stats())
        };
        let mib = |pages: u64| pages.saturating_mul(PAGE_SIZE) / MIB;
        let text = format!(
            "vram_pool_limit: {} MiB\nsparse_vram:     {} / {} MiB\nsparse_ram:      {} / {} MiB\n\
             migrated_total:  {} MiB\nwatchdog:        {}\n",
            mib(limit_pages),
            mib(stats.vram_used),
            mib(stats.vram_limit),
            mib(stats.host_used),
            mib(stats.host_limit),
            self.migrator.migrated_bytes.load(Ordering::Relaxed) / MIB,
            if self.watchdog.is_tripped() {
                "TRIPPED (migrations disabled)"
            } else {
                "ok"
            },
        );
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    fn maybe_refresh_budget(&self) {
        {
            let mut last = self.last_budget_poll.lock();
            if last.elapsed() < Duration::from_millis(100) {
                return;
            }
            *last = Instant::now();
        }
        let vram_samples = self.budget_prober.as_ref().map(BudgetProber::sample);
        let avail_ram = crate::platform::available_ram_bytes();
        let total_ram = self.tier.total_ram_bytes();
        let pressured = crate::tier::is_host_ram_pressured(total_ram, avail_ram);
        self.host_ram_pressured.store(pressured, Ordering::Relaxed);

        let cfg = crate::config::get();
        let (_, tier_host_used, _) = self.tier.usage();
        let mut st = self.state.lock();
        let mut changed = false;

        if let Some(samples) = &vram_samples {
            self.tier.update_live_vram_telemetry(samples);
            let arena_vram = st.arena.vram_allocated_bytes();
            let mip_tails: u64 = st.mip_tail_bytes.values().copied().sum();
            let accounted_scratch =
                if st.vram_limit_pages.saturating_mul(PAGE_SIZE) >= 256 * 1024 * 1024 {
                    self.migrator.vram_scratch_bytes
                } else {
                    0
                };
            let sparse_non_tier_vram = arena_vram
                .saturating_add(mip_tails)
                .saturating_add(accounted_scratch);
            let _ = self
                .tier
                .refresh_budgets(cfg, samples, sparse_non_tier_vram);

            let our_vram = arena_vram.saturating_add(st.pinned_vram_bytes);
            if let Some(new_total_bytes) =
                crate::tier::sum_vram_limit_bytes(cfg, &self.heap_sizes, samples, our_vram)
            {
                let new_pages = (new_total_bytes / PAGE_SIZE).max(1);
                if st.vram_limit_pages.abs_diff(new_pages) >= 64 {
                    log::debug!(
                        "dynamic VRAM pool limit: {} -> {} MiB",
                        (st.vram_limit_pages * PAGE_SIZE) >> 20,
                        (new_pages * PAGE_SIZE) >> 20
                    );
                    st.vram_limit_pages = new_pages;
                    changed = true;
                }
            }
        }

        if avail_ram.is_some() {
            let sparse_host_bytes = st.arena.host_allocated_bytes();
            let our_host = tier_host_used.saturating_add(sparse_host_bytes);
            let total_host_cap =
                crate::tier::compute_host_limit_bytes(cfg, total_ram, avail_ram, our_host);
            let _ = self
                .tier
                .refresh_host_budget(cfg, avail_ram, sparse_host_bytes);
            let sparse_host_cap = total_host_cap.saturating_sub(tier_host_used);
            let new_host_pages = (sparse_host_cap / PAGE_SIZE).max(1);
            if st.host_limit_pages.abs_diff(new_host_pages) >= 64 {
                log::debug!(
                    "dynamic host RAM pool limit: {} -> {} MiB (pressured={pressured})",
                    (st.host_limit_pages * PAGE_SIZE) >> 20,
                    (new_host_pages * PAGE_SIZE) >> 20,
                );
                st.host_limit_pages = new_host_pages;
                changed = true;
            }
        }

        if changed {
            st.recompute_limits();
        }
    }

    /// Shuts down the worker, waits for device idle, logs stats, and destroys
    /// all layer-owned Vulkan resources.
    ///
    /// # Safety
    /// Called once during `vkDestroyDevice` before forwarding destroy to the driver.
    pub unsafe fn shutdown(&self) {
        if let Some(tx) = self.worker_tx.lock().take() {
            let _ = tx.send(WorkerMsg::Shutdown);
        }
        if let Some(handle) = self.worker_handle.lock().take() {
            let _ = handle.join();
        }
        let _gpu = self.gpu_serial.lock();
        let mut st = self.state.lock();
        let _g = self.submit_gate.lock();
        if !self.watchdog.is_device_lost() {
            // SAFETY: worker stopped; serialize device idle before freeing GPU objects.
            unsafe {
                let _ = (self.migrator.fp.device_wait_idle)(self.migrator.device);
            }
        }
        let stats = st.tiering.stats();
        let (v_slabs, h_slabs) = st.arena.slab_counts();
        let migrated = self.migrator.migrated_bytes.load(Ordering::Relaxed);
        let batches = self.migrator.batches.load(Ordering::Relaxed);
        let reclaimed = self.reclaimed_slabs.load(Ordering::Relaxed);
        let trips = self.watchdog.trips();
        log::info!(
            "sparse shutdown: migrated {migrated} bytes in {batches} batches; slabs vram={v_slabs}, host={h_slabs}, reclaimed={reclaimed}; pages vram={}/{} host={}/{}; watchdog_trips={trips}",
            stats.vram_used,
            stats.vram_limit,
            stats.host_used,
            stats.host_limit,
        );
        unsafe {
            if !self.watchdog.is_device_lost() {
                for tail in st.deferred_mip_tails.drain(..) {
                    (self.migrator.fp.free_memory)(self.migrator.device, tail, std::ptr::null());
                }
                for (mem, _, _, _) in st.deferred_sub_backings.drain(..) {
                    let raw = vk::Handle::as_raw(mem);
                    self.tier.release_handle(raw);
                    (self.migrator.fp.free_memory)(self.migrator.device, mem, std::ptr::null());
                    self.tier.post_free_driver_memory(raw);
                }
            } else {
                st.deferred_mip_tails.clear();
                st.deferred_sub_backings.clear();
            }
            st.arena.destroy(self.migrator.device, &self.migrator.fp);
            self.migrator.destroy();
        }
    }
}

struct SubmitWaitStorage {
    sems: Vec<vk::Semaphore>,
    stages: Vec<vk::PipelineStageFlags>,
    vals: Vec<u64>,
    tl: vk::TimelineSemaphoreSubmitInfo<'static>,
}

enum TimelineChainPos {
    None,
    Head(*const vk::TimelineSemaphoreSubmitInfo<'static>),
    Deep,
}

unsafe fn find_timeline_info(p_next: *const c_void) -> TimelineChainPos {
    let mut cur = p_next;
    let mut depth = 0usize;
    while !cur.is_null() {
        let base = cur.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: valid pNext chain nodes begin with sType/pNext.
        let (s_type, next) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
            return if depth == 0 {
                TimelineChainPos::Head(cur.cast())
            } else {
                TimelineChainPos::Deep
            };
        }
        cur = next.cast();
        depth += 1;
    }
    TimelineChainPos::None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacer_burst_consume_and_refill() {
        let t0 = Instant::now();
        // 16 MiB/s = 256 pages/s (64 KiB pages).
        let mut p = MigratePacer::new(16, t0);
        assert_eq!(p.available(REBALANCE_BUDGET, t0), REBALANCE_BUDGET);
        p.consume(REBALANCE_BUDGET, t0);
        assert_eq!(p.available(REBALANCE_BUDGET, t0), 0);
        // After 500 ms -> 128 pages refilled.
        let t1 = t0 + Duration::from_millis(500);
        assert_eq!(p.available(REBALANCE_BUDGET, t1), 128);
        // After 5 s -> capped at REBALANCE_BUDGET.
        let t2 = t0 + Duration::from_secs(5);
        assert_eq!(p.available(REBALANCE_BUDGET, t2), REBALANCE_BUDGET);
    }

    #[test]
    fn pacer_zero_is_unlimited() {
        let t0 = Instant::now();
        let mut p = MigratePacer::new(0, t0);
        p.consume(REBALANCE_BUDGET, t0);
        assert_eq!(p.available(REBALANCE_BUDGET, t0), REBALANCE_BUDGET);
    }
}

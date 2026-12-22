//! Sparse-backed page migration engine (milestone M6).
//!
//! Coordinates capability detection, `vkCreateDevice` augmentation, lazy
//! 64 KiB page slab arenas, virtual `VkDeviceMemory` handles, timeline-
//! semaphore synchronization, and the background migration worker.

pub mod arena;
pub mod caps;
pub mod migrate;
pub mod resource;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::{AllocId, Clock, Config as CoreConfig, ResourceClass, Tiering};

use crate::config::LayerConfig;
use crate::memory::{cast_fn, BudgetProber};
use crate::registry::InstanceData;
use crate::safety::Watchdog;
use crate::sparse::arena::{probe_memory_types, SlabArena, PAGE_SIZE, SLAB_SIZE};
use crate::sparse::caps::{AppQueueCounts, SparseCaps};
use crate::sparse::migrate::{
    chunk_moves, execute_batch, run_worker, InitialBind, Migrator, SubmitGate, TimelineFns,
    WorkerMsg, REBALANCE_BUDGET,
};
use crate::sparse::resource::{
    buffer_page_count, build_image_blocks, clear_dedicated_requirements, is_buffer_eligible,
    is_image_eligible, make_vmem_handle, SparseKind, SparseResource, VirtualMem,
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

/// Smallest effective sparse VRAM pool, unless the user cap is even lower.
const MIN_POOL_BYTES: u64 = 512 * 1024 * 1024;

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
}

impl EngineState {
    fn recompute_limits(&mut self) {
        let pinned_pages = self.pinned_vram_bytes.div_ceil(PAGE_SIZE);
        // Keep a working set: a zero-page pool would evict every texture at once.
        let cap_pages = crate::config::get()
            .vram_limit_mb
            .map_or(u64::MAX, |mb| mb.saturating_mul(1024 * 1024) / PAGE_SIZE);
        let floor = (MIN_POOL_BYTES / PAGE_SIZE).min(cap_pages);
        let eff_vram = self
            .vram_limit_pages
            .saturating_sub(pinned_pages)
            .max(floor);
        self.tiering.set_limits(eff_vram, self.host_limit_pages);
    }
}

/// Per-device sparse migration engine.
pub struct SparseEngine {
    pub physical_device: vk::PhysicalDevice,
    pub sparse_buffers: bool,
    pub sparse_images: bool,
    pub sparse_min_bytes: u64,
    /// When true, `VK_EXT_descriptor_buffer` is enabled so GPU submit waits
    /// and busy serials conservatively cover all live sparse resources.
    pub has_descriptor_buffer: bool,
    pub app_queues: AppQueueCounts,
    pub fns: Option<SparseFns>,
    pub migrator: Migrator,
    pub watchdog: Watchdog,
    budget_prober: Option<BudgetProber>,
    heap_sizes: Vec<u64>,
    last_budget_poll: Mutex<Instant>,
    reclaimed_slabs: AtomicU64,
    /// Lock 0: serializes `Migrator`'s `cmd_pre`/`cmd_post` across waits.
    /// Strict lock order: `gpu_serial` (0) -> `state` (1) -> `submit_gate` (2).
    gpu_serial: Mutex<()>,
    /// Lock 1: always lock after `gpu_serial` and before `submit_gate`.
    pub state: Mutex<EngineState>,
    /// Lock 2: serializes `vkQueueSubmit`, `vkQueueBindSparse`, and `vkDeviceWaitIdle`.
    pub submit_gate: Mutex<SubmitGate>,
    vmem_seq: AtomicU64,
    worker_tx: Mutex<Option<mpsc::Sender<WorkerMsg>>>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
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
        tier: &Tier,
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
            )
        }
        .or_else(|| {
            log::info!("no compatible sparse memory types found; falling back to tier");
            None
        })?;
        let scratch_type = probed.scratch_type.or_else(|| {
            log::info!("no host-visible scratch memory type found; falling back to tier");
            None
        })?;

        let migrator = unsafe { Migrator::new(device, fp, tl, &caps.queues, scratch_type) }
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
        if !sparse_buffers && !sparse_images {
            log::info!("no usable sparse resource class after probing; falling back to tier");
            // SAFETY: device is unused so far; destroy migrator before returning None.
            unsafe { migrator.destroy() };
            return None;
        }

        let (tx, rx) = mpsc::channel();
        let engine = Arc::new(Self {
            physical_device: pd,
            sparse_buffers,
            sparse_images,
            sparse_min_bytes: cfg.sparse_min_kb.saturating_mul(1024),
            has_descriptor_buffer: caps.has_descriptor_buffer,
            app_queues,
            fns,
            migrator,
            watchdog: Watchdog::new(cfg.watchdog_ms),
            budget_prober,
            heap_sizes,
            last_budget_poll: Mutex::new(Instant::now()),
            reclaimed_slabs: AtomicU64::new(0),
            gpu_serial: Mutex::new(()),
            state: Mutex::new(EngineState {
                tiering,
                arena: SlabArena::new(&probed),
                vram_limit_pages,
                host_limit_pages,
                pinned_vram_bytes: 0,
                vmems: HashMap::new(),
                resources: HashMap::new(),
                pending_buffers: HashMap::new(),
                pending_images: HashMap::new(),
                buffer_to_alloc: HashMap::new(),
                image_to_alloc: HashMap::new(),
                mip_tail_bytes: HashMap::new(),
            }),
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
            "sparse mode active: buffers={}, images={}, vram_pool={} MiB, host_pool={} MiB, vram_type={}, host_type={}, transfer_q={:?}, sparse_q={:?}",
            engine.sparse_buffers,
            engine.sparse_images,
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

    /// Runs physical-device sparse format pre-flight checks for a 2D image.
    /// Returns `Some((sparse_flags, sparse_usage))` if supported.
    fn image_sparse_format_supported(
        &self,
        fns: SparseFns,
        orig: &vk::ImageCreateInfo<'_>,
    ) -> Option<(vk::ImageCreateFlags, vk::ImageUsageFlags)> {
        if !is_image_eligible(orig, self.sparse_min_bytes) {
            return None;
        }
        let sparse_flags = orig.flags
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

    /// Returns whether `info` describes a 2D image that `create_image` will turn sparse.
    #[must_use]
    pub fn will_be_sparse_image(&self, info: &vk::ImageCreateInfo<'_>) -> bool {
        let Some(fns) = self.fns else {
            return false;
        };
        self.sparse_images
            && !self.watchdog.is_tripped()
            && self.image_sparse_format_supported(fns, info).is_some()
    }

    /// Returns `None` if `memory` is not a virtual handle; otherwise `Some(real_backing)`.
    #[must_use]
    pub fn real_backing_of(&self, memory: vk::DeviceMemory) -> Option<Option<vk::DeviceMemory>> {
        let raw = vk::Handle::as_raw(memory);
        if !resource::is_vmem(raw) {
            return None;
        }
        Some(
            self.state
                .lock()
                .vmems
                .get(&raw)
                .and_then(|vm| vm.real_backing),
        )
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
        if !self.sparse_images || self.watchdog.is_tripped() || info.is_null() {
            return None;
        }
        // SAFETY: `info` is valid for this call.
        let orig = unsafe { &*info };
        let (sparse_flags, sparse_usage) = self.image_sparse_format_supported(fns, orig)?;

        let mut sparse_info = *orig;
        sparse_info.flags = sparse_flags;
        sparse_info.usage = sparse_usage;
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
            },
            alloc_id: None,
            vmem_handle: None,
            ready_mig_serial: 0,
        };
        self.state.lock().pending_images.insert(handle, sr);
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
                real_backing: None,
                bound_allocs: Vec::new(),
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
    /// returning `Ok(real)` so callers can preserve `BindBufferMemoryInfo::p_next`.
    pub fn materialize_for_buffer(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let mut req = vk::MemoryRequirements::default();
        // SAFETY: `buffer` is valid.
        unsafe { (fp.get_buffer_memory_requirements)(device, buffer, &mut req) };
        let allow_host_spill = (req.memory_type_bits & (1 << tier.fallback_type())) != 0;
        self.materialize_vmem(
            device,
            fp,
            tier,
            vk::Handle::as_raw(memory),
            allow_host_spill,
        )
    }

    /// Materializes real driver backing for a non-sparse image bound to `vmem`,
    /// returning `Ok(real)` so callers can preserve `BindImageMemoryInfo::p_next`.
    pub fn materialize_for_image(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        image: vk::Image,
        memory: vk::DeviceMemory,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let mut req = vk::MemoryRequirements::default();
        // SAFETY: `image` is valid.
        unsafe { (fp.get_image_memory_requirements)(device, image, &mut req) };
        let allow_host_spill = (req.memory_type_bits & (1 << tier.fallback_type())) != 0;
        self.materialize_vmem(
            device,
            fp,
            tier,
            vk::Handle::as_raw(memory),
            allow_host_spill,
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
            let real = match self.materialize_for_buffer(device, fp, tier, buffer, memory) {
                Ok(m) => m,
                Err(e) => return Some(e),
            };
            // SAFETY: forwarding non-sparse bind with materialized driver backing.
            return Some(unsafe { (fp.bind_buffer_memory)(device, buffer, real, offset) });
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
            let real = match self.materialize_for_image(device, fp, tier, image, memory) {
                Ok(m) => m,
                Err(e) => return Some(e),
            };
            // SAFETY: forwarding non-sparse bind with materialized driver backing.
            return Some(unsafe { (fp.bind_image_memory)(device, image, real, offset) });
        }
        None
    }

    fn bind_sparse_resource(&self, is_buffer: bool, raw_res: u64, mem_raw: u64) -> vk::Result {
        // Acquire Lock 0 (`gpu_serial`) before Lock 1 (`state`) so we can wait
        // on each migration chunk without holding `state`.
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
                        Ok(m) => {
                            *mip_tail_memory = Some(m);
                            tail_bytes = total;
                            st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(total);
                            st.recompute_limits();
                        }
                        Err(e) => {
                            log::warn!("failed to allocate mip tail ({total} B): {e:?}");
                            return e;
                        }
                    }
                }
            }

            let pages_needed = res.kind.page_count();
            let class = if is_buffer {
                ResourceClass::GeometryBuffer
            } else {
                ResourceClass::Texture
            };
            let (alloc_id, evictions) = match st
                .tiering
                .allocate(pages_needed as u64 * PAGE_SIZE, class)
            {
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
                    let l = g.image_layouts.get(&raw_res).copied().unwrap_or(0);
                    g.sync.entry(alloc_id).or_default().known_layout = l;
                }
            }
            (alloc_id, evictions, pages)
        };

        let mut last_m = 0u64;
        for chunk in chunk_moves(&evictions) {
            let m = {
                let mut st = self.state.lock();
                let EngineState {
                    ref mut arena,
                    ref resources,
                    ..
                } = *st;
                match execute_batch(
                    &self.migrator,
                    arena,
                    resources,
                    &self.submit_gate,
                    chunk,
                    &[],
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        log::warn!("eviction during bind failed: {e:?}");
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            self.watchdog.mark_device_lost("eviction bind");
                        }
                        return e;
                    }
                }
            };
            last_m = last_m.max(m);
            if m > 0 {
                let wr = self.migrator.wait_counter(
                    self.migrator.mig_timeline,
                    m,
                    self.watchdog.timeout_ns(),
                );
                let cur = self.migrator.query_counter(self.migrator.mig_timeline);
                if !self.watchdog.check_wait_result(wr, m, cur) {
                    return if self.watchdog.is_device_lost() {
                        vk::Result::ERROR_DEVICE_LOST
                    } else {
                        wr
                    };
                }
            }
        }
        let init = [InitialBind {
            alloc: alloc_id,
            pages,
        }];
        let bind_m = {
            let mut st = self.state.lock();
            let EngineState {
                ref mut arena,
                ref resources,
                ..
            } = *st;
            match execute_batch(
                &self.migrator,
                arena,
                resources,
                &self.submit_gate,
                &[],
                &init,
            ) {
                Ok(m) => m,
                Err(e) => {
                    log::warn!("initial sparse bind failed: {e:?}");
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        self.watchdog.mark_device_lost("initial sparse bind");
                    }
                    return e;
                }
            }
        };
        last_m = last_m.max(bind_m);
        if let Some(r) = self.state.lock().resources.get_mut(&alloc_id) {
            r.ready_mig_serial = last_m;
        }
        if last_m > 0 {
            let wr = self.migrator.wait_counter(
                self.migrator.mig_timeline,
                last_m,
                self.watchdog.timeout_ns(),
            );
            let cur = self.migrator.query_counter(self.migrator.mig_timeline);
            if !self.watchdog.check_wait_result(wr, last_m, cur) {
                return if self.watchdog.is_device_lost() {
                    vk::Result::ERROR_DEVICE_LOST
                } else {
                    wr
                };
            }
        }
        vk::Result::SUCCESS
    }

    fn materialize_vmem(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tier: &Tier,
        mem_raw: u64,
        allow_host_spill: bool,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let (size, mem_type, alloc_flags, prefer_host) = {
            let st = self.state.lock();
            let vm = st.vmems.get(&mem_raw).ok_or(vk::Result::ERROR_UNKNOWN)?;
            if let Some(real) = vm.real_backing {
                return Ok(real);
            }
            let vram_used_bytes = st
                .pinned_vram_bytes
                .saturating_add(st.tiering.stats().vram_used.saturating_mul(PAGE_SIZE));
            let vram_cap_bytes = st.vram_limit_pages.saturating_mul(PAGE_SIZE);
            let prefer_host =
                allow_host_spill && vram_used_bytes.saturating_add(vm.size) > vram_cap_bytes;
            (vm.size, vm.memory_type_index, vm.alloc_flags, prefer_host)
        };
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(alloc_flags);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(mem_type);
        if !alloc_flags.is_empty() {
            info = info.push_next(&mut flags_info);
        }
        let mut real = vk::DeviceMemory::null();
        let mut pinned_vram = size;

        let res = if prefer_host && tier.host_reserve(size) {
            let mut copy = info;
            copy.memory_type_index = tier.fallback_type();
            // SAFETY: `copy` and `flags_info` (if chained) live for the call.
            let r = unsafe { (fp.allocate_memory)(device, &copy, std::ptr::null(), &mut real) };
            if r == vk::Result::SUCCESS {
                pinned_vram = 0;
                tier.commit(vk::Handle::as_raw(real), size, crate::tier::Pool::Host);
                log::info!("spilled non-sparse {} MiB to host memory", size >> 20);
                r
            } else {
                tier.host_release(size);
                // SAFETY: `info` and `flags_info` live for the call.
                let r2 =
                    unsafe { (fp.allocate_memory)(device, &info, std::ptr::null(), &mut real) };
                if r2 == vk::Result::SUCCESS {
                    tier.commit(vk::Handle::as_raw(real), size, crate::tier::Pool::Vram(0));
                }
                r2
            }
        } else {
            // SAFETY: `info` and `flags_info` live for the call.
            let r = unsafe { (fp.allocate_memory)(device, &info, std::ptr::null(), &mut real) };
            if r == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                && allow_host_spill
                && tier.host_reserve(size)
            {
                let mut copy = info;
                copy.memory_type_index = tier.fallback_type();
                // SAFETY: `copy` and `flags_info` live for the call.
                let r2 =
                    unsafe { (fp.allocate_memory)(device, &copy, std::ptr::null(), &mut real) };
                if r2 == vk::Result::SUCCESS {
                    pinned_vram = 0;
                    tier.commit(vk::Handle::as_raw(real), size, crate::tier::Pool::Host);
                    log::info!(
                        "spilled non-sparse {} MiB to host memory (after OOM)",
                        size >> 20
                    );
                } else {
                    tier.host_release(size);
                }
                r2
            } else {
                if r == vk::Result::SUCCESS {
                    tier.commit(vk::Handle::as_raw(real), size, crate::tier::Pool::Vram(0));
                }
                r
            }
        };
        if res != vk::Result::SUCCESS {
            return Err(res);
        }
        let mut duplicate = None;
        let winning = {
            let mut st = self.state.lock();
            if let Some(vm) = st.vmems.get_mut(&mem_raw) {
                if let Some(existing) = vm.real_backing {
                    // Concurrent free-threaded bind won the race; discard ours.
                    duplicate = Some(real);
                    existing
                } else {
                    vm.real_backing = Some(real);
                    if pinned_vram > 0 {
                        st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_add(pinned_vram);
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
            tier.release_handle(vk::Handle::as_raw(dup));
            // SAFETY: `dup` was never exposed to the application.
            unsafe { (fp.free_memory)(device, dup, std::ptr::null()) };
        }
        Ok(winning)
    }

    /// Cleans up sparse state when a buffer or image is destroyed.
    pub fn on_destroy_resource(&self, is_buffer: bool, raw: u64) {
        let (wait_mig, mip_tail) = {
            let mut st = self.state.lock();
            if is_buffer {
                if st.pending_buffers.remove(&raw).is_some() {
                    return;
                }
            } else if st.pending_images.remove(&raw).is_some() {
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
                    g.image_layouts.remove(&raw);
                }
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
            let wr = self.migrator.wait_counter(
                self.migrator.mig_timeline,
                wait_mig,
                self.watchdog.timeout_ns(),
            );
            let cur = self.migrator.query_counter(self.migrator.mig_timeline);
            let _ = self.watchdog.check_wait_result(wr, wait_mig, cur);
        }
        if let Some(mem) = mip_tail {
            unsafe {
                (self.migrator.fp.free_memory)(self.migrator.device, mem, std::ptr::null());
            }
        }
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
        let vm = self.state.lock().vmems.remove(&raw);
        if let Some(vm) = vm {
            if let Some(real) = vm.real_backing {
                let real_raw = vk::Handle::as_raw(real);
                if let Some(crate::tier::Pool::Vram(_)) = tier.pool_of(real_raw) {
                    let mut st = self.state.lock();
                    st.pinned_vram_bytes = st.pinned_vram_bytes.saturating_sub(vm.size);
                    st.recompute_limits();
                }
                tier.release_handle(real_raw);
                unsafe { (fp.free_memory)(device, real, alloc) };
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

    /// Wraps `vkQueueSubmit` with timeline waits (for migrated resources) and
    /// signals (`app_timeline`), then notifies the background worker.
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
            for &(img, layout) in &access.image_layouts {
                g.image_layouts.insert(img, layout);
                if let Some(&id) = g.image_to_alloc.get(&img) {
                    g.sync.entry(id).or_default().known_layout = layout;
                }
            }
            let mut touched_set = Vec::new();
            for &b in &access.buffers {
                if let Some(&id) = g.buffer_to_alloc.get(&b) {
                    touched_set.push(id);
                }
            }
            for &i in &access.images {
                if let Some(&id) = g.image_to_alloc.get(&i) {
                    touched_set.push(id);
                }
            }
            let (_, needed_mig) = if self.has_descriptor_buffer {
                let m = g
                    .sync
                    .values()
                    .map(|s| s.ready_mig_serial)
                    .max()
                    .unwrap_or(0);
                (0, m)
            } else {
                g.wait_serials(&touched_set)
            };
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);

            g.app_serial += 1;
            let serial = g.app_serial;
            log::trace!(
                "wrap_queue_submit: serial={serial}, touched={}, needed_mig={needed_mig}(cur={cur_mig})",
                touched_set.len()
            );
            if self.has_descriptor_buffer {
                for s in g.sync.values_mut() {
                    s.last_submitted_serial = serial;
                }
            } else {
                for &id in &touched_set {
                    g.sync.entry(id).or_default().last_submitted_serial = serial;
                }
            }

            let orig = if submits.is_null() || count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(submits, count as usize) }
            };

            let mut wrapped: Vec<vk::SubmitInfo<'_>> = Vec::with_capacity(orig.len() + 2);
            let wait_sems = [self.migrator.mig_timeline];
            let wait_vals = [needed_mig];
            let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut wait_tl =
                vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals);
            if needed_mig > cur_mig {
                wrapped.push(
                    vk::SubmitInfo::default()
                        .push_next(&mut wait_tl)
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages),
                );
            }
            wrapped.extend_from_slice(orig);

            let sig_sems = [self.migrator.app_timeline];
            let sig_vals = [serial];
            let mut sig_tl =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
            wrapped.push(
                vk::SubmitInfo::default()
                    .push_next(&mut sig_tl)
                    .signal_semaphores(&sig_sems),
            );

            let res = unsafe {
                next(
                    queue,
                    u32::try_from(wrapped.len()).unwrap_or(0),
                    wrapped.as_ptr(),
                    fence,
                )
            };
            if res == vk::Result::ERROR_DEVICE_LOST {
                self.watchdog.mark_device_lost("vkQueueSubmit");
                return res;
            }
            if res != vk::Result::SUCCESS {
                return res;
            }
            (serial, touched_set)
        };

        if !touched.is_empty() && !self.watchdog.is_tripped() {
            if let Some(tx) = self.worker_tx.lock().as_ref() {
                let _ = tx.send(WorkerMsg::Submit {
                    serial: app_serial,
                    touched,
                });
            }
        }
        vk::Result::SUCCESS
    }

    /// Wraps `vkQueueSubmit2` / `KHR` with timeline waits and signals.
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
            for &(img, layout) in &access.image_layouts {
                g.image_layouts.insert(img, layout);
                if let Some(&id) = g.image_to_alloc.get(&img) {
                    g.sync.entry(id).or_default().known_layout = layout;
                }
            }
            let mut touched_set = Vec::new();
            for &b in &access.buffers {
                if let Some(&id) = g.buffer_to_alloc.get(&b) {
                    touched_set.push(id);
                }
            }
            for &i in &access.images {
                if let Some(&id) = g.image_to_alloc.get(&i) {
                    touched_set.push(id);
                }
            }
            let (_, needed_mig) = if self.has_descriptor_buffer {
                let m = g
                    .sync
                    .values()
                    .map(|s| s.ready_mig_serial)
                    .max()
                    .unwrap_or(0);
                (0, m)
            } else {
                g.wait_serials(&touched_set)
            };
            let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);

            g.app_serial += 1;
            let serial = g.app_serial;
            log::trace!(
                "wrap_queue_submit: serial={serial}, touched={}, needed_mig={needed_mig}(cur={cur_mig})",
                touched_set.len()
            );
            if self.has_descriptor_buffer {
                for s in g.sync.values_mut() {
                    s.last_submitted_serial = serial;
                }
            } else {
                for &id in &touched_set {
                    g.sync.entry(id).or_default().last_submitted_serial = serial;
                }
            }

            let orig = if submits.is_null() || count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(submits, count as usize) }
            };

            let mut wrapped: Vec<vk::SubmitInfo2<'_>> = Vec::with_capacity(orig.len() + 2);
            let wait_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.migrator.mig_timeline)
                .value(needed_mig)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            if needed_mig > cur_mig {
                wrapped.push(vk::SubmitInfo2::default().wait_semaphore_infos(&wait_info));
            }
            wrapped.extend_from_slice(orig);

            let sig_info = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.migrator.app_timeline)
                .value(serial)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            wrapped.push(vk::SubmitInfo2::default().signal_semaphore_infos(&sig_info));

            let res = unsafe {
                next(
                    queue,
                    u32::try_from(wrapped.len()).unwrap_or(0),
                    wrapped.as_ptr(),
                    fence,
                )
            };
            if res == vk::Result::ERROR_DEVICE_LOST {
                self.watchdog.mark_device_lost("vkQueueSubmit2");
                return res;
            }
            if res != vk::Result::SUCCESS {
                return res;
            }
            (serial, touched_set)
        };

        if !touched.is_empty() && !self.watchdog.is_tripped() {
            if let Some(tx) = self.worker_tx.lock().as_ref() {
                let _ = tx.send(WorkerMsg::Submit {
                    serial: app_serial,
                    touched,
                });
            }
        }
        vk::Result::SUCCESS
    }

    /// Processes queued submits on the background worker thread and executes
    /// resulting promotion/eviction batches, dynamic budget updates, and empty
    /// slab reclamation.
    pub fn process_submits(&self, submits: &[(u64, Vec<AllocId>)]) {
        if self.watchdog.is_tripped() {
            return;
        }
        // Acquire Lock 0 (`gpu_serial`) so we can wait between chunks without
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
            st.tiering.rebalance(REBALANCE_BUDGET)
        };

        let mut last_m = 0u64;
        for chunk in chunk_moves(&moves) {
            if self.watchdog.is_tripped() {
                break;
            }
            let m = {
                let mut st = self.state.lock();
                let EngineState {
                    ref mut arena,
                    ref resources,
                    ..
                } = *st;
                match execute_batch(
                    &self.migrator,
                    arena,
                    resources,
                    &self.submit_gate,
                    chunk,
                    &[],
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        log::warn!("migration batch failed: {e:?}");
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            self.watchdog.mark_device_lost("migration batch");
                        }
                        break;
                    }
                }
            };
            last_m = last_m.max(m);
            if m > 0 {
                // Wait outside `state`/`submit_gate` before reusing cmd_pre/cmd_post.
                let wr = self.migrator.wait_counter(
                    self.migrator.mig_timeline,
                    m,
                    self.watchdog.timeout_ns(),
                );
                let cur = self.migrator.query_counter(self.migrator.mig_timeline);
                if !self.watchdog.check_wait_result(wr, m, cur) {
                    break;
                }
            }
        }
        if last_m > 0 && !self.watchdog.is_tripped() {
            let mut st = self.state.lock();
            let stats = st.tiering.stats();
            log::debug!(
                "sparse migration: {} page move(s); pages vram={}/{} host={}/{}; total {} MiB",
                moves.len(),
                stats.vram_used,
                stats.vram_limit,
                stats.host_used,
                stats.host_limit,
                self.migrator.migrated_bytes.load(Ordering::Relaxed) >> 20,
            );
            for m in &moves {
                if let Some(r) = st.resources.get_mut(&m.alloc) {
                    r.ready_mig_serial = r.ready_mig_serial.max(last_m);
                }
            }
            let eff_vram_bytes = st.tiering.stats().vram_limit.saturating_mul(PAGE_SIZE);
            if st.arena.vram_allocated_bytes() > eff_vram_bytes.saturating_add(SLAB_SIZE) {
                let cur_app = self.migrator.query_counter(self.migrator.app_timeline);
                let cur_mig = self.migrator.query_counter(self.migrator.mig_timeline);
                let target_slabs = usize::try_from(eff_vram_bytes.div_ceil(SLAB_SIZE))
                    .unwrap_or(1)
                    .max(1);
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
                        target_slabs,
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
            "limit puli VRAM: {} MiB\nsparse w VRAM:   {} / {} MiB\nsparse w RAM:    {} / {} MiB\n\
             przeniesiono:    {} MiB\nwatchdog:        {}\n",
            mib(limit_pages),
            mib(stats.vram_used),
            mib(stats.vram_limit),
            mib(stats.host_used),
            mib(stats.host_limit),
            self.migrator.migrated_bytes.load(Ordering::Relaxed) / MIB,
            if self.watchdog.is_tripped() {
                "ZADZIALAL (migracje wylaczone)"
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
        let Some(prober) = &self.budget_prober else {
            return;
        };
        {
            let mut last = self.last_budget_poll.lock();
            if last.elapsed() < Duration::from_millis(500) {
                return;
            }
            *last = Instant::now();
        }
        let samples = prober.sample();
        let cfg = crate::config::get();
        let mut st = self.state.lock();
        let our_vram = st
            .arena
            .vram_allocated_bytes()
            .saturating_add(st.pinned_vram_bytes);
        let Some(new_total_bytes) =
            crate::tier::sum_vram_limit_bytes(cfg, &self.heap_sizes, &samples, our_vram)
        else {
            return;
        };
        let new_pages = (new_total_bytes / PAGE_SIZE).max(1);
        if st.vram_limit_pages.abs_diff(new_pages) >= 64 {
            log::debug!(
                "dynamic VRAM pool limit: {} -> {} MiB",
                (st.vram_limit_pages * PAGE_SIZE) >> 20,
                (new_pages * PAGE_SIZE) >> 20
            );
            st.vram_limit_pages = new_pages;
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
            st.arena.destroy(self.migrator.device, &self.migrator.fp);
            self.migrator.destroy();
        }
    }
}

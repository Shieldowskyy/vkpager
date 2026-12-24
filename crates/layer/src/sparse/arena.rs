//! Physical 64 KiB page slab arena backing sparse resources in VRAM and host RAM.

use ash::vk;
use vkpager_core::PoolId;

/// Sparse page size (64 KiB, matches Vulkan standard sparse block size).
pub const PAGE_SIZE: u64 = 65_536;
/// Number of 64 KiB pages per VRAM backing slab (16 MiB).
pub const PAGES_PER_SLAB: u32 = 256;
/// Byte size of one VRAM backing slab (16 MiB).
pub const SLAB_SIZE: u64 = PAGE_SIZE * PAGES_PER_SLAB as u64;
/// Number of 64 KiB pages per host-RAM backing slab (64 MiB = 32 × 2 MiB huge pages).
pub const HOST_PAGES_PER_SLAB: u32 = 1024;

/// Chosen memory types that support sparse binding for eligible resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseMemoryTypes {
    /// Pure `DEVICE_LOCAL` memory type index (VRAM pool).
    pub vram_type: u32,
    /// Non-`DEVICE_LOCAL` host memory type index (host spill pool).
    /// Note: does not need `HOST_VISIBLE` (on NVIDIA proprietary driver,
    /// `memoryTypes[0]` has `propertyFlags = 0` and supports sparse optimal images).
    pub host_type: u32,
    /// Whether `sparse_buffers` remains enabled after memory-type probing.
    pub sparse_buffers: bool,
    /// Whether `sparse_images` (2D) remains enabled after memory-type probing.
    pub sparse_images: bool,
    /// Whether `sparse_images_3d` (3D) remains enabled after memory-type probing.
    pub sparse_images_3d: bool,
    /// Optional host-visible+coherent memory type for the migration scratch buffer.
    pub scratch_type: Option<u32>,
}

/// Probes `memoryTypeBits` for sparse buffers and (optionally) sparse 2D/3D
/// optimal images, and selects compatible VRAM and host memory types.
///
/// # Safety
/// `device` and `fp` must be valid.
pub unsafe fn probe_memory_types(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    props: &vk::PhysicalDeviceMemoryProperties,
    want_buffers: bool,
    want_images: bool,
    want_images_3d: bool,
) -> Option<SparseMemoryTypes> {
    if !want_buffers && !want_images && !want_images_3d {
        return None;
    }

    let mut buf_bits = None;
    if want_buffers {
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .size(PAGE_SIZE)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut buf = vk::Buffer::null();
        // SAFETY: temporary probe buffer destroyed right below.
        let res = unsafe { (fp.create_buffer)(device, &info, std::ptr::null(), &mut buf) };
        if res == vk::Result::SUCCESS {
            let mut req = vk::MemoryRequirements::default();
            // SAFETY: `buf` is valid.
            unsafe {
                (fp.get_buffer_memory_requirements)(device, buf, &mut req);
                (fp.destroy_buffer)(device, buf, std::ptr::null());
            }
            if req.alignment > PAGE_SIZE || PAGE_SIZE % req.alignment != 0 {
                log::info!(
                    "sparse buffer alignment {} incompatible with 64 KiB pages",
                    req.alignment
                );
                return None;
            }
            buf_bits = Some(req.memory_type_bits);
        } else {
            log::info!("sparse buffer probe failed: {res:?}");
            return None;
        }
    }

    let mut img_bits = None;
    if want_images {
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 256,
                height: 256,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut img = vk::Image::null();
        // SAFETY: temporary probe image destroyed right below.
        let res = unsafe { (fp.create_image)(device, &info, std::ptr::null(), &mut img) };
        if res == vk::Result::SUCCESS {
            let mut req = vk::MemoryRequirements::default();
            // SAFETY: `img` is valid.
            unsafe {
                (fp.get_image_memory_requirements)(device, img, &mut req);
                (fp.destroy_image)(device, img, std::ptr::null());
            }
            if req.alignment <= PAGE_SIZE && PAGE_SIZE % req.alignment == 0 {
                img_bits = Some(req.memory_type_bits);
            } else {
                log::info!(
                    "sparse 2D image alignment {} incompatible with 64 KiB pages; disabling",
                    req.alignment
                );
            }
        } else {
            log::info!("sparse 2D image probe failed: {res:?}; disabling sparse 2D images");
        }
    }

    let mut img3d_bits = None;
    if want_images_3d {
        let info = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
            .image_type(vk::ImageType::TYPE_3D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 64,
                height: 64,
                depth: 64,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut img = vk::Image::null();
        // SAFETY: temporary probe image destroyed right below.
        let res = unsafe { (fp.create_image)(device, &info, std::ptr::null(), &mut img) };
        if res == vk::Result::SUCCESS {
            let mut req = vk::MemoryRequirements::default();
            // SAFETY: `img` is valid.
            unsafe {
                (fp.get_image_memory_requirements)(device, img, &mut req);
                (fp.destroy_image)(device, img, std::ptr::null());
            }
            if req.alignment <= PAGE_SIZE && PAGE_SIZE % req.alignment == 0 {
                img3d_bits = Some(req.memory_type_bits);
            } else {
                log::info!(
                    "sparse 3D image alignment {} incompatible with 64 KiB pages; disabling",
                    req.alignment
                );
            }
        } else {
            log::info!("sparse 3D image probe failed: {res:?}; disabling sparse 3D images");
        }
    }

    let supports_3d = |vram_type: u32, host_type: u32| {
        img3d_bits.is_some_and(|m| m & (1 << vram_type) != 0 && m & (1 << host_type) != 0)
    };
    let scratch_type = pick_scratch_type(props);
    // Case A: common VRAM + host sparse memory types for both buffers and images.
    if let (Some(bmask), Some(imask)) = (buf_bits, img_bits) {
        let both = bmask & imask;
        if let (Some(vram_type), Some(host_type)) =
            (pick_vram_type(props, both), pick_host_type(props, both))
        {
            return Some(SparseMemoryTypes {
                vram_type,
                host_type,
                sparse_buffers: true,
                sparse_images: true,
                sparse_images_3d: supports_3d(vram_type, host_type),
                scratch_type,
            });
        }
    }

    // Case B: driver exposes host sparse binding for optimal images only
    // (e.g. NVIDIA proprietary driver: buf_bits=0x2, img_bits=0x3). Buffers use
    // non-sparse host-spill fallback instead.
    if let Some(imask) = img_bits {
        if let (Some(vram_type), Some(host_type)) =
            (pick_vram_type(props, imask), pick_host_type(props, imask))
        {
            log::info!(
                "driver exposes host sparse binding for images only (buf_bits={:#x}, img_bits={imask:#x}); buffers use host-spill fallback",
                buf_bits.unwrap_or(0)
            );
            return Some(SparseMemoryTypes {
                vram_type,
                host_type,
                sparse_buffers: false,
                sparse_images: true,
                sparse_images_3d: supports_3d(vram_type, host_type),
                scratch_type,
            });
        }
    }

    // Case C: sparse buffers only (plus 3D images if compatible with chosen types).
    if let Some(bmask) = buf_bits {
        if let (Some(vram_type), Some(host_type)) =
            (pick_vram_type(props, bmask), pick_host_type(props, bmask))
        {
            return Some(SparseMemoryTypes {
                vram_type,
                host_type,
                sparse_buffers: true,
                sparse_images: false,
                sparse_images_3d: supports_3d(vram_type, host_type),
                scratch_type,
            });
        }
    }

    // Case D: sparse 3D images only.
    if let Some(mask3d) = img3d_bits {
        if let (Some(vram_type), Some(host_type)) =
            (pick_vram_type(props, mask3d), pick_host_type(props, mask3d))
        {
            return Some(SparseMemoryTypes {
                vram_type,
                host_type,
                sparse_buffers: false,
                sparse_images: false,
                sparse_images_3d: true,
                scratch_type,
            });
        }
    }

    // Case E: no class has compatible VRAM + host sparse memory types.
    None
}

fn pick_vram_type(props: &vk::PhysicalDeviceMemoryProperties, mask: u32) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        if mask & (1 << i) == 0 {
            return false;
        }
        let t = props.memory_types[i as usize];
        let hf = props.memory_heaps[t.heap_index as usize].flags;
        t.property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !t
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && hf.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    })
}

fn pick_host_type(props: &vk::PhysicalDeviceMemoryProperties, mask: u32) -> Option<u32> {
    let mut fallback = None;
    for i in 0..props.memory_type_count {
        if mask & (1 << i) == 0 {
            continue;
        }
        let t = props.memory_types[i as usize];
        let hf = props.memory_heaps[t.heap_index as usize].flags;
        if t.property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            || hf.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            continue;
        }
        if !t
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED)
        {
            return Some(i);
        }
        fallback.get_or_insert(i);
    }
    fallback
}

fn pick_scratch_type(props: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    (0..props.memory_type_count).find(|&i| {
        let t = props.memory_types[i as usize];
        t.property_flags.contains(want)
            && !t
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })
}

/// Last GPU timeline serials that referenced a physical page.
#[derive(Debug, Clone, Copy, Default)]
pub struct PageBusy {
    /// Latest `app_timeline` serial that may read or write this page.
    pub app_serial: u64,
    /// Latest `mig_timeline` serial that may read or write this page.
    pub mig_serial: u64,
}

/// One backing slab of `PAGES_PER_SLAB` 64 KiB pages.
#[derive(Debug, Clone, Copy)]
pub struct Slab {
    /// Underlying `VkDeviceMemory` handle (size = `SLAB_SIZE`).
    pub memory: vk::DeviceMemory,
    /// Internal non-sparse buffer spanning the whole slab for `vkCmdCopyBuffer`.
    /// Present only when `sparse_buffers` is enabled (image-only sparse memory
    /// types may not support binding a `VkBuffer`).
    pub copy_buffer: Option<vk::Buffer>,
}

struct PoolSlabs {
    memory_type: u32,
    pages_per_slab: u32,
    with_copy_buffer: bool,
    slabs: Vec<Option<Slab>>,
    busy: Vec<PageBusy>,
}

impl PoolSlabs {
    fn new(memory_type: u32, pages_per_slab: u32, with_copy_buffer: bool) -> Self {
        Self {
            memory_type,
            pages_per_slab: pages_per_slab.max(1),
            with_copy_buffer,
            slabs: Vec::new(),
            busy: Vec::new(),
        }
    }

    fn slab_size(&self) -> u64 {
        u64::from(self.pages_per_slab) * PAGE_SIZE
    }

    fn busy_of(&self, page: u32) -> PageBusy {
        self.busy.get(page as usize).copied().unwrap_or_default()
    }

    fn mark_busy(&mut self, page: u32, app_serial: u64, mig_serial: u64) {
        let idx = page as usize;
        if self.busy.len() <= idx {
            self.busy.resize(idx + 1, PageBusy::default());
        }
        self.busy[idx].app_serial = self.busy[idx].app_serial.max(app_serial);
        self.busy[idx].mig_serial = self.busy[idx].mig_serial.max(mig_serial);
    }

    unsafe fn ensure(
        &mut self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        page: u32,
    ) -> Result<(Slab, u64), vk::Result> {
        let slab_idx = (page / self.pages_per_slab) as usize;
        let offset = u64::from(page % self.pages_per_slab) * PAGE_SIZE;
        let slab_bytes = self.slab_size();
        if self.slabs.len() <= slab_idx {
            self.slabs.resize(slab_idx + 1, None);
        }
        if let Some(slab) = self.slabs[slab_idx] {
            return Ok((slab, offset));
        }

        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(slab_bytes)
            .memory_type_index(self.memory_type);
        let mut memory = vk::DeviceMemory::null();
        // SAFETY: valid device and allocate info.
        let res = unsafe { (fp.allocate_memory)(device, &alloc, std::ptr::null(), &mut memory) };
        if res != vk::Result::SUCCESS {
            return Err(res);
        }

        let copy_buffer = if self.with_copy_buffer {
            let buf_info = vk::BufferCreateInfo::default()
                .size(slab_bytes)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let mut buf = vk::Buffer::null();
            // SAFETY: valid buffer create info.
            let res = unsafe { (fp.create_buffer)(device, &buf_info, std::ptr::null(), &mut buf) };
            if res != vk::Result::SUCCESS {
                // SAFETY: freeing freshly allocated slab on error.
                unsafe { (fp.free_memory)(device, memory, std::ptr::null()) };
                return Err(res);
            }

            // SAFETY: binding offset 0 to a freshly allocated slab matches buffer requirements.
            let res = unsafe { (fp.bind_buffer_memory)(device, buf, memory, 0) };
            if res != vk::Result::SUCCESS {
                // SAFETY: cleaning up on bind failure.
                unsafe {
                    (fp.destroy_buffer)(device, buf, std::ptr::null());
                    (fp.free_memory)(device, memory, std::ptr::null());
                }
                return Err(res);
            }
            Some(buf)
        } else {
            None
        };

        let slab = Slab {
            memory,
            copy_buffer,
        };
        self.slabs[slab_idx] = Some(slab);
        Ok((slab, offset))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn reclaim_empty_slabs(
        &mut self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tiering: &vkpager_core::Tiering,
        pool: PoolId,
        target_max_slabs: usize,
        cur_app: u64,
        cur_mig: u64,
    ) -> usize {
        let pps = self.pages_per_slab;
        let mut live = self.slabs.iter().filter(|s| s.is_some()).count();
        let mut freed = 0usize;
        for idx in (0..self.slabs.len()).rev() {
            if live <= target_max_slabs {
                break;
            }
            if self.slabs[idx].is_none() {
                continue;
            }
            let start = (idx as u32).saturating_mul(pps);
            if !tiering.is_range_free(pool, start, pps) {
                continue;
            }
            let gpu_idle = (start..start.saturating_add(pps)).all(|p| {
                let b = self.busy_of(p);
                b.app_serial <= cur_app && b.mig_serial <= cur_mig
            });
            if !gpu_idle {
                continue;
            }
            if let Some(slab) = self.slabs[idx].take() {
                // SAFETY: all pages in this slab are unmapped and idle on GPU.
                unsafe {
                    if let Some(buf) = slab.copy_buffer {
                        (fp.destroy_buffer)(device, buf, std::ptr::null());
                    }
                    (fp.free_memory)(device, slab.memory, std::ptr::null());
                }
                live -= 1;
                freed += 1;
            }
        }
        freed
    }

    unsafe fn destroy(&mut self, device: vk::Device, fp: &ash::DeviceFnV1_0) {
        for slab in self.slabs.drain(..).flatten() {
            // SAFETY: device is idle during teardown.
            unsafe {
                if let Some(buf) = slab.copy_buffer {
                    (fp.destroy_buffer)(device, buf, std::ptr::null());
                }
                (fp.free_memory)(device, slab.memory, std::ptr::null());
            }
        }
    }
}

/// Manages lazy VRAM and host-RAM slabs plus pinned VRAM allocations for
/// opaque sparse image mip tails.
pub struct SlabArena {
    vram: PoolSlabs,
    host: PoolSlabs,
    vram_type: u32,
}

impl SlabArena {
    /// Creates an empty slab arena using 16 MiB VRAM slabs and 64 MiB host-RAM
    /// slabs (falling back to 16 MiB host slabs only for tiny synthetic pools).
    #[must_use]
    pub fn new(types: &SparseMemoryTypes, host_limit_pages: u64) -> Self {
        let host_pps = if host_limit_pages >= u64::from(HOST_PAGES_PER_SLAB) * 2 {
            HOST_PAGES_PER_SLAB
        } else {
            PAGES_PER_SLAB
        };
        Self {
            vram: PoolSlabs::new(types.vram_type, PAGES_PER_SLAB, types.sparse_buffers),
            host: PoolSlabs::new(types.host_type, host_pps, types.sparse_buffers),
            vram_type: types.vram_type,
        }
    }

    /// Byte size of one host-RAM backing slab (64 MiB in normal workloads).
    #[must_use]
    pub fn host_slab_size(&self) -> u64 {
        self.host.slab_size()
    }

    /// Ensures the backing slab for `(pool, page)` exists and returns
    /// `(slab, byte_offset_within_slab)`.
    ///
    /// # Safety
    /// `device` and `fp` must be valid.
    pub unsafe fn ensure_page(
        &mut self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        pool: PoolId,
        page: u32,
    ) -> Result<(Slab, u64), vk::Result> {
        let target = match pool {
            PoolId::Vram => &mut self.vram,
            PoolId::Host => &mut self.host,
        };
        // SAFETY: forwarded to PoolSlabs::ensure.
        unsafe { target.ensure(device, fp, page) }
    }

    /// Returns the already-allocated slab and offset for `(pool, page)`.
    #[must_use]
    pub fn lookup(&self, pool: PoolId, page: u32) -> Option<(Slab, u64)> {
        let target = match pool {
            PoolId::Vram => &self.vram,
            PoolId::Host => &self.host,
        };
        let pps = target.pages_per_slab;
        let slab = target.slabs.get((page / pps) as usize).copied().flatten()?;
        Some((slab, u64::from(page % pps) * PAGE_SIZE))
    }

    /// Returns the recorded busy serials for `(pool, page)`.
    #[must_use]
    pub fn busy_of(&self, pool: PoolId, page: u32) -> PageBusy {
        match pool {
            PoolId::Vram => self.vram.busy_of(page),
            PoolId::Host => self.host.busy_of(page),
        }
    }

    /// Marks `(pool, page)` busy up to `(app_serial, mig_serial)`.
    pub fn mark_busy(&mut self, pool: PoolId, page: u32, app_serial: u64, mig_serial: u64) {
        match pool {
            PoolId::Vram => self.vram.mark_busy(page, app_serial, mig_serial),
            PoolId::Host => self.host.mark_busy(page, app_serial, mig_serial),
        }
    }

    /// Allocates memory for an opaque sparse image mip tail, preferring VRAM
    /// and falling back to host RAM if VRAM returns `ERROR_OUT_OF_DEVICE_MEMORY`.
    /// Returns `(memory, in_vram)`.
    ///
    /// # Safety
    /// `device` and `fp` must be valid.
    pub unsafe fn alloc_pinned_vram(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        size: u64,
        memory_type_bits: u32,
    ) -> Result<(vk::DeviceMemory, bool), vk::Result> {
        let mem_type = if memory_type_bits & (1 << self.vram_type) != 0 {
            self.vram_type
        } else {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        };
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(mem_type);
        let mut mem = vk::DeviceMemory::null();
        // SAFETY: valid device and allocate info.
        let res = unsafe { (fp.allocate_memory)(device, &info, std::ptr::null(), &mut mem) };
        if res == vk::Result::SUCCESS {
            return Ok((mem, true));
        }
        if res == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            && memory_type_bits & (1 << self.host.memory_type) != 0
        {
            let host_info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(self.host.memory_type);
            let mut host_mem = vk::DeviceMemory::null();
            // SAFETY: valid device and host allocate info.
            let hres = unsafe {
                (fp.allocate_memory)(device, &host_info, std::ptr::null(), &mut host_mem)
            };
            if hres == vk::Result::SUCCESS {
                return Ok((host_mem, false));
            }
        }
        Err(res)
    }

    /// Frees a pinned mip-tail memory object.
    ///
    /// # Safety
    /// `device`, `fp`, and `mem` must be valid and no longer in GPU use.
    pub unsafe fn free_pinned_vram(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        mem: vk::DeviceMemory,
    ) {
        if mem != vk::DeviceMemory::null() {
            // SAFETY: caller ensures GPU is done with `mem`.
            unsafe { (fp.free_memory)(device, mem, std::ptr::null()) };
        }
    }

    /// Counts `(vram_slabs, host_slabs)` currently allocated.
    #[must_use]
    pub fn slab_counts(&self) -> (usize, usize) {
        (
            self.vram.slabs.iter().filter(|s| s.is_some()).count(),
            self.host.slabs.iter().filter(|s| s.is_some()).count(),
        )
    }

    /// Total bytes backed by allocated VRAM slabs.
    #[must_use]
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.vram.slabs.iter().filter(|s| s.is_some()).count() as u64 * self.vram.slab_size()
    }

    /// Total bytes backed by allocated host-RAM slabs.
    #[must_use]
    pub fn host_allocated_bytes(&self) -> u64 {
        self.host.slabs.iter().filter(|s| s.is_some()).count() as u64 * self.host.slab_size()
    }

    /// Frees upper empty VRAM slabs whose pages are free in `tiering` and no
    /// longer referenced by pending GPU work. Returns how many slabs were freed.
    ///
    /// # Safety
    /// `device` and `fp` must be valid.
    pub unsafe fn reclaim_empty_vram_slabs(
        &mut self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tiering: &vkpager_core::Tiering,
        target_max_slabs: usize,
        cur_app: u64,
        cur_mig: u64,
    ) -> usize {
        // SAFETY: forwarded to PoolSlabs::reclaim_empty_slabs.
        unsafe {
            self.vram.reclaim_empty_slabs(
                device,
                fp,
                tiering,
                PoolId::Vram,
                target_max_slabs,
                cur_app,
                cur_mig,
            )
        }
    }

    /// Frees upper empty host-RAM slabs whose pages are free in `tiering` and no
    /// longer referenced by pending GPU work. Returns how many slabs were freed.
    ///
    /// # Safety
    /// `device` and `fp` must be valid.
    pub unsafe fn reclaim_empty_host_slabs(
        &mut self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        tiering: &vkpager_core::Tiering,
        target_max_slabs: usize,
        cur_app: u64,
        cur_mig: u64,
    ) -> usize {
        // SAFETY: forwarded to PoolSlabs::reclaim_empty_slabs.
        unsafe {
            self.host.reclaim_empty_slabs(
                device,
                fp,
                tiering,
                PoolId::Host,
                target_max_slabs,
                cur_app,
                cur_mig,
            )
        }
    }

    /// Destroys all slab buffers and memories.
    ///
    /// # Safety
    /// The device must be idle before calling `destroy`.
    pub unsafe fn destroy(&mut self, device: vk::Device, fp: &ash::DeviceFnV1_0) {
        // SAFETY: device is idle during teardown.
        unsafe {
            self.vram.destroy(device, fp);
            self.host.destroy(device, fp);
        }
    }
}

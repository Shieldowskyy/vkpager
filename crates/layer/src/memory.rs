//! Memory hooks: `vkAllocateMemory`, `vkFreeMemory` and requirement queries.
//!
//! Handles returned to the application are the driver's own `VkDeviceMemory`
//! handles (no sub-allocation yet), so no handle translation is needed.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;

use crate::ffi;
use crate::guard::{guard, guard_opt};
use crate::registry::{self, DeviceData, InstanceData, NextFns};
use crate::tier::{Admission, Pool, Tier};
use crate::{config, platform};

const MEMORY_PRIORITY_ALLOCATE_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_238_001);

/// Imports 2 MiB-aligned `MADV_HUGEPAGE` anonymous host RAM regions into Vulkan
/// via `VK_EXT_external_memory_host` so large spilled buffers use 2 MiB Transparent
/// Huge Pages in GPU MMU / IOMMU TLBs instead of fragmented 4 KiB pages.
pub struct HostHugeImporter {
    get_ptr_props: vk::PFN_vkGetMemoryHostPointerPropertiesEXT,
    mappings: Mutex<HashMap<u64, (usize, usize)>>,
}

impl HostHugeImporter {
    /// Probes whether `VK_EXT_external_memory_host` is enabled on `device` and
    /// compatible with 2 MiB host pointer alignment.
    pub fn probe(
        instance: &InstanceData,
        pd: vk::PhysicalDevice,
        device: vk::Device,
        gdpa: vk::PFN_vkGetDeviceProcAddr,
    ) -> Option<Self> {
        if instance.api_version < vk::API_VERSION_1_1 {
            return None;
        }
        // SAFETY: valid device handle and NUL-terminated command name.
        let get_ptr_props: vk::PFN_vkGetMemoryHostPointerPropertiesEXT = unsafe {
            cast_fn(gdpa(
                device,
                c"vkGetMemoryHostPointerPropertiesEXT".as_ptr(),
            ))?
        };

        // SAFETY: querying physical device properties2 through the next layer.
        let get_pd_props2: vk::PFN_vkGetPhysicalDeviceProperties2 = unsafe {
            let p = (instance.next_get_instance_proc_addr)(
                instance.instance.handle(),
                c"vkGetPhysicalDeviceProperties2".as_ptr(),
            );
            let p = if p.is_some() {
                p
            } else {
                (instance.next_get_instance_proc_addr)(
                    instance.instance.handle(),
                    c"vkGetPhysicalDeviceProperties2KHR".as_ptr(),
                )
            };
            cast_fn(p)?
        };
        let mut ext_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ext_props);
        // SAFETY: valid physical device and structure chain.
        unsafe { get_pd_props2(pd, &mut props2) };
        let min_align = ext_props.min_imported_host_pointer_alignment;
        if min_align == 0
            || !min_align.is_power_of_two()
            || platform::HUGE_PAGE_SIZE % min_align != 0
        {
            return None;
        }
        log::info!(
            "2 MiB HugePage host memory import active (VK_EXT_external_memory_host, min_align={min_align})"
        );
        Some(Self {
            get_ptr_props,
            mappings: Mutex::new(HashMap::new()),
        })
    }

    /// Attempts to allocate `size` bytes (`>= 2 MiB`) of 2 MiB-aligned `MADV_HUGEPAGE`
    /// host RAM and import it via `VK_EXT_external_memory_host`, preferring
    /// `preferred_host_type` and falling back to any other type in `host_visible_mask`.
    /// Returns `None` on any driver refusal so callers fall back cleanly to `vkAllocateMemory`.
    ///
    /// # Safety
    /// `device` and `fp` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_alloc(
        &self,
        device: vk::Device,
        fp: &ash::DeviceFnV1_0,
        size: u64,
        allowed_type_bits: u32,
        host_visible_mask: u32,
        preferred_host_type: u32,
        alloc_flags: vk::MemoryAllocateFlags,
    ) -> Option<(vk::DeviceMemory, u32)> {
        if size < platform::HUGE_PAGE_SIZE || host_visible_mask == 0 {
            return None;
        }
        let (ptr, aligned_len) = platform::alloc_hugepage_ram(size)?;
        let mut ptr_props = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `ptr` is a live 2 MiB-aligned host mapping.
        let pr = unsafe {
            (self.get_ptr_props)(
                device,
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                ptr,
                &mut ptr_props,
            )
        };
        let usable = ptr_props.memory_type_bits & allowed_type_bits & host_visible_mask;
        if pr != vk::Result::SUCCESS || usable == 0 {
            // SAFETY: import was not performed; safe to unmap immediately.
            unsafe { platform::free_hugepage_ram(ptr, aligned_len) };
            return None;
        }
        let chosen_type =
            if preferred_host_type < 32 && (usable & (1u32 << preferred_host_type)) != 0 {
                preferred_host_type
            } else {
                usable.trailing_zeros()
            };

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(ptr);
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(alloc_flags);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(aligned_len as u64)
            .memory_type_index(chosen_type)
            .push_next(&mut import_info);
        if !alloc_flags.is_empty() {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        let mut mem = vk::DeviceMemory::null();
        // SAFETY: `alloc_info`, `import_info`, and `flags_info` live across the call.
        let res = unsafe { (fp.allocate_memory)(device, &alloc_info, std::ptr::null(), &mut mem) };
        if res != vk::Result::SUCCESS || mem == vk::DeviceMemory::null() {
            // SAFETY: `vkAllocateMemory` failed, so the driver owns no reference to `ptr`.
            unsafe { platform::free_hugepage_ram(ptr, aligned_len) };
            return None;
        }
        self.mappings
            .lock()
            .insert(vk::Handle::as_raw(mem), (ptr as usize, aligned_len));
        Some((mem, chosen_type))
    }

    /// Unmaps the 2 MiB HugePage backing for `raw_mem`, if it was imported by us.
    ///
    /// # Safety
    /// Must be called AFTER `vkFreeMemory` has returned for `raw_mem`.
    pub unsafe fn on_free_driver_memory(&self, raw_mem: u64) {
        if let Some((addr, len)) = self.mappings.lock().remove(&raw_mem) {
            // SAFETY: driver already unpinned `raw_mem`.
            unsafe { platform::free_hugepage_ram(addr as *mut c_void, len) };
        }
    }

    /// Unmaps any remaining mappings after `vkDestroyDevice` returns.
    ///
    /// # Safety
    /// Must be called AFTER `vkDestroyDevice` has returned.
    pub unsafe fn drain_unfreed(&self) {
        let leaked: Vec<(usize, usize)> = self.mappings.lock().drain().map(|(_, v)| v).collect();
        for (addr, len) in leaked {
            // SAFETY: device is destroyed, so no GPU/driver references remain.
            unsafe { platform::free_hugepage_ram(addr as *mut c_void, len) };
        }
    }
}

/// Live `VK_EXT_memory_budget` query handle, safe to share with the worker thread.
#[derive(Clone, Copy)]
pub struct BudgetProber {
    pd: vk::PhysicalDevice,
    get_props2: vk::PFN_vkGetPhysicalDeviceMemoryProperties2,
}

// SAFETY: `vkGetPhysicalDeviceMemoryProperties2` is a read-only physical-device query.
unsafe impl Send for BudgetProber {}
// SAFETY: thread-safe read-only query.
unsafe impl Sync for BudgetProber {}

impl BudgetProber {
    /// Samples `(heap_budget, heap_usage)` for every memory heap.
    #[must_use]
    pub fn sample(&self) -> Vec<(u64, u64)> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `VK_EXT_memory_budget` support was verified at creation.
        unsafe { (self.get_props2)(self.pd, &mut props2) };
        budget
            .heap_budget
            .iter()
            .copied()
            .zip(budget.heap_usage.iter().copied())
            .collect()
    }
}

/// Checks kill switch, built-in compositor list, and allow/deny env patterns.
pub fn is_app_allowed(cfg: &config::LayerConfig, instance: &InstanceData) -> bool {
    let mut candidates = platform::process_names();
    if let Some(name) = &instance.app_name {
        if !candidates.contains(name) {
            candidates.push(name.clone());
        }
    }
    let allowed = crate::safety::AppFilter::is_allowed(cfg, &candidates);
    if !allowed {
        log::info!("application {candidates:?} bypassed by allow/deny policy or kill switch");
    }
    allowed
}

/// Creates a `BudgetProber` when `VK_EXT_memory_budget` is available on Vulkan 1.1+.
pub fn create_budget_prober(
    instance: &InstanceData,
    pd: vk::PhysicalDevice,
) -> Option<BudgetProber> {
    let major = vk::api_version_major(instance.api_version);
    let minor = vk::api_version_minor(instance.api_version);
    if major < 1 || (major == 1 && minor < 1) {
        return None;
    }
    // SAFETY: valid instance and physical device.
    let supported = unsafe { instance.instance.enumerate_device_extension_properties(pd) }
        .is_ok_and(|exts| {
            exts.iter().any(|e| {
                e.extension_name_as_c_str()
                    .is_ok_and(|n| n == ash::ext::memory_budget::NAME)
            })
        });
    if !supported {
        return None;
    }
    // SAFETY: querying an instance function by name through the next layer.
    let f = unsafe {
        (instance.next_get_instance_proc_addr)(
            instance.instance.handle(),
            c"vkGetPhysicalDeviceMemoryProperties2".as_ptr(),
        )
    };
    // SAFETY: a non-null result has the documented signature.
    let get_props2: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties2> = unsafe { cast_fn(f) };
    get_props2.map(|get_props2| BudgetProber { pd, get_props2 })
}

/// Builds the tiering state for a new device, or `None` to pass through.
pub fn build_tier(
    instance: &InstanceData,
    physical_device: vk::PhysicalDevice,
) -> (Option<Arc<Tier>>, Option<BudgetProber>) {
    let cfg = config::get();
    if !cfg.mode.uses_tiering() || !is_app_allowed(cfg, instance) {
        return (None, None);
    }
    // SAFETY: `physical_device` was just used to create a device.
    let props = unsafe {
        instance
            .instance
            .get_physical_device_memory_properties(physical_device)
    };
    let prober = create_budget_prober(instance, physical_device);
    let budgets: Vec<u64> = prober
        .as_ref()
        .map(|p| p.sample().into_iter().map(|(b, _)| b).collect())
        .unwrap_or_default();
    let tier = Tier::plan(cfg, &props, &budgets, platform::total_ram_bytes()).map(Arc::new);
    match &tier {
        Some(t) => log::info!(
            "tier mode active; spilling to host memory type {}",
            t.fallback_type()
        ),
        None => log::info!("tier mode requested but not applicable; passing through"),
    }
    (tier, prober)
}

/// Reinterprets a loader function pointer as the concrete signature `T`.
///
/// # Safety
/// `T` must be the function pointer type matching the name `f` was looked up by.
pub unsafe fn cast_fn<T: Copy>(f: vk::PFN_vkVoidFunction) -> Option<T> {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of_val(&f));
    // SAFETY: guaranteed by the caller; both are plain function pointers.
    f.map(|f| unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&f) })
}

/// Looks up optional next-layer entry points by name.
pub fn resolve_next(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> NextFns {
    // SAFETY: each name is paired with its own signature below.
    let get = |name: &std::ffi::CStr| unsafe { gdpa(device, name.as_ptr()) };
    unsafe {
        NextFns {
            buffer_requirements2: cast_fn(get(c"vkGetBufferMemoryRequirements2")),
            buffer_requirements2_khr: cast_fn(get(c"vkGetBufferMemoryRequirements2KHR")),
            image_requirements2: cast_fn(get(c"vkGetImageMemoryRequirements2")),
            image_requirements2_khr: cast_fn(get(c"vkGetImageMemoryRequirements2KHR")),
            device_buffer_requirements: cast_fn(get(c"vkGetDeviceBufferMemoryRequirements")),
            device_buffer_requirements_khr: cast_fn(get(c"vkGetDeviceBufferMemoryRequirementsKHR")),
            device_image_requirements: cast_fn(get(c"vkGetDeviceImageMemoryRequirements")),
            device_image_requirements_khr: cast_fn(get(c"vkGetDeviceImageMemoryRequirementsKHR")),
            get_device_queue2: cast_fn(get(c"vkGetDeviceQueue2")),
            set_device_memory_priority: cast_fn(get(c"vkSetDeviceMemoryPriorityEXT")),
            map_memory2: cast_fn(get(c"vkMapMemory2")),
            map_memory2_khr: cast_fn(get(c"vkMapMemory2KHR")),
            unmap_memory2: cast_fn(get(c"vkUnmapMemory2")),
            unmap_memory2_khr: cast_fn(get(c"vkUnmapMemory2KHR")),
            opaque_capture_address: cast_fn(get(c"vkGetDeviceMemoryOpaqueCaptureAddress")),
            opaque_capture_address_khr: cast_fn(get(c"vkGetDeviceMemoryOpaqueCaptureAddressKHR")),
            set_debug_utils_object_name: cast_fn(get(c"vkSetDebugUtilsObjectNameEXT")),
            set_debug_utils_object_tag: cast_fn(get(c"vkSetDebugUtilsObjectTagEXT")),
        }
    }
}

/// Returns our hook for a device-level function resolved via `vkGetInstanceProcAddr`.
/// Every hook checks device state dynamically and forwards cleanly when inactive.
pub fn instance_device_hook(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkAllocateMemory" => void_fn!(allocate_memory),
        b"vkFreeMemory" => void_fn!(free_memory),
        b"vkGetBufferMemoryRequirements" => void_fn!(get_buffer_memory_requirements),
        b"vkGetImageMemoryRequirements" => void_fn!(get_image_memory_requirements),
        b"vkGetBufferMemoryRequirements2" => void_fn!(get_buffer_memory_requirements2),
        b"vkGetBufferMemoryRequirements2KHR" => void_fn!(get_buffer_memory_requirements2_khr),
        b"vkGetImageMemoryRequirements2" => void_fn!(get_image_memory_requirements2),
        b"vkGetImageMemoryRequirements2KHR" => void_fn!(get_image_memory_requirements2_khr),
        b"vkGetDeviceBufferMemoryRequirements" => void_fn!(get_device_buffer_memory_requirements),
        b"vkGetDeviceBufferMemoryRequirementsKHR" => {
            void_fn!(get_device_buffer_memory_requirements_khr)
        }
        b"vkGetDeviceImageMemoryRequirements" => void_fn!(get_device_image_memory_requirements),
        b"vkGetDeviceImageMemoryRequirementsKHR" => {
            void_fn!(get_device_image_memory_requirements_khr)
        }
        b"vkGetDeviceQueue" => void_fn!(get_device_queue),
        b"vkGetDeviceQueue2" => void_fn!(get_device_queue2),
        b"vkQueueWaitIdle" => void_fn!(queue_wait_idle),
        b"vkDeviceWaitIdle" => void_fn!(device_wait_idle),
        b"vkGetDeviceMemoryCommitment" => void_fn!(get_device_memory_commitment),
        b"vkSetDeviceMemoryPriorityEXT" => void_fn!(set_device_memory_priority),
        b"vkMapMemory" => void_fn!(map_memory),
        b"vkUnmapMemory" => void_fn!(unmap_memory),
        b"vkMapMemory2" => void_fn!(map_memory2),
        b"vkMapMemory2KHR" => void_fn!(map_memory2_khr),
        b"vkUnmapMemory2" => void_fn!(unmap_memory2),
        b"vkUnmapMemory2KHR" => void_fn!(unmap_memory2_khr),
        b"vkGetDeviceMemoryOpaqueCaptureAddress" => void_fn!(get_opaque_capture_address),
        b"vkGetDeviceMemoryOpaqueCaptureAddressKHR" => void_fn!(get_opaque_capture_address_khr),
        b"vkSetDebugUtilsObjectNameEXT" => void_fn!(set_debug_utils_object_name),
        b"vkSetDebugUtilsObjectTagEXT" => void_fn!(set_debug_utils_object_tag),
        _ => None,
    }
}

/// Returns our hook for a device-level function, if it should be hooked.
pub fn device_hook(name: &[u8], data: &DeviceData) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkGetDeviceQueue" if data.sparse.is_some() || data.hud.is_some() => {
            return void_fn!(get_device_queue);
        }
        b"vkGetDeviceQueue2"
            if (data.sparse.is_some() || data.hud.is_some())
                && data.next.get_device_queue2.is_some() =>
        {
            return void_fn!(get_device_queue2);
        }
        _ => {}
    }
    data.tier.as_ref()?;
    match name {
        b"vkAllocateMemory" => void_fn!(allocate_memory),
        b"vkFreeMemory" => void_fn!(free_memory),
        b"vkGetBufferMemoryRequirements" => void_fn!(get_buffer_memory_requirements),
        b"vkGetImageMemoryRequirements" => void_fn!(get_image_memory_requirements),
        b"vkGetBufferMemoryRequirements2" if data.next.buffer_requirements2.is_some() => {
            void_fn!(get_buffer_memory_requirements2)
        }
        b"vkGetBufferMemoryRequirements2KHR" if data.next.buffer_requirements2_khr.is_some() => {
            void_fn!(get_buffer_memory_requirements2_khr)
        }
        b"vkGetImageMemoryRequirements2" if data.next.image_requirements2.is_some() => {
            void_fn!(get_image_memory_requirements2)
        }
        b"vkGetImageMemoryRequirements2KHR" if data.next.image_requirements2_khr.is_some() => {
            void_fn!(get_image_memory_requirements2_khr)
        }
        b"vkGetDeviceBufferMemoryRequirements"
            if data.next.device_buffer_requirements.is_some() =>
        {
            void_fn!(get_device_buffer_memory_requirements)
        }
        b"vkGetDeviceBufferMemoryRequirementsKHR"
            if data.next.device_buffer_requirements_khr.is_some() =>
        {
            void_fn!(get_device_buffer_memory_requirements_khr)
        }
        b"vkGetDeviceImageMemoryRequirements" if data.next.device_image_requirements.is_some() => {
            void_fn!(get_device_image_memory_requirements)
        }
        b"vkGetDeviceImageMemoryRequirementsKHR"
            if data.next.device_image_requirements_khr.is_some() =>
        {
            void_fn!(get_device_image_memory_requirements_khr)
        }
        b"vkGetDeviceQueue" if data.sparse.is_some() => void_fn!(get_device_queue),
        b"vkGetDeviceQueue2" if data.sparse.is_some() && data.next.get_device_queue2.is_some() => {
            void_fn!(get_device_queue2)
        }
        b"vkQueueWaitIdle" if data.sparse.is_some() => void_fn!(queue_wait_idle),
        b"vkDeviceWaitIdle" if data.sparse.is_some() => void_fn!(device_wait_idle),
        b"vkGetDeviceMemoryCommitment" if data.sparse.is_some() => {
            void_fn!(get_device_memory_commitment)
        }
        b"vkSetDeviceMemoryPriorityEXT"
            if data.sparse.is_some() && data.next.set_device_memory_priority.is_some() =>
        {
            void_fn!(set_device_memory_priority)
        }
        b"vkMapMemory" if data.sparse.is_some() => void_fn!(map_memory),
        b"vkUnmapMemory" if data.sparse.is_some() => void_fn!(unmap_memory),
        b"vkMapMemory2" if data.sparse.is_some() && data.next.map_memory2.is_some() => {
            void_fn!(map_memory2)
        }
        b"vkMapMemory2KHR" if data.sparse.is_some() && data.next.map_memory2_khr.is_some() => {
            void_fn!(map_memory2_khr)
        }
        b"vkUnmapMemory2" if data.sparse.is_some() && data.next.unmap_memory2.is_some() => {
            void_fn!(unmap_memory2)
        }
        b"vkUnmapMemory2KHR" if data.sparse.is_some() && data.next.unmap_memory2_khr.is_some() => {
            void_fn!(unmap_memory2_khr)
        }
        b"vkGetDeviceMemoryOpaqueCaptureAddress"
            if data.sparse.is_some() && data.next.opaque_capture_address.is_some() =>
        {
            void_fn!(get_opaque_capture_address)
        }
        b"vkGetDeviceMemoryOpaqueCaptureAddressKHR"
            if data.sparse.is_some() && data.next.opaque_capture_address_khr.is_some() =>
        {
            void_fn!(get_opaque_capture_address_khr)
        }
        b"vkSetDebugUtilsObjectNameEXT"
            if data.sparse.is_some() && data.next.set_debug_utils_object_name.is_some() =>
        {
            void_fn!(set_debug_utils_object_name)
        }
        b"vkSetDebugUtilsObjectTagEXT"
            if data.sparse.is_some() && data.next.set_debug_utils_object_tag.is_some() =>
        {
            void_fn!(set_debug_utils_object_tag)
        }
        _ => None,
    }
}

fn device_data(device: vk::Device) -> Option<Arc<DeviceData>> {
    device_data_for(device)
}

/// Finds the device data for any dispatchable handle (device, queue, command buffer).
pub fn device_data_for<H: vk::Handle>(handle: H) -> Option<Arc<DeviceData>> {
    // SAFETY: the loader hands us valid dispatchable handles.
    let key = unsafe { ffi::dispatch_key(handle.as_raw() as usize) };
    registry::device(key)
}

/// Only plain allocations may be redirected. Dedicated, exported, imported,
/// capture-replay, device-mask, and any unknown structure keep their requested type.
/// `VkMemoryAllocateFlagsInfo` with `deviceMask == 0` and only `DEVICE_ADDRESS`
/// is permitted so VKD3D-Proton / DXVK heaps can spill cleanly when allowed.
unsafe fn chain_is_redirectable(mut next: *const c_void) -> bool {
    const FLAGS: vk::StructureType = vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO;
    while !next.is_null() {
        let base = next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: every structure in a valid pNext chain starts with sType/pNext.
        let (s_type, following) = unsafe { ((*base).s_type, (*base).p_next) };
        match s_type {
            s if s == MEMORY_PRIORITY_ALLOCATE_INFO_EXT => {}
            s if s == FLAGS => {
                // SAFETY: matched sType.
                let fi = unsafe { &*next.cast::<vk::MemoryAllocateFlagsInfo<'_>>() };
                if fi.device_mask != 0
                    || !(fi.flags & !vk::MemoryAllocateFlags::DEVICE_ADDRESS).is_empty()
                {
                    return false;
                }
            }
            _ => return false,
        }
        next = following.cast();
    }
    true
}

type Forward<'a> = &'a dyn Fn(*const vk::MemoryAllocateInfo<'_>) -> vk::Result;

/// Hook for `vkAllocateMemory`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn allocate_memory(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    let Some(data) = device_data(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let forward = |i: *const vk::MemoryAllocateInfo<'_>| {
        // SAFETY: forwarding application arguments (or a copy of them) unchanged.
        unsafe { (data.fp.allocate_memory)(device, i, allocator, out) }
    };
    let Some(tier) = data.tier.as_ref() else {
        return forward(info);
    };
    if let Some(sparse) = data.sparse.as_ref() {
        // SAFETY: `info` and `out` are valid for the call.
        let minted = guard_opt(|| unsafe { sparse.try_virtual_allocate(tier, &*info, out) })
            .unwrap_or(false);
        if minted {
            if let Some(track) = data.track.as_ref() {
                // SAFETY: `minted` wrote `*out`; `info` is valid.
                let (handle, size) = unsafe { (vk::Handle::as_raw(*out), (*info).allocation_size) };
                track.on_allocate(handle, size, false);
            }
            return vk::Result::SUCCESS;
        }
    }
    // If a non-vmem ReBAR or pure DEVICE_LOCAL allocation exceeds the current
    // VRAM budget while sparse mode is active, evict cold sparse textures first
    // so ReBAR upload buffers and pinned allocations stay in real physical VRAM.
    if let Some(sparse) = data.sparse.as_ref() {
        // SAFETY: `info` is valid for the call.
        let (size, mem_type) = unsafe { ((*info).allocation_size, (*info).memory_type_index) };
        if tier.is_rebar_device_local(mem_type) || tier.is_pure_device_local(mem_type) {
            guard((), || sparse.evict_for_vram_need(size));
        }
    }
    // SAFETY: `info` is valid for the call.
    let result = guard_opt(|| unsafe {
        tiered_allocate(
            device,
            &data.fp,
            tier,
            data.sparse.as_deref(),
            &*info,
            &forward,
            out,
        )
    })
    .unwrap_or_else(|| forward(info));
    if result == vk::Result::SUCCESS {
        if let Some(track) = data.track.as_ref() {
            // SAFETY: success means `*out` holds the new handle; `info` is valid.
            let (handle, size, pinned) = unsafe {
                (
                    vk::Handle::as_raw(*out),
                    (*info).allocation_size,
                    chain_pins((*info).p_next),
                )
            };
            track.on_allocate(handle, size, pinned);
        }
    }
    result
}

/// Memory shared with other APIs or addressed by raw pointers must stay put:
/// anything beyond a priority hint, dedicated marker, or empty alloc flags pins it.
unsafe fn chain_pins(mut next: *const c_void) -> bool {
    const DEDICATED: vk::StructureType = vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO;
    const FLAGS: vk::StructureType = vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO;
    while !next.is_null() {
        let base = next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: nodes of a valid pNext chain start with sType/pNext.
        let (s_type, following) = unsafe { ((*base).s_type, (*base).p_next) };
        match s_type {
            s if s == MEMORY_PRIORITY_ALLOCATE_INFO_EXT || s == DEDICATED => {}
            s if s == FLAGS => {
                // SAFETY: matched sType.
                let fi = unsafe { &*next.cast::<vk::MemoryAllocateFlagsInfo<'_>>() };
                if fi.flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS) {
                    return true;
                }
            }
            _ => return true,
        }
        next = following.cast();
    }
    false
}

unsafe fn extract_alloc_flags(mut next: *const c_void) -> vk::MemoryAllocateFlags {
    const FLAGS: vk::StructureType = vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO;
    let mut out = vk::MemoryAllocateFlags::empty();
    while !next.is_null() {
        let base = next.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: valid pNext chain.
        let (s_type, following) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == FLAGS {
            // SAFETY: matched sType.
            let fi = unsafe { &*next.cast::<vk::MemoryAllocateFlagsInfo<'_>>() };
            out |= fi.flags;
        }
        next = following.cast();
    }
    out
}

unsafe fn tiered_allocate(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    tier: &Tier,
    sparse: Option<&crate::sparse::SparseEngine>,
    info: &vk::MemoryAllocateInfo<'_>,
    forward: Forward<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    let (size, memory_type) = (info.allocation_size, info.memory_type_index);
    // SAFETY: the chain belongs to a valid allocate info.
    let redirectable = unsafe { chain_is_redirectable(info.p_next) };
    match tier.admit(memory_type, size, redirectable) {
        Admission::Untracked => forward(info),
        Admission::Vram(heap) => {
            let mut result = forward(info);
            if result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                && sparse.is_some_and(|s| s.emergency_reclaim_vram(size) > 0)
            {
                result = forward(info);
            }
            if result == vk::Result::SUCCESS {
                // SAFETY: success means `*out` holds the new handle.
                tier.commit(vk::Handle::as_raw(unsafe { *out }), size, Pool::Vram(heap));
                return result;
            }
            tier.release_vram(heap, size);
            // Spilling after a real failure can only help: the app would fail anyway,
            // so bypass the soft host pool cap (`force_host = true`) and let the OS/driver decide.
            if result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                && redirectable
                && tier.is_spillable(memory_type)
                && unsafe { spill(device, fp, tier, info, forward, out, true) }
            {
                return vk::Result::SUCCESS;
            }
            result
        }
        Admission::Spill(heap) => {
            // SAFETY: as above.
            if unsafe { spill(device, fp, tier, info, forward, out, false) } {
                return vk::Result::SUCCESS;
            }
            // Host pool exhausted or refused: behave exactly as without the layer.
            tier.force_vram(heap, size);
            let mut result = forward(info);
            if result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                && sparse.is_some_and(|s| s.emergency_reclaim_vram(size) > 0)
            {
                result = forward(info);
            }
            if result == vk::Result::SUCCESS {
                // SAFETY: success means `*out` holds the new handle.
                tier.commit(vk::Handle::as_raw(unsafe { *out }), size, Pool::Vram(heap));
            } else {
                tier.release_vram(heap, size);
            }
            result
        }
    }
}

/// Retries an allocation on the host fallback type (preferring 2 MiB HugePage
/// host import for allocations >= 2 MiB when `VK_EXT_external_memory_host` is active).
unsafe fn spill(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    tier: &Tier,
    info: &vk::MemoryAllocateInfo<'_>,
    forward: Forward<'_>,
    out: *mut vk::DeviceMemory,
    force_host: bool,
) -> bool {
    let size = info.allocation_size;
    if force_host {
        tier.force_host(size);
    } else if !tier.host_reserve(size) {
        return false;
    }
    let fb_type = tier.fallback_type();
    if let Some(imp) = tier.huge_importer() {
        // SAFETY: `info.p_next` is valid.
        let flags = unsafe { extract_alloc_flags(info.p_next) };
        // Never back `DEVICE_ADDRESS` (BDA / Ray Tracing / Lumen) allocations
        // with `VK_EXT_external_memory_host` imported host pointers.
        if !flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS) {
            if let Some((huge_mem, chosen_type)) = unsafe {
                imp.try_alloc(
                    device,
                    fp,
                    size,
                    u32::MAX,
                    tier.host_visible_mask(),
                    fb_type,
                    flags,
                )
            } {
                // SAFETY: `out` is writable.
                unsafe { *out = huge_mem };
                tier.commit(vk::Handle::as_raw(huge_mem), size, Pool::Host);
                log::info!(
                    "spilled {} MiB to 2 MiB HugePage host memory (type {chosen_type})",
                    size >> 20
                );
                return true;
            }
        }
    }
    let mut copy = *info;
    copy.memory_type_index = fb_type;
    if forward(&copy) == vk::Result::SUCCESS {
        // SAFETY: success means `*out` holds the new handle.
        tier.commit(vk::Handle::as_raw(unsafe { *out }), size, Pool::Host);
        log::info!("spilled {} MiB to host memory", size >> 20);
        true
    } else {
        tier.host_release(size);
        false
    }
}

/// Hook for `vkFreeMemory`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn free_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    if let (Some(sparse), Some(tier)) = (&data.sparse, &data.tier) {
        let handled = guard_opt(|| sparse.free_memory(device, &data.fp, tier, memory, allocator))
            .unwrap_or(false);
        if handled {
            if let Some(track) = &data.track {
                guard((), || track.on_free(vk::Handle::as_raw(memory)));
            }
            return;
        }
    }
    let raw = vk::Handle::as_raw(memory);
    if let Some(tier) = &data.tier {
        guard((), || tier.release_handle(raw));
    }
    if let Some(track) = &data.track {
        guard((), || track.on_free(raw));
    }
    // SAFETY: forwarding application arguments unchanged.
    unsafe { (data.fp.free_memory)(device, memory, allocator) };
    if let Some(tier) = &data.tier {
        // SAFETY: driver `vkFreeMemory` already returned, so any imported host pointer is unpinned.
        guard((), || unsafe { tier.post_free_driver_memory(raw) });
    }
}

/// Hook for `vkGetDeviceQueue` that hides layer-owned private queues.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    let hidden = data.sparse.as_ref().is_some_and(|s| {
        guard_opt(|| {
            s.is_hidden_queue(
                queue_family_index,
                vk::DeviceQueueCreateFlags::empty(),
                queue_index,
            )
        })
        .unwrap_or(false)
    });
    if hidden {
        log::warn!(
            "app requested hidden layer queue ({queue_family_index}, {queue_index}); returning null"
        );
        if !p_queue.is_null() {
            // SAFETY: caller provides writable output pointer.
            unsafe { *p_queue = vk::Queue::null() };
        }
        return;
    }
    // SAFETY: forwarding application arguments unchanged.
    unsafe { (data.fp.get_device_queue)(device, queue_family_index, queue_index, p_queue) };
    if !p_queue.is_null() {
        // SAFETY: driver just wrote `*p_queue`.
        let q = unsafe { *p_queue };
        if q != vk::Queue::null() {
            if let Some(sparse) = &data.sparse {
                guard((), || sparse.register_app_queue(q, queue_family_index));
            }
            if let Some(hud) = &data.hud {
                guard((), || hud.register_queue(q, queue_family_index));
            }
        }
    }
}

/// Hook for `vkGetDeviceQueue2` that hides layer-owned private queues.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_device_queue2(
    device: vk::Device,
    info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    let Some(next) = data.next.get_device_queue2 else {
        return;
    };
    if !info.is_null() {
        // SAFETY: `info` is valid for the call.
        let i = unsafe { &*info };
        let hidden = data.sparse.as_ref().is_some_and(|s| {
            guard_opt(|| s.is_hidden_queue(i.queue_family_index, i.flags, i.queue_index))
                .unwrap_or(false)
        });
        if hidden {
            log::warn!(
                "app requested hidden layer queue ({}, {}); returning null",
                i.queue_family_index,
                i.queue_index
            );
            if !p_queue.is_null() {
                // SAFETY: caller provides writable output pointer.
                unsafe { *p_queue = vk::Queue::null() };
            }
            return;
        }
    }
    // SAFETY: forwarding application arguments unchanged.
    unsafe { next(device, info, p_queue) };
    if !info.is_null() && !p_queue.is_null() {
        // SAFETY: `info` is valid and driver just wrote `*p_queue`.
        let (family, q) = unsafe { ((*info).queue_family_index, *p_queue) };
        if q != vk::Queue::null() {
            if let Some(sparse) = &data.sparse {
                guard((), || sparse.register_app_queue(q, family));
            }
            if let Some(hud) = &data.hud {
                guard((), || hud.register_queue(q, family));
            }
        }
    }
}

/// Hook for `vkQueueWaitIdle` that serializes shared migrator queues and
/// trips the device-lost circuit breaker if observed.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_wait_idle(queue: vk::Queue) -> vk::Result {
    let Some(data) = device_data_for(queue) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let res = if let Some(sparse) = &data.sparse {
        let shared = guard_opt(|| sparse.shares_migrator_queue(queue)).unwrap_or(false);
        if shared {
            let _gate = sparse.submit_gate.lock();
            // SAFETY: externally synchronized against layer-owned migrator queue work.
            unsafe { (data.fp.queue_wait_idle)(queue) }
        } else {
            // SAFETY: forwarding unchanged.
            unsafe { (data.fp.queue_wait_idle)(queue) }
        }
    } else {
        // SAFETY: forwarding unchanged.
        unsafe { (data.fp.queue_wait_idle)(queue) }
    };
    if res == vk::Result::ERROR_DEVICE_LOST {
        if let Some(sparse) = &data.sparse {
            guard((), || sparse.watchdog.mark_device_lost("vkQueueWaitIdle"));
        }
    }
    res
}

/// Hook for `vkDeviceWaitIdle` that serializes against layer-owned queues.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn device_wait_idle(device: vk::Device) -> vk::Result {
    let Some(data) = device_data(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if let Some(sparse) = &data.sparse {
        let _gpu = sparse.gpu_serial.lock();
        let _st = sparse.state.lock();
        let _gate = sparse.submit_gate.lock();
        // SAFETY: externally synchronized against our private queues.
        return unsafe { (data.fp.device_wait_idle)(device) };
    }
    // SAFETY: forwarding unchanged.
    unsafe { (data.fp.device_wait_idle)(device) }
}

/// Hook for `vkGetDeviceMemoryCommitment` handling virtual `vmem` handles.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_device_memory_commitment(
    device: vk::Device,
    memory: vk::DeviceMemory,
    p_committed: *mut vk::DeviceSize,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    if let Some(bytes) = data
        .sparse
        .as_ref()
        .and_then(|s| guard_opt(|| s.memory_commitment(memory)).flatten())
    {
        if !p_committed.is_null() {
            // SAFETY: caller provides writable output pointer.
            unsafe { *p_committed = bytes };
        }
        return;
    }
    // SAFETY: forwarding unchanged.
    unsafe { (data.fp.get_device_memory_commitment)(device, memory, p_committed) };
}

/// Hook for `vkMapMemory` rejecting direct CPU maps on virtual handles.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn map_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    flags: vk::MemoryMapFlags,
    pp_data: *mut *mut c_void,
) -> vk::Result {
    let Some(data) = device_data(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    if crate::sparse::resource::is_vmem(vk::Handle::as_raw(memory)) {
        return vk::Result::ERROR_MEMORY_MAP_FAILED;
    }
    // SAFETY: forwarding unchanged.
    unsafe { (data.fp.map_memory)(device, memory, offset, size, flags, pp_data) }
}

/// Hook for `vkUnmapMemory` ignoring virtual handles safely.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    let Some(data) = device_data(device) else {
        return;
    };
    if crate::sparse::resource::is_vmem(vk::Handle::as_raw(memory)) {
        return;
    }
    // SAFETY: forwarding unchanged.
    unsafe { (data.fp.unmap_memory)(device, memory) };
}

macro_rules! map_memory2_hook {
    ($name:ident, $field:ident) => {
        /// Hook for a `vkMapMemory2` variant rejecting direct CPU maps on virtual handles.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        pub unsafe extern "system" fn $name(
            device: vk::Device,
            info: *const vk::MemoryMapInfoKHR<'_>,
            pp_data: *mut *mut c_void,
        ) -> vk::Result {
            let Some(data) = device_data(device) else {
                return vk::Result::ERROR_UNKNOWN;
            };
            let Some(next) = data.next.$field else {
                return vk::Result::ERROR_UNKNOWN;
            };
            if !info.is_null() {
                // SAFETY: `info` is valid for the call.
                let mem = unsafe { (*info).memory };
                if crate::sparse::resource::is_vmem(vk::Handle::as_raw(mem)) {
                    return vk::Result::ERROR_MEMORY_MAP_FAILED;
                }
            }
            // SAFETY: forwarding unchanged.
            unsafe { next(device, info, pp_data) }
        }
    };
}
map_memory2_hook!(map_memory2, map_memory2);
map_memory2_hook!(map_memory2_khr, map_memory2_khr);

macro_rules! unmap_memory2_hook {
    ($name:ident, $field:ident) => {
        /// Hook for a `vkUnmapMemory2` variant ignoring virtual handles safely.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        pub unsafe extern "system" fn $name(
            device: vk::Device,
            info: *const vk::MemoryUnmapInfoKHR<'_>,
        ) -> vk::Result {
            let Some(data) = device_data(device) else {
                return vk::Result::ERROR_UNKNOWN;
            };
            let Some(next) = data.next.$field else {
                return vk::Result::SUCCESS;
            };
            if !info.is_null() {
                // SAFETY: `info` is valid for the call.
                let mem = unsafe { (*info).memory };
                if crate::sparse::resource::is_vmem(vk::Handle::as_raw(mem)) {
                    return vk::Result::SUCCESS;
                }
            }
            // SAFETY: forwarding unchanged.
            unsafe { next(device, info) }
        }
    };
}
unmap_memory2_hook!(unmap_memory2, unmap_memory2);
unmap_memory2_hook!(unmap_memory2_khr, unmap_memory2_khr);

/// Hook for `vkSetDeviceMemoryPriorityEXT` translating or skipping virtual handles.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn set_device_memory_priority(
    device: vk::Device,
    memory: vk::DeviceMemory,
    priority: f32,
) {
    guard((), || {
        let Some(data) = device_data(device) else {
            return;
        };
        let Some(next) = data.next.set_device_memory_priority else {
            return;
        };
        if let Some(sparse) = &data.sparse {
            if let Some(reals) = sparse.all_real_backings_of(memory) {
                for real in reals {
                    // SAFETY: forwarding materialized driver backing handle.
                    unsafe { next(device, real, priority) };
                }
                return;
            }
        }
        if crate::sparse::resource::is_vmem(vk::Handle::as_raw(memory)) {
            return;
        }
        // SAFETY: forwarding unchanged.
        unsafe { next(device, memory, priority) };
    });
}

macro_rules! opaque_capture_addr_hook {
    ($name:ident, $field:ident) => {
        /// Hook for `vkGetDeviceMemoryOpaqueCaptureAddress(KHR)` translating virtual handles.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        pub unsafe extern "system" fn $name(
            device: vk::Device,
            info: *const vk::DeviceMemoryOpaqueCaptureAddressInfo<'_>,
        ) -> u64 {
            guard(0, || {
                let Some(data) = device_data(device) else {
                    return 0;
                };
                let Some(next) = data.next.$field else {
                    return 0;
                };
                if info.is_null() {
                    // SAFETY: forwarding unchanged.
                    return unsafe { next(device, info) };
                }
                // SAFETY: `info` is valid for the call.
                let orig = unsafe { &*info };
                if let Some(sparse) = &data.sparse {
                    if let Some(real_opt) = sparse.real_backing_of(orig.memory) {
                        return real_opt.map_or(0, |real| {
                            let mut patched = *orig;
                            patched.memory = real;
                            // SAFETY: forwarding with materialized real handle.
                            unsafe { next(device, &patched) }
                        });
                    }
                }
                if crate::sparse::resource::is_vmem(vk::Handle::as_raw(orig.memory)) {
                    return 0;
                }
                // SAFETY: forwarding unchanged.
                unsafe { next(device, info) }
            })
        }
    };
}
opaque_capture_addr_hook!(get_opaque_capture_address, opaque_capture_address);
opaque_capture_addr_hook!(get_opaque_capture_address_khr, opaque_capture_address_khr);

/// Hook for `vkSetDebugUtilsObjectNameEXT` skipping virtual handles.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn set_debug_utils_object_name(
    device: vk::Device,
    info: *const vk::DebugUtilsObjectNameInfoEXT<'_>,
) -> vk::Result {
    let Some(data) = device_data(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(next) = data.next.set_debug_utils_object_name else {
        return vk::Result::SUCCESS;
    };
    if !info.is_null() {
        // SAFETY: `info` is valid.
        let i = unsafe { &*info };
        if i.object_type == vk::ObjectType::DEVICE_MEMORY
            && crate::sparse::resource::is_vmem(i.object_handle)
        {
            return vk::Result::SUCCESS;
        }
    }
    // SAFETY: forwarding unchanged.
    unsafe { next(device, info) }
}

/// Hook for `vkSetDebugUtilsObjectTagEXT` skipping virtual handles.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn set_debug_utils_object_tag(
    device: vk::Device,
    info: *const vk::DebugUtilsObjectTagInfoEXT<'_>,
) -> vk::Result {
    let Some(data) = device_data(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(next) = data.next.set_debug_utils_object_tag else {
        return vk::Result::SUCCESS;
    };
    if !info.is_null() {
        // SAFETY: `info` is valid.
        let i = unsafe { &*info };
        if i.object_type == vk::ObjectType::DEVICE_MEMORY
            && crate::sparse::resource::is_vmem(i.object_handle)
        {
            return vk::Result::SUCCESS;
        }
    }
    // SAFETY: forwarding unchanged.
    unsafe { next(device, info) }
}

fn observe(data: &DeviceData, memory_type_bits: u32) {
    if let Some(tier) = &data.tier {
        guard((), || tier.observe_requirements(memory_type_bits));
    }
}

/// Hook for `vkGetBufferMemoryRequirements`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_buffer_memory_requirements(
    device: vk::Device,
    buffer: vk::Buffer,
    out: *mut vk::MemoryRequirements,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    // SAFETY: forwarding unchanged; `out` is valid after the call.
    unsafe {
        (data.fp.get_buffer_memory_requirements)(device, buffer, out);
        observe(&data, (*out).memory_type_bits);
    }
}

/// Hook for `vkGetImageMemoryRequirements`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_image_memory_requirements(
    device: vk::Device,
    image: vk::Image,
    out: *mut vk::MemoryRequirements,
) {
    let Some(data) = device_data(device) else {
        return;
    };
    // SAFETY: as above.
    unsafe {
        (data.fp.get_image_memory_requirements)(device, image, out);
        let skip = data
            .sparse
            .as_ref()
            .is_some_and(|s| s.is_sparse_image(vk::Handle::as_raw(image)));
        if !skip {
            observe(&data, (*out).memory_type_bits);
        }
    }
}

macro_rules! requirements2_hook {
    ($name:ident, $field:ident, $info:ty, $handle_field:ident, $adjust:ident, $is_sparse:ident) => {
        /// Hook for a `vkGet*MemoryRequirements2` variant.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        pub unsafe extern "system" fn $name(
            device: vk::Device,
            info: *const $info,
            out: *mut vk::MemoryRequirements2<'_>,
        ) {
            let Some(data) = device_data(device) else {
                return;
            };
            let Some(next) = data.next.$field else { return };
            // SAFETY: forwarding unchanged; `out` is valid after the call.
            unsafe {
                next(device, info, out);
                let mut skip_observe = false;
                if let Some(sparse) = &data.sparse {
                    if !info.is_null() {
                        let raw = vk::Handle::as_raw((*info).$handle_field);
                        sparse.$adjust(raw, out);
                        skip_observe = sparse.$is_sparse(raw);
                    }
                }
                if !skip_observe {
                    observe(&data, (*out).memory_requirements.memory_type_bits);
                }
            }
        }
    };
}

requirements2_hook!(
    get_buffer_memory_requirements2,
    buffer_requirements2,
    vk::BufferMemoryRequirementsInfo2<'_>,
    buffer,
    adjust_buffer_requirements2,
    is_sparse_buffer
);
requirements2_hook!(
    get_buffer_memory_requirements2_khr,
    buffer_requirements2_khr,
    vk::BufferMemoryRequirementsInfo2<'_>,
    buffer,
    adjust_buffer_requirements2,
    is_sparse_buffer
);
requirements2_hook!(
    get_image_memory_requirements2,
    image_requirements2,
    vk::ImageMemoryRequirementsInfo2<'_>,
    image,
    adjust_image_requirements2,
    is_sparse_image
);
requirements2_hook!(
    get_image_memory_requirements2_khr,
    image_requirements2_khr,
    vk::ImageMemoryRequirementsInfo2<'_>,
    image,
    adjust_image_requirements2,
    is_sparse_image
);

macro_rules! device_requirements_hook {
    ($name:ident, $field:ident, $info:ty, $will_be_sparse:ident, $patch_flags:expr) => {
        /// Hook for a `vkGetDevice*MemoryRequirements(KHR)` variant.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        pub unsafe extern "system" fn $name(
            device: vk::Device,
            info: *const $info,
            out: *mut vk::MemoryRequirements2<'_>,
        ) {
            let Some(data) = device_data(device) else {
                return;
            };
            let Some(next) = data.next.$field else { return };
            // SAFETY: forwarding unchanged or with matching sparse create flags so
            // `size` and `alignment` match what `vkCreate*` + `vkGet*MemoryRequirements`
            // will report (required by UE5's `FVulkanTransientResourceAllocator`).
            unsafe {
                let mut skip_observe = false;
                if let Some(sparse) = &data.sparse {
                    if !info.is_null() && !(*info).p_create_info.is_null() {
                        let create_info = &*(*info).p_create_info;
                        if sparse.$will_be_sparse(create_info) {
                            let mut patched_create = *create_info;
                            patched_create.flags = $patch_flags(patched_create.flags);
                            if patched_create.sharing_mode == vk::SharingMode::EXCLUSIVE
                                && sparse.concurrent_families.len() >= 2
                            {
                                patched_create.sharing_mode = vk::SharingMode::CONCURRENT;
                                patched_create.queue_family_index_count =
                                    u32::try_from(sparse.concurrent_families.len()).unwrap_or(0);
                                patched_create.p_queue_family_indices =
                                    sparse.concurrent_families.as_ptr();
                            }
                            let mut patched_info = *info;
                            patched_info.p_create_info = &patched_create;
                            next(device, &patched_info, out);
                            crate::sparse::resource::clear_dedicated_requirements(out);
                            (*out).memory_requirements.alignment = (*out)
                                .memory_requirements
                                .alignment
                                .max(crate::sparse::arena::PAGE_SIZE);
                            skip_observe = true;
                        }
                    }
                }
                if !skip_observe {
                    next(device, info, out);
                    observe(&data, (*out).memory_requirements.memory_type_bits);
                }
            }
        }
    };
}

device_requirements_hook!(
    get_device_buffer_memory_requirements,
    device_buffer_requirements,
    vk::DeviceBufferMemoryRequirements<'_>,
    will_be_sparse_buffer,
    |flags: vk::BufferCreateFlags| flags
        | vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
);
device_requirements_hook!(
    get_device_buffer_memory_requirements_khr,
    device_buffer_requirements_khr,
    vk::DeviceBufferMemoryRequirements<'_>,
    will_be_sparse_buffer,
    |flags: vk::BufferCreateFlags| flags
        | vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
);
device_requirements_hook!(
    get_device_image_memory_requirements,
    device_image_requirements,
    vk::DeviceImageMemoryRequirements<'_>,
    will_be_sparse_image,
    |flags: vk::ImageCreateFlags| (flags & !vk::ImageCreateFlags::ALIAS)
        | vk::ImageCreateFlags::SPARSE_BINDING
        | vk::ImageCreateFlags::SPARSE_RESIDENCY
);
device_requirements_hook!(
    get_device_image_memory_requirements_khr,
    device_image_requirements_khr,
    vk::DeviceImageMemoryRequirements<'_>,
    will_be_sparse_image,
    |flags: vk::ImageCreateFlags| (flags & !vk::ImageCreateFlags::ALIAS)
        | vk::ImageCreateFlags::SPARSE_BINDING
        | vk::ImageCreateFlags::SPARSE_RESIDENCY
);

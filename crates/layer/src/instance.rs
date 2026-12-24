//! `vkCreateInstance` / `vkDestroyInstance` and physical-device memory reporting hooks.

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::transmute;

use ash::vk;
use parking_lot::Mutex;

use crate::config::{self, ReportVram};
use crate::error::LayerError;
use crate::ffi::{self, InstanceCreateInfo};
use crate::guard::guard;
use crate::memory::cast_fn;
use crate::platform;
use crate::registry::{self, InstanceData};
use crate::tier::Tier;

/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> vk::Result {
    crate::logging::init();
    guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: arguments come straight from the loader.
        unsafe { try_create(info, allocator, out) }.unwrap_or_else(|e| {
            log::error!("vkCreateInstance: {e}");
            e.to_vk()
        })
    })
}

unsafe fn try_create(
    info: *const vk::InstanceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> Result<vk::Result, LayerError> {
    // SAFETY: `info` is valid for the call; the link node is owned by the loader.
    let node = unsafe {
        ffi::find_link_node((*info).p_next, ffi::LOADER_INSTANCE_CREATE_INFO)
            .cast::<InstanceCreateInfo>()
    };
    if node.is_null() {
        return Err(LayerError::MissingLinkInfo);
    }
    // SAFETY: `node` and its link are valid loader structures. Advancing the
    // link hands the next layer its own entry, as the loader interface requires.
    let (link, next_gipa) = unsafe {
        let link = (*node).link;
        if link.is_null() {
            return Err(LayerError::MissingLinkInfo);
        }
        (*node).link = (*link).next;
        (link, (*link).next_get_instance_proc_addr)
    };
    let _ = link;
    // SAFETY: querying a global function with a null instance is allowed.
    let create = unsafe { next_gipa(vk::Instance::null(), c"vkCreateInstance".as_ptr()) };
    // SAFETY: the pointer, if present, has the vkCreateInstance signature.
    let create: Option<vk::PFN_vkCreateInstance> = unsafe { transmute(create) };
    let create = create.ok_or(LayerError::MissingFunction("vkCreateInstance"))?;

    // SAFETY: forwarding the unmodified application arguments.
    let result = unsafe { create(info, allocator, out) };
    if result != vk::Result::SUCCESS {
        return Ok(result);
    }
    // SAFETY: creation succeeded, so `*out` is a valid instance.
    unsafe {
        let handle = *out;
        let static_fn = ash::StaticFn {
            get_instance_proc_addr: next_gipa,
        };
        let instance = ash::Instance::load(&static_fn, handle);
        let key = ffi::dispatch_key(vk::Handle::as_raw(handle) as usize);
        let get_pd_mem_props2: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties2> = cast_fn(
            next_gipa(handle, c"vkGetPhysicalDeviceMemoryProperties2".as_ptr()),
        );
        let get_pd_mem_props2_khr: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties2> = cast_fn(
            next_gipa(handle, c"vkGetPhysicalDeviceMemoryProperties2KHR".as_ptr()),
        );
        registry::insert_instance(
            key,
            InstanceData {
                instance,
                next_get_instance_proc_addr: next_gipa,
                get_pd_mem_props2,
                get_pd_mem_props2_khr,
                logged_vram_spoof: Mutex::new(HashSet::new()),
                api_version: requested_api_version(info),
                app_name: requested_app_name(info),
            },
        );
    }
    log::info!("instance created (mode={:?})", config::get().mode);
    Ok(result)
}

/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn destroy_instance(
    instance: vk::Instance,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    guard((), || {
        if instance == vk::Instance::null() {
            return;
        }
        // SAFETY: `instance` is a valid dispatchable handle.
        let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(instance) as usize) };
        if let Some(data) = registry::remove_instance(key) {
            // SAFETY: forwarding to the next layer's destroy function.
            unsafe { (data.instance.fp_v1_0().destroy_instance)(instance, allocator) };
            log::info!("instance destroyed");
        }
    });
}

/// The application's requested API version; 1.0 if it gave none.
unsafe fn requested_api_version(info: *const vk::InstanceCreateInfo<'_>) -> u32 {
    // SAFETY: `info` is valid; the application info pointer is null or valid.
    unsafe {
        (*info)
            .p_application_info
            .as_ref()
            .map_or(vk::API_VERSION_1_0, |a| a.api_version)
    }
}

/// Optional application name from `VkApplicationInfo::pApplicationName`.
unsafe fn requested_app_name(info: *const vk::InstanceCreateInfo<'_>) -> Option<String> {
    // SAFETY: `info` is valid; application info and C string are null or valid.
    unsafe {
        let app = (*info).p_application_info.as_ref()?;
        if app.p_application_name.is_null() {
            return None;
        }
        std::ffi::CStr::from_ptr(app.p_application_name)
            .to_str()
            .ok()
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    }
}

/// Applies optional virtual VRAM reporting (`VKPAGER_REPORT_VRAM_MB`) to the
/// primary `DEVICE_LOCAL` heap in `props` and (if present) `budget`.
///
/// Returns `Some((heap_idx, real_bytes, reported_bytes))` when modified.
/// Never shrinks below real VRAM and never modifies UMA / non-tiered configs.
pub fn apply_reported_vram(
    cfg: &config::LayerConfig,
    props: &mut vk::PhysicalDeviceMemoryProperties,
    budget: Option<&mut vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
    total_ram_bytes: Option<u64>,
) -> Option<(usize, u64, u64)> {
    if !cfg.mode.uses_tiering() || cfg.report_vram == ReportVram::Off {
        return None;
    }
    if !Tier::has_discrete_heaps(props) {
        return None;
    }
    let heap_count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
    // Pick the largest DEVICE_LOCAL heap so non-ReBAR 256 MiB BAR heaps are untouched.
    let (idx, real_bytes) = (0..heap_count)
        .filter(|&i| {
            props.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .map(|i| (i, props.memory_heaps[i].size))
        .max_by_key(|&(_, sz)| sz)?;

    let target_bytes = match cfg.report_vram {
        ReportVram::Off => return None,
        ReportVram::Auto => {
            let host_pool =
                total_ram_bytes.map_or(0, |ram| (ram as f64 * cfg.host_fraction) as u64);
            real_bytes.saturating_add(host_pool)
        }
        ReportVram::FixedMb(mb) => mb.saturating_mul(1024 * 1024),
    };
    if target_bytes <= real_bytes {
        return None;
    }
    let extra = target_bytes - real_bytes;
    props.memory_heaps[idx].size = target_bytes;
    if let Some(b) = budget {
        b.heap_budget[idx] = b.heap_budget[idx].saturating_add(extra).min(target_bytes);
    }
    Some((idx, real_bytes, target_bytes))
}

/// Computes the advertised virtual VRAM size in bytes for `pd`, if active.
pub fn compute_reported_vram_bytes(
    cfg: &config::LayerConfig,
    inst: &InstanceData,
    pd: vk::PhysicalDevice,
) -> Option<u64> {
    if !cfg.mode.uses_tiering()
        || cfg.report_vram == ReportVram::Off
        || !crate::memory::is_app_allowed(cfg, inst)
    {
        return None;
    }
    // SAFETY: valid instance and physical device.
    let mut props = unsafe { inst.instance.get_physical_device_memory_properties(pd) };
    apply_reported_vram(cfg, &mut props, None, platform::total_ram_bytes())
        .map(|(_, _, target)| target)
}

unsafe fn find_budget_ptr(
    mut p: *mut c_void,
) -> *mut vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static> {
    while !p.is_null() {
        let base = p.cast::<vk::BaseOutStructure<'_>>();
        // SAFETY: valid pNext chain nodes begin with sType/pNext.
        let (s_type, next) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == vk::StructureType::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT {
            return p.cast();
        }
        p = next.cast();
    }
    std::ptr::null_mut()
}

fn maybe_apply_reported_vram(
    inst: &InstanceData,
    pd: vk::PhysicalDevice,
    props: &mut vk::PhysicalDeviceMemoryProperties,
    budget: Option<&mut vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
) {
    let cfg = config::get();
    if !cfg.mode.uses_tiering() || cfg.report_vram == ReportVram::Off {
        return;
    }
    if !crate::memory::is_app_allowed(cfg, inst) {
        return;
    }
    let total_ram = platform::total_ram_bytes();
    if let Some((idx, real, reported)) = apply_reported_vram(cfg, props, budget, total_ram) {
        if inst.logged_vram_spoof.lock().insert(vk::Handle::as_raw(pd)) {
            log::info!(
                "reporting virtual VRAM on heap {idx}: {} MiB -> {} MiB (VKPAGER_REPORT_VRAM_MB)",
                real >> 20,
                reported >> 20,
            );
            let host_pool = total_ram.map_or(0, |ram| (ram as f64 * cfg.host_fraction) as u64);
            let backing = real.saturating_add(host_pool);
            if reported > backing {
                log::warn!(
                    "reported VRAM ({} MiB) exceeds real VRAM + host spill limit ({} MiB); \
                     raise VKPAGER_HOST_FRACTION if the game fills it",
                    reported >> 20,
                    backing >> 20,
                );
            }
        }
    }
}

/// Hook for `vkGetPhysicalDeviceMemoryProperties`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_physical_device_memory_properties(
    pd: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties,
) {
    guard((), || {
        if pd == vk::PhysicalDevice::null() || out.is_null() {
            return;
        }
        // SAFETY: a physical device shares its parent instance's dispatch key.
        let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(pd) as usize) };
        let Some(inst) = registry::instance(key) else {
            return;
        };
        // SAFETY: forwarding to the next layer.
        unsafe {
            (inst
                .instance
                .fp_v1_0()
                .get_physical_device_memory_properties)(pd, out)
        };
        // SAFETY: `out` is valid and just populated by the driver.
        maybe_apply_reported_vram(&inst, pd, unsafe { &mut *out }, None);
    });
}

unsafe fn handle_memory_properties2(
    pd: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
    khr: bool,
) {
    if pd == vk::PhysicalDevice::null() || out.is_null() {
        return;
    }
    // SAFETY: a physical device shares its parent instance's dispatch key.
    let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(pd) as usize) };
    let Some(inst) = registry::instance(key) else {
        return;
    };
    let next = if khr {
        inst.get_pd_mem_props2_khr.or(inst.get_pd_mem_props2)
    } else {
        inst.get_pd_mem_props2.or(inst.get_pd_mem_props2_khr)
    };
    let Some(next) = next else {
        return;
    };
    // SAFETY: forwarding to the next layer.
    unsafe { next(pd, out) };
    // SAFETY: `out` and any chained `PhysicalDeviceMemoryBudgetPropertiesEXT` are valid.
    unsafe {
        let budget_ptr = find_budget_ptr((*out).p_next);
        maybe_apply_reported_vram(
            &inst,
            pd,
            &mut (*out).memory_properties,
            budget_ptr.as_mut(),
        );
    }
}

/// Hook for `vkGetPhysicalDeviceMemoryProperties2`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_physical_device_memory_properties2(
    pd: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    guard((), || unsafe { handle_memory_properties2(pd, out, false) });
}

/// Hook for `vkGetPhysicalDeviceMemoryProperties2KHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn get_physical_device_memory_properties2_khr(
    pd: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    guard((), || unsafe { handle_memory_properties2(pd, out, true) });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LayerConfig, Mode};

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    fn discrete_gpu_props() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            memory_type_count: 2,
            ..Default::default()
        };
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 8 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 256 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[2] = vk::MemoryHeap {
            size: 32 * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_types[0] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        };
        p.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 2,
        };
        p
    }

    #[test]
    fn fixed_mb_inflates_primary_vram_heap_and_budget_only() {
        let cfg = LayerConfig {
            mode: Mode::Sparse,
            report_vram: ReportVram::FixedMb(16 * 1024),
            ..LayerConfig::default()
        };
        let mut props = discrete_gpu_props();
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        budget.heap_budget[0] = 7 * GIB;
        budget.heap_usage[0] = GIB;
        budget.heap_budget[1] = 256 * MIB;

        let res = apply_reported_vram(&cfg, &mut props, Some(&mut budget), Some(32 * GIB));
        assert_eq!(res, Some((0, 8 * GIB, 16 * GIB)));
        assert_eq!(props.memory_heaps[0].size, 16 * GIB);
        assert_eq!(props.memory_heaps[1].size, 256 * MIB);
        assert_eq!(props.memory_heaps[2].size, 32 * GIB);
        assert_eq!(budget.heap_budget[0], 15 * GIB);
        assert_eq!(budget.heap_usage[0], GIB);
        assert_eq!(budget.heap_budget[1], 256 * MIB);
    }

    #[test]
    fn auto_adds_host_pool_and_never_shrinks_or_spoofs_uma() {
        let auto_cfg = LayerConfig {
            mode: Mode::Sparse,
            host_fraction: 0.25,
            report_vram: ReportVram::Auto,
            ..LayerConfig::default()
        };
        let mut props = discrete_gpu_props();
        let res = apply_reported_vram(&auto_cfg, &mut props, None, Some(32 * GIB));
        assert_eq!(res, Some((0, 8 * GIB, 16 * GIB)));

        // Smaller fixed value never shrinks real VRAM.
        let small_cfg = LayerConfig {
            mode: Mode::Sparse,
            report_vram: ReportVram::FixedMb(4096),
            ..LayerConfig::default()
        };
        let mut props2 = discrete_gpu_props();
        assert_eq!(
            apply_reported_vram(&small_cfg, &mut props2, None, Some(32 * GIB)),
            None
        );
        assert_eq!(props2.memory_heaps[0].size, 8 * GIB);

        // Passthrough mode and UMA devices are never modified.
        let pass_cfg = LayerConfig {
            mode: Mode::Passthrough,
            report_vram: ReportVram::FixedMb(16 * 1024),
            ..LayerConfig::default()
        };
        assert_eq!(
            apply_reported_vram(&pass_cfg, &mut props2, None, Some(32 * GIB)),
            None
        );

        let mut uma = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 1,
            ..Default::default()
        };
        uma.memory_heaps[0] = vk::MemoryHeap {
            size: 16 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        assert_eq!(
            apply_reported_vram(&auto_cfg, &mut uma, None, Some(32 * GIB)),
            None
        );
    }
}

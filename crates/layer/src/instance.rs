//! `vkCreateInstance` / `vkDestroyInstance` hooks.

use std::mem::transmute;

use ash::vk;

use crate::error::LayerError;
use crate::ffi::{self, InstanceCreateInfo};
use crate::guard::guard;
use crate::registry::{self, InstanceData};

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
        registry::insert_instance(
            key,
            InstanceData {
                instance,
                next_get_instance_proc_addr: next_gipa,
                api_version: requested_api_version(info),
                app_name: requested_app_name(info),
            },
        );
    }
    log::info!("instance created (pass-through)");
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

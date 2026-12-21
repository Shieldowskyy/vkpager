//! `vkCreateDevice` / `vkDestroyDevice` hooks.

use ash::vk;

use crate::error::LayerError;
use crate::ffi::{self, DeviceCreateInfo};
use crate::guard::guard;
use crate::registry::{self, DeviceData};

/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn create_device(
    physical_device: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        // SAFETY: arguments come straight from the loader.
        unsafe { try_create(physical_device, info, allocator, out) }.unwrap_or_else(|e| {
            log::error!("vkCreateDevice: {e}");
            e.to_vk()
        })
    })
}

unsafe fn try_create(
    physical_device: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> Result<vk::Result, LayerError> {
    // SAFETY: a physical device shares its instance's dispatch key.
    let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(physical_device) as usize) };
    let instance = registry::instance(key).ok_or(LayerError::UnknownHandle)?;

    // SAFETY: `info` is valid for the call; the link node is owned by the loader.
    let node = unsafe {
        ffi::find_link_node((*info).p_next, ffi::LOADER_DEVICE_CREATE_INFO)
            .cast::<DeviceCreateInfo>()
    };
    if node.is_null() {
        return Err(LayerError::MissingLinkInfo);
    }
    // SAFETY: valid loader structures; advance the link for the next layer.
    let next_gdpa = unsafe {
        let link = (*node).link;
        if link.is_null() {
            return Err(LayerError::MissingLinkInfo);
        }
        (*node).link = (*link).next;
        (*link).next_get_device_proc_addr
    };

    // SAFETY: forwarding the unmodified application arguments.
    let result = unsafe {
        (instance.instance.fp_v1_0().create_device)(physical_device, info, allocator, out)
    };
    if result != vk::Result::SUCCESS {
        return Ok(result);
    }
    // SAFETY: creation succeeded, so `*out` is a valid device.
    unsafe {
        let handle = *out;
        // Resolve through the device link: the instance-level lookup of
        // vkGetDeviceProcAddr is not reliable from inside a layer.
        let fp = ash::DeviceFnV1_0::load(|name| {
            next_gdpa(handle, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _)
        });
        let device_key = ffi::dispatch_key(vk::Handle::as_raw(handle) as usize);
        let tier = crate::memory::build_tier(&instance, physical_device);
        let next = crate::memory::resolve_next(next_gdpa, handle);
        let track = tier.as_ref().map(|_| {
            crate::track::Track::new(
                crate::track::NextTable::resolve(next_gdpa, handle),
                crate::config::get().trace_path.as_deref(),
            )
        });
        registry::insert_device(
            device_key,
            DeviceData {
                fp,
                next_get_device_proc_addr: next_gdpa,
                track,
                tier,
                next,
            },
        );
    }
    log::info!("device created (pass-through)");
    Ok(result)
}

/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn destroy_device(
    device: vk::Device,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    guard((), || {
        if device == vk::Device::null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable handle.
        let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(device) as usize) };
        if let Some(data) = registry::remove_device(key) {
            if let (Some(track), Some(tier)) = (&data.track, &data.tier) {
                track.flush();
                log::info!("{}", track.summary(tier));
            }
            if let Some(tier) = &data.tier {
                let (vram, host, live) = tier.usage();
                log::info!(
                    "device destroyed with {live} live allocations ({vram} B vram, {host} B host)"
                );
            }
            // SAFETY: forwarding to the next layer's destroy function.
            unsafe { (data.fp.destroy_device)(device, allocator) };
            log::info!("device destroyed");
        }
    });
}

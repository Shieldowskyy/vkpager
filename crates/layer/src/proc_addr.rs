//! Loader negotiation and proc-addr lookup. Everything not hooked is passed
//! straight to the next layer so unknown functions always fail open.

use std::ffi::{c_char, CStr};

use ash::vk;

use crate::ffi::{self, NegotiateLayerInterface};
use crate::guard::guard;
use crate::{device, instance, registry};

/// Highest loader/layer interface version we implement.
const INTERFACE_VERSION: u32 = 2;

fn hooked(name: &CStr) -> vk::PFN_vkVoidFunction {
    match name.to_bytes() {
        b"vkGetInstanceProcAddr" => void_fn!(vkGetInstanceProcAddr),
        b"vkGetDeviceProcAddr" => void_fn!(vkGetDeviceProcAddr),
        b"vkCreateInstance" => void_fn!(instance::create_instance),
        b"vkDestroyInstance" => void_fn!(instance::destroy_instance),
        b"vkCreateDevice" => void_fn!(device::create_device),
        b"vkDestroyDevice" => void_fn!(device::destroy_device),
        b"vkGetPhysicalDeviceMemoryProperties" => {
            void_fn!(instance::get_physical_device_memory_properties)
        }
        _ => None,
    }
}

/// Loader entry point: agrees on the interface version and hands over lookups.
///
/// # Safety
/// `interface` must be null or point to a valid `VkNegotiateLayerInterface`.
#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(
    interface: *mut NegotiateLayerInterface,
) -> vk::Result {
    crate::logging::init();
    guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if interface.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: non-null and provided by the loader.
        let interface = unsafe { &mut *interface };
        if interface.loader_layer_interface_version < INTERFACE_VERSION {
            // Pre-v2 loaders are not supported; refuse so the loader skips us.
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        interface.loader_layer_interface_version = INTERFACE_VERSION;
        interface.get_instance_proc_addr = Some(vkGetInstanceProcAddr);
        interface.get_device_proc_addr = Some(vkGetDeviceProcAddr);
        interface.get_physical_device_proc_addr = std::ptr::null();
        vk::Result::SUCCESS
    })
}

/// `vkGetInstanceProcAddr` for this layer.
///
/// # Safety
/// `name` must be a valid C string.
#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    guard(None, || {
        if name.is_null() {
            return None;
        }
        // SAFETY: caller guarantees a valid C string.
        let cname = unsafe { CStr::from_ptr(name) };
        if let Some(f) = hooked(cname) {
            return Some(f);
        }
        if instance == vk::Instance::null() {
            return None;
        }
        // SAFETY: `instance` is a valid dispatchable handle.
        let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(instance) as usize) };
        let data = registry::instance(key)?;
        // SAFETY: forwarding to the next layer.
        let downstream = unsafe { (data.next_get_instance_proc_addr)(instance, name) };
        if downstream.is_some() {
            match cname.to_bytes() {
                b"vkGetPhysicalDeviceMemoryProperties2" => {
                    return void_fn!(instance::get_physical_device_memory_properties2);
                }
                b"vkGetPhysicalDeviceMemoryProperties2KHR" => {
                    return void_fn!(instance::get_physical_device_memory_properties2_khr);
                }
                _ => {}
            }
            // Wine/Proton and some engines resolve device commands through
            // vkGetInstanceProcAddr; intercept only when downstream supports them.
            if let Some(f) = crate::memory::instance_device_hook(cname.to_bytes()) {
                return Some(f);
            }
            if let Some(f) = crate::track::instance_device_hook(cname.to_bytes()) {
                return Some(f);
            }
            if let Some(f) = crate::hud::instance_device_hook(cname.to_bytes()) {
                return Some(f);
            }
        }
        downstream
    })
}

/// `vkGetDeviceProcAddr` for this layer.
///
/// # Safety
/// `name` must be a valid C string.
#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    guard(None, || {
        if name.is_null() || device == vk::Device::null() {
            return None;
        }
        // SAFETY: caller guarantees a valid C string.
        let cname = unsafe { CStr::from_ptr(name) };
        match cname.to_bytes() {
            b"vkGetDeviceProcAddr" => return void_fn!(vkGetDeviceProcAddr),
            b"vkDestroyDevice" => return void_fn!(device::destroy_device),
            _ => {}
        }
        // SAFETY: `device` is a valid dispatchable handle.
        let key = unsafe { ffi::dispatch_key(vk::Handle::as_raw(device) as usize) };
        let data = registry::device(key)?;
        if let Some(f) = crate::memory::device_hook(cname.to_bytes(), &data) {
            return Some(f);
        }
        if let Some(f) = crate::track::device_hook(cname.to_bytes(), &data) {
            return Some(f);
        }
        if let Some(f) = crate::hud::device_hook(cname.to_bytes(), &data) {
            return Some(f);
        }
        // SAFETY: forwarding to the next layer.
        unsafe { (data.next_get_device_proc_addr)(device, name) }
    })
}

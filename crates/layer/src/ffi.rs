//! Loader-layer interface structures (not part of `vk.xml`, so defined here).

use std::ffi::c_void;

use ash::vk;

pub const LOADER_INSTANCE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(47);
pub const LOADER_DEVICE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(48);
pub const LAYER_LINK_INFO: i32 = 0;

/// `VkLayerInstanceLink`.
#[repr(C)]
pub struct InstanceLink {
    pub next: *mut InstanceLink,
    pub next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub next_get_physical_device_proc_addr: *const c_void,
}

/// `VkLayerInstanceCreateInfo`.
#[repr(C)]
pub struct InstanceCreateInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub function: i32,
    pub link: *mut InstanceLink,
}

/// `VkLayerDeviceLink`.
#[repr(C)]
pub struct DeviceLink {
    pub next: *mut DeviceLink,
    pub next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

/// `VkLayerDeviceCreateInfo`.
#[repr(C)]
pub struct DeviceCreateInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub function: i32,
    pub link: *mut DeviceLink,
}

/// `VkNegotiateLayerInterface`.
#[repr(C)]
pub struct NegotiateLayerInterface {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub loader_layer_interface_version: u32,
    pub get_instance_proc_addr: Option<vk::PFN_vkGetInstanceProcAddr>,
    pub get_device_proc_addr: Option<vk::PFN_vkGetDeviceProcAddr>,
    pub get_physical_device_proc_addr: *const c_void,
}

/// Returns the loader's dispatch key: the first pointer of a dispatchable handle.
///
/// # Safety
/// `handle` must be a valid dispatchable Vulkan handle (non-null).
pub unsafe fn dispatch_key(handle: usize) -> usize {
    // SAFETY: the loader guarantees every dispatchable handle points to a
    // structure whose first word is the loader dispatch pointer.
    unsafe { *(handle as *const usize) }
}

/// Copies the loader dispatch table pointer from `device` into a layer-created
/// child dispatchable handle (`VkQueue` or `VkCommandBuffer`) obtained by
/// calling down the chain (bypassing the top-level loader trampoline).
///
/// # Safety
/// `device` must be a valid `VkDevice` and `child` must be 0 or a valid
/// dispatchable handle created from `device`.
pub unsafe fn init_child_dispatch(device: vk::Device, child: usize) {
    if child != 0 {
        // SAFETY: both `device` and `child` are valid dispatchable handles whose
        // first word is the loader's dispatch table pointer.
        unsafe {
            *(child as *mut usize) = *(vk::Handle::as_raw(device) as *const usize);
        }
    }
}

/// Walks a `pNext` chain for the loader's link-info node of type `s_type`.
///
/// # Safety
/// `chain` must be null or a valid Vulkan structure chain.
pub unsafe fn find_link_node(mut chain: *const c_void, s_type: vk::StructureType) -> *mut c_void {
    while !chain.is_null() {
        // SAFETY: every chain node starts with `sType` and `pNext`; the loader
        // link structs above have that same prefix.
        let node = chain.cast::<InstanceCreateInfo>();
        let (node_type, function, next) =
            unsafe { ((*node).s_type, (*node).function, (*node).p_next) };
        if node_type == s_type && function == LAYER_LINK_INFO {
            return chain.cast_mut();
        }
        chain = next;
    }
    std::ptr::null_mut()
}

//! Dispatch/object registry keyed by the loader dispatch pointer.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use ash::vk;
use parking_lot::{Mutex, RwLock};

/// Per-instance dispatch data.
pub struct InstanceData {
    pub instance: ash::Instance,
    pub next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    /// Next-layer `vkGetPhysicalDeviceMemoryProperties2`, if available.
    pub get_pd_mem_props2: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties2>,
    /// Next-layer `vkGetPhysicalDeviceMemoryProperties2KHR`, if available.
    pub get_pd_mem_props2_khr: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties2>,
    /// Physical devices for which virtual VRAM reporting has already been logged.
    pub logged_vram_spoof: Mutex<HashSet<u64>>,
    /// API version the application requested (1.0 when unspecified).
    pub api_version: u32,
    /// Application name from `VkApplicationInfo::pApplicationName`, if any.
    pub app_name: Option<String>,
}

/// Optional next-layer entry points (resolved by name; may be absent).
#[derive(Default)]
pub struct NextFns {
    pub buffer_requirements2: Option<vk::PFN_vkGetBufferMemoryRequirements2>,
    pub buffer_requirements2_khr: Option<vk::PFN_vkGetBufferMemoryRequirements2>,
    pub image_requirements2: Option<vk::PFN_vkGetImageMemoryRequirements2>,
    pub image_requirements2_khr: Option<vk::PFN_vkGetImageMemoryRequirements2>,
    pub device_buffer_requirements: Option<vk::PFN_vkGetDeviceBufferMemoryRequirements>,
    pub device_buffer_requirements_khr: Option<vk::PFN_vkGetDeviceBufferMemoryRequirements>,
    pub device_image_requirements: Option<vk::PFN_vkGetDeviceImageMemoryRequirements>,
    pub device_image_requirements_khr: Option<vk::PFN_vkGetDeviceImageMemoryRequirements>,
    pub get_device_queue2: Option<vk::PFN_vkGetDeviceQueue2>,
    pub set_device_memory_priority: Option<vk::PFN_vkSetDeviceMemoryPriorityEXT>,
    pub map_memory2: Option<vk::PFN_vkMapMemory2KHR>,
    pub map_memory2_khr: Option<vk::PFN_vkMapMemory2KHR>,
    pub unmap_memory2: Option<vk::PFN_vkUnmapMemory2KHR>,
    pub unmap_memory2_khr: Option<vk::PFN_vkUnmapMemory2KHR>,
    pub opaque_capture_address: Option<vk::PFN_vkGetDeviceMemoryOpaqueCaptureAddress>,
    pub opaque_capture_address_khr: Option<vk::PFN_vkGetDeviceMemoryOpaqueCaptureAddress>,
    pub set_debug_utils_object_name: Option<vk::PFN_vkSetDebugUtilsObjectNameEXT>,
    pub set_debug_utils_object_tag: Option<vk::PFN_vkSetDebugUtilsObjectTagEXT>,
}

/// Per-device dispatch data.
pub struct DeviceData {
    /// Tiering state; `None` means pure pass-through for this device.
    pub tier: Option<std::sync::Arc<crate::tier::Tier>>,
    /// Sparse migration engine; present when `VKPAGER_MODE=sparse` and supported.
    pub sparse: Option<std::sync::Arc<crate::sparse::SparseEngine>>,
    /// In-game WSI swapchain overlay; present when `VKPAGER_HUD` is enabled.
    pub hud: Option<crate::hud::HudEngine>,
    /// Next-layer `VK_KHR_swapchain` entry points (always populated so WSI hooks
    /// resolved via `vkGetInstanceProcAddr` forward cleanly when `hud` is `None`).
    pub swapchain_next: crate::hud::SwapchainNextFns,
    /// Resource/usage tracking; present exactly when `tier` is.
    pub track: Option<crate::track::Track>,
    /// Next-layer entry points for tracking hooks (always populated so
    /// pass-through devices forward cleanly when resolved via `vkGetInstanceProcAddr`).
    pub track_next: crate::track::NextTable,
    /// Entry points of the next layer that our hooks forward to.
    pub next: NextFns,
    pub fp: ash::DeviceFnV1_0,
    pub next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[derive(Default)]
struct Registry {
    instances: RwLock<HashMap<usize, Arc<InstanceData>>>,
    devices: RwLock<HashMap<usize, Arc<DeviceData>>>,
}

fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(Registry::default)
}

pub fn insert_instance(key: usize, data: InstanceData) {
    registry().instances.write().insert(key, Arc::new(data));
}

pub fn instance(key: usize) -> Option<Arc<InstanceData>> {
    registry().instances.read().get(&key).cloned()
}

pub fn remove_instance(key: usize) -> Option<Arc<InstanceData>> {
    registry().instances.write().remove(&key)
}

pub fn insert_device(key: usize, data: DeviceData) {
    registry().devices.write().insert(key, Arc::new(data));
}

pub fn device(key: usize) -> Option<Arc<DeviceData>> {
    registry().devices.read().get(&key).cloned()
}

pub fn remove_device(key: usize) -> Option<Arc<DeviceData>> {
    registry().devices.write().remove(&key)
}

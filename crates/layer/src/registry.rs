//! Dispatch/object registry keyed by the loader dispatch pointer.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use ash::vk;
use parking_lot::RwLock;

/// Per-instance dispatch data.
pub struct InstanceData {
    pub instance: ash::Instance,
    pub next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

/// Per-device dispatch data.
pub struct DeviceData {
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

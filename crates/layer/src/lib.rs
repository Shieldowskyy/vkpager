//! Implicit Vulkan layer (loader interface, dispatch and hooks).
//!
//! Milestone M1: pure pass-through. Only instance/device creation and
//! destruction and proc-addr lookup are hooked.

mod device;
mod error;
mod ffi;
mod guard;
mod instance;
mod logging;
mod proc_addr;
mod registry;

pub use proc_addr::{
    vkGetDeviceProcAddr, vkGetInstanceProcAddr, vkNegotiateLoaderLayerInterfaceVersion,
};

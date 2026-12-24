//! Implicit Vulkan layer (loader interface, dispatch and hooks).
//!
//! M1: pass-through. M4: in `tier` mode, device-local allocations that exceed
//! the VRAM budget (or fail with out-of-memory) are redirected to pinned host
//! memory. No migration yet.

/// Erases a function item to the loader's generic function pointer type.
macro_rules! void_fn {
    ($f:expr) => {
        // SAFETY: function pointers are all the same size; the loader casts
        // the result back to the real signature of the named function.
        Some(unsafe {
            std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ())
        })
    };
}

mod config;
mod device;
mod error;
mod ffi;
mod guard;
pub(crate) mod hud;
mod instance;
mod logging;
mod memory;
mod platform;
mod proc_addr;
mod registry;
mod safety;
mod sparse;
mod tier;
mod track;
mod tracker;

pub use proc_addr::{
    vkGetDeviceProcAddr, vkGetInstanceProcAddr, vkNegotiateLoaderLayerInterfaceVersion,
};

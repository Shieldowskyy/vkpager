//! `vkCreateDevice` / `vkDestroyDevice` hooks.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::error::LayerError;
use crate::ffi::{self, DeviceCreateInfo};
use crate::guard::guard;
use crate::registry::{self, DeviceData};

static TRACE_SEQ: AtomicU64 = AtomicU64::new(0);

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
    let (next_gdpa, saved_link) = unsafe {
        let link = (*node).link;
        if link.is_null() {
            return Err(LayerError::MissingLinkInfo);
        }
        let next_link = (*link).next;
        (*node).link = next_link;
        ((*link).next_get_device_proc_addr, next_link)
    };

    // Collect application queue counts and bindless extension flags before any augmentation.
    // SAFETY: `info` is valid for the call.
    let (app_queues, has_bindless_descriptors) = unsafe {
        (
            crate::sparse::caps::collect_app_queue_counts(&*info),
            crate::sparse::caps::has_enabled_extension(&*info, c"VK_EXT_descriptor_buffer")
                || crate::sparse::caps::has_enabled_extension(&*info, c"VK_EXT_descriptor_heap"),
        )
    };
    let sparse_caps = crate::sparse::caps::detect(
        crate::config::get(),
        &instance,
        physical_device,
        &app_queues,
        has_bindless_descriptors,
    );

    let (result, used_caps) = if let Some(caps) = sparse_caps {
        // SAFETY: `info` and loader link are valid.
        let r = unsafe {
            crate::sparse::caps::create_augmented_device(
                &instance,
                physical_device,
                info,
                allocator,
                out,
                &caps,
            )
        };
        if r == vk::Result::SUCCESS {
            (r, Some(caps))
        } else {
            log::warn!("augmented vkCreateDevice failed ({r:?}); retrying unmodified (fail open)");
            // SAFETY: restore the link pointer so lower layers can walk it again.
            unsafe { (*node).link = saved_link };
            let r2 = unsafe {
                (instance.instance.fp_v1_0().create_device)(physical_device, info, allocator, out)
            };
            (r2, None)
        }
    } else {
        // SAFETY: forwarding the unmodified application arguments.
        let r = unsafe {
            (instance.instance.fp_v1_0().create_device)(physical_device, info, allocator, out)
        };
        (r, None)
    };
    if result != vk::Result::SUCCESS {
        return Ok(result);
    }
    // SAFETY: creation succeeded, so `*out` is a valid device.
    let mode_label = unsafe {
        let handle = *out;
        // Resolve through the device link: the instance-level lookup of
        // vkGetDeviceProcAddr is not reliable from inside a layer.
        let fp = ash::DeviceFnV1_0::load(|name| {
            next_gdpa(handle, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const _)
        });
        let device_key = ffi::dispatch_key(vk::Handle::as_raw(handle) as usize);
        let (tier, budget_prober) = crate::memory::build_tier(&instance, physical_device);
        if let Some(t) = &tier {
            t.enable_host_ram_monitor();
            if let Some(imp) = crate::memory::HostHugeImporter::probe(
                &instance,
                physical_device,
                handle,
                next_gdpa,
            ) {
                t.set_huge_importer(imp);
            }
        }
        let next = crate::memory::resolve_next(next_gdpa, handle);
        let sparse = match (&used_caps, &tier) {
            (Some(caps), Some(t)) => crate::sparse::SparseEngine::new(
                crate::config::get(),
                &instance,
                physical_device,
                handle,
                fp.clone(),
                next_gdpa,
                caps,
                app_queues,
                std::sync::Arc::clone(t),
                budget_prober,
            ),
            _ => None,
        };
        if sparse.is_none() {
            if let (Some(t), Some(p)) = (&tier, budget_prober) {
                t.set_budget_prober(p);
            }
        }
        let cfg = crate::config::get();
        let track_next = crate::track::NextTable::resolve(next_gdpa, handle);
        let swapchain_next = crate::hud::SwapchainNextFns::resolve(next_gdpa, handle);
        let reported_vram = if tier.is_some() {
            crate::instance::compute_reported_vram_bytes(cfg, &instance, physical_device)
        } else {
            None
        };
        let hud = if cfg.hud.is_enabled() && crate::memory::is_app_allowed(cfg, &instance) {
            crate::hud::HudEngine::new(
                cfg.hud,
                cfg.hud_alpha,
                cfg.hud_toggle.as_ref(),
                &instance,
                physical_device,
                handle,
                fp.clone(),
                &swapchain_next,
                reported_vram,
            )
        } else {
            None
        };
        let trace_file = if tier.is_some() {
            cfg.trace_path.as_deref().map(|p| {
                let seq = TRACE_SEQ.fetch_add(1, Ordering::Relaxed);
                if seq == 0 {
                    p.to_owned()
                } else {
                    let suffixed = format!("{p}.{seq}");
                    log::info!("multi-device trace output: {suffixed}");
                    suffixed
                }
            })
        } else {
            None
        };
        let track = tier
            .as_ref()
            .map(|_| crate::track::Track::new(trace_file.as_deref()));
        let mode_label = if sparse.is_some() {
            "sparse"
        } else if tier.is_some() {
            "tier"
        } else {
            "pass-through"
        };
        if tier.is_some() && next.set_device_memory_priority.is_some() {
            log::info!(
                "hardware VRAM priority steering active (VK_EXT_pageable_device_local_memory)"
            );
        }
        registry::insert_device(
            device_key,
            DeviceData {
                track,
                track_next,
                tier,
                sparse,
                hud,
                swapchain_next,
                next,
                fp,
                next_get_device_proc_addr: next_gdpa,
            },
        );
        mode_label
    };
    log::info!("device created (mode={mode_label})");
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
            if let Some(hud) = &data.hud {
                // SAFETY: called once before forwarding destroy_device to the driver.
                unsafe { hud.shutdown() };
            }
            if let Some(sparse) = &data.sparse {
                // SAFETY: called once before forwarding destroy_device to the driver.
                unsafe { sparse.shutdown() };
            }
            if let Some(tier) = &data.tier {
                let (vram, host, live) = tier.usage();
                log::info!(
                    "device destroyed with {live} live allocations ({vram} B vram, {host} B host)"
                );
            }
            // SAFETY: forwarding to the next layer's destroy function.
            unsafe { (data.fp.destroy_device)(device, allocator) };
            if let Some(tier) = &data.tier {
                // SAFETY: device has been destroyed; unmap any leftover imported 2 MiB host regions.
                unsafe { tier.drain_huge_mappings() };
            }
            log::info!("device destroyed");
        }
    });
}

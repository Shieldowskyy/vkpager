//! Sparse capability detection, private queue planning and `vkCreateDevice`
//! augmentation.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};

use ash::vk;

use crate::config::LayerConfig;
use crate::memory::cast_fn;
use crate::registry::InstanceData;

/// Detected device capabilities required by the sparse engine.
#[derive(Debug, Clone)]
pub struct SparseCaps {
    /// Device supports `sparseResidencyBuffer`.
    pub sparse_buffers: bool,
    /// Device supports `sparseResidencyImage2D` and our transfer queue can do
    /// graphics/compute layout transitions.
    pub sparse_images: bool,
    /// Device supports `sparseResidencyImage3D` and our transfer queue can do
    /// graphics/compute layout transitions.
    pub sparse_images_3d: bool,
    /// Whether `VK_KHR_timeline_semaphore` must be added to enabled extensions.
    pub add_timeline_ext: bool,
    /// Whether `VK_EXT_external_memory_host` is supported and should be enabled
    /// for 2 MiB HugePage host buffer imports.
    pub add_ext_mem_host: bool,
    /// Whether the application enabled `VK_EXT_descriptor_buffer` on this device.
    pub has_descriptor_buffer: bool,
    /// Planned private queue slots for transfer and sparse binding.
    pub queues: QueuePlan,
    /// Distinct queue families (app-requested + our transfer family) for upgrading
    /// `EXCLUSIVE` sparse images to `CONCURRENT` so QFOT never blocks eviction.
    pub concurrent_families: Vec<u32>,
}

/// Private queue slots reserved by the layer (hidden from the application).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueuePlan {
    /// Queue used for copy commands and layout transitions: `(family, index)`.
    pub transfer: (u32, u32),
    /// Whether `transfer` belongs to a family supporting graphics or compute.
    pub transfer_supports_gfx_or_compute: bool,
    /// Queue used for `vkQueueBindSparse`: `(family, index)`.
    pub sparse: (u32, u32),
    /// True when `sparse` and `transfer` share the same queue handle.
    pub shared_queue: bool,
}

/// Queue counts requested by the application, keyed by `(family, flags)`.
pub type AppQueueCounts = HashMap<(u32, vk::DeviceQueueCreateFlags), u32>;

impl QueuePlan {
    /// Chooses private transfer and sparse-binding queue slots without taking
    /// any slot requested by the application.
    ///
    /// Returns `None` if no suitable transfer or sparse-binding slot is free.
    #[must_use]
    pub fn choose(
        families: &[vk::QueueFamilyProperties],
        app_queues: &AppQueueCounts,
    ) -> Option<Self> {
        let used = |family: u32| {
            app_queues
                .get(&(family, vk::DeviceQueueCreateFlags::empty()))
                .copied()
                .unwrap_or(0)
        };
        let has_spare = |idx: usize| -> Option<u32> {
            let fam = u32::try_from(idx).ok()?;
            let u = used(fam);
            (u < families[idx].queue_count).then_some(u)
        };
        let is_gfx_or_compute =
            |f: vk::QueueFlags| f.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
        let is_xfer =
            |f: vk::QueueFlags| f.contains(vk::QueueFlags::TRANSFER) || is_gfx_or_compute(f);

        // Prefer a spare slot in a family the app already uses with graphics/compute
        // + transfer, avoiding EXCLUSIVE queue-family ownership conflicts on images.
        let transfer = families
            .iter()
            .enumerate()
            .find_map(|(i, p)| {
                let fam = u32::try_from(i).ok()?;
                let app_uses = used(fam) > 0;
                if app_uses && is_gfx_or_compute(p.queue_flags) && is_xfer(p.queue_flags) {
                    has_spare(i).map(|slot| (fam, slot, true))
                } else {
                    None
                }
            })
            .or_else(|| {
                // Any spare graphics/compute + transfer slot.
                families.iter().enumerate().find_map(|(i, p)| {
                    let fam = u32::try_from(i).ok()?;
                    if is_gfx_or_compute(p.queue_flags) && is_xfer(p.queue_flags) {
                        has_spare(i).map(|slot| (fam, slot, true))
                    } else {
                        None
                    }
                })
            })
            .or_else(|| {
                // Any spare transfer-only slot (disables sparse optimal images).
                families.iter().enumerate().find_map(|(i, p)| {
                    let fam = u32::try_from(i).ok()?;
                    if p.queue_flags.contains(vk::QueueFlags::TRANSFER) {
                        has_spare(i).map(|slot| (fam, slot, false))
                    } else {
                        None
                    }
                })
            })?;

        let (t_fam, t_idx, t_gfx) = transfer;
        let next_free_after_transfer = |i: usize| -> Option<u32> {
            let fam = u32::try_from(i).ok()?;
            let mut u = used(fam);
            if fam == t_fam {
                u = u.max(t_idx + 1);
            }
            (u < families[i].queue_count).then_some(u)
        };

        // Prefer a dedicated TRANSFER | SPARSE_BINDING family (no gfx/compute).
        let sparse = families
            .iter()
            .enumerate()
            .find_map(|(i, p)| {
                let fam = u32::try_from(i).ok()?;
                if p.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
                    && !is_gfx_or_compute(p.queue_flags)
                {
                    next_free_after_transfer(i).map(|slot| (fam, slot, false))
                } else {
                    None
                }
            })
            .or_else(|| {
                families.iter().enumerate().find_map(|(i, p)| {
                    let fam = u32::try_from(i).ok()?;
                    if p.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) {
                        next_free_after_transfer(i).map(|slot| (fam, slot, false))
                    } else {
                        None
                    }
                })
            })
            .or_else(|| {
                let p = families.get(t_fam as usize)?;
                p.queue_flags
                    .contains(vk::QueueFlags::SPARSE_BINDING)
                    .then_some((t_fam, t_idx, true))
            })?;

        Some(Self {
            transfer: (t_fam, t_idx),
            transfer_supports_gfx_or_compute: t_gfx,
            sparse: (sparse.0, sparse.1),
            shared_queue: sparse.2,
        })
    }

    /// Returns the total queue count required per unflagged family for our additions.
    #[must_use]
    pub fn required_extras(&self) -> Vec<(u32, u32)> {
        let mut out = vec![(self.transfer.0, self.transfer.1 + 1)];
        if !self.shared_queue {
            out.push((self.sparse.0, self.sparse.1 + 1));
        }
        out
    }
}

/// Extracts the application's requested queue counts from `VkDeviceCreateInfo`.
///
/// # Safety
/// `info` must be a valid `VkDeviceCreateInfo`.
pub unsafe fn collect_app_queue_counts(info: &vk::DeviceCreateInfo<'_>) -> AppQueueCounts {
    let mut counts = AppQueueCounts::new();
    if info.p_queue_create_infos.is_null() || info.queue_create_info_count == 0 {
        return counts;
    }
    // SAFETY: caller guarantees `queue_create_info_count` valid entries.
    let slice = unsafe {
        std::slice::from_raw_parts(
            info.p_queue_create_infos,
            info.queue_create_info_count as usize,
        )
    };
    for q in slice {
        let entry = counts.entry((q.queue_family_index, q.flags)).or_insert(0);
        *entry = (*entry).max(q.queue_count);
    }
    counts
}

/// Returns whether `target` is listed in `info.pp_enabled_extension_names`.
///
/// # Safety
/// `info` must be a valid `VkDeviceCreateInfo`.
pub unsafe fn has_enabled_extension(info: &vk::DeviceCreateInfo<'_>, target: &CStr) -> bool {
    if info.pp_enabled_extension_names.is_null() || info.enabled_extension_count == 0 {
        return false;
    }
    // SAFETY: caller guarantees `enabled_extension_count` valid C string pointers.
    let exts = unsafe {
        std::slice::from_raw_parts(
            info.pp_enabled_extension_names,
            info.enabled_extension_count as usize,
        )
    };
    exts.iter().any(|&p| {
        // SAFETY: extension names are valid NUL-terminated C strings.
        !p.is_null() && unsafe { CStr::from_ptr(p) } == target
    })
}

/// Probes physical device sparse and timeline-semaphore support and chooses
/// private queues. Returns `None` to fall back to M4 `tier` mode.
pub fn detect(
    cfg: &LayerConfig,
    instance: &InstanceData,
    pd: vk::PhysicalDevice,
    app_queues: &AppQueueCounts,
    has_descriptor_buffer: bool,
) -> Option<SparseCaps> {
    if !cfg.mode.uses_sparse() || !crate::memory::is_app_allowed(cfg, instance) {
        return None;
    }
    if instance.api_version < vk::API_VERSION_1_1 {
        log::info!("sparse mode needs Vulkan 1.1+ instance API; falling back to tier");
        return None;
    }
    // Skip augmentation completely on UMA / integrated / CPU devices (pass-through).
    // SAFETY: valid instance and physical device.
    let mem_props = unsafe { instance.instance.get_physical_device_memory_properties(pd) };
    if !crate::tier::Tier::has_discrete_heaps(&mem_props) {
        log::info!("unified-memory device; skipping sparse augmentation");
        return None;
    }
    // SAFETY: valid instance and physical device.
    let (props, features, families) = unsafe {
        (
            instance.instance.get_physical_device_properties(pd),
            instance.instance.get_physical_device_features(pd),
            instance
                .instance
                .get_physical_device_queue_family_properties(pd),
        )
    };
    if features.sparse_binding != vk::TRUE {
        log::info!("device lacks sparseBinding feature; falling back to tier");
        return None;
    }
    let has_buf = features.sparse_residency_buffer == vk::TRUE;
    let has_img = features.sparse_residency_image2_d == vk::TRUE;
    let has_img_3d = features.sparse_residency_image3_d == vk::TRUE;
    if !has_buf && !has_img && !has_img_3d {
        log::info!("device lacks sparseResidencyBuffer/Image2D/Image3D; falling back to tier");
        return None;
    }

    // Check timeline semaphore support via 1.2 core or KHR extension.
    let core_12 =
        instance.api_version >= vk::API_VERSION_1_2 && props.api_version >= vk::API_VERSION_1_2;
    // SAFETY: valid instance and physical device.
    let (has_khr_ext, has_ext_mem_host) =
        unsafe { instance.instance.enumerate_device_extension_properties(pd) }.map_or(
            (false, false),
            |exts| {
                let tl = exts.iter().any(|e| {
                    e.extension_name_as_c_str()
                        .is_ok_and(|n| n == ash::khr::timeline_semaphore::NAME)
                });
                let host = exts.iter().any(|e| {
                    e.extension_name_as_c_str()
                        .is_ok_and(|n| n == ash::ext::external_memory_host::NAME)
                });
                (tl, host)
            },
        );
    if !core_12 && !has_khr_ext {
        log::info!("device lacks timeline semaphore support; falling back to tier");
        return None;
    }
    if !query_timeline_feature(instance, pd) {
        log::info!("device reports timelineSemaphore=false; falling back to tier");
        return None;
    }

    let Some(queues) = QueuePlan::choose(&families, app_queues) else {
        log::info!("no spare transfer/sparse queues available; falling back to tier");
        return None;
    };
    let sparse_images = has_img && queues.transfer_supports_gfx_or_compute;
    let sparse_images_3d = has_img_3d && queues.transfer_supports_gfx_or_compute;
    if (has_img || has_img_3d) && !queues.transfer_supports_gfx_or_compute {
        log::info!("transfer queue lacks graphics/compute; disabling sparse optimal images");
    }
    if !has_buf && !sparse_images && !sparse_images_3d {
        log::info!("no usable sparse resource class after queue selection; falling back to tier");
        return None;
    }

    let mut concurrent_families: Vec<u32> = app_queues
        .iter()
        .filter(|&(&(_, _), &count)| count > 0)
        .map(|(&(fam, _), _)| fam)
        .filter(|&fam| {
            families.get(fam as usize).is_some_and(|p| {
                p.queue_flags.intersects(
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                )
            })
        })
        .collect();
    concurrent_families.push(queues.transfer.0);
    concurrent_families.sort_unstable();
    concurrent_families.dedup();

    Some(SparseCaps {
        sparse_buffers: has_buf,
        sparse_images,
        sparse_images_3d,
        add_timeline_ext: has_khr_ext,
        add_ext_mem_host: has_ext_mem_host,
        has_descriptor_buffer,
        queues,
        concurrent_families,
    })
}

fn query_timeline_feature(instance: &InstanceData, pd: vk::PhysicalDevice) -> bool {
    // SAFETY: instance function lookup through the next layer.
    let raw = unsafe {
        let p = (instance.next_get_instance_proc_addr)(
            instance.instance.handle(),
            c"vkGetPhysicalDeviceFeatures2".as_ptr(),
        );
        if p.is_some() {
            p
        } else {
            (instance.next_get_instance_proc_addr)(
                instance.instance.handle(),
                c"vkGetPhysicalDeviceFeatures2KHR".as_ptr(),
            )
        }
    };
    // SAFETY: matching signature for vkGetPhysicalDeviceFeatures2(KHR).
    let Some(f): Option<vk::PFN_vkGetPhysicalDeviceFeatures2> = (unsafe { cast_fn(raw) }) else {
        return false;
    };
    let mut ts = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ts);
    // SAFETY: valid physical device and structure chain.
    unsafe { f(pd, &mut feat2) };
    ts.timeline_semaphore == vk::TRUE
}

/// Saves and restores fields we temporarily mutate inside the caller's `pNext`
/// feature structs during `vkCreateDevice`.
struct SavedFeatures {
    features2_ptr: *mut vk::PhysicalDeviceFeatures2<'static>,
    orig_sparse_binding: vk::Bool32,
    orig_sparse_buf: vk::Bool32,
    orig_sparse_img: vk::Bool32,
    orig_sparse_img_3d: vk::Bool32,
    vk12_ptr: *mut vk::PhysicalDeviceVulkan12Features<'static>,
    orig_vk12_timeline: vk::Bool32,
    ts_ptr: *mut vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>,
    orig_ts_timeline: vk::Bool32,
}

impl SavedFeatures {
    fn empty() -> Self {
        Self {
            features2_ptr: std::ptr::null_mut(),
            orig_sparse_binding: vk::FALSE,
            orig_sparse_buf: vk::FALSE,
            orig_sparse_img: vk::FALSE,
            orig_sparse_img_3d: vk::FALSE,
            vk12_ptr: std::ptr::null_mut(),
            orig_vk12_timeline: vk::FALSE,
            ts_ptr: std::ptr::null_mut(),
            orig_ts_timeline: vk::FALSE,
        }
    }

    /// Restores all caller-owned feature structs to their original values.
    ///
    /// # Safety
    /// Must be called before the caller's `VkDeviceCreateInfo` chain is dropped.
    unsafe fn restore(&self) {
        // SAFETY: pointers were captured from the caller's live pNext chain.
        unsafe {
            if !self.features2_ptr.is_null() {
                (*self.features2_ptr).features.sparse_binding = self.orig_sparse_binding;
                (*self.features2_ptr).features.sparse_residency_buffer = self.orig_sparse_buf;
                (*self.features2_ptr).features.sparse_residency_image2_d = self.orig_sparse_img;
                (*self.features2_ptr).features.sparse_residency_image3_d = self.orig_sparse_img_3d;
            }
            if !self.vk12_ptr.is_null() {
                (*self.vk12_ptr).timeline_semaphore = self.orig_vk12_timeline;
            }
            if !self.ts_ptr.is_null() {
                (*self.ts_ptr).timeline_semaphore = self.orig_ts_timeline;
            }
        }
    }
}

/// Calls `create_device` with sparse features, timeline semaphore support, and
/// private queue slots enabled. On failure, callers may retry unmodified `info`.
///
/// # Safety
/// `physical_device`, `info`, `allocator`, and `out` must be valid arguments
/// to `vkCreateDevice`.
pub unsafe fn create_augmented_device(
    instance: &InstanceData,
    physical_device: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
    caps: &SparseCaps,
) -> vk::Result {
    // SAFETY: `info` is valid for the duration of the call.
    let orig = unsafe { &*info };

    // 1. Copy queue create infos and extend/add unflagged families for our slots.
    let orig_queues = if orig.p_queue_create_infos.is_null() || orig.queue_create_info_count == 0 {
        &[]
    } else {
        // SAFETY: valid slice from `orig`.
        unsafe {
            std::slice::from_raw_parts(
                orig.p_queue_create_infos,
                orig.queue_create_info_count as usize,
            )
        }
    };
    let mut priorities: Vec<Vec<f32>> = orig_queues
        .iter()
        .map(|q| {
            if q.p_queue_priorities.is_null() || q.queue_count == 0 {
                vec![1.0; q.queue_count as usize]
            } else {
                // SAFETY: `q.queue_count` valid priority floats.
                unsafe { std::slice::from_raw_parts(q.p_queue_priorities, q.queue_count as usize) }
                    .to_vec()
            }
        })
        .collect();
    let mut queue_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = orig_queues.to_vec();

    for (fam, min_count) in caps.queues.required_extras() {
        if let Some(idx) = queue_infos
            .iter()
            .position(|q| q.queue_family_index == fam && q.flags.is_empty())
        {
            while priorities[idx].len() < min_count as usize {
                priorities[idx].push(0.25);
            }
            queue_infos[idx].queue_count =
                u32::try_from(priorities[idx].len()).unwrap_or(min_count);
        } else {
            priorities.push(vec![0.25; min_count as usize]);
            let mut qi = vk::DeviceQueueCreateInfo::default().queue_family_index(fam);
            qi.queue_count = min_count;
            queue_infos.push(qi);
        }
    }
    for (qi, prio) in queue_infos.iter_mut().zip(priorities.iter()) {
        qi.p_queue_priorities = prio.as_ptr();
    }

    // 2. Copy enabled extensions and add VK_KHR_timeline_semaphore if needed.
    let mut exts: Vec<*const c_char> =
        if orig.pp_enabled_extension_names.is_null() || orig.enabled_extension_count == 0 {
            Vec::new()
        } else {
            // SAFETY: `enabled_extension_count` valid C string pointers.
            unsafe {
                std::slice::from_raw_parts(
                    orig.pp_enabled_extension_names,
                    orig.enabled_extension_count as usize,
                )
            }
            .to_vec()
        };
    if caps.add_timeline_ext {
        let already = exts.iter().any(|&p| {
            // SAFETY: extension names are valid NUL-terminated C strings.
            !p.is_null() && unsafe { CStr::from_ptr(p) } == ash::khr::timeline_semaphore::NAME
        });
        if !already {
            exts.push(ash::khr::timeline_semaphore::NAME.as_ptr());
        }
    }
    if caps.add_ext_mem_host {
        let already = exts.iter().any(|&p| {
            // SAFETY: extension names are valid NUL-terminated C strings.
            !p.is_null() && unsafe { CStr::from_ptr(p) } == ash::ext::external_memory_host::NAME
        });
        if !already {
            exts.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
    }

    // 3. Patch feature structures without violating VUID-00373 / VUID-02829.
    let mut saved = SavedFeatures::empty();
    let mut p = orig.p_next.cast_mut();
    while !p.is_null() {
        let base = p.cast::<vk::BaseOutStructure<'_>>();
        // SAFETY: every node in a valid pNext chain starts with sType/pNext.
        let (s_type, next) = unsafe { ((*base).s_type, (*base).p_next) };
        match s_type {
            vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 if saved.features2_ptr.is_null() => {
                let f2 = p.cast::<vk::PhysicalDeviceFeatures2<'static>>();
                saved.features2_ptr = f2;
                // SAFETY: matched sType.
                unsafe {
                    saved.orig_sparse_binding = (*f2).features.sparse_binding;
                    saved.orig_sparse_buf = (*f2).features.sparse_residency_buffer;
                    saved.orig_sparse_img = (*f2).features.sparse_residency_image2_d;
                    saved.orig_sparse_img_3d = (*f2).features.sparse_residency_image3_d;
                    (*f2).features.sparse_binding = vk::TRUE;
                    if caps.sparse_buffers {
                        (*f2).features.sparse_residency_buffer = vk::TRUE;
                    }
                    if caps.sparse_images {
                        (*f2).features.sparse_residency_image2_d = vk::TRUE;
                    }
                    if caps.sparse_images_3d {
                        (*f2).features.sparse_residency_image3_d = vk::TRUE;
                    }
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES if saved.vk12_ptr.is_null() => {
                let v12 = p.cast::<vk::PhysicalDeviceVulkan12Features<'static>>();
                saved.vk12_ptr = v12;
                // SAFETY: matched sType.
                unsafe {
                    saved.orig_vk12_timeline = (*v12).timeline_semaphore;
                    (*v12).timeline_semaphore = vk::TRUE;
                }
            }
            vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES
                if saved.ts_ptr.is_null() =>
            {
                let ts = p.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>>();
                saved.ts_ptr = ts;
                // SAFETY: matched sType.
                unsafe {
                    saved.orig_ts_timeline = (*ts).timeline_semaphore;
                    (*ts).timeline_semaphore = vk::TRUE;
                }
            }
            _ => {}
        }
        p = next.cast::<c_void>();
    }

    let mut local_features = if orig.p_enabled_features.is_null() {
        vk::PhysicalDeviceFeatures::default()
    } else {
        // SAFETY: non-null valid pointer from caller.
        unsafe { *orig.p_enabled_features }
    };
    local_features.sparse_binding = vk::TRUE;
    if caps.sparse_buffers {
        local_features.sparse_residency_buffer = vk::TRUE;
    }
    if caps.sparse_images {
        local_features.sparse_residency_image2_d = vk::TRUE;
    }
    if caps.sparse_images_3d {
        local_features.sparse_residency_image3_d = vk::TRUE;
    }

    let mut modified = *orig;
    modified.queue_create_info_count =
        u32::try_from(queue_infos.len()).unwrap_or(orig.queue_create_info_count);
    modified.p_queue_create_infos = queue_infos.as_ptr();
    modified.enabled_extension_count =
        u32::try_from(exts.len()).unwrap_or(orig.enabled_extension_count);
    modified.pp_enabled_extension_names = if exts.is_empty() {
        std::ptr::null()
    } else {
        exts.as_ptr()
    };
    if saved.features2_ptr.is_null() {
        modified.p_enabled_features = &local_features;
    }
    let mut local_ts =
        vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
    if saved.vk12_ptr.is_null() && saved.ts_ptr.is_null() {
        local_ts.p_next = modified.p_next.cast_mut();
        modified.p_next = std::ptr::from_ref(&local_ts).cast();
    }

    // SAFETY: all local buffers outlive the call; caller pNext is restored after.
    let result = unsafe {
        (instance.instance.fp_v1_0().create_device)(physical_device, &modified, allocator, out)
    };
    // SAFETY: `orig` is still live.
    unsafe { saved.restore() };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fam(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            queue_count: count,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        }
    }

    #[test]
    fn prefers_same_gfx_family_for_transfer_and_dedicated_for_sparse() {
        let fams = [
            fam(
                vk::QueueFlags::GRAPHICS
                    | vk::QueueFlags::COMPUTE
                    | vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING,
                16,
            ),
            fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2),
        ];
        let mut app = AppQueueCounts::new();
        app.insert((0, vk::DeviceQueueCreateFlags::empty()), 1);
        let plan = QueuePlan::choose(&fams, &app).unwrap();
        assert_eq!(plan.transfer, (0, 1));
        assert!(plan.transfer_supports_gfx_or_compute);
        assert_eq!(plan.sparse, (1, 0));
        assert!(!plan.shared_queue);
    }

    #[test]
    fn falls_back_to_shared_queue_when_only_one_spare_slot() {
        let fams = [fam(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING,
            2,
        )];
        let mut app = AppQueueCounts::new();
        app.insert((0, vk::DeviceQueueCreateFlags::empty()), 1);
        let plan = QueuePlan::choose(&fams, &app).unwrap();
        assert_eq!(plan.transfer, (0, 1));
        assert_eq!(plan.sparse, (0, 1));
        assert!(plan.shared_queue);
    }

    #[test]
    fn returns_none_when_no_spare_queues() {
        let fams = [fam(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING,
            1,
        )];
        let mut app = AppQueueCounts::new();
        app.insert((0, vk::DeviceQueueCreateFlags::empty()), 1);
        assert!(QueuePlan::choose(&fams, &app).is_none());
    }

    #[test]
    fn transfer_only_disables_gfx_flag() {
        let fams = [
            fam(vk::QueueFlags::GRAPHICS, 1),
            fam(vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING, 2),
        ];
        let mut app = AppQueueCounts::new();
        app.insert((0, vk::DeviceQueueCreateFlags::empty()), 1);
        let plan = QueuePlan::choose(&fams, &app).unwrap();
        assert_eq!(plan.transfer, (1, 0));
        assert!(!plan.transfer_supports_gfx_or_compute);
        assert_eq!(plan.sparse, (1, 1));
        assert!(!plan.shared_queue);
    }
}

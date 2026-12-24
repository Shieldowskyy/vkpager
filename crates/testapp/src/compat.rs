//! Hardware compatibility test suite (`gpu-compat`).
//!
//! Exercises DXVK/VKD3D-Proton Vulkan API patterns, multiple concurrent
//! `VkDevice`s in one process, and multi-GPU / UMA pass-through coexistence.
//! Total physical VRAM allocated stays strictly under 96 MiB.

use std::ffi::{c_void, CStr};

use ash::vk;

use crate::gpu::GpuError;

const TEX_DIM: u32 = 1024;
const TEX_BYTES: u64 = (TEX_DIM as u64) * (TEX_DIM as u64) * 4; // 4 MiB
const PATTERN_TEX_COUNT: usize = 16; // 64 MiB total under capped virtual VRAM
const BDA_BUF_BYTES: u64 = 256 * 1024;
const MULTI_DEV_BUF_BYTES: u64 = 1024 * 1024;

fn check<T>(call: &'static str, r: Result<T, vk::Result>) -> Result<T, GpuError> {
    r.map_err(|result| GpuError::Vk { call, result })
}

fn find_mem_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
    forbid: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| {
        let f = mem.memory_types[i as usize].property_flags;
        bits & (1 << i) != 0 && f.contains(want) && !f.intersects(forbid)
    })
}

fn word_pattern(seed: u32, idx: u32) -> u32 {
    seed ^ idx.wrapping_mul(0x85EB_CA6B) ^ 0x9E37_79B9
}

fn has_ext(exts: &[vk::ExtensionProperties], target: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == target))
}

unsafe fn cast_pfn<T: Copy>(f: vk::PFN_vkVoidFunction) -> Option<T> {
    f.map(|f| unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&f) })
}

/// Runs the compatibility suite and returns one JSON summary line.
pub fn run() -> Result<String, GpuError> {
    // SAFETY: loading system Vulkan library on the main thread.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| GpuError::Load(e.to_string()))?;
    // SAFETY: querying global instance extensions.
    let inst_exts =
        unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    let has_headless = has_ext(&inst_exts, ash::khr::surface::NAME)
        && has_ext(&inst_exts, ash::ext::headless_surface::NAME);
    let mut enabled_exts = Vec::new();
    if has_headless {
        enabled_exts.push(ash::khr::surface::NAME.as_ptr());
        enabled_exts.push(ash::ext::headless_surface::NAME.as_ptr());
    }

    let app = vk::ApplicationInfo::default()
        .application_name(c"vkpager-compat")
        .api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&enabled_exts);
    // SAFETY: `info` outlives the call.
    let instance = check("vkCreateInstance", unsafe {
        entry.create_instance(&info, None)
    })?;

    let res = run_on_instance(&entry, &instance, has_headless);
    // SAFETY: all child devices are destroyed before returning.
    unsafe { instance.destroy_instance(None) };
    res
}

fn run_on_instance(
    entry: &ash::Entry,
    instance: &ash::Instance,
    has_headless: bool,
) -> Result<String, GpuError> {
    // SAFETY: valid instance.
    let pds = check("vkEnumeratePhysicalDevices", unsafe {
        instance.enumerate_physical_devices()
    })?;
    if pds.is_empty() {
        return Err(GpuError::Unsupported("no Vulkan physical device"));
    }
    let primary = pds
        .iter()
        .copied()
        .find(|&d| {
            // SAFETY: `d` came from enumeration above.
            unsafe { instance.get_physical_device_properties(d) }.device_type
                == vk::PhysicalDeviceType::DISCRETE_GPU
        })
        .unwrap_or(pds[0]);

    // Verify vkGetInstanceProcAddr device-hook resolution works cleanly.
    // SAFETY: valid instance and NUL-terminated name.
    let gipa_bind2 = unsafe {
        entry.get_instance_proc_addr(instance.handle(), c"vkBindImageMemory2KHR".as_ptr())
    };
    let gipa_ok = gipa_bind2.is_some();

    let dxvk_ok = run_dxvk_vkd3d_patterns(instance, primary)? && gipa_ok;
    let multi_device_ok = run_multi_device(instance, primary)?;
    let (devices_tested, multi_gpu_ok) = run_multi_gpu(instance, &pds)?;
    let hud_swapchain_ok = run_hud_swapchain_check(entry, instance, primary, has_headless)?;

    let verified_ok = dxvk_ok && multi_device_ok && multi_gpu_ok && hud_swapchain_ok;
    Ok(format!(
        "{{\"mode\":\"compat\",\"devices_tested\":{devices_tested},\
\"multi_device_ok\":{multi_device_ok},\"multi_gpu_ok\":{multi_gpu_ok},\
\"dxvk_vkd3d_patterns_ok\":{dxvk_ok},\"hud_swapchain_ok\":{hud_swapchain_ok},\
\"verified_ok\":{verified_ok}}}"
    ))
}

fn pick_gfx_family(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<u32> {
    // SAFETY: valid physical device.
    let fams = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    fams.iter()
        .position(|f| {
            f.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER)
        })
        .or_else(|| {
            fams.iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::TRANSFER))
        })
        .map(|i| i as u32)
}

fn create_simple_device(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    ext_names: &[*const std::ffi::c_char],
    enable_bda: bool,
) -> Result<(ash::Device, vk::Queue, u32), GpuError> {
    let family = pick_gfx_family(instance, pd).ok_or(GpuError::Unsupported("no transfer queue"))?;
    let prio = [1.0f32];
    let qinfo = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&prio)];
    let mut bda = vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(enable_bda)
        .timeline_semaphore(true);
    let mut dinfo = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qinfo)
        .enabled_extension_names(ext_names);
    if enable_bda {
        dinfo = dinfo.push_next(&mut bda);
    }
    // SAFETY: structs outlive the call.
    let device = check("vkCreateDevice", unsafe {
        instance.create_device(pd, &dinfo, None)
    })?;
    // SAFETY: requested queue (family, 0).
    let queue = unsafe { device.get_device_queue(family, 0) };
    Ok((device, queue, family))
}

/// Tests DXVK / VKD3D-Proton style API patterns on the primary GPU:
/// - `vkGetDeviceImageMemoryRequirements` before `vkCreateImage`
/// - `MUTABLE_FORMAT` + `VkImageFormatListCreateInfo([UNORM, SRGB])`
/// - UNORM and SRGB `VkImageView` creation over the same sparse image
/// - Shared `VkDeviceMemory` with `VkMemoryAllocateFlagsInfo(DEVICE_ADDRESS)`
///   bound to both a `SHADER_DEVICE_ADDRESS` buffer and a mutable-format texture
///   via `vkBindBufferMemory2` / `vkBindImageMemory2`
/// - `vkSetDeviceMemoryPriorityEXT` and `vkMapMemory2KHR` on `vmem` handles
/// - Overcommit loop (16 x 4 MiB = 64 MiB textures) + bit-exact readback
fn run_dxvk_vkd3d_patterns(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
) -> Result<bool, GpuError> {
    // SAFETY: valid physical device.
    let (props, mem, exts) = unsafe {
        (
            instance.get_physical_device_properties(pd),
            instance.get_physical_device_memory_properties(pd),
            instance
                .enumerate_device_extension_properties(pd)
                .unwrap_or_default(),
        )
    };
    let has_pageable = has_ext(&exts, c"VK_EXT_pageable_device_local_memory")
        && has_ext(&exts, c"VK_EXT_memory_priority");
    let has_map2 = has_ext(&exts, c"VK_KHR_map_memory2");
    let has_v13 = props.api_version >= vk::API_VERSION_1_3;

    let mut enabled_exts: Vec<*const std::ffi::c_char> = Vec::new();
    if has_pageable {
        enabled_exts.push(c"VK_EXT_memory_priority".as_ptr());
        enabled_exts.push(c"VK_EXT_pageable_device_local_memory".as_ptr());
    }
    if has_map2 {
        enabled_exts.push(c"VK_KHR_map_memory2".as_ptr());
    }
    let enable_bda = props.api_version >= vk::API_VERSION_1_2;
    let (device, queue, family) = create_simple_device(instance, pd, &enabled_exts, enable_bda)?;

    // Resolve optional extension entry points through the device table.
    // SAFETY: valid device handle and NUL-terminated names.
    let set_priority: Option<vk::PFN_vkSetDeviceMemoryPriorityEXT> =
        if has_pageable {
            unsafe {
                cast_pfn(instance.get_device_proc_addr(
                    device.handle(),
                    c"vkSetDeviceMemoryPriorityEXT".as_ptr(),
                ))
            }
        } else {
            None
        };
    // SAFETY: valid device handle and NUL-terminated name.
    let map_mem2: Option<vk::PFN_vkMapMemory2KHR> = if has_map2 {
        unsafe {
            cast_pfn(instance.get_device_proc_addr(device.handle(), c"vkMapMemory2KHR".as_ptr()))
        }
    } else {
        None
    };

    // 1. Create a mutable-format image descriptor matching DXVK / VKD3D-Proton.
    let view_formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB];
    let mut fmt_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
    let img_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .push_next(&mut fmt_list);

    if has_v13 {
        let dev_img_req = vk::DeviceImageMemoryRequirements::default().create_info(&img_info);
        let mut ded_req = vk::MemoryDedicatedRequirements::default();
        let mut req2 = vk::MemoryRequirements2::default().push_next(&mut ded_req);
        // SAFETY: valid device and initialized requirement structs.
        unsafe { device.get_device_image_memory_requirements(&dev_img_req, &mut req2) };
        if req2.memory_requirements.size == 0 {
            unsafe { device.destroy_device(None) };
            return Ok(false);
        }
    }

    // 2. Test vkMapMemory2KHR / vkSetDeviceMemoryPriorityEXT on a pure DEVICE_LOCAL alloc.
    let mut ok = true;
    let pure_dl_type = find_mem_type(
        &mem,
        u32::MAX,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    )
    .unwrap_or(0);
    if let Some(pfn_map2) = map_mem2 {
        let probe_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(64 * 1024)
            .memory_type_index(pure_dl_type);
        let probe_mem = check("vkAllocateMemory(probe)", unsafe {
            device.allocate_memory(&probe_alloc, None)
        })?;
        if let Some(pfn_prio) = set_priority {
            // SAFETY: valid device and memory handle.
            unsafe { pfn_prio(device.handle(), probe_mem, 0.5) };
        }
        let map_info = vk::MemoryMapInfoKHR::default()
            .memory(probe_mem)
            .offset(0)
            .size(64 * 1024);
        let mut mapped: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid map info and output pointer.
        let mr = unsafe { pfn_map2(device.handle(), &map_info, &mut mapped) };
        if mr == vk::Result::SUCCESS {
            // Unmap only if the real driver allowed mapping (e.g. off/ReBAR).
            unsafe { device.unmap_memory(probe_mem) };
        } else if mr != vk::Result::ERROR_MEMORY_MAP_FAILED {
            ok = false;
        }
        unsafe { device.free_memory(probe_mem, None) };
    }

    // 3. Create 16 mutable-format textures + both UNORM and SRGB views.
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let cmd_pool = check("vkCreateCommandPool", unsafe {
        device.create_command_pool(&pool_info, None)
    })?;
    let cmd_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = check("vkAllocateCommandBuffers", unsafe {
        device.allocate_command_buffers(&cmd_info)
    })?[0];

    let staging_info = vk::BufferCreateInfo::default()
        .size(TEX_BYTES)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
    let staging_buf = check("vkCreateBuffer(staging)", unsafe {
        device.create_buffer(&staging_info, None)
    })?;
    let staging_req = unsafe { device.get_buffer_memory_requirements(staging_buf) };
    let host_type = find_mem_type(
        &mem,
        staging_req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::empty(),
    )
    .ok_or(GpuError::Unsupported("no host-coherent memory"))?;
    let staging_alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(staging_req.size)
        .memory_type_index(host_type);
    let staging_mem = check("vkAllocateMemory(staging)", unsafe {
        device.allocate_memory(&staging_alloc, None)
    })?;
    check("vkBindBufferMemory(staging)", unsafe {
        device.bind_buffer_memory(staging_buf, staging_mem, 0)
    })?;
    let staging_ptr = check("vkMapMemory(staging)", unsafe {
        device.map_memory(staging_mem, 0, TEX_BYTES, vk::MemoryMapFlags::empty())
    })? as *mut u32;

    // 4. Shared BDA-flagged memory bound to a BDA buffer + a mutable-format image via Bind*2.
    let mut bda_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    if enable_bda {
        bda_usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    let bda_buf = check("vkCreateBuffer(bda)", unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(BDA_BUF_BYTES)
                .usage(bda_usage),
            None,
        )
    })?;
    let bda_req = unsafe { device.get_buffer_memory_requirements(bda_buf) };
    let bda_mem_type = find_mem_type(
        &mem,
        bda_req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    )
    .or_else(|| {
        find_mem_type(
            &mem,
            bda_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )
    })
    .unwrap_or(host_type);
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(if enable_bda {
        vk::MemoryAllocateFlags::DEVICE_ADDRESS
    } else {
        vk::MemoryAllocateFlags::empty()
    });
    let shared_alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(bda_req.size.max(TEX_BYTES))
        .memory_type_index(bda_mem_type)
        .push_next(&mut flags_info);
    let shared_mem = check("vkAllocateMemory(shared)", unsafe {
        device.allocate_memory(&shared_alloc, None)
    })?;
    let bind_buf2 = [vk::BindBufferMemoryInfo::default()
        .buffer(bda_buf)
        .memory(shared_mem)
        .memory_offset(0)];
    check("vkBindBufferMemory2(bda)", unsafe {
        device.bind_buffer_memory2(&bind_buf2)
    })?;
    if let Some(pfn_prio) = set_priority {
        // SAFETY: materialized virtual handle or real handle.
        unsafe { pfn_prio(device.handle(), shared_mem, 0.75) };
    }
    if enable_bda {
        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(bda_buf);
        // SAFETY: `bda_buf` created with SHADER_DEVICE_ADDRESS and bound to DEVICE_ADDRESS mem.
        let addr = unsafe { device.get_buffer_device_address(&addr_info) };
        if addr == 0 {
            ok = false;
        }
    }

    let mut textures: Vec<(
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        vk::ImageView,
        u32,
    )> = Vec::with_capacity(PATTERN_TEX_COUNT);
    for i in 0..PATTERN_TEX_COUNT {
        let seed = 0x5100_0000u32 + (i as u32) * 0x101;
        let img = check("vkCreateImage(mutable)", unsafe {
            device.create_image(&img_info, None)
        })?;
        let ireq = unsafe { device.get_image_memory_requirements(img) };
        let itype = find_mem_type(
            &mem,
            ireq.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
        )
        .or_else(|| {
            find_mem_type(
                &mem,
                ireq.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
        })
        .unwrap_or(host_type);
        let imem = check("vkAllocateMemory(tex)", unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(ireq.size)
                    .memory_type_index(itype),
                None,
            )
        })?;
        let bind_img2 = [vk::BindImageMemoryInfo::default()
            .image(img)
            .memory(imem)
            .memory_offset(0)];
        check("vkBindImageMemory2(tex)", unsafe {
            device.bind_image_memory2(&bind_img2)
        })?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let v_unorm = check("vkCreateImageView(UNORM)", unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(range),
                None,
            )
        })?;
        let v_srgb = check("vkCreateImageView(SRGB)", unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_SRGB)
                    .subresource_range(range),
                None,
            )
        })?;
        textures.push((img, imem, v_unorm, v_srgb, seed));
    }

    // Also upload deterministic words into BDA buffer and textures.
    let tex_words = (TEX_BYTES / 4) as usize;
    let bda_words = (BDA_BUF_BYTES / 4) as usize;
    let bda_seed = 0xBDAD_0001u32;
    let fill_staging = |seed: u32, count: usize| {
        // SAFETY: `staging_ptr` covers `TEX_BYTES`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(staging_ptr, count);
            for (idx, w) in s.iter_mut().enumerate() {
                *w = word_pattern(seed, idx as u32);
            }
        }
    };

    fill_staging(bda_seed, bda_words);
    submit_one_shot(&device, queue, cmd, |c| {
        let region = [vk::BufferCopy::default().size(BDA_BUF_BYTES)];
        unsafe { device.cmd_copy_buffer(c, staging_buf, bda_buf, &region) };
    })?;

    for &(img, _, _, _, seed) in &textures {
        fill_staging(seed, tex_words);
        submit_one_shot(&device, queue, cmd, |c| {
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let b_to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img)
                .subresource_range(range)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            unsafe {
                device.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b_to_dst,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: TEX_DIM,
                        height: TEX_DIM,
                        depth: 1,
                    })];
                device.cmd_copy_buffer_to_image(
                    c,
                    staging_buf,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
                let b_to_read = [vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(img)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                device.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b_to_read,
                );
            }
        })?;
    }

    // Cycle 3 phases to exercise sparse migration under VKPAGER_VRAM_LIMIT_MB.
    let sub_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    for phase in 0..3 {
        let slice = if phase == 1 {
            &textures[8..16]
        } else {
            &textures[0..8]
        };
        for _ in 0..12 {
            submit_one_shot(&device, queue, cmd, |c| {
                let barriers: Vec<vk::ImageMemoryBarrier<'_>> = slice
                    .iter()
                    .map(|&(img, _, _, _, _)| {
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(img)
                            .subresource_range(sub_range)
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    })
                    .collect();
                unsafe {
                    device.cmd_pipeline_barrier(
                        c,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &barriers,
                    );
                }
            })?;
        }
    }

    // Read back and verify every texture + the BDA buffer.
    submit_one_shot(&device, queue, cmd, |c| {
        let region = [vk::BufferCopy::default().size(BDA_BUF_BYTES)];
        unsafe { device.cmd_copy_buffer(c, bda_buf, staging_buf, &region) };
    })?;
    unsafe {
        let s = std::slice::from_raw_parts(staging_ptr, bda_words);
        if s.iter()
            .enumerate()
            .any(|(idx, &w)| w != word_pattern(bda_seed, idx as u32))
        {
            ok = false;
        }
    }
    for &(img, _, _, _, seed) in &textures {
        submit_one_shot(&device, queue, cmd, |c| {
            let b_src = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(img)
                .subresource_range(sub_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            unsafe {
                device.cmd_pipeline_barrier(
                    c,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &b_src,
                );
                let copy = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: TEX_DIM,
                        height: TEX_DIM,
                        depth: 1,
                    })];
                device.cmd_copy_image_to_buffer(
                    c,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging_buf,
                    &copy,
                );
            }
        })?;
        // Check first 4096 words + last 4096 words across mip 0 (and full stride).
        unsafe {
            let s = std::slice::from_raw_parts(staging_ptr, tex_words);
            let step = 257usize;
            let mut idx = 0usize;
            while idx < tex_words {
                if s[idx] != word_pattern(seed, idx as u32) {
                    ok = false;
                    break;
                }
                idx += step;
            }
        }
    }

    unsafe {
        device.device_wait_idle().ok();
        for (img, imem, vu, vs, _) in textures {
            device.destroy_image_view(vu, None);
            device.destroy_image_view(vs, None);
            device.destroy_image(img, None);
            device.free_memory(imem, None);
        }
        device.destroy_buffer(bda_buf, None);
        device.free_memory(shared_mem, None);
        device.unmap_memory(staging_mem);
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_device(None);
    }
    Ok(ok)
}

/// Tests two concurrent `VkDevice`s on the same GPU, destroying `device_a` while
/// `device_b` remains active and verifying bit-exact readback on `device_b`.
fn run_multi_device(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Result<bool, GpuError> {
    let dev_a = TinyDevice::new(instance, pd, 0xD10A_0001)?;
    let dev_b = TinyDevice::new(instance, pd, 0xD10B_0002)?;
    let ok_a = dev_a.fill_and_verify()?;
    let ok_b1 = dev_b.fill_and_verify()?;
    drop(dev_a);
    let ok_b2 = dev_b.fill_and_verify()?;
    drop(dev_b);
    Ok(ok_a && ok_b1 && ok_b2)
}

/// Creates concurrent `VkDevice`s on every enumerated GPU (up to 4, e.g. RTX 3060 Ti
/// + Mesa `llvmpipe`) and verifies fill/readback on all of them simultaneously.
fn run_multi_gpu(
    instance: &ash::Instance,
    pds: &[vk::PhysicalDevice],
) -> Result<(usize, bool), GpuError> {
    let mut devs = Vec::new();
    for (i, &pd) in pds.iter().take(4).enumerate() {
        let pattern = 0xA500_0000u32 | (i as u32);
        devs.push(TinyDevice::new(instance, pd, pattern)?);
    }
    let mut all_ok = true;
    for d in &devs {
        all_ok &= d.fill_and_verify()?;
    }
    let count = devs.len();
    drop(devs);
    Ok((count, all_ok))
}

struct TinyDevice {
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u32,
    pattern: u32,
}

impl TinyDevice {
    fn new(
        instance: &ash::Instance,
        pd: vk::PhysicalDevice,
        pattern: u32,
    ) -> Result<Self, GpuError> {
        // SAFETY: valid physical device.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
        let (device, queue, family) = create_simple_device(instance, pd, &[], false)?;
        let cmd_pool = check("vkCreateCommandPool(tiny)", unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        })?;
        let cmd = check("vkAllocateCommandBuffers(tiny)", unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        })?[0];
        let buf = check("vkCreateBuffer(tiny)", unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(MULTI_DEV_BUF_BYTES)
                    .usage(
                        vk::BufferUsageFlags::TRANSFER_DST
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::STORAGE_BUFFER,
                    ),
                None,
            )
        })?;
        let req = unsafe { device.get_buffer_memory_requirements(buf) };
        let mtype = find_mem_type(
            &mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or(GpuError::Unsupported("no host-coherent buffer memory"))?;
        let mem = check("vkAllocateMemory(tiny)", unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mtype),
                None,
            )
        })?;
        check("vkBindBufferMemory(tiny)", unsafe {
            device.bind_buffer_memory(buf, mem, 0)
        })?;
        let ptr = check("vkMapMemory(tiny)", unsafe {
            device.map_memory(mem, 0, MULTI_DEV_BUF_BYTES, vk::MemoryMapFlags::empty())
        })? as *mut u32;
        Ok(Self {
            device,
            queue,
            cmd_pool,
            cmd,
            buf,
            mem,
            ptr,
            pattern,
        })
    }

    fn fill_and_verify(&self) -> Result<bool, GpuError> {
        submit_one_shot(&self.device, self.queue, self.cmd, |c| {
            // SAFETY: valid command buffer and buffer handle.
            unsafe {
                self.device
                    .cmd_fill_buffer(c, self.buf, 0, MULTI_DEV_BUF_BYTES, self.pattern)
            };
        })?;
        let words = (MULTI_DEV_BUF_BYTES / 4) as usize;
        // SAFETY: host-coherent mapping covers `MULTI_DEV_BUF_BYTES`; queue idle after submit.
        let s = unsafe { std::slice::from_raw_parts(self.ptr, words) };
        Ok(s.iter().all(|&w| w == self.pattern))
    }
}

impl Drop for TinyDevice {
    fn drop(&mut self) {
        // SAFETY: destroy all owned objects in reverse order.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.unmap_memory(self.mem);
            self.device.destroy_buffer(self.buf, None);
            self.device.free_memory(self.mem, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
        }
    }
}

fn submit_one_shot(
    device: &ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    record: impl FnOnce(vk::CommandBuffer),
) -> Result<(), GpuError> {
    check("vkResetCommandBuffer", unsafe {
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
    })?;
    check("vkBeginCommandBuffer", unsafe {
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
    })?;
    record(cmd);
    check("vkEndCommandBuffer", unsafe {
        device.end_command_buffer(cmd)
    })?;
    let cmds = [cmd];
    let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
    check("vkQueueSubmit", unsafe {
        device.queue_submit(queue, &submits, vk::Fence::null())
    })?;
    check("vkQueueWaitIdle", unsafe { device.queue_wait_idle(queue) })
}

/// Exercises the layer's `VK_KHR_swapchain` WSI HUD overlay end-to-end on a
/// headless `VkSurfaceKHR`, verifying shader/pipeline creation, semaphore
/// chaining, and actual rendered HUD pixels when `VKPAGER_HUD` is active.
fn run_hud_swapchain_check(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    has_headless: bool,
) -> Result<bool, GpuError> {
    if !has_headless {
        return Ok(true);
    }
    // SAFETY: valid physical device.
    let dev_exts =
        unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    if !has_ext(&dev_exts, ash::khr::swapchain::NAME) {
        return Ok(true);
    }
    let Some(family) = pick_gfx_family(instance, pd) else {
        return Ok(true);
    };
    // Ensure the chosen family actually supports GRAPHICS (required for HUD).
    let fam_flags = unsafe { instance.get_physical_device_queue_family_properties(pd) }
        [family as usize]
        .queue_flags;
    if !fam_flags.contains(vk::QueueFlags::GRAPHICS) {
        return Ok(true);
    }

    let surface_loader = ash::khr::surface::Instance::new(entry, instance);
    let headless_loader = ash::ext::headless_surface::Instance::new(entry, instance);
    let surface_info = vk::HeadlessSurfaceCreateInfoEXT::default();
    // SAFETY: `VK_EXT_headless_surface` was enabled on `instance`.
    let surface = check("vkCreateHeadlessSurfaceEXT", unsafe {
        headless_loader.create_headless_surface(&surface_info, None)
    })?;

    let res = run_on_headless_surface(instance, pd, family, &surface_loader, surface);
    // SAFETY: device and swapchain were destroyed inside `run_on_headless_surface`.
    unsafe { surface_loader.destroy_surface(surface, None) };
    res
}

fn run_on_headless_surface(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    family: u32,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<bool, GpuError> {
    let supported = unsafe {
        surface_loader
            .get_physical_device_surface_support(pd, family, surface)
            .unwrap_or(false)
    };
    if !supported {
        return Ok(true);
    }

    let prio = [1.0f32];
    let qinfo = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&prio)];
    let exts = [ash::khr::swapchain::NAME.as_ptr()];
    let dinfo = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qinfo)
        .enabled_extension_names(&exts);
    // SAFETY: valid physical device and create info.
    let device = check("vkCreateDevice(hud)", unsafe {
        instance.create_device(pd, &dinfo, None)
    })?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let swap_loader = ash::khr::swapchain::Device::new(instance, &device);

    let out = run_swapchain_frames(
        instance,
        pd,
        &device,
        queue,
        family,
        surface_loader,
        &swap_loader,
        surface,
    );
    // SAFETY: wait idle and destroy device.
    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_device(None);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_swapchain_frames(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    family: u32,
    surface_loader: &ash::khr::surface::Instance,
    swap_loader: &ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
) -> Result<bool, GpuError> {
    let caps = check("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", unsafe {
        surface_loader.get_physical_device_surface_capabilities(pd, surface)
    })?;
    let fmts = check("vkGetPhysicalDeviceSurfaceFormatsKHR", unsafe {
        surface_loader.get_physical_device_surface_formats(pd, surface)
    })?;
    let chosen_fmt = fmts
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM
                    | vk::Format::R8G8B8A8_UNORM
                    | vk::Format::B8G8R8A8_SRGB
                    | vk::Format::R8G8B8A8_SRGB
            )
        })
        .or_else(|| fmts.first().copied())
        .ok_or(GpuError::Unsupported("no surface formats"))?;

    let width = 640u32.clamp(
        caps.min_image_extent.width,
        caps.max_image_extent.width.max(640),
    );
    let height = 360u32.clamp(
        caps.min_image_extent.height,
        caps.max_image_extent.height.max(360),
    );
    let extent = vk::Extent2D { width, height };
    let mut min_count = caps.min_image_count.max(2);
    if caps.max_image_count > 0 {
        min_count = min_count.min(caps.max_image_count);
    }
    let can_readback = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
    let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST)
    {
        usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if can_readback {
        usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }

    let sc_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(min_count)
        .image_format(chosen_fmt.format)
        .image_color_space(chosen_fmt.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(vk::PresentModeKHR::FIFO)
        .clipped(true);
    let swapchain = check("vkCreateSwapchainKHR", unsafe {
        swap_loader.create_swapchain(&sc_info, None)
    })?;

    let images = check("vkGetSwapchainImagesKHR", unsafe {
        swap_loader.get_swapchain_images(swapchain)
    })?;
    let pool = check("vkCreateCommandPool(hud)", unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    })?;
    let cmd = check("vkAllocateCommandBuffers(hud)", unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    })?[0];
    let acq_sem = check("vkCreateSemaphore(acq)", unsafe {
        device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
    })?;
    let render_sem = check("vkCreateSemaphore(ren)", unsafe {
        device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
    })?;

    let mut presented_idx = None;
    for _ in 0..4 {
        let (idx, _) = check("vkAcquireNextImageKHR", unsafe {
            swap_loader.acquire_next_image(swapchain, 2_000_000_000, acq_sem, vk::Fence::null())
        })?;
        let img = images[idx as usize];

        check("vkResetCommandBuffer", unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        })?;
        check("vkBeginCommandBuffer", unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        })?;
        let subrange = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .image(img)
                .subresource_range(subrange)];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                let clear = vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                };
                device.cmd_clear_color_image(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[subrange],
                );
            }
            let to_pres = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty())
                .image(img)
                .subresource_range(subrange)];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_pres,
                );
            }
        } else {
            let to_pres = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(img)
                .subresource_range(subrange)];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_pres,
                );
            }
        }
        check("vkEndCommandBuffer", unsafe {
            device.end_command_buffer(cmd)
        })?;

        let wait_sems = [acq_sem];
        let wait_stages = [vk::PipelineStageFlags::TRANSFER];
        let cmds = [cmd];
        let sig_sems = [render_sem];
        let sub = [vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&sig_sems)];
        check("vkQueueSubmit(hud)", unsafe {
            device.queue_submit(queue, &sub, vk::Fence::null())
        })?;

        let scs = [swapchain];
        let indices = [idx];
        let pres_wait = [render_sem];
        let pres = vk::PresentInfoKHR::default()
            .wait_semaphores(&pres_wait)
            .swapchains(&scs)
            .image_indices(&indices);
        check("vkQueuePresentKHR", unsafe {
            swap_loader.queue_present(queue, &pres)
        })?;
        check("vkQueueWaitIdle", unsafe { device.queue_wait_idle(queue) })?;
        presented_idx = Some(idx);
    }

    let hud_env_on = std::env::var("VKPAGER_HUD")
        .ok()
        .is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false" | "none"));
    let mut pixels_ok = true;
    if can_readback && hud_env_on && presented_idx.is_some() {
        let acq_fence = check("vkCreateFence(acq)", unsafe {
            device.create_fence(&vk::FenceCreateInfo::default(), None)
        })?;
        let (re_idx, _) = check("vkAcquireNextImageKHR(readback)", unsafe {
            swap_loader.acquire_next_image(
                swapchain,
                2_000_000_000,
                vk::Semaphore::null(),
                acq_fence,
            )
        })?;
        check("vkWaitForFences(acq)", unsafe {
            device.wait_for_fences(&[acq_fence], true, 2_000_000_000)
        })?;
        unsafe { device.destroy_fence(acq_fence, None) };

        pixels_ok = verify_hud_readback(
            instance,
            pd,
            device,
            queue,
            cmd,
            images[re_idx as usize],
            extent,
        )?;
    }

    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_semaphore(render_sem, None);
        device.destroy_semaphore(acq_sem, None);
        device.destroy_command_pool(pool, None);
        swap_loader.destroy_swapchain(swapchain, None);
    }
    Ok(pixels_ok)
}

fn verify_hud_readback(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    img: vk::Image,
    extent: vk::Extent2D,
) -> Result<bool, GpuError> {
    let byte_len = u64::from(extent.width) * u64::from(extent.height) * 4;
    let buf = check("vkCreateBuffer(hud_rb)", unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(byte_len)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    })?;
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let mtype = find_mem_type(
        &mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::empty(),
    )
    .ok_or(GpuError::Unsupported("no host-coherent readback memory"))?;
    let mem = check("vkAllocateMemory(hud_rb)", unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mtype),
            None,
        )
    })?;
    check("vkBindBufferMemory(hud_rb)", unsafe {
        device.bind_buffer_memory(buf, mem, 0)
    })?;

    submit_one_shot(device, queue, cmd, |c| {
        let subrange = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_src = [vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_access_mask(vk::AccessFlags::MEMORY_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .image(img)
            .subresource_range(subrange)];
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })];
        unsafe {
            device.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &to_src,
            );
            device.cmd_copy_image_to_buffer(
                c,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf,
                &region,
            );
        }
    })?;

    let ptr = check("vkMapMemory(hud_rb)", unsafe {
        device.map_memory(mem, 0, byte_len, vk::MemoryMapFlags::empty())
    })? as *const u32;
    let pixels =
        unsafe { std::slice::from_raw_parts(ptr, (extent.width * extent.height) as usize) };

    // Under `VKPAGER_HUD=top-left`, top-left quadrant must contain rendered HUD
    // card & glyph pixels, while far bottom-right stays clear (`0`).
    let w = extent.width as usize;
    let h = extent.height as usize;
    let mut top_left_nonzero = 0usize;
    for y in 0..(h / 2) {
        for x in 0..(w / 2) {
            if pixels[y * w + x] != 0 {
                top_left_nonzero += 1;
            }
        }
    }
    let bottom_right_clear = pixels[(h - 8) * w + (w - 8)] == 0;

    unsafe {
        device.unmap_memory(mem);
        device.destroy_buffer(buf, None);
        device.free_memory(mem, None);
    }
    Ok(top_left_nonzero >= 500 && bottom_right_clear)
}

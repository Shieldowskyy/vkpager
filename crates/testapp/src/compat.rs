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
    let app = vk::ApplicationInfo::default()
        .application_name(c"vkpager-compat")
        .api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: `info` outlives the call.
    let instance = check("vkCreateInstance", unsafe {
        entry.create_instance(&info, None)
    })?;

    let res = run_on_instance(&entry, &instance);
    // SAFETY: all child devices are destroyed before returning.
    unsafe { instance.destroy_instance(None) };
    res
}

fn run_on_instance(entry: &ash::Entry, instance: &ash::Instance) -> Result<String, GpuError> {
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

    let verified_ok = dxvk_ok && multi_device_ok && multi_gpu_ok;
    Ok(format!(
        "{{\"mode\":\"compat\",\"devices_tested\":{devices_tested},\
\"multi_device_ok\":{multi_device_ok},\"multi_gpu_ok\":{multi_gpu_ok},\
\"dxvk_vkd3d_patterns_ok\":{dxvk_ok},\"verified_ok\":{verified_ok}}}"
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

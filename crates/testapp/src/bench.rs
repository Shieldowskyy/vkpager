//! Capped real-GPU overcommit benchmark (`gpu-bench`).
//!
//! Hard-capped at [`BENCH_HARD_CAP_MIB`] so it cannot threaten a desktop that
//! shares the GPU. Creates a mix of render targets, 2D optimal textures (half
//! with full mip chains to exercise sparse mip tails), and geometry/storage
//! buffers, runs a 3-phase hot/cold frame loop, and verifies data integrity of
//! every texture (including mip tails) and buffer via readback.

use std::time::Instant;

use ash::vk;

use crate::gpu::GpuError;
use crate::stats;

/// Upper bound on total working set allocated by `gpu-bench`.
pub const BENCH_HARD_CAP_MIB: u64 = 256;

const TEX_DIM: u32 = 1024;
const TEX_MIB: u64 = 4; // 1024x1024 RGBA8 mip 0
const BUF_BYTES: u64 = 4 * 1024 * 1024;
const STAGING_BYTES: u64 = 8 * 1024 * 1024;
const MIP_LEVELS: u32 = 10; // 1024 -> ... -> 2

/// Parameters for `gpu-bench`.
pub struct BenchArgs {
    pub working_set_mib: u64,
    pub frames: usize,
}

struct GpuBuf {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    seed: u32,
}

struct GpuTex {
    handle: vk::Image,
    memory: vk::DeviceMemory,
    mip_levels: u32,
    seed: u32,
}

fn check<T>(call: &'static str, r: Result<T, vk::Result>) -> Result<T, GpuError> {
    r.map_err(|result| GpuError::Vk { call, result })
}

fn word_pattern(seed: u32, mip: u32, idx: u32) -> u32 {
    seed ^ mip.wrapping_mul(0x9E37_79B9) ^ idx.wrapping_mul(0x85EB_CA6B)
}

fn mip_extent(base: u32, mip: u32) -> u32 {
    (base >> mip).max(1)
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

/// Result of one full create -> upload -> render -> verify -> destroy cycle.
pub struct BenchCycleReport {
    pub device: String,
    pub textures: usize,
    pub buffers: usize,
    pub frames: usize,
    pub frames_ms: Vec<f64>,
    pub verified_ok: bool,
    pub created_objects: u64,
    pub destroyed_objects: u64,
}

/// Runs the capped GPU benchmark and returns one JSON line.
pub fn run(args: &BenchArgs) -> Result<String, GpuError> {
    let ws_mib = args.working_set_mib.clamp(24, BENCH_HARD_CAP_MIB);
    let r = run_cycle(ws_mib, args.frames.max(6))?;
    let s = stats::summarize(&r.frames_ms);
    Ok(format!(
        "{{\"gpu_bench\":true,\"device\":{:?},\"working_set_mib\":{ws_mib},\
\"textures\":{},\"buffers\":{},\"frames\":{},\
\"frame_ms\":{{\"p50\":{:.3},\"p95\":{:.3},\"p99\":{:.3},\"max\":{:.3}}},\
\"hitches\":{},\"leaked_objects\":{},\"verified_ok\":{}}}",
        r.device,
        r.textures,
        r.buffers,
        r.frames,
        s.p50,
        s.p95,
        s.p99,
        s.max,
        s.hitches,
        r.created_objects.saturating_sub(r.destroyed_objects),
        r.verified_ok,
    ))
}

/// Executes one complete create/upload/loop/verify/destroy benchmark cycle.
pub fn run_cycle(ws_mib: u64, frames: usize) -> Result<BenchCycleReport, GpuError> {
    let ws_mib = ws_mib.clamp(24, BENCH_HARD_CAP_MIB);
    let frames = frames.max(6);

    // SAFETY: loading system Vulkan library on the main thread.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| GpuError::Load(e.to_string()))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: `info` outlives the call.
    let instance = check("vkCreateInstance", unsafe {
        entry.create_instance(&info, None)
    })?;
    let mut result = run_on_instance(&instance, ws_mib, frames);
    // SAFETY: all child objects were destroyed before returning.
    unsafe { instance.destroy_instance(None) };
    if let Ok(r) = result.as_mut() {
        r.created_objects += 1;
        r.destroyed_objects += 1;
    }
    result
}

fn run_on_instance(
    instance: &ash::Instance,
    ws_mib: u64,
    frames: usize,
) -> Result<BenchCycleReport, GpuError> {
    // SAFETY: valid instance.
    let devices = check("vkEnumeratePhysicalDevices", unsafe {
        instance.enumerate_physical_devices()
    })?;
    let pd = devices
        .iter()
        .copied()
        .find(|&d| {
            // SAFETY: `d` comes from enumeration above.
            unsafe { instance.get_physical_device_properties(d) }.device_type
                == vk::PhysicalDeviceType::DISCRETE_GPU
        })
        .or_else(|| devices.first().copied())
        .ok_or(GpuError::Unsupported("no Vulkan device"))?;

    // SAFETY: valid physical device.
    let (props, mem) = unsafe {
        (
            instance.get_physical_device_properties(pd),
            instance.get_physical_device_memory_properties(pd),
        )
    };
    let name = props
        .device_name_as_c_str()
        .map_or_else(|_| "?".to_string(), |n| n.to_string_lossy().into_owned());
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let family = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .ok_or(GpuError::Unsupported("no graphics queue"))?;
    let family = u32::try_from(family).map_err(|_| GpuError::Unsupported("queue family"))?;

    let priorities = [1.0];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
    // SAFETY: valid device create info.
    let device = check("vkCreateDevice", unsafe {
        instance.create_device(pd, &dev_info, None)
    })?;
    let mut result = run_workload(&device, &mem, family, ws_mib, frames, &name);
    // SAFETY: `run_workload` waits idle and destroys everything it created.
    unsafe { device.destroy_device(None) };
    if let Ok(r) = result.as_mut() {
        r.created_objects += 1;
        r.destroyed_objects += 1;
    }
    result
}

struct Ctx<'a> {
    dev: &'a ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Ctx<'_> {
    fn submit_wait(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<f64, GpuError> {
        let start = Instant::now();
        // SAFETY: single-threaded queue/cmd/fence use; fence is waited before return.
        unsafe {
            check(
                "vkResetCommandBuffer",
                self.dev
                    .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()),
            )?;
            check(
                "vkBeginCommandBuffer",
                self.dev.begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ),
            )?;
            record(self.cmd);
            check("vkEndCommandBuffer", self.dev.end_command_buffer(self.cmd))?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            check(
                "vkQueueSubmit",
                self.dev.queue_submit(self.queue, &submit, self.fence),
            )?;
            check(
                "vkWaitForFences",
                self.dev.wait_for_fences(&[self.fence], true, u64::MAX),
            )?;
            check("vkResetFences", self.dev.reset_fences(&[self.fence]))?;
        }
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }
}

fn image_barrier(
    cmd: vk::CommandBuffer,
    dev: &ash::Device,
    image: vk::Image,
    mip_levels: u32,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let (src_stage, src_access) = if old == vk::ImageLayout::UNDEFINED {
        (
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
        )
    } else if old == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
        (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
        )
    } else {
        (
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        )
    };
    let dst_access = if new == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
        vk::AccessFlags::TRANSFER_WRITE
    } else {
        vk::AccessFlags::TRANSFER_READ
    };
    let b = [vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        })];
    // SAFETY: called inside an active command buffer recording.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &b,
        );
    }
}

fn alloc_and_bind_buf(
    dev: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    want: vk::MemoryPropertyFlags,
    forbid: vk::MemoryPropertyFlags,
    seed: u32,
) -> Result<GpuBuf, GpuError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid create info.
    let handle = check("vkCreateBuffer", unsafe { dev.create_buffer(&info, None) })?;
    let req = unsafe { dev.get_buffer_memory_requirements(handle) };
    let mem_type = find_mem_type(mem, req.memory_type_bits, want, forbid)
        .ok_or(GpuError::Unsupported("no matching buffer memory type"))?;
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = match unsafe { dev.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.destroy_buffer(handle, None) };
            return Err(GpuError::Vk {
                call: "vkAllocateMemory",
                result: e,
            });
        }
    };
    if let Err(e) = unsafe { dev.bind_buffer_memory(handle, memory, 0) } {
        unsafe {
            dev.destroy_buffer(handle, None);
            dev.free_memory(memory, None);
        }
        return Err(GpuError::Vk {
            call: "vkBindBufferMemory",
            result: e,
        });
    }
    Ok(GpuBuf {
        handle,
        memory,
        size,
        seed,
    })
}

fn alloc_and_bind_tex(
    dev: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    mip_levels: u32,
    usage: vk::ImageUsageFlags,
    seed: u32,
) -> Result<GpuTex, GpuError> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: TEX_DIM,
            height: TEX_DIM,
            depth: 1,
        })
        .mip_levels(mip_levels)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid image create info.
    let handle = check("vkCreateImage", unsafe { dev.create_image(&info, None) })?;
    let req = unsafe { dev.get_image_memory_requirements(handle) };
    let mem_type = find_mem_type(
        mem,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
    )
    .ok_or(GpuError::Unsupported(
        "no pure device-local image memory type",
    ))?;
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = match unsafe { dev.allocate_memory(&ai, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.destroy_image(handle, None) };
            return Err(GpuError::Vk {
                call: "vkAllocateMemory",
                result: e,
            });
        }
    };
    if let Err(e) = unsafe { dev.bind_image_memory(handle, memory, 0) } {
        unsafe {
            dev.destroy_image(handle, None);
            dev.free_memory(memory, None);
        }
        return Err(GpuError::Vk {
            call: "vkBindImageMemory",
            result: e,
        });
    }
    Ok(GpuTex {
        handle,
        memory,
        mip_levels,
        seed,
    })
}

fn run_workload(
    dev: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    family: u32,
    ws_mib: u64,
    frames: usize,
    name: &str,
) -> Result<BenchCycleReport, GpuError> {
    // SAFETY (setup/teardown): single-threaded resource lifetime.
    let queue = unsafe { dev.get_device_queue(family, 0) };
    let pool = check("vkCreateCommandPool", unsafe {
        dev.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(family),
            None,
        )
    })?;
    let cmd = check("vkAllocateCommandBuffers", unsafe {
        dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )
    })?[0];
    let fence = check("vkCreateFence", unsafe {
        dev.create_fence(&vk::FenceCreateInfo::default(), None)
    })?;
    let ctx = Ctx {
        dev,
        queue,
        cmd,
        fence,
    };

    let staging = alloc_and_bind_buf(
        dev,
        mem,
        STAGING_BYTES,
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::empty(),
        0,
    )?;
    let staging_ptr = check("vkMapMemory", unsafe {
        dev.map_memory(
            staging.memory,
            0,
            STAGING_BYTES,
            vk::MemoryMapFlags::empty(),
        )
    })?
    .cast::<u32>();

    // One pinned render target + equal split of textures and geometry/storage buffers.
    let rt = alloc_and_bind_tex(
        dev,
        mem,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC,
        0xDEAD_0001,
    )?;
    let remaining_mib = ws_mib.saturating_sub(TEX_MIB);
    let n_tex = ((remaining_mib * 3 / 4) / TEX_MIB).max(6) as usize;
    let n_buf = ((remaining_mib / 4) / (BUF_BYTES >> 20)).max(3) as usize;

    let mut textures = Vec::with_capacity(n_tex);
    let mut buffers = Vec::with_capacity(n_buf);
    for i in 0..n_tex {
        let mips = if i % 2 == 0 { MIP_LEVELS } else { 1 };
        let tex = alloc_and_bind_tex(
            dev,
            mem,
            mips,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            0x1000_0000 + i as u32,
        )?;
        textures.push(tex);
    }
    for i in 0..n_buf {
        let buf = alloc_and_bind_buf(
            dev,
            mem,
            BUF_BYTES,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE,
            0x2000_0000 + i as u32,
        )?;
        buffers.push(buf);
    }

    // Scratch buffer for frame-loop copies (device-local, non-uniform).
    let scratch = alloc_and_bind_buf(
        dev,
        mem,
        BUF_BYTES,
        vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
        0,
    )?;

    // Upload deterministic patterns to every buffer and every texture mip.
    for b in &buffers {
        let words = (b.size / 4) as usize;
        // SAFETY: `staging_ptr` is mapped for STAGING_BYTES >= BUF_BYTES.
        let slice = unsafe { std::slice::from_raw_parts_mut(staging_ptr, words) };
        for (idx, w) in slice.iter_mut().enumerate() {
            *w = word_pattern(b.seed, 0, idx as u32);
        }
        ctx.submit_wait(|c| {
            let region = [vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: b.size,
            }];
            unsafe { dev.cmd_copy_buffer(c, staging.handle, b.handle, &region) };
        })?;
    }

    for t in &textures {
        let mut regions = Vec::with_capacity(t.mip_levels as usize);
        let mut offset = 0u64;
        for mip in 0..t.mip_levels {
            let w = mip_extent(TEX_DIM, mip);
            let h = mip_extent(TEX_DIM, mip);
            let bytes = u64::from(w) * u64::from(h) * 4;
            let words = (bytes / 4) as usize;
            let base = (offset / 4) as usize;
            // SAFETY: total of all mips of 1024x1024 RGBA8 is ~5.33 MiB < 8 MiB staging.
            let slice = unsafe { std::slice::from_raw_parts_mut(staging_ptr.add(base), words) };
            for (idx, word) in slice.iter_mut().enumerate() {
                *word = word_pattern(t.seed, mip, idx as u32);
            }
            regions.push(vk::BufferImageCopy {
                buffer_offset: offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                },
            });
            offset += bytes;
        }
        ctx.submit_wait(|c| {
            image_barrier(
                c,
                dev,
                t.handle,
                t.mip_levels,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    c,
                    staging.handle,
                    t.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
            }
            image_barrier(
                c,
                dev,
                t.handle,
                t.mip_levels,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })?;
    }

    // Prepare render target in TRANSFER_DST_OPTIMAL.
    ctx.submit_wait(|c| {
        image_barrier(
            c,
            dev,
            rt.handle,
            1,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
    })?;

    // 3-phase hot/cold loop: A -> B -> A.
    let mut frames_ms = Vec::with_capacity(frames);
    let tex_third = (n_tex / 3).max(1);
    let buf_third = (n_buf / 3).max(1);
    for f in 0..frames {
        let phase = (f * 3) / frames;
        let tex_start = if phase == 1 { tex_third } else { 0 };
        let buf_start = if phase == 1 { buf_third } else { 0 };
        let cold_t = (tex_start + tex_third + (f % n_tex)) % n_tex;
        let cold_b = (buf_start + buf_third + (f % n_buf)) % n_buf;

        let ms = ctx.submit_wait(|c| {
            // Touch hot textures + 1 rotating cold texture via blit into RT.
            let mut t_indices: Vec<usize> =
                (tex_start..(tex_start + tex_third).min(n_tex)).collect();
            if !t_indices.contains(&cold_t) {
                t_indices.push(cold_t);
            }
            for &ti in &t_indices {
                let t = &textures[ti];
                image_barrier(
                    c,
                    dev,
                    t.handle,
                    t.mip_levels,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                let blit = [vk::ImageBlit {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offsets: [
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: TEX_DIM as i32,
                            y: TEX_DIM as i32,
                            z: 1,
                        },
                    ],
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offsets: [
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: 128,
                            y: 128,
                            z: 1,
                        },
                    ],
                }];
                unsafe {
                    dev.cmd_blit_image(
                        c,
                        t.handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        rt.handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit,
                        vk::Filter::LINEAR,
                    );
                }
                image_barrier(
                    c,
                    dev,
                    t.handle,
                    t.mip_levels,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }

            // Touch hot buffers + 1 rotating cold buffer via copy + vertex bind.
            let mut b_indices: Vec<usize> =
                (buf_start..(buf_start + buf_third).min(n_buf)).collect();
            if !b_indices.contains(&cold_b) {
                b_indices.push(cold_b);
            }
            for &bi in &b_indices {
                let b = &buffers[bi];
                let region = [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: 65_536,
                }];
                unsafe {
                    dev.cmd_bind_vertex_buffers(c, 0, &[b.handle], &[0]);
                    dev.cmd_copy_buffer(c, b.handle, scratch.handle, &region);
                }
            }
        })?;
        frames_ms.push(ms);
    }

    // Verify integrity of every buffer (start, middle, end) and every texture (mip 0 + tail).
    let mut verified_ok = true;
    for b in &buffers {
        let probes = [0u64, b.size / 2, b.size - 4096];
        for (pi, &off) in probes.iter().enumerate() {
            let dst_off = pi as u64 * 4096;
            ctx.submit_wait(|c| {
                let r = [vk::BufferCopy {
                    src_offset: off,
                    dst_offset: dst_off,
                    size: 4096,
                }];
                unsafe { dev.cmd_copy_buffer(c, b.handle, staging.handle, &r) };
            })?;
            let words = unsafe {
                std::slice::from_raw_parts(staging_ptr.add((dst_off / 4) as usize), 1024)
            };
            let base_idx = (off / 4) as u32;
            for (k, &w) in words.iter().enumerate() {
                if w != word_pattern(b.seed, 0, base_idx + k as u32) {
                    eprintln!(
                        "buffer {} mismatch at off={off}+{}: got {w:#x}, expected {:#x}",
                        b.seed,
                        k * 4,
                        word_pattern(b.seed, 0, base_idx + k as u32)
                    );
                    verified_ok = false;
                    break;
                }
            }
        }
    }

    for t in &textures {
        // Verify mip 0 (top-left 64x64 + bottom-right 64x64) and last mip (tail).
        let mut checks = vec![
            (0u32, 0i32, 0i32, 64u32, 64u32),
            (
                0u32,
                (TEX_DIM - 64) as i32,
                (TEX_DIM - 64) as i32,
                64u32,
                64u32,
            ),
        ];
        if t.mip_levels > 1 {
            let last = t.mip_levels - 1;
            let lw = mip_extent(TEX_DIM, last);
            checks.push((last, 0, 0, lw, lw));
        }
        for (mip, ox, oy, cw, ch) in checks {
            let region = [vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: ox, y: oy, z: 0 },
                image_extent: vk::Extent3D {
                    width: cw,
                    height: ch,
                    depth: 1,
                },
            }];
            ctx.submit_wait(|c| {
                image_barrier(
                    c,
                    dev,
                    t.handle,
                    t.mip_levels,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        c,
                        t.handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        staging.handle,
                        &region,
                    );
                }
                image_barrier(
                    c,
                    dev,
                    t.handle,
                    t.mip_levels,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            })?;
            let mw = mip_extent(TEX_DIM, mip);
            let words = unsafe { std::slice::from_raw_parts(staging_ptr, (cw * ch) as usize) };
            for y in 0..ch {
                for x in 0..cw {
                    let got = words[(y * cw + x) as usize];
                    let pixel_idx = (oy as u32 + y) * mw + (ox as u32 + x);
                    let exp = word_pattern(t.seed, mip, pixel_idx);
                    if got != exp {
                        eprintln!(
                            "texture {} mip {mip} mismatch at ({},{}): got {got:#x}, expected {exp:#x}",
                            t.seed,
                            ox as u32 + x,
                            oy as u32 + y,
                        );
                        verified_ok = false;
                        break;
                    }
                }
                if !verified_ok {
                    break;
                }
            }
        }
    }

    // Count pool + fence + (staging, scratch, rt, buffers, textures) * 2 (handle + memory).
    let n_res = (3 + buffers.len() + textures.len()) as u64;
    let created_objects = 2 + n_res * 2;
    let mut destroyed_objects = 0u64;

    // Teardown.
    unsafe {
        let _ = dev.device_wait_idle();
        dev.unmap_memory(staging.memory);
        dev.destroy_buffer(staging.handle, None);
        dev.free_memory(staging.memory, None);
        destroyed_objects += 2;
        dev.destroy_buffer(scratch.handle, None);
        dev.free_memory(scratch.memory, None);
        destroyed_objects += 2;
        for b in buffers {
            dev.destroy_buffer(b.handle, None);
            dev.free_memory(b.memory, None);
            destroyed_objects += 2;
        }
        for t in textures {
            dev.destroy_image(t.handle, None);
            dev.free_memory(t.memory, None);
            destroyed_objects += 2;
        }
        dev.destroy_image(rt.handle, None);
        dev.free_memory(rt.memory, None);
        destroyed_objects += 2;
        dev.destroy_fence(fence, None);
        dev.destroy_command_pool(pool, None);
        destroyed_objects += 2;
    }

    Ok(BenchCycleReport {
        device: name.to_string(),
        textures: n_tex,
        buffers: n_buf,
        frames,
        frames_ms,
        verified_ok,
        created_objects,
        destroyed_objects,
    })
}

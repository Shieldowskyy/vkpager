//! Capped real-GPU allocation probe (Vulkan boundary module).
//!
//! Unlike the simulation this touches real device memory, so the total is
//! hard-capped at [`HARD_CAP_MIB`] regardless of arguments: it can never
//! exhaust the VRAM that a desktop shares.

use std::ffi::CStr;

use ash::vk;

/// Upper bound on what the probe will ever allocate.
pub const HARD_CAP_MIB: u64 = 1024;

/// Probe failures that prevent a meaningful result.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// The Vulkan loader could not be loaded.
    #[error("cannot load Vulkan: {0}")]
    Load(String),
    /// A Vulkan call failed.
    #[error("{call} failed: {result:?}")]
    Vk {
        call: &'static str,
        result: vk::Result,
    },
    /// The device lacks something the probe needs.
    #[error("{0}")]
    Unsupported(&'static str),
}

fn check<T>(call: &'static str, r: Result<T, vk::Result>) -> Result<T, GpuError> {
    r.map_err(|result| GpuError::Vk { call, result })
}

/// Probe parameters.
pub struct ProbeArgs {
    pub chunk_mib: u64,
    pub max_mib: u64,
}

struct Chunk {
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
}

/// Allocates device-local chunks up to the cap, binds a buffer to each and
/// fills it on the GPU; returns a JSON report.
pub fn run(args: &ProbeArgs) -> Result<String, GpuError> {
    let max_mib = args.max_mib.min(HARD_CAP_MIB);
    let chunk_bytes = args.chunk_mib.max(1) * 1024 * 1024;
    let wanted = usize::try_from(max_mib * 1024 * 1024 / chunk_bytes).unwrap_or(0);

    // SAFETY: loading the system Vulkan library; no other threads yet.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| GpuError::Load(e.to_string()))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    // SAFETY: `info` and everything it points to outlive the call.
    let instance = check("vkCreateInstance", unsafe {
        entry.create_instance(&info, None)
    })?;
    let result = probe(&instance, chunk_bytes, wanted);
    // SAFETY: all child objects were destroyed by `probe`.
    unsafe { instance.destroy_instance(None) };
    result
}

fn probe(instance: &ash::Instance, chunk_bytes: u64, wanted: usize) -> Result<String, GpuError> {
    // SAFETY: valid instance.
    let devices = check("vkEnumeratePhysicalDevices", unsafe {
        instance.enumerate_physical_devices()
    })?;
    let pd = devices
        .iter()
        .copied()
        .find(|&d| {
            // SAFETY: `d` comes from the enumeration above.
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
    // SAFETY: valid physical device.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let family = families
        .iter()
        .position(|f| {
            f.queue_flags
                .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })
        .ok_or(GpuError::Unsupported("no graphics/compute queue"))?;
    let family = u32::try_from(family).map_err(|_| GpuError::Unsupported("queue family"))?;

    let priorities = [1.0];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);
    // SAFETY: valid create info.
    let device = check("vkCreateDevice", unsafe {
        instance.create_device(pd, &device_info, None)
    })?;
    let result = run_chunks(&device, &mem, family, chunk_bytes, wanted, &name);
    // SAFETY: `run_chunks` destroyed everything created from the device.
    unsafe { device.destroy_device(None) };
    result
}

fn buffer_info(size: u64) -> vk::BufferCreateInfo<'static> {
    vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
}

fn run_chunks(
    device: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    family: u32,
    chunk_bytes: u64,
    wanted: usize,
    name: &str,
) -> Result<String, GpuError> {
    // SAFETY (whole function): handles are created and destroyed here, on one thread.
    let probe_buf = check("vkCreateBuffer", unsafe {
        device.create_buffer(&buffer_info(chunk_bytes), None)
    })?;
    let mask = unsafe { device.get_buffer_memory_requirements(probe_buf) }.memory_type_bits;
    unsafe { device.destroy_buffer(probe_buf, None) };
    let mem_type = (0..mem.memory_type_count)
        .find(|&i| {
            let f = mem.memory_types[i as usize].property_flags;
            mask & (1 << i) != 0
                && f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .ok_or(GpuError::Unsupported("no pure device-local memory type"))?;

    let queue = unsafe { device.get_device_queue(family, 0) };
    let pool = check("vkCreateCommandPool", unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
    })?;
    let cmd = check("vkAllocateCommandBuffers", unsafe {
        device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )
    })?[0];

    let mut chunks: Vec<Chunk> = Vec::new();
    let (mut fill_ok, mut stop) = (0usize, "reached_cap".to_string());
    for _ in 0..wanted {
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(chunk_bytes)
            .memory_type_index(mem_type);
        let memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                stop = format!("{e:?}");
                break;
            }
        };
        let Ok(buffer) = (unsafe { device.create_buffer(&buffer_info(chunk_bytes), None) }) else {
            unsafe { device.free_memory(memory, None) };
            stop = "create_buffer".into();
            break;
        };
        chunks.push(Chunk { memory, buffer });
        if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            stop = "bind_buffer_memory".into();
            break;
        }
        if fill_and_wait(device, queue, cmd, buffer).is_ok() {
            fill_ok += 1;
        }
    }
    let allocated = chunks.len();
    for c in chunks {
        unsafe {
            device.destroy_buffer(c.buffer, None);
            device.free_memory(c.memory, None);
        }
    }
    unsafe { device.destroy_command_pool(pool, None) };
    Ok(format!(
        "{{\"gpu_probe\":true,\"device\":{name:?},\"chunk_mib\":{},\"chunks_requested\":{wanted},\
\"chunks_allocated\":{allocated},\"allocated_mib\":{},\"fill_ok\":{fill_ok},\"stopped\":{stop:?}}}",
        chunk_bytes >> 20,
        (allocated as u64 * chunk_bytes) >> 20,
    ))
}

fn fill_and_wait(
    device: &ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
) -> Result<(), vk::Result> {
    // SAFETY: single-threaded use of the queue and command buffer; the buffer
    // is bound to memory and the queue is idle again before returning.
    unsafe {
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device.cmd_fill_buffer(cmd, buffer, 0, vk::WHOLE_SIZE, 0xABAB_ABAB);
        device.end_command_buffer(cmd)?;
        let cmds = [cmd];
        device.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&cmds)],
            vk::Fence::null(),
        )?;
        device.queue_wait_idle(queue)?;
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
    }
}

/// Name helper kept for symmetry with layer logs.
#[allow(dead_code)]
fn cstr(s: &CStr) -> String {
    s.to_string_lossy().into_owned()
}

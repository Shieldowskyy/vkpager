//! In-game Vulkan WSI swapchain overlay (`--hud` / `VKPAGER_HUD`).
//!
//! Renders a translucent statistics card directly onto presented swapchain
//! images right before `vkQueuePresentKHR` using a single instanced
//! `TRIANGLE_STRIP` draw call and embedded SPIR-V 1.0 shaders (zero external
//! dependencies, fail-open on unsupported swapchains or queues).

pub mod font;
pub mod hotkey;
pub mod layout;
pub mod shader;

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use ash::vk;
use parking_lot::Mutex;

use crate::config::HudMode;
use crate::ffi;
use crate::guard::guard_opt;
use crate::hud::hotkey::{HotkeyPoller, HudHotkey};
use crate::hud::layout::{
    build_hud_quads, BadgeState, HudSnapshot, QuadInstance, MAX_HUD_QUADS, SPARK_SAMPLES,
};
use crate::hud::shader::{HUD_FRAG_SPV, HUD_VERT_SPV, UNIT_QUAD_VERTS};
use crate::memory::{cast_fn, device_data_for};
use crate::registry::{DeviceData, InstanceData};
use crate::sparse::arena::PAGE_SIZE;

const VBO_INST_OFFSET: u64 = 32;
const VBO_TOTAL_BYTES: u64 = VBO_INST_OFFSET + (MAX_HUD_QUADS as u64) * 32;
const FENCE_WAIT_NS: u64 = 50_000_000; // 50 ms bounded wait (fail-open on stall)

/// Downstream `VK_KHR_swapchain` device entry points, always resolved so
/// `vkGetInstanceProcAddr`-dispatched hooks forward cleanly when HUD is off.
#[derive(Clone, Copy, Default)]
pub struct SwapchainNextFns {
    pub create_swapchain: Option<vk::PFN_vkCreateSwapchainKHR>,
    pub destroy_swapchain: Option<vk::PFN_vkDestroySwapchainKHR>,
    pub get_swapchain_images: Option<vk::PFN_vkGetSwapchainImagesKHR>,
    pub queue_present: Option<vk::PFN_vkQueuePresentKHR>,
}

impl SwapchainNextFns {
    /// Resolves optional `VK_KHR_swapchain` functions from `gdpa`.
    pub fn resolve(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Self {
        let get = |name: &std::ffi::CStr| unsafe { gdpa(device, name.as_ptr()) };
        // SAFETY: each name matches its concrete Vulkan function pointer type.
        unsafe {
            Self {
                create_swapchain: cast_fn(get(c"vkCreateSwapchainKHR")),
                destroy_swapchain: cast_fn(get(c"vkDestroySwapchainKHR")),
                get_swapchain_images: cast_fn(get(c"vkGetSwapchainImagesKHR")),
                queue_present: cast_fn(get(c"vkQueuePresentKHR")),
            }
        }
    }
}

struct FrameSlot {
    fence: vk::Fence,
    fence_pending: bool,
    present_sem: vk::Semaphore,
    cmd: vk::CommandBuffer,
    vbo: vk::Buffer,
    vbo_mem: vk::DeviceMemory,
    vbo_ptr: *mut u8,
}

// SAFETY: `vbo_ptr` is accessed exclusively while holding `HudEngine::inner` mutex
// and after `fence` confirms GPU completion of prior work on that slot.
unsafe impl Send for FrameSlot {}

struct SwapchainHud {
    extent: vk::Extent2D,
    is_srgb: bool,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    cmd_pool: Option<(u32, vk::CommandPool)>,
    slots: Vec<FrameSlot>,
    next_slot: usize,
}

struct MetricsTracker {
    last_present: Option<Instant>,
    ema_frame_ms: f32,
    last_rate_t: Instant,
    last_rate_bytes: u64,
    pcie_mbps: f32,
    prev_frame_mig_bytes: u64,
    history_frame_ms: [f32; SPARK_SAMPLES],
    history_mig_kb: [u32; SPARK_SAMPLES],
    history_cursor: usize,
}

impl MetricsTracker {
    fn new(now: Instant) -> Self {
        Self {
            last_present: None,
            ema_frame_ms: 16.6,
            last_rate_t: now,
            last_rate_bytes: 0,
            pcie_mbps: 0.0,
            prev_frame_mig_bytes: 0,
            history_frame_ms: [0.0; SPARK_SAMPLES],
            history_mig_kb: [0; SPARK_SAMPLES],
            history_cursor: 0,
        }
    }

    fn sample_frame(&mut self, now: Instant, migrated_total_bytes: u64) -> (f32, f32, f32) {
        let dt_ms = self
            .last_present
            .map(|prev| (now.saturating_duration_since(prev).as_secs_f64() * 1000.0) as f32)
            .unwrap_or(16.6)
            .clamp(0.1, 500.0);
        self.last_present = Some(now);
        self.ema_frame_ms = if self.ema_frame_ms <= 0.0 {
            dt_ms
        } else {
            self.ema_frame_ms * 0.88 + dt_ms * 0.12
        };
        let fps = (1000.0 / self.ema_frame_ms.max(0.1)).clamp(0.0, 9999.0);

        let rate_dt = now
            .saturating_duration_since(self.last_rate_t)
            .as_secs_f64();
        if rate_dt >= 0.25 {
            let delta_b = migrated_total_bytes.saturating_sub(self.last_rate_bytes);
            let inst_mbps = (delta_b as f64 / (1024.0 * 1024.0) / rate_dt) as f32;
            self.pcie_mbps = if inst_mbps < 0.2 {
                0.0
            } else {
                self.pcie_mbps * 0.35 + inst_mbps * 0.65
            };
            self.last_rate_t = now;
            self.last_rate_bytes = migrated_total_bytes;
        }

        let frame_mig_b = migrated_total_bytes.saturating_sub(self.prev_frame_mig_bytes);
        self.prev_frame_mig_bytes = migrated_total_bytes;
        let cur = self.history_cursor;
        self.history_frame_ms[cur] = dt_ms;
        self.history_mig_kb[cur] = u32::try_from(frame_mig_b >> 10).unwrap_or(u32::MAX);
        self.history_cursor = (cur + 1) % SPARK_SAMPLES;

        (fps, self.ema_frame_ms, self.pcie_mbps)
    }
}

struct HudInner {
    swapchains: HashMap<u64, SwapchainHud>,
    queue_families: HashMap<u64, u32>,
    metrics: MetricsTracker,
    visible: bool,
    hotkey: Option<HotkeyPoller>,
    last_vram_poll: Option<Instant>,
    cached_passthru_vram: (u64, u64),
}

/// Per-device HUD overlay controller.
pub struct HudEngine {
    mode: HudMode,
    alpha: f32,
    physical_device: vk::PhysicalDevice,
    device: vk::Device,
    fp: ash::DeviceFnV1_0,
    get_pd_fmt_props: vk::PFN_vkGetPhysicalDeviceFormatProperties,
    gfx_families: Vec<u32>,
    host_vbo_type: u32,
    reported_vram_bytes: Option<u64>,
    budget_prober: Option<crate::memory::BudgetProber>,
    vram_heaps: Vec<(usize, u64)>,
    phys_vram_bytes: u64,
    inner: Mutex<HudInner>,
}

// SAFETY: Vulkan handles owned by `HudEngine` are synchronized under `inner` mutex.
unsafe impl Send for HudEngine {}
// SAFETY: all mutable state is guarded by `inner` mutex.
unsafe impl Sync for HudEngine {}

fn is_srgb_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SRGB
            | vk::Format::R8G8_SRGB
            | vk::Format::R8G8B8_SRGB
            | vk::Format::B8G8R8_SRGB
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
    )
}

fn find_host_vbo_type(props: &vk::PhysicalDeviceMemoryProperties, type_bits: u32) -> Option<u32> {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut fallback = None;
    for i in 0..props.memory_type_count.min(32) {
        if (type_bits & (1u32 << i)) == 0 {
            continue;
        }
        let flags = props.memory_types[i as usize].property_flags;
        if flags.contains(want) {
            if !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                return Some(i);
            }
            fallback.get_or_insert(i);
        }
    }
    fallback
}

impl HudEngine {
    /// Initializes the HUD overlay controller when `mode` is enabled and the
    /// device exposes a graphics queue family and host-visible vertex memory.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mode: HudMode,
        alpha: f32,
        toggle: Option<&HudHotkey>,
        instance: &InstanceData,
        pd: vk::PhysicalDevice,
        device: vk::Device,
        fp: ash::DeviceFnV1_0,
        swap_fns: &SwapchainNextFns,
        reported_vram_bytes: Option<u64>,
    ) -> Option<Self> {
        if !mode.is_enabled() {
            return None;
        }
        if swap_fns.create_swapchain.is_none()
            || swap_fns.get_swapchain_images.is_none()
            || swap_fns.queue_present.is_none()
        {
            return None;
        }
        // SAFETY: valid instance and physical device.
        let (mem_props, families) = unsafe {
            (
                instance.instance.get_physical_device_memory_properties(pd),
                instance
                    .instance
                    .get_physical_device_queue_family_properties(pd),
            )
        };
        let gfx_families: Vec<u32> = families
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS)
                    .then(|| u32::try_from(i).ok())
                    .flatten()
            })
            .collect();
        if gfx_families.is_empty() {
            return None;
        }
        let host_vbo_type = find_host_vbo_type(&mem_props, u32::MAX)?;
        let get_pd_fmt_props = instance
            .instance
            .fp_v1_0()
            .get_physical_device_format_properties;
        let vram_heaps: Vec<(usize, u64)> = (0..mem_props.memory_heap_count as usize)
            .filter_map(|i| {
                let h = mem_props.memory_heaps[i];
                h.flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    .then_some((i, h.size))
            })
            .collect();
        let phys_vram_bytes: u64 = vram_heaps
            .iter()
            .fold(0u64, |acc, &(_, sz)| acc.saturating_add(sz));
        let budget_prober = crate::memory::create_budget_prober(instance, pd);

        let alpha = alpha.clamp(0.0, 1.0);
        let hotkey = toggle.map(HotkeyPoller::new);
        let toggle_desc = toggle.map_or_else(|| "off".to_owned(), ToString::to_string);
        log::info!("in-game HUD enabled ({mode:?}, alpha={alpha:.2}, toggle={toggle_desc})");
        Some(Self {
            mode,
            alpha,
            physical_device: pd,
            device,
            fp,
            get_pd_fmt_props,
            gfx_families,
            host_vbo_type,
            reported_vram_bytes,
            budget_prober,
            vram_heaps,
            phys_vram_bytes,
            inner: Mutex::new(HudInner {
                swapchains: HashMap::new(),
                queue_families: HashMap::new(),
                metrics: MetricsTracker::new(Instant::now()),
                visible: true,
                hotkey,
                last_vram_poll: None,
                cached_passthru_vram: (0, phys_vram_bytes),
            }),
        })
    }

    /// Records a queue's family index so `vkQueuePresentKHR` can create a matching
    /// graphics command pool.
    pub fn register_queue(&self, queue: vk::Queue, family: u32) {
        self.inner
            .lock()
            .queue_families
            .insert(vk::Handle::as_raw(queue), family);
    }

    fn format_supports_blend(&self, format: vk::Format) -> bool {
        let mut props = vk::FormatProperties::default();
        // SAFETY: valid physical device and output pointer.
        unsafe { (self.get_pd_fmt_props)(self.physical_device, format, &mut props) };
        props.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND,
        )
    }

    unsafe fn attach_swapchain(
        &self,
        swap_fns: &SwapchainNextFns,
        swapchain: vk::SwapchainKHR,
        info: &vk::SwapchainCreateInfoKHR<'_>,
    ) -> Result<(), vk::Result> {
        let Some(get_imgs) = swap_fns.get_swapchain_images else {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        };
        let mut count = 0u32;
        // SAFETY: valid device and freshly created swapchain.
        let r = unsafe { get_imgs(self.device, swapchain, &mut count, ptr::null_mut()) };
        if r != vk::Result::SUCCESS || count == 0 {
            return Err(r);
        }
        let mut images = vec![vk::Image::null(); count as usize];
        // SAFETY: `images` has `count` elements.
        let r = unsafe { get_imgs(self.device, swapchain, &mut count, images.as_mut_ptr()) };
        if r != vk::Result::SUCCESS {
            return Err(r);
        }
        images.truncate(count as usize);

        let sc_hud = unsafe {
            build_swapchain_hud(
                self.device,
                &self.fp,
                info.image_format,
                info.image_extent,
                &images,
            )?
        };
        let prev = self
            .inner
            .lock()
            .swapchains
            .insert(vk::Handle::as_raw(swapchain), sc_hud);
        if let Some(mut old) = prev {
            // SAFETY: replacing stale swapchain entry on handle reuse.
            unsafe { destroy_swapchain_hud(self.device, &self.fp, &mut old) };
        }
        Ok(())
    }

    unsafe fn remove_swapchain(&self, swapchain: vk::SwapchainKHR) {
        let removed = self
            .inner
            .lock()
            .swapchains
            .remove(&vk::Handle::as_raw(swapchain));
        if let Some(mut sc_hud) = removed {
            // SAFETY: waits on slot fences before destroying owned resources.
            unsafe { destroy_swapchain_hud(self.device, &self.fp, &mut sc_hud) };
        }
    }

    /// Destroys any remaining swapchain HUD resources before `vkDestroyDevice`.
    ///
    /// # Safety
    /// Must be called once during `vkDestroyDevice` before forwarding to driver.
    pub unsafe fn shutdown(&self) {
        let all: Vec<SwapchainHud> = self
            .inner
            .lock()
            .swapchains
            .drain()
            .map(|(_, v)| v)
            .collect();
        for mut sc_hud in all {
            // SAFETY: waits on slot fences and destroys HUD Vulkan objects.
            unsafe { destroy_swapchain_hud(self.device, &self.fp, &mut sc_hud) };
        }
    }

    fn snapshot_device_metrics(&self, data: &DeviceData, inner: &mut HudInner) -> HudSnapshot {
        let (badge, vram_used, vram_limit, ram_used, ram_limit, migrated_total) =
            if let Some(sparse) = &data.sparse {
                let badge = if sparse.watchdog.is_tripped() {
                    BadgeState::Watchdog
                } else {
                    BadgeState::Sparse
                };
                let (ts, vram_cap_pages, host_cap_pages, mip_tail_sum) = {
                    let st = sparse.state.lock();
                    let tails: u64 = st.mip_tail_bytes.values().copied().sum();
                    (
                        st.tiering.stats(),
                        st.vram_limit_pages,
                        st.host_limit_pages,
                        tails,
                    )
                };
                let (tier_vram, tier_host, _) = data.tier.as_ref().map_or((0, 0, 0), |t| t.usage());
                let sparse_vram = ts.vram_used.saturating_mul(PAGE_SIZE);
                let sparse_ram = ts.host_used.saturating_mul(PAGE_SIZE);
                let vram_pool_lim = vram_cap_pages.saturating_mul(PAGE_SIZE);
                let ram_lim = host_cap_pages
                    .saturating_mul(PAGE_SIZE)
                    .saturating_add(tier_host);
                let accounted_scratch = if vram_pool_lim >= 256 * 1024 * 1024 {
                    sparse.migrator.vram_scratch_bytes
                } else {
                    0
                };
                // `tier_vram` covers all non-vmem VRAM allocations AND vmem SubBackings /
                // real_backings; `mip_tail_sum`, `accounted_scratch`, and `sparse_vram`
                // cover the remaining disjoint sparse VRAM allocations.
                let layer_vram = sparse_vram
                    .saturating_add(tier_vram)
                    .saturating_add(mip_tail_sum)
                    .saturating_add(accounted_scratch);
                let (total_vram, vram_lim) = if let Some(tier) = &data.tier {
                    if let Some(cap) = tier.explicit_vram_cap_bytes() {
                        (layer_vram.min(cap), cap)
                    } else {
                        let phys = tier.phys_vram_bytes().max(vram_pool_lim);
                        let proc_vram = tier.driver_process_vram_bytes().max(layer_vram);
                        let gpu_used = tier
                            .external_vram_bytes()
                            .saturating_add(proc_vram)
                            .min(phys);
                        (gpu_used, phys)
                    }
                } else {
                    (layer_vram, vram_pool_lim)
                };
                let total_ram = sparse_ram.saturating_add(tier_host);
                let mig_bytes = sparse
                    .migrator
                    .migrated_bytes
                    .load(std::sync::atomic::Ordering::Relaxed);
                (badge, total_vram, vram_lim, total_ram, ram_lim, mig_bytes)
            } else if let Some(tier) = &data.tier {
                let (tv, th, _) = tier.usage();
                let (vram_used, vram_lim) = if let Some(cap) = tier.explicit_vram_cap_bytes() {
                    (tv.min(cap), cap)
                } else {
                    let phys = tier.phys_vram_bytes().max(tier.vram_limit_bytes());
                    let proc_vram = tier.driver_process_vram_bytes().max(tv);
                    let gpu_used = tier
                        .external_vram_bytes()
                        .saturating_add(proc_vram)
                        .min(phys);
                    (gpu_used, phys)
                };
                (
                    BadgeState::Tier,
                    vram_used,
                    vram_lim,
                    th,
                    tier.host_limit_bytes(),
                    0,
                )
            } else {
                let (vram_used, vram_lim) = self.sample_passthrough_vram(inner);
                (BadgeState::Passthrough, vram_used, vram_lim, 0, 0, 0)
            };

        let (fps, frame_ms, pcie_mbps) = inner.metrics.sample_frame(Instant::now(), migrated_total);
        HudSnapshot {
            badge,
            fps,
            frame_ms,
            vram_used_bytes: vram_used,
            vram_limit_bytes: vram_limit,
            ram_used_bytes: ram_used,
            ram_limit_bytes: ram_limit,
            reported_vram_bytes: self.reported_vram_bytes,
            pcie_mbps,
            migrated_total_bytes: migrated_total,
            history_frame_ms: inner.metrics.history_frame_ms,
            history_mig_kb: inner.metrics.history_mig_kb,
            history_cursor: inner.metrics.history_cursor,
        }
    }

    /// Samples live physical GPU VRAM usage via `VK_EXT_memory_budget` (throttled
    /// to 250 ms) when running in HUD-only pass-through mode (`--mode off --hud`).
    fn sample_passthrough_vram(&self, inner: &mut HudInner) -> (u64, u64) {
        let Some(prober) = &self.budget_prober else {
            return (0, self.phys_vram_bytes);
        };
        let now = Instant::now();
        let due = inner.last_vram_poll.map_or(true, |t| {
            now.saturating_duration_since(t) >= std::time::Duration::from_millis(250)
        });
        if due {
            let samples = prober.sample();
            let mut used = 0u64;
            for &(idx, size) in &self.vram_heaps {
                if let Some(&(budget, usage)) = samples.get(idx) {
                    let external = size.saturating_sub(budget);
                    used = used.saturating_add(external.saturating_add(usage).min(size));
                }
            }
            inner.cached_passthru_vram = (used.min(self.phys_vram_bytes), self.phys_vram_bytes);
            inner.last_vram_poll = Some(now);
        }
        inner.cached_passthru_vram
    }

    unsafe fn render_before_present(
        &self,
        data: &DeviceData,
        queue: vk::Queue,
        present_info: &vk::PresentInfoKHR<'_>,
    ) -> Option<vk::Semaphore> {
        if present_info.swapchain_count == 0
            || present_info.p_swapchains.is_null()
            || present_info.p_image_indices.is_null()
        {
            return None;
        }
        let mut guard = self.inner.lock();
        if let Some(hk) = guard.hotkey.as_mut() {
            if hk.poll_toggle(Instant::now()) {
                guard.visible = !guard.visible;
                log::info!(
                    "in-game HUD {}",
                    if guard.visible { "shown" } else { "hidden" }
                );
            }
        }
        if !guard.visible || self.alpha <= 0.0 {
            return None;
        }
        let family = guard
            .queue_families
            .get(&vk::Handle::as_raw(queue))
            .copied()?;
        if !self.gfx_families.contains(&family) {
            return None;
        }

        // Render onto the primary swapchain (index 0).
        let sc_raw = vk::Handle::as_raw(unsafe { *present_info.p_swapchains });
        let img_idx = unsafe { *present_info.p_image_indices } as usize;
        if !guard.swapchains.contains_key(&sc_raw) {
            return None;
        }

        let snap = self.snapshot_device_metrics(data, &mut guard);
        let sc = guard.swapchains.get_mut(&sc_raw)?;
        let &fb = sc.framebuffers.get(img_idx)?;

        if sc.cmd_pool.map(|(f, _)| f) != Some(family) {
            // SAFETY: initializes command pool and ring slots for `family`.
            unsafe {
                init_swapchain_slots(self.device, &self.fp, self.host_vbo_type, family, sc).ok()?;
            }
        }
        if sc.slots.is_empty() {
            return None;
        }

        let quads = build_hud_quads(
            self.mode,
            sc.extent.width,
            sc.extent.height,
            sc.is_srgb,
            self.alpha,
            &snap,
        );
        if quads.is_empty() {
            return None;
        }

        let slot_idx = sc.next_slot % sc.slots.len();
        sc.next_slot = sc.next_slot.wrapping_add(1);
        let render_pass = sc.render_pass;
        let pipeline = sc.pipeline;
        let extent = sc.extent;
        let slot = &mut sc.slots[slot_idx];

        if slot.fence_pending {
            // SAFETY: bounded wait on this slot's previous frame fence; fail-open on timeout.
            let wait_res = unsafe {
                (self.fp.wait_for_fences)(self.device, 1, &slot.fence, vk::TRUE, FENCE_WAIT_NS)
            };
            if wait_res != vk::Result::SUCCESS {
                return None;
            }
            // SAFETY: `slot.fence` just signaled.
            let reset_res = unsafe { (self.fp.reset_fences)(self.device, 1, &slot.fence) };
            if reset_res != vk::Result::SUCCESS {
                return None;
            }
            slot.fence_pending = false;
        }

        let count = quads.len().min(MAX_HUD_QUADS);
        // SAFETY: `slot.vbo_ptr` has `VBO_TOTAL_BYTES` mapped and `slot` is idle.
        unsafe {
            ptr::copy_nonoverlapping(
                quads.as_ptr().cast::<u8>(),
                slot.vbo_ptr.add(VBO_INST_OFFSET as usize),
                count * std::mem::size_of::<QuadInstance>(),
            );
            record_hud_cmd(
                &self.fp,
                slot.cmd,
                render_pass,
                fb,
                pipeline,
                extent,
                slot.vbo,
                count as u32,
            )
            .ok()?;
        }

        let wait_n = present_info.wait_semaphore_count as usize;
        let wait_sems = if wait_n > 0 && !present_info.p_wait_semaphores.is_null() {
            // SAFETY: caller provides `wait_n` valid wait semaphores.
            unsafe { std::slice::from_raw_parts(present_info.p_wait_semaphores, wait_n) }
        } else {
            &[]
        };
        let wait_stages = vec![vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT; wait_sems.len()];
        let cmds = [slot.cmd];
        let sig_sems = [slot.present_sem];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds)
            .signal_semaphores(&sig_sems);

        // Serialize queue access against `SparseEngine`'s `submit_gate` if active.
        let sub_res = if let Some(sparse) = &data.sparse {
            let _gate = sparse.submit_gate.lock();
            // SAFETY: `submit` arrays live for the call and `slot.fence` is unsignaled.
            unsafe { (self.fp.queue_submit)(queue, 1, &submit, slot.fence) }
        } else {
            // SAFETY: `submit` arrays live for the call and `slot.fence` is unsignaled.
            unsafe { (self.fp.queue_submit)(queue, 1, &submit, slot.fence) }
        };
        if sub_res == vk::Result::SUCCESS {
            slot.fence_pending = true;
            Some(slot.present_sem)
        } else {
            None
        }
    }
}

unsafe fn create_hud_render_pass(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    format: vk::Format,
    layout: vk::ImageLayout,
) -> Result<vk::RenderPass, vk::Result> {
    let att = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(layout)
        .final_layout(layout)];
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)];
    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::BOTTOM_OF_PIPE)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::empty()),
    ];
    let rp_info = vk::RenderPassCreateInfo::default()
        .attachments(&att)
        .subpasses(&subpass)
        .dependencies(&deps);
    let mut rp = vk::RenderPass::null();
    let r = unsafe { (fp.create_render_pass)(device, &rp_info, ptr::null(), &mut rp) };
    if r == vk::Result::SUCCESS {
        Ok(rp)
    } else {
        Err(r)
    }
}

unsafe fn create_shader_module(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    words: &[u32],
) -> Result<vk::ShaderModule, vk::Result> {
    let info = vk::ShaderModuleCreateInfo {
        code_size: std::mem::size_of_val(words),
        p_code: words.as_ptr(),
        ..Default::default()
    };
    let mut module = vk::ShaderModule::null();
    let r = unsafe { (fp.create_shader_module)(device, &info, ptr::null(), &mut module) };
    if r == vk::Result::SUCCESS {
        Ok(module)
    } else {
        Err(r)
    }
}

unsafe fn create_hud_pipeline(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    render_pass: vk::RenderPass,
) -> Result<(vk::PipelineLayout, vk::Pipeline), vk::Result> {
    let vert = unsafe { create_shader_module(device, fp, HUD_VERT_SPV)? };
    let frag = match unsafe { create_shader_module(device, fp, HUD_FRAG_SPV) } {
        Ok(f) => f,
        Err(e) => {
            unsafe { (fp.destroy_shader_module)(device, vert, ptr::null()) };
            return Err(e);
        }
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default();
    let mut layout = vk::PipelineLayout::null();
    let lr = unsafe { (fp.create_pipeline_layout)(device, &layout_info, ptr::null(), &mut layout) };
    if lr != vk::Result::SUCCESS {
        unsafe {
            (fp.destroy_shader_module)(device, frag, ptr::null());
            (fp.destroy_shader_module)(device, vert, ptr::null());
        }
        return Err(lr);
    }

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let bindings = [
        vk::VertexInputBindingDescription {
            binding: 0,
            stride: 8,
            input_rate: vk::VertexInputRate::VERTEX,
        },
        vk::VertexInputBindingDescription {
            binding: 1,
            stride: 32,
            input_rate: vk::VertexInputRate::INSTANCE,
        },
    ];
    let attrs = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 1,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 16,
        },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0)];
    let mut pipe = vk::Pipeline::null();
    let pr = unsafe {
        (fp.create_graphics_pipelines)(
            device,
            vk::PipelineCache::null(),
            1,
            gp_info.as_ptr(),
            ptr::null(),
            &mut pipe,
        )
    };
    unsafe {
        (fp.destroy_shader_module)(device, frag, ptr::null());
        (fp.destroy_shader_module)(device, vert, ptr::null());
    }
    if pr != vk::Result::SUCCESS || pipe == vk::Pipeline::null() {
        unsafe { (fp.destroy_pipeline_layout)(device, layout, ptr::null()) };
        return Err(if pr == vk::Result::SUCCESS {
            vk::Result::ERROR_INITIALIZATION_FAILED
        } else {
            pr
        });
    }
    Ok((layout, pipe))
}

unsafe fn create_color_view(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    image: vk::Image,
    format: vk::Format,
) -> Result<vk::ImageView, vk::Result> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let mut view = vk::ImageView::null();
    let r = unsafe { (fp.create_image_view)(device, &info, ptr::null(), &mut view) };
    if r == vk::Result::SUCCESS {
        Ok(view)
    } else {
        Err(r)
    }
}

unsafe fn build_swapchain_hud(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    format: vk::Format,
    extent: vk::Extent2D,
    images: &[vk::Image],
) -> Result<SwapchainHud, vk::Result> {
    let render_pass =
        unsafe { create_hud_render_pass(device, fp, format, vk::ImageLayout::PRESENT_SRC_KHR)? };
    let (pipeline_layout, pipeline) = match unsafe { create_hud_pipeline(device, fp, render_pass) }
    {
        Ok(p) => p,
        Err(e) => {
            unsafe { (fp.destroy_render_pass)(device, render_pass, ptr::null()) };
            return Err(e);
        }
    };

    let mut sc = SwapchainHud {
        extent,
        is_srgb: is_srgb_format(format),
        render_pass,
        pipeline_layout,
        pipeline,
        views: Vec::with_capacity(images.len()),
        framebuffers: Vec::with_capacity(images.len()),
        cmd_pool: None,
        slots: Vec::new(),
        next_slot: 0,
    };

    for &img in images {
        let view = match unsafe { create_color_view(device, fp, img, format) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { destroy_swapchain_hud(device, fp, &mut sc) };
                return Err(e);
            }
        };
        sc.views.push(view);
        let att = [view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&att)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let mut fb = vk::Framebuffer::null();
        let r = unsafe { (fp.create_framebuffer)(device, &fb_info, ptr::null(), &mut fb) };
        if r != vk::Result::SUCCESS {
            unsafe { destroy_swapchain_hud(device, fp, &mut sc) };
            return Err(r);
        }
        sc.framebuffers.push(fb);
    }
    Ok(sc)
}

unsafe fn init_swapchain_slots(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    host_vbo_type: u32,
    queue_family: u32,
    sc: &mut SwapchainHud,
) -> Result<(), vk::Result> {
    let slot_count = (sc.framebuffers.len() + 2).clamp(3, 8);
    unsafe { destroy_slots_and_pool(device, fp, sc) };

    let pool_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(queue_family);
    let mut pool = vk::CommandPool::null();
    let r = unsafe { (fp.create_command_pool)(device, &pool_info, ptr::null(), &mut pool) };
    if r != vk::Result::SUCCESS {
        return Err(r);
    }
    sc.cmd_pool = Some((queue_family, pool));

    let cmd_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(u32::try_from(slot_count).unwrap_or(3));
    let mut cmds = vec![vk::CommandBuffer::null(); slot_count];
    let r = unsafe { (fp.allocate_command_buffers)(device, &cmd_alloc, cmds.as_mut_ptr()) };
    if r != vk::Result::SUCCESS {
        unsafe { destroy_slots_and_pool(device, fp, sc) };
        return Err(r);
    }
    for &cmd in &cmds {
        unsafe { ffi::init_child_dispatch(device, vk::Handle::as_raw(cmd) as usize) };
    }

    for &cmd in &cmds {
        let fence_info = vk::FenceCreateInfo::default();
        let mut fence = vk::Fence::null();
        let fr = unsafe { (fp.create_fence)(device, &fence_info, ptr::null(), &mut fence) };
        if fr != vk::Result::SUCCESS {
            unsafe { destroy_slots_and_pool(device, fp, sc) };
            return Err(fr);
        }

        let sem_info = vk::SemaphoreCreateInfo::default();
        let mut present_sem = vk::Semaphore::null();
        let sr = unsafe { (fp.create_semaphore)(device, &sem_info, ptr::null(), &mut present_sem) };
        if sr != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_fence)(device, fence, ptr::null());
                destroy_slots_and_pool(device, fp, sc);
            }
            return Err(sr);
        }

        let buf_info = vk::BufferCreateInfo::default()
            .size(VBO_TOTAL_BYTES)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut vbo = vk::Buffer::null();
        let br = unsafe { (fp.create_buffer)(device, &buf_info, ptr::null(), &mut vbo) };
        if br != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_semaphore)(device, present_sem, ptr::null());
                (fp.destroy_fence)(device, fence, ptr::null());
                destroy_slots_and_pool(device, fp, sc);
            }
            return Err(br);
        }

        let mut req = vk::MemoryRequirements::default();
        unsafe { (fp.get_buffer_memory_requirements)(device, vbo, &mut req) };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size.max(VBO_TOTAL_BYTES))
            .memory_type_index(host_vbo_type);
        let mut vbo_mem = vk::DeviceMemory::null();
        let mr = unsafe { (fp.allocate_memory)(device, &alloc_info, ptr::null(), &mut vbo_mem) };
        if mr != vk::Result::SUCCESS {
            unsafe {
                (fp.destroy_buffer)(device, vbo, ptr::null());
                (fp.destroy_semaphore)(device, present_sem, ptr::null());
                (fp.destroy_fence)(device, fence, ptr::null());
                destroy_slots_and_pool(device, fp, sc);
            }
            return Err(mr);
        }

        let bind_r = unsafe { (fp.bind_buffer_memory)(device, vbo, vbo_mem, 0) };
        let mut mapped: *mut c_void = ptr::null_mut();
        let map_r = if bind_r == vk::Result::SUCCESS {
            unsafe {
                (fp.map_memory)(
                    device,
                    vbo_mem,
                    0,
                    VBO_TOTAL_BYTES,
                    vk::MemoryMapFlags::empty(),
                    &mut mapped,
                )
            }
        } else {
            bind_r
        };
        if map_r != vk::Result::SUCCESS || mapped.is_null() {
            unsafe {
                (fp.destroy_buffer)(device, vbo, ptr::null());
                (fp.free_memory)(device, vbo_mem, ptr::null());
                (fp.destroy_semaphore)(device, present_sem, ptr::null());
                (fp.destroy_fence)(device, fence, ptr::null());
                destroy_slots_and_pool(device, fp, sc);
            }
            return Err(if map_r == vk::Result::SUCCESS {
                vk::Result::ERROR_MEMORY_MAP_FAILED
            } else {
                map_r
            });
        }

        // Write static unit-quad vertices at offset 0 once.
        unsafe {
            ptr::copy_nonoverlapping(
                UNIT_QUAD_VERTS.as_ptr().cast::<u8>(),
                mapped.cast::<u8>(),
                std::mem::size_of_val(&UNIT_QUAD_VERTS),
            );
        }

        sc.slots.push(FrameSlot {
            fence,
            fence_pending: false,
            present_sem,
            cmd,
            vbo,
            vbo_mem,
            vbo_ptr: mapped.cast::<u8>(),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_hud_cmd(
    fp: &ash::DeviceFnV1_0,
    cmd: vk::CommandBuffer,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    pipeline: vk::Pipeline,
    extent: vk::Extent2D,
    vbo: vk::Buffer,
    instance_count: u32,
) -> Result<(), vk::Result> {
    unsafe {
        let r = (fp.reset_command_buffer)(cmd, vk::CommandBufferResetFlags::empty());
        if r != vk::Result::SUCCESS {
            return Err(r);
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let r = (fp.begin_command_buffer)(cmd, &begin);
        if r != vk::Result::SUCCESS {
            return Err(r);
        }

        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass)
            .framebuffer(framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            });
        (fp.cmd_begin_render_pass)(cmd, &rp_begin, vk::SubpassContents::INLINE);
        (fp.cmd_bind_pipeline)(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        let vp = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        }];
        (fp.cmd_set_viewport)(cmd, 0, 1, vp.as_ptr());
        (fp.cmd_set_scissor)(cmd, 0, 1, sc.as_ptr());
        let bufs = [vbo, vbo];
        let offsets = [0u64, VBO_INST_OFFSET];
        (fp.cmd_bind_vertex_buffers)(cmd, 0, 2, bufs.as_ptr(), offsets.as_ptr());
        (fp.cmd_draw)(cmd, 4, instance_count, 0, 0);
        (fp.cmd_end_render_pass)(cmd);
        let r = (fp.end_command_buffer)(cmd);
        if r == vk::Result::SUCCESS {
            Ok(())
        } else {
            Err(r)
        }
    }
}

unsafe fn destroy_slots_and_pool(
    device: vk::Device,
    fp: &ash::DeviceFnV1_0,
    sc: &mut SwapchainHud,
) {
    let fences: Vec<vk::Fence> = sc
        .slots
        .iter()
        .filter(|s| s.fence_pending)
        .map(|s| s.fence)
        .collect();
    if !fences.is_empty() {
        // SAFETY: waiting on pending slot fences before destroying buffers/semaphores.
        unsafe {
            let _ = (fp.wait_for_fences)(
                device,
                u32::try_from(fences.len()).unwrap_or(0),
                fences.as_ptr(),
                vk::TRUE,
                500_000_000,
            );
        }
    }
    for s in sc.slots.drain(..) {
        unsafe {
            (fp.unmap_memory)(device, s.vbo_mem);
            (fp.destroy_buffer)(device, s.vbo, ptr::null());
            (fp.free_memory)(device, s.vbo_mem, ptr::null());
            (fp.destroy_semaphore)(device, s.present_sem, ptr::null());
            (fp.destroy_fence)(device, s.fence, ptr::null());
        }
    }
    if let Some((_, pool)) = sc.cmd_pool.take() {
        unsafe { (fp.destroy_command_pool)(device, pool, ptr::null()) };
    }
}

unsafe fn destroy_swapchain_hud(device: vk::Device, fp: &ash::DeviceFnV1_0, sc: &mut SwapchainHud) {
    unsafe {
        destroy_slots_and_pool(device, fp, sc);
        for fb in sc.framebuffers.drain(..) {
            (fp.destroy_framebuffer)(device, fb, ptr::null());
        }
        for view in sc.views.drain(..) {
            (fp.destroy_image_view)(device, view, ptr::null());
        }
        if sc.pipeline != vk::Pipeline::null() {
            (fp.destroy_pipeline)(device, sc.pipeline, ptr::null());
            sc.pipeline = vk::Pipeline::null();
        }
        if sc.pipeline_layout != vk::PipelineLayout::null() {
            (fp.destroy_pipeline_layout)(device, sc.pipeline_layout, ptr::null());
            sc.pipeline_layout = vk::PipelineLayout::null();
        }
        if sc.render_pass != vk::RenderPass::null() {
            (fp.destroy_render_pass)(device, sc.render_pass, ptr::null());
            sc.render_pass = vk::RenderPass::null();
        }
    }
}

// ---- Vulkan WSI hook entry points -------------------------------------------

/// Device proc-addr lookup for HUD swapchain hooks.
pub fn device_hook(name: &[u8], data: &DeviceData) -> vk::PFN_vkVoidFunction {
    data.hud.as_ref()?;
    match name {
        b"vkCreateSwapchainKHR" if data.swapchain_next.create_swapchain.is_some() => {
            void_fn!(create_swapchain)
        }
        b"vkDestroySwapchainKHR" if data.swapchain_next.destroy_swapchain.is_some() => {
            void_fn!(destroy_swapchain)
        }
        b"vkQueuePresentKHR" if data.swapchain_next.queue_present.is_some() => {
            void_fn!(queue_present)
        }
        _ => None,
    }
}

/// Instance proc-addr lookup for HUD swapchain hooks (forwards safely when `data.hud` is `None`).
pub fn instance_device_hook(name: &[u8]) -> vk::PFN_vkVoidFunction {
    if !crate::config::get().hud.is_enabled() {
        return None;
    }
    match name {
        b"vkCreateSwapchainKHR" => void_fn!(create_swapchain),
        b"vkDestroySwapchainKHR" => void_fn!(destroy_swapchain),
        b"vkQueuePresentKHR" => void_fn!(queue_present),
        _ => None,
    }
}

/// Hook for `vkCreateSwapchainKHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn create_swapchain(
    device: vk::Device,
    info: *const vk::SwapchainCreateInfoKHR<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::SwapchainKHR,
) -> vk::Result {
    let Some(data) = device_data_for(device) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(next) = data.swapchain_next.create_swapchain else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let Some(hud) = data.hud.as_ref() else {
        return unsafe { next(device, info, alloc, out) };
    };
    if info.is_null() || out.is_null() {
        return unsafe { next(device, info, alloc, out) };
    };
    // SAFETY: `info` is valid for the call.
    let orig = unsafe { &*info };
    let is_shared_present = matches!(
        orig.present_mode,
        vk::PresentModeKHR::SHARED_DEMAND_REFRESH | vk::PresentModeKHR::SHARED_CONTINUOUS_REFRESH
    );
    let eligible = !is_shared_present
        && orig.image_extent.width >= 160
        && orig.image_extent.height >= 80
        && orig.image_array_layers >= 1
        && hud.format_supports_blend(orig.image_format);
    if !eligible {
        return unsafe { next(device, info, alloc, out) };
    }

    let mut patched = *orig;
    patched.image_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    let res = unsafe { next(device, &patched, alloc, out) };
    if res != vk::Result::SUCCESS {
        // Fail open: surface may forbid COLOR_ATTACHMENT; retry unmodified without HUD.
        return unsafe { next(device, info, alloc, out) };
    }
    let sc = unsafe { *out };
    let _ = guard_opt(|| unsafe { hud.attach_swapchain(&data.swapchain_next, sc, &patched) });
    res
}

/// Hook for `vkDestroySwapchainKHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    let Some(data) = device_data_for(device) else {
        return;
    };
    if let Some(hud) = data.hud.as_ref() {
        if swapchain != vk::SwapchainKHR::null() {
            let _ = guard_opt(|| unsafe { hud.remove_swapchain(swapchain) });
        }
    }
    if let Some(next) = data.swapchain_next.destroy_swapchain {
        unsafe { next(device, swapchain, alloc) };
    }
}

/// Hook for `vkQueuePresentKHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_present(
    queue: vk::Queue,
    present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let Some(data) = device_data_for(queue) else {
        return vk::Result::ERROR_UNKNOWN;
    };
    let Some(next) = data.swapchain_next.queue_present else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let Some(hud) = data.hud.as_ref() else {
        return unsafe { next(queue, present_info) };
    };
    if present_info.is_null() {
        return unsafe { next(queue, present_info) };
    }

    // SAFETY: `present_info` is valid for the call.
    let orig = unsafe { &*present_info };
    let hud_sem = guard_opt(|| unsafe { hud.render_before_present(&data, queue, orig) }).flatten();
    if let Some(sem) = hud_sem {
        let sems = [sem];
        let mut patched = *orig;
        patched.wait_semaphore_count = 1;
        patched.p_wait_semaphores = sems.as_ptr();
        if let Some(sparse) = &data.sparse {
            let _gate = sparse.submit_gate.lock();
            unsafe { next(queue, &patched) }
        } else {
            unsafe { next(queue, &patched) }
        }
    } else if let Some(sparse) = &data.sparse {
        let _gate = sparse.submit_gate.lock();
        unsafe { next(queue, present_info) }
    } else {
        unsafe { next(queue, present_info) }
    }
}

//! Tracking hooks (Vulkan boundary): forward every call unchanged, then feed
//! what it did to the [`Tracker`]. Nothing here alters application behavior.
//!
//! Known gaps (usage not observed): acceleration structures, transform
//! feedback, conditional rendering, query-result copies, push descriptors
//! with templates, `vkCmdDraw*IndirectCount` KHR/AMD aliases, and any
//! extension not listed in [`table!`]. Memory touched only through those is
//! reported as unused, so no policy may evict based on this signal alone.

use std::ffi::{c_void, CStr};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle};
use parking_lot::Mutex;
use vkpager_core::{ResourceClass, TraceEvent};

use crate::guard::{guard, guard_opt};
use crate::memory::{cast_fn, device_data_for};
use crate::registry::DeviceData;
use crate::tier::{Pool, Tier};
use crate::tracker::{ImageViewRange, LayoutTransition, Ref, SubmitAccess, TemplateEntry, Tracker};

/// Submits between two debug-level statistics lines.
const STATS_EVERY: u64 = 256;
/// Window (in submits) that defines the "warm" set in statistics.
const WARM_WINDOW: u64 = 8;

macro_rules! table {
    ($($v:ident => $name:literal => $hook:path),* $(,)?) => {
        #[derive(Clone, Copy)]
        #[allow(clippy::enum_variant_names)]
        enum Fn { $($v),* }
        const NAMES: &[&str] = &[$($name),*];

        fn hook_for(index: usize) -> vk::PFN_vkVoidFunction {
            $( if index == Fn::$v as usize { return void_fn!($hook); } )*
            None
        }
    };
}

/// Next-layer entry points for every hooked name, by table index.
pub struct NextTable {
    ptrs: Vec<vk::PFN_vkVoidFunction>,
}

impl NextTable {
    /// Resolves every hooked function through the device link.
    pub fn resolve(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Self {
        let ptrs = NAMES
            .iter()
            .map(|n| {
                let c = std::ffi::CString::new(*n).ok()?;
                // SAFETY: valid device and NUL-terminated name.
                unsafe { gdpa(device, c.as_ptr()) }
            })
            .collect();
        Self { ptrs }
    }

    unsafe fn get<T: Copy>(&self, f: Fn) -> Option<T> {
        // SAFETY: forwarded from the caller: `T` matches the function's name.
        unsafe { cast_fn(*self.ptrs.get(f as usize)?) }
    }
}

/// Per-device tracking state.
pub struct Track {
    /// The resource graph.
    pub tracker: Tracker,
    trace: Mutex<Option<BufWriter<File>>>,
    calls: AtomicU64,
    track_ns: AtomicU64,
}

impl Track {
    /// Creates tracking state; `trace_path` enables the access trace file.
    pub fn new(trace_path: Option<&str>) -> Self {
        let trace = trace_path.and_then(|p| match File::create(p) {
            Ok(f) => Some(BufWriter::new(f)),
            Err(e) => {
                log::warn!("cannot create trace file {p}: {e}");
                None
            }
        });
        Self {
            tracker: Tracker::default(),
            trace: Mutex::new(trace),
            calls: AtomicU64::new(0),
            track_ns: AtomicU64::new(0),
        }
    }

    fn add_time(&self, d: Duration) {
        let ns = u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
        self.track_ns.fetch_add(ns, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    fn write(&self, event: &TraceEvent) {
        if let Some(w) = self.trace.lock().as_mut() {
            let _ = writeln!(w, "{}", event.to_line());
        }
    }

    /// Records an allocation.
    pub fn on_allocate(&self, memory: u64, size: u64, pinned: bool) {
        self.tracker.on_allocate(memory, size, pinned);
    }

    /// Records a free (and a trace event if the allocation was ever used).
    pub fn on_free(&self, memory: u64) {
        if self.tracker.was_announced(memory) {
            self.write(&TraceEvent::Free { handle: memory });
        }
        self.tracker.on_free(memory);
    }

    fn on_submit(&self, cmds: &[u64], tier: Option<&Tier>) {
        let access = self.tracker.submit(cmds);
        self.record_submit_trace(&access, tier);
    }

    fn record_submit_trace(&self, access: &SubmitAccess, tier: Option<&Tier>) {
        if self.trace.lock().is_some() {
            for m in access.memories.iter().filter(|m| m.first_seen) {
                self.write(&TraceEvent::Alloc {
                    handle: m.handle,
                    size: m.size,
                    class: m.class,
                });
            }
            self.write(&TraceEvent::Submit {
                serial: access.serial,
                handles: access.memories.iter().map(|m| m.handle).collect(),
            });
        }
        if access.serial % STATS_EVERY == 0 {
            if let Some(t) = tier {
                log::debug!("{}", self.summary(t));
            }
        }
    }

    /// Flushes the trace file.
    pub fn flush(&self) {
        if let Some(w) = self.trace.lock().as_mut() {
            let _ = w.flush();
        }
    }

    /// One-line statistics: hot/warm set, residency per class, tracking cost.
    pub fn summary(&self, tier: &Tier) -> String {
        const MIB: f64 = 1_048_576.0;
        let serial = self.tracker.submits();
        let (mut hot, mut warm) = (0u64, 0u64);
        let mut by_class: [(u64, u64); 5] = [(0, 0); 5];
        for m in self.tracker.snapshot() {
            if m.last_serial == serial && serial > 0 {
                hot += m.size;
            }
            if m.last_serial > 0 && m.last_serial + WARM_WINDOW > serial {
                warm += m.size;
            }
            let slot = &mut by_class[class_index(m.class)];
            match tier.pool_of(m.handle) {
                Some(Pool::Host) => slot.1 += m.size,
                _ => slot.0 += m.size,
            }
        }
        let calls = self.calls.load(Ordering::Relaxed);
        let ns = self.track_ns.load(Ordering::Relaxed);
        let per_submit_us = if serial > 0 {
            ns as f64 / serial as f64 / 1000.0
        } else {
            0.0
        };
        let per_call_ns = if calls > 0 {
            ns as f64 / calls as f64
        } else {
            0.0
        };
        let classes = ["staging", "texture", "geometry", "target", "pinned"]
            .iter()
            .zip(by_class)
            .map(|(n, (v, h))| format!("{n} {:.1}/{:.1}", v as f64 / MIB, h as f64 / MIB))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "submit {serial}: hot {:.1} MiB, warm({WARM_WINDOW}) {:.1} MiB; residency vram/host MiB: {classes}; \
tracking {calls} calls, {per_call_ns:.0} ns/call, {per_submit_us:.1} us/submit",
            hot as f64 / MIB,
            warm as f64 / MIB,
        )
    }
}

fn class_index(c: Option<ResourceClass>) -> usize {
    match c {
        Some(ResourceClass::Staging) => 0,
        Some(ResourceClass::Texture) | None => 1,
        Some(ResourceClass::GeometryBuffer) => 2,
        Some(ResourceClass::RenderTarget) => 3,
        Some(ResourceClass::Pinned) => 4,
    }
}

/// Returns our hook for `name` if tracking is on and the next layer has it.
pub fn device_hook(name: &[u8], data: &DeviceData) -> vk::PFN_vkVoidFunction {
    data.track.as_ref()?;
    let index = NAMES.iter().position(|n| n.as_bytes() == name)?;
    data.track_next.ptrs.get(index).copied().flatten()?;
    hook_for(index)
}

/// Returns our hook for `name` when resolved through `vkGetInstanceProcAddr`.
/// Every hook looks up `d.track_next` first and forwards unchanged when
/// tracking is inactive on a given device (e.g. UMA pass-through).
pub fn instance_device_hook(name: &[u8]) -> vk::PFN_vkVoidFunction {
    let index = NAMES.iter().position(|n| n.as_bytes() == name)?;
    hook_for(index)
}

// ---- small helpers -----------------------------------------------------------

unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the application guarantees `n` valid elements at `p`.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

fn nonnull<H: Handle>(h: H, make: fn(u64) -> Ref) -> Option<Ref> {
    let raw = h.as_raw();
    (raw != 0).then(|| make(raw))
}

unsafe fn chain_has(mut p: *const c_void, wanted: &[vk::StructureType]) -> bool {
    while !p.is_null() {
        let base = p.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: nodes of a valid pNext chain start with sType/pNext.
        let (s, next) = unsafe { ((*base).s_type, (*base).p_next) };
        if wanted.contains(&s) {
            return true;
        }
        p = next.cast();
    }
    false
}

enum Kind {
    Image,
    Texel,
    Buffer,
    None,
}

fn kind_of(t: vk::DescriptorType) -> Kind {
    match t {
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        | vk::DescriptorType::SAMPLED_IMAGE
        | vk::DescriptorType::STORAGE_IMAGE
        | vk::DescriptorType::INPUT_ATTACHMENT => Kind::Image,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
            Kind::Texel
        }
        vk::DescriptorType::UNIFORM_BUFFER
        | vk::DescriptorType::STORAGE_BUFFER
        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => Kind::Buffer,
        _ => Kind::None,
    }
}

/// Targets written by one `VkWriteDescriptorSet`, one per array element.
unsafe fn write_targets(w: &vk::WriteDescriptorSet<'_>) -> Vec<Option<Ref>> {
    let n = w.descriptor_count;
    // SAFETY: the pointer matching the descriptor type has `n` valid elements.
    unsafe {
        match kind_of(w.descriptor_type) {
            Kind::Image => slice(w.p_image_info, n)
                .iter()
                .map(|i| nonnull(i.image_view, Ref::ImageView))
                .collect(),
            Kind::Texel => slice(w.p_texel_buffer_view, n)
                .iter()
                .map(|v| nonnull(*v, Ref::BufferView))
                .collect(),
            Kind::Buffer => slice(w.p_buffer_info, n)
                .iter()
                .map(|b| nonnull(b.buffer, Ref::Buffer))
                .collect(),
            Kind::None => Vec::new(),
        }
    }
}

// ---- hook definitions ----------------------------------------------------------

macro_rules! hook {
    ($fname:ident, $variant:ident, $pfn:ty,
     ($h:ident: $ht:ty $(, $a:ident: $t:ty)* $(,)?) -> $ret:ty, $dflt:expr,
     |$d:ident, $tr:ident, $res:ident| $body:block) => {
        /// Tracking hook; forwards unchanged, then records.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        #[allow(unused_variables)]
        pub unsafe extern "system" fn $fname($h: $ht $(, $a: $t)*) -> $ret {
            let Some($d) = device_data_for($h) else { return $dflt };
            // SAFETY: the pointer was resolved by name for exactly this hook.
            let Some(next) = (unsafe { $d.track_next.get::<$pfn>(Fn::$variant) }) else {
                return $dflt;
            };
            // SAFETY: forwarding the application's arguments unchanged.
            let $res = unsafe { next($h $(, $a)*) };
            let Some($tr) = $d.track.as_ref() else { return $res };
            let start = Instant::now();
            guard((), || $body);
            $tr.add_time(start.elapsed());
            $res
        }
    };
    ($fname:ident, $variant:ident, $pfn:ty,
     ($h:ident: $ht:ty $(, $a:ident: $t:ty)* $(,)?),
     |$d:ident, $tr:ident| $body:block) => {
        /// Tracking hook; forwards unchanged, then records.
        ///
        /// # Safety
        /// Called by the loader with valid Vulkan arguments.
        #[allow(unused_variables)]
        pub unsafe extern "system" fn $fname($h: $ht $(, $a: $t)*) {
            let Some($d) = device_data_for($h) else { return };
            // SAFETY: the pointer was resolved by name for exactly this hook.
            let Some(next) = (unsafe { $d.track_next.get::<$pfn>(Fn::$variant) }) else {
                return;
            };
            // SAFETY: forwarding the application's arguments unchanged.
            unsafe { next($h $(, $a)*) };
            let Some($tr) = $d.track.as_ref() else { return };
            let start = Instant::now();
            guard((), || $body);
            $tr.add_time(start.elapsed());
        }
    };
}

const ERR: vk::Result = vk::Result::ERROR_UNKNOWN;
const OK: vk::Result = vk::Result::SUCCESS;

type Alloc<'a> = *const vk::AllocationCallbacks<'a>;

// Buffers.
/// Hook for `vkCreateBuffer` (creates eligible buffers as sparse when active).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn create_buffer(
    device: vk::Device,
    info: *const vk::BufferCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Buffer,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe { d.track_next.get::<vk::PFN_vkCreateBuffer>(Fn::CreateBuffer) })
    else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, info, alloc, out) };
    };
    let sparse_res = d.sparse.as_ref().and_then(|s| {
        guard_opt(|| unsafe { s.create_buffer(device, &d.fp, info, alloc, out) }).flatten()
    });
    let res = sparse_res.unwrap_or_else(|| unsafe { next(device, info, alloc, out) });
    let start = Instant::now();
    guard((), || {
        if res == OK {
            unsafe {
                let raw_buf = (*out).as_raw();
                let usage = (*info).usage;
                if sparse_res.is_none() {
                    if let Some(s) = d.sparse.as_ref() {
                        s.note_non_sparse_buffer(raw_buf, usage);
                    }
                }
                let pinned = chain_has(
                    (*info).p_next,
                    &[vk::StructureType::EXTERNAL_MEMORY_BUFFER_CREATE_INFO],
                );
                t.tracker.create_buffer(raw_buf, usage.as_raw(), pinned);
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

/// Hook for `vkDestroyBuffer` (waits/cleans sparse resources before driver destroy).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    alloc: Alloc<'_>,
) {
    let Some(d) = device_data_for(device) else {
        return;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkDestroyBuffer>(Fn::DestroyBuffer)
    }) else {
        return;
    };
    let Some(t) = d.track.as_ref() else {
        unsafe { next(device, buffer, alloc) };
        return;
    };
    if let Some(s) = d.sparse.as_ref() {
        guard((), || s.on_destroy_resource(true, buffer.as_raw()));
    }
    unsafe { next(device, buffer, alloc) };
    if let (Some(s), Some(tier)) = (d.sparse.as_ref(), d.tier.as_ref()) {
        guard((), || {
            s.free_sub_backing(device, &d.fp, tier, true, buffer.as_raw());
        });
    }
    let start = Instant::now();
    guard((), || t.tracker.destroy_buffer(buffer.as_raw()));
    t.add_time(start.elapsed());
}

/// Steers hardware VRAM residency via `VK_EXT_pageable_device_local_memory` /
/// `VK_EXT_memory_priority` whenever a real `VkDeviceMemory` gains a stronger
/// resource class.
fn apply_memory_priority(
    device: vk::Device,
    d: &DeviceData,
    memory: vk::DeviceMemory,
    class: vkpager_core::ResourceClass,
) {
    let raw = memory.as_raw();
    if raw == 0 || crate::sparse::resource::is_vmem(raw) {
        return;
    }
    if let Some(set_prio) = d.next.set_device_memory_priority {
        let prio = crate::tracker::Tracker::memory_priority_for_class(class);
        // SAFETY: `device` and `memory` are valid real Vulkan handles and
        // `set_prio` was resolved from the next layer on this device.
        unsafe { set_prio(device, memory, prio) };
    }
}

/// Applies dynamic `VK_EXT_memory_priority` demotions/promotions for cold vs.
/// re-used `Texture` heaps reported by [`Tracker::submit`].
fn apply_submit_priority_updates(device: vk::Device, d: &DeviceData, updates: &[(u64, bool)]) {
    if updates.is_empty() {
        return;
    }
    let Some(set_prio) = d.next.set_device_memory_priority else {
        return;
    };
    let hot_tex_prio =
        crate::tracker::Tracker::memory_priority_for_class(vkpager_core::ResourceClass::Texture);
    for &(raw, is_hot) in updates {
        if raw == 0 || crate::sparse::resource::is_vmem(raw) {
            continue;
        }
        let prio = if is_hot { hot_tex_prio } else { 0.0 };
        // SAFETY: `device` and `raw` are valid real Vulkan handles and `set_prio`
        // was resolved from the next layer on this device.
        unsafe { set_prio(device, vk::DeviceMemory::from_raw(raw), prio) };
    }
}

/// Hook for `vkBindBufferMemory` (handles sparse buffers and virtual handles).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_buffer_memory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindBufferMemory>(Fn::BindBufferMemory)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, buffer, memory, offset) };
    };
    let sparse_res = match (&d.sparse, &d.tier) {
        (Some(s), Some(tier)) => {
            guard_opt(|| s.bind_buffer(device, &d.fp, tier, buffer, memory, offset)).flatten()
        }
        _ => None,
    };
    let res = sparse_res.unwrap_or_else(|| unsafe { next(device, buffer, memory, offset) });
    let start = Instant::now();
    guard((), || {
        if res == OK {
            if let Some(class) = t.tracker.bind_buffer(buffer.as_raw(), memory.as_raw()) {
                apply_memory_priority(device, &d, memory, class);
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

hook!(get_buffer_device_address, GetBufferDeviceAddress, vk::PFN_vkGetBufferDeviceAddress,
    (device: vk::Device, info: *const vk::BufferDeviceAddressInfo<'_>) -> vk::DeviceAddress, 0,
    |d, t, res| { unsafe { t.tracker.pin_buffer((*info).buffer.as_raw()); } });

unsafe fn bind_buffers2(
    d: &DeviceData,
    device: vk::Device,
    next: vk::PFN_vkBindBufferMemory2,
    t: &Track,
    count: u32,
    infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    let entries = unsafe { slice(infos, count) };
    let has_special = d.sparse.as_ref().is_some_and(|s| {
        entries.iter().any(|i| {
            s.is_sparse_buffer(i.buffer.as_raw())
                || crate::sparse::resource::is_vmem(i.memory.as_raw())
        })
    });
    let res = if has_special {
        let mut status = OK;
        if let (Some(s), Some(tier)) = (&d.sparse, &d.tier) {
            if entries.len() > 1 {
                let mut batch_ranges = Vec::with_capacity(entries.len());
                for i in entries {
                    let vmem_raw = i.memory.as_raw();
                    if crate::sparse::resource::is_vmem(vmem_raw)
                        && !s.is_sparse_buffer(i.buffer.as_raw())
                    {
                        let mut req = vk::MemoryRequirements::default();
                        // SAFETY: `device` and `i.buffer` are valid.
                        unsafe {
                            (d.fp.get_buffer_memory_requirements)(device, i.buffer, &mut req)
                        };
                        batch_ranges.push((vmem_raw, i.memory_offset, req.size, false));
                    }
                }
                s.precheck_batch_aliasing(&batch_ranges);
            }
            for i in entries {
                let r = if let Some(sr) = s.try_bind_sparse_buffer(i.buffer, i.memory) {
                    sr
                } else if crate::sparse::resource::is_vmem(i.memory.as_raw()) {
                    match s.materialize_for_buffer(
                        device,
                        &d.fp,
                        tier,
                        i.buffer,
                        i.memory,
                        i.memory_offset,
                    ) {
                        Ok((real, real_offset)) => {
                            let mut patched = *i;
                            patched.memory = real;
                            patched.memory_offset = real_offset;
                            // SAFETY: preserve `i.p_next` while replacing virtual handle.
                            unsafe { next(device, 1, &patched) }
                        }
                        Err(e) => e,
                    }
                } else {
                    unsafe { next(device, 1, i) }
                };
                if r != OK {
                    status = r;
                    break;
                }
            }
        }
        status
    } else {
        unsafe { next(device, count, infos) }
    };
    let start = Instant::now();
    guard((), || {
        if res == OK {
            for i in entries {
                if let Some(class) = t.tracker.bind_buffer(i.buffer.as_raw(), i.memory.as_raw()) {
                    apply_memory_priority(device, d, i.memory, class);
                }
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

/// Hook for `vkBindBufferMemory2`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_buffer_memory2(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindBufferMemory2>(Fn::BindBufferMemory2)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, count, infos) };
    };
    unsafe { bind_buffers2(&d, device, next, t, count, infos) }
}

/// Hook for `vkBindBufferMemory2KHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_buffer_memory2_khr(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindBufferMemory2>(Fn::BindBufferMemory2KHR)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, count, infos) };
    };
    unsafe { bind_buffers2(&d, device, next, t, count, infos) }
}

hook!(get_buffer_device_address_khr, GetBufferDeviceAddressKHR, vk::PFN_vkGetBufferDeviceAddress,
    (device: vk::Device, info: *const vk::BufferDeviceAddressInfo<'_>) -> vk::DeviceAddress, 0,
    |d, t, res| { unsafe { t.tracker.pin_buffer((*info).buffer.as_raw()); } });

// Images.
/// Hook for `vkCreateImage` (creates eligible 2D optimal images as sparse when active).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Image,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe { d.track_next.get::<vk::PFN_vkCreateImage>(Fn::CreateImage) }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, info, alloc, out) };
    };
    let sparse_res = d.sparse.as_ref().and_then(|s| {
        guard_opt(|| unsafe { s.create_image(device, &d.fp, info, alloc, out) }).flatten()
    });
    let res = sparse_res.unwrap_or_else(|| unsafe { next(device, info, alloc, out) });
    let start = Instant::now();
    guard((), || {
        if res == OK {
            unsafe {
                let pinned = chain_has(
                    (*info).p_next,
                    &[vk::StructureType::EXTERNAL_MEMORY_IMAGE_CREATE_INFO],
                ) || (*info).tiling == vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT;
                let raw_img = (*out).as_raw();
                let usage = (*info).usage;
                t.tracker.create_image(raw_img, usage.as_raw(), pinned);
                if let Some(s) = d.sparse.as_ref() {
                    if !s.is_sparse_image(raw_img) {
                        s.note_non_sparse_image(raw_img, usage);
                        if (*info).flags.contains(vk::ImageCreateFlags::ALIAS) {
                            s.note_aliasing_image(raw_img);
                        }
                    }
                }
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

/// Hook for `vkDestroyImage` (waits/cleans sparse resources before driver destroy).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn destroy_image(
    device: vk::Device,
    image: vk::Image,
    alloc: Alloc<'_>,
) {
    let Some(d) = device_data_for(device) else {
        return;
    };
    let Some(next) = (unsafe { d.track_next.get::<vk::PFN_vkDestroyImage>(Fn::DestroyImage) })
    else {
        return;
    };
    let Some(t) = d.track.as_ref() else {
        unsafe { next(device, image, alloc) };
        return;
    };
    if let Some(s) = d.sparse.as_ref() {
        guard((), || s.on_destroy_resource(false, image.as_raw()));
    }
    unsafe { next(device, image, alloc) };
    if let (Some(s), Some(tier)) = (d.sparse.as_ref(), d.tier.as_ref()) {
        guard((), || {
            s.free_sub_backing(device, &d.fp, tier, false, image.as_raw());
        });
    }
    let start = Instant::now();
    guard((), || t.tracker.destroy_image(image.as_raw()));
    t.add_time(start.elapsed());
}

/// Hook for `vkBindImageMemory` (handles sparse images and virtual handles).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindImageMemory>(Fn::BindImageMemory)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, image, memory, offset) };
    };
    let sparse_res = match (&d.sparse, &d.tier) {
        (Some(s), Some(tier)) => {
            guard_opt(|| s.bind_image(device, &d.fp, tier, image, memory, offset)).flatten()
        }
        _ => None,
    };
    let res = sparse_res.unwrap_or_else(|| unsafe { next(device, image, memory, offset) });
    let start = Instant::now();
    guard((), || {
        if res == OK {
            if let Some(class) = t.tracker.bind_image(image.as_raw(), memory.as_raw()) {
                apply_memory_priority(device, &d, memory, class);
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

unsafe fn bind_images2(
    d: &DeviceData,
    device: vk::Device,
    next: vk::PFN_vkBindImageMemory2,
    t: &Track,
    count: u32,
    infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    let entries = unsafe { slice(infos, count) };
    let has_special = d.sparse.as_ref().is_some_and(|s| {
        entries.iter().any(|i| {
            s.is_sparse_image(i.image.as_raw())
                || crate::sparse::resource::is_vmem(i.memory.as_raw())
        })
    });
    let res = if has_special {
        let mut status = OK;
        if let (Some(s), Some(tier)) = (&d.sparse, &d.tier) {
            if entries.len() > 1 {
                let mut batch_ranges = Vec::with_capacity(entries.len());
                for i in entries {
                    let vmem_raw = i.memory.as_raw();
                    let img_raw = i.image.as_raw();
                    if vmem_raw != 0
                        && crate::sparse::resource::is_vmem(vmem_raw)
                        && !s.is_sparse_image(img_raw)
                    {
                        let mut req = vk::MemoryRequirements::default();
                        // SAFETY: `device` and `i.image` are valid.
                        unsafe { (d.fp.get_image_memory_requirements)(device, i.image, &mut req) };
                        let explicit_alias = s.state.lock().aliasing_images.contains(&img_raw);
                        batch_ranges.push((vmem_raw, i.memory_offset, req.size, explicit_alias));
                    }
                }
                s.precheck_batch_aliasing(&batch_ranges);
            }
            for i in entries {
                let r = if i.memory.as_raw() != 0 {
                    if let Some(sr) = s.try_bind_sparse_image(i.image, i.memory) {
                        sr
                    } else if crate::sparse::resource::is_vmem(i.memory.as_raw()) {
                        match s.materialize_for_image(
                            device,
                            &d.fp,
                            tier,
                            i.image,
                            i.memory,
                            i.memory_offset,
                        ) {
                            Ok((real, real_offset)) => {
                                let mut patched = *i;
                                patched.memory = real;
                                patched.memory_offset = real_offset;
                                // SAFETY: preserve `i.p_next` while replacing virtual handle.
                                unsafe { next(device, 1, &patched) }
                            }
                            Err(e) => e,
                        }
                    } else {
                        unsafe { next(device, 1, i) }
                    }
                } else {
                    unsafe { next(device, 1, i) }
                };
                if r != OK {
                    status = r;
                    break;
                }
            }
        }
        status
    } else {
        unsafe { next(device, count, infos) }
    };
    let start = Instant::now();
    guard((), || {
        if res == OK {
            for i in entries {
                if i.memory.as_raw() != 0 {
                    if let Some(class) = t.tracker.bind_image(i.image.as_raw(), i.memory.as_raw()) {
                        apply_memory_priority(device, d, i.memory, class);
                    }
                }
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

/// Hook for `vkBindImageMemory2`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_image_memory2(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindImageMemory2>(Fn::BindImageMemory2)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, count, infos) };
    };
    unsafe { bind_images2(&d, device, next, t, count, infos) }
}

/// Hook for `vkBindImageMemory2KHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn bind_image_memory2_khr(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    let Some(d) = device_data_for(device) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkBindImageMemory2>(Fn::BindImageMemory2KHR)
    }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(device, count, infos) };
    };
    unsafe { bind_images2(&d, device, next, t, count, infos) }
}

// Views, framebuffers, and render passes.
hook!(create_image_view, CreateImageView, vk::PFN_vkCreateImageView,
    (device: vk::Device, info: *const vk::ImageViewCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::ImageView) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let view = (*out).as_raw();
        let img = (*info).image.as_raw();
        let sr = (*info).subresource_range;
        t.tracker.create_view(view, Ref::Image(img));
        t.tracker.create_image_view_range(
            view,
            ImageViewRange {
                image: img,
                base_mip: sr.base_mip_level,
                level_count: sr.level_count,
                base_layer: sr.base_array_layer,
                layer_count: sr.layer_count,
            },
        );
    } } });
hook!(destroy_image_view, DestroyImageView, vk::PFN_vkDestroyImageView,
    (device: vk::Device, view: vk::ImageView, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_view(view.as_raw()); });
hook!(create_buffer_view, CreateBufferView, vk::PFN_vkCreateBufferView,
    (device: vk::Device, info: *const vk::BufferViewCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::BufferView) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe { t.tracker.create_view((*out).as_raw(), Ref::Buffer((*info).buffer.as_raw())); } } });
hook!(destroy_buffer_view, DestroyBufferView, vk::PFN_vkDestroyBufferView,
    (device: vk::Device, view: vk::BufferView, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_view(view.as_raw()); });
hook!(create_framebuffer, CreateFramebuffer, vk::PFN_vkCreateFramebuffer,
    (device: vk::Device, info: *const vk::FramebufferCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::Framebuffer) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        // Imageless framebuffers supply views at render pass begin instead.
        if !(*info).flags.contains(vk::FramebufferCreateFlags::IMAGELESS) {
            let views = slice((*info).p_attachments, (*info).attachment_count)
                .iter().map(|v| v.as_raw()).collect();
            t.tracker.create_framebuffer((*out).as_raw(), views);
        }
    } } });
hook!(destroy_framebuffer, DestroyFramebuffer, vk::PFN_vkDestroyFramebuffer,
    (device: vk::Device, fb: vk::Framebuffer, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_framebuffer(fb.as_raw()); });
hook!(create_render_pass, CreateRenderPass, vk::PFN_vkCreateRenderPass,
    (device: vk::Device, info: *const vk::RenderPassCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::RenderPass) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let layouts = slice((*info).p_attachments, (*info).attachment_count)
            .iter()
            .map(|a| a.final_layout.as_raw())
            .collect();
        t.tracker.create_render_pass((*out).as_raw(), layouts);
    } } });
hook!(create_render_pass2, CreateRenderPass2, vk::PFN_vkCreateRenderPass2,
    (device: vk::Device, info: *const vk::RenderPassCreateInfo2<'_>, alloc: Alloc<'_>, out: *mut vk::RenderPass) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let layouts = slice((*info).p_attachments, (*info).attachment_count)
            .iter()
            .map(|a| a.final_layout.as_raw())
            .collect();
        t.tracker.create_render_pass((*out).as_raw(), layouts);
    } } });
hook!(create_render_pass2_khr, CreateRenderPass2KHR, vk::PFN_vkCreateRenderPass2,
    (device: vk::Device, info: *const vk::RenderPassCreateInfo2<'_>, alloc: Alloc<'_>, out: *mut vk::RenderPass) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let layouts = slice((*info).p_attachments, (*info).attachment_count)
            .iter()
            .map(|a| a.final_layout.as_raw())
            .collect();
        t.tracker.create_render_pass((*out).as_raw(), layouts);
    } } });
hook!(destroy_render_pass, DestroyRenderPass, vk::PFN_vkDestroyRenderPass,
    (device: vk::Device, rp: vk::RenderPass, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_render_pass(rp.as_raw()); });

// Descriptor sets.
hook!(allocate_descriptor_sets, AllocateDescriptorSets, vk::PFN_vkAllocateDescriptorSets,
    (device: vk::Device, info: *const vk::DescriptorSetAllocateInfo<'_>, out: *mut vk::DescriptorSet) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let sets: Vec<u64> = slice(out, (*info).descriptor_set_count).iter().map(|s| s.as_raw()).collect();
        t.tracker.alloc_sets((*info).descriptor_pool.as_raw(), &sets);
    } } });
hook!(free_descriptor_sets, FreeDescriptorSets, vk::PFN_vkFreeDescriptorSets,
    (device: vk::Device, pool: vk::DescriptorPool, count: u32, sets: *const vk::DescriptorSet) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let raw: Vec<u64> = slice(sets, count).iter().map(|s| s.as_raw()).collect();
        t.tracker.free_sets(pool.as_raw(), &raw);
    } } });
hook!(reset_descriptor_pool, ResetDescriptorPool, vk::PFN_vkResetDescriptorPool,
    (device: vk::Device, pool: vk::DescriptorPool, flags: vk::DescriptorPoolResetFlags) -> vk::Result, ERR,
    |d, t, res| { if res == OK { t.tracker.reset_pool_sets(pool.as_raw()); } });
hook!(destroy_descriptor_pool, DestroyDescriptorPool, vk::PFN_vkDestroyDescriptorPool,
    (device: vk::Device, pool: vk::DescriptorPool, alloc: Alloc<'_>), |d, t| { t.tracker.reset_pool_sets(pool.as_raw()); });
hook!(update_descriptor_sets, UpdateDescriptorSets, vk::PFN_vkUpdateDescriptorSets,
    (device: vk::Device, wc: u32, writes: *const vk::WriteDescriptorSet<'_>, cc: u32, copies: *const vk::CopyDescriptorSet<'_>),
    |d, t| { unsafe {
        for w in slice(writes, wc) {
            for (i, target) in write_targets(w).into_iter().enumerate() {
                t.tracker.write_descriptor(w.dst_set.as_raw(), w.dst_binding, w.dst_array_element + i as u32, target);
            }
        }
        for c in slice(copies, cc) {
            t.tracker.copy_descriptors(
                (c.src_set.as_raw(), c.src_binding, c.src_array_element),
                (c.dst_set.as_raw(), c.dst_binding, c.dst_array_element),
                c.descriptor_count,
            );
        }
    } });

unsafe fn register_template(
    t: &Track,
    info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    out: *mut vk::DescriptorUpdateTemplate,
) {
    // SAFETY: valid create info and output handle after a successful call.
    unsafe {
        let ty = (*info).template_type;
        if ty != vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET
            && ty != vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR
        {
            return;
        }
        let entries = slice(
            (*info).p_descriptor_update_entries,
            (*info).descriptor_update_entry_count,
        )
        .iter()
        .map(|e| TemplateEntry {
            binding: e.dst_binding,
            element: e.dst_array_element,
            count: e.descriptor_count,
            descriptor_type: e.descriptor_type.as_raw(),
            offset: e.offset,
            stride: e.stride,
        })
        .collect();
        t.tracker.create_template((*out).as_raw(), entries);
    }
}
hook!(create_descriptor_update_template, CreateDescriptorUpdateTemplate, vk::PFN_vkCreateDescriptorUpdateTemplate,
    (device: vk::Device, info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::DescriptorUpdateTemplate) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe { register_template(t, info, out) } } });
hook!(create_descriptor_update_template_khr, CreateDescriptorUpdateTemplateKHR, vk::PFN_vkCreateDescriptorUpdateTemplate,
    (device: vk::Device, info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>, alloc: Alloc<'_>, out: *mut vk::DescriptorUpdateTemplate) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe { register_template(t, info, out) } } });
hook!(destroy_descriptor_update_template, DestroyDescriptorUpdateTemplate, vk::PFN_vkDestroyDescriptorUpdateTemplate,
    (device: vk::Device, template: vk::DescriptorUpdateTemplate, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_template(template.as_raw()); });
hook!(destroy_descriptor_update_template_khr, DestroyDescriptorUpdateTemplateKHR, vk::PFN_vkDestroyDescriptorUpdateTemplate,
    (device: vk::Device, template: vk::DescriptorUpdateTemplate, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_template(template.as_raw()); });

unsafe fn template_target(e: &TemplateEntry, j: usize, data: *const c_void) -> Option<Ref> {
    // SAFETY: the template describes where each descriptor lives in `data`.
    unsafe {
        let p = data.cast::<u8>().add(e.offset + j * e.stride);
        match kind_of(vk::DescriptorType::from_raw(e.descriptor_type)) {
            Kind::Image => nonnull(
                p.cast::<vk::DescriptorImageInfo>()
                    .read_unaligned()
                    .image_view,
                Ref::ImageView,
            ),
            Kind::Texel => nonnull(p.cast::<vk::BufferView>().read_unaligned(), Ref::BufferView),
            Kind::Buffer => nonnull(
                p.cast::<vk::DescriptorBufferInfo>().read_unaligned().buffer,
                Ref::Buffer,
            ),
            Kind::None => None,
        }
    }
}

unsafe fn apply_template(t: &Track, set: u64, template: u64, data: *const c_void) {
    if data.is_null() {
        return;
    }
    for e in t.tracker.template_entries(template) {
        if matches!(
            kind_of(vk::DescriptorType::from_raw(e.descriptor_type)),
            Kind::None
        ) {
            continue;
        }
        for j in 0..e.count as usize {
            // SAFETY: `template_target` validates offsets against caller-provided `data`.
            let target = unsafe { template_target(&e, j, data) };
            t.tracker
                .write_descriptor(set, e.binding, e.element + j as u32, target);
        }
    }
}

unsafe fn apply_push_template(t: &Track, cmd: u64, template: u64, data: *const c_void) {
    if data.is_null() {
        return;
    }
    for e in t.tracker.template_entries(template) {
        if matches!(
            kind_of(vk::DescriptorType::from_raw(e.descriptor_type)),
            Kind::None
        ) {
            continue;
        }
        for j in 0..e.count as usize {
            // SAFETY: `template_target` validates offsets against caller-provided `data`.
            if let Some(target) = unsafe { template_target(&e, j, data) } {
                t.tracker.cmd_ref(cmd, target);
            }
        }
    }
}
hook!(update_descriptor_set_with_template, UpdateDescriptorSetWithTemplate, vk::PFN_vkUpdateDescriptorSetWithTemplate,
    (device: vk::Device, set: vk::DescriptorSet, template: vk::DescriptorUpdateTemplate, data: *const c_void),
    |d, t| { unsafe { apply_template(t, set.as_raw(), template.as_raw(), data) } });
hook!(update_descriptor_set_with_template_khr, UpdateDescriptorSetWithTemplateKHR, vk::PFN_vkUpdateDescriptorSetWithTemplate,
    (device: vk::Device, set: vk::DescriptorSet, template: vk::DescriptorUpdateTemplate, data: *const c_void),
    |d, t| { unsafe { apply_template(t, set.as_raw(), template.as_raw(), data) } });

// Command buffers and pools.
hook!(allocate_command_buffers, AllocateCommandBuffers, vk::PFN_vkAllocateCommandBuffers,
    (device: vk::Device, info: *const vk::CommandBufferAllocateInfo<'_>, out: *mut vk::CommandBuffer) -> vk::Result, ERR,
    |d, t, res| { if res == OK { unsafe {
        let cmds: Vec<u64> = slice(out, (*info).command_buffer_count).iter().map(|c| c.as_raw()).collect();
        t.tracker.alloc_cmds((*info).command_pool.as_raw(), &cmds);
    } } });
hook!(free_command_buffers, FreeCommandBuffers, vk::PFN_vkFreeCommandBuffers,
    (device: vk::Device, pool: vk::CommandPool, count: u32, cmds: *const vk::CommandBuffer),
    |d, t| { unsafe {
        let raw: Vec<u64> = slice(cmds, count).iter().map(|c| c.as_raw()).collect();
        t.tracker.free_cmds(pool.as_raw(), &raw);
    } });
const STYPE_IMAGE_DESCRIPTOR_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_135_001);
const STYPE_RESOURCE_DESCRIPTOR_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_135_002);
const STYPE_CMD_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT: vk::StructureType =
    vk::StructureType::from_raw(1_000_135_010);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HostAddressRangeEXT {
    address: *mut c_void,
    size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeviceAddressRangeEXT {
    address: vk::DeviceAddress,
    size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ImageDescriptorInfoEXT<'a> {
    s_type: vk::StructureType,
    p_next: *const c_void,
    p_view: *const vk::ImageViewCreateInfo<'a>,
    layout: vk::ImageLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union ResourceDescriptorDataEXT<'a> {
    p_image: *const ImageDescriptorInfoEXT<'a>,
    p_raw: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ResourceDescriptorInfoEXT<'a> {
    s_type: vk::StructureType,
    p_next: *const c_void,
    ty: vk::DescriptorType,
    data: ResourceDescriptorDataEXT<'a>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct BindHeapInfoEXT {
    s_type: vk::StructureType,
    p_next: *const c_void,
    heap_range: DeviceAddressRangeEXT,
    reserved_range_offset: vk::DeviceSize,
    reserved_range_size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CommandBufferInheritanceDescriptorHeapInfoEXT {
    s_type: vk::StructureType,
    p_next: *const c_void,
    p_sampler_heap_bind_info: *const BindHeapInfoEXT,
    p_resource_heap_bind_info: *const BindHeapInfoEXT,
}

type PfnVkWriteResourceDescriptorsEXT = unsafe extern "system" fn(
    device: vk::Device,
    resource_count: u32,
    p_resources: *const ResourceDescriptorInfoEXT<'_>,
    p_descriptors: *const HostAddressRangeEXT,
) -> vk::Result;

type PfnVkCmdBindResourceHeapEXT = unsafe extern "system" fn(
    command_buffer: vk::CommandBuffer,
    p_bind_info: *const BindHeapInfoEXT,
);

unsafe fn cmd_inherits_descriptor_heap(info: *const vk::CommandBufferBeginInfo<'_>) -> bool {
    if info.is_null() {
        return false;
    }
    // SAFETY: `info` is valid for `vkBeginCommandBuffer`.
    let inh = unsafe { (*info).p_inheritance_info };
    if inh.is_null() {
        return false;
    }
    // SAFETY: `inh` is non-null and points to a valid `VkCommandBufferInheritanceInfo`.
    let mut p = unsafe { (*inh).p_next };
    while !p.is_null() {
        let base = p.cast::<vk::BaseInStructure<'_>>();
        // SAFETY: valid Vulkan `pNext` chain nodes start with `sType`/`pNext`.
        let (s_type, next) = unsafe { ((*base).s_type, (*base).p_next) };
        if s_type == STYPE_CMD_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT {
            let dh = p.cast::<CommandBufferInheritanceDescriptorHeapInfoEXT>();
            // SAFETY: matched `VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT`.
            let res_heap = unsafe { (*dh).p_resource_heap_bind_info };
            if !res_heap.is_null() {
                return true;
            }
        }
        p = next.cast();
    }
    false
}

hook!(reset_command_buffer, ResetCommandBuffer, vk::PFN_vkResetCommandBuffer,
    (cmd: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> vk::Result, ERR,
    |d, t, res| { if res == OK { t.tracker.reset_cmd(cmd.as_raw()); } });
hook!(begin_command_buffer, BeginCommandBuffer, vk::PFN_vkBeginCommandBuffer,
(cmd: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result, ERR,
|d, t, res| {
    if res == OK {
        t.tracker.reset_cmd(cmd.as_raw());
        // SAFETY: `info` is valid across `vkBeginCommandBuffer`.
        if unsafe { cmd_inherits_descriptor_heap(info) } {
            t.tracker.cmd_uses_descriptor_buffer(cmd.as_raw());
        }
    }
});
hook!(reset_command_pool, ResetCommandPool, vk::PFN_vkResetCommandPool,
    (device: vk::Device, pool: vk::CommandPool, flags: vk::CommandPoolResetFlags) -> vk::Result, ERR,
    |d, t, res| { if res == OK { t.tracker.reset_pool(pool.as_raw()); } });
hook!(destroy_command_pool, DestroyCommandPool, vk::PFN_vkDestroyCommandPool,
    (device: vk::Device, pool: vk::CommandPool, alloc: Alloc<'_>), |d, t| { t.tracker.destroy_pool_cmds(pool.as_raw()); });

// Recorded commands. `cmd_refs!` records the listed references on `cmd`.
macro_rules! cmd_hook {
    ($fname:ident, $variant:ident, $pfn:ty, ($($a:ident: $t:ty),*), |$tr:ident, $cmd:ident| $body:block) => {
        hook!($fname, $variant, $pfn, (cmd: vk::CommandBuffer $(, $a: $t)*), |d, $tr| {
            let $cmd = cmd.as_raw();
            $body
        });
    };
}
macro_rules! buf {
    ($t:ident, $c:ident, $b:expr) => {
        $t.tracker.cmd_ref($c, Ref::Buffer($b.as_raw()))
    };
}
macro_rules! img {
    ($t:ident, $c:ident, $i:expr) => {
        $t.tracker.cmd_ref($c, Ref::Image($i.as_raw()))
    };
}
macro_rules! view {
    ($t:ident, $c:ident, $v:expr) => {
        if $v.as_raw() != 0 {
            $t.tracker.cmd_ref($c, Ref::ImageView($v.as_raw()))
        }
    };
}

unsafe fn bind_sets(t: &Track, c: u64, sets: *const vk::DescriptorSet, n: u32) {
    // SAFETY: `n` valid sets.
    for s in unsafe { slice(sets, n) } {
        t.tracker.cmd_ref(c, Ref::Set(s.as_raw()));
    }
}
cmd_hook!(cmd_bind_descriptor_sets, CmdBindDescriptorSets, vk::PFN_vkCmdBindDescriptorSets,
    (bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, n: u32, sets: *const vk::DescriptorSet, dn: u32, dyn_offsets: *const u32),
    |t, c| { unsafe { bind_sets(t, c, sets, n) } });
cmd_hook!(cmd_push_descriptor_set, CmdPushDescriptorSet, vk::PFN_vkCmdPushDescriptorSetKHR,
    (bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, wc: u32, writes: *const vk::WriteDescriptorSet<'_>),
    |t, c| { unsafe { for w in slice(writes, wc) { for r in write_targets(w).into_iter().flatten() { t.tracker.cmd_ref(c, r); } } } });
cmd_hook!(cmd_push_descriptor_set_khr, CmdPushDescriptorSetKHR, vk::PFN_vkCmdPushDescriptorSetKHR,
    (bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, set: u32, wc: u32, writes: *const vk::WriteDescriptorSet<'_>),
    |t, c| { unsafe { for w in slice(writes, wc) { for r in write_targets(w).into_iter().flatten() { t.tracker.cmd_ref(c, r); } } } });
cmd_hook!(cmd_push_descriptor_set_with_template, CmdPushDescriptorSetWithTemplate, vk::PFN_vkCmdPushDescriptorSetWithTemplateKHR,
    (template: vk::DescriptorUpdateTemplate, layout: vk::PipelineLayout, set: u32, data: *const c_void),
    |t, c| { unsafe { apply_push_template(t, c, template.as_raw(), data) } });
cmd_hook!(cmd_push_descriptor_set_with_template_khr, CmdPushDescriptorSetWithTemplateKHR, vk::PFN_vkCmdPushDescriptorSetWithTemplateKHR,
    (template: vk::DescriptorUpdateTemplate, layout: vk::PipelineLayout, set: u32, data: *const c_void),
    |t, c| { unsafe { apply_push_template(t, c, template.as_raw(), data) } });
cmd_hook!(cmd_bind_descriptor_buffers_ext, CmdBindDescriptorBuffersEXT, vk::PFN_vkCmdBindDescriptorBuffersEXT,
(buffer_count: u32, infos: *const vk::DescriptorBufferBindingInfoEXT<'_>),
|t, c| {
    if buffer_count > 0 {
        t.tracker.cmd_uses_descriptor_buffer(c);
    }
});

cmd_hook!(cmd_bind_resource_heap_ext, CmdBindResourceHeapEXT, PfnVkCmdBindResourceHeapEXT,
(bind_info: *const BindHeapInfoEXT),
|t, c| {
    if !bind_info.is_null() {
        // SAFETY: `bind_info` is non-null for `vkCmdBindResourceHeapEXT`.
        let size = unsafe { (*bind_info).heap_range.size };
        if size > 0 {
            t.tracker.cmd_uses_descriptor_buffer(c);
        }
    }
});

hook!(write_resource_descriptors_ext, WriteResourceDescriptorsEXT, PfnVkWriteResourceDescriptorsEXT,
(device: vk::Device, resource_count: u32, resources: *const ResourceDescriptorInfoEXT<'_>, descriptors: *const HostAddressRangeEXT) -> vk::Result, ERR,
|d, t, res| {
    if res != OK || resources.is_null() || resource_count == 0 {
        return;
    }
    let Some(sparse) = d.sparse.as_ref() else {
        return;
    };
    // SAFETY: caller provides `resource_count` valid `VkResourceDescriptorInfoEXT` structs.
    for r in unsafe { slice(resources, resource_count) } {
        if r.s_type != STYPE_RESOURCE_DESCRIPTOR_INFO_EXT {
            continue;
        }
        let is_img = matches!(
            r.ty,
            vk::DescriptorType::SAMPLED_IMAGE
                | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                | vk::DescriptorType::STORAGE_IMAGE
                | vk::DescriptorType::INPUT_ATTACHMENT
        );
        if !is_img {
            continue;
        }
        // SAFETY: image descriptor types populate `r.data.p_image`.
        unsafe {
            let p_img = r.data.p_image;
            if !p_img.is_null() && (*p_img).s_type == STYPE_IMAGE_DESCRIPTOR_INFO_EXT {
                let p_view = (*p_img).p_view;
                if !p_view.is_null() {
                    let raw_image = (*p_view).image.as_raw();
                    if raw_image != 0 {
                        sparse.note_descriptor_image(raw_image);
                    }
                }
            }
        }
    }
});

hook!(get_descriptor_ext, GetDescriptorEXT, vk::PFN_vkGetDescriptorEXT,
(device: vk::Device, info: *const vk::DescriptorGetInfoEXT<'_>, data_size: usize, descriptor: *mut c_void),
|d, t| {
    if info.is_null() {
        return;
    }
    // SAFETY: `info` is valid for the call; union field matches `info.ty`.
    unsafe {
        let i = &*info;
        let img_info_ptr = match i.ty {
            vk::DescriptorType::SAMPLED_IMAGE => i.data.p_sampled_image,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => i.data.p_combined_image_sampler,
            vk::DescriptorType::STORAGE_IMAGE => i.data.p_storage_image,
            vk::DescriptorType::INPUT_ATTACHMENT => i.data.p_input_attachment_image,
            _ => std::ptr::null(),
        };
        if !img_info_ptr.is_null() {
            let view_raw = (*img_info_ptr).image_view.as_raw();
            if view_raw != 0 {
                if let Some(range) = t.tracker.image_view_range(view_raw) {
                    if let Some(sparse) = d.sparse.as_ref() {
                        sparse.note_descriptor_image(range.image);
                    }
                }
            }
        }
    }
});

hook!(create_acceleration_structure_khr, CreateAccelerationStructureKHR, vk::PFN_vkCreateAccelerationStructureKHR,
(device: vk::Device, info: *const vk::AccelerationStructureCreateInfoKHR<'_>, alloc: Alloc<'_>, out: *mut vk::AccelerationStructureKHR) -> vk::Result, ERR,
|d, t, res| {
    if res == OK && !info.is_null() && !out.is_null() {
        // SAFETY: `info` and `out` are valid after a successful create call.
        unsafe {
            t.tracker.create_accel_struct((*out).as_raw(), (*info).buffer.as_raw());
        }
    }
});

hook!(destroy_acceleration_structure_khr, DestroyAccelerationStructureKHR, vk::PFN_vkDestroyAccelerationStructureKHR,
(device: vk::Device, accel: vk::AccelerationStructureKHR, alloc: Alloc<'_>),
|d, t| {
    if accel.as_raw() != 0 {
        t.tracker.destroy_accel_struct(accel.as_raw());
    }
});

cmd_hook!(cmd_build_acceleration_structures_khr, CmdBuildAccelerationStructuresKHR, vk::PFN_vkCmdBuildAccelerationStructuresKHR,
(info_count: u32, infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>, build_range_infos: *const *const vk::AccelerationStructureBuildRangeInfoKHR),
|t, c| {
    // SAFETY: `infos` has `info_count` valid entries.
    unsafe {
        for b in slice(infos, info_count) {
            for accel in [b.src_acceleration_structure, b.dst_acceleration_structure] {
                if accel.as_raw() != 0 {
                    if let Some(buf_raw) = t.tracker.accel_struct_buffer(accel.as_raw()) {
                        t.tracker.cmd_ref(c, Ref::Buffer(buf_raw));
                    }
                }
            }
        }
    }
});

unsafe fn bind_vertex(t: &Track, c: u64, buffers: *const vk::Buffer, n: u32) {
    // SAFETY: `n` valid buffers.
    for b in unsafe { slice(buffers, n) } {
        if b.as_raw() != 0 {
            buf!(t, c, b);
        }
    }
}
cmd_hook!(cmd_bind_vertex_buffers, CmdBindVertexBuffers, vk::PFN_vkCmdBindVertexBuffers,
    (first: u32, n: u32, buffers: *const vk::Buffer, offsets: *const vk::DeviceSize),
    |t, c| { unsafe { bind_vertex(t, c, buffers, n) } });
cmd_hook!(cmd_bind_vertex_buffers2, CmdBindVertexBuffers2, vk::PFN_vkCmdBindVertexBuffers2,
    (first: u32, n: u32, buffers: *const vk::Buffer, offsets: *const vk::DeviceSize, sizes: *const vk::DeviceSize, strides: *const vk::DeviceSize),
    |t, c| { unsafe { bind_vertex(t, c, buffers, n) } });
cmd_hook!(cmd_bind_index_buffer, CmdBindIndexBuffer, vk::PFN_vkCmdBindIndexBuffer,
    (buffer: vk::Buffer, offset: vk::DeviceSize, ty: vk::IndexType), |t, c| { buf!(t, c, buffer); });

// Transfers.
cmd_hook!(cmd_copy_buffer, CmdCopyBuffer, vk::PFN_vkCmdCopyBuffer,
    (src: vk::Buffer, dst: vk::Buffer, n: u32, regions: *const vk::BufferCopy),
    |t, c| { buf!(t, c, src); buf!(t, c, dst); });
cmd_hook!(cmd_copy_image, CmdCopyImage, vk::PFN_vkCmdCopyImage,
    (src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, n: u32, regions: *const vk::ImageCopy),
    |t, c| { img!(t, c, src); img!(t, c, dst); });
cmd_hook!(cmd_copy_buffer_to_image, CmdCopyBufferToImage, vk::PFN_vkCmdCopyBufferToImage,
    (src: vk::Buffer, dst: vk::Image, dl: vk::ImageLayout, n: u32, regions: *const vk::BufferImageCopy),
    |t, c| { buf!(t, c, src); img!(t, c, dst); });
cmd_hook!(cmd_copy_image_to_buffer, CmdCopyImageToBuffer, vk::PFN_vkCmdCopyImageToBuffer,
    (src: vk::Image, sl: vk::ImageLayout, dst: vk::Buffer, n: u32, regions: *const vk::BufferImageCopy),
    |t, c| { img!(t, c, src); buf!(t, c, dst); });
cmd_hook!(cmd_blit_image, CmdBlitImage, vk::PFN_vkCmdBlitImage,
    (src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, n: u32, regions: *const vk::ImageBlit, filter: vk::Filter),
    |t, c| { img!(t, c, src); img!(t, c, dst); });
cmd_hook!(cmd_resolve_image, CmdResolveImage, vk::PFN_vkCmdResolveImage,
    (src: vk::Image, sl: vk::ImageLayout, dst: vk::Image, dl: vk::ImageLayout, n: u32, regions: *const vk::ImageResolve),
    |t, c| { img!(t, c, src); img!(t, c, dst); });
cmd_hook!(cmd_clear_color_image, CmdClearColorImage, vk::PFN_vkCmdClearColorImage,
    (image: vk::Image, layout: vk::ImageLayout, color: *const vk::ClearColorValue, n: u32, ranges: *const vk::ImageSubresourceRange),
    |t, c| { img!(t, c, image); });
cmd_hook!(cmd_clear_depth_stencil_image, CmdClearDepthStencilImage, vk::PFN_vkCmdClearDepthStencilImage,
    (image: vk::Image, layout: vk::ImageLayout, ds: *const vk::ClearDepthStencilValue, n: u32, ranges: *const vk::ImageSubresourceRange),
    |t, c| { img!(t, c, image); });
cmd_hook!(cmd_fill_buffer, CmdFillBuffer, vk::PFN_vkCmdFillBuffer,
    (buffer: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize, data: u32), |t, c| { buf!(t, c, buffer); });
cmd_hook!(cmd_update_buffer, CmdUpdateBuffer, vk::PFN_vkCmdUpdateBuffer,
    (buffer: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize, data: *const c_void), |t, c| { buf!(t, c, buffer); });

// Transfers, Vulkan 1.3 and KHR aliases (same signatures).
macro_rules! copy2_hooks {
    ($core:ident, $khr:ident, $vcore:ident, $vkhr:ident, $pfn:ty, $info:ty, |$t:ident, $c:ident, $i:ident| $body:block) => {
        cmd_hook!($core, $vcore, $pfn, (info: *const $info), |$t, $c| { let $i = unsafe { &*info }; $body });
        cmd_hook!($khr, $vkhr, $pfn, (info: *const $info), |$t, $c| { let $i = unsafe { &*info }; $body });
    };
}
copy2_hooks!(
    cmd_copy_buffer2,
    cmd_copy_buffer2_khr,
    CmdCopyBuffer2,
    CmdCopyBuffer2KHR,
    vk::PFN_vkCmdCopyBuffer2,
    vk::CopyBufferInfo2<'_>,
    |t, c, i| {
        buf!(t, c, i.src_buffer);
        buf!(t, c, i.dst_buffer);
    }
);
copy2_hooks!(
    cmd_copy_image2,
    cmd_copy_image2_khr,
    CmdCopyImage2,
    CmdCopyImage2KHR,
    vk::PFN_vkCmdCopyImage2,
    vk::CopyImageInfo2<'_>,
    |t, c, i| {
        img!(t, c, i.src_image);
        img!(t, c, i.dst_image);
    }
);
copy2_hooks!(
    cmd_copy_buffer_to_image2,
    cmd_copy_buffer_to_image2_khr,
    CmdCopyBufferToImage2,
    CmdCopyBufferToImage2KHR,
    vk::PFN_vkCmdCopyBufferToImage2,
    vk::CopyBufferToImageInfo2<'_>,
    |t, c, i| {
        buf!(t, c, i.src_buffer);
        img!(t, c, i.dst_image);
    }
);
copy2_hooks!(
    cmd_copy_image_to_buffer2,
    cmd_copy_image_to_buffer2_khr,
    CmdCopyImageToBuffer2,
    CmdCopyImageToBuffer2KHR,
    vk::PFN_vkCmdCopyImageToBuffer2,
    vk::CopyImageToBufferInfo2<'_>,
    |t, c, i| {
        img!(t, c, i.src_image);
        buf!(t, c, i.dst_buffer);
    }
);
copy2_hooks!(
    cmd_blit_image2,
    cmd_blit_image2_khr,
    CmdBlitImage2,
    CmdBlitImage2KHR,
    vk::PFN_vkCmdBlitImage2,
    vk::BlitImageInfo2<'_>,
    |t, c, i| {
        img!(t, c, i.src_image);
        img!(t, c, i.dst_image);
    }
);
copy2_hooks!(
    cmd_resolve_image2,
    cmd_resolve_image2_khr,
    CmdResolveImage2,
    CmdResolveImage2KHR,
    vk::PFN_vkCmdResolveImage2,
    vk::ResolveImageInfo2<'_>,
    |t, c, i| {
        img!(t, c, i.src_image);
        img!(t, c, i.dst_image);
    }
);

// Indirect.
cmd_hook!(cmd_draw_indirect, CmdDrawIndirect, vk::PFN_vkCmdDrawIndirect,
    (buffer: vk::Buffer, offset: vk::DeviceSize, count: u32, stride: u32), |t, c| { buf!(t, c, buffer); });
cmd_hook!(cmd_draw_indexed_indirect, CmdDrawIndexedIndirect, vk::PFN_vkCmdDrawIndexedIndirect,
    (buffer: vk::Buffer, offset: vk::DeviceSize, count: u32, stride: u32), |t, c| { buf!(t, c, buffer); });
cmd_hook!(cmd_dispatch_indirect, CmdDispatchIndirect, vk::PFN_vkCmdDispatchIndirect,
    (buffer: vk::Buffer, offset: vk::DeviceSize), |t, c| { buf!(t, c, buffer); });
cmd_hook!(cmd_draw_indirect_count, CmdDrawIndirectCount, vk::PFN_vkCmdDrawIndirectCount,
    (buffer: vk::Buffer, offset: vk::DeviceSize, cbuf: vk::Buffer, coff: vk::DeviceSize, max: u32, stride: u32),
    |t, c| { buf!(t, c, buffer); buf!(t, c, cbuf); });
cmd_hook!(cmd_draw_indirect_count_khr, CmdDrawIndirectCountKHR, vk::PFN_vkCmdDrawIndirectCount,
    (buffer: vk::Buffer, offset: vk::DeviceSize, cbuf: vk::Buffer, coff: vk::DeviceSize, max: u32, stride: u32),
    |t, c| { buf!(t, c, buffer); buf!(t, c, cbuf); });
cmd_hook!(cmd_draw_indexed_indirect_count, CmdDrawIndexedIndirectCount, vk::PFN_vkCmdDrawIndexedIndirectCount,
    (buffer: vk::Buffer, offset: vk::DeviceSize, cbuf: vk::Buffer, coff: vk::DeviceSize, max: u32, stride: u32),
    |t, c| { buf!(t, c, buffer); buf!(t, c, cbuf); });
cmd_hook!(cmd_draw_indexed_indirect_count_khr, CmdDrawIndexedIndirectCountKHR, vk::PFN_vkCmdDrawIndexedIndirectCount,
    (buffer: vk::Buffer, offset: vk::DeviceSize, cbuf: vk::Buffer, coff: vk::DeviceSize, max: u32, stride: u32),
    |t, c| { buf!(t, c, buffer); buf!(t, c, cbuf); });

// Render passes and dynamic rendering.
unsafe fn begin_pass(t: &Track, c: u64, info: *const vk::RenderPassBeginInfo<'_>) {
    // SAFETY: valid begin info.
    unsafe {
        let mut attach_views = t.tracker.framebuffer_views((*info).framebuffer.as_raw());
        for &v in &attach_views {
            if v != 0 {
                t.tracker.cmd_ref(c, Ref::ImageView(v));
            }
        }
        let mut p = (*info).p_next;
        while !p.is_null() {
            let base = p.cast::<vk::BaseInStructure<'_>>();
            if (*base).s_type == vk::StructureType::RENDER_PASS_ATTACHMENT_BEGIN_INFO {
                let a = &*p.cast::<vk::RenderPassAttachmentBeginInfo<'_>>();
                attach_views.clear();
                for v in slice(a.p_attachments, a.attachment_count) {
                    view!(t, c, v);
                    attach_views.push(v.as_raw());
                }
            }
            p = (*base).p_next.cast();
        }
        let final_layouts = t
            .tracker
            .render_pass_final_layouts((*info).render_pass.as_raw());
        let mut pending = Vec::new();
        for (v, final_layout) in attach_views.into_iter().zip(final_layouts) {
            if v == 0 || final_layout == vk::ImageLayout::UNDEFINED.as_raw() {
                continue;
            }
            if let Some(r) = t.tracker.image_view_range(v) {
                pending.push(LayoutTransition {
                    image: r.image,
                    base_mip: r.base_mip,
                    level_count: r.level_count,
                    base_layer: r.base_layer,
                    layer_count: r.layer_count,
                    new_layout: final_layout,
                    dst_queue_family: vk::QUEUE_FAMILY_IGNORED,
                });
            }
        }
        t.tracker.cmd_begin_pass_layouts(c, pending);
    }
}
cmd_hook!(cmd_begin_render_pass, CmdBeginRenderPass, vk::PFN_vkCmdBeginRenderPass,
    (info: *const vk::RenderPassBeginInfo<'_>, contents: vk::SubpassContents), |t, c| { unsafe { begin_pass(t, c, info) } });
cmd_hook!(cmd_begin_render_pass2, CmdBeginRenderPass2, vk::PFN_vkCmdBeginRenderPass2,
    (info: *const vk::RenderPassBeginInfo<'_>, sub: *const vk::SubpassBeginInfo<'_>), |t, c| { unsafe { begin_pass(t, c, info) } });
cmd_hook!(cmd_begin_render_pass2_khr, CmdBeginRenderPass2KHR, vk::PFN_vkCmdBeginRenderPass2,
    (info: *const vk::RenderPassBeginInfo<'_>, sub: *const vk::SubpassBeginInfo<'_>), |t, c| { unsafe { begin_pass(t, c, info) } });
cmd_hook!(
    cmd_end_render_pass,
    CmdEndRenderPass,
    vk::PFN_vkCmdEndRenderPass,
    (),
    |t, c| {
        t.tracker.cmd_end_pass_layouts(c);
    }
);
cmd_hook!(cmd_end_render_pass2, CmdEndRenderPass2, vk::PFN_vkCmdEndRenderPass2,
    (sub: *const vk::SubpassEndInfo<'_>), |t, c| { t.tracker.cmd_end_pass_layouts(c); });
cmd_hook!(cmd_end_render_pass2_khr, CmdEndRenderPass2KHR, vk::PFN_vkCmdEndRenderPass2,
    (sub: *const vk::SubpassEndInfo<'_>), |t, c| { t.tracker.cmd_end_pass_layouts(c); });

unsafe fn begin_rendering(t: &Track, c: u64, info: *const vk::RenderingInfo<'_>) {
    // SAFETY: valid rendering info and attachment pointers.
    unsafe {
        let i = &*info;
        let mut add = |a: &vk::RenderingAttachmentInfo<'_>| {
            view!(t, c, a.image_view);
            view!(t, c, a.resolve_image_view);
        };
        slice(i.p_color_attachments, i.color_attachment_count)
            .iter()
            .for_each(&mut add);
        if let Some(a) = i.p_depth_attachment.as_ref() {
            add(a);
        }
        if let Some(a) = i.p_stencil_attachment.as_ref() {
            add(a);
        }
    }
}
cmd_hook!(cmd_begin_rendering, CmdBeginRendering, vk::PFN_vkCmdBeginRendering,
    (info: *const vk::RenderingInfo<'_>), |t, c| { unsafe { begin_rendering(t, c, info) } });
cmd_hook!(cmd_begin_rendering_khr, CmdBeginRenderingKHR, vk::PFN_vkCmdBeginRendering,
    (info: *const vk::RenderingInfo<'_>), |t, c| { unsafe { begin_rendering(t, c, info) } });
cmd_hook!(cmd_execute_commands, CmdExecuteCommands, vk::PFN_vkCmdExecuteCommands,
    (n: u32, cmds: *const vk::CommandBuffer),
    |t, c| { unsafe { for s in slice(cmds, n) { t.tracker.cmd_ref(c, Ref::Secondary(s.as_raw())); } } });

fn record_buf_barriers(t: &Track, c: u64, barriers: &[vk::BufferMemoryBarrier<'_>]) {
    for b in barriers {
        if b.buffer.as_raw() != 0 {
            buf!(t, c, b.buffer);
        }
    }
}

fn record_img_barriers(t: &Track, c: u64, barriers: &[vk::ImageMemoryBarrier<'_>]) {
    for b in barriers {
        if b.image.as_raw() != 0 {
            img!(t, c, b.image);
        }
        t.tracker.cmd_image_layout(
            c,
            LayoutTransition {
                image: b.image.as_raw(),
                base_mip: b.subresource_range.base_mip_level,
                level_count: b.subresource_range.level_count,
                base_layer: b.subresource_range.base_array_layer,
                layer_count: b.subresource_range.layer_count,
                new_layout: b.new_layout.as_raw(),
                dst_queue_family: b.dst_queue_family_index,
            },
        );
    }
}

cmd_hook!(cmd_pipeline_barrier, CmdPipelineBarrier, vk::PFN_vkCmdPipelineBarrier,
(
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    dep_flags: vk::DependencyFlags,
    mem_count: u32,
    mem_barriers: *const vk::MemoryBarrier<'_>,
    buf_count: u32,
    buf_barriers: *const vk::BufferMemoryBarrier<'_>,
    img_count: u32,
    img_barriers: *const vk::ImageMemoryBarrier<'_>
),
|t, c| {
    unsafe {
        record_buf_barriers(t, c, slice(buf_barriers, buf_count));
        record_img_barriers(t, c, slice(img_barriers, img_count));
    }
});

cmd_hook!(cmd_wait_events, CmdWaitEvents, vk::PFN_vkCmdWaitEvents,
(
    event_count: u32,
    events: *const vk::Event,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    mem_count: u32,
    mem_barriers: *const vk::MemoryBarrier<'_>,
    buf_count: u32,
    buf_barriers: *const vk::BufferMemoryBarrier<'_>,
    img_count: u32,
    img_barriers: *const vk::ImageMemoryBarrier<'_>
),
|t, c| {
    unsafe {
        record_buf_barriers(t, c, slice(buf_barriers, buf_count));
        record_img_barriers(t, c, slice(img_barriers, img_count));
    }
});

unsafe fn record_barrier2(t: &Track, c: u64, dep: *const vk::DependencyInfo<'_>) {
    if dep.is_null() {
        return;
    }
    // SAFETY: `dep` is a valid dependency info for the call.
    unsafe {
        let dep = &*dep;
        for b in slice(
            dep.p_buffer_memory_barriers,
            dep.buffer_memory_barrier_count,
        ) {
            if b.buffer.as_raw() != 0 {
                buf!(t, c, b.buffer);
            }
        }
        for b in slice(dep.p_image_memory_barriers, dep.image_memory_barrier_count) {
            if b.image.as_raw() != 0 {
                img!(t, c, b.image);
            }
            t.tracker.cmd_image_layout(
                c,
                LayoutTransition {
                    image: b.image.as_raw(),
                    base_mip: b.subresource_range.base_mip_level,
                    level_count: b.subresource_range.level_count,
                    base_layer: b.subresource_range.base_array_layer,
                    layer_count: b.subresource_range.layer_count,
                    new_layout: b.new_layout.as_raw(),
                    dst_queue_family: b.dst_queue_family_index,
                },
            );
        }
    }
}
cmd_hook!(cmd_pipeline_barrier2, CmdPipelineBarrier2, vk::PFN_vkCmdPipelineBarrier2,
    (dep: *const vk::DependencyInfo<'_>), |t, c| { unsafe { record_barrier2(t, c, dep) } });
cmd_hook!(cmd_pipeline_barrier2_khr, CmdPipelineBarrier2KHR, vk::PFN_vkCmdPipelineBarrier2,
    (dep: *const vk::DependencyInfo<'_>), |t, c| { unsafe { record_barrier2(t, c, dep) } });
cmd_hook!(cmd_wait_events2, CmdWaitEvents2, vk::PFN_vkCmdWaitEvents2,
    (event_count: u32, events: *const vk::Event, deps: *const vk::DependencyInfo<'_>),
    |t, c| { unsafe { for dep in slice(deps, event_count) { record_barrier2(t, c, dep); } } });
cmd_hook!(cmd_wait_events2_khr, CmdWaitEvents2KHR, vk::PFN_vkCmdWaitEvents2,
    (event_count: u32, events: *const vk::Event, deps: *const vk::DependencyInfo<'_>),
    |t, c| { unsafe { for dep in slice(deps, event_count) { record_barrier2(t, c, dep); } } });

// Submits: one serial per call.
/// Hook for `vkQueueSubmit`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_submit(
    queue: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(d) = device_data_for(queue) else {
        return ERR;
    };
    let Some(next) = (unsafe { d.track_next.get::<vk::PFN_vkQueueSubmit>(Fn::QueueSubmit) }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(queue, n, submits, fence) };
    };
    if let Some(sparse) = d.sparse.as_ref() {
        let start = Instant::now();
        let cmds: Vec<u64> = unsafe {
            slice(submits, n)
                .iter()
                .flat_map(|s| slice(s.p_command_buffers, s.command_buffer_count))
                .map(|c| c.as_raw())
                .collect()
        };
        let access = t.tracker.submit(&cmds);
        let res = guard_opt(|| unsafe {
            sparse.wrap_queue_submit(next, queue, n, submits, fence, &access)
        })
        .unwrap_or_else(|| unsafe { next(queue, n, submits, fence) });
        if res == OK {
            guard((), || {
                apply_submit_priority_updates(sparse.migrator.device, &d, &access.priority_updates);
                t.record_submit_trace(&access, d.tier.as_deref());
            });
        }
        t.add_time(start.elapsed());
        return res;
    }
    let res = unsafe { next(queue, n, submits, fence) };
    let start = Instant::now();
    guard((), || {
        if res == OK {
            unsafe {
                let cmds: Vec<u64> = slice(submits, n)
                    .iter()
                    .flat_map(|s| slice(s.p_command_buffers, s.command_buffer_count))
                    .map(|c| c.as_raw())
                    .collect();
                t.on_submit(&cmds, d.tier.as_deref());
            }
        }
    });
    t.add_time(start.elapsed());
    res
}

unsafe fn submit2_cmds(n: u32, submits: *const vk::SubmitInfo2<'_>) -> Vec<u64> {
    // SAFETY: valid submit infos.
    unsafe {
        slice(submits, n)
            .iter()
            .flat_map(|s| slice(s.p_command_buffer_infos, s.command_buffer_info_count))
            .map(|c| c.command_buffer.as_raw())
            .collect()
    }
}

unsafe fn handle_submit2(
    variant: Fn,
    queue: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(d) = device_data_for(queue) else {
        return ERR;
    };
    let Some(next) = (unsafe { d.track_next.get::<vk::PFN_vkQueueSubmit2>(variant) }) else {
        return ERR;
    };
    let Some(t) = d.track.as_ref() else {
        return unsafe { next(queue, n, submits, fence) };
    };
    if let Some(sparse) = d.sparse.as_ref() {
        let start = Instant::now();
        let cmds = unsafe { submit2_cmds(n, submits) };
        let access = t.tracker.submit(&cmds);
        let res = guard_opt(|| unsafe {
            sparse.wrap_queue_submit2(next, queue, n, submits, fence, &access)
        })
        .unwrap_or_else(|| unsafe { next(queue, n, submits, fence) });
        if res == OK {
            guard((), || {
                apply_submit_priority_updates(sparse.migrator.device, &d, &access.priority_updates);
                t.record_submit_trace(&access, d.tier.as_deref());
            });
        }
        t.add_time(start.elapsed());
        return res;
    }
    let res = unsafe { next(queue, n, submits, fence) };
    let start = Instant::now();
    guard((), || {
        if res == OK {
            let cmds = unsafe { submit2_cmds(n, submits) };
            t.on_submit(&cmds, d.tier.as_deref());
        }
    });
    t.add_time(start.elapsed());
    res
}

/// Hook for `vkQueueSubmit2`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_submit2(
    queue: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    unsafe { handle_submit2(Fn::QueueSubmit2, queue, n, submits, fence) }
}

/// Hook for `vkQueueSubmit2KHR`.
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_submit2_khr(
    queue: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    unsafe { handle_submit2(Fn::QueueSubmit2KHR, queue, n, submits, fence) }
}

unsafe fn bind_sparse_infos_have_vmem(infos: &[vk::BindSparseInfo<'_>]) -> bool {
    for bi in infos {
        for bb in unsafe { slice(bi.p_buffer_binds, bi.buffer_bind_count) } {
            for b in unsafe { slice(bb.p_binds, bb.bind_count) } {
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    return true;
                }
            }
        }
        for ob in unsafe { slice(bi.p_image_opaque_binds, bi.image_opaque_bind_count) } {
            for b in unsafe { slice(ob.p_binds, ob.bind_count) } {
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    return true;
                }
            }
        }
        for ib in unsafe { slice(bi.p_image_binds, bi.image_bind_count) } {
            for b in unsafe { slice(ib.p_binds, ib.bind_count) } {
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    return true;
                }
            }
        }
    }
    false
}

unsafe fn record_app_sparse_binds(t: &Track, infos: &[vk::BindSparseInfo<'_>]) {
    for bi in infos {
        for bb in unsafe { slice(bi.p_buffer_binds, bi.buffer_bind_count) } {
            for b in unsafe { slice(bb.p_binds, bb.bind_count) } {
                if b.memory.as_raw() != 0 {
                    t.tracker.bind_buffer(bb.buffer.as_raw(), b.memory.as_raw());
                }
            }
        }
        for ob in unsafe { slice(bi.p_image_opaque_binds, bi.image_opaque_bind_count) } {
            for b in unsafe { slice(ob.p_binds, ob.bind_count) } {
                if b.memory.as_raw() != 0 {
                    t.tracker.bind_image(ob.image.as_raw(), b.memory.as_raw());
                }
            }
        }
        for ib in unsafe { slice(bi.p_image_binds, bi.image_bind_count) } {
            for b in unsafe { slice(ib.p_binds, ib.bind_count) } {
                if b.memory.as_raw() != 0 {
                    t.tracker.bind_image(ib.image.as_raw(), b.memory.as_raw());
                }
            }
        }
    }
}

struct PatchedBindBatch<'a> {
    // Backing slices kept alive for the raw pointers in `*_infos` across `vkQueueBindSparse`.
    _buf_binds: Vec<Vec<vk::SparseMemoryBind>>,
    _opaque_binds: Vec<Vec<vk::SparseMemoryBind>>,
    _img_binds: Vec<Vec<vk::SparseImageMemoryBind>>,
    buf_infos: Vec<vk::SparseBufferMemoryBindInfo<'a>>,
    opaque_infos: Vec<vk::SparseImageOpaqueMemoryBindInfo<'a>>,
    img_infos: Vec<vk::SparseImageMemoryBindInfo<'a>>,
}

unsafe fn materialize_and_submit_app_sparse(
    d: &DeviceData,
    sparse: &crate::sparse::SparseEngine,
    tier: &crate::tier::Tier,
    next: vk::PFN_vkQueueBindSparse,
    queue: vk::Queue,
    infos: &[vk::BindSparseInfo<'_>],
    fence: vk::Fence,
) -> vk::Result {
    let device = sparse.migrator.device;
    let mut batches: Vec<PatchedBindBatch<'_>> = Vec::with_capacity(infos.len());

    // Materialize virtual `vmem` tile pools BEFORE locking `submit_gate` (Lock 2).
    for bi in infos {
        let orig_bufs = unsafe { slice(bi.p_buffer_binds, bi.buffer_bind_count) };
        let orig_opaques = unsafe { slice(bi.p_image_opaque_binds, bi.image_opaque_bind_count) };
        let orig_imgs = unsafe { slice(bi.p_image_binds, bi.image_bind_count) };

        let mut buf_binds = Vec::with_capacity(orig_bufs.len());
        for bb in orig_bufs {
            let binds_slice = unsafe { slice(bb.p_binds, bb.bind_count) };
            let mut req_bits = None;
            let mut patched = Vec::with_capacity(binds_slice.len());
            for &b in binds_slice {
                let mut nb = b;
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    let bits = *req_bits.get_or_insert_with(|| {
                        let mut req = vk::MemoryRequirements::default();
                        unsafe {
                            (d.fp.get_buffer_memory_requirements)(device, bb.buffer, &mut req)
                        };
                        req.memory_type_bits
                    });
                    match sparse
                        .materialize_for_external_sparse(device, &d.fp, tier, b.memory, bits)
                    {
                        Ok(real) => nb.memory = real,
                        Err(e) => return e,
                    }
                }
                patched.push(nb);
            }
            buf_binds.push(patched);
        }

        let mut opaque_binds = Vec::with_capacity(orig_opaques.len());
        for ob in orig_opaques {
            let binds_slice = unsafe { slice(ob.p_binds, ob.bind_count) };
            let mut req_bits = None;
            let mut patched = Vec::with_capacity(binds_slice.len());
            for &b in binds_slice {
                let mut nb = b;
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    let bits = *req_bits.get_or_insert_with(|| {
                        let mut req = vk::MemoryRequirements::default();
                        unsafe { (d.fp.get_image_memory_requirements)(device, ob.image, &mut req) };
                        req.memory_type_bits
                    });
                    match sparse
                        .materialize_for_external_sparse(device, &d.fp, tier, b.memory, bits)
                    {
                        Ok(real) => nb.memory = real,
                        Err(e) => return e,
                    }
                }
                patched.push(nb);
            }
            opaque_binds.push(patched);
        }

        let mut img_binds = Vec::with_capacity(orig_imgs.len());
        for ib in orig_imgs {
            let binds_slice = unsafe { slice(ib.p_binds, ib.bind_count) };
            let mut req_bits = None;
            let mut patched = Vec::with_capacity(binds_slice.len());
            for &b in binds_slice {
                let mut nb = b;
                if crate::sparse::resource::is_vmem(b.memory.as_raw()) {
                    let bits = *req_bits.get_or_insert_with(|| {
                        let mut req = vk::MemoryRequirements::default();
                        unsafe { (d.fp.get_image_memory_requirements)(device, ib.image, &mut req) };
                        req.memory_type_bits
                    });
                    match sparse
                        .materialize_for_external_sparse(device, &d.fp, tier, b.memory, bits)
                    {
                        Ok(real) => nb.memory = real,
                        Err(e) => return e,
                    }
                }
                patched.push(nb);
            }
            img_binds.push(patched);
        }

        let buf_infos: Vec<vk::SparseBufferMemoryBindInfo<'_>> = orig_bufs
            .iter()
            .zip(buf_binds.iter())
            .map(|(orig, vec)| vk::SparseBufferMemoryBindInfo {
                buffer: orig.buffer,
                bind_count: u32::try_from(vec.len()).unwrap_or(0),
                p_binds: vec.as_ptr(),
                _marker: std::marker::PhantomData,
            })
            .collect();
        let opaque_infos: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = orig_opaques
            .iter()
            .zip(opaque_binds.iter())
            .map(|(orig, vec)| vk::SparseImageOpaqueMemoryBindInfo {
                image: orig.image,
                bind_count: u32::try_from(vec.len()).unwrap_or(0),
                p_binds: vec.as_ptr(),
                _marker: std::marker::PhantomData,
            })
            .collect();
        let img_infos: Vec<vk::SparseImageMemoryBindInfo<'_>> = orig_imgs
            .iter()
            .zip(img_binds.iter())
            .map(|(orig, vec)| vk::SparseImageMemoryBindInfo {
                image: orig.image,
                bind_count: u32::try_from(vec.len()).unwrap_or(0),
                p_binds: vec.as_ptr(),
                _marker: std::marker::PhantomData,
            })
            .collect();

        batches.push(PatchedBindBatch {
            _buf_binds: buf_binds,
            _opaque_binds: opaque_binds,
            _img_binds: img_binds,
            buf_infos,
            opaque_infos,
            img_infos,
        });
    }

    let mut top_infos: Vec<vk::BindSparseInfo<'_>> = Vec::with_capacity(infos.len());
    for (orig, b) in infos.iter().zip(batches.iter()) {
        let mut patched = *orig;
        patched.buffer_bind_count = u32::try_from(b.buf_infos.len()).unwrap_or(0);
        patched.p_buffer_binds = if b.buf_infos.is_empty() {
            std::ptr::null()
        } else {
            b.buf_infos.as_ptr()
        };
        patched.image_opaque_bind_count = u32::try_from(b.opaque_infos.len()).unwrap_or(0);
        patched.p_image_opaque_binds = if b.opaque_infos.is_empty() {
            std::ptr::null()
        } else {
            b.opaque_infos.as_ptr()
        };
        patched.image_bind_count = u32::try_from(b.img_infos.len()).unwrap_or(0);
        patched.p_image_binds = if b.img_infos.is_empty() {
            std::ptr::null()
        } else {
            b.img_infos.as_ptr()
        };
        top_infos.push(patched);
    }

    let _gate = sparse.submit_gate.lock();
    // SAFETY: `batches` and `top_infos` stay alive across `next`, and `submit_gate`
    // serializes queue access against `vkpager-migrate`.
    unsafe {
        next(
            queue,
            u32::try_from(top_infos.len()).unwrap_or(0),
            top_infos.as_ptr(),
            fence,
        )
    }
}

/// Hook for `vkQueueBindSparse` (serializes queue access against `vkpager-migrate`
/// and translates virtual `vmem` tile-pool handles for application-owned sparse resources).
///
/// # Safety
/// Called by the loader with valid Vulkan arguments.
pub unsafe extern "system" fn queue_bind_sparse(
    queue: vk::Queue,
    bind_info_count: u32,
    p_bind_info: *const vk::BindSparseInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(d) = device_data_for(queue) else {
        return ERR;
    };
    let Some(next) = (unsafe {
        d.track_next
            .get::<vk::PFN_vkQueueBindSparse>(Fn::QueueBindSparse)
    }) else {
        return ERR;
    };
    let infos = unsafe { slice(p_bind_info, bind_info_count) };
    let res = if let (Some(sparse), Some(tier)) = (&d.sparse, &d.tier) {
        let has_vmem = guard_opt(|| unsafe { bind_sparse_infos_have_vmem(infos) }).unwrap_or(false);
        let r = if has_vmem {
            guard_opt(|| unsafe {
                materialize_and_submit_app_sparse(&d, sparse, tier, next, queue, infos, fence)
            })
            .unwrap_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
        } else {
            let _gate = sparse.submit_gate.lock();
            unsafe { next(queue, bind_info_count, p_bind_info, fence) }
        };
        if r == vk::Result::ERROR_DEVICE_LOST {
            guard((), || sparse.watchdog.mark_device_lost("vkQueueBindSparse"));
        }
        r
    } else {
        unsafe { next(queue, bind_info_count, p_bind_info, fence) }
    };
    if let Some(t) = d.track.as_ref() {
        let start = Instant::now();
        if res == OK {
            guard((), || unsafe { record_app_sparse_binds(t, infos) });
        }
        t.add_time(start.elapsed());
    }
    res
}

table! {
    CreateBuffer => "vkCreateBuffer" => create_buffer,
    DestroyBuffer => "vkDestroyBuffer" => destroy_buffer,
    BindBufferMemory => "vkBindBufferMemory" => bind_buffer_memory,
    BindBufferMemory2 => "vkBindBufferMemory2" => bind_buffer_memory2,
    BindBufferMemory2KHR => "vkBindBufferMemory2KHR" => bind_buffer_memory2_khr,
    GetBufferDeviceAddress => "vkGetBufferDeviceAddress" => get_buffer_device_address,
    GetBufferDeviceAddressKHR => "vkGetBufferDeviceAddressKHR" => get_buffer_device_address_khr,
    CreateImage => "vkCreateImage" => create_image,
    DestroyImage => "vkDestroyImage" => destroy_image,
    BindImageMemory => "vkBindImageMemory" => bind_image_memory,
    BindImageMemory2 => "vkBindImageMemory2" => bind_image_memory2,
    BindImageMemory2KHR => "vkBindImageMemory2KHR" => bind_image_memory2_khr,
    CreateImageView => "vkCreateImageView" => create_image_view,
    DestroyImageView => "vkDestroyImageView" => destroy_image_view,
    CreateBufferView => "vkCreateBufferView" => create_buffer_view,
    DestroyBufferView => "vkDestroyBufferView" => destroy_buffer_view,
    CreateFramebuffer => "vkCreateFramebuffer" => create_framebuffer,
    DestroyFramebuffer => "vkDestroyFramebuffer" => destroy_framebuffer,
    CreateRenderPass => "vkCreateRenderPass" => create_render_pass,
    CreateRenderPass2 => "vkCreateRenderPass2" => create_render_pass2,
    CreateRenderPass2KHR => "vkCreateRenderPass2KHR" => create_render_pass2_khr,
    DestroyRenderPass => "vkDestroyRenderPass" => destroy_render_pass,
    AllocateDescriptorSets => "vkAllocateDescriptorSets" => allocate_descriptor_sets,
    FreeDescriptorSets => "vkFreeDescriptorSets" => free_descriptor_sets,
    ResetDescriptorPool => "vkResetDescriptorPool" => reset_descriptor_pool,
    DestroyDescriptorPool => "vkDestroyDescriptorPool" => destroy_descriptor_pool,
    UpdateDescriptorSets => "vkUpdateDescriptorSets" => update_descriptor_sets,
    CreateDescriptorUpdateTemplate => "vkCreateDescriptorUpdateTemplate" => create_descriptor_update_template,
    CreateDescriptorUpdateTemplateKHR => "vkCreateDescriptorUpdateTemplateKHR" => create_descriptor_update_template_khr,
    DestroyDescriptorUpdateTemplate => "vkDestroyDescriptorUpdateTemplate" => destroy_descriptor_update_template,
    DestroyDescriptorUpdateTemplateKHR => "vkDestroyDescriptorUpdateTemplateKHR" => destroy_descriptor_update_template_khr,
    UpdateDescriptorSetWithTemplate => "vkUpdateDescriptorSetWithTemplate" => update_descriptor_set_with_template,
    UpdateDescriptorSetWithTemplateKHR => "vkUpdateDescriptorSetWithTemplateKHR" => update_descriptor_set_with_template_khr,
    AllocateCommandBuffers => "vkAllocateCommandBuffers" => allocate_command_buffers,
    FreeCommandBuffers => "vkFreeCommandBuffers" => free_command_buffers,
    ResetCommandBuffer => "vkResetCommandBuffer" => reset_command_buffer,
    BeginCommandBuffer => "vkBeginCommandBuffer" => begin_command_buffer,
    ResetCommandPool => "vkResetCommandPool" => reset_command_pool,
    DestroyCommandPool => "vkDestroyCommandPool" => destroy_command_pool,
    CmdBindDescriptorSets => "vkCmdBindDescriptorSets" => cmd_bind_descriptor_sets,
    CmdPushDescriptorSet => "vkCmdPushDescriptorSet" => cmd_push_descriptor_set,
    CmdPushDescriptorSetKHR => "vkCmdPushDescriptorSetKHR" => cmd_push_descriptor_set_khr,
    CmdPushDescriptorSetWithTemplate => "vkCmdPushDescriptorSetWithTemplate" => cmd_push_descriptor_set_with_template,
    CmdPushDescriptorSetWithTemplateKHR => "vkCmdPushDescriptorSetWithTemplateKHR" => cmd_push_descriptor_set_with_template_khr,
    CmdBindDescriptorBuffersEXT => "vkCmdBindDescriptorBuffersEXT" => cmd_bind_descriptor_buffers_ext,
    GetDescriptorEXT => "vkGetDescriptorEXT" => get_descriptor_ext,
    CmdBindResourceHeapEXT => "vkCmdBindResourceHeapEXT" => cmd_bind_resource_heap_ext,
    WriteResourceDescriptorsEXT => "vkWriteResourceDescriptorsEXT" => write_resource_descriptors_ext,
    CreateAccelerationStructureKHR => "vkCreateAccelerationStructureKHR" => create_acceleration_structure_khr,
    DestroyAccelerationStructureKHR => "vkDestroyAccelerationStructureKHR" => destroy_acceleration_structure_khr,
    CmdBuildAccelerationStructuresKHR => "vkCmdBuildAccelerationStructuresKHR" => cmd_build_acceleration_structures_khr,
    CmdBindVertexBuffers => "vkCmdBindVertexBuffers" => cmd_bind_vertex_buffers,
    CmdBindVertexBuffers2 => "vkCmdBindVertexBuffers2" => cmd_bind_vertex_buffers2,
    CmdBindIndexBuffer => "vkCmdBindIndexBuffer" => cmd_bind_index_buffer,
    CmdCopyBuffer => "vkCmdCopyBuffer" => cmd_copy_buffer,
    CmdCopyImage => "vkCmdCopyImage" => cmd_copy_image,
    CmdCopyBufferToImage => "vkCmdCopyBufferToImage" => cmd_copy_buffer_to_image,
    CmdCopyImageToBuffer => "vkCmdCopyImageToBuffer" => cmd_copy_image_to_buffer,
    CmdBlitImage => "vkCmdBlitImage" => cmd_blit_image,
    CmdResolveImage => "vkCmdResolveImage" => cmd_resolve_image,
    CmdClearColorImage => "vkCmdClearColorImage" => cmd_clear_color_image,
    CmdClearDepthStencilImage => "vkCmdClearDepthStencilImage" => cmd_clear_depth_stencil_image,
    CmdFillBuffer => "vkCmdFillBuffer" => cmd_fill_buffer,
    CmdUpdateBuffer => "vkCmdUpdateBuffer" => cmd_update_buffer,
    CmdCopyBuffer2 => "vkCmdCopyBuffer2" => cmd_copy_buffer2,
    CmdCopyBuffer2KHR => "vkCmdCopyBuffer2KHR" => cmd_copy_buffer2_khr,
    CmdCopyImage2 => "vkCmdCopyImage2" => cmd_copy_image2,
    CmdCopyImage2KHR => "vkCmdCopyImage2KHR" => cmd_copy_image2_khr,
    CmdCopyBufferToImage2 => "vkCmdCopyBufferToImage2" => cmd_copy_buffer_to_image2,
    CmdCopyBufferToImage2KHR => "vkCmdCopyBufferToImage2KHR" => cmd_copy_buffer_to_image2_khr,
    CmdCopyImageToBuffer2 => "vkCmdCopyImageToBuffer2" => cmd_copy_image_to_buffer2,
    CmdCopyImageToBuffer2KHR => "vkCmdCopyImageToBuffer2KHR" => cmd_copy_image_to_buffer2_khr,
    CmdBlitImage2 => "vkCmdBlitImage2" => cmd_blit_image2,
    CmdBlitImage2KHR => "vkCmdBlitImage2KHR" => cmd_blit_image2_khr,
    CmdResolveImage2 => "vkCmdResolveImage2" => cmd_resolve_image2,
    CmdResolveImage2KHR => "vkCmdResolveImage2KHR" => cmd_resolve_image2_khr,
    CmdDrawIndirect => "vkCmdDrawIndirect" => cmd_draw_indirect,
    CmdDrawIndexedIndirect => "vkCmdDrawIndexedIndirect" => cmd_draw_indexed_indirect,
    CmdDispatchIndirect => "vkCmdDispatchIndirect" => cmd_dispatch_indirect,
    CmdDrawIndirectCount => "vkCmdDrawIndirectCount" => cmd_draw_indirect_count,
    CmdDrawIndirectCountKHR => "vkCmdDrawIndirectCountKHR" => cmd_draw_indirect_count_khr,
    CmdDrawIndexedIndirectCount => "vkCmdDrawIndexedIndirectCount" => cmd_draw_indexed_indirect_count,
    CmdDrawIndexedIndirectCountKHR => "vkCmdDrawIndexedIndirectCountKHR" => cmd_draw_indexed_indirect_count_khr,
    CmdBeginRenderPass => "vkCmdBeginRenderPass" => cmd_begin_render_pass,
    CmdBeginRenderPass2 => "vkCmdBeginRenderPass2" => cmd_begin_render_pass2,
    CmdBeginRenderPass2KHR => "vkCmdBeginRenderPass2KHR" => cmd_begin_render_pass2_khr,
    CmdEndRenderPass => "vkCmdEndRenderPass" => cmd_end_render_pass,
    CmdEndRenderPass2 => "vkCmdEndRenderPass2" => cmd_end_render_pass2,
    CmdEndRenderPass2KHR => "vkCmdEndRenderPass2KHR" => cmd_end_render_pass2_khr,
    CmdBeginRendering => "vkCmdBeginRendering" => cmd_begin_rendering,
    CmdBeginRenderingKHR => "vkCmdBeginRenderingKHR" => cmd_begin_rendering_khr,
    CmdExecuteCommands => "vkCmdExecuteCommands" => cmd_execute_commands,
    CmdPipelineBarrier => "vkCmdPipelineBarrier" => cmd_pipeline_barrier,
    CmdPipelineBarrier2 => "vkCmdPipelineBarrier2" => cmd_pipeline_barrier2,
    CmdPipelineBarrier2KHR => "vkCmdPipelineBarrier2KHR" => cmd_pipeline_barrier2_khr,
    CmdWaitEvents => "vkCmdWaitEvents" => cmd_wait_events,
    CmdWaitEvents2 => "vkCmdWaitEvents2" => cmd_wait_events2,
    CmdWaitEvents2KHR => "vkCmdWaitEvents2KHR" => cmd_wait_events2_khr,
    QueueSubmit => "vkQueueSubmit" => queue_submit,
    QueueSubmit2 => "vkQueueSubmit2" => queue_submit2,
    QueueSubmit2KHR => "vkQueueSubmit2KHR" => queue_submit2_khr,
    QueueBindSparse => "vkQueueBindSparse" => queue_bind_sparse,
}

#[allow(dead_code)]
fn _assert_cstr(_: &CStr) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_descriptor_template_resolves_buffer_and_image_refs() {
        let track = Track::new(None);
        track.tracker.on_allocate(100, 4096, false);
        track.tracker.on_allocate(200, 4096, false);
        track.tracker.create_buffer(10, 0x80, false);
        track.tracker.bind_buffer(10, 100);
        track.tracker.create_image(20, 0x4, false);
        track.tracker.bind_image(20, 200);
        track.tracker.create_view(30, Ref::Image(20));
        track.tracker.alloc_cmds(1, &[50]);

        #[repr(C)]
        struct PushData {
            buf: vk::DescriptorBufferInfo,
            img: vk::DescriptorImageInfo,
        }
        let entries = vec![
            TemplateEntry {
                binding: 0,
                element: 0,
                count: 1,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER.as_raw(),
                offset: 0,
                stride: std::mem::size_of::<vk::DescriptorBufferInfo>(),
            },
            TemplateEntry {
                binding: 1,
                element: 0,
                count: 1,
                descriptor_type: vk::DescriptorType::SAMPLED_IMAGE.as_raw(),
                offset: std::mem::size_of::<vk::DescriptorBufferInfo>(),
                stride: std::mem::size_of::<vk::DescriptorImageInfo>(),
            },
        ];
        track.tracker.create_template(77, entries);
        let payload = PushData {
            buf: vk::DescriptorBufferInfo::default()
                .buffer(vk::Buffer::from_raw(10))
                .range(4096),
            img: vk::DescriptorImageInfo::default().image_view(vk::ImageView::from_raw(30)),
        };
        // SAFETY: `payload` matches `entries`.
        unsafe { apply_push_template(&track, 50, 77, std::ptr::from_ref(&payload).cast()) };
        let access = track.tracker.submit(&[50]);
        assert_eq!(access.buffers, vec![10]);
        assert_eq!(access.images, vec![20]);
        let mems: Vec<u64> = access.memories.iter().map(|m| m.handle).collect();
        assert_eq!(mems, vec![100, 200]);
    }

    #[test]
    fn detects_descriptor_heap_inheritance_and_vmem_in_sparse_binds() {
        let heap_bind = BindHeapInfoEXT {
            s_type: vk::StructureType::from_raw(1_000_135_003),
            p_next: std::ptr::null(),
            heap_range: DeviceAddressRangeEXT {
                address: 0x1000_0000,
                size: 65_536,
            },
            reserved_range_offset: 0,
            reserved_range_size: 4096,
        };
        let dh_inh = CommandBufferInheritanceDescriptorHeapInfoEXT {
            s_type: STYPE_CMD_INHERITANCE_DESCRIPTOR_HEAP_INFO_EXT,
            p_next: std::ptr::null(),
            p_sampler_heap_bind_info: std::ptr::null(),
            p_resource_heap_bind_info: std::ptr::from_ref(&heap_bind),
        };
        let inh = vk::CommandBufferInheritanceInfo {
            p_next: std::ptr::from_ref(&dh_inh).cast(),
            ..Default::default()
        };
        let begin = vk::CommandBufferBeginInfo::default().inheritance_info(&inh);
        // SAFETY: valid stack chain matching `VkCommandBufferBeginInfo`.
        assert!(unsafe { cmd_inherits_descriptor_heap(&begin) });

        let vmem = crate::sparse::resource::make_vmem_handle(7);
        let real_mem = vk::DeviceMemory::from_raw(0x1234);
        let binds_real = [vk::SparseMemoryBind {
            resource_offset: 0,
            size: 65_536,
            memory: real_mem,
            memory_offset: 0,
            flags: vk::SparseMemoryBindFlags::empty(),
        }];
        let buf_info_real = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(vk::Buffer::from_raw(1))
            .binds(&binds_real)];
        let info_real = [vk::BindSparseInfo::default().buffer_binds(&buf_info_real)];
        // SAFETY: valid slices.
        assert!(!unsafe { bind_sparse_infos_have_vmem(&info_real) });

        let binds_vmem = [vk::SparseMemoryBind {
            resource_offset: 0,
            size: 65_536,
            memory: vmem,
            memory_offset: 0,
            flags: vk::SparseMemoryBindFlags::empty(),
        }];
        let opaque_info = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(vk::Image::from_raw(2))
            .binds(&binds_vmem)];
        let info_vmem = [vk::BindSparseInfo::default().image_opaque_binds(&opaque_info)];
        // SAFETY: valid slices.
        assert!(unsafe { bind_sparse_infos_have_vmem(&info_vmem) });
    }
}

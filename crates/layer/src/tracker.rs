//! Resource tracking and per-submit usage inference.
//!
//! Pure bookkeeping over raw Vulkan handles (`u64`); no driver calls, so it is
//! unit-tested without a GPU. Hooks in `track.rs` feed it.
//!
//! The usage signal is "which `VkDeviceMemory` objects does this submit
//! reference", derived from descriptor sets, vertex/index/indirect buffers,
//! attachments and transfers recorded in the submit's command buffers.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};
use vkpager_core::ResourceClass;

/// Something a command buffer or descriptor set can reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ref {
    /// `VkBuffer`.
    Buffer(u64),
    /// `VkImage`.
    Image(u64),
    /// `VkImageView`.
    ImageView(u64),
    /// `VkBufferView`.
    BufferView(u64),
    /// `VkDescriptorSet`.
    Set(u64),
    /// Secondary `VkCommandBuffer` executed by a primary one.
    Secondary(u64),
}

/// Entry of a descriptor update template, reduced to what tracking needs.
#[derive(Debug, Clone, Copy)]
pub struct TemplateEntry {
    /// Destination binding.
    pub binding: u32,
    /// First destination array element.
    pub element: u32,
    /// Number of descriptors.
    pub count: u32,
    /// Raw `VkDescriptorType`.
    pub descriptor_type: i32,
    /// Byte offset of the first descriptor in the user data.
    pub offset: usize,
    /// Byte stride between descriptors.
    pub stride: usize,
}

struct Res {
    memory: AtomicU64,
    pinned: AtomicBool,
    class: ResourceClass,
}

struct MemInfo {
    size: u64,
    class: Option<ResourceClass>,
    last_serial: u64,
    uses: u64,
    announced: bool,
    demoted: bool,
}

/// One subresource layout (and optional queue-family ownership) transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutTransition {
    /// Raw `VkImage` handle.
    pub image: u64,
    /// First affected mip level.
    pub base_mip: u32,
    /// Number of mip levels (`u32::MAX` = `VK_REMAINING_MIP_LEVELS`).
    pub level_count: u32,
    /// First affected array layer.
    pub base_layer: u32,
    /// Number of array layers (`u32::MAX` = `VK_REMAINING_ARRAY_LAYERS`).
    pub layer_count: u32,
    /// Raw destination `VkImageLayout`.
    pub new_layout: i32,
    /// Raw `dstQueueFamilyIndex` (`u32::MAX` = `VK_QUEUE_FAMILY_IGNORED`).
    pub dst_queue_family: u32,
}

/// Subresource range of a `VkImageView`, used to apply render-pass `finalLayout` transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageViewRange {
    /// Raw `VkImage` handle.
    pub image: u64,
    /// First mip level.
    pub base_mip: u32,
    /// Number of mip levels (`u32::MAX` = `VK_REMAINING_MIP_LEVELS`).
    pub level_count: u32,
    /// First array layer.
    pub base_layer: u32,
    /// Number of array layers (`u32::MAX` = `VK_REMAINING_ARRAY_LAYERS`).
    pub layer_count: u32,
}

#[derive(Default)]
struct CmdRec {
    refs: Vec<Ref>,
    image_layouts: Vec<LayoutTransition>,
    pending_pass_layouts: Vec<LayoutTransition>,
    uses_descriptor_buffer: bool,
}

#[derive(Default)]
struct SetRec {
    contents: HashMap<u64, Ref>,
}

/// One memory object referenced by a submit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemUse {
    /// `VkDeviceMemory` handle.
    pub handle: u64,
    /// Allocation size in bytes.
    pub size: u64,
    /// Strongest class of any resource bound to it.
    pub class: ResourceClass,
    /// True the first time this memory shows up in any submit.
    pub first_seen: bool,
}

/// Result of processing one queue submit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmitAccess {
    /// Submit serial, starting at 1.
    pub serial: u64,
    /// Referenced memory, sorted by handle.
    pub memories: Vec<MemUse>,
    /// Referenced `VkBuffer` handles, sorted and deduplicated.
    pub buffers: Vec<u64>,
    /// Referenced `VkImage` handles, sorted and deduplicated.
    pub images: Vec<u64>,
    /// Ordered subresource layout and queue-family transitions recorded in the submit.
    pub image_layouts: Vec<LayoutTransition>,
    /// True if any command buffer in this submit bound a descriptor buffer.
    pub uses_descriptor_buffer: bool,
    /// Dynamic `VK_EXT_memory_priority` updates: `(raw_memory, is_hot)` where
    /// `false` demotes a cold `Texture` heap to `0.0` and `true` restores `0.3`.
    pub priority_updates: Vec<(u64, bool)>,
}

/// Point-in-time view of one memory object.
#[derive(Debug, Clone, Copy)]
pub struct MemSnapshot {
    /// `VkDeviceMemory` handle.
    pub handle: u64,
    /// Size in bytes.
    pub size: u64,
    /// Strongest class, if any resource is bound.
    pub class: Option<ResourceClass>,
    /// Serial of the latest referencing submit (0 = never).
    pub last_serial: u64,
}

fn strength(c: ResourceClass) -> u8 {
    match c {
        ResourceClass::Pinned => 4,
        ResourceClass::RenderTarget => 3,
        ResourceClass::GeometryBuffer => 2,
        ResourceClass::Texture => 1,
        ResourceClass::Staging => 0,
    }
}

fn stronger(a: Option<ResourceClass>, b: ResourceClass) -> ResourceClass {
    match a {
        Some(a) if strength(a) >= strength(b) => a,
        _ => b,
    }
}

const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
const BUFFER_USAGE_SHADER_BINDING_TABLE_KHR: u32 = 0x0400;
const BUFFER_USAGE_SHADER_DEVICE_ADDRESS: u32 = 0x2_0000;
const BUFFER_USAGE_ACCEL_BUILD_INPUT_KHR: u32 = 0x8_0000;
const BUFFER_USAGE_ACCEL_STORAGE_KHR: u32 = 0x10_0000;
const BUFFER_USAGE_SAMPLER_DESC_BUF_EXT: u32 = 0x20_0000;
const BUFFER_USAGE_RESOURCE_DESC_BUF_EXT: u32 = 0x40_0000;
const BUFFER_USAGE_PUSH_DESC_BUF_EXT: u32 = 0x0400_0000;
const BUFFER_USAGE_DESCRIPTOR_HEAP_EXT: u32 = 0x1000_0000;
const BUFFER_USAGE_PINNED_MASK: u32 = BUFFER_USAGE_SHADER_DEVICE_ADDRESS
    | BUFFER_USAGE_SHADER_BINDING_TABLE_KHR
    | BUFFER_USAGE_ACCEL_BUILD_INPUT_KHR
    | BUFFER_USAGE_ACCEL_STORAGE_KHR
    | BUFFER_USAGE_SAMPLER_DESC_BUF_EXT
    | BUFFER_USAGE_RESOURCE_DESC_BUF_EXT
    | BUFFER_USAGE_PUSH_DESC_BUF_EXT
    | BUFFER_USAGE_DESCRIPTOR_HEAP_EXT;
const IMAGE_USAGE_ATTACHMENT_MASK: u32 = 0x10 | 0x20 | 0x40 | 0x80;
const MAX_SECONDARY_DEPTH: usize = 4;

/// Class of a buffer by usage; `Pinned` for device-address and ray-tracing BVH/SBT buffers.
fn buffer_class(usage: u32) -> ResourceClass {
    if usage & BUFFER_USAGE_PINNED_MASK != 0 {
        ResourceClass::Pinned
    } else if usage == BUFFER_USAGE_TRANSFER_SRC {
        ResourceClass::Staging
    } else {
        ResourceClass::GeometryBuffer
    }
}

fn image_class(usage: u32) -> ResourceClass {
    if usage & IMAGE_USAGE_ATTACHMENT_MASK != 0 {
        ResourceClass::RenderTarget
    } else {
        ResourceClass::Texture
    }
}

/// All tracked objects of one device.
#[derive(Default)]
pub struct Tracker {
    buffers: RwLock<HashMap<u64, Res>>,
    images: RwLock<HashMap<u64, Res>>,
    views: RwLock<HashMap<u64, Ref>>,
    image_view_ranges: RwLock<HashMap<u64, ImageViewRange>>,
    framebuffers: RwLock<HashMap<u64, Vec<u64>>>,
    render_passes: RwLock<HashMap<u64, Vec<i32>>>,
    accel_structs: RwLock<HashMap<u64, u64>>,
    sets: RwLock<HashMap<u64, Mutex<SetRec>>>,
    pool_sets: Mutex<HashMap<u64, Vec<u64>>>,
    templates: RwLock<HashMap<u64, Vec<TemplateEntry>>>,
    cmds: RwLock<HashMap<u64, Mutex<CmdRec>>>,
    pool_cmds: Mutex<HashMap<u64, Vec<u64>>>,
    memories: Mutex<HashMap<u64, MemInfo>>,
    serial: AtomicU64,
}

impl Tracker {
    /// Registers a memory allocation; `pinned` for external/device-address memory.
    pub fn on_allocate(&self, memory: u64, size: u64, pinned: bool) {
        self.memories.lock().insert(
            memory,
            MemInfo {
                size,
                class: pinned.then_some(ResourceClass::Pinned),
                last_serial: 0,
                uses: 0,
                announced: false,
                demoted: false,
            },
        );
    }

    /// Forgets a freed allocation.
    pub fn on_free(&self, memory: u64) {
        self.memories.lock().remove(&memory);
    }

    /// Whether the memory had been announced (referenced by a submit).
    pub fn was_announced(&self, memory: u64) -> bool {
        self.memories
            .lock()
            .get(&memory)
            .is_some_and(|m| m.announced)
    }

    fn strengthen(&self, memory: u64, class: ResourceClass) -> Option<ResourceClass> {
        let mut memories = self.memories.lock();
        let m = memories.get_mut(&memory)?;
        let next = stronger(m.class, class);
        if m.class == Some(next) {
            return None;
        }
        m.class = Some(next);
        Some(next)
    }

    /// Maps a [`ResourceClass`] to a `VK_EXT_memory_priority` residency priority
    /// in `[0.0, 1.0]` so the GPU driver keeps critical RT / Render Target
    /// heaps locked in VRAM and pages cold sampled textures first.
    #[must_use]
    pub const fn memory_priority_for_class(class: ResourceClass) -> f32 {
        match class {
            ResourceClass::Pinned | ResourceClass::RenderTarget => 1.0,
            ResourceClass::GeometryBuffer => 0.8,
            ResourceClass::Texture => 0.3,
            ResourceClass::Staging => 0.0,
        }
    }

    // ---- buffers and images -------------------------------------------------

    /// Registers a buffer. `pinned` for external memory.
    pub fn create_buffer(&self, buffer: u64, usage: u32, pinned: bool) {
        let class = buffer_class(usage);
        self.buffers.write().insert(
            buffer,
            Res {
                memory: AtomicU64::new(0),
                pinned: AtomicBool::new(pinned || class == ResourceClass::Pinned),
                class,
            },
        );
    }

    /// Forgets a buffer.
    pub fn destroy_buffer(&self, buffer: u64) {
        self.buffers.write().remove(&buffer);
    }

    /// Records the memory a buffer is bound to, returning the new effective
    /// `ResourceClass` of `memory` when it changes (for `VK_EXT_memory_priority`).
    pub fn bind_buffer(&self, buffer: u64, memory: u64) -> Option<ResourceClass> {
        let class = {
            let buffers = self.buffers.read();
            let r = buffers.get(&buffer)?;
            r.memory.store(memory, Ordering::Relaxed);
            effective_class(r)
        };
        self.strengthen(memory, class)
    }

    /// Pins a buffer (its device address was taken): raw pointers are unobservable.
    pub fn pin_buffer(&self, buffer: u64) {
        let memory = {
            let buffers = self.buffers.read();
            let Some(r) = buffers.get(&buffer) else {
                return;
            };
            r.pinned.store(true, Ordering::Relaxed);
            r.memory.load(Ordering::Relaxed)
        };
        if memory != 0 {
            self.strengthen(memory, ResourceClass::Pinned);
        }
    }

    /// Registers an image. `pinned` for external memory or DRM modifiers.
    pub fn create_image(&self, image: u64, usage: u32, pinned: bool) {
        self.images.write().insert(
            image,
            Res {
                memory: AtomicU64::new(0),
                pinned: AtomicBool::new(pinned),
                class: image_class(usage),
            },
        );
    }

    /// Forgets an image.
    pub fn destroy_image(&self, image: u64) {
        self.images.write().remove(&image);
    }

    /// Records the memory an image is bound to, returning the new effective
    /// `ResourceClass` of `memory` when it changes (for `VK_EXT_memory_priority`).
    pub fn bind_image(&self, image: u64, memory: u64) -> Option<ResourceClass> {
        let class = {
            let images = self.images.read();
            let r = images.get(&image)?;
            r.memory.store(memory, Ordering::Relaxed);
            effective_class(r)
        };
        self.strengthen(memory, class)
    }

    // ---- views, framebuffers -------------------------------------------------

    /// Registers an image or buffer view and what it looks at.
    pub fn create_view(&self, view: u64, target: Ref) {
        self.views.write().insert(view, target);
    }

    /// Registers an image view's subresource range for render-pass layout tracking.
    pub fn create_image_view_range(&self, view: u64, range: ImageViewRange) {
        self.image_view_ranges.write().insert(view, range);
    }

    /// Returns the subresource range of an image view, if known.
    pub fn image_view_range(&self, view: u64) -> Option<ImageViewRange> {
        self.image_view_ranges.read().get(&view).copied()
    }

    /// Forgets a view.
    pub fn destroy_view(&self, view: u64) {
        self.views.write().remove(&view);
        self.image_view_ranges.write().remove(&view);
    }

    /// Registers a framebuffer's attachment views.
    pub fn create_framebuffer(&self, fb: u64, views: Vec<u64>) {
        self.framebuffers.write().insert(fb, views);
    }

    /// Forgets a framebuffer.
    pub fn destroy_framebuffer(&self, fb: u64) {
        self.framebuffers.write().remove(&fb);
    }

    /// Attachment views of a framebuffer, if known.
    pub fn framebuffer_views(&self, fb: u64) -> Vec<u64> {
        self.framebuffers
            .read()
            .get(&fb)
            .cloned()
            .unwrap_or_default()
    }

    /// Registers a render pass's per-attachment `finalLayout` raw values.
    pub fn create_render_pass(&self, pass: u64, final_layouts: Vec<i32>) {
        self.render_passes.write().insert(pass, final_layouts);
    }

    /// Forgets a render pass.
    pub fn destroy_render_pass(&self, pass: u64) {
        self.render_passes.write().remove(&pass);
    }

    /// Registers a `VkAccelerationStructureKHR` and pins its backing `VkBuffer`.
    pub fn create_accel_struct(&self, accel: u64, buffer: u64) {
        if buffer != 0 {
            self.pin_buffer(buffer);
            self.accel_structs.write().insert(accel, buffer);
        }
    }

    /// Forgets a destroyed `VkAccelerationStructureKHR`.
    pub fn destroy_accel_struct(&self, accel: u64) {
        self.accel_structs.write().remove(&accel);
    }

    /// Backing `VkBuffer` of a `VkAccelerationStructureKHR`, if known.
    #[must_use]
    pub fn accel_struct_buffer(&self, accel: u64) -> Option<u64> {
        self.accel_structs.read().get(&accel).copied()
    }

    /// Per-attachment `finalLayout` raw values of a render pass, if known.
    pub fn render_pass_final_layouts(&self, pass: u64) -> Vec<i32> {
        self.render_passes
            .read()
            .get(&pass)
            .cloned()
            .unwrap_or_default()
    }

    // ---- descriptor sets -----------------------------------------------------

    /// Registers freshly allocated (empty) descriptor sets of `pool`.
    pub fn alloc_sets(&self, pool: u64, sets: &[u64]) {
        let mut map = self.sets.write();
        for &s in sets {
            map.insert(s, Mutex::new(SetRec::default()));
        }
        self.pool_sets
            .lock()
            .entry(pool)
            .or_default()
            .extend_from_slice(sets);
    }

    /// Forgets individually freed sets.
    pub fn free_sets(&self, pool: u64, sets: &[u64]) {
        let mut map = self.sets.write();
        for s in sets {
            map.remove(s);
        }
        if let Some(v) = self.pool_sets.lock().get_mut(&pool) {
            v.retain(|s| !sets.contains(s));
        }
    }

    /// Forgets every set of `pool` (pool reset or destroy).
    pub fn reset_pool_sets(&self, pool: u64) {
        let sets = self.pool_sets.lock().remove(&pool).unwrap_or_default();
        let mut map = self.sets.write();
        for s in sets {
            map.remove(&s);
        }
    }

    /// Writes one descriptor; `None` clears it (null handle).
    pub fn write_descriptor(&self, set: u64, binding: u32, element: u32, target: Option<Ref>) {
        let sets = self.sets.read();
        let Some(rec) = sets.get(&set) else { return };
        let key = (u64::from(binding) << 32) | u64::from(element);
        let mut rec = rec.lock();
        match target {
            Some(t) => {
                rec.contents.insert(key, t);
            }
            None => {
                rec.contents.remove(&key);
            }
        }
    }

    /// Copies `count` descriptors between sets.
    pub fn copy_descriptors(&self, src: (u64, u32, u32), dst: (u64, u32, u32), count: u32) {
        let copied: Vec<(u32, Option<Ref>)> = {
            let sets = self.sets.read();
            let Some(rec) = sets.get(&src.0) else { return };
            let rec = rec.lock();
            (0..count)
                .map(|i| {
                    let key = (u64::from(src.1) << 32) | u64::from(src.2 + i);
                    (i, rec.contents.get(&key).copied())
                })
                .collect()
        };
        for (i, t) in copied {
            self.write_descriptor(dst.0, dst.1, dst.2 + i, t);
        }
    }

    /// Registers an update template.
    pub fn create_template(&self, template: u64, entries: Vec<TemplateEntry>) {
        self.templates.write().insert(template, entries);
    }

    /// Forgets an update template.
    pub fn destroy_template(&self, template: u64) {
        self.templates.write().remove(&template);
    }

    /// Entries of a template, if known.
    pub fn template_entries(&self, template: u64) -> Vec<TemplateEntry> {
        self.templates
            .read()
            .get(&template)
            .cloned()
            .unwrap_or_default()
    }

    // ---- command buffers -----------------------------------------------------

    /// Registers command buffers allocated from `pool`.
    pub fn alloc_cmds(&self, pool: u64, cmds: &[u64]) {
        let mut map = self.cmds.write();
        for &c in cmds {
            map.insert(c, Mutex::new(CmdRec::default()));
        }
        self.pool_cmds
            .lock()
            .entry(pool)
            .or_default()
            .extend_from_slice(cmds);
    }

    /// Forgets freed command buffers.
    pub fn free_cmds(&self, pool: u64, cmds: &[u64]) {
        let mut map = self.cmds.write();
        for c in cmds {
            map.remove(c);
        }
        if let Some(v) = self.pool_cmds.lock().get_mut(&pool) {
            v.retain(|c| !cmds.contains(c));
        }
    }

    /// Forgets every command buffer of a destroyed pool.
    pub fn destroy_pool_cmds(&self, pool: u64) {
        let cmds = self.pool_cmds.lock().remove(&pool).unwrap_or_default();
        let mut map = self.cmds.write();
        for c in cmds {
            map.remove(&c);
        }
    }

    /// Clears recorded references (begin/reset of a command buffer).
    pub fn reset_cmd(&self, cmd: u64) {
        if let Some(rec) = self.cmds.read().get(&cmd) {
            let mut rec = rec.lock();
            rec.refs.clear();
            rec.image_layouts.clear();
            rec.pending_pass_layouts.clear();
            rec.uses_descriptor_buffer = false;
        }
    }

    /// Clears the references of every command buffer in `pool`.
    pub fn reset_pool(&self, pool: u64) {
        let cmds = self
            .pool_cmds
            .lock()
            .get(&pool)
            .cloned()
            .unwrap_or_default();
        for c in cmds {
            self.reset_cmd(c);
        }
    }

    /// Records that `cmd` references `r`.
    pub fn cmd_ref(&self, cmd: u64, r: Ref) {
        if let Some(rec) = self.cmds.read().get(&cmd) {
            let mut rec = rec.lock();
            // Consecutive repeats (re-binding the same set per draw) are common.
            if rec.refs.last() != Some(&r) {
                rec.refs.push(r);
            }
        }
    }

    /// Marks `cmd` as having bound a `VK_EXT_descriptor_buffer`.
    pub fn cmd_uses_descriptor_buffer(&self, cmd: u64) {
        if let Some(rec) = self.cmds.read().get(&cmd) {
            rec.lock().uses_descriptor_buffer = true;
        }
    }

    /// Records a subresource layout / queue-family transition inside `cmd`.
    /// Pure `VK_IMAGE_LAYOUT_UNDEFINED` (0) transitions with ignored queue
    /// family are ignored.
    pub fn cmd_image_layout(&self, cmd: u64, transition: LayoutTransition) {
        if transition.image == 0
            || (transition.new_layout == 0 && transition.dst_queue_family == u32::MAX)
        {
            return;
        }
        if let Some(rec) = self.cmds.read().get(&cmd) {
            let mut rec = rec.lock();
            if rec.image_layouts.last() != Some(&transition) {
                rec.image_layouts.push(transition);
            }
        }
    }

    /// Stashes the `finalLayout` transitions for the active render pass in `cmd`;
    /// they are flushed in order when `vkCmdEndRenderPass(2)` is recorded.
    pub fn cmd_begin_pass_layouts(&self, cmd: u64, transitions: Vec<LayoutTransition>) {
        if let Some(rec) = self.cmds.read().get(&cmd) {
            rec.lock().pending_pass_layouts = transitions;
        }
    }

    /// Flushes stashed render-pass `finalLayout` transitions at `vkCmdEndRenderPass(2)`.
    pub fn cmd_end_pass_layouts(&self, cmd: u64) {
        if let Some(rec) = self.cmds.read().get(&cmd) {
            let mut rec = rec.lock();
            let pending = std::mem::take(&mut rec.pending_pass_layouts);
            for tr in pending {
                if tr.image == 0 || (tr.new_layout == 0 && tr.dst_queue_family == u32::MAX) {
                    continue;
                }
                if rec.image_layouts.last() != Some(&tr) {
                    rec.image_layouts.push(tr);
                }
            }
        }
    }

    // ---- submits -------------------------------------------------------------

    /// Resolves what the command buffers of one `vkQueueSubmit` reference and
    /// advances the submit serial.
    pub fn submit(&self, cmds: &[u64]) -> SubmitAccess {
        let serial = self.serial.fetch_add(1, Ordering::Relaxed) + 1;
        let mut mems = HashSet::new();
        let mut buffers = HashSet::new();
        let mut images = HashSet::new();
        let mut image_layouts = Vec::new();
        let mut uses_descriptor_buffer = false;
        let mut visited = HashSet::new();
        for &c in cmds {
            self.collect_cmd(
                c,
                &mut mems,
                &mut buffers,
                &mut images,
                &mut image_layouts,
                &mut uses_descriptor_buffer,
                &mut visited,
                0,
            );
        }
        let mut table = self.memories.lock();
        let mut priority_updates = Vec::new();
        let mut memories: Vec<MemUse> = mems
            .into_iter()
            .filter_map(|h| {
                let m = table.get_mut(&h)?;
                m.last_serial = serial;
                m.uses += 1;
                let first_seen = !m.announced;
                m.announced = true;
                if m.demoted {
                    m.demoted = false;
                    if m.class == Some(ResourceClass::Texture) {
                        priority_updates.push((h, true));
                    }
                }
                Some(MemUse {
                    handle: h,
                    size: m.size,
                    // Referenced memory always has a bound resource; Geometry is
                    // only a defensive default.
                    class: m.class.unwrap_or(ResourceClass::GeometryBuffer),
                    first_seen,
                })
            })
            .collect();
        if serial % 64 == 0 {
            for (&h, m) in table.iter_mut() {
                if m.class == Some(ResourceClass::Texture)
                    && !m.demoted
                    && serial.saturating_sub(m.last_serial) >= 120
                {
                    m.demoted = true;
                    priority_updates.push((h, false));
                }
            }
        }
        memories.sort_by_key(|m| m.handle);
        let mut buffers: Vec<u64> = buffers.into_iter().collect();
        buffers.sort_unstable();
        let mut images: Vec<u64> = images.into_iter().collect();
        images.sort_unstable();
        SubmitAccess {
            serial,
            memories,
            buffers,
            images,
            image_layouts,
            uses_descriptor_buffer,
            priority_updates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_cmd(
        &self,
        cmd: u64,
        mems: &mut HashSet<u64>,
        buffers: &mut HashSet<u64>,
        images: &mut HashSet<u64>,
        image_layouts: &mut Vec<LayoutTransition>,
        uses_descriptor_buffer: &mut bool,
        seen: &mut HashSet<Ref>,
        depth: usize,
    ) {
        if depth > MAX_SECONDARY_DEPTH {
            return;
        }
        let (refs, layouts, used_db) = match self.cmds.read().get(&cmd) {
            Some(rec) => {
                let rec = rec.lock();
                (
                    rec.refs.clone(),
                    rec.image_layouts.clone(),
                    rec.uses_descriptor_buffer,
                )
            }
            None => return,
        };
        if used_db {
            *uses_descriptor_buffer = true;
        }
        image_layouts.extend(layouts);
        for r in refs {
            self.resolve(
                r,
                mems,
                buffers,
                images,
                image_layouts,
                uses_descriptor_buffer,
                seen,
                depth,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        r: Ref,
        mems: &mut HashSet<u64>,
        buffers: &mut HashSet<u64>,
        images: &mut HashSet<u64>,
        image_layouts: &mut Vec<LayoutTransition>,
        uses_descriptor_buffer: &mut bool,
        seen: &mut HashSet<Ref>,
        depth: usize,
    ) {
        if !seen.insert(r) {
            return;
        }
        match r {
            Ref::Buffer(b) => {
                buffers.insert(b);
                self.add_memory(&self.buffers, b, mems);
            }
            Ref::Image(i) => {
                images.insert(i);
                self.add_memory(&self.images, i, mems);
            }
            Ref::ImageView(v) | Ref::BufferView(v) => {
                let target = self.views.read().get(&v).copied();
                if let Some(t) = target {
                    self.resolve(
                        t,
                        mems,
                        buffers,
                        images,
                        image_layouts,
                        uses_descriptor_buffer,
                        seen,
                        depth,
                    );
                }
            }
            Ref::Set(s) => {
                let contents: Vec<Ref> = match self.sets.read().get(&s) {
                    Some(rec) => rec.lock().contents.values().copied().collect(),
                    None => return,
                };
                for c in contents {
                    self.resolve(
                        c,
                        mems,
                        buffers,
                        images,
                        image_layouts,
                        uses_descriptor_buffer,
                        seen,
                        depth,
                    );
                }
            }
            Ref::Secondary(c) => {
                self.collect_cmd(
                    c,
                    mems,
                    buffers,
                    images,
                    image_layouts,
                    uses_descriptor_buffer,
                    seen,
                    depth + 1,
                );
            }
        }
    }

    fn add_memory(&self, map: &RwLock<HashMap<u64, Res>>, key: u64, mems: &mut HashSet<u64>) {
        if let Some(r) = map.read().get(&key) {
            let m = r.memory.load(Ordering::Relaxed);
            if m != 0 {
                mems.insert(m);
            }
        }
    }

    /// Snapshot of every live memory object (for metrics).
    pub fn snapshot(&self) -> Vec<MemSnapshot> {
        self.memories
            .lock()
            .iter()
            .map(|(&handle, m)| MemSnapshot {
                handle,
                size: m.size,
                class: m.class,
                last_serial: m.last_serial,
            })
            .collect()
    }

    /// Number of submits processed so far.
    pub fn submits(&self) -> u64 {
        self.serial.load(Ordering::Relaxed)
    }
}

fn effective_class(r: &Res) -> ResourceClass {
    if r.pinned.load(Ordering::Relaxed) {
        ResourceClass::Pinned
    } else {
        r.class
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn handles(a: &SubmitAccess) -> Vec<u64> {
        a.memories.iter().map(|m| m.handle).collect()
    }

    #[test]
    fn descriptor_set_path_reaches_memory() {
        let t = Tracker::default();
        t.on_allocate(100, 64 * MIB, false);
        t.on_allocate(200, 16 * MIB, false);
        t.create_buffer(1, 0x10, false); // uniform
        t.bind_buffer(1, 100);
        t.create_image(2, 0x4, false); // sampled
        t.bind_image(2, 200);
        t.create_view(3, Ref::Image(2));
        t.alloc_sets(9, &[50]);
        t.write_descriptor(50, 0, 0, Some(Ref::Buffer(1)));
        t.write_descriptor(50, 1, 0, Some(Ref::ImageView(3)));
        t.alloc_cmds(8, &[70]);
        t.cmd_ref(70, Ref::Set(50));
        let a = t.submit(&[70]);
        assert_eq!(a.serial, 1);
        assert_eq!(handles(&a), vec![100, 200]);
        assert!(a.memories.iter().all(|m| m.first_seen));
        let b = t.submit(&[70]);
        assert!(b.memories.iter().all(|m| !m.first_seen));
        assert_eq!(b.serial, 2);
    }

    #[test]
    fn only_referenced_memory_is_reported() {
        let t = Tracker::default();
        for (buf, mem) in [(1, 100), (2, 200)] {
            t.on_allocate(mem, MIB, false);
            t.create_buffer(buf, 0x80, false);
            t.bind_buffer(buf, mem);
        }
        t.alloc_cmds(8, &[70, 71]);
        t.cmd_ref(70, Ref::Buffer(1));
        t.cmd_ref(71, Ref::Buffer(2));
        assert_eq!(handles(&t.submit(&[70])), vec![100]);
        assert_eq!(handles(&t.submit(&[71])), vec![200]);
        assert_eq!(handles(&t.submit(&[70, 71])), vec![100, 200]);
    }

    #[test]
    fn reset_and_free_drop_references() {
        let t = Tracker::default();
        t.on_allocate(100, MIB, false);
        t.create_buffer(1, 0x80, false);
        t.bind_buffer(1, 100);
        t.alloc_cmds(8, &[70]);
        t.cmd_ref(70, Ref::Buffer(1));
        t.reset_cmd(70);
        assert!(t.submit(&[70]).memories.is_empty());
        t.cmd_ref(70, Ref::Buffer(1));
        t.free_cmds(8, &[70]);
        assert!(t.submit(&[70]).memories.is_empty());
    }

    #[test]
    fn secondary_buffers_are_expanded() {
        let t = Tracker::default();
        t.on_allocate(100, MIB, false);
        t.create_buffer(1, 0x80, false);
        t.bind_buffer(1, 100);
        t.alloc_cmds(8, &[70, 71]);
        t.cmd_ref(71, Ref::Buffer(1));
        t.cmd_ref(70, Ref::Secondary(71));
        assert_eq!(handles(&t.submit(&[70])), vec![100]);
    }

    #[test]
    fn pool_reset_clears_sets_and_cmds() {
        let t = Tracker::default();
        t.on_allocate(100, MIB, false);
        t.create_buffer(1, 0x10, false);
        t.bind_buffer(1, 100);
        t.alloc_sets(9, &[50]);
        t.write_descriptor(50, 0, 0, Some(Ref::Buffer(1)));
        t.alloc_cmds(8, &[70]);
        t.cmd_ref(70, Ref::Set(50));
        t.reset_pool_sets(9);
        assert!(t.submit(&[70]).memories.is_empty());
        t.cmd_ref(70, Ref::Buffer(1));
        t.reset_pool(8);
        assert!(t.submit(&[70]).memories.is_empty());
    }

    #[test]
    fn copy_descriptors_and_null_clear() {
        let t = Tracker::default();
        t.on_allocate(100, MIB, false);
        t.create_buffer(1, 0x10, false);
        t.bind_buffer(1, 100);
        t.alloc_sets(9, &[50, 51]);
        t.alloc_cmds(8, &[70]);
        t.write_descriptor(50, 2, 0, Some(Ref::Buffer(1)));
        t.copy_descriptors((50, 2, 0), (51, 3, 4), 1);
        t.cmd_ref(70, Ref::Set(51));
        assert_eq!(handles(&t.submit(&[70])), vec![100]);
        t.write_descriptor(51, 3, 4, None);
        assert!(t.submit(&[70]).memories.is_empty());
    }

    #[test]
    fn classes_and_pinning() {
        let t = Tracker::default();
        for m in [1, 2, 3, 4, 5] {
            t.on_allocate(m, MIB, false);
        }
        t.create_buffer(10, 0x1, false); // transfer-src only
        t.bind_buffer(10, 1);
        t.create_image(11, 0x4, false); // sampled
        t.bind_image(11, 2);
        t.create_image(12, 0x10, false); // color attachment
        t.bind_image(12, 3);
        t.create_buffer(13, 0x80, false); // storage, no BDA yet
        t.bind_buffer(13, 4);
        t.pin_buffer(13); // address taken
        t.create_buffer(14, 0x2_0000 | 0x80, false); // BDA usage
        t.bind_buffer(14, 5);
        let classes: HashMap<u64, ResourceClass> = t
            .snapshot()
            .iter()
            .map(|s| (s.handle, s.class.unwrap()))
            .collect();
        assert_eq!(classes[&1], ResourceClass::Staging);
        assert_eq!(classes[&2], ResourceClass::Texture);
        assert_eq!(classes[&3], ResourceClass::RenderTarget);
        assert_eq!(classes[&4], ResourceClass::Pinned);
        assert_eq!(classes[&5], ResourceClass::Pinned);
    }

    #[test]
    fn shared_memory_takes_the_strongest_class() {
        let t = Tracker::default();
        t.on_allocate(1, MIB, false);
        t.create_buffer(10, 0x1, false);
        t.bind_buffer(10, 1);
        t.create_image(11, 0x20, false); // depth attachment
        t.bind_image(11, 1);
        assert_eq!(t.snapshot()[0].class, Some(ResourceClass::RenderTarget));
    }

    #[test]
    fn external_allocation_is_pinned() {
        let t = Tracker::default();
        t.on_allocate(1, MIB, true);
        t.create_image(11, 0x4, false);
        t.bind_image(11, 1);
        assert_eq!(t.snapshot()[0].class, Some(ResourceClass::Pinned));
    }

    #[test]
    fn submit_reports_buffers_images_and_layouts_including_secondary() {
        let t = Tracker::default();
        t.alloc_cmds(1, &[70, 71]);
        t.cmd_ref(70, Ref::Buffer(10));
        t.cmd_ref(70, Ref::Buffer(10));
        let tr = |mip, levels, layout| LayoutTransition {
            image: 20,
            base_mip: mip,
            level_count: levels,
            base_layer: 0,
            layer_count: 1,
            new_layout: layout,
            dst_queue_family: u32::MAX,
        };
        t.cmd_image_layout(70, tr(0, 1, 0)); // UNDEFINED ignored
        let t1 = tr(0, 1, 7); // TRANSFER_DST_OPTIMAL on mip 0
        let t2 = tr(1, 2, 5); // SHADER_READ_ONLY_OPTIMAL on mips 1..3
        t.cmd_image_layout(70, t1);
        t.cmd_ref(71, Ref::Image(20));
        t.cmd_image_layout(71, t2);
        t.cmd_ref(70, Ref::Secondary(71));
        let a = t.submit(&[70]);
        assert_eq!(a.buffers, vec![10]);
        assert_eq!(a.images, vec![20]);
        assert_eq!(a.image_layouts, vec![t1, t2]);
        t.reset_cmd(70);
        let b = t.submit(&[70]);
        assert!(b.buffers.is_empty());
        assert!(b.images.is_empty());
        assert!(b.image_layouts.is_empty());
        assert!(!b.uses_descriptor_buffer);
    }

    #[test]
    fn descriptor_buffer_flag_propagates_across_secondaries_and_resets() {
        let t = Tracker::default();
        t.alloc_cmds(1, &[70, 71]);
        assert!(!t.submit(&[70]).uses_descriptor_buffer);
        t.cmd_uses_descriptor_buffer(71);
        t.cmd_ref(70, Ref::Secondary(71));
        assert!(t.submit(&[70]).uses_descriptor_buffer);
        t.reset_cmd(71);
        assert!(!t.submit(&[70]).uses_descriptor_buffer);
    }

    #[test]
    fn render_pass_final_layouts_flush_on_end_pass() {
        let t = Tracker::default();
        t.create_render_pass(5, vec![5, 0]);
        assert_eq!(t.render_pass_final_layouts(5), vec![5, 0]);
        t.create_image_view_range(
            30,
            ImageViewRange {
                image: 20,
                base_mip: 1,
                level_count: 1,
                base_layer: 2,
                layer_count: 1,
            },
        );
        let range = t.image_view_range(30).unwrap();
        let tr_mid = LayoutTransition {
            image: 20,
            base_mip: 1,
            level_count: 1,
            base_layer: 2,
            layer_count: 1,
            new_layout: 2, // COLOR_ATTACHMENT_OPTIMAL
            dst_queue_family: u32::MAX,
        };
        let tr_final = LayoutTransition {
            image: range.image,
            base_mip: range.base_mip,
            level_count: range.level_count,
            base_layer: range.base_layer,
            layer_count: range.layer_count,
            new_layout: 5, // SHADER_READ_ONLY_OPTIMAL
            dst_queue_family: u32::MAX,
        };
        t.alloc_cmds(1, &[70]);
        t.cmd_begin_pass_layouts(70, vec![tr_final]);
        t.cmd_image_layout(70, tr_mid);
        t.cmd_end_pass_layouts(70);
        let a = t.submit(&[70]);
        assert_eq!(a.image_layouts, vec![tr_mid, tr_final]);
        t.destroy_view(30);
        assert!(t.image_view_range(30).is_none());
        t.destroy_render_pass(5);
        assert!(t.render_pass_final_layouts(5).is_empty());
    }

    #[test]
    fn ray_tracing_buffers_and_accel_structs_are_pinned_and_tracked() {
        let t = Tracker::default();
        t.on_allocate(100, 65_536, false);
        t.create_buffer(10, BUFFER_USAGE_ACCEL_STORAGE_KHR, false);
        t.bind_buffer(10, 100);
        t.create_accel_struct(900, 10);
        assert_eq!(t.accel_struct_buffer(900), Some(10));

        t.alloc_cmds(1, &[70]);
        t.cmd_ref(70, Ref::Buffer(t.accel_struct_buffer(900).unwrap()));
        let access = t.submit(&[70]);
        assert_eq!(access.buffers, vec![10]);
        assert_eq!(access.memories.len(), 1);
        assert_eq!(access.memories[0].class, ResourceClass::Pinned);

        t.destroy_accel_struct(900);
        assert!(t.accel_struct_buffer(900).is_none());

        // Descriptor heap buffers (VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT = 0x1000_0000) are pinned.
        t.on_allocate(200, 65_536, false);
        t.create_buffer(20, BUFFER_USAGE_DESCRIPTOR_HEAP_EXT, false);
        t.bind_buffer(20, 200);
        t.alloc_cmds(1, &[71]);
        t.cmd_ref(71, Ref::Buffer(20));
        let access2 = t.submit(&[71]);
        assert_eq!(access2.memories[0].class, ResourceClass::Pinned);
    }

    #[test]
    fn bind_returns_class_on_change_and_orders_memory_priorities() {
        let t = Tracker::default();
        t.on_allocate(100, 65_536, false);
        t.create_image(1, ash::vk::ImageUsageFlags::SAMPLED.as_raw(), false);
        t.create_image(2, ash::vk::ImageUsageFlags::SAMPLED.as_raw(), false);
        t.create_image(
            3,
            ash::vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
            false,
        );

        assert_eq!(t.bind_image(1, 100), Some(ResourceClass::Texture));
        // Same class does not re-trigger priority update.
        assert_eq!(t.bind_image(2, 100), None);
        // Stronger class upgrades and triggers priority update.
        assert_eq!(t.bind_image(3, 100), Some(ResourceClass::RenderTarget));

        assert!(
            Tracker::memory_priority_for_class(ResourceClass::Pinned)
                >= Tracker::memory_priority_for_class(ResourceClass::RenderTarget)
        );
        assert!(
            Tracker::memory_priority_for_class(ResourceClass::RenderTarget)
                > Tracker::memory_priority_for_class(ResourceClass::GeometryBuffer)
        );
        assert!(
            Tracker::memory_priority_for_class(ResourceClass::GeometryBuffer)
                > Tracker::memory_priority_for_class(ResourceClass::Texture)
        );
        assert!(
            Tracker::memory_priority_for_class(ResourceClass::Texture)
                > Tracker::memory_priority_for_class(ResourceClass::Staging)
        );
    }

    #[test]
    fn cold_texture_memory_demotes_and_repromotes_on_reuse() {
        let t = Tracker::default();
        t.on_allocate(100, 65_536, false);
        t.create_image(1, ash::vk::ImageUsageFlags::SAMPLED.as_raw(), false);
        t.bind_image(1, 100);
        t.alloc_cmds(1, &[50]);
        t.cmd_ref(50, Ref::Image(1));

        // Touch on submit 1.
        let a1 = t.submit(&[50]);
        assert!(a1.priority_updates.is_empty());

        // Advance 127 empty submits (serial 2..=128): at serial 128 (multiple of 64,
        // 128 - 1 = 127 >= 120) the cold texture heap is demoted to 0.0.
        let mut demoted = false;
        for _ in 2..=128 {
            let a = t.submit(&[]);
            if a.priority_updates.contains(&(100, false)) {
                demoted = true;
            }
        }
        assert!(demoted, "cold texture memory should be demoted");

        // Re-using the texture on the next submit restores its priority.
        let reuse = t.submit(&[50]);
        assert_eq!(reuse.priority_updates, vec![(100, true)]);
    }
}

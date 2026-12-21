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
}

#[derive(Default)]
struct CmdRec {
    refs: Vec<Ref>,
    image_layouts: Vec<(u64, i32)>,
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
    /// Ordered `(image, new_layout)` transitions recorded in the submit.
    pub image_layouts: Vec<(u64, i32)>,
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
const BUFFER_USAGE_SHADER_DEVICE_ADDRESS: u32 = 0x2_0000;
const IMAGE_USAGE_ATTACHMENT_MASK: u32 = 0x10 | 0x20 | 0x40 | 0x80;
const MAX_SECONDARY_DEPTH: usize = 4;

/// Class of a buffer by usage; `None` means it must be pinned.
fn buffer_class(usage: u32) -> ResourceClass {
    if usage & BUFFER_USAGE_SHADER_DEVICE_ADDRESS != 0 {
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
    framebuffers: RwLock<HashMap<u64, Vec<u64>>>,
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

    fn strengthen(&self, memory: u64, class: ResourceClass) {
        if let Some(m) = self.memories.lock().get_mut(&memory) {
            m.class = Some(stronger(m.class, class));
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

    /// Records the memory a buffer is bound to.
    pub fn bind_buffer(&self, buffer: u64, memory: u64) {
        let class = {
            let buffers = self.buffers.read();
            let Some(r) = buffers.get(&buffer) else {
                return;
            };
            r.memory.store(memory, Ordering::Relaxed);
            effective_class(r)
        };
        self.strengthen(memory, class);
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

    /// Records the memory an image is bound to.
    pub fn bind_image(&self, image: u64, memory: u64) {
        let class = {
            let images = self.images.read();
            let Some(r) = images.get(&image) else { return };
            r.memory.store(memory, Ordering::Relaxed);
            effective_class(r)
        };
        self.strengthen(memory, class);
    }

    // ---- views, framebuffers -------------------------------------------------

    /// Registers an image or buffer view and what it looks at.
    pub fn create_view(&self, view: u64, target: Ref) {
        self.views.write().insert(view, target);
    }

    /// Forgets a view.
    pub fn destroy_view(&self, view: u64) {
        self.views.write().remove(&view);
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

    /// Records a layout transition of `image` to `new_layout` inside `cmd`.
    /// `VK_IMAGE_LAYOUT_UNDEFINED` (0) is ignored.
    pub fn cmd_image_layout(&self, cmd: u64, image: u64, new_layout: i32) {
        if image == 0 || new_layout == 0 {
            return;
        }
        if let Some(rec) = self.cmds.read().get(&cmd) {
            let mut rec = rec.lock();
            let entry = (image, new_layout);
            if rec.image_layouts.last() != Some(&entry) {
                rec.image_layouts.push(entry);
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
        let mut visited = HashSet::new();
        for &c in cmds {
            self.collect_cmd(
                c,
                &mut mems,
                &mut buffers,
                &mut images,
                &mut image_layouts,
                &mut visited,
                0,
            );
        }
        let mut table = self.memories.lock();
        let mut memories: Vec<MemUse> = mems
            .into_iter()
            .filter_map(|h| {
                let m = table.get_mut(&h)?;
                m.last_serial = serial;
                m.uses += 1;
                let first_seen = !m.announced;
                m.announced = true;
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
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_cmd(
        &self,
        cmd: u64,
        mems: &mut HashSet<u64>,
        buffers: &mut HashSet<u64>,
        images: &mut HashSet<u64>,
        image_layouts: &mut Vec<(u64, i32)>,
        seen: &mut HashSet<Ref>,
        depth: usize,
    ) {
        if depth > MAX_SECONDARY_DEPTH {
            return;
        }
        let (refs, layouts) = match self.cmds.read().get(&cmd) {
            Some(rec) => {
                let rec = rec.lock();
                (rec.refs.clone(), rec.image_layouts.clone())
            }
            None => return,
        };
        image_layouts.extend(layouts);
        for r in refs {
            self.resolve(r, mems, buffers, images, image_layouts, seen, depth);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        r: Ref,
        mems: &mut HashSet<u64>,
        buffers: &mut HashSet<u64>,
        images: &mut HashSet<u64>,
        image_layouts: &mut Vec<(u64, i32)>,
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
                    self.resolve(t, mems, buffers, images, image_layouts, seen, depth);
                }
            }
            Ref::Set(s) => {
                let contents: Vec<Ref> = match self.sets.read().get(&s) {
                    Some(rec) => rec.lock().contents.values().copied().collect(),
                    None => return,
                };
                for c in contents {
                    self.resolve(c, mems, buffers, images, image_layouts, seen, depth);
                }
            }
            Ref::Secondary(c) => {
                self.collect_cmd(c, mems, buffers, images, image_layouts, seen, depth + 1);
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
        t.cmd_image_layout(70, 20, 0); // UNDEFINED ignored
        t.cmd_image_layout(70, 20, 7); // TRANSFER_DST_OPTIMAL
        t.cmd_ref(71, Ref::Image(20));
        t.cmd_image_layout(71, 20, 5); // SHADER_READ_ONLY_OPTIMAL
        t.cmd_ref(70, Ref::Secondary(71));
        let a = t.submit(&[70]);
        assert_eq!(a.buffers, vec![10]);
        assert_eq!(a.images, vec![20]);
        assert_eq!(a.image_layouts, vec![(20, 7), (20, 5)]);
        t.reset_cmd(70);
        let b = t.submit(&[70]);
        assert!(b.buffers.is_empty());
        assert!(b.images.is_empty());
        assert!(b.image_layouts.is_empty());
    }
}

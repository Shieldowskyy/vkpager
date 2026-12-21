//! Allocation tiering policy for stage 1 (no migration).
//!
//! Pure bookkeeping over plain Vulkan property structs: no calls into the
//! driver, so it is unit-tested with synthetic memory properties.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::Budget;

use crate::config::LayerConfig;

const MIB: u64 = 1024 * 1024;

/// Where an allocation's bytes are accounted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    /// A device-local heap (by heap index).
    Vram(u32),
    /// The pinned host spill pool.
    Host,
}

/// Outcome of asking whether an allocation may go to the driver as requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Not a tiered type; forward untouched and untracked.
    Untracked,
    /// Bytes are reserved in this VRAM heap; forward as requested.
    Vram(u32),
    /// The VRAM budget is exhausted; try the host fallback first.
    Spill(u32),
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// `DEVICE_LOCAL` without `HOST_VISIBLE`: the types we may spill from.
    PureDeviceLocal {
        heap: u32,
    },
    Other,
}

struct State {
    vram: HashMap<u32, Budget>,
    host: Budget,
    records: HashMap<u64, (u64, Pool)>,
}

/// Per-device tiering state.
pub struct Tier {
    fallback_type: u32,
    pure_device_local_mask: u32,
    kinds: Vec<Kind>,
    incompatible: AtomicBool,
    state: Mutex<State>,
}

fn has(flags: vk::MemoryPropertyFlags, f: vk::MemoryPropertyFlags) -> bool {
    flags.contains(f)
}

/// Picks the host type used as spill target: host-visible and coherent, not
/// device-local, preferring uncached (write-combined) memory.
fn pick_fallback(props: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let candidates = (0..props.memory_type_count).filter(|&i| {
        let t = props.memory_types[i as usize];
        let heap_flags = props.memory_heaps[t.heap_index as usize].flags;
        has(t.property_flags, want)
            && !has(t.property_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !heap_flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    });
    let mut best = None;
    for i in candidates {
        let cached = has(
            props.memory_types[i as usize].property_flags,
            vk::MemoryPropertyFlags::HOST_CACHED,
        );
        if !cached {
            return Some(i);
        }
        best.get_or_insert(i);
    }
    best
}

impl Tier {
    /// Decides whether tiering makes sense on this device and builds the state.
    ///
    /// Returns `None` (pure pass-through) when tiering is disabled, there is no
    /// host type to spill to (e.g. integrated GPUs with one shared heap), the
    /// RAM size is unknown, or a limit would be zero.
    #[must_use]
    pub fn plan(
        cfg: &LayerConfig,
        props: &vk::PhysicalDeviceMemoryProperties,
        heap_budgets: &[u64],
        ram_bytes: Option<u64>,
    ) -> Option<Self> {
        if !cfg.mode.uses_tiering() {
            return None;
        }
        let fallback_type = pick_fallback(props)?;
        let ram = ram_bytes?;
        let mut kinds = Vec::new();
        let mut mask = 0u32;
        let mut vram = HashMap::new();
        for i in 0..props.memory_type_count {
            let t = props.memory_types[i as usize];
            let pure = has(t.property_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !has(t.property_flags, vk::MemoryPropertyFlags::HOST_VISIBLE);
            if !pure {
                kinds.push(Kind::Other);
                continue;
            }
            kinds.push(Kind::PureDeviceLocal { heap: t.heap_index });
            mask |= 1 << i;
            let heap = props.memory_heaps[t.heap_index as usize];
            let mut base = heap.size;
            if let Some(&b) = heap_budgets.get(t.heap_index as usize) {
                if b > 0 {
                    base = base.min(b);
                }
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let scaled = (base as f64 * cfg.vram_fraction) as u64;
            let mut limit = scaled.saturating_sub(cfg.vram_headroom_mb.saturating_mul(MIB));
            if let Some(cap_mb) = cfg.vram_limit_mb {
                limit = limit.min(cap_mb.saturating_mul(MIB));
            }
            if limit == 0 {
                return None;
            }
            vram.insert(t.heap_index, Budget::new(limit));
        }
        if mask == 0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let host_limit = (ram as f64 * cfg.host_fraction) as u64;
        Some(Self {
            fallback_type,
            pure_device_local_mask: mask,
            kinds,
            incompatible: AtomicBool::new(false),
            state: Mutex::new(State {
                vram,
                host: Budget::new(host_limit),
                records: HashMap::new(),
            }),
        })
    }

    /// Memory type index used for spilled allocations.
    #[must_use]
    pub fn fallback_type(&self) -> u32 {
        self.fallback_type
    }

    /// Whether `memory_type` is pure `DEVICE_LOCAL` (not `HOST_VISIBLE`).
    #[must_use]
    pub fn is_pure_device_local(&self, memory_type: u32) -> bool {
        matches!(
            self.kinds.get(memory_type as usize),
            Some(Kind::PureDeviceLocal { .. })
        )
    }

    /// Total VRAM limit across all device-local heaps, in bytes.
    #[must_use]
    pub fn vram_limit_bytes(&self) -> u64 {
        self.state.lock().vram.values().map(Budget::limit).sum()
    }

    /// Host spill pool limit, in bytes.
    #[must_use]
    pub fn host_limit_bytes(&self) -> u64 {
        self.state.lock().host.limit()
    }

    /// Reserves VRAM budget for an allocation and says how to proceed.
    ///
    /// `redirectable` is false for allocations that must stay as requested
    /// (dedicated, external, device-address, ...): those are still counted.
    pub fn admit(&self, memory_type: u32, size: u64, redirectable: bool) -> Admission {
        let Some(&Kind::PureDeviceLocal { heap }) = self.kinds.get(memory_type as usize) else {
            return Admission::Untracked;
        };
        let mut st = self.state.lock();
        let Some(budget) = st.vram.get_mut(&heap) else {
            return Admission::Untracked;
        };
        // Once a resource shows it cannot live in the fallback type, spilling
        // ahead of an actual failure could break it, so only the budget is kept.
        let preemptive = redirectable && !self.incompatible.load(Ordering::Relaxed);
        if !preemptive {
            budget.force_reserve(size);
            return Admission::Vram(heap);
        }
        if budget.try_reserve(size) {
            Admission::Vram(heap)
        } else {
            Admission::Spill(heap)
        }
    }

    /// Reserves the budget unconditionally (last resort after a failed spill).
    pub fn force_vram(&self, heap: u32, size: u64) {
        if let Some(b) = self.state.lock().vram.get_mut(&heap) {
            b.force_reserve(size);
        }
    }

    /// Returns VRAM budget after a failed allocation.
    pub fn release_vram(&self, heap: u32, size: u64) {
        if let Some(b) = self.state.lock().vram.get_mut(&heap) {
            b.release(size);
        }
    }

    /// Reserves host spill budget; false when the pool is full.
    pub fn host_reserve(&self, size: u64) -> bool {
        self.state.lock().host.try_reserve(size)
    }

    /// Returns host spill budget after a failed allocation.
    pub fn host_release(&self, size: u64) {
        self.state.lock().host.release(size);
    }

    /// Remembers a successful allocation so `release_handle` can undo accounting.
    pub fn commit(&self, handle: u64, size: u64, pool: Pool) {
        self.state.lock().records.insert(handle, (size, pool));
    }

    /// Releases accounting for a freed `VkDeviceMemory`. Unknown handles are ignored.
    pub fn release_handle(&self, handle: u64) {
        let mut st = self.state.lock();
        let Some((size, pool)) = st.records.remove(&handle) else {
            return;
        };
        match pool {
            Pool::Host => st.host.release(size),
            Pool::Vram(h) => {
                if let Some(b) = st.vram.get_mut(&h) {
                    b.release(size);
                }
            }
        }
    }

    /// Notes a resource's `memoryTypeBits`. If it may use a tiered type but
    /// not the fallback type, pre-emptive spilling is switched off.
    pub fn observe_requirements(&self, memory_type_bits: u32) {
        let usable_in_vram = memory_type_bits & self.pure_device_local_mask != 0;
        let usable_in_fallback = memory_type_bits & (1 << self.fallback_type) != 0;
        if usable_in_vram && !usable_in_fallback && !self.incompatible.swap(true, Ordering::Relaxed)
        {
            log::warn!(
                "a resource cannot use fallback memory type {}; spilling only after real out-of-memory",
                self.fallback_type
            );
        }
    }

    /// Whether pre-emptive spilling has been disabled.
    #[cfg(test)]
    #[must_use]
    pub fn is_incompatible(&self) -> bool {
        self.incompatible.load(Ordering::Relaxed)
    }

    /// Pool an allocation was accounted in, if known.
    #[must_use]
    pub fn pool_of(&self, handle: u64) -> Option<Pool> {
        self.state.lock().records.get(&handle).map(|r| r.1)
    }

    /// `(vram_used, host_used, live_allocations)` for logging and tests.
    #[must_use]
    pub fn usage(&self) -> (u64, u64, usize) {
        let st = self.state.lock();
        let vram = st.vram.values().map(Budget::used).sum();
        (vram, st.host.used(), st.records.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Mode;

    fn discrete_gpu() -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties::default();
        let f = vk::MemoryPropertyFlags::empty();
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let types = [
            (dl, 0),
            (f | hv, 1),
            (dl | hv, 2),
            (hv | vk::MemoryPropertyFlags::HOST_CACHED, 1),
        ];
        p.memory_type_count = 4;
        for (i, (flags, heap)) in types.into_iter().enumerate() {
            p.memory_types[i] = vk::MemoryType {
                property_flags: flags,
                heap_index: heap,
            };
        }
        p.memory_heap_count = 3;
        p.memory_heaps[0] = vk::MemoryHeap {
            size: 1000 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p.memory_heaps[1] = vk::MemoryHeap {
            size: 8000 * MIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        p.memory_heaps[2] = vk::MemoryHeap {
            size: 256 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        p
    }

    fn cfg(fraction: f64) -> LayerConfig {
        LayerConfig {
            mode: Mode::Tier,
            vram_fraction: fraction,
            host_fraction: 0.5,
            vram_headroom_mb: 0,
            vram_limit_mb: None,
            sparse_min_kb: 1024,
            trace_path: None,
        }
    }

    fn tier() -> Tier {
        Tier::plan(&cfg(0.5), &discrete_gpu(), &[], Some(4000 * MIB)).unwrap()
    }

    #[test]
    fn plans_for_discrete_gpu() {
        let t = tier();
        assert_eq!(t.fallback_type(), 1, "uncached host type preferred");
        assert_eq!(t.admit(0, MIB, true), Admission::Vram(0));
        assert_eq!(t.admit(1, MIB, true), Admission::Untracked);
        assert_eq!(
            t.admit(2, MIB, true),
            Admission::Untracked,
            "BAR type is not tiered"
        );
    }

    #[test]
    fn disabled_when_not_tier_mode_or_unified_memory() {
        let mut off = cfg(0.5);
        off.mode = Mode::Passthrough;
        assert!(Tier::plan(&off, &discrete_gpu(), &[], Some(MIB)).is_none());
        let mut uma = discrete_gpu();
        uma.memory_types[1].heap_index = 0;
        uma.memory_types[3].heap_index = 0;
        assert!(Tier::plan(&cfg(0.5), &uma, &[], Some(MIB)).is_none());
        assert!(Tier::plan(&cfg(0.5), &discrete_gpu(), &[], None).is_none());
    }

    #[test]
    fn spills_beyond_the_vram_limit_and_recovers_on_free() {
        let t = tier(); // 500 MiB VRAM limit
        assert_eq!(t.admit(0, 400 * MIB, true), Admission::Vram(0));
        t.commit(10, 400 * MIB, Pool::Vram(0));
        assert_eq!(t.admit(0, 200 * MIB, true), Admission::Spill(0));
        assert!(t.host_reserve(200 * MIB));
        t.commit(11, 200 * MIB, Pool::Host);
        assert_eq!(t.usage(), (400 * MIB, 200 * MIB, 2));
        t.release_handle(10);
        t.release_handle(11);
        t.release_handle(11);
        assert_eq!(t.usage(), (0, 0, 0));
    }

    #[test]
    fn non_redirectable_is_counted_but_never_spilled() {
        let t = tier();
        assert_eq!(t.admit(0, 900 * MIB, false), Admission::Vram(0));
        assert_eq!(t.admit(0, MIB, true), Admission::Spill(0));
    }

    #[test]
    fn host_pool_is_limited() {
        let t = tier(); // 2000 MiB host limit
        assert!(t.host_reserve(1500 * MIB));
        assert!(!t.host_reserve(600 * MIB));
    }

    #[test]
    fn incompatible_resource_disables_preemptive_spill() {
        let t = tier();
        t.observe_requirements(0b0011); // vram type 0 and fallback 1 allowed
        assert!(!t.is_incompatible());
        t.observe_requirements(0b0001); // fallback missing
        assert!(t.is_incompatible());
        assert_eq!(t.admit(0, 900 * MIB, true), Admission::Vram(0));
        assert_eq!(t.admit(0, 900 * MIB, true), Admission::Vram(0));
    }

    #[test]
    fn budget_and_headroom_shape_the_limit() {
        let mut c = cfg(1.0);
        c.vram_headroom_mb = 100;
        let t = Tier::plan(&c, &discrete_gpu(), &[400 * MIB], Some(MIB * 1000)).unwrap();
        assert_eq!(t.admit(0, 300 * MIB, true), Admission::Vram(0));
        assert_eq!(t.admit(0, MIB, true), Admission::Spill(0));
    }
}

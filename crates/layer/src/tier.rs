//! Allocation tiering policy for stage 1 (no migration).
//!
//! Pure bookkeeping over plain Vulkan property structs: no calls into the
//! driver, so it is unit-tested with synthetic memory properties.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::Mutex;
use vkpager_core::Budget;

use crate::config::LayerConfig;
use crate::memory::{BudgetProber, HostHugeImporter};

const MIB: u64 = 1024 * 1024;
/// System RAM safety cushion (1 GiB, capped at 12.5% of `MemTotal` on small hosts)
/// preserved for the kernel, desktop compositor, and game CPU heap so pinned DMA
/// host allocations do not drive Linux into `oom-killer`.
pub const MAX_HOST_HEADROOM_BYTES: u64 = 1024 * MIB;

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
    /// `DEVICE_LOCAL | HOST_VISIBLE` sharing a heap with a pure `DEVICE_LOCAL`
    /// type (Resizable BAR). Accounted against VRAM and spillable to host RAM
    /// when host-property compatible, but never virtualized as `vmem`.
    RebarDeviceLocal {
        heap: u32,
        spillable: bool,
    },
    Other,
}

struct State {
    vram: HashMap<u32, Budget>,
    heap_sizes: HashMap<u32, u64>,
    host: Budget,
    records: HashMap<u64, (u64, Pool)>,
}

/// Computes a heap's VRAM limit in bytes for layer-managed allocations from
/// `VK_EXT_memory_budget` data, `vram_fraction` (applied to physical `heap_size`),
/// compositor `vram_headroom_mb` (preserved below live `heap_budget`), and any
/// untracked in-process VRAM (`heap_usage - our_vram_bytes`), avoiding both
/// self-usage feedback and double-scaling after desktop/RT usage.
#[must_use]
pub fn compute_vram_limit_bytes(
    cfg: &LayerConfig,
    heap_size: u64,
    heap_budget: u64,
    heap_usage: u64,
    our_vram_bytes: u64,
) -> u64 {
    let base = if heap_budget > 0 {
        heap_size.min(heap_budget)
    } else {
        heap_size
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let fraction_cap = (heap_size as f64 * cfg.vram_fraction) as u64;
    let headroom_cap = base.saturating_sub(cfg.vram_headroom_mb.saturating_mul(MIB));
    let process_budget = fraction_cap.min(headroom_cap);
    let untracked = heap_usage.saturating_sub(our_vram_bytes);
    let mut limit = process_budget.saturating_sub(untracked);
    if let Some(cap_mb) = cfg.vram_limit_mb {
        limit = limit.min(cap_mb.saturating_mul(MIB));
    }
    limit
}

/// Sums the live limit over VRAM heaps. `heap_sizes` holds 0 for heaps that are
/// not VRAM, so system-RAM heaps never count. `None` if no budget sample is usable.
#[must_use]
pub fn sum_vram_limit_bytes(
    cfg: &LayerConfig,
    heap_sizes: &[u64],
    samples: &[(u64, u64)],
    our_vram_bytes: u64,
) -> Option<u64> {
    let limit = heap_sizes
        .iter()
        .zip(samples)
        .filter(|(&size, &(budget, _))| size > 0 && budget > 0)
        .map(|(&size, &(budget, usage))| {
            compute_vram_limit_bytes(cfg, size, budget, usage, our_vram_bytes)
        })
        .reduce(u64::saturating_add)?;
    // The user cap applies to the whole pool, not to each heap.
    Some(
        cfg.vram_limit_mb
            .map_or(limit, |mb| limit.min(mb.saturating_mul(MIB))),
    )
}

/// Computes the dynamic host spill pool limit in bytes from `MemTotal`,
/// optional live `MemAvailable`, `cfg.host_fraction`, and `our_host_bytes`
/// (pinned host RAM already owned by `vkpager`), avoiding self-usage feedback.
#[must_use]
pub fn compute_host_limit_bytes(
    cfg: &LayerConfig,
    total_ram_bytes: u64,
    avail_ram_bytes: Option<u64>,
    our_host_bytes: u64,
) -> u64 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let configured = (total_ram_bytes as f64 * cfg.host_fraction) as u64;
    let Some(avail) = avail_ram_bytes else {
        return configured;
    };
    let headroom = (total_ram_bytes / 8).min(MAX_HOST_HEADROOM_BYTES);
    let avail_cap = if avail >= headroom {
        our_host_bytes.saturating_add(avail - headroom)
    } else {
        let emergency_floor = headroom / 2;
        if avail >= emergency_floor {
            our_host_bytes
        } else {
            our_host_bytes.saturating_sub(emergency_floor - avail)
        }
    };
    configured.min(avail_cap)
}

/// Whether live `MemAvailable` is below the host RAM safety cushion.
#[must_use]
pub fn is_host_ram_pressured(total_ram_bytes: u64, avail_ram_bytes: Option<u64>) -> bool {
    let Some(avail) = avail_ram_bytes else {
        return false;
    };
    let headroom = (total_ram_bytes / 8).min(MAX_HOST_HEADROOM_BYTES);
    avail < headroom
}

/// Per-device tiering state.
pub struct Tier {
    fallback_type: u32,
    host_visible_mask: u32,
    device_only_fallback: Option<u32>,
    pure_device_local_mask: u32,
    phys_vram_bytes: u64,
    explicit_vram_cap_bytes: Option<u64>,
    external_vram_bytes: AtomicU64,
    driver_process_vram_bytes: AtomicU64,
    total_ram_bytes: u64,
    kinds: Vec<Kind>,
    incompatible: AtomicBool,
    monitor_host_ram: AtomicBool,
    prober: Mutex<Option<(BudgetProber, Instant)>>,
    last_host_poll: Mutex<Instant>,
    huge_importer: OnceLock<HostHugeImporter>,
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

fn host_visible_fallback_mask(props: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut mask = 0u32;
    for i in 0..props.memory_type_count.min(32) {
        let t = props.memory_types[i as usize];
        let heap_flags = props.memory_heaps[t.heap_index as usize].flags;
        if has(t.property_flags, want)
            && !has(t.property_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !heap_flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        {
            mask |= 1u32 << i;
        }
    }
    mask
}

/// Picks an optional non-`DEVICE_LOCAL`, non-`HOST_VISIBLE` host memory type
/// (e.g. NVIDIA `memoryTypes[0]` with `propertyFlags == 0` on the system-RAM
/// heap), used to spill non-sparse `IMAGE_TILING_OPTIMAL` images on VRAM OOM.
fn pick_device_only_fallback(props: &vk::PhysicalDeviceMemoryProperties) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        let t = props.memory_types[i as usize];
        let heap_flags = props.memory_heaps[t.heap_index as usize].flags;
        !has(t.property_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !has(t.property_flags, vk::MemoryPropertyFlags::HOST_VISIBLE)
            && !heap_flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    })
}

impl Tier {
    /// Returns true when the physical device has distinct pure `DEVICE_LOCAL`
    /// memory and a host-visible coherent fallback on a non-device-local heap
    /// (i.e. not UMA / integrated / CPU software rendering).
    #[must_use]
    pub fn has_discrete_heaps(props: &vk::PhysicalDeviceMemoryProperties) -> bool {
        if pick_fallback(props).is_none() {
            return false;
        }
        (0..props.memory_type_count).any(|i| {
            let t = props.memory_types[i as usize];
            has(t.property_flags, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !has(t.property_flags, vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
    }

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
        let host_visible_mask = host_visible_fallback_mask(props);
        let device_only_fallback = pick_device_only_fallback(props);
        let fallback_flags = props.memory_types[fallback_type as usize].property_flags;
        let ram = ram_bytes?;
        let mut kinds = Vec::new();
        let mut mask = 0u32;
        let mut vram = HashMap::new();
        let mut heap_sizes = HashMap::new();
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
            let b = heap_budgets
                .get(t.heap_index as usize)
                .copied()
                .unwrap_or(0);
            let limit = compute_vram_limit_bytes(cfg, heap.size, b, 0, 0);
            if limit == 0 {
                return None;
            }
            heap_sizes.insert(t.heap_index, heap.size);
            vram.insert(t.heap_index, Budget::new(limit));
        }
        if mask == 0 {
            return None;
        }
        // Second pass: recognize Resizable BAR types (`DEVICE_LOCAL | HOST_VISIBLE`
        // sharing the main VRAM heap with pure `DEVICE_LOCAL`) so dynamic/upload
        // buffers are accounted against VRAM and spill cleanly on pressure/OOM.
        let rebar_flags =
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        for (i, kind) in kinds.iter_mut().enumerate() {
            if !matches!(*kind, Kind::Other) {
                continue;
            }
            let t = props.memory_types[i];
            if has(t.property_flags, rebar_flags) && vram.contains_key(&t.heap_index) {
                let needs_cached = has(t.property_flags, vk::MemoryPropertyFlags::HOST_CACHED);
                let fallback_cached = has(fallback_flags, vk::MemoryPropertyFlags::HOST_CACHED);
                *kind = Kind::RebarDeviceLocal {
                    heap: t.heap_index,
                    spillable: !needs_cached || fallback_cached,
                };
            }
        }
        let phys_vram_bytes: u64 = heap_sizes.values().copied().sum();
        let init_external_vram: u64 = heap_sizes
            .iter()
            .map(|(&h, &sz)| {
                let b = heap_budgets.get(h as usize).copied().unwrap_or(0);
                if b > 0 {
                    sz.saturating_sub(sz.min(b))
                } else {
                    0
                }
            })
            .sum();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let host_limit = (ram as f64 * cfg.host_fraction) as u64;
        Some(Self {
            fallback_type,
            host_visible_mask,
            device_only_fallback,
            pure_device_local_mask: mask,
            phys_vram_bytes,
            explicit_vram_cap_bytes: cfg.vram_limit_mb.map(|mb| mb.saturating_mul(MIB)),
            external_vram_bytes: AtomicU64::new(init_external_vram),
            driver_process_vram_bytes: AtomicU64::new(0),
            total_ram_bytes: ram,
            kinds,
            incompatible: AtomicBool::new(false),
            monitor_host_ram: AtomicBool::new(false),
            prober: Mutex::new(None),
            last_host_poll: Mutex::new(Instant::now()),
            huge_importer: OnceLock::new(),
            state: Mutex::new(State {
                vram,
                heap_sizes,
                host: Budget::new(host_limit),
                records: HashMap::new(),
            }),
        })
    }

    /// Attaches an optional `VK_EXT_external_memory_host` 2 MiB HugePage importer.
    pub fn set_huge_importer(&self, importer: HostHugeImporter) {
        let _ = self.huge_importer.set(importer);
    }

    /// Returns the attached 2 MiB HugePage host memory importer, if supported.
    #[must_use]
    pub fn huge_importer(&self) -> Option<&HostHugeImporter> {
        self.huge_importer.get()
    }

    /// Unmaps any 2 MiB HugePage host region associated with `raw_handle`.
    ///
    /// # Safety
    /// Must only be called AFTER the Vulkan driver's `vkFreeMemory` has returned
    /// for `raw_handle`.
    pub unsafe fn post_free_driver_memory(&self, raw_handle: u64) {
        if let Some(imp) = self.huge_importer.get() {
            // SAFETY: caller guarantees driver already freed/unpinned `raw_handle`.
            unsafe { imp.on_free_driver_memory(raw_handle) };
        }
    }

    /// Unmaps any leftover 2 MiB HugePage regions after `vkDestroyDevice` returns.
    ///
    /// # Safety
    /// Must only be called AFTER `vkDestroyDevice` has returned.
    pub unsafe fn drain_huge_mappings(&self) {
        if let Some(imp) = self.huge_importer.get() {
            // SAFETY: device has already been destroyed.
            unsafe { imp.drain_unfreed() };
        }
    }

    /// Attaches a live `VK_EXT_memory_budget` prober for periodic refreshes
    /// in pure `tier` mode (sparse mode polls from its worker thread instead).
    pub fn set_budget_prober(&self, prober: BudgetProber) {
        *self.prober.lock() = Some((prober, Instant::now()));
    }

    fn maybe_refresh(&self) {
        self.maybe_refresh_host();
        let prober = {
            let mut guard = self.prober.lock();
            let Some((p, last)) = guard.as_mut() else {
                return;
            };
            if last.elapsed() < Duration::from_millis(500) {
                return;
            }
            *last = Instant::now();
            *p
        };
        let samples = prober.sample();
        let cfg = crate::config::get();
        if let Some(new_total) = self.refresh_budgets(cfg, &samples, 0) {
            log::debug!(
                "dynamic VRAM budget limit updated to {} MiB",
                new_total >> 20
            );
        }
    }

    /// Enables live `/proc/meminfo` (`MemAvailable`) polling for this device's
    /// host spill pool (kept off in synthetic unit tests for determinism).
    pub fn enable_host_ram_monitor(&self) {
        self.monitor_host_ram.store(true, Ordering::Relaxed);
        if let Some(avail) = crate::platform::available_ram_bytes() {
            let _ = self.refresh_host_budget(crate::config::get(), Some(avail), 0);
        }
    }

    fn maybe_refresh_host(&self) {
        if !self.monitor_host_ram.load(Ordering::Relaxed) {
            return;
        }
        {
            let mut last = self.last_host_poll.lock();
            if last.elapsed() < Duration::from_millis(500) {
                return;
            }
            *last = Instant::now();
        }
        let Some(avail) = crate::platform::available_ram_bytes() else {
            return;
        };
        let cfg = crate::config::get();
        if let Some(new_host) = self.refresh_host_budget(cfg, Some(avail), 0) {
            log::debug!(
                "dynamic host RAM spill limit updated to {} MiB",
                new_host >> 20
            );
        }
    }

    /// Total physical RAM bytes observed at device planning time.
    #[must_use]
    pub fn total_ram_bytes(&self) -> u64 {
        self.total_ram_bytes
    }

    /// Recomputes the host spill pool limit from live `MemAvailable`, accounting
    /// for `extra_host_bytes` (such as sparse host-RAM slabs). Applies 4 MiB
    /// hysteresis and returns `Some(new_limit_bytes)` when updated.
    pub fn refresh_host_budget(
        &self,
        cfg: &LayerConfig,
        avail_ram_bytes: Option<u64>,
        extra_host_bytes: u64,
    ) -> Option<u64> {
        let mut st = self.state.lock();
        let our_host = st.host.used().saturating_add(extra_host_bytes);
        let total_cap =
            compute_host_limit_bytes(cfg, self.total_ram_bytes, avail_ram_bytes, our_host);
        let tier_cap = total_cap.saturating_sub(extra_host_bytes);
        if st.host.limit().abs_diff(tier_cap) >= 4 * MIB {
            st.host.set_limit(tier_cap);
            return Some(total_cap);
        }
        None
    }

    /// Updates cached physical GPU VRAM telemetry (`external_vram_bytes` used by
    /// desktop/other processes and `driver_process_vram_bytes` reported for this
    /// process) from live `VK_EXT_memory_budget` `(budget, usage)` samples.
    pub fn update_live_vram_telemetry(&self, samples: &[(u64, u64)]) {
        let st = self.state.lock();
        let mut ext = 0u64;
        let mut proc_used = 0u64;
        let mut saw_budget = false;
        for (&heap, &heap_size) in &st.heap_sizes {
            let (b, u) = samples.get(heap as usize).copied().unwrap_or((0, 0));
            if b > 0 {
                saw_budget = true;
                ext = ext.saturating_add(heap_size.saturating_sub(heap_size.min(b)));
                proc_used = proc_used.saturating_add(u);
            }
        }
        drop(st);
        if saw_budget {
            self.external_vram_bytes.store(ext, Ordering::Relaxed);
            self.driver_process_vram_bytes
                .store(proc_used, Ordering::Relaxed);
        }
    }

    /// Total physical size of all discrete `DEVICE_LOCAL` VRAM heaps in bytes.
    #[must_use]
    pub fn phys_vram_bytes(&self) -> u64 {
        self.phys_vram_bytes
    }

    /// Explicit `--vram-limit-mb` cap in bytes, when configured.
    #[must_use]
    pub fn explicit_vram_cap_bytes(&self) -> Option<u64> {
        self.explicit_vram_cap_bytes
    }

    /// Physical VRAM occupied by external processes (compositor, browser, GSP)
    /// according to the latest `VK_EXT_memory_budget` sample.
    #[must_use]
    pub fn external_vram_bytes(&self) -> u64 {
        self.external_vram_bytes.load(Ordering::Relaxed)
    }

    /// Total physical VRAM used by this process according to the latest
    /// `VK_EXT_memory_budget` `heapUsage` sample.
    #[must_use]
    pub fn driver_process_vram_bytes(&self) -> u64 {
        self.driver_process_vram_bytes.load(Ordering::Relaxed)
    }

    /// Recomputes per-heap VRAM limits from live `(budget, usage)` samples.
    /// Applies 4 MiB hysteresis; returns `Some(new_total_bytes)` when changed.
    pub fn refresh_budgets(
        &self,
        cfg: &LayerConfig,
        samples: &[(u64, u64)],
        extra_vram_bytes: u64,
    ) -> Option<u64> {
        self.update_live_vram_telemetry(samples);
        let mut st = self.state.lock();
        let mut changed = false;
        let mut total = 0u64;
        let keys: Vec<u32> = st.vram.keys().copied().collect();
        for heap in keys {
            let Some(&heap_size) = st.heap_sizes.get(&heap) else {
                continue;
            };
            let (b, u) = samples.get(heap as usize).copied().unwrap_or((0, 0));
            let Some(budget) = st.vram.get_mut(&heap) else {
                continue;
            };
            let our_vram = budget.used().saturating_add(extra_vram_bytes);
            let combined_limit = compute_vram_limit_bytes(cfg, heap_size, b, u, our_vram);
            let new_limit = combined_limit.saturating_sub(extra_vram_bytes);
            if new_limit > 0 && budget.limit().abs_diff(new_limit) >= 4 * MIB {
                budget.set_limit(new_limit);
                changed = true;
            }
            total = total.saturating_add(budget.limit());
        }
        changed.then_some(total)
    }

    /// Heap indices that back pure `DEVICE_LOCAL` types, i.e. real VRAM.
    #[must_use]
    pub fn vram_heaps(&self) -> Vec<u32> {
        self.state.lock().vram.keys().copied().collect()
    }

    /// Memory type index used for spilled host-visible allocations.
    #[must_use]
    pub fn fallback_type(&self) -> u32 {
        self.fallback_type
    }

    /// Bitmask of all non-`DEVICE_LOCAL` `HOST_VISIBLE | HOST_COHERENT` memory types.
    #[must_use]
    pub fn host_visible_mask(&self) -> u32 {
        self.host_visible_mask
    }

    /// Optional non-`HOST_VISIBLE` host-RAM memory type index (e.g. NVIDIA
    /// `memoryTypes[0]`) usable by non-sparse `IMAGE_TILING_OPTIMAL` images.
    #[cfg(test)]
    #[must_use]
    pub fn device_only_fallback_type(&self) -> Option<u32> {
        self.device_only_fallback
    }

    /// Chooses a compatible host-RAM fallback type from `req_type_bits`,
    /// preferring `fallback_type` (`HOST_VISIBLE | HOST_COHERENT`) and falling
    /// back to `device_only_fallback` for optimal-tiling images.
    #[must_use]
    pub fn pick_host_type_for_bits(&self, req_type_bits: u32) -> Option<u32> {
        if self.fallback_type < 32 && (req_type_bits & (1u32 << self.fallback_type)) != 0 {
            return Some(self.fallback_type);
        }
        if let Some(dev_host) = self.device_only_fallback {
            if dev_host < 32 && (req_type_bits & (1u32 << dev_host)) != 0 {
                return Some(dev_host);
            }
        }
        None
    }

    /// Whether `memory_type` is pure `DEVICE_LOCAL` (not `HOST_VISIBLE`).
    #[must_use]
    pub fn is_pure_device_local(&self, memory_type: u32) -> bool {
        matches!(
            self.kinds.get(memory_type as usize),
            Some(Kind::PureDeviceLocal { .. })
        )
    }

    /// Whether `memory_type` is a Resizable BAR type (`DEVICE_LOCAL | HOST_VISIBLE`
    /// sharing the primary VRAM heap).
    #[must_use]
    pub fn is_rebar_device_local(&self, memory_type: u32) -> bool {
        matches!(
            self.kinds.get(memory_type as usize),
            Some(Kind::RebarDeviceLocal { .. })
        )
    }

    /// Whether `memory_type` may legally be redirected to `fallback_type()`.
    #[must_use]
    pub fn is_spillable(&self, memory_type: u32) -> bool {
        matches!(
            self.kinds.get(memory_type as usize),
            Some(
                Kind::PureDeviceLocal { .. }
                    | Kind::RebarDeviceLocal {
                        spillable: true,
                        ..
                    }
            )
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
        let (heap, type_spillable) = match self.kinds.get(memory_type as usize) {
            Some(&Kind::PureDeviceLocal { heap }) => (heap, true),
            Some(&Kind::RebarDeviceLocal { heap, spillable }) => (heap, spillable),
            _ => return Admission::Untracked,
        };
        self.maybe_refresh();
        let mut st = self.state.lock();
        let Some(budget) = st.vram.get_mut(&heap) else {
            return Admission::Untracked;
        };
        // Once a resource shows it cannot live in the fallback type, spilling
        // ahead of an actual failure could break it, so only the budget is kept.
        let preemptive =
            redirectable && type_spillable && !self.incompatible.load(Ordering::Relaxed);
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

    /// Reserves host spill budget; false when the pool is full or host RAM is exhausted.
    pub fn host_reserve(&self, size: u64) -> bool {
        self.maybe_refresh_host();
        self.state.lock().host.try_reserve(size)
    }

    /// Reserves host spill budget unconditionally (last resort after real VRAM OOM).
    pub fn force_host(&self, size: u64) {
        self.state.lock().host.force_reserve(size);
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
            disabled: false,
            mode: Mode::Tier,
            vram_fraction: fraction,
            host_fraction: 0.5,
            vram_headroom_mb: 0,
            vram_limit_mb: None,
            sparse_min_kb: 1024,
            low_watermark_pct: 85,
            high_watermark_pct: 95,
            allow_apps: Vec::new(),
            deny_apps: Vec::new(),
            watchdog_ms: 2000,
            migrate_mbps: 2048,
            report_vram: crate::config::ReportVram::Off,
            hud: crate::config::HudMode::Off,
            hud_alpha: 1.0,
            hud_toggle: None,
            trace_path: None,
        }
    }

    fn tier() -> Tier {
        Tier::plan(&cfg(0.5), &discrete_gpu(), &[], Some(4000 * MIB)).unwrap()
    }

    #[test]
    fn dynamic_limit_ignores_system_ram_heaps() {
        let c = LayerConfig::default();
        let (vram, ram) = (8192 * MIB, 17951 * MIB);
        let samples = [(vram, 0), (ram, 0)];
        assert_eq!(
            sum_vram_limit_bytes(&c, &[vram, 0], &samples, 0),
            Some(compute_vram_limit_bytes(&c, vram, vram, 0, 0))
        );
        // VRAM fully taken by others: the limit drops to 0 instead of staying stale.
        assert_eq!(
            sum_vram_limit_bytes(&c, &[vram, 0], &[(vram, vram), (ram, 0)], 0),
            Some(0)
        );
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
        assert!(Tier::has_discrete_heaps(&discrete_gpu()));
        let mut off = cfg(0.5);
        off.mode = Mode::Passthrough;
        assert!(Tier::plan(&off, &discrete_gpu(), &[], Some(MIB)).is_none());
        let mut uma = discrete_gpu();
        uma.memory_types[1].heap_index = 0;
        uma.memory_types[3].heap_index = 0;
        assert!(!Tier::has_discrete_heaps(&uma));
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

    #[test]
    fn dynamic_budget_uses_min_and_avoids_self_feedback() {
        let mut c = cfg(0.01);
        c.vram_headroom_mb = 256;
        // 0.01 * 8 GiB = ~81 MiB, min(81 MiB, 8 GiB - 256 MiB) = ~81 MiB (not 0).
        let small = compute_vram_limit_bytes(&c, 8192 * MIB, 8192 * MIB, 0, 0);
        assert_eq!(small, (8192.0 * MIB as f64 * 0.01) as u64);

        let mut c2 = cfg(0.9);
        c2.vram_headroom_mb = 100;
        // External usage lowers budget from 1000 MiB to 600 MiB.
        let t = Tier::plan(&c2, &discrete_gpu(), &[1000 * MIB], Some(4000 * MIB)).unwrap();
        assert_eq!(t.admit(0, 500 * MIB, true), Admission::Vram(0));
        // heap_usage == our_vram (500 MiB): no self-shrink feedback loop.
        assert!(t
            .refresh_budgets(&c2, &[(1000 * MIB, 500 * MIB)], 0)
            .is_none());
        // Budget drops to 600 MiB -> limit drops to min(540, 500) = 500 MiB.
        let shrunk = t.refresh_budgets(&c2, &[(600 * MIB, 500 * MIB)], 0);
        assert_eq!(shrunk, Some(500 * MIB));
        // Budget recovers to 1000 MiB -> limit grows back to 900 MiB.
        let grown = t.refresh_budgets(&c2, &[(1000 * MIB, 500 * MIB)], 0);
        assert_eq!(grown, Some(900 * MIB));
    }

    #[test]
    fn rebar_type_sharing_vram_heap_is_accounted_and_spillable() {
        let mut props = discrete_gpu();
        // Put type 2 (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) on heap 0 (ReBAR).
        props.memory_types[2].heap_index = 0;
        // Add type 4 (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED) on heap 0.
        props.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 0,
        };
        props.memory_type_count = 5;

        let t = Tier::plan(&cfg(0.5), &props, &[], Some(4000 * MIB)).unwrap();
        assert!(t.is_pure_device_local(0));
        assert!(!t.is_pure_device_local(2));
        assert!(t.is_spillable(0));
        assert!(t.is_spillable(2));
        // Cached ReBAR cannot spill to uncached fallback type 1 without losing HOST_CACHED.
        assert!(!t.is_spillable(4));

        // ReBAR allocations consume the same VRAM budget as pure DEVICE_LOCAL.
        assert_eq!(t.admit(2, 400 * MIB, true), Admission::Vram(0));
        assert_eq!(t.admit(2, 200 * MIB, true), Admission::Spill(0));
        // Cached ReBAR is still accounted against VRAM, never spilled.
        assert_eq!(t.admit(4, 100 * MIB, true), Admission::Vram(0));
        assert!(t.is_rebar_device_local(2));
        assert!(t.is_rebar_device_local(4));
        assert!(!t.is_rebar_device_local(0));
    }

    #[test]
    fn picks_device_only_host_fallback_for_optimal_images() {
        let mut props = discrete_gpu();
        // Add NVIDIA-style memoryTypes[4]: heapIndex = 1 (host RAM), propertyFlags = 0.
        props.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::empty(),
            heap_index: 1,
        };
        props.memory_type_count = 5;

        let t = Tier::plan(&cfg(0.5), &props, &[], Some(4000 * MIB)).unwrap();
        assert_eq!(t.device_only_fallback_type(), Some(4));
        // Buffers allow type 0 (VRAM) and type 1 (HOST_VISIBLE fallback).
        assert_eq!(t.pick_host_type_for_bits(0b00011), Some(1));
        // Non-sparse OPTIMAL images on NVIDIA allow only type 0 (VRAM) and type 4 (device-only host RAM).
        assert_eq!(t.pick_host_type_for_bits(0b10001), Some(4));
        // VRAM-only mask returns None.
        assert_eq!(t.pick_host_type_for_bits(0b00001), None);
    }

    #[test]
    fn dynamic_host_limit_preserves_headroom_without_self_feedback() {
        const GIB: u64 = 1024 * MIB;
        let mut c = cfg(0.9);
        c.host_fraction = 0.25; // 4 GiB configured cap on 16 GiB RAM

        // Plenty of RAM (10 GiB available, 0 owned) -> full 4 GiB cap.
        assert_eq!(
            compute_host_limit_bytes(&c, 16 * GIB, Some(10 * GIB), 0),
            4 * GIB
        );
        assert!(!is_host_ram_pressured(16 * GIB, Some(10 * GIB)));

        // vkpager allocates 2 GiB (MemAvailable drops from 10 -> 8 GiB): no self-shrink.
        assert_eq!(
            compute_host_limit_bytes(&c, 16 * GIB, Some(8 * GIB), 2 * GIB),
            4 * GIB
        );

        // External processes consume RAM so MemAvailable drops to 1.5 GiB while we own 2 GiB:
        // headroom is 1 GiB -> cap clamps smoothly to 2 GiB + 0.5 GiB = 2.5 GiB.
        assert_eq!(
            compute_host_limit_bytes(&c, 16 * GIB, Some(1536 * MIB), 2 * GIB),
            2560 * MIB
        );

        // MemAvailable drops below 1 GiB headroom (800 MiB) -> pool freezes at current 2 GiB.
        assert!(is_host_ram_pressured(16 * GIB, Some(800 * MIB)));
        assert_eq!(
            compute_host_limit_bytes(&c, 16 * GIB, Some(800 * MIB), 2 * GIB),
            2 * GIB
        );

        // Severe OOM pressure (200 MiB < 512 MiB emergency floor) -> shrinks below our_host.
        assert_eq!(
            compute_host_limit_bytes(&c, 16 * GIB, Some(200 * MIB), 2 * GIB),
            2 * GIB - 312 * MIB
        );
    }

    #[test]
    fn full_8gib_vram_utilization_with_desktop_and_non_sparse_game_allocs() {
        let c = LayerConfig::default(); // vram_fraction = 0.95, headroom = 256 MiB
        let heap_size = 8192 * MIB;
        // Desktop/compositor holds 1780 MiB -> driver reports heapBudget = 6412 MiB.
        let heap_budget = 6412 * MIB;
        // Game already allocated 2900 MiB of dedicated Render Targets / ReBAR buffers.
        let non_sparse_game_vram = 2900 * MIB;
        let sparse_vram = 1000 * MIB;
        let heap_usage = non_sparse_game_vram + sparse_vram;

        // Remaining sparse+vmem limit must allow filling all the way to
        // (heapBudget - 256 MiB headroom) = 6156 MiB total process VRAM (3256 MiB sparse),
        // so total physical GPU VRAM reaches 1780 + 6156 = 7936 / 8192 MiB (96.9%).
        let sparse_limit =
            compute_vram_limit_bytes(&c, heap_size, heap_budget, heap_usage, sparse_vram);
        assert_eq!(sparse_limit, (6412 - 256 - 2900) * MIB);
        assert_eq!(
            1780 * MIB + non_sparse_game_vram + sparse_limit,
            (8192 - 256) * MIB
        );
    }
}

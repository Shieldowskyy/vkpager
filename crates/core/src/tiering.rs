//! Tiering manager: two page pools, a page table and the eviction policy.
//!
//! The manager only does bookkeeping. Every page relocation it decides on is
//! returned as a [`Move`]; the caller (the Vulkan layer) must realize it by
//! copying the data and rebinding.

use std::cmp::Reverse;
use std::collections::HashSet;

use crate::pool::{PageLoc, PagePool, PoolId};
use crate::table::{AllocId, Allocation, PageTable, ResourceClass};
use crate::{Clock, Error};

/// Static configuration of a [`Tiering`] manager.
#[derive(Debug, Clone)]
pub struct Config {
    /// Page size in bytes (default in the layer: 64 KiB).
    pub page_size: u64,
    /// VRAM pool limit in pages.
    pub vram_pages: u64,
    /// Host pool limit in pages.
    pub host_pages: u64,
    /// Width of the use-count window, in submit serials.
    pub use_window: u64,
}

/// One page relocation decided by the manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    /// Owning allocation.
    pub alloc: AllocId,
    /// Page index inside the allocation.
    pub page_index: usize,
    /// Previous location (still valid until the copy completes).
    pub from: PageLoc,
    /// New location.
    pub to: PageLoc,
}

/// Snapshot of pool accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Pages in use in VRAM.
    pub vram_used: u64,
    /// VRAM limit in pages.
    pub vram_limit: u64,
    /// Pages in use in host memory.
    pub host_used: u64,
    /// Host limit in pages.
    pub host_limit: u64,
    /// Number of live allocations.
    pub allocations: usize,
}

/// Page pools + page table + policy.
///
/// Policy: LRU by submit serial, because the layer sees exact serials and so
/// needs no reference-bit sampling (CLOCK). Victims are ordered by
/// (class rank, last use, recent use count, larger first). See DECISIONS.md.
pub struct Tiering {
    vram: PagePool,
    host: PagePool,
    table: PageTable,
    clock: Box<dyn Clock + Send + Sync>,
    serial: u64,
    use_window: u64,
    low_watermark_pct: u8,
    high_watermark_pct: u8,
}

impl Tiering {
    /// Creates a manager with empty pools.
    #[must_use]
    pub fn new(config: &Config, clock: Box<dyn Clock + Send + Sync>) -> Self {
        Self {
            vram: PagePool::new(config.page_size, config.vram_pages),
            host: PagePool::new(config.page_size, config.host_pages),
            table: PageTable::default(),
            clock,
            serial: 0,
            use_window: config.use_window.max(1),
            low_watermark_pct: 85,
            high_watermark_pct: 95,
        }
    }

    /// Sets VRAM low/high watermarks as percentages in `1..=100`.
    pub fn set_watermarks(&mut self, low_pct: u8, high_pct: u8) {
        let high = high_pct.clamp(1, 100);
        let low = low_pct.clamp(1, high);
        self.low_watermark_pct = low;
        self.high_watermark_pct = high;
    }

    /// Returns `(low_pages, high_pages)` computed from the current VRAM limit.
    #[must_use]
    pub fn watermarks(&self) -> (u64, u64) {
        let limit = self.vram.limit();
        let high = limit.saturating_mul(u64::from(self.high_watermark_pct)) / 100;
        let low = limit.saturating_mul(u64::from(self.low_watermark_pct)) / 100;
        (low, high)
    }

    /// Whether every page in `start..start.saturating_add(count)` of `pool` is free.
    #[must_use]
    pub fn is_range_free(&self, pool: PoolId, start: u32, count: u32) -> bool {
        match pool {
            PoolId::Vram => self.vram.is_range_free(start, count),
            PoolId::Host => self.host.is_range_free(start, count),
        }
    }

    /// Page size in bytes.
    #[must_use]
    pub fn page_size(&self) -> u64 {
        self.vram.page_size()
    }

    /// Current pool accounting.
    #[must_use]
    pub fn stats(&self) -> Stats {
        Stats {
            vram_used: self.vram.used(),
            vram_limit: self.vram.limit(),
            host_used: self.host.used(),
            host_limit: self.host.limit(),
            allocations: self.table.len(),
        }
    }

    /// Looks up an allocation.
    pub fn allocation(&self, id: AllocId) -> Result<&Allocation, Error> {
        self.table.get(id)
    }

    /// Returns `(vram_pages, host_pages)` of an allocation.
    pub fn residency(&self, id: AllocId) -> Result<(usize, usize), Error> {
        let pages = &self.table.get(id)?.pages;
        let vram = pages.iter().filter(|p| p.pool == PoolId::Vram).count();
        Ok((vram, pages.len() - vram))
    }

    /// Adjusts pool limits (used by dynamic budgeting).
    pub fn set_limits(&mut self, vram_pages: u64, host_pages: u64) {
        self.vram.set_limit(vram_pages);
        self.host.set_limit(host_pages);
    }

    /// Starts a new submit; serials must not decrease.
    pub fn begin_submit(&mut self, serial: u64) -> Result<(), Error> {
        if serial < self.serial {
            return Err(Error::SerialWentBackwards);
        }
        self.serial = serial;
        Ok(())
    }

    /// Records a use of `id` in the current submit.
    pub fn touch(&mut self, id: AllocId) -> Result<(), Error> {
        let (serial, window, now) = (self.serial, self.use_window, self.clock.now_ns());
        let a = self.table.get_mut(id)?;
        if serial.saturating_sub(a.window_start) >= window {
            a.window_start = serial;
            a.window_uses = 0;
        }
        a.window_uses += 1;
        a.last_serial = serial;
        a.last_access_ns = now;
        Ok(())
    }

    /// Allocates `size` bytes. Returns the id and the evictions it required.
    ///
    /// Pinned classes are placed in VRAM only (evicting others if needed);
    /// other classes prefer VRAM and spill to host. On error nothing is
    /// allocated, though a failed pinned request may already have evicted
    /// other allocations (state stays consistent).
    pub fn allocate(
        &mut self,
        size: u64,
        class: ResourceClass,
    ) -> Result<(AllocId, Vec<Move>), Error> {
        self.allocate_with_filter(size, class, |_| true)
    }

    /// Like [`Self::allocate`], but only considers VRAM victims for which
    /// `can_evict` returns `true`. Non-pinned allocations spill any remaining
    /// pages to host RAM if no eligible VRAM victims remain.
    pub fn allocate_with_filter(
        &mut self,
        size: u64,
        class: ResourceClass,
        can_evict: impl Fn(AllocId) -> bool,
    ) -> Result<(AllocId, Vec<Move>), Error> {
        if size == 0 {
            return Err(Error::InvalidSize);
        }
        let need = size.div_ceil(self.page_size());
        let count = usize::try_from(need).map_err(|_| Error::InvalidSize)?;
        let oom = Error::OutOfMemory {
            requested_pages: need,
        };
        let mut moves = Vec::new();
        let vram_free = self.vram.free();
        let vram_over = self.vram.used().saturating_sub(self.vram.limit());
        if class.is_pinned() {
            let need_evict = vram_over.saturating_add(need.saturating_sub(vram_free));
            let movable = self.host.free().min(self.evictable_vram_pages(&can_evict));
            if movable < need_evict {
                return Err(oom);
            }
        } else if vram_free + self.host.free() < need {
            return Err(oom);
        }
        if vram_free < need {
            if class.is_pinned() {
                self.evict_pages(
                    vram_over.saturating_add(need - vram_free),
                    &mut moves,
                    &can_evict,
                    false,
                );
            } else if vram_over == 0 {
                self.evict_pages(need - vram_free, &mut moves, &can_evict, false);
            }
            // When VRAM is already over-budget (`vram_over > 0`), do not evict
            // non-pinned pages here: eviction would consume `host.free()` without
            // bringing `vram.used` below `vram.limit`, starving `take_pages`.
            // Spill the new non-pinned allocation directly to host instead.
        }
        let pages = self.take_pages(count, class.is_pinned()).ok_or(oom)?;
        let id = self.table.insert(Allocation {
            class,
            size,
            pages,
            last_serial: self.serial,
            last_access_ns: self.clock.now_ns(),
            window_start: self.serial,
            window_uses: 0,
        });
        Ok((id, moves))
    }

    /// Frees an allocation and returns its pages to the pools.
    pub fn free(&mut self, id: AllocId) -> Result<(), Error> {
        let a = self.table.remove(id)?;
        for p in a.pages {
            self.pool_mut(p.pool).release(p.page)?;
        }
        Ok(())
    }

    /// Splits an allocation at page `at`; returns the tail's id.
    pub fn split(&mut self, id: AllocId, at: usize) -> Result<AllocId, Error> {
        let page_size = self.page_size();
        self.table.split(id, at, page_size)
    }

    /// Merges `second` into `first` (same class required).
    pub fn merge(&mut self, first: AllocId, second: AllocId) -> Result<(), Error> {
        self.table.merge(first, second)
    }

    /// Relocates one page; the building block for defragmentation hooks.
    pub fn move_page(&mut self, id: AllocId, page_index: usize, to: PoolId) -> Result<Move, Error> {
        let from = *self
            .table
            .get(id)?
            .pages
            .get(page_index)
            .ok_or(Error::InvalidSplit)?;
        if from.pool == to {
            return Err(Error::InvalidSplit);
        }
        let page = self
            .pool_mut(to)
            .alloc()
            .ok_or(Error::OutOfMemory { requested_pages: 1 })?;
        self.pool_mut(from.pool).release(from.page)?;
        let new = PageLoc { pool: to, page };
        self.table.get_mut(id)?.pages[page_index] = new;
        Ok(Move {
            alloc: id,
            page_index,
            from,
            to: new,
        })
    }

    /// Reverts a sequence of unexecuted moves in reverse order, restoring the
    /// exact prior `(pool, page)` locations without losing pages.
    ///
    /// Moves whose allocation has already been freed are skipped because their
    /// pages were already returned to the pools.
    pub fn revert_moves(&mut self, moves: &[Move]) -> Result<(), Error> {
        for m in moves.iter().rev() {
            let cur = match self.table.get(m.alloc) {
                Ok(a) => a
                    .pages
                    .get(m.page_index)
                    .copied()
                    .ok_or(Error::InvalidSplit)?,
                Err(Error::UnknownAllocation(_)) => continue,
                Err(e) => return Err(e),
            };
            if cur != m.to {
                return Err(Error::InvariantViolated("revert target mismatch"));
            }
            self.pool_mut(m.to.pool).release(m.to.page)?;
            self.pool_mut(m.from.pool).alloc_exact(m.from.page)?;
            self.table.get_mut(m.alloc)?.pages[m.page_index] = m.from;
        }
        Ok(())
    }

    /// Relocates non-pinned, non-protected VRAM pages from higher-index slabs
    /// into lower-index free holes so upper slabs can drain and be reclaimed.
    #[must_use]
    pub fn compact_vram(&mut self, pages_per_slab: u32, max_moves: usize) -> Vec<Move> {
        let mut moves = Vec::new();
        if pages_per_slab == 0 || max_moves == 0 || self.vram.lowest_free().is_none() {
            return moves;
        }
        let mut high_pages: Vec<(u32, AllocId, usize)> = Vec::new();
        for (id, a) in self.table.iter() {
            if a.class.is_pinned() || self.is_protected(a) {
                continue;
            }
            for (idx, p) in a.pages.iter().enumerate() {
                if p.pool == PoolId::Vram {
                    high_pages.push((p.page, id, idx));
                }
            }
        }
        // Highest page indices first so upper slabs empty out completely.
        high_pages.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (src_page, id, page_index) in high_pages {
            if moves.len() >= max_moves {
                break;
            }
            let Some(dst_page) = self.vram.lowest_free() else {
                break;
            };
            if dst_page / pages_per_slab >= src_page / pages_per_slab {
                break;
            }
            if self.vram.alloc_exact(dst_page).is_err() {
                break;
            }
            if self.vram.release(src_page).is_err() {
                let _ = self.vram.release(dst_page);
                break;
            }
            let from = PageLoc {
                pool: PoolId::Vram,
                page: src_page,
            };
            let to = PageLoc {
                pool: PoolId::Vram,
                page: dst_page,
            };
            if let Ok(a) = self.table.get_mut(id) {
                a.pages[page_index] = to;
                moves.push(Move {
                    alloc: id,
                    page_index,
                    from,
                    to,
                });
            }
        }
        moves
    }

    /// Evicts up to `want` movable VRAM pages to host RAM so external pinned
    /// or non-sparse VRAM allocations (such as Ray Tracing BVHs, BDA buffers,
    /// Render Targets, or Resizable BAR upload buffers) fit inside VRAM.
    #[must_use]
    pub fn evict_vram_pages(&mut self, want: u64) -> Vec<Move> {
        self.evict_vram_pages_with_filter(want, |_| true)
    }

    /// Like [`Self::evict_vram_pages`], skipping allocations where `can_evict`
    /// returns `false` so blocked victims do not stall VRAM eviction.
    #[must_use]
    pub fn evict_vram_pages_with_filter(
        &mut self,
        want: u64,
        can_evict: impl Fn(AllocId) -> bool,
    ) -> Vec<Move> {
        let mut moves = Vec::new();
        if want > 0 {
            let done = self.evict_pages(want, &mut moves, &can_evict, false);
            if done < want {
                // Under emergency VRAM pressure (e.g., bindless games touching
                // nearly every texture per submit), fall back to non-pinned
                // current-submit allocations so VRAM does not overflow to PCIe.
                self.evict_pages(want - done, &mut moves, &can_evict, true);
            }
        }
        moves
    }

    /// Trims VRAM back toward the low watermark when above the high watermark
    /// (for example after a dynamic budget shrink), then promotes host pages of
    /// allocations used in the current submit up to the high watermark.
    ///
    /// `budget` bounds the number of page moves per call; it is soft and may
    /// be exceeded by one eviction. Returns the moves the caller must realize.
    pub fn rebalance(&mut self, budget: usize) -> Vec<Move> {
        self.rebalance_with_filter(budget, |_| true)
    }

    /// Like [`Self::rebalance`], skipping allocations where `can_migrate`
    /// returns `false` during both eviction and promotion so blocked images
    /// (for example under foreign queue-family ownership) do not cause
    /// head-of-line blocking.
    pub fn rebalance_with_filter(
        &mut self,
        budget: usize,
        can_migrate: impl Fn(AllocId) -> bool,
    ) -> Vec<Move> {
        let mut moves = Vec::new();
        if budget == 0 {
            return moves;
        }
        let (low_pages, high_pages) = self.watermarks();

        // Step A: drain excess VRAM down toward low_pages when over high_pages.
        if self.vram.used() > high_pages {
            let excess = self.vram.used().saturating_sub(low_pages);
            let want = excess.min(budget as u64);
            let done = self.evict_pages(want, &mut moves, &can_migrate, false);
            if done < want {
                // Bindless games can mark almost all textures as touched in the
                // current submit; when over `high_pages`, allow evicting
                // non-pinned protected allocations after cold ones run out.
                self.evict_pages(want - done, &mut moves, &can_migrate, true);
            }
            // Do not immediately promote freshly evicted pages back up to
            // `high_pages` in the same rebalance call (avoids bindless ping-pong).
            return moves;
        }

        // Step B: promote hot allocations up to high_pages.
        if self.serial == 0 || high_pages == 0 || self.vram.used() > high_pages {
            return moves;
        }
        for id in self.promotion_candidates() {
            if !can_migrate(id) {
                continue;
            }
            let host_idx = self.host_page_indices(id);
            for idx in host_idx {
                if moves.len() >= budget {
                    return moves;
                }
                if self.vram.used() >= high_pages
                    && self.evict_pages(1, &mut moves, &can_migrate, false) == 0
                {
                    return moves;
                }
                match self.move_page(id, idx, PoolId::Vram) {
                    Ok(m) => moves.push(m),
                    Err(_) => return moves,
                }
            }
        }
        moves
    }

    /// Verifies internal consistency; used by tests and debug builds.
    pub fn check_invariants(&self) -> Result<(), Error> {
        let mut seen = HashSet::new();
        let (mut vram, mut host) = (0u64, 0u64);
        for (_, a) in self.table.iter() {
            let expect = a.size.div_ceil(self.page_size());
            if a.pages.len() as u64 != expect {
                return Err(Error::InvariantViolated("page count does not match size"));
            }
            if a.class.is_pinned() && a.pages.iter().any(|p| p.pool != PoolId::Vram) {
                return Err(Error::InvariantViolated("pinned page outside VRAM"));
            }
            for p in &a.pages {
                if !seen.insert((p.pool, p.page)) {
                    return Err(Error::InvariantViolated("page owned twice"));
                }
                let pool = if p.pool == PoolId::Vram {
                    vram += 1;
                    &self.vram
                } else {
                    host += 1;
                    &self.host
                };
                if !pool.is_allocated(p.page) {
                    return Err(Error::InvariantViolated("mapped page not allocated"));
                }
            }
        }
        if vram != self.vram.used() || host != self.host.used() {
            return Err(Error::InvariantViolated("pool accounting mismatch"));
        }
        Ok(())
    }

    fn pool_mut(&mut self, id: PoolId) -> &mut PagePool {
        match id {
            PoolId::Vram => &mut self.vram,
            PoolId::Host => &mut self.host,
        }
    }

    /// Takes `count` pages, VRAM first (VRAM only when `vram_only`).
    fn take_pages(&mut self, count: usize, vram_only: bool) -> Option<Vec<PageLoc>> {
        let mut pages: Vec<PageLoc> = Vec::with_capacity(count);
        for _ in 0..count {
            let loc = if let Some(page) = self.vram.alloc() {
                Some(PageLoc {
                    pool: PoolId::Vram,
                    page,
                })
            } else if vram_only {
                None
            } else {
                self.host.alloc().map(|page| PageLoc {
                    pool: PoolId::Host,
                    page,
                })
            };
            let Some(loc) = loc else {
                // Roll back so a failed request leaves the pools untouched.
                for p in pages {
                    let _ = self.pool_mut(p.pool).release(p.page);
                }
                return None;
            };
            pages.push(loc);
        }
        Some(pages)
    }

    /// Allocations used in this submit are the hot set and must not be evicted.
    fn is_protected(&self, a: &Allocation) -> bool {
        self.serial > 0 && a.last_serial == self.serial
    }

    fn is_victim_candidate(&self, a: &Allocation, allow_protected: bool) -> bool {
        if a.class.is_pinned() || !a.pages.iter().any(|p| p.pool == PoolId::Vram) {
            return false;
        }
        if self.is_protected(a) {
            // Only read-only sampled textures may be force-evicted while touched
            // in the current submit; active STORAGE / RT / geometry resources stay in VRAM.
            allow_protected && matches!(a.class, ResourceClass::Texture)
        } else {
            true
        }
    }

    fn evictable_vram_pages(&self, can_evict: &impl Fn(AllocId) -> bool) -> u64 {
        self.table
            .iter()
            .filter(|(id, a)| self.is_victim_candidate(a, false) && can_evict(*id))
            .map(|(_, a)| a.pages.iter().filter(|p| p.pool == PoolId::Vram).count() as u64)
            .sum()
    }

    fn pick_victim(
        &self,
        can_evict: &impl Fn(AllocId) -> bool,
        allow_protected: bool,
    ) -> Option<AllocId> {
        self.table
            .iter()
            .filter(|(id, a)| self.is_victim_candidate(a, allow_protected) && can_evict(*id))
            .min_by_key(|(id, a)| {
                (
                    a.class.eviction_rank(),
                    a.last_serial,
                    a.recent_uses(self.serial, self.use_window),
                    Reverse(a.pages.len()),
                    *id,
                )
            })
            .map(|(id, _)| id)
    }

    /// Moves up to `want` VRAM pages to host; returns how many moved.
    fn evict_pages(
        &mut self,
        want: u64,
        moves: &mut Vec<Move>,
        can_evict: &impl Fn(AllocId) -> bool,
        allow_protected: bool,
    ) -> u64 {
        let mut done = 0;
        while done < want {
            let Some(victim) = self.pick_victim(can_evict, allow_protected) else {
                break;
            };
            let indices: Vec<usize> = match self.table.get(victim) {
                Ok(a) => a
                    .pages
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.pool == PoolId::Vram)
                    .map(|(i, _)| i)
                    .collect(),
                Err(_) => break,
            };
            for idx in indices {
                if done >= want {
                    break;
                }
                match self.move_page(victim, idx, PoolId::Host) {
                    Ok(m) => {
                        moves.push(m);
                        done += 1;
                    }
                    // Host is full: nothing more can be evicted.
                    Err(_) => return done,
                }
            }
        }
        done
    }

    fn promotion_candidates(&self) -> Vec<AllocId> {
        let mut c: Vec<_> = self
            .table
            .iter()
            .filter(|(_, a)| {
                !a.class.is_pinned()
                    && a.last_serial == self.serial
                    && a.pages.iter().any(|p| p.pool == PoolId::Host)
            })
            .map(|(id, a)| {
                (
                    Reverse(a.recent_uses(self.serial, self.use_window)),
                    a.pages.len(),
                    id,
                )
            })
            .collect();
        c.sort();
        c.into_iter().map(|(_, _, id)| id).collect()
    }

    fn host_page_indices(&self, id: AllocId) -> Vec<usize> {
        self.table.get(id).map_or_else(
            |_| Vec::new(),
            |a| {
                a.pages
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.pool == PoolId::Host)
                    .map(|(i, _)| i)
                    .collect()
            },
        )
    }
}

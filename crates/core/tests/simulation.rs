//! Deterministic workload simulation with a fake clock.

use vkpager_core::{AllocId, Config, ManualClock, PoolId, ResourceClass, Tiering};

const PAGE: u64 = 64 * 1024;

fn manager(vram: u64, host: u64) -> Tiering {
    let cfg = Config {
        page_size: PAGE,
        vram_pages: vram,
        host_pages: host,
        use_window: 8,
    };
    Tiering::new(&cfg, Box::new(ManualClock::new()))
}

/// xorshift: deterministic, no external crate needed.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn working_set_1_5x_vram_converges_without_loss() {
    let (vram, host) = (1000, 1000);
    let mut t = manager(vram, host);
    let mut ids: Vec<AllocId> = Vec::new();
    // 150 allocations x 10 pages = 1.5x the VRAM pool.
    for _ in 0..150 {
        let (id, _) = t.allocate(10 * PAGE, ResourceClass::Texture).unwrap();
        ids.push(id);
    }
    let total_pages = 1500;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let hot = &ids[100..130]; // deliberately not the first-placed ones
    for serial in 1..=200 {
        t.begin_submit(serial).unwrap();
        for id in hot {
            t.touch(*id).unwrap();
        }
        // plus a little random cold traffic
        for _ in 0..5 {
            let i = (rng.next() % 150) as usize;
            t.touch(ids[i]).unwrap();
        }
        let moves = t.rebalance(64);
        assert!(moves.len() <= 65, "budget exceeded: {}", moves.len());
        t.check_invariants().unwrap();
        let s = t.stats();
        assert!(s.vram_used <= vram && s.host_used <= host);
        assert_eq!(s.vram_used + s.host_used, total_pages, "a page was lost");
    }
    // After warm-up the hot set must be fully resident in VRAM.
    for id in hot {
        assert_eq!(
            t.residency(*id).unwrap().1,
            0,
            "hot allocation not promoted"
        );
    }
}

#[test]
fn pinned_never_evicted() {
    let mut t = manager(100, 100);
    let (pinned, _) = t.allocate(60 * PAGE, ResourceClass::Pinned).unwrap();
    let (rt, _) = t.allocate(20 * PAGE, ResourceClass::RenderTarget).unwrap();
    t.begin_submit(1).unwrap();
    // 40 more pages than VRAM can hold alongside the pinned data.
    let (tex, _) = t.allocate(80 * PAGE, ResourceClass::Texture).unwrap();
    assert_eq!(t.residency(pinned).unwrap().1, 0);
    assert_eq!(t.residency(rt).unwrap().1, 0);
    assert!(t.residency(tex).unwrap().1 >= 60);
    t.check_invariants().unwrap();
}

#[test]
fn pinned_allocation_evicts_others_or_fails_cleanly() {
    let mut t = manager(100, 50);
    let (tex, _) = t.allocate(100 * PAGE, ResourceClass::Texture).unwrap();
    let (_, moves) = t.allocate(30 * PAGE, ResourceClass::Pinned).unwrap();
    assert_eq!(moves.len(), 30);
    assert_eq!(t.residency(tex).unwrap().1, 30);
    // Only 20 host pages remain and 70 VRAM pages are evictable: 90 > 70 free + 20.
    assert!(t.allocate(91 * PAGE, ResourceClass::Pinned).is_err());
    t.check_invariants().unwrap();
}

#[test]
fn evict_vram_pages_spares_higher_priority_storage_and_geometry_first() {
    let mut t = manager(100, 100);
    let (storage_cache, _) = t
        .allocate(40 * PAGE, ResourceClass::GeometryBuffer)
        .unwrap();
    let (sampled_tex, _) = t.allocate(60 * PAGE, ResourceClass::Texture).unwrap();
    t.begin_submit(1).unwrap();
    t.touch(storage_cache).unwrap();
    t.touch(sampled_tex).unwrap();
    // Advance to submit 2 so neither allocation is protected by the current submit.
    t.begin_submit(2).unwrap();

    let moves = t.evict_vram_pages(50);
    assert_eq!(moves.len(), 50);
    // All 50 evicted pages come from `Texture` (rank 1), leaving `GeometryBuffer` (rank 2) 100% in VRAM.
    assert_eq!(t.residency(storage_cache).unwrap(), (40, 0));
    assert_eq!(t.residency(sampled_tex).unwrap(), (10, 50));
    t.check_invariants().unwrap();
}

#[test]
fn split_and_merge_preserve_pages() {
    let mut t = manager(100, 100);
    let (id, _) = t
        .allocate(10 * PAGE, ResourceClass::GeometryBuffer)
        .unwrap();
    let tail = t.split(id, 4).unwrap();
    assert_eq!(t.allocation(id).unwrap().pages.len(), 4);
    assert_eq!(t.allocation(tail).unwrap().pages.len(), 6);
    t.check_invariants().unwrap();
    t.merge(id, tail).unwrap();
    assert_eq!(t.allocation(id).unwrap().pages.len(), 10);
    t.check_invariants().unwrap();
    assert!(t.split(id, 0).is_err());
}

#[test]
fn out_of_memory_leaves_state_untouched() {
    let mut t = manager(10, 10);
    t.allocate(15 * PAGE, ResourceClass::Texture).unwrap();
    let before = t.stats();
    assert!(t.allocate(6 * PAGE, ResourceClass::Texture).is_err());
    assert_eq!(t.stats(), before);
    t.check_invariants().unwrap();
}

#[test]
fn dynamic_budget_shrink_and_grow_with_watermarks() {
    let mut t = manager(1000, 1000);
    let mut ids = Vec::new();
    // Fill 900 pages across 9 allocations of 100 pages each.
    for _ in 0..9 {
        let (id, _) = t.allocate(100 * PAGE, ResourceClass::Texture).unwrap();
        ids.push(id);
    }
    t.begin_submit(1).unwrap();
    for &id in &ids[..3] {
        t.touch(id).unwrap();
    }

    // Shrink VRAM budget to 400 pages (low=340, high=380).
    t.set_limits(400, 1000);
    for serial in 2..=30 {
        t.begin_submit(serial).unwrap();
        t.rebalance(64);
        t.check_invariants().unwrap();
    }
    let shrunk = t.stats();
    assert!(
        shrunk.vram_used <= 340,
        "expected VRAM drained to <= 340, got {}",
        shrunk.vram_used
    );
    assert_eq!(shrunk.vram_used + shrunk.host_used, 900);

    // Free upper allocations and verify lowest-first packing frees upper range.
    t.begin_submit(31).unwrap();
    for &id in &ids[6..] {
        t.free(id).unwrap();
    }
    t.set_limits(1000, 1000);
    for serial in 32..=60 {
        t.begin_submit(serial).unwrap();
        for &id in &ids[..6] {
            t.touch(id).unwrap();
        }
        t.rebalance(64);
        t.check_invariants().unwrap();
    }
    let grown = t.stats();
    assert!(grown.vram_used <= 950, "expected <= high watermark (950)");
    assert_eq!(grown.vram_used + grown.host_used, 600);
    assert!(
        grown.vram_used >= 570,
        "hot allocations should promote back"
    );
}

#[test]
fn long_soak_churn_no_leaks() {
    let mut t = manager(256, 512);
    let mut ids: Vec<AllocId> = Vec::new();
    let mut rng = Rng(0xC0FF_EE42_1337_BABE);
    for serial in 1..=10_000u64 {
        t.begin_submit(serial).unwrap();
        if serial % 200 == 0 {
            let vram = 128 + (rng.next() % 192);
            t.set_limits(vram, 512);
        }
        match rng.next() % 5 {
            0 | 1 => {
                let pages = 1 + (rng.next() % 24);
                let class = if rng.next() % 8 == 0 {
                    ResourceClass::Pinned
                } else {
                    ResourceClass::Texture
                };
                if let Ok((id, _)) = t.allocate(pages * PAGE, class) {
                    ids.push(id);
                }
            }
            2 if !ids.is_empty() => {
                let idx = (rng.next() % ids.len() as u64) as usize;
                t.free(ids.swap_remove(idx)).unwrap();
            }
            3 if !ids.is_empty() => {
                let idx = (rng.next() % ids.len() as u64) as usize;
                t.touch(ids[idx]).unwrap();
            }
            _ => {}
        }
        if serial % 4 == 0 {
            t.rebalance(32);
        }
        if serial % 50 == 0 {
            t.check_invariants().unwrap();
        }
    }
    for id in ids {
        t.free(id).unwrap();
    }
    let s = t.stats();
    assert_eq!((s.vram_used, s.host_used, s.allocations), (0, 0, 0));
}

#[test]
fn revert_moves_restores_exact_locations_and_invariants() {
    let mut t = manager(16, 16);
    let (a, _) = t.allocate(16 * PAGE, ResourceClass::Texture).unwrap();
    let (b, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    let before_a = t.allocation(a).unwrap().pages.clone();
    let before_b = t.allocation(b).unwrap().pages.clone();

    t.begin_submit(1).unwrap();
    t.touch(b).unwrap();
    let moves = t.rebalance(16);
    assert!(!moves.is_empty());
    // Suppose only the first 2 moves completed on GPU and the rest failed.
    let split = 2.min(moves.len());
    t.revert_moves(&moves[split..]).unwrap();
    t.check_invariants().unwrap();
    // Reverting the remaining prefix restores the exact pre-rebalance state.
    t.revert_moves(&moves[..split]).unwrap();
    t.check_invariants().unwrap();
    assert_eq!(t.allocation(a).unwrap().pages, before_a);
    assert_eq!(t.allocation(b).unwrap().pages, before_b);
}

#[test]
fn compact_vram_drains_upper_slab_into_lower_holes() {
    let mut t = manager(64, 64);
    let (a, _) = t.allocate(16 * PAGE, ResourceClass::Texture).unwrap();
    let (b, _) = t.allocate(16 * PAGE, ResourceClass::Texture).unwrap();
    let (c, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    // Free slab 0 (`a`), leaving slab 1 (`b` + `c` pages 16..40) occupied.
    t.free(a).unwrap();
    assert!(!t.is_range_free(PoolId::Vram, 16, 16));
    assert!(!t.is_range_free(PoolId::Vram, 32, 16));

    // Compact with 16 pages per slab: `c` (slab 2) and part of `b` move into slab 0.
    let moves = t.compact_vram(16, 16);
    assert!(!moves.is_empty());
    t.check_invariants().unwrap();
    assert!(t.is_range_free(PoolId::Vram, 32, 16));
    // Verify revert works on intra-VRAM compaction moves too.
    t.revert_moves(&moves).unwrap();
    t.check_invariants().unwrap();
    assert!(!t.is_range_free(PoolId::Vram, 32, 16));
    let _ = (b, c);
}

#[test]
fn allocate_with_filter_skips_blocked_victims_and_spills_to_host() {
    let mut t = manager(16, 16);
    let (blocked, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    let (allowed, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();

    // Blocking `blocked` forces eviction to pick `allowed` even though `blocked` is older.
    let (c, moves) = t
        .allocate_with_filter(8 * PAGE, ResourceClass::Texture, |id| id != blocked)
        .unwrap();
    assert_eq!(moves.len(), 8);
    assert!(moves.iter().all(|m| m.alloc == allowed));
    assert!(t
        .allocation(blocked)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    assert!(t
        .allocation(c)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    t.check_invariants().unwrap();

    // When all VRAM victims are blocked, a non-pinned allocation spills to host RAM
    // with zero evictions instead of returning OutOfMemory.
    let (d, moves2) = t
        .allocate_with_filter(8 * PAGE, ResourceClass::Texture, |_| false)
        .unwrap();
    assert!(moves2.is_empty());
    assert!(t
        .allocation(d)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Host));
    t.check_invariants().unwrap();
}

#[test]
fn rebalance_and_evict_with_filter_avoid_head_of_line_blocking() {
    let mut t = manager(16, 16);
    t.set_watermarks(50, 75);
    let (blocked_cold, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    let (allowed_next, _) = t.allocate(8 * PAGE, ResourceClass::Texture).unwrap();

    // Above high watermark (16 > 12): `blocked_cold` is oldest, but must be
    // skipped so `rebalance_with_filter` still evicts `allowed_next`.
    let moves = t.rebalance_with_filter(8, |id| id != blocked_cold);
    assert_eq!(moves.len(), 8);
    assert!(moves.iter().all(|m| m.alloc == allowed_next));
    assert!(t
        .allocation(blocked_cold)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    assert!(t
        .allocation(allowed_next)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Host));
    t.check_invariants().unwrap();

    // Also verify `evict_vram_pages_with_filter` skips blocked oldest victims.
    let mut t2 = manager(16, 16);
    let (blocked, _) = t2.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    let (allowed, _) = t2.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    let ev = t2.evict_vram_pages_with_filter(8, |id| id != blocked);
    assert_eq!(ev.len(), 8);
    assert!(ev.iter().all(|m| m.alloc == allowed));
    assert!(t2
        .allocation(blocked)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    t2.check_invariants().unwrap();
}

#[test]
fn over_budget_rebalance_and_evict_drain_bindless_protected_textures() {
    let mut t = manager(20, 20);
    t.set_watermarks(50, 75);
    let (pinned, _) = t.allocate(4 * PAGE, ResourceClass::RenderTarget).unwrap();
    let (storage, _) = t.allocate(4 * PAGE, ResourceClass::GeometryBuffer).unwrap();
    let (tex1, _) = t.allocate(6 * PAGE, ResourceClass::Texture).unwrap();
    let (tex2, _) = t.allocate(6 * PAGE, ResourceClass::Texture).unwrap();

    // Simulate bindless descriptor table touching every resource in the current submit.
    t.begin_submit(1).unwrap();
    t.touch(pinned).unwrap();
    t.touch(storage).unwrap();
    t.touch(tex1).unwrap();
    t.touch(tex2).unwrap();

    // Shrink limit so VRAM (20) exceeds high watermark (6) and target low is 4.
    // Only protected `Texture` pages (12) may be evicted; `pinned` (4) and active
    // `GeometryBuffer` / STORAGE (4) remain in VRAM.
    t.set_limits(8, 20);
    let moves = t.rebalance_with_filter(20, |_| true);
    assert_eq!(moves.len(), 12);
    assert_eq!(t.stats().vram_used, 8);
    assert!(t
        .allocation(pinned)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    assert!(t
        .allocation(storage)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    assert!(t
        .allocation(tex1)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Host));
    assert!(t
        .allocation(tex2)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Host));
    t.check_invariants().unwrap();

    // Also verify `evict_vram_pages_with_filter` drains protected non-pinned textures.
    let mut t2 = manager(16, 16);
    let (p2, _) = t2.allocate(4 * PAGE, ResourceClass::RenderTarget).unwrap();
    let (x2, _) = t2.allocate(8 * PAGE, ResourceClass::Texture).unwrap();
    t2.begin_submit(1).unwrap();
    t2.touch(p2).unwrap();
    t2.touch(x2).unwrap();
    let ev = t2.evict_vram_pages_with_filter(8, |_| true);
    assert_eq!(ev.len(), 8);
    assert!(ev.iter().all(|m| m.alloc == x2));
    assert!(t2
        .allocation(p2)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Vram));
    t2.check_invariants().unwrap();
}

#[test]
fn allocate_over_budget_vram_spills_to_host_without_starving_itself() {
    // Regression test: when dynamic budget shrink leaves `vram.used > vram.limit`,
    // allocating a non-pinned texture with exact `host.free() == need` must NOT
    // evict VRAM->Host first (which would burn `host.free()` without freeing any
    // VRAM below `vram.limit` and fail `take_pages` with OutOfMemory).
    let mut t = manager(20, 4);
    let (_old, _) = t.allocate(20 * PAGE, ResourceClass::Texture).unwrap();
    t.begin_submit(1).unwrap();
    // Shrink VRAM limit far below `vram.used` (20 > 8), leaving 0 VRAM free and 4 Host free.
    t.set_limits(8, 4);

    let (new_tex, moves) = t.allocate(4 * PAGE, ResourceClass::Texture).unwrap();
    assert!(moves.is_empty());
    assert!(t
        .allocation(new_tex)
        .unwrap()
        .pages
        .iter()
        .all(|p| p.pool == PoolId::Host));
    t.check_invariants().unwrap();
}

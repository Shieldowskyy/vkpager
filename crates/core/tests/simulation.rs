//! Deterministic workload simulation with a fake clock.

use vkpager_core::{AllocId, Config, ManualClock, ResourceClass, Tiering};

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

//! Property tests: random operation sequences never break invariants.

use proptest::prelude::*;
use vkpager_core::{AllocId, Config, ManualClock, ResourceClass, Tiering};

#[derive(Debug, Clone)]
enum Op {
    Alloc(u64, u8),
    Free(usize),
    Touch(usize),
    Submit,
    Rebalance(usize),
    Split(usize, usize),
    Merge(usize, usize),
    Limits(u64, u64),
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        (1u64..40, 0u8..5).prop_map(|(p, c)| Op::Alloc(p, c)),
        any::<usize>().prop_map(Op::Free),
        any::<usize>().prop_map(Op::Touch),
        Just(Op::Submit),
        (0usize..32).prop_map(Op::Rebalance),
        (any::<usize>(), 0usize..40).prop_map(|(i, a)| Op::Split(i, a)),
        (any::<usize>(), any::<usize>()).prop_map(|(a, b)| Op::Merge(a, b)),
        (0u64..200, 0u64..200).prop_map(|(v, h)| Op::Limits(v, h)),
    ]
}

fn class(c: u8) -> ResourceClass {
    match c {
        0 => ResourceClass::Pinned,
        1 => ResourceClass::RenderTarget,
        2 => ResourceClass::Texture,
        3 => ResourceClass::GeometryBuffer,
        _ => ResourceClass::Staging,
    }
}

proptest! {
    #[test]
    fn invariants_hold(ops in proptest::collection::vec(op(), 1..200)) {
        let cfg = Config { page_size: 4096, vram_pages: 100, host_pages: 100, use_window: 4 };
        let mut t = Tiering::new(&cfg, Box::new(ManualClock::new()));
        let mut ids: Vec<AllocId> = Vec::new();
        let mut serial = 0;
        let pick = |ids: &Vec<AllocId>, i: usize| (!ids.is_empty()).then(|| i % ids.len());
        for op in ops {
            match op {
                Op::Alloc(p, c) => {
                    if let Ok((id, _)) = t.allocate(p * 4096, class(c)) { ids.push(id); }
                }
                Op::Free(i) => if let Some(i) = pick(&ids, i) {
                    t.free(ids.swap_remove(i)).unwrap();
                },
                Op::Touch(i) => if let Some(i) = pick(&ids, i) { t.touch(ids[i]).unwrap(); },
                Op::Submit => { serial += 1; t.begin_submit(serial).unwrap(); }
                Op::Rebalance(b) => { t.rebalance(b); }
                Op::Split(i, at) => if let Some(i) = pick(&ids, i) {
                    if let Ok(tail) = t.split(ids[i], at) { ids.push(tail); }
                },
                Op::Merge(a, b) => if let (Some(a), Some(b)) = (pick(&ids, a), pick(&ids, b)) {
                    if a != b {
                        let (first, second) = (ids[a], ids[b]);
                        if t.merge(first, second).is_ok() {
                            ids.retain(|x| *x != second);
                        }
                    }
                },
                Op::Limits(v, h) => t.set_limits(v, h),
            }
            t.check_invariants().unwrap();
        }
        for id in ids { t.free(id).unwrap(); }
        let s = t.stats();
        prop_assert_eq!((s.vram_used, s.host_used, s.allocations), (0, 0, 0));
    }
}

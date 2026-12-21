//! Replays traces recorded from real runs (vkcube and the capped GPU probe)
//! into the policy: invariants must hold after every event and every touched
//! handle must have been announced first.

use vkpager_core::{parse_trace, replay, Config, ManualClock, Tiering};

fn manager(vram: u64, host: u64) -> Tiering {
    let cfg = Config {
        page_size: 64 * 1024,
        vram_pages: vram,
        host_pages: host,
        use_window: 8,
    };
    Tiering::new(&cfg, Box::new(ManualClock::new()))
}

#[test]
fn probe_trace_replays_with_eviction_and_promotion() {
    let events = parse_trace(include_str!("data/probe.trace")).unwrap();
    // 4 x 16 MiB chunks = 1024 pages, but only 600 fit in VRAM.
    let mut t = manager(600, 1000);
    let r = replay(&events, &mut t, 64).unwrap();
    assert_eq!(r.submits, 4);
    assert_eq!(r.unknown_touches, 0);
    assert_eq!(r.dropped_allocs, 0);
    assert!(r.moves > 0, "pressure must cause page moves");
}

#[test]
fn probe_stream_is_one_distinct_chunk_per_submit() {
    use vkpager_core::TraceEvent;
    let events = parse_trace(include_str!("data/probe.trace")).unwrap();
    let mut seen = Vec::new();
    for e in &events {
        if let TraceEvent::Submit { handles, .. } = e {
            assert_eq!(handles.len(), 1);
            assert!(!seen.contains(&handles[0]));
            seen.push(handles[0]);
        }
    }
    assert_eq!(seen.len(), 4);
}

#[test]
fn vkcube_trace_replays_cleanly() {
    let events = parse_trace(include_str!("data/vkcube.trace")).unwrap();
    let mut t = manager(20, 100);
    let r = replay(&events, &mut t, 8).unwrap();
    assert!(r.submits > 100);
    assert_eq!(r.unknown_touches, 0);
}

//! Micro-benchmarks of the hot paths.

use criterion::{criterion_group, criterion_main, Criterion};
use vkpager_core::{Config, ManualClock, ResourceClass, Tiering};

fn setup(n: usize) -> (Tiering, Vec<vkpager_core::AllocId>) {
    let cfg = Config {
        page_size: 65536,
        vram_pages: 4096,
        host_pages: 4096,
        use_window: 8,
    };
    let mut t = Tiering::new(&cfg, Box::new(ManualClock::new()));
    let ids = (0..n)
        .filter_map(|_| t.allocate(32 * 65536, ResourceClass::Texture).ok())
        .map(|(id, _)| id)
        .collect();
    (t, ids)
}

fn benches(c: &mut Criterion) {
    let (mut t, ids) = setup(200);
    let mut serial = 0;
    c.bench_function("touch", |b| {
        b.iter(|| {
            for id in &ids {
                let _ = t.touch(*id);
            }
        });
    });
    c.bench_function("submit_rebalance_200_allocs", |b| {
        b.iter(|| {
            serial += 1;
            let _ = t.begin_submit(serial);
            for id in ids.iter().step_by(3) {
                let _ = t.touch(*id);
            }
            t.rebalance(64)
        });
    });
}

criterion_group!(group, benches);
criterion_main!(group);

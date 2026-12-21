//! Repeated create -> render -> verify -> destroy GPU soak test (`gpu-soak`).

use std::time::{Duration, Instant};

use ash::vk;

use crate::bench::{self, BENCH_HARD_CAP_MIB};
use crate::gpu::GpuError;
use crate::stats;

/// Parameters for `gpu-soak`.
pub struct SoakArgs {
    /// If `> 0`, run until this many seconds elapse; otherwise run `cycles`.
    pub duration_secs: u64,
    pub cycles: usize,
    pub working_set_mib: u64,
    pub frames_per_cycle: usize,
}

fn read_vm_rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|n| n.parse::<u64>().ok())
            })
            .unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Runs the soak test and returns `(json, success)`.
pub fn run(args: &SoakArgs) -> (String, bool) {
    let ws_mib = args.working_set_mib.clamp(24, BENCH_HARD_CAP_MIB);
    let frames_per = args.frames_per_cycle.max(6);
    let start = Instant::now();
    let deadline =
        (args.duration_secs > 0).then(|| start + Duration::from_secs(args.duration_secs));

    let mut device = String::from("?");
    let mut cycles = 0usize;
    let mut total_frames = 0usize;
    let mut all_ms: Vec<f64> = Vec::new();
    let mut leaked_objects = 0u64;
    let mut device_lost = 0u64;
    let mut verified_ok = true;
    let mut rss_start_kib = 0u64;
    let mut last_err: Option<String> = None;

    loop {
        if let Some(d) = deadline {
            if Instant::now() >= d && cycles > 0 {
                break;
            }
        } else if cycles >= args.cycles.max(1) {
            break;
        }
        match bench::run_cycle(ws_mib, frames_per) {
            Ok(r) => {
                device = r.device;
                cycles += 1;
                total_frames += r.frames;
                leaked_objects = leaked_objects
                    .saturating_add(r.created_objects.saturating_sub(r.destroyed_objects));
                if !r.verified_ok {
                    verified_ok = false;
                }
                all_ms.extend(r.frames_ms);
                if cycles == 1 {
                    rss_start_kib = read_vm_rss_kib();
                }
            }
            Err(GpuError::Vk {
                result: vk::Result::ERROR_DEVICE_LOST,
                ..
            }) => {
                device_lost += 1;
                verified_ok = false;
                last_err = Some("ERROR_DEVICE_LOST".to_string());
                break;
            }
            Err(e) => {
                verified_ok = false;
                last_err = Some(e.to_string());
                break;
            }
        }
    }

    let rss_end_kib = read_vm_rss_kib();
    let elapsed_secs = start.elapsed().as_secs_f64();
    let s = stats::summarize(&all_ms);
    let ok = verified_ok && leaked_objects == 0 && device_lost == 0 && last_err.is_none();
    let err_field = last_err
        .map(|e| format!(",\"error\":{e:?}"))
        .unwrap_or_default();
    let json = format!(
        "{{\"gpu_soak\":true,\"device\":{device:?},\"working_set_mib\":{ws_mib},\
\"cycles\":{cycles},\"total_frames\":{total_frames},\"elapsed_secs\":{elapsed_secs:.2},\
\"frame_ms\":{{\"p50\":{:.3},\"p95\":{:.3},\"p99\":{:.3},\"max\":{:.3}}},\
\"rss_start_kib\":{rss_start_kib},\"rss_end_kib\":{rss_end_kib},\
\"leaked_objects\":{leaked_objects},\"device_lost\":{device_lost},\
\"verified_ok\":{verified_ok}{err_field}}}",
        s.p50, s.p95, s.p99, s.max,
    );
    (json, ok)
}

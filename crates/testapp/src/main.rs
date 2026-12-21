//! VRAM stress and frame-time benchmark.
//!
//! Default mode is a deterministic simulation that never touches the GPU.
//! `gpu-probe` is a small, hard-capped real allocation probe.

mod bench;
mod compat;
mod gpu;
mod sim;
mod soak;
mod stats;

use sim::{Config, Mode, Outcome};

const USAGE: &str = "usage: vkpager-testapp [--mode off|tier] [--vram-mib N] [--host-mib N]\n\
    [--working-set-mib N] [--frames N] [--seed N] [--touch-fraction F]\n\
    [--migrate-mib-per-frame N]\n\
Prints one JSON object. Simulation only; no GPU is used.";

fn parse(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config {
        mode: Mode::Off,
        vram_mib: 8192,
        host_mib: 4096,
        working_set_mib: 12288,
        frames: 1000,
        seed: 1,
        touch_fraction: 0.25,
        migrate_mib_per_frame: 256,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let val = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let num = |v: &str| v.parse::<u64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--mode" => {
                cfg.mode = match val.as_str() {
                    "off" => Mode::Off,
                    "tier" => Mode::Tier,
                    other => return Err(format!("unknown mode {other}")),
                }
            }
            "--vram-mib" => cfg.vram_mib = num(val)?,
            "--host-mib" => cfg.host_mib = num(val)?,
            "--working-set-mib" => cfg.working_set_mib = num(val)?,
            "--frames" => cfg.frames = num(val)? as usize,
            "--seed" => cfg.seed = num(val)?,
            "--migrate-mib-per-frame" => cfg.migrate_mib_per_frame = num(val)?,
            "--touch-fraction" => {
                cfg.touch_fraction = val.parse().map_err(|e| format!("{flag}: {e}"))?
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    Ok(cfg)
}

fn to_json(cfg: &Config, o: &Outcome) -> String {
    let s = stats::summarize(&o.frames_ms);
    let mode = if cfg.mode == Mode::Off { "off" } else { "tier" };
    format!(
        "{{\"simulated\":true,\"mode\":\"{mode}\",\"vram_mib\":{},\"host_mib\":{},\
\"working_set_mib\":{},\"probe_allocated_mib\":{},\"probe_hit_oom\":{},\
\"render_ok\":{},\"frames\":{},\"frame_ms\":{{\"p50\":{:.3},\"p95\":{:.3},\"p99\":{:.3},\"max\":{:.3}}},\
\"hitches\":{},\"migrated_bytes\":{},\"resident_vram_mib\":{},\"resident_host_mib\":{}}}",
        cfg.vram_mib,
        cfg.host_mib,
        cfg.working_set_mib,
        o.probe_allocated_mib,
        o.probe_hit_oom,
        o.render_ok,
        o.frames_ms.len(),
        s.p50,
        s.p95,
        s.p99,
        s.max,
        s.hitches,
        sim::mib_to_bytes(o.migrated_mib),
        o.resident_vram_mib,
        o.resident_host_mib,
    )
}

fn gpu_probe(args: &[String]) -> std::process::ExitCode {
    let mut probe = gpu::ProbeArgs {
        chunk_mib: 16,
        max_mib: 256,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().and_then(|v| v.parse::<u64>().ok());
        match (flag.as_str(), value) {
            ("--chunk-mib", Some(v)) => probe.chunk_mib = v,
            ("--max-mib", Some(v)) => probe.max_mib = v,
            _ => {
                eprintln!("usage: vkpager-testapp gpu-probe [--chunk-mib N] [--max-mib N]\n(total is hard-capped at {} MiB)", gpu::HARD_CAP_MIB);
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    match gpu::run(&probe) {
        Ok(json) => {
            println!("{json}");
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn gpu_bench(args: &[String]) -> std::process::ExitCode {
    let mut cfg = bench::BenchArgs {
        working_set_mib: 96,
        frames: 120,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().and_then(|v| v.parse::<u64>().ok());
        match (flag.as_str(), value) {
            ("--working-set-mib", Some(v)) => cfg.working_set_mib = v,
            ("--frames", Some(v)) => cfg.frames = v as usize,
            _ => {
                eprintln!(
                    "usage: vkpager-testapp gpu-bench [--working-set-mib N] [--frames N]\n(hard-capped at {} MiB)",
                    bench::BENCH_HARD_CAP_MIB
                );
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    match bench::run(&cfg) {
        Ok(json) => {
            println!("{json}");
            if json.contains("\"verified_ok\":true") {
                std::process::ExitCode::SUCCESS
            } else {
                std::process::ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn gpu_soak(args: &[String]) -> std::process::ExitCode {
    let mut cfg = soak::SoakArgs {
        duration_secs: 0,
        cycles: 10,
        working_set_mib: 96,
        frames_per_cycle: 60,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().and_then(|v| v.parse::<u64>().ok());
        match (flag.as_str(), value) {
            ("--duration-secs", Some(v)) => cfg.duration_secs = v,
            ("--cycles", Some(v)) => cfg.cycles = v as usize,
            ("--working-set-mib", Some(v)) => cfg.working_set_mib = v,
            ("--frames-per-cycle", Some(v)) => cfg.frames_per_cycle = v as usize,
            _ => {
                eprintln!(
                    "usage: vkpager-testapp gpu-soak [--duration-secs N] [--cycles N] [--working-set-mib N] [--frames-per-cycle N]\n(hard-capped at {} MiB)",
                    bench::BENCH_HARD_CAP_MIB
                );
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    let (json, ok) = soak::run(&cfg);
    println!("{json}");
    if ok {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    }
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("gpu-compat") {
        return match compat::run() {
            Ok(json) => {
                println!("{json}");
                if json.contains("\"verified_ok\":true") {
                    std::process::ExitCode::SUCCESS
                } else {
                    std::process::ExitCode::FAILURE
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    if args.first().map(String::as_str) == Some("gpu-probe") {
        return gpu_probe(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("gpu-bench") {
        return gpu_bench(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("gpu-soak") {
        return gpu_soak(&args[1..]);
    }
    match parse(&args) {
        Ok(cfg) => {
            println!("{}", to_json(&cfg, &sim::run(&cfg)));
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}\n{USAGE}");
            std::process::ExitCode::FAILURE
        }
    }
}

//! VRAM stress and frame-time benchmark.
//!
//! This build is a deterministic simulation only: it never allocates GPU
//! memory, so it cannot disturb the desktop. A real-GPU mode is future work.

mod sim;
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

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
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

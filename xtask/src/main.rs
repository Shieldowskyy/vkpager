//! Project automation: `cargo xtask <command>`.

use std::process::{Command, ExitCode};

const CHECKS: &[&[&str]] = &[
    &["fmt", "--all", "--check"],
    &[
        "clippy",
        "--workspace",
        "--all-targets",
        "--",
        "-D",
        "warnings",
    ],
    &["test", "--workspace"],
];

fn run_cargo(args: &[&str]) -> bool {
    println!("==> cargo {}", args.join(" "));
    Command::new("cargo")
        .args(args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Runs the capped GPU probe through the layer and checks the access trace.
fn gpu_tests() -> Result<(), String> {
    use vkpager_core::{parse_trace, replay, Config, ManualClock, Tiering, TraceEvent};

    if !run_cargo(&[
        "build",
        "--release",
        "-p",
        "vkpager-layer",
        "-p",
        "vkpager-testapp",
    ]) {
        return Err("build failed".into());
    }
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    let dir = root.join("target/xtask-gpu");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let template =
        std::fs::read_to_string(root.join("crates/layer/manifest/vkpager_layer.json.in"))
            .map_err(|e| e.to_string())?;
    let lib = root.join("target/release/libvkpager_layer.so");
    let manifest = template.replace("@LIBRARY_PATH@", &lib.to_string_lossy());
    std::fs::write(dir.join("vkpager_layer.json"), manifest).map_err(|e| e.to_string())?;
    let trace_path = dir.join("probe.trace");
    let out = Command::new(root.join("target/release/vkpager-testapp"))
        .args(["gpu-probe", "--chunk-mib", "16", "--max-mib", "64"])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "tier")
        .env("VKPAGER_VRAM_FRACTION", "0.01")
        .env("VKPAGER_TRACE", &trace_path)
        .output()
        .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() || !stdout.contains("\"chunks_allocated\":4") {
        return Err(format!("probe failed: {stdout}"));
    }
    let text = std::fs::read_to_string(&trace_path).map_err(|e| e.to_string())?;
    let events = parse_trace(&text).map_err(|e| e.to_string())?;
    let submits: Vec<&Vec<u64>> = events
        .iter()
        .filter_map(|e| match e {
            TraceEvent::Submit { handles, .. } => Some(handles),
            _ => None,
        })
        .collect();
    if submits.len() != 4 || submits.iter().any(|h| h.len() != 1) {
        return Err(format!("expected 4 single-chunk submits, got {submits:?}"));
    }
    let cfg = Config {
        page_size: 65536,
        vram_pages: 600,
        host_pages: 1000,
        use_window: 8,
    };
    let mut t = Tiering::new(&cfg, Box::new(ManualClock::new()));
    let report = replay(&events, &mut t, 64).map_err(|e| e.to_string())?;
    if report.unknown_touches != 0 || report.moves == 0 {
        return Err(format!("trace touches unannounced memory: {report:?}"));
    }
    println!("gpu-tests ok (tier probe): {report:?}");

    // M6: sparse migration test with capped virtual VRAM (64 MiB) and 96 MiB working set.
    let sparse_out = Command::new(root.join("target/release/vkpager-testapp"))
        .args(["gpu-bench", "--working-set-mib", "96", "--frames", "90"])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "sparse")
        .env("VKPAGER_VRAM_LIMIT_MB", "64")
        .env("VKPAGER_LOG", "info")
        .output()
        .map_err(|e| e.to_string())?;
    let s_stdout = String::from_utf8_lossy(&sparse_out.stdout);
    let s_stderr = String::from_utf8_lossy(&sparse_out.stderr);
    if !sparse_out.status.success() || !s_stdout.contains("\"verified_ok\":true") {
        return Err(format!(
            "sparse gpu-bench failed:\nstdout: {s_stdout}\nstderr: {s_stderr}"
        ));
    }
    if !s_stderr.contains("sparse mode active") || s_stderr.contains("migrated 0 bytes") {
        return Err(format!("sparse migration did not run:\nstderr: {s_stderr}"));
    }
    println!("gpu-tests ok (sparse bench): {}", s_stdout.trim());
    Ok(())
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("gpu-tests") => match gpu_tests() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("gpu-tests failed: {e}");
                ExitCode::FAILURE
            }
        },
        Some("check") => {
            if CHECKS.iter().all(|args| run_cargo(args)) {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        _ => {
            eprintln!("usage: cargo xtask check | gpu-tests");
            ExitCode::FAILURE
        }
    }
}

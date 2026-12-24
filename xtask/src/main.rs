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

    // M7: short multi-cycle soak verifying zero leaks and zero watchdog trips.
    let soak_out = Command::new(root.join("target/release/vkpager-testapp"))
        .args([
            "gpu-soak",
            "--cycles",
            "4",
            "--frames-per-cycle",
            "30",
            "--working-set-mib",
            "96",
        ])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "sparse")
        .env("VKPAGER_VRAM_LIMIT_MB", "64")
        .env("VKPAGER_LOG", "info")
        .output()
        .map_err(|e| e.to_string())?;
    let soak_stdout = String::from_utf8_lossy(&soak_out.stdout);
    let soak_stderr = String::from_utf8_lossy(&soak_out.stderr);
    if !soak_out.status.success()
        || !soak_stdout.contains("\"verified_ok\":true")
        || !soak_stdout.contains("\"leaked_objects\":0")
    {
        return Err(format!(
            "sparse gpu-soak failed:\nstdout: {soak_stdout}\nstderr: {soak_stderr}"
        ));
    }
    if !soak_stderr.contains("watchdog_trips=0") {
        return Err(format!(
            "watchdog tripped during soak:\nstderr: {soak_stderr}"
        ));
    }
    println!("gpu-tests ok (sparse soak 4c): {}", soak_stdout.trim());

    // M7: verify allow/deny filter bypasses the layer cleanly.
    let deny_out = Command::new(root.join("target/release/vkpager-testapp"))
        .args(["gpu-probe", "--chunk-mib", "16", "--max-mib", "32"])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "sparse")
        .env("VKPAGER_DENY_APPS", "vkpager-testapp")
        .env("VKPAGER_LOG", "info")
        .output()
        .map_err(|e| e.to_string())?;
    let deny_stderr = String::from_utf8_lossy(&deny_out.stderr);
    if !deny_out.status.success() || !deny_stderr.contains("bypassed by allow/deny policy") {
        return Err(format!("deny-list check failed:\nstderr: {deny_stderr}"));
    }
    println!("gpu-tests ok (deny-list bypass)");

    // M8: DXVK/VKD3D-Proton API patterns, multiple devices per process, multi-GPU UMA pass-through, and WSI HUD.
    let compat_trace = dir.join("compat.trace");
    let compat_trace_1 = dir.join("compat.trace.1");
    let compat_trace_2 = dir.join("compat.trace.2");
    let _ = std::fs::remove_file(&compat_trace);
    let _ = std::fs::remove_file(&compat_trace_1);
    let _ = std::fs::remove_file(&compat_trace_2);
    let compat_out = Command::new(root.join("target/release/vkpager-testapp"))
        .args(["gpu-compat"])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "sparse")
        .env("VKPAGER_VRAM_LIMIT_MB", "48")
        .env("VKPAGER_HUD", "top-left")
        .env("VKPAGER_TRACE", &compat_trace)
        .env("VKPAGER_LOG", "info")
        .output()
        .map_err(|e| e.to_string())?;
    let c_stdout = String::from_utf8_lossy(&compat_out.stdout);
    let c_stderr = String::from_utf8_lossy(&compat_out.stderr);
    if !compat_out.status.success()
        || !c_stdout.contains("\"verified_ok\":true")
        || !c_stdout.contains("\"multi_device_ok\":true")
        || !c_stdout.contains("\"dxvk_vkd3d_patterns_ok\":true")
        || !c_stdout.contains("\"hud_swapchain_ok\":true")
    {
        return Err(format!(
            "gpu-compat failed:\nstdout: {c_stdout}\nstderr: {c_stderr}"
        ));
    }
    let t0_ok = std::fs::metadata(&compat_trace)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    let t1_ok = std::fs::metadata(&compat_trace_1)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    if !t0_ok || !t1_ok {
        return Err(format!(
            "multi-device trace isolation failed (trace0={t0_ok}, trace1={t1_ok}):\nstderr: {c_stderr}"
        ));
    }
    println!("gpu-tests ok (gpu-compat): {}", c_stdout.trim());
    Ok(())
}

/// Runs a timed GPU soak test under `VKPAGER_MODE=sparse` (default: 1800 s = 30 min).
fn run_soak(duration_secs: u64) -> Result<(), String> {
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

    let dur = duration_secs.to_string();
    let out = Command::new(root.join("target/release/vkpager-testapp"))
        .args([
            "gpu-soak",
            "--duration-secs",
            &dur,
            "--working-set-mib",
            "96",
            "--frames-per-cycle",
            "90",
        ])
        .env("VK_ADD_IMPLICIT_LAYER_PATH", &dir)
        .env("VKPAGER_ENABLE", "1")
        .env("VKPAGER_MODE", "sparse")
        .env("VKPAGER_VRAM_LIMIT_MB", "64")
        .env("VKPAGER_LOG", "warn")
        .output()
        .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stderr.is_empty() {
        eprintln!("{stderr}");
    }
    println!("{}", stdout.trim());
    if !out.status.success()
        || !stdout.contains("\"verified_ok\":true")
        || !stdout.contains("\"leaked_objects\":0")
    {
        return Err("soak test reported failure or leaks".into());
    }
    Ok(())
}

fn default_install_prefix() -> Result<std::path::PathBuf, String> {
    if let Some(p) = std::env::var_os("VKPAGER_PREFIX").filter(|v| !v.is_empty()) {
        return Ok(std::path::PathBuf::from(p));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| "HOME is not set; pass VKPAGER_PREFIX=<dir>".to_owned())?;
    Ok(std::path::PathBuf::from(home).join(".local"))
}

fn install_user() -> Result<(), String> {
    if !run_cargo(&["build", "--release", "-p", "vkpager-layer", "-p", "vkpager"]) {
        return Err("release build failed".into());
    }
    let root = std::env::current_dir().map_err(|e| e.to_string())?;
    let prefix = default_install_prefix()?;
    let bin_dir = prefix.join("bin");
    let lib_dir = prefix.join("lib/vkpager");
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&lib_dir).map_err(|e| e.to_string())?;

    let dst_bin = bin_dir.join("vkpager");
    let dst_lib = lib_dir.join("libvkpager_layer.so");
    std::fs::copy(root.join("target/release/vkpager"), &dst_bin).map_err(|e| e.to_string())?;
    std::fs::copy(root.join("target/release/libvkpager_layer.so"), &dst_lib)
        .map_err(|e| e.to_string())?;
    println!(
        "installed:\n  {}\n  {}",
        dst_bin.display(),
        dst_lib.display()
    );
    Ok(())
}

fn uninstall_user() -> Result<(), String> {
    let prefix = default_install_prefix()?;
    for path in [
        prefix.join("bin/vkpager"),
        prefix.join("lib/vkpager/libvkpager_layer.so"),
        prefix.join("lib/libvkpager_layer.so"),
    ] {
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| e.to_string())?;
            println!("removed {}", path.display());
        }
    }
    let _ = std::fs::remove_dir(prefix.join("lib/vkpager"));
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")));
    if let Some(cache_root) = cache {
        let vkpager_cache = cache_root.join("vkpager");
        if vkpager_cache.exists() {
            std::fs::remove_dir_all(&vkpager_cache).map_err(|e| e.to_string())?;
            println!("removed {}", vkpager_cache.display());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match std::env::args().nth(1).as_deref() {
        Some("install") => match install_user() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("install failed: {e}");
                ExitCode::FAILURE
            }
        },
        Some("uninstall") => match uninstall_user() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("uninstall failed: {e}");
                ExitCode::FAILURE
            }
        },
        Some("soak") => {
            let secs = std::env::args()
                .nth(2)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1800);
            match run_soak(secs) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("soak failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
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
            eprintln!("usage: cargo xtask check | install | uninstall | gpu-tests | soak [secs]");
            ExitCode::FAILURE
        }
    }
}

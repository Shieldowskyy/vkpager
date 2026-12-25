//! Self-configuring launcher for the `vkpager` Vulkan implicit layer.
//!
//! Locates `libvkpager_layer.so`, materializes a matching Vulkan implicit-layer
//! manifest, sets the required environment variables (including Steam/Proton
//! container paths when active), and execs the target game or application with
//! inherited console stdout/stderr.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const MANIFEST_TEMPLATE: &str = include_str!("../../layer/manifest/vkpager_layer.json.in");
const LAYER_FILENAME: &str = "libvkpager_layer.so";
const MANIFEST_FILENAME: &str = "vkpager_layer.json";

#[derive(Debug, Default, PartialEq, Eq)]
struct Options {
    mode: Option<String>,
    report_vram_mb: Option<String>,
    vram_limit_mb: Option<String>,
    vram_fraction: Option<String>,
    host_fraction: Option<String>,
    migrate_mbps: Option<String>,
    hud: Option<String>,
    hud_alpha: Option<String>,
    hud_toggle: Option<String>,
    log: Option<String>,
    quiet: bool,
    layer_lib: Option<PathBuf>,
    manifest_dir: Option<PathBuf>,
    command: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    Version,
    Run(Box<Options>),
}

fn usage() -> &'static str {
    "\
Usage: vkpager [OPTIONS] [--] <COMMAND> [ARGS...]

Launches a Vulkan application with the vkpager implicit layer enabled,
automatic manifest discovery, and live console logging on stderr.

Options:
  --mode <sparse|tier|passthrough|off>
                             Tiering mode (default: sparse)
  --report-vram-mb <MB|auto|off>
                             Virtual VRAM size reported to the game (default: off)
  --vram-limit-mb <MB>       Hard physical VRAM budget cap in MiB
  --vram-fraction <0.0..1.0> Fraction of VRAM used before spilling to RAM
  --host-fraction <0.0..1.0> Fraction of system RAM used as the spill pool
  --migrate-mbps <MB/s>      Steady-state migration bandwidth cap (0 = unlimited)
  --hud [top-right|top-left|bottom-right|bottom-left|compact|off]
                             Show live in-game VRAM/RAM overlay (default: top-right)
  --hud-alpha <0.0..1.0>     Overlay opacity multiplier (default: 1.0)
  --hud-toggle <KEY[+KEY...]|off>
                             Shortcut to toggle the overlay (default: Shift_R+F11)
  --log <off|error|warn|info|debug|trace>
                             Layer console log verbosity (default: info)
  -q, --quiet                Suppress launcher banner and default layer log to warn
  --layer-lib <PATH>         Explicit path to libvkpager_layer.so
  --manifest-dir <DIR>       Directory for the generated vkpager_layer.json manifest
  -V, --version              Print version information
  -h, --help                 Show this help text

Examples:
  vkpager ./game --fullscreen
  vkpager --hud --report-vram-mb auto ./game
  vkpager --report-vram-mb 16384 --vram-limit-mb 6144 ./game
  Steam Launch Options: $HOME/.local/bin/vkpager --hud --report-vram-mb auto %command%
"
}

fn take_value<'a, I>(flag: &str, inline: Option<&str>, iter: &mut I) -> Result<String, String>
where
    I: Iterator<Item = &'a String>,
{
    if let Some(val) = inline {
        if val.is_empty() {
            return Err(format!("option `{flag}` requires a non-empty value"));
        }
        return Ok(val.to_owned());
    }
    match iter.next() {
        Some(val) if !val.is_empty() => Ok(val.clone()),
        _ => Err(format!("option `{flag}` requires a value")),
    }
}

fn is_hud_keyword(val: &str) -> bool {
    let s = val.trim().to_ascii_lowercase();
    matches!(
        s.as_str(),
        "0" | "1"
            | "on"
            | "off"
            | "true"
            | "false"
            | "none"
            | "full"
            | "compact"
            | "top-right"
            | "topright"
            | "tr"
            | "top-left"
            | "topleft"
            | "tl"
            | "bottom-right"
            | "bottomright"
            | "br"
            | "bottom-left"
            | "bottomleft"
            | "bl"
            | "compact:top-right"
            | "compact-tr"
            | "compact:top-left"
            | "compact-tl"
            | "compact:bottom-right"
            | "compact-br"
            | "compact:bottom-left"
            | "compact-bl"
    )
}

fn parse_args(args: &[String]) -> Result<Action, String> {
    let mut opts = Options::default();
    let mut iter = args.iter().peekable();

    while let Some(arg) = iter.next() {
        if arg == "--" {
            opts.command.extend(iter.cloned());
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            opts.command.push(arg.clone());
            opts.command.extend(iter.cloned());
            break;
        }

        let (flag, inline) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg.as_str(), None),
        };

        match flag {
            "-h" | "--help" => {
                if inline.is_some() {
                    return Err(format!("option `{flag}` does not take a value"));
                }
                return Ok(Action::Help);
            }
            "-V" | "--version" => {
                if inline.is_some() {
                    return Err(format!("option `{flag}` does not take a value"));
                }
                return Ok(Action::Version);
            }
            "-q" | "--quiet" => {
                if inline.is_some() {
                    return Err(format!("option `{flag}` does not take a value"));
                }
                opts.quiet = true;
            }
            "--mode" => opts.mode = Some(take_value(flag, inline, &mut iter)?),
            "--report-vram-mb" => {
                opts.report_vram_mb = Some(take_value(flag, inline, &mut iter)?);
            }
            "--vram-limit-mb" => {
                opts.vram_limit_mb = Some(take_value(flag, inline, &mut iter)?);
            }
            "--vram-fraction" => {
                opts.vram_fraction = Some(take_value(flag, inline, &mut iter)?);
            }
            "--host-fraction" => {
                opts.host_fraction = Some(take_value(flag, inline, &mut iter)?);
            }
            "--migrate-mbps" => {
                opts.migrate_mbps = Some(take_value(flag, inline, &mut iter)?);
            }
            "--hud" => {
                if let Some(val) = inline {
                    if val.is_empty() {
                        return Err("option `--hud` requires a non-empty value".to_owned());
                    }
                    opts.hud = Some(val.to_owned());
                } else if iter.peek().is_some_and(|next| is_hud_keyword(next)) {
                    if let Some(val) = iter.next() {
                        opts.hud = Some(val.clone());
                    }
                } else {
                    opts.hud = Some("top-right".to_owned());
                }
            }
            "--hud-alpha" => {
                opts.hud_alpha = Some(take_value(flag, inline, &mut iter)?);
            }
            "--hud-toggle" => {
                opts.hud_toggle = Some(take_value(flag, inline, &mut iter)?);
            }
            "--log" => opts.log = Some(take_value(flag, inline, &mut iter)?),
            "--layer-lib" => {
                opts.layer_lib = Some(PathBuf::from(take_value(flag, inline, &mut iter)?));
            }
            "--manifest-dir" => {
                opts.manifest_dir = Some(PathBuf::from(take_value(flag, inline, &mut iter)?));
            }
            _ => {
                return Err(format!(
                    "unknown option `{arg}` (use `--` before commands starting with `-`)"
                ));
            }
        }
    }

    if opts.command.is_empty() {
        return Err("missing command to launch (run `vkpager --help` for usage)".to_owned());
    }
    Ok(Action::Run(Box::new(opts)))
}

fn canonical_or_self(path: PathBuf) -> PathBuf {
    fs::canonicalize(&path).unwrap_or(path)
}

fn find_layer_library(
    explicit: Option<&Path>,
    env_override: Option<&OsStr>,
    exe_path: Option<&Path>,
    cwd: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(canonical_or_self(path.to_path_buf()));
        }
        return Err(format!(
            "--layer-lib path does not exist: {}",
            path.display()
        ));
    }

    if let Some(env_val) = env_override.filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_val);
        if path.is_file() {
            return Ok(canonical_or_self(path));
        }
        return Err(format!(
            "VKPAGER_LAYER_LIB path does not exist: {}",
            path.display()
        ));
    }

    let mut candidates = Vec::new();
    let resolved_exe = exe_path.map(|p| canonical_or_self(p.to_path_buf()));
    for exe in [exe_path, resolved_exe.as_deref()].into_iter().flatten() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join(LAYER_FILENAME));
            if let Some(prefix) = exe_dir.parent() {
                candidates.push(prefix.join("lib/vkpager").join(LAYER_FILENAME));
                candidates.push(prefix.join("lib64/vkpager").join(LAYER_FILENAME));
                candidates.push(prefix.join("lib").join(LAYER_FILENAME));
                candidates.push(prefix.join("lib64").join(LAYER_FILENAME));
            }
        }
    }
    if let Some(dir) = cwd {
        candidates.push(dir.join("target/release").join(LAYER_FILENAME));
        candidates.push(dir.join("target/debug").join(LAYER_FILENAME));
    }
    for sys_dir in [
        "/usr/local/lib/vkpager",
        "/usr/local/lib64/vkpager",
        "/usr/local/lib",
        "/usr/local/lib64",
        "/usr/lib/vkpager",
        "/usr/lib64/vkpager",
        "/usr/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu/vkpager",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu/vkpager",
        "/usr/lib/aarch64-linux-gnu",
    ] {
        candidates.push(Path::new(sys_dir).join(LAYER_FILENAME));
    }

    for candidate in candidates {
        if candidate.is_file() {
            return Ok(canonical_or_self(candidate));
        }
    }

    Err(format!(
        "could not find {LAYER_FILENAME}; build it with `cargo build --release` \
         or pass `--layer-lib <PATH>`"
    ))
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn render_manifest(lib_path: &Path) -> Result<String, String> {
    let lib_str = lib_path.to_str().ok_or_else(|| {
        format!(
            "layer library path is not valid UTF-8: {}",
            lib_path.display()
        )
    })?;
    Ok(MANIFEST_TEMPLATE.replace("@LIBRARY_PATH@", &json_escape(lib_str)))
}

fn default_manifest_dir() -> PathBuf {
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("vkpager/implicit_layer.d");
    }
    if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".cache/vkpager/implicit_layer.d");
    }
    env::temp_dir().join("vkpager/implicit_layer.d")
}

fn ensure_manifest(dir: &Path, lib_path: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create manifest directory {}: {e}", dir.display()))?;
    let canonical_dir = canonical_or_self(dir.to_path_buf());
    let manifest_path = canonical_dir.join(MANIFEST_FILENAME);
    let expected = render_manifest(lib_path)?;

    if fs::read_to_string(&manifest_path).ok().as_deref() == Some(expected.as_str()) {
        return Ok(canonical_dir);
    }

    let tmp_path = canonical_dir.join(format!(".{MANIFEST_FILENAME}.{}.tmp", std::process::id()));
    fs::write(&tmp_path, expected.as_bytes()).map_err(|e| {
        format!(
            "failed to write temporary manifest {}: {e}",
            tmp_path.display()
        )
    })?;
    if let Err(e) = fs::rename(&tmp_path, &manifest_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to install manifest {}: {e}",
            manifest_path.display()
        ));
    }
    Ok(canonical_dir)
}

fn merge_search_path(
    existing: Option<&OsStr>,
    additions: &[&Path],
    prepend: bool,
) -> Result<OsString, String> {
    let mut entries: Vec<PathBuf> = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !p.as_os_str().is_empty() && !list.iter().any(|item| item == &p) {
            list.push(p);
        }
    };

    if prepend {
        for &p in additions {
            push_unique(&mut entries, p.to_path_buf());
        }
    }
    if let Some(raw) = existing.filter(|v| !v.is_empty()) {
        for p in env::split_paths(raw) {
            push_unique(&mut entries, p);
        }
    }
    if !prepend {
        for &p in additions {
            push_unique(&mut entries, p.to_path_buf());
        }
    }

    env::join_paths(&entries).map_err(|e| format!("failed to join search paths: {e}"))
}

fn run(opts: Options) -> Result<ExitCode, String> {
    let exe_path = env::current_exe().ok();
    let cwd = env::current_dir().ok();
    let env_lib = env::var_os("VKPAGER_LAYER_LIB");
    let lib_path = find_layer_library(
        opts.layer_lib.as_deref(),
        env_lib.as_deref(),
        exe_path.as_deref(),
        cwd.as_deref(),
    )?;

    let manifest_dir = opts.manifest_dir.unwrap_or_else(default_manifest_dir);
    let manifest_dir = ensure_manifest(&manifest_dir, &lib_path)?;

    let layer_paths = merge_search_path(
        env::var_os("VK_ADD_IMPLICIT_LAYER_PATH").as_deref(),
        &[manifest_dir.as_path()],
        true,
    )?;

    let effective_mode = opts
        .mode
        .clone()
        .or_else(|| env::var("VKPAGER_MODE").ok())
        .unwrap_or_else(|| "sparse".to_owned());

    let effective_log = opts
        .log
        .clone()
        .or_else(|| env::var("VKPAGER_LOG").ok())
        .unwrap_or_else(|| {
            if opts.quiet {
                "warn".to_owned()
            } else {
                "info".to_owned()
            }
        });

    let effective_report_vram = opts
        .report_vram_mb
        .clone()
        .or_else(|| env::var("VKPAGER_REPORT_VRAM_MB").ok())
        .unwrap_or_else(|| "off".to_owned());

    if env::var("VKPAGER_DISABLE").as_deref() == Ok("1") {
        eprintln!("[vkpager] warning: VKPAGER_DISABLE=1 is set; layer will remain inactive");
    }

    let mut cmd = Command::new(&opts.command[0]);
    cmd.args(&opts.command[1..]);
    cmd.env("VKPAGER_ENABLE", "1");
    cmd.env("VKPAGER_MODE", &effective_mode);
    cmd.env("VKPAGER_LOG", &effective_log);
    cmd.env("VK_ADD_IMPLICIT_LAYER_PATH", &layer_paths);

    if let Some(v) = &opts.report_vram_mb {
        cmd.env("VKPAGER_REPORT_VRAM_MB", v);
    }
    if let Some(v) = &opts.vram_limit_mb {
        cmd.env("VKPAGER_VRAM_LIMIT_MB", v);
    }
    if let Some(v) = &opts.vram_fraction {
        cmd.env("VKPAGER_VRAM_FRACTION", v);
    }
    if let Some(v) = &opts.host_fraction {
        cmd.env("VKPAGER_HOST_FRACTION", v);
    }
    if let Some(v) = &opts.migrate_mbps {
        cmd.env("VKPAGER_MIGRATE_MBPS", v);
    }
    if let Some(v) = &opts.hud {
        cmd.env("VKPAGER_HUD", v);
    }
    if let Some(v) = &opts.hud_alpha {
        cmd.env("VKPAGER_HUD_ALPHA", v);
    }
    if let Some(v) = &opts.hud_toggle {
        cmd.env("VKPAGER_HUD_TOGGLE", v);
    }

    // Expose manifest and library directories inside Steam Linux Runtime / Proton sandboxes.
    let in_steam_container = env::var_os("STEAM_COMPAT_DATA_PATH").is_some()
        || env::var_os("PRESSURE_VESSEL_FILESYSTEMS_RO").is_some();
    if in_steam_container {
        let mut ro_dirs: Vec<&Path> = vec![manifest_dir.as_path()];
        if let Some(lib_dir) = lib_path.parent() {
            ro_dirs.push(lib_dir);
        }
        let merged_ro = merge_search_path(
            env::var_os("PRESSURE_VESSEL_FILESYSTEMS_RO").as_deref(),
            &ro_dirs,
            false,
        )?;
        cmd.env("PRESSURE_VESSEL_FILESYSTEMS_RO", merged_ro);
    }

    if !opts.quiet {
        eprintln!(
            "[vkpager] launching `{}` (mode={effective_mode}, \
             report_vram_mb={effective_report_vram}, log={effective_log}, lib={})",
            opts.command[0],
            lib_path.display(),
        );
        let _ = std::io::stderr().flush();
    }

    exec_command(cmd, &opts.command[0])
}

#[cfg(unix)]
fn exec_command(mut cmd: Command, program: &str) -> Result<ExitCode, String> {
    use std::os::unix::process::CommandExt;

    let err = cmd.exec();
    Err(format!("failed to execute `{program}`: {err}"))
}

#[cfg(not(unix))]
fn exec_command(mut cmd: Command, program: &str) -> Result<ExitCode, String> {
    let status = cmd
        .status()
        .map_err(|e| format!("failed to execute `{program}`: {e}"))?;
    let code = status
        .code()
        .and_then(|c| u8::try_from(c).ok())
        .unwrap_or(1);
    Ok(ExitCode::from(code))
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(Action::Help) => {
            print!("{}", usage());
            ExitCode::SUCCESS
        }
        Ok(Action::Version) => {
            println!("vkpager {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Action::Run(opts)) => match run(*opts) {
            Ok(code) => code,
            Err(err) => {
                eprintln!("[vkpager] error: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("[vkpager] error: {err}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn parses_options_and_preserves_game_flags() {
        let action = parse_args(&s(&[
            "--mode=sparse",
            "--report-vram-mb",
            "16384",
            "--vram-limit-mb",
            "6144",
            "--log",
            "debug",
            "./game",
            "--fullscreen",
            "--mode",
            "ultra",
        ]))
        .unwrap();

        let Action::Run(opts) = action else {
            panic!("expected Run");
        };
        assert_eq!(opts.mode.as_deref(), Some("sparse"));
        assert_eq!(opts.report_vram_mb.as_deref(), Some("16384"));
        assert_eq!(opts.vram_limit_mb.as_deref(), Some("6144"));
        assert_eq!(opts.log.as_deref(), Some("debug"));
        assert_eq!(opts.hud, None);
        assert_eq!(
            opts.command,
            s(&["./game", "--fullscreen", "--mode", "ultra"])
        );

        // Bare `--hud` followed directly by a game path does not swallow `./game`.
        let Action::Run(hud_bare) = parse_args(&s(&["--hud", "./game"])).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(hud_bare.hud.as_deref(), Some("top-right"));
        assert_eq!(hud_bare.command, s(&["./game"]));

        // `--hud compact` consumes the HUD keyword and leaves `./game` intact.
        let Action::Run(hud_kw) = parse_args(&s(&[
            "--hud",
            "compact",
            "--hud-alpha",
            "0.6",
            "--hud-toggle",
            "F10",
            "./game",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(hud_kw.hud.as_deref(), Some("compact"));
        assert_eq!(hud_kw.hud_alpha.as_deref(), Some("0.6"));
        assert_eq!(hud_kw.hud_toggle.as_deref(), Some("F10"));
        assert_eq!(hud_kw.command, s(&["./game"]));
    }

    #[test]
    fn double_dash_passes_dash_prefixed_command() {
        let action = parse_args(&s(&["-q", "--", "-weird-bin", "--help"])).unwrap();
        let Action::Run(opts) = action else {
            panic!("expected Run");
        };
        assert!(opts.quiet);
        assert_eq!(opts.command, s(&["-weird-bin", "--help"]));
    }

    #[test]
    fn help_and_errors() {
        assert_eq!(parse_args(&s(&["--help"])).unwrap(), Action::Help);
        assert_eq!(parse_args(&s(&["--version"])).unwrap(), Action::Version);
        assert_eq!(parse_args(&s(&["-V"])).unwrap(), Action::Version);
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&s(&["--bogus", "./game"])).is_err());
        assert!(parse_args(&s(&["--report-vram-mb"])).is_err());
    }

    #[test]
    fn discovers_lib_vkpager_subdir_from_prefix() {
        let root = env::temp_dir().join(format!("vkpager-cli-test-{}", std::process::id()));
        let bin_dir = root.join("bin");
        let lib_dir = root.join("lib/vkpager");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&lib_dir).unwrap();
        let fake_exe = bin_dir.join("vkpager");
        let fake_lib = lib_dir.join(LAYER_FILENAME);
        fs::write(&fake_exe, b"").unwrap();
        fs::write(&fake_lib, b"").unwrap();

        let found = find_layer_library(None, None, Some(&fake_exe), None).unwrap();
        assert_eq!(found, canonical_or_self(fake_lib));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn renders_valid_escaped_manifest() {
        let rendered = render_manifest(Path::new("/opt/my \"vk\"\\libvkpager_layer.so")).unwrap();
        assert!(!rendered.contains("@LIBRARY_PATH@"));
        assert!(rendered.contains(r#""library_path": "/opt/my \"vk\"\\libvkpager_layer.so""#));
        assert!(rendered.contains(r#""VKPAGER_ENABLE": "1""#));
    }

    #[test]
    fn merges_search_paths_without_duplicates() {
        let existing = env::join_paths([Path::new("/a"), Path::new("/b")]).unwrap();
        let merged = merge_search_path(
            Some(existing.as_os_str()),
            &[Path::new("/c"), Path::new("/a")],
            true,
        )
        .unwrap();
        let list: Vec<PathBuf> = env::split_paths(&merged).collect();
        assert_eq!(
            list,
            vec![
                PathBuf::from("/c"),
                PathBuf::from("/a"),
                PathBuf::from("/b")
            ]
        );
    }
}

//! Lightweight, zero-dependency hotkey polling for toggling the in-game HUD.
//!
//! Uses two fail-open backends on Linux so shortcuts work across X11, XWayland
//! (Steam/Proton), and native Wayland:
//! - **X11** (`libX11.so.6` via `dlopen` + `XQueryKeymap`): works on X11 and
//!   XWayland without special permissions or grabbing keys from the game.
//! - **Linux `evdev`** (`/dev/input/event*` via `EVIOCGKEY`): works on native
//!   Wayland (and X11) whenever the user has read access to keyboard event nodes.

use std::fmt;
use std::time::{Duration, Instant};

const POLL_INTERVAL: Duration = Duration::from_millis(30);

/// One key requirement inside a hotkey chord.
///
/// Generic modifiers (e.g. `Shift`, `Ctrl`, `Alt`, `Super`) carry both left and
/// right keycodes so either side satisfies the chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyRequirement {
    label: &'static str,
    x11_syms: [u64; 2],
    evdev_codes: [u16; 2],
}

impl KeyRequirement {
    const fn single(label: &'static str, x11_sym: u64, evdev_code: u16) -> Self {
        Self {
            label,
            x11_syms: [x11_sym, 0],
            evdev_codes: [evdev_code, 0],
        }
    }

    const fn either(label: &'static str, left: (u64, u16), right: (u64, u16)) -> Self {
        Self {
            label,
            x11_syms: [left.0, right.0],
            evdev_codes: [left.1, right.1],
        }
    }
}

/// Parsed keyboard shortcut chord (e.g. `Shift_R+F11`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HudHotkey {
    keys: Vec<KeyRequirement>,
}

impl Default for HudHotkey {
    /// Default shortcut: `Shift_R+F11` (avoids Steam's `F12`/`Shift+Tab` and
    /// MangoHud's `Shift_R+F12`).
    fn default() -> Self {
        Self {
            keys: vec![
                KeyRequirement::single("Shift_R", 0xffe2, 54),
                KeyRequirement::single("F11", 0xffc8, 87),
            ],
        }
    }
}

impl fmt::Display for HudHotkey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (idx, k) in self.keys.iter().enumerate() {
            if idx > 0 {
                f.write_str("+")?;
            }
            f.write_str(k.label)?;
        }
        Ok(())
    }
}

impl HudHotkey {
    /// Parses a `+`-separated key chord (case-insensitive), e.g. `Shift_R+F11`,
    /// `Ctrl+Shift+H`, or `F10`. Returns `None` on empty or unrecognized tokens.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut keys = Vec::new();
        for part in trimmed.split('+') {
            let token = part.trim();
            if token.is_empty() {
                return None;
            }
            let req = parse_key_token(token)?;
            if !keys.contains(&req) {
                keys.push(req);
            }
        }
        if keys.is_empty() {
            None
        } else {
            Some(Self { keys })
        }
    }

    /// Individual key requirements in this chord.
    #[must_use]
    pub fn keys(&self) -> &[KeyRequirement] {
        &self.keys
    }
}

fn parse_key_token(token: &str) -> Option<KeyRequirement> {
    let lower = token.to_ascii_lowercase();
    Some(match lower.as_str() {
        // Modifiers (specific left/right and side-agnostic)
        "shift_l" | "lshift" | "leftshift" | "left_shift" => {
            KeyRequirement::single("Shift_L", 0xffe1, 42)
        }
        "shift_r" | "rshift" | "rightshift" | "right_shift" => {
            KeyRequirement::single("Shift_R", 0xffe2, 54)
        }
        "shift" => KeyRequirement::either("Shift", (0xffe1, 42), (0xffe2, 54)),
        "ctrl_l" | "control_l" | "lctrl" | "leftctrl" | "left_ctrl" => {
            KeyRequirement::single("Ctrl_L", 0xffe3, 29)
        }
        "ctrl_r" | "control_r" | "rctrl" | "rightctrl" | "right_ctrl" => {
            KeyRequirement::single("Ctrl_R", 0xffe4, 97)
        }
        "ctrl" | "control" => KeyRequirement::either("Ctrl", (0xffe3, 29), (0xffe4, 97)),
        "alt_l" | "lalt" | "leftalt" | "left_alt" => KeyRequirement::single("Alt_L", 0xffe9, 56),
        "alt_r" | "ralt" | "rightalt" | "right_alt" => KeyRequirement::single("Alt_R", 0xffea, 100),
        "alt" => KeyRequirement::either("Alt", (0xffe9, 56), (0xffea, 100)),
        "super_l" | "lsuper" | "meta_l" | "lmeta" => KeyRequirement::single("Super_L", 0xffeb, 125),
        "super_r" | "rsuper" | "meta_r" | "rmeta" => KeyRequirement::single("Super_R", 0xffec, 126),
        "super" | "meta" => KeyRequirement::either("Super", (0xffeb, 125), (0xffec, 126)),

        // Function keys F1..F12
        "f1" => KeyRequirement::single("F1", 0xffbe, 59),
        "f2" => KeyRequirement::single("F2", 0xffbf, 60),
        "f3" => KeyRequirement::single("F3", 0xffc0, 61),
        "f4" => KeyRequirement::single("F4", 0xffc1, 62),
        "f5" => KeyRequirement::single("F5", 0xffc2, 63),
        "f6" => KeyRequirement::single("F6", 0xffc3, 64),
        "f7" => KeyRequirement::single("F7", 0xffc4, 65),
        "f8" => KeyRequirement::single("F8", 0xffc5, 66),
        "f9" => KeyRequirement::single("F9", 0xffc6, 67),
        "f10" => KeyRequirement::single("F10", 0xffc7, 68),
        "f11" => KeyRequirement::single("F11", 0xffc8, 87),
        "f12" => KeyRequirement::single("F12", 0xffc9, 88),

        // Navigation & special keys
        "tab" => KeyRequirement::single("Tab", 0xff09, 15),
        "pause" => KeyRequirement::single("Pause", 0xff13, 119),
        "scrolllock" | "scroll_lock" => KeyRequirement::single("ScrollLock", 0xff14, 70),
        "home" => KeyRequirement::single("Home", 0xff50, 102),
        "pageup" | "page_up" | "pgup" => KeyRequirement::single("PageUp", 0xff55, 104),
        "pagedown" | "page_down" | "pgdn" => KeyRequirement::single("PageDown", 0xff56, 109),
        "end" => KeyRequirement::single("End", 0xff57, 107),
        "print" | "printscreen" | "print_screen" | "sysrq" => {
            KeyRequirement::single("Print", 0xff61, 99)
        }
        "insert" | "ins" => KeyRequirement::single("Insert", 0xff63, 110),
        "delete" | "del" => KeyRequirement::single("Delete", 0xffff, 111),
        "grave" | "backquote" | "`" => KeyRequirement::single("Grave", 0x0060, 41),

        // Digits 0..9
        "0" => KeyRequirement::single("0", 0x0030, 11),
        "1" => KeyRequirement::single("1", 0x0031, 2),
        "2" => KeyRequirement::single("2", 0x0032, 3),
        "3" => KeyRequirement::single("3", 0x0033, 4),
        "4" => KeyRequirement::single("4", 0x0034, 5),
        "5" => KeyRequirement::single("5", 0x0035, 6),
        "6" => KeyRequirement::single("6", 0x0036, 7),
        "7" => KeyRequirement::single("7", 0x0037, 8),
        "8" => KeyRequirement::single("8", 0x0038, 9),
        "9" => KeyRequirement::single("9", 0x0039, 10),

        // Letters A..Z
        "a" => KeyRequirement::single("A", 0x0061, 30),
        "b" => KeyRequirement::single("B", 0x0062, 48),
        "c" => KeyRequirement::single("C", 0x0063, 46),
        "d" => KeyRequirement::single("D", 0x0064, 32),
        "e" => KeyRequirement::single("E", 0x0065, 18),
        "f" => KeyRequirement::single("F", 0x0066, 33),
        "g" => KeyRequirement::single("G", 0x0067, 34),
        "h" => KeyRequirement::single("H", 0x0068, 35),
        "i" => KeyRequirement::single("I", 0x0069, 23),
        "j" => KeyRequirement::single("J", 0x006a, 36),
        "k" => KeyRequirement::single("K", 0x006b, 37),
        "l" => KeyRequirement::single("L", 0x006c, 38),
        "m" => KeyRequirement::single("M", 0x006d, 50),
        "n" => KeyRequirement::single("N", 0x006e, 49),
        "o" => KeyRequirement::single("O", 0x006f, 24),
        "p" => KeyRequirement::single("P", 0x0070, 25),
        "q" => KeyRequirement::single("Q", 0x0071, 16),
        "r" => KeyRequirement::single("R", 0x0072, 19),
        "s" => KeyRequirement::single("S", 0x0073, 31),
        "t" => KeyRequirement::single("T", 0x0074, 20),
        "u" => KeyRequirement::single("U", 0x0075, 22),
        "v" => KeyRequirement::single("V", 0x0076, 47),
        "w" => KeyRequirement::single("W", 0x0077, 17),
        "x" => KeyRequirement::single("X", 0x0078, 45),
        "y" => KeyRequirement::single("Y", 0x0079, 21),
        "z" => KeyRequirement::single("Z", 0x007a, 44),
        _ => return None,
    })
}

/// Edge-detector state machine shared by tests and live backends.
struct EdgeDetector {
    last_poll: Option<Instant>,
    was_pressed: bool,
}

impl EdgeDetector {
    fn new() -> Self {
        Self {
            last_poll: None,
            was_pressed: false,
        }
    }

    fn update(&mut self, now: Instant, read_pressed: impl FnOnce() -> bool) -> bool {
        if let Some(prev) = self.last_poll {
            if now.saturating_duration_since(prev) < POLL_INTERVAL {
                return false;
            }
        }
        self.last_poll = Some(now);
        let pressed = read_pressed();
        let triggered = pressed && !self.was_pressed;
        self.was_pressed = pressed;
        triggered
    }
}

/// Runtime hotkey poller backed by X11 (`libX11.so.6`) and/or Linux `evdev`.
pub struct HotkeyPoller {
    #[cfg(target_os = "linux")]
    x11: Option<linux::X11Poller>,
    #[cfg(target_os = "linux")]
    evdev: Option<linux::EvdevPoller>,
    edge: EdgeDetector,
}

impl HotkeyPoller {
    /// Initializes available hotkey backends for `hotkey`. Fails open cleanly
    /// if no input backend is accessible (e.g. headless or restricted sandbox).
    #[must_use]
    pub fn new(hotkey: &HudHotkey) -> Self {
        #[cfg(target_os = "linux")]
        let (x11, evdev) = {
            let x11 = linux::X11Poller::open(hotkey);
            let evdev = linux::EvdevPoller::open(hotkey);
            if x11.is_none() && evdev.is_none() {
                log::debug!(
                    "HUD toggle hotkey ({hotkey}) inactive: no X11 DISPLAY or readable /dev/input/event* keyboard"
                );
            }
            (x11, evdev)
        };
        #[cfg(not(target_os = "linux"))]
        let _ = hotkey;

        Self {
            #[cfg(target_os = "linux")]
            x11,
            #[cfg(target_os = "linux")]
            evdev,
            edge: EdgeDetector::new(),
        }
    }

    /// Returns `true` on the rising edge (not pressed -> pressed) of the hotkey,
    /// rate-limited to [`POLL_INTERVAL`].
    pub fn poll_toggle(&mut self, now: Instant) -> bool {
        #[cfg(target_os = "linux")]
        {
            if self.x11.is_none() && self.evdev.is_none() {
                return false;
            }
            let x11 = &self.x11;
            let evdev = &self.evdev;
            self.edge.update(now, || {
                x11.as_ref().is_some_and(linux::X11Poller::is_pressed)
                    || evdev.as_ref().is_some_and(linux::EvdevPoller::is_pressed)
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = now;
            false
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_char, c_int, c_uchar, c_ulong, c_void, CString};
    use std::fs;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::ptr;
    use std::sync::OnceLock;

    use super::HudHotkey;

    // ---- X11 backend (`dlopen("libX11.so.6")`) ------------------------------

    type Display = c_void;
    type XOpenDisplayFn = unsafe extern "C" fn(*const c_char) -> *mut Display;
    type XCloseDisplayFn = unsafe extern "C" fn(*mut Display) -> c_int;
    type XKeysymToKeycodeFn = unsafe extern "C" fn(*mut Display, c_ulong) -> c_uchar;
    type XQueryKeymapFn = unsafe extern "C" fn(*mut Display, *mut c_char) -> c_int;

    struct X11Api {
        open_display: XOpenDisplayFn,
        close_display: XCloseDisplayFn,
        keysym_to_keycode: XKeysymToKeycodeFn,
        query_keymap: XQueryKeymapFn,
    }

    // SAFETY: function pointers loaded from `libX11.so.6` are immutable for the
    // process lifetime (the library handle is intentionally never `dlclose`d).
    unsafe impl Send for X11Api {}
    unsafe impl Sync for X11Api {}

    fn x11_api() -> Option<&'static X11Api> {
        static API: OnceLock<Option<X11Api>> = OnceLock::new();
        API.get_or_init(|| {
            // SAFETY: dynamic lookup of optional `libX11.so.6` symbols.
            unsafe {
                let handle =
                    libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
                if handle.is_null() {
                    return None;
                }
                let open_p = libc::dlsym(handle, c"XOpenDisplay".as_ptr());
                let close_p = libc::dlsym(handle, c"XCloseDisplay".as_ptr());
                let kc_p = libc::dlsym(handle, c"XKeysymToKeycode".as_ptr());
                let qk_p = libc::dlsym(handle, c"XQueryKeymap".as_ptr());
                if open_p.is_null() || close_p.is_null() || kc_p.is_null() || qk_p.is_null() {
                    return None;
                }
                Some(X11Api {
                    open_display: std::mem::transmute::<*mut c_void, XOpenDisplayFn>(open_p),
                    close_display: std::mem::transmute::<*mut c_void, XCloseDisplayFn>(close_p),
                    keysym_to_keycode: std::mem::transmute::<*mut c_void, XKeysymToKeycodeFn>(kc_p),
                    query_keymap: std::mem::transmute::<*mut c_void, XQueryKeymapFn>(qk_p),
                })
            }
        })
        .as_ref()
    }

    pub(super) struct X11Poller {
        api: &'static X11Api,
        display: *mut Display,
        /// Resolved X11 keycodes per chord item (`0` = unused slot).
        keycodes: Vec<[u8; 2]>,
    }

    // SAFETY: `X11Poller` owns a dedicated `Display*` accessed exclusively under
    // `HudEngine::inner` mutex.
    unsafe impl Send for X11Poller {}

    impl X11Poller {
        pub(super) fn open(hotkey: &HudHotkey) -> Option<Self> {
            let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
            if !has_display {
                return None;
            }
            let api = x11_api()?;
            // SAFETY: opens a private X11 display connection for polling.
            let display = unsafe { (api.open_display)(ptr::null()) };
            if display.is_null() {
                return None;
            }

            let mut keycodes = Vec::with_capacity(hotkey.keys().len());
            for req in hotkey.keys() {
                // SAFETY: `display` is valid.
                let k0 = unsafe { (api.keysym_to_keycode)(display, req.x11_syms[0] as c_ulong) };
                let k1 = if req.x11_syms[1] != 0 {
                    // SAFETY: `display` is valid.
                    unsafe { (api.keysym_to_keycode)(display, req.x11_syms[1] as c_ulong) }
                } else {
                    0
                };
                if k0 == 0 && k1 == 0 {
                    // SAFETY: close private display before bailing out.
                    unsafe { (api.close_display)(display) };
                    return None;
                }
                keycodes.push([k0, k1]);
            }

            Some(Self {
                api,
                display,
                keycodes,
            })
        }

        pub(super) fn is_pressed(&self) -> bool {
            let mut keymap = [0u8; 32];
            // SAFETY: `self.display` is valid and `keymap` has 32 bytes as required by XQueryKeymap.
            unsafe {
                (self.api.query_keymap)(self.display, keymap.as_mut_ptr().cast::<c_char>());
            }
            self.keycodes.iter().all(|pair| {
                pair.iter()
                    .any(|&kc| kc != 0 && (keymap[(kc / 8) as usize] & (1u8 << (kc % 8))) != 0)
            })
        }
    }

    impl Drop for X11Poller {
        fn drop(&mut self) {
            if !self.display.is_null() {
                // SAFETY: closes the private `Display*` opened by `X11Poller::open`.
                unsafe { (self.api.close_display)(self.display) };
                self.display = ptr::null_mut();
            }
        }
    }

    // ---- Linux evdev backend (`/dev/input/event*` + `EVIOCGKEY`) ------------

    const EV_KEY: u8 = 0x01;
    const KEY_BYTES: usize = 96; // (KEY_MAX + 1) / 8 = 768 / 8 = 96

    #[allow(clippy::cast_lossless)]
    const fn ioc_read(nr: u32, len: usize) -> libc::Ioctl {
        ((2u32 << 30) | ((len as u32) << 16) | ((b'E' as u32) << 8) | nr) as libc::Ioctl
    }

    const EVIOCGBIT_EV: libc::Ioctl = ioc_read(0x20, 4);
    const EVIOCGBIT_KEY: libc::Ioctl = ioc_read(0x20 + EV_KEY as u32, KEY_BYTES);
    const EVIOCGKEY: libc::Ioctl = ioc_read(0x18, KEY_BYTES);

    fn bit_is_set(buf: &[u8], code: u16) -> bool {
        let idx = (code / 8) as usize;
        idx < buf.len() && (buf[idx] & (1u8 << (code % 8))) != 0
    }

    pub(super) struct EvdevPoller {
        fds: Vec<OwnedFd>,
        codes: Vec<[u16; 2]>,
    }

    impl EvdevPoller {
        pub(super) fn open(hotkey: &HudHotkey) -> Option<Self> {
            let entries = fs::read_dir("/dev/input").ok()?;
            let codes: Vec<[u16; 2]> = hotkey.keys().iter().map(|k| k.evdev_codes).collect();
            let mut fds = Vec::new();

            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                if !name_str.starts_with("event") {
                    continue;
                }
                let Ok(path) = CString::new(format!("/dev/input/{name_str}")) else {
                    continue;
                };
                // SAFETY: opening an evdev node read-only and non-blocking.
                let raw_fd = unsafe {
                    libc::open(
                        path.as_ptr(),
                        libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
                    )
                };
                if raw_fd < 0 {
                    continue;
                }
                // SAFETY: `raw_fd` is a freshly opened valid descriptor.
                let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

                let mut ev_bits = [0u8; 4];
                // SAFETY: querying supported event types on `fd`.
                let r_ev =
                    unsafe { libc::ioctl(fd.as_raw_fd(), EVIOCGBIT_EV, ev_bits.as_mut_ptr()) };
                if r_ev < 0 || (ev_bits[0] & (1u8 << EV_KEY)) == 0 {
                    continue;
                }

                let mut key_caps = [0u8; KEY_BYTES];
                // SAFETY: querying supported key codes on `fd`.
                let r_key =
                    unsafe { libc::ioctl(fd.as_raw_fd(), EVIOCGBIT_KEY, key_caps.as_mut_ptr()) };
                if r_key < 0 {
                    continue;
                }

                // Keep devices that can report at least one key in the chord (supports
                // multi-interface USB keyboards and split keyboards).
                let has_any = codes.iter().any(|pair| {
                    pair.iter()
                        .any(|&code| code != 0 && bit_is_set(&key_caps, code))
                });
                if has_any {
                    fds.push(fd);
                }
            }

            if fds.is_empty() {
                None
            } else {
                Some(Self { fds, codes })
            }
        }

        pub(super) fn is_pressed(&self) -> bool {
            let mut combined = [0u8; KEY_BYTES];
            for fd in &self.fds {
                let mut state = [0u8; KEY_BYTES];
                // SAFETY: `EVIOCGKEY` fills `KEY_BYTES` bytes of current key state.
                let r = unsafe { libc::ioctl(fd.as_raw_fd(), EVIOCGKEY, state.as_mut_ptr()) };
                if r >= 0 {
                    for (dst, src) in combined.iter_mut().zip(state.iter()) {
                        *dst |= *src;
                    }
                }
            }
            self.codes.iter().all(|pair| {
                pair.iter()
                    .any(|&code| code != 0 && bit_is_set(&combined, code))
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_and_custom_hotkeys() {
        let def = HudHotkey::default();
        assert_eq!(def.to_string(), "Shift_R+F11");
        assert_eq!(HudHotkey::parse("shift_r+f11"), Some(def));
        assert_eq!(
            HudHotkey::parse("RightShift + F11"),
            Some(HudHotkey::default())
        );

        let single = HudHotkey::parse("F10").unwrap();
        assert_eq!(single.to_string(), "F10");
        assert_eq!(single.keys().len(), 1);

        let multi = HudHotkey::parse("ctrl + shift + h").unwrap();
        assert_eq!(multi.to_string(), "Ctrl+Shift+H");
        assert_eq!(multi.keys().len(), 3);

        // Deduplicates repeated tokens cleanly.
        let dup = HudHotkey::parse("F9+f9").unwrap();
        assert_eq!(dup.keys().len(), 1);

        assert_eq!(HudHotkey::parse(""), None);
        assert_eq!(HudHotkey::parse("Shift_R+"), None);
        assert_eq!(HudHotkey::parse("+F11"), None);
        assert_eq!(HudHotkey::parse("NotAKey"), None);
    }

    #[test]
    fn edge_detector_fires_once_per_press_and_respects_interval() {
        let mut edge = EdgeDetector::new();
        let t0 = Instant::now();

        // Not pressed initially.
        assert!(!edge.update(t0, || false));
        // Within poll interval: skipped even if pressed.
        assert!(!edge.update(t0 + Duration::from_millis(10), || true));
        // After interval: rising edge triggers once.
        assert!(edge.update(t0 + Duration::from_millis(35), || true));
        // Still held: does not re-trigger.
        assert!(!edge.update(t0 + Duration::from_millis(70), || true));
        assert!(!edge.update(t0 + Duration::from_millis(110), || true));
        // Released.
        assert!(!edge.update(t0 + Duration::from_millis(150), || false));
        // Pressed again: triggers again.
        assert!(edge.update(t0 + Duration::from_millis(190), || true));
    }
}

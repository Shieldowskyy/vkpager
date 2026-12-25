//! Pure-Rust 2D layout and quad-instance generator for the in-game HUD.
//!
//! Converts a [`HudSnapshot`] into NDC `[-1.0, 1.0]` rectangle instances with
//! sRGB-correct colors, rounded cards, dynamic progress bars, crisp drop-shadow
//! text, and a 48-sample PCIe migration / frametime sparkline.

use crate::config::{HudCorner, HudMode};
use crate::hud::font::{glyph, GLYPH_H, GLYPH_W};

/// Number of historical frames displayed in the HUD sparkline.
pub const SPARK_SAMPLES: usize = 48;

/// Maximum quad instances emitted per frame (fits comfortably in a 256 KiB VBO).
pub const MAX_HUD_QUADS: usize = 8190;

/// One instanced 2D rectangle uploaded to Binding 1 of the HUD vertex buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadInstance {
    /// `(x_ndc, y_ndc, w_ndc, h_ndc)` in Vulkan clip coordinates `[-1.0, 1.0]`.
    pub rect: [f32; 4],
    /// `(r, g, b, a)` in target attachment space (linearized when target is `*_SRGB`).
    pub color: [f32; 4],
}

/// Operating mode badge displayed in the HUD header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BadgeState {
    /// Sparse 2D/3D paging + host buffer spill active.
    Sparse,
    /// Stage-1 allocation spilling only.
    Tier,
    /// Watchdog tripped; further sparse migrations disabled.
    Watchdog,
    /// Pass-through baseline mode (no memory interception).
    Passthrough,
}

impl BadgeState {
    fn label(self) -> &'static str {
        match self {
            Self::Sparse => "SPARSE",
            Self::Tier => "TIER",
            Self::Watchdog => "WATCHDOG",
            Self::Passthrough => "PASSTHRU",
        }
    }

    fn pill_bg(self) -> [u8; 4] {
        match self {
            Self::Sparse => [32, 92, 44, 235],
            Self::Tier => [110, 72, 16, 235],
            Self::Watchdog => [135, 28, 28, 240],
            Self::Passthrough => [51, 65, 85, 235],
        }
    }

    fn pill_fg(self) -> [u8; 4] {
        match self {
            Self::Sparse => [158, 248, 170, 255],
            Self::Tier => [253, 224, 132, 255],
            Self::Watchdog => [254, 202, 202, 255],
            Self::Passthrough => [203, 213, 225, 255],
        }
    }
}

/// Point-in-time metrics rendered onto one presented frame.
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub badge: BadgeState,
    pub fps: f32,
    pub frame_ms: f32,
    pub vram_used_bytes: u64,
    pub vram_limit_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_limit_bytes: u64,
    pub reported_vram_bytes: Option<u64>,
    pub pcie_mbps: f32,
    pub migrated_total_bytes: u64,
    pub history_frame_ms: [f32; SPARK_SAMPLES],
    pub history_mig_kb: [u32; SPARK_SAMPLES],
    pub history_cursor: usize,
}

fn srgb_channel_to_linear(u: u8) -> f32 {
    let c = f32::from(u) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn encode_rgba(rgba: [u8; 4], is_srgb_target: bool, alpha_scale: f32) -> [f32; 4] {
    let a = (f32::from(rgba[3]) / 255.0) * alpha_scale;
    if is_srgb_target {
        [
            srgb_channel_to_linear(rgba[0]),
            srgb_channel_to_linear(rgba[1]),
            srgb_channel_to_linear(rgba[2]),
            a,
        ]
    } else {
        [
            f32::from(rgba[0]) / 255.0,
            f32::from(rgba[1]) / 255.0,
            f32::from(rgba[2]) / 255.0,
            a,
        ]
    }
}

struct Canvas {
    inv_w: f32,
    inv_h: f32,
    srgb: bool,
    alpha: f32,
    out: Vec<QuadInstance>,
}

impl Canvas {
    fn new(width: u32, height: u32, is_srgb_target: bool, alpha: f32) -> Self {
        Self {
            inv_w: 2.0 / (width.max(1) as f32),
            inv_h: 2.0 / (height.max(1) as f32),
            srgb: is_srgb_target,
            alpha: alpha.clamp(0.0, 1.0),
            out: Vec::with_capacity(2048),
        }
    }

    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, rgba: [u8; 4]) {
        if w <= 0.0 || h <= 0.0 || self.out.len() >= MAX_HUD_QUADS {
            return;
        }
        self.out.push(QuadInstance {
            rect: [
                x * self.inv_w - 1.0,
                y * self.inv_h - 1.0,
                w * self.inv_w,
                h * self.inv_h,
            ],
            color: encode_rgba(rgba, self.srgb, self.alpha),
        });
    }

    /// Draws a pixel-snapped rounded rectangle using 2 corner inset bands.
    fn rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, rgba: [u8; 4]) {
        let r = r.min((h * 0.5).floor()).min((w * 0.5).floor());
        if r < 1.0 {
            self.rect(x, y, w, h, rgba);
            return;
        }
        let r1 = (r * 0.5).ceil().max(1.0);
        // Top inset, upper-mid inset, center body, lower-mid inset, bottom inset.
        self.rect(x + r, y, w - 2.0 * r, r1, rgba);
        if r > r1 {
            self.rect(x + r1, y + r1, w - 2.0 * r1, r - r1, rgba);
            self.rect(x + r1, y + h - r, w - 2.0 * r1, r - r1, rgba);
        }
        self.rect(x, y + r, w, h - 2.0 * r, rgba);
        self.rect(x + r, y + h - r1, w - 2.0 * r, r1, rgba);
    }

    fn glyph_raw(&mut self, x: f32, y: f32, scale: f32, ch: char, rgba: [u8; 4]) {
        if ch == ' ' {
            return;
        }
        let rows = glyph(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let py = y + (ry as f32) * scale;
            let mut col = 0u32;
            while col < 8 {
                if (bits & (0x80 >> col)) != 0 {
                    let start = col;
                    while col < 8 && (bits & (0x80 >> col)) != 0 {
                        col += 1;
                    }
                    let px = x + (start as f32) * scale;
                    let pw = ((col - start) as f32) * scale;
                    self.rect(px, py, pw, scale, rgba);
                } else {
                    col += 1;
                }
            }
        }
    }

    fn text(&mut self, x: f32, y: f32, scale: f32, text: &str, rgba: [u8; 4]) {
        let shadow = [0, 0, 0, 190];
        let mut cx = x;
        for ch in text.chars() {
            self.glyph_raw(cx + scale, y + scale, scale, ch, shadow);
            self.glyph_raw(cx, y, scale, ch, rgba);
            cx += GLYPH_W * scale;
        }
    }
}

fn format_mem_pair(used: u64, limit: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if limit >= 1024 * 1024 * 1024 || used >= 1024 * 1024 * 1024 {
        format!("{:.2}/{:.2} GiB", used as f64 / GIB, limit as f64 / GIB)
    } else {
        format!("{:.0}/{:.0} MiB", used as f64 / MIB, limit as f64 / MIB)
    }
}

fn format_mem_single(bytes: u64) -> String {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.0} MiB", bytes as f64 / MIB)
    }
}

fn vram_bar_color(ratio: f32) -> [u8; 4] {
    if ratio >= 0.93 {
        [239, 68, 68, 255] // Coral red
    } else if ratio >= 0.80 {
        [245, 158, 11, 255] // Amber
    } else {
        [118, 185, 0, 255] // NVIDIA / Emerald green
    }
}

fn choose_scale(height: u32) -> f32 {
    if height >= 1800 {
        3.0
    } else if height >= 900 {
        2.0
    } else {
        1.0
    }
}

fn corner_origin(
    corner: HudCorner,
    screen_w: f32,
    screen_h: f32,
    card_w: f32,
    card_h: f32,
    margin: f32,
) -> (f32, f32) {
    let x = match corner {
        HudCorner::TopLeft | HudCorner::BottomLeft => margin,
        HudCorner::TopRight | HudCorner::BottomRight => (screen_w - card_w - margin).max(margin),
    };
    let y = match corner {
        HudCorner::TopLeft | HudCorner::TopRight => margin,
        HudCorner::BottomLeft | HudCorner::BottomRight => (screen_h - card_h - margin).max(margin),
    };
    (x.floor(), y.floor())
}

/// Builds all NDC rectangle instances for the given HUD mode, target size,
/// opacity multiplier (`0.0..=1.0`), and metrics.
#[must_use]
pub fn build_hud_quads(
    mode: HudMode,
    width: u32,
    height: u32,
    is_srgb_target: bool,
    alpha: f32,
    snap: &HudSnapshot,
) -> Vec<QuadInstance> {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return Vec::new();
    }
    match mode {
        HudMode::Off => Vec::new(),
        HudMode::Compact(corner) => {
            build_compact(corner, width, height, is_srgb_target, alpha, snap)
        }
        HudMode::Full(corner) => build_full(corner, width, height, is_srgb_target, alpha, snap),
    }
}

fn build_compact(
    corner: HudCorner,
    width: u32,
    height: u32,
    is_srgb_target: bool,
    alpha: f32,
    snap: &HudSnapshot,
) -> Vec<QuadInstance> {
    let s = choose_scale(height);
    let pad_x = 10.0 * s;
    let pad_y = 6.0 * s;
    let line = if snap.badge == BadgeState::Passthrough {
        format!(
            "VKPAGER [{}]  {:.0} FPS ({:.1}ms)",
            snap.badge.label(),
            snap.fps,
            snap.frame_ms,
        )
    } else {
        format!(
            "VKPAGER [{}]  VRAM {}  RAM +{}  PCIe {:.0}MB/s  {:.0} FPS ({:.1}ms)",
            snap.badge.label(),
            format_mem_pair(snap.vram_used_bytes, snap.vram_limit_bytes),
            format_mem_single(snap.ram_used_bytes),
            snap.pcie_mbps,
            snap.fps,
            snap.frame_ms,
        )
    };
    let text_w = (line.chars().count() as f32) * GLYPH_W * s;
    let card_w = text_w + pad_x * 2.0 + 4.0 * s;
    let card_h = GLYPH_H * s + pad_y * 2.0;
    let (x0, y0) = corner_origin(
        corner,
        width as f32,
        height as f32,
        card_w,
        card_h,
        12.0 * s,
    );

    let mut c = Canvas::new(width, height, is_srgb_target, alpha);
    c.rounded_rect(x0, y0, card_w, card_h, 4.0 * s, [14, 17, 23, 224]);
    c.rect(
        x0,
        y0 + 2.0 * s,
        3.0 * s,
        card_h - 4.0 * s,
        [118, 185, 0, 255],
    );
    c.text(
        x0 + pad_x + 3.0 * s,
        y0 + pad_y,
        s,
        &line,
        [241, 245, 249, 255],
    );
    c.out
}

fn build_full(
    corner: HudCorner,
    width: u32,
    height: u32,
    is_srgb_target: bool,
    alpha: f32,
    snap: &HudSnapshot,
) -> Vec<QuadInstance> {
    let s = choose_scale(height);
    let pad = 10.0 * s;
    let inner_w = 34.0 * GLYPH_W * s; // 34 monospace columns
    let card_w = inner_w + pad * 2.0 + 4.0 * s;
    let show_mem_bars = snap.badge != BadgeState::Passthrough;
    let show_virt = show_mem_bars && snap.reported_vram_bytes.is_some();
    let show_sparse_telemetry = matches!(snap.badge, BadgeState::Sparse | BadgeState::Watchdog);
    let show_sparkline = show_sparse_telemetry || snap.badge == BadgeState::Passthrough;

    let mut card_h = pad * 2.0
        + GLYPH_H * s // header
        + 7.0 * s; // divider gap
    if show_mem_bars {
        card_h += (GLYPH_H * s + 9.0 * s) * 2.0; // VRAM + RAM rows with bars
    }
    if show_virt {
        card_h += GLYPH_H * s + 4.0 * s;
    }
    if show_sparse_telemetry {
        card_h += GLYPH_H * s + 4.0 * s; // PCIe row
    }
    if show_sparkline {
        card_h += 24.0 * s; // sparkline box
    }

    let (x0, y0) = corner_origin(
        corner,
        width as f32,
        height as f32,
        card_w,
        card_h,
        12.0 * s,
    );
    let mut c = Canvas::new(width, height, is_srgb_target, alpha);

    // Card background + subtle top/bottom border + left accent bar.
    c.rounded_rect(
        x0 - 1.0 * s,
        y0 - 1.0 * s,
        card_w + 2.0 * s,
        card_h + 2.0 * s,
        5.0 * s,
        [255, 255, 255, 26],
    );
    c.rounded_rect(x0, y0, card_w, card_h, 4.0 * s, [13, 17, 23, 224]);
    c.rect(
        x0,
        y0 + 3.0 * s,
        3.0 * s,
        card_h - 6.0 * s,
        [118, 185, 0, 255],
    );

    let ix = x0 + pad + 4.0 * s;
    let mut cy = y0 + pad;

    // 1. Header: "VKPAGER" + status badge pill + right-aligned FPS / ms.
    c.text(ix, cy, s, "VKPAGER", [140, 224, 0, 255]);
    let badge_lbl = snap.badge.label();
    let pill_x = ix + 8.0 * GLYPH_W * s;
    let pill_w = (badge_lbl.len() as f32) * GLYPH_W * s + 8.0 * s;
    c.rounded_rect(
        pill_x,
        cy - 1.0 * s,
        pill_w,
        GLYPH_H * s + 2.0 * s,
        2.0 * s,
        snap.badge.pill_bg(),
    );
    c.text(pill_x + 4.0 * s, cy, s, badge_lbl, snap.badge.pill_fg());

    let fps_txt = format!(
        "{:>3.0} FPS {:>4.1}ms",
        snap.fps.min(999.0),
        snap.frame_ms.min(99.9)
    );
    let fps_w = (fps_txt.chars().count() as f32) * GLYPH_W * s;
    c.text(
        (ix + inner_w - fps_w).max(pill_x + pill_w + 4.0 * s),
        cy,
        s,
        &fps_txt,
        [241, 245, 249, 255],
    );
    cy += GLYPH_H * s + 3.0 * s;

    // Divider.
    c.rect(ix, cy, inner_w, 1.0 * s, [255, 255, 255, 24]);
    cy += 4.0 * s;

    // 2. Physical VRAM + System RAM Offload rows + progress bars.
    if show_mem_bars {
        let vram_ratio = if snap.vram_limit_bytes > 0 {
            (snap.vram_used_bytes as f32 / snap.vram_limit_bytes as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        c.text(ix, cy, s, "VRAM", [156, 163, 175, 255]);
        let vram_val = format!(
            "{} ({:>2.0}%)",
            format_mem_pair(snap.vram_used_bytes, snap.vram_limit_bytes),
            vram_ratio * 100.0
        );
        let vram_val_w = (vram_val.chars().count() as f32) * GLYPH_W * s;
        c.text(
            ix + inner_w - vram_val_w,
            cy,
            s,
            &vram_val,
            [241, 245, 249, 255],
        );
        cy += GLYPH_H * s + 2.0 * s;
        let bar_h = 4.0 * s;
        c.rounded_rect(ix, cy, inner_w, bar_h, 1.0 * s, [255, 255, 255, 28]);
        if vram_ratio > 0.005 {
            c.rounded_rect(
                ix,
                cy,
                (inner_w * vram_ratio).max(2.0 * s),
                bar_h,
                1.0 * s,
                vram_bar_color(vram_ratio),
            );
        }
        cy += bar_h + 4.0 * s;

        let ram_ratio = if snap.ram_limit_bytes > 0 {
            (snap.ram_used_bytes as f32 / snap.ram_limit_bytes as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        c.text(ix, cy, s, "RAM ", [56, 189, 248, 255]);
        let ram_val = format!(
            "+{}",
            format_mem_pair(snap.ram_used_bytes, snap.ram_limit_bytes)
        );
        let ram_val_w = (ram_val.chars().count() as f32) * GLYPH_W * s;
        let ram_fg = if snap.ram_used_bytes > 0 {
            [125, 211, 252, 255]
        } else {
            [156, 163, 175, 255]
        };
        c.text(ix + inner_w - ram_val_w, cy, s, &ram_val, ram_fg);
        cy += GLYPH_H * s + 2.0 * s;
        c.rounded_rect(ix, cy, inner_w, bar_h, 1.0 * s, [255, 255, 255, 28]);
        if ram_ratio > 0.005 {
            c.rounded_rect(
                ix,
                cy,
                (inner_w * ram_ratio).max(2.0 * s),
                bar_h,
                1.0 * s,
                [14, 165, 233, 255],
            );
        }
        cy += bar_h + 4.0 * s;
    }

    // 4. Optional Virtual VRAM line.
    if show_virt {
        if let Some(virt_bytes) = snap.reported_vram_bytes {
            c.text(ix, cy, s, "VIRT", [192, 132, 252, 255]);
            let vtxt = format!("{} reported", format_mem_single(virt_bytes));
            let vw = (vtxt.chars().count() as f32) * GLYPH_W * s;
            c.text(ix + inner_w - vw, cy, s, &vtxt, [233, 213, 255, 255]);
            cy += GLYPH_H * s + 4.0 * s;
        }
    }

    // 5. PCIe live migration rate + 48-bar sparkline.
    if show_sparse_telemetry {
        c.text(ix, cy, s, "PCIe", [156, 163, 175, 255]);
        let pcie_txt = format!(
            "{:>4.0} MB/s  Tot {}",
            snap.pcie_mbps.min(9999.0),
            format_mem_single(snap.migrated_total_bytes)
        );
        let pw = (pcie_txt.chars().count() as f32) * GLYPH_W * s;
        let pcie_fg = if snap.pcie_mbps >= 1.0 {
            [163, 230, 53, 255]
        } else {
            [209, 213, 219, 255]
        };
        c.text(ix + inner_w - pw, cy, s, &pcie_txt, pcie_fg);
        cy += GLYPH_H * s + 4.0 * s;
    }

    if show_sparkline {
        let chart_h = 22.0 * s;
        c.rounded_rect(ix, cy, inner_w, chart_h, 2.0 * s, [6, 9, 14, 210]);
        // Subtle 16.7 ms (60 FPS) reference hairline at mid-height (33.3 ms full scale).
        c.rect(
            ix + 2.0 * s,
            cy + chart_h * 0.5,
            inner_w - 4.0 * s,
            1.0,
            [255, 255, 255, 22],
        );

        let step = (inner_w - 4.0 * s) / (SPARK_SAMPLES as f32);
        let bar_w = (step - 1.0 * s).max(1.0);
        let max_bar_h = chart_h - 3.0 * s;
        for i in 0..SPARK_SAMPLES {
            let idx = (snap.history_cursor + i) % SPARK_SAMPLES;
            let ms = snap.history_frame_ms[idx];
            let mig_kb = snap.history_mig_kb[idx];
            if ms <= 0.0 && mig_kb == 0 {
                continue;
            }
            let norm = (ms / 33.33).clamp(0.08, 1.0);
            let bh = (max_bar_h * norm).max(1.0 * s);
            let bx = ix + 2.0 * s + (i as f32) * step;
            let by = cy + chart_h - 1.0 * s - bh;
            let col = if mig_kb > 0 {
                [56, 189, 248, 245] // Cyan: active PCIe sparse migration on this frame
            } else if ms > 34.0 {
                [248, 113, 113, 235]
            } else if ms > 18.5 {
                [251, 191, 36, 230]
            } else {
                [74, 222, 128, 215]
            };
            c.rect(bx, by, bar_w, bh, col);
        }
    }

    c.out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snap() -> HudSnapshot {
        let mut history_frame_ms = [16.6f32; SPARK_SAMPLES];
        let mut history_mig_kb = [0u32; SPARK_SAMPLES];
        history_frame_ms[10] = 22.4;
        history_mig_kb[10] = 4096;
        HudSnapshot {
            badge: BadgeState::Sparse,
            fps: 60.0,
            frame_ms: 16.6,
            vram_used_bytes: 6 * 1024 * 1024 * 1024,
            vram_limit_bytes: 7 * 1024 * 1024 * 1024,
            ram_used_bytes: 3 * 1024 * 1024 * 1024,
            ram_limit_bytes: 8 * 1024 * 1024 * 1024,
            reported_vram_bytes: Some(16 * 1024 * 1024 * 1024),
            pcie_mbps: 184.0,
            migrated_total_bytes: 4 * 1024 * 1024 * 1024,
            history_frame_ms,
            history_mig_kb,
            history_cursor: 0,
        }
    }

    #[test]
    fn builds_in_bounds_ndc_quads_for_full_and_compact_modes() {
        let snap = sample_snap();
        assert!(build_hud_quads(HudMode::Off, 1920, 1080, true, 1.0, &snap).is_empty());

        for mode in [
            HudMode::Full(HudCorner::TopRight),
            HudMode::Full(HudCorner::BottomLeft),
            HudMode::Compact(HudCorner::TopLeft),
        ] {
            let quads = build_hud_quads(mode, 1920, 1080, true, 1.0, &snap);
            assert!(!quads.is_empty() && quads.len() <= MAX_HUD_QUADS);
            for q in &quads {
                assert!(q.rect[0] >= -1.01 && q.rect[0] + q.rect[2] <= 1.01);
                assert!(q.rect[1] >= -1.01 && q.rect[1] + q.rect[3] <= 1.01);
                assert!(q.rect[2] > 0.0 && q.rect[3] > 0.0);
                for &c in &q.color {
                    assert!((0.0..=1.0).contains(&c));
                }
            }
        }
    }

    #[test]
    fn srgb_targets_linearize_rgb_channels() {
        let snap = sample_snap();
        let srgb_q = build_hud_quads(
            HudMode::Compact(HudCorner::TopRight),
            1280,
            720,
            true,
            1.0,
            &snap,
        );
        let unorm_q = build_hud_quads(
            HudMode::Compact(HudCorner::TopRight),
            1280,
            720,
            false,
            1.0,
            &snap,
        );
        assert_eq!(srgb_q.len(), unorm_q.len());
        // Mid-tone RGB values are darker in linear space than raw sRGB space.
        assert!(srgb_q[0].color[2] < unorm_q[0].color[2]);
        assert!((srgb_q[0].color[3] - unorm_q[0].color[3]).abs() < 1e-5);
    }

    #[test]
    fn alpha_scales_quad_opacity_and_hides_at_zero() {
        let snap = sample_snap();
        let full = build_hud_quads(
            HudMode::Full(HudCorner::TopRight),
            1920,
            1080,
            true,
            1.0,
            &snap,
        );
        let half = build_hud_quads(
            HudMode::Full(HudCorner::TopRight),
            1920,
            1080,
            true,
            0.5,
            &snap,
        );
        let zero = build_hud_quads(
            HudMode::Full(HudCorner::TopRight),
            1920,
            1080,
            true,
            0.0,
            &snap,
        );
        assert_eq!(full.len(), half.len());
        for (a, b) in full.iter().zip(half.iter()) {
            assert!((b.color[3] - a.color[3] * 0.5).abs() < 1e-5);
        }
        assert!(zero.is_empty());
    }
}

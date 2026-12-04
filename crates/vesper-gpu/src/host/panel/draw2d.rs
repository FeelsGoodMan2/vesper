//! Fast anti-aliased 2D software canvas, optically centered Montserrat helpers, and swap-chain packer.

#![allow(clippy::too_many_arguments)]

use windows::Win32::Graphics::Dxgi::Common::*;

use super::font::{GLYPH, Weight, draw_text_mid, glyph, measure};

/// Integer scale for the active display height: 1x through 4K (`<= 2160p`),
/// keeping the menu and HUD compact even under 4K supersampling + 0.67x render scale;
/// 2x auto-activates only above 4K (`>= 2800px` visible height) or via manual 2x.
pub(super) fn auto_scale(swapchain_height: u32, client_height: Option<u32>) -> u32 {
    let visible_h = match client_height {
        Some(ch) if ch > 0 => swapchain_height.min(ch),
        _ => swapchain_height,
    };
    if visible_h >= 2800 { 2 } else { 1 }
}

/// Framerate-independent exponential smoothing (`cur -> target`).
#[inline]
pub(super) fn smooth_exp(cur: f32, target: f32, speed: f32, dt: f32) -> (f32, bool) {
    let diff = target - cur;
    if diff.abs() <= 0.002 {
        (target, false)
    } else {
        let k = 1.0 - (-speed * dt.clamp(0.0, 0.1)).exp();
        (cur + diff * k, true)
    }
}

/// Cubic ease-out `0..=1 -> 0..=1`.
#[inline]
pub(super) fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

/// Bytes per pixel for a supported swap-chain format.
pub(super) fn bpp(format: DXGI_FORMAT) -> Option<usize> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if exp < -14 {
        return 0;
    }
    let h_exp = ((exp + 15).clamp(0, 31) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    h_exp | h_mant
}

/// Encodes an RGB colour into `dst` (length == `bpp(format)`).
pub(super) fn encode(format: DXGI_FORMAT, [r, g, b]: [u8; 3], dst: &mut [u8]) {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => dst[..4].copy_from_slice(&[r, g, b, 0xFF]),
        DXGI_FORMAT_B8G8R8A8_UNORM => dst[..4].copy_from_slice(&[b, g, r, 0xFF]),
        DXGI_FORMAT_R10G10B10A2_UNORM => {
            let r10 = (u32::from(r) * 1023 / 255) & 0x3FF;
            let g10 = (u32::from(g) * 1023 / 255) & 0x3FF;
            let b10 = (u32::from(b) * 1023 / 255) & 0x3FF;
            let word = r10 | (g10 << 10) | (b10 << 20) | (0x3 << 30);
            dst[..4].copy_from_slice(&word.to_le_bytes());
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT => {
            let to_h = |c: u8| {
                let s = f32::from(c) / 255.0;
                f32_to_f16(s * s)
            };
            dst[0..2].copy_from_slice(&to_h(r).to_le_bytes());
            dst[2..4].copy_from_slice(&to_h(g).to_le_bytes());
            dst[4..6].copy_from_slice(&to_h(b).to_le_bytes());
            dst[6..8].copy_from_slice(&0x3C00u16.to_le_bytes());
        }
        _ => {}
    }
}

#[inline]
pub(super) fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) + (f32::from(b[0]) - f32::from(a[0])) * t).round() as u8,
        (f32::from(a[1]) + (f32::from(b[1]) - f32::from(a[1])) * t).round() as u8,
        (f32::from(a[2]) + (f32::from(b[2]) - f32::from(a[2])) * t).round() as u8,
    ]
}

#[inline]
fn sdf_rounded_box(px: f32, py: f32, bx: f32, by: f32, bw: f32, bh: f32, r: f32) -> f32 {
    let cx = bx + bw * 0.5;
    let cy = by + bh * 0.5;
    let hx = (bw * 0.5 - r).max(0.0);
    let hy = (bh * 0.5 - r).max(0.0);
    let dx = (px - cx).abs() - hx;
    let dy = (py - cy).abs() - hy;
    let out = dx.max(0.0).hypot(dy.max(0.0));
    let inside = dx.max(dy).min(0.0);
    out + inside - r
}

pub(super) struct Canvas {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) rgb: Vec<[u8; 3]>,
}

impl Canvas {
    pub(super) fn new(w: u32, h: u32, fill: [u8; 3]) -> Canvas {
        Canvas {
            w: w as usize,
            h: h as usize,
            rgb: vec![fill; (w * h) as usize],
        }
    }

    #[inline]
    pub(super) fn blend_px(&mut self, x: i32, y: i32, color: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || alpha <= 0.002 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let idx = y as usize * self.w + x as usize;
        if a >= 0.998 {
            self.rgb[idx] = color;
            return;
        }
        let bg = self.rgb[idx];
        self.rgb[idx] = [
            (f32::from(bg[0]) + (f32::from(color[0]) - f32::from(bg[0])) * a).round() as u8,
            (f32::from(bg[1]) + (f32::from(color[1]) - f32::from(bg[1])) * a).round() as u8,
            (f32::from(bg[2]) + (f32::from(color[2]) - f32::from(bg[2])) * a).round() as u8,
        ];
    }

    #[inline]
    pub(super) fn rect(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
        let x0 = (x as usize).min(self.w);
        let y0 = (y as usize).min(self.h);
        let x1 = (x.saturating_add(w) as usize).min(self.w);
        let y1 = (y.saturating_add(h) as usize).min(self.h);
        for yy in y0..y1 {
            self.rgb[yy * self.w + x0..yy * self.w + x1].fill(color);
        }
    }

    pub(super) fn fill_rect_alpha(&mut self, x: u32, y: u32, w: u32, h: u32, color: [u8; 3], alpha: f32) {
        if alpha <= 0.002 || w == 0 || h == 0 {
            return;
        }
        if alpha >= 0.998 {
            self.rect(x, y, w, h, color);
            return;
        }
        let x0 = (x as usize).min(self.w);
        let y0 = (y as usize).min(self.h);
        let x1 = (x.saturating_add(w) as usize).min(self.w);
        let y1 = (y.saturating_add(h) as usize).min(self.h);
        for yy in y0..y1 {
            for xx in x0..x1 {
                self.blend_px(xx as i32, yy as i32, color, alpha);
            }
        }
    }

    /// Fast solid/alpha rounded rect (interior rows skip SDF `hypot`).
    pub(super) fn rounded_rect_fill(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        r: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w == 0 || h == 0 || alpha <= 0.002 {
            return;
        }
        let r = r.min(w as f32 * 0.5).min(h as f32 * 0.5);
        let x0 = x as i32;
        let y0 = y as i32;
        let x1 = (x + w).min(self.w as u32) as i32;
        let y1 = (y + h).min(self.h as u32) as i32;
        let ri = r.ceil() as i32 + 1;
        let inner_y0 = y0 + ri;
        let inner_y1 = y1 - ri;
        let inner_x0 = (x0 + ri).min(x1);
        let inner_x1 = (x1 - ri).max(inner_x0);
        let opaque = alpha >= 0.998;

        for yy in y0..y1 {
            if yy >= inner_y0 && yy < inner_y1 {
                if opaque && yy >= 0 && yy < self.h as i32 {
                    let row = yy as usize * self.w;
                    self.rgb[row + x0.max(0) as usize..row + x1.max(0) as usize].fill(color);
                } else {
                    for xx in x0..x1 {
                        self.blend_px(xx, yy, color, alpha);
                    }
                }
            } else {
                for xx in x0..inner_x0 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (0.5 - d).clamp(0.0, 1.0) * alpha);
                }
                if inner_x1 > inner_x0 {
                    if opaque && yy >= 0 && yy < self.h as i32 {
                        let row = yy as usize * self.w;
                        self.rgb[row + inner_x0.max(0) as usize..row + inner_x1.max(0) as usize].fill(color);
                    } else {
                        for xx in inner_x0..inner_x1 {
                            self.blend_px(xx, yy, color, alpha);
                        }
                    }
                }
                for xx in inner_x1..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (0.5 - d).clamp(0.0, 1.0) * alpha);
                }
            }
        }
    }

    /// Fractional-position solid rounded rect (for gliding tab/row/segmented pills).
    pub(super) fn rounded_rect_fill_f(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w <= 0.5 || h <= 0.5 || alpha <= 0.002 {
            return;
        }
        let r = r.min(w * 0.5).min(h * 0.5);
        let x0 = x.floor().max(0.0) as i32;
        let y0 = y.floor().max(0.0) as i32;
        let x1 = (x + w).ceil().min(self.w as f32) as i32;
        let y1 = (y + h).ceil().min(self.h as f32) as i32;
        let ri = r.ceil() as i32 + 2;
        let inner_y0 = y0 + ri;
        let inner_y1 = y1 - ri;
        let inner_x0 = (x0 + ri).min(x1);
        let inner_x1 = (x1 - ri).max(inner_x0);

        for yy in y0..y1 {
            let py = yy as f32 + 0.5;
            if yy >= inner_y0 && yy < inner_y1 {
                for xx in x0..inner_x0 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (0.5 - d).clamp(0.0, 1.0) * alpha);
                }
                for xx in inner_x0..inner_x1 {
                    self.blend_px(xx, yy, color, alpha);
                }
                for xx in inner_x1..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (0.5 - d).clamp(0.0, 1.0) * alpha);
                }
            } else {
                for xx in x0..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (0.5 - d).clamp(0.0, 1.0) * alpha);
                }
            }
        }
    }

    /// Fast 1px anti-aliased rounded border stroke (skips interior pixels).
    pub(super) fn rounded_rect_stroke(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        r: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w == 0 || h == 0 || alpha <= 0.002 {
            return;
        }
        let r = r.min(w as f32 * 0.5).min(h as f32 * 0.5);
        let x0 = x as i32;
        let y0 = y as i32;
        let x1 = (x + w).min(self.w as u32) as i32;
        let y1 = (y + h).min(self.h as u32) as i32;
        let ri = r.ceil() as i32 + 2;
        let inner_y0 = y0 + ri;
        let inner_y1 = y1 - ri;
        let inner_x0 = (x0 + ri).min(x1);
        let inner_x1 = (x1 - ri).max(inner_x0);

        for yy in y0..y1 {
            if yy >= inner_y0 && yy < inner_y1 {
                for xx in x0..(x0 + 2).min(x1) {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
                for xx in (x1 - 2).max(x0)..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
            } else {
                for xx in x0..inner_x0 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
                if yy < y0 + 2 || yy >= y1 - 2 {
                    for xx in inner_x0..inner_x1 {
                        let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                        self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                    }
                }
                for xx in inner_x1..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, yy as f32 + 0.5, x as f32, y as f32, w as f32, h as f32, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
            }
        }
    }

    pub(super) fn rounded_rect_stroke_f(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        r: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w <= 0.5 || h <= 0.5 || alpha <= 0.002 {
            return;
        }
        let r = r.min(w * 0.5).min(h * 0.5);
        let x0 = x.floor().max(0.0) as i32;
        let y0 = y.floor().max(0.0) as i32;
        let x1 = (x + w).ceil().min(self.w as f32) as i32;
        let y1 = (y + h).ceil().min(self.h as f32) as i32;
        let ri = r.ceil() as i32 + 2;
        let inner_y0 = y0 + ri;
        let inner_y1 = y1 - ri;
        let inner_x0 = (x0 + ri).min(x1);
        let inner_x1 = (x1 - ri).max(inner_x0);

        for yy in y0..y1 {
            let py = yy as f32 + 0.5;
            if yy >= inner_y0 && yy < inner_y1 {
                for xx in x0..(x0 + 3).min(x1) {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
                for xx in (x1 - 3).max(x0)..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
            } else {
                for xx in x0..inner_x0 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
                if yy < y0 + 3 || yy >= y1 - 3 {
                    for xx in inner_x0..inner_x1 {
                        let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                        self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                    }
                }
                for xx in inner_x1..x1 {
                    let d = sdf_rounded_box(xx as f32 + 0.5, py, x, y, w, h, r);
                    self.blend_px(xx, yy, color, (1.0 - (d + 0.5).abs()).clamp(0.0, 1.0) * alpha);
                }
            }
        }
    }

    pub(super) fn circle_aa(&mut self, cx: f32, cy: f32, radius: f32, color: [u8; 3], alpha: f32) {
        let x0 = (cx - radius - 1.5).floor().max(0.0) as i32;
        let y0 = (cy - radius - 1.5).floor().max(0.0) as i32;
        let x1 = (cx + radius + 1.5).ceil().min(self.w as f32) as i32;
        let y1 = (cy + radius + 1.5).ceil().min(self.h as f32) as i32;
        for yy in y0..y1 {
            for xx in x0..x1 {
                let dist = (xx as f32 + 0.5 - cx).hypot(yy as f32 + 0.5 - cy) - radius;
                let cov = (0.5 - dist).clamp(0.0, 1.0) * alpha;
                self.blend_px(xx, yy, color, cov);
            }
        }
    }

    pub(super) fn line_aa(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: [u8; 3], alpha: f32) {
        let half = (width * 0.5).max(0.45);
        let pad = half + 1.5;
        let min_x = (x0.min(x1) - pad).floor().max(0.0) as i32;
        let min_y = (y0.min(y1) - pad).floor().max(0.0) as i32;
        let max_x = (x0.max(x1) + pad).ceil().min(self.w as f32) as i32;
        let max_y = (y0.max(y1) + pad).ceil().min(self.h as f32) as i32;
        let vx = x1 - x0;
        let vy = y1 - y0;
        let len2 = vx * vx + vy * vy;
        for yy in min_y..max_y {
            let py = yy as f32 + 0.5;
            for xx in min_x..max_x {
                let px = xx as f32 + 0.5;
                let t = if len2 > 1e-6 {
                    (((px - x0) * vx + (py - y0) * vy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = x0 + vx * t;
                let cy = y0 + vy * t;
                let dist = (px - cx).hypot(py - cy) - half;
                let cov = (0.5 - dist).clamp(0.0, 1.0) * alpha;
                self.blend_px(xx, yy, color, cov);
            }
        }
    }

    pub(super) fn dashed_h_line(&mut self, x: u32, y: u32, w: u32, color: [u8; 3], alpha: f32) {
        let mut cx = x;
        let end = x + w;
        while cx < end {
            let seg = 3u32.min(end - cx);
            for dx in 0..seg {
                self.blend_px((cx + dx) as i32, y as i32, color, alpha);
            }
            cx += 7;
        }
    }

    pub(super) fn dashed_v_line(&mut self, x: u32, y: u32, h: u32, color: [u8; 3], alpha: f32) {
        let mut cy = y;
        let end = y + h;
        while cy < end {
            let seg = 2u32.min(end - cy);
            for dy in 0..seg {
                self.blend_px(x as i32, (cy + dy) as i32, color, alpha);
            }
            cy += 5;
        }
    }

    /// Clean dark neutral graphite architectural shell (Image 1 aesthetic).
    pub(super) fn draw_graphite_shell(&mut self, w: u32, h: u32, r: f32, surface: [u8; 3], border: [u8; 3]) {
        self.rounded_rect_fill(0, 0, w, h, r, surface, 1.0);
        self.rounded_rect_stroke(0, 0, w, h, r, border, 1.0);
    }

    /// Canonical Vesper dual-facet geometric `V` prism emblem (matching VesperLauncher.exe)
    /// rendered with 4x4 supersampled anti-aliasing inside a Carbon-Graphite hairline badge.
    pub(super) fn draw_vesper_mark(&mut self, x: u32, y: u32, size: u32) {
        let s = size as f32;
        let r = (s * 0.24).clamp(3.0, 6.0);
        self.rounded_rect_fill(x, y, size, size, r, [16, 18, 22], 1.0);
        self.rounded_rect_stroke(x, y, size, size, r, [42, 46, 56], 1.0);

        // Exact normalized 32x32 Vesper prism polygon vertices inside the badge (padded ~14%).
        let pad = s * 0.14;
        let inner = (s - pad * 2.0).max(4.0);
        let scale = inner / 32.0;
        let ox = x as f32 + pad;
        let oy = y as f32 + pad;

        let map = |(vx, vy): (f32, f32)| (ox + vx * scale, oy + vy * scale);
        let left_wing = [map((5.5, 7.5)), map((16.0, 26.5)), map((12.1, 26.5)), map((2.0, 7.5))];
        let right_wing = [map((26.5, 7.5)), map((30.0, 7.5)), map((19.9, 26.5)), map((16.0, 26.5))];
        let apex = [map((12.2, 7.5)), map((19.8, 7.5)), map((16.0, 14.8))];

        let point_in_poly = |px: f32, py: f32, pts: &[(f32, f32)]| -> bool {
            let mut inside = false;
            let mut j = pts.len() - 1;
            for i in 0..pts.len() {
                let (xi, yi) = pts[i];
                let (xj, yj) = pts[j];
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
                    inside = !inside;
                }
                j = i;
            }
            inside
        };

        let x0 = x as i32;
        let y0 = y as i32;
        let x1 = (x + size) as i32;
        let y1 = (y + size) as i32;

        // 4x4 subpixel supersampling over the small badge for razor-sharp prism edges
        for py in y0..y1 {
            for px in x0..x1 {
                let mut c_left = 0u32;
                let mut c_right = 0u32;
                let mut c_apex = 0u32;
                for sy in 0..4 {
                    let fy = py as f32 + (sy as f32 + 0.5) * 0.25;
                    for sx in 0..4 {
                        let fx = px as f32 + (sx as f32 + 0.5) * 0.25;
                        if point_in_poly(fx, fy, &left_wing) {
                            c_left += 1;
                        }
                        if point_in_poly(fx, fy, &right_wing) {
                            c_right += 1;
                        }
                        if point_in_poly(fx, fy, &apex) {
                            c_apex += 1;
                        }
                    }
                }
                if c_left > 0 {
                    self.blend_px(px, py, [242, 243, 245], c_left as f32 / 16.0);
                }
                if c_right > 0 {
                    self.blend_px(px, py, [220, 62, 66], c_right as f32 / 16.0);
                }
                if c_apex > 0 {
                    self.blend_px(px, py, [244, 122, 126], (c_apex as f32 / 16.0) * 0.92);
                }
            }
        }
    }

    /// Quiet breathing status indicator dot (no bloated halo).
    pub(super) fn draw_status_dot(&mut self, cx: f32, cy: f32, color: [u8; 3], phase_rad: f32) {
        let pulse = 0.5 + 0.5 * phase_rad.sin();
        self.circle_aa(cx, cy, 3.8, color, 0.14 + pulse * 0.16);
        self.circle_aa(cx, cy, 2.2, color, 0.78 + pulse * 0.22);
    }

    /// Image 1 precision segmented progress bar (flush edge-to-edge cells + subtle shimmer).
    pub(super) fn draw_segmented_bar(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        cells: usize,
        fraction: f32,
        lit_col: [u8; 3],
        bg_cell: [u8; 3],
        shimmer: Option<f32>,
    ) {
        if cells == 0 || w < 8 || h < 3 {
            return;
        }
        let gap = 2.0f32;
        let pitch = (w as f32 + gap) / cells as f32;
        let lit_f = fraction.clamp(0.0, 1.0) * cells as f32;
        let lit_full = lit_f.floor() as usize;
        let lit_rem = lit_f - lit_full as f32;
        for i in 0..cells {
            let x0 = (x as f32 + i as f32 * pitch).round() as u32;
            let x1 = if i + 1 == cells {
                x + w
            } else {
                (x as f32 + (i as f32 + 1.0) * pitch - gap).round() as u32
            };
            let cw = x1.saturating_sub(x0).max(2);
            let t = i as f32 / (cells.saturating_sub(1)).max(1) as f32;
            let mut col = lit_col;
            if i < lit_full {
                if let Some(sh) = shimmer {
                    let dist = ((t - sh).abs()).min(1.0);
                    let boost = (1.0 - dist / 0.14).clamp(0.0, 1.0);
                    col = lerp_rgb(col, [255, 255, 255], boost * 0.35);
                }
                self.rounded_rect_fill(x0, y, cw, h, 1.0, col, 1.0);
            } else if i == lit_full && lit_rem > 0.05 {
                self.rounded_rect_fill(x0, y, cw, h, 1.0, bg_cell, 1.0);
                self.rounded_rect_fill(x0, y, cw, h, 1.0, col, lit_rem);
            } else {
                self.rounded_rect_fill(x0, y, cw, h, 1.0, bg_cell, 1.0);
            }
        }
    }

    /// Flush edge-to-edge segmented multi-category bar (used for smart semantic VRAM breakdown).
    pub(super) fn draw_segmented_stacked_bar(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        cells: usize,
        segments: &[(f32, [u8; 3])],
        bg_cell: [u8; 3],
    ) {
        if cells == 0 || w < 8 || h < 3 {
            return;
        }
        let gap = 2.0f32;
        let pitch = (w as f32 + gap) / cells as f32;
        let mut cell_colors = vec![bg_cell; cells];
        let mut cursor = 0.0f32;
        for &(frac, col) in segments {
            if frac <= 0.001 {
                continue;
            }
            let start = cursor.floor() as usize;
            cursor = (cursor + frac * cells as f32).min(cells as f32);
            let end = cursor.round() as usize;
            let end = if end == start && frac * cells as f32 >= 0.25 {
                (start + 1).min(cells)
            } else {
                end.min(cells)
            };
            for slot in cell_colors.iter_mut().take(end).skip(start) {
                *slot = col;
            }
        }
        for (i, &col) in cell_colors.iter().enumerate() {
            let x0 = (x as f32 + i as f32 * pitch).round() as u32;
            let x1 = if i + 1 == cells {
                x + w
            } else {
                (x as f32 + (i as f32 + 1.0) * pitch - gap).round() as u32
            };
            let cw = x1.saturating_sub(x0).max(2);
            self.rounded_rect_fill(x0, y, cw, h, 1.0, col, 1.0);
        }
    }

    /// Image 1–inspired clean frame-time area curve on matte dark charcoal ground.
    pub(super) fn draw_sparkline(
        &mut self,
        gx: u32,
        gy: u32,
        gw: u32,
        gh: u32,
        primary_ms: &[f32],
        secondary_ms: Option<&[f32]>,
        max_scale: f32,
        target_fps: u32,
        pulse_phase: f32,
        color_fn: fn(f32) -> [u8; 3],
    ) {
        self.rounded_rect_fill(gx, gy, gw, gh, 6.0, [8, 9, 11], 1.0);
        self.rounded_rect_stroke(gx, gy, gw, gh, 6.0, [28, 32, 40], 1.0);

        let pad_x = 8u32;
        let pad_top = 8u32;
        let pad_bot = 6u32;
        let iw = gw.saturating_sub(pad_x * 2);
        let ih = gh.saturating_sub(pad_top + pad_bot);
        if iw < 12 || ih < 12 {
            return;
        }
        let ix = gx + pad_x;
        let iy = gy + pad_top;
        let bot_y = iy + ih - 1;

        // Quiet neutral grid lines
        let mid_y = iy + ih / 2;
        self.dashed_h_line(ix, mid_y, iw, [36, 40, 48], 0.45);
        for q in 1..4 {
            let vx = ix + (iw * q) / 4;
            self.dashed_v_line(vx, iy + 2, ih.saturating_sub(4), [32, 36, 44], 0.35);
        }

        // Target reference line (30 FPS = 33.3ms, 60 FPS = 16.7ms)
        let (target_ms, target_col, target_lbl) = if target_fps >= 60 {
            (16.67f32, [46, 194, 126], "16.7ms")
        } else {
            (33.33f32, [156, 161, 172], "33.3ms")
        };
        let target_y = if target_ms < max_scale {
            let ty = (bot_y as f32 - (target_ms / max_scale) * (ih - 2) as f32).round() as u32;
            self.dashed_h_line(ix, ty, iw, target_col, 0.42);
            Some(ty)
        } else {
            None
        };

        if primary_ms.is_empty() {
            return;
        }

        let points = primary_ms.len().min(iw as usize / 2).max(1);
        let slice = &primary_ms[primary_ms.len() - points..];
        let step_x = if points > 1 {
            (iw - 1) as f32 / (points - 1) as f32
        } else {
            0.0
        };
        let x_off = if points == 1 { ix as f32 + iw as f32 - 2.0 } else { ix as f32 };
        let map_y = |ms: f32| -> f32 {
            let frac = (ms / max_scale).clamp(0.02, 0.98);
            bot_y as f32 - frac * (ih - 3) as f32
        };

        // Subtle vertical gradient wash under primary curve
        for x_rel in 0..iw {
            let fx = if points > 1 {
                (x_rel as f32 / (iw - 1) as f32) * (points - 1) as f32
            } else {
                0.0
            };
            let idx = (fx.floor() as usize).min(points - 1);
            let next = (idx + 1).min(points - 1);
            let frac = fx - idx as f32;
            let ms = slice[idx] + (slice[next] - slice[idx]) * frac;
            let top_y = map_y(ms).ceil() as u32;
            let base_col = color_fn(ms);
            let span = bot_y.saturating_sub(top_y).max(1) as f32;
            for yy in top_y..=bot_y {
                let h_frac = 1.0 - ((yy - top_y) as f32 / span);
                let fill_alpha = 0.02 + 0.19 * h_frac * h_frac;
                self.blend_px((ix + x_rel) as i32, yy as i32, base_col, fill_alpha);
            }
        }

        // Secondary curve (Submit ms) in quiet light-slate neutral so it never fights the primary
        if let Some(sec) = secondary_ms {
            let sp = sec.len().min(points);
            if sp >= 2 {
                let s_slice = &sec[sec.len() - sp..];
                let sx0 = ix as f32 + (points - sp) as f32 * step_x;
                for i in 0..sp - 1 {
                    self.line_aa(
                        sx0 + i as f32 * step_x,
                        map_y(s_slice[i]),
                        sx0 + (i + 1) as f32 * step_x,
                        map_y(s_slice[i + 1]),
                        1.15,
                        [142, 142, 154],
                        0.68,
                    );
                }
            }
        }

        // Smooth AA primary curve stroke in semantic Green/Yellow/Orange/Red
        if points == 1 {
            let lx = x_off;
            let ly = map_y(slice[0]);
            self.draw_status_dot(lx, ly, color_fn(slice[0]), pulse_phase);
        } else {
            for i in 0..points - 1 {
                let col = color_fn((slice[i] + slice[i + 1]) * 0.5);
                self.line_aa(
                    x_off + i as f32 * step_x,
                    map_y(slice[i]),
                    x_off + (i + 1) as f32 * step_x,
                    map_y(slice[i + 1]),
                    1.65,
                    col,
                    0.96,
                );
            }
            // Crisp Image 1 white endpoint marker with quiet ring
            let last_ms = slice[points - 1];
            let lx = x_off + (points - 1) as f32 * step_x;
            let ly = map_y(last_ms);
            let lc = color_fn(last_ms);
            let pulse = 0.5 + 0.5 * pulse_phase.sin();
            self.circle_aa(lx, ly, 4.4 + pulse * 1.2, lc, 0.22 + pulse * 0.16);
            self.circle_aa(lx, ly, 2.5, [248, 248, 250], 1.0);
        }

        // Target reference tag rendered cleanly inside a Carbon-Graphite pill (never collides with curve)
        if let Some(ty) = target_y {
            let lw = self.measure_txt(Weight::Medium, 9, target_lbl).ceil() as u32;
            let py = ty.saturating_sub(14).max(iy);
            self.rounded_rect_fill(ix, py, lw + 8, 12, 3.0, [16, 18, 22], 0.92);
            self.rounded_rect_stroke(ix, py, lw + 8, 12, 3.0, [36, 40, 48], 0.9);
            self.txt_mid((ix + 4) as f32, py as f32 + 6.0, Weight::Medium, 9, target_col, target_lbl);
        }
    }

    // -----------------------------------------------------------------------
    // Optically Aligned Montserrat Typography Helpers
    // -----------------------------------------------------------------------

    #[inline]
    pub(super) fn measure_txt(&self, weight: Weight, size: u16, text: &str) -> f32 {
        measure(weight, size, 0.0, false, text)
    }

    #[inline]
    pub(super) fn measure_tracked(&self, weight: Weight, size: u16, tracking: f32, text: &str) -> f32 {
        measure(weight, size, tracking, false, text)
    }

    #[inline]
    pub(super) fn measure_tabular(&self, weight: Weight, size: u16, text: &str) -> f32 {
        measure(weight, size, 0.0, true, text)
    }

    /// Draw text optically centered vertically on `cy` (exact cap-height midpoint).
    #[inline]
    pub(super) fn txt_mid(&mut self, x: f32, cy: f32, weight: Weight, size: u16, color: [u8; 3], text: &str) -> f32 {
        draw_text_mid(self, x, cy, weight, size, 0.0, false, color, 1.0, text)
    }

    #[inline]
    pub(super) fn txt_mid_alpha(
        &mut self,
        x: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        color: [u8; 3],
        alpha: f32,
        text: &str,
    ) -> f32 {
        draw_text_mid(self, x, cy, weight, size, 0.0, false, color, alpha, text)
    }

    #[inline]
    pub(super) fn txt_tracked_mid(
        &mut self,
        x: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        tracking: f32,
        color: [u8; 3],
        text: &str,
    ) -> f32 {
        draw_text_mid(self, x, cy, weight, size, tracking, false, color, 1.0, text)
    }

    #[inline]
    pub(super) fn txt_tabular_mid(
        &mut self,
        x: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        color: [u8; 3],
        text: &str,
    ) -> f32 {
        draw_text_mid(self, x, cy, weight, size, 0.0, true, color, 1.0, text)
    }

    #[inline]
    pub(super) fn txt_right_mid(
        &mut self,
        right_x: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        color: [u8; 3],
        text: &str,
    ) -> f32 {
        let w = measure(weight, size, 0.0, false, text);
        draw_text_mid(self, right_x - w, cy, weight, size, 0.0, false, color, 1.0, text)
    }

    #[inline]
    pub(super) fn txt_right_tabular_mid(
        &mut self,
        right_x: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        color: [u8; 3],
        text: &str,
    ) -> f32 {
        let w = measure(weight, size, 0.0, true, text);
        draw_text_mid(self, right_x - w, cy, weight, size, 0.0, true, color, 1.0, text)
    }

    /// Draw text centered both horizontally (`cx`) AND optically vertically (`cy`).
    #[inline]
    pub(super) fn txt_center_mid(
        &mut self,
        cx: f32,
        cy: f32,
        weight: Weight,
        size: u16,
        color: [u8; 3],
        text: &str,
    ) -> f32 {
        let w = measure(weight, size, 0.0, false, text);
        draw_text_mid(self, cx - w * 0.5, cy, weight, size, 0.0, false, color, 1.0, text)
    }

    /// Fallback 5×7 bitmap text (used only if GDI font initialization fails).
    pub(super) fn text(&mut self, mut x: u32, y: u32, px: u32, color: [u8; 3], text: &str) -> u32 {
        let step = (GLYPH.0 + 1) * px;
        let shadow = [6, 6, 8];
        for ch in text.bytes() {
            let bits = glyph(ch);
            for (row, &mask) in bits.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                for col in 0..GLYPH.0 {
                    if (mask >> (GLYPH.0 - 1 - col)) & 1 != 0 {
                        let gx = x + col * px;
                        let gy = y + row as u32 * px;
                        self.rect(gx + 1, gy + 1, px, px, shadow);
                        self.rect(gx, gy, px, px, color);
                    }
                }
            }
            x += step;
        }
        x
    }

    /// Packs the logical canvas scaled by `scale` into swap-chain bytes.
    pub(super) fn pack(&self, scale: u32, format: DXGI_FORMAT, pitch: usize) -> Vec<u8> {
        let bytes = bpp(format).unwrap_or(4);
        let s = scale as usize;
        let out_h = self.h * s;
        let mut out = vec![0u8; pitch * out_h];
        let mut enc = [0u8; 8];
        for y in 0..self.h {
            let top = (y * s) * pitch;
            for x in 0..self.w {
                encode(format, self.rgb[y * self.w + x], &mut enc[..bytes]);
                for i in 0..s {
                    let at = top + (x * s + i) * bytes;
                    out[at..at + bytes].copy_from_slice(&enc[..bytes]);
                }
            }
            for i in 1..s {
                out.copy_within(top..top + pitch, top + i * pitch);
            }
        }
        out
    }
}

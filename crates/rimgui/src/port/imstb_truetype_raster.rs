// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe-Rust 1:1 port of the `imstb_truetype.h` v2 analytic signed-area
//! anti-aliased scanline rasterizer, signed distance field (SDF) generator, and
//! separable box-filter oversampling prefilters.
//!
//! Design constraints:
//! - Rust Edition 2024, zero external dependencies (`std` only)
//! - Zero `unsafe`, zero `static mut`, zero `Rc<RefCell<_>>`
//! - Self-contained: active edge lists are stored in flat `Vec<ActiveEdge>`
//!   buffers rather than raw linked-list pointers
//!
//! Key components:
//! - [`RasterEdge`], [`ActiveEdge`], [`RasterBitmap`], [`RasterOutline`]
//! - [`handle_clipped_edge`] and [`fill_active_edges_new`] (exact analytic
//!   trapezoidal/triangular signed-area coverage accumulation)
//! - [`rasterize_sorted_edges`] / [`rasterize_edges`] / [`rasterize_outline`]
//! - [`RasterScratch`] reusable scratch buffers for zero per-glyph allocation
//! - [`h_prefilter`], [`v_prefilter`], [`downsample_box`], and
//!   [`rasterize_outline_oversampled`] for horizontal/vertical oversampling
//! - [`rasterize_sdf`], [`rasterize_sdf_auto`], and [`rasterize_sdf_quads`]
//!   with exact half-open crossing parity and depressed-cubic Bézier distance

use std::f32::consts::TAU;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default SDF value right on the glyph contour boundary (`imstb_truetype.h`
/// callers commonly use `128` or `180`).
pub const DEFAULT_SDF_ONEDGE_VALUE: u8 = 128;

/// Default SDF value delta per pixel of signed Euclidean distance.
pub const DEFAULT_SDF_PIXEL_DIST_SCALE: f32 = 32.0;

/// Small epsilon guarding degenerate edge lengths and vertical denominators.
const EDGE_EPSILON: f32 = 1e-6;

/// Squared length epsilon for point-to-segment distance projection.
const SEG_LEN_SQ_EPSILON: f32 = 1e-12;

/// Maximum supported oversampling factor for clamping helpers.
pub const MAX_OVERSAMPLE_FACTOR: usize = 16;

// ---------------------------------------------------------------------------
// Core geometry & configuration types
// ---------------------------------------------------------------------------

/// Fill rule applied when converting accumulated winding numbers to coverage.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum WindingRule {
    /// Standard `imstb_truetype.h` v2 non-zero winding rule (`abs(winding)`).
    #[default]
    NonZero,
    /// Alternating even-odd parity rule folded smoothly across `[0, 1]`.
    EvenOdd,
}

impl WindingRule {
    /// Converts a signed accumulated winding coverage value into `[0.0, 1.0]`.
    #[inline]
    pub fn coverage_from_winding(self, winding: f32) -> f32 {
        if !winding.is_finite() {
            return 0.0;
        }
        let abs_w = winding.abs();
        match self {
            WindingRule::NonZero => abs_w.clamp(0.0, 1.0),
            WindingRule::EvenOdd => {
                let r = abs_w % 2.0;
                if r > 1.0 { 2.0 - r } else { r }
            }
        }
    }

    /// Evaluates binary inside/outside classification from an integer crossing
    /// count produced by [`compute_crossings_x`].
    #[inline]
    pub fn is_inside(self, crossings: i32) -> bool {
        match self {
            WindingRule::NonZero => crossings != 0,
            WindingRule::EvenOdd => (crossings & 1) != 0,
        }
    }
}

/// 2D floating-point coordinate used by [`RasterOutline`] and [`QuadCurve`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RasterPoint {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate (+Y downward in bitmap space).
    pub y: f32,
}

impl RasterPoint {
    /// Creates a new point.
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Returns `true` when both coordinates are finite numbers.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Component-wise subtraction `self - rhs`.
    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }

    /// Component-wise addition `self + rhs`.
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }

    /// Dot product with another vector.
    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
    }

    /// Euclidean distance to `other`.
    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    /// Applies affine scale and shift `(x * sx + tx, y * sy + ty)`.
    #[inline]
    pub fn transform(self, sx: f32, sy: f32, tx: f32, ty: f32) -> Self {
        Self {
            x: self.x * sx + tx,
            y: self.y * sy + ty,
        }
    }
}

/// Directed linear edge normalized so `y0 <= y1`, mirroring `stbtt__edge`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RasterEdge {
    /// Start X coordinate (corresponding to `y0`).
    pub x0: f32,
    /// Top Y coordinate (`y0 <= y1`).
    pub y0: f32,
    /// End X coordinate (corresponding to `y1`).
    pub x1: f32,
    /// Bottom Y coordinate (`y1 >= y0`).
    pub y1: f32,
    /// Winding direction flag matching `stbtt__edge::invert`.
    ///
    /// When `true`, [`ActiveEdge::direction`] is `+1.0`; when `false`, it is
    /// `-1.0`.
    pub invert: bool,
}

impl RasterEdge {
    /// Constructs a normalized edge from `(ax, ay)` to `(bx, by)`.
    ///
    /// If `ay > by`, the endpoints are swapped and `invert` is flipped so the
    /// invariant `y0 <= y1` always holds. Passing `invert_winding = true`
    /// flips the overall winding polarity (mirroring `stbtt__rasterize`'s
    /// `invert` parameter).
    #[inline]
    pub fn from_points(ax: f32, ay: f32, bx: f32, by: f32, invert_winding: bool) -> Self {
        if ay < by {
            Self {
                x0: ax,
                y0: ay,
                x1: bx,
                y1: by,
                invert: !invert_winding,
            }
        } else {
            Self {
                x0: bx,
                y0: by,
                x1: ax,
                y1: ay,
                invert: invert_winding,
            }
        }
    }

    /// Returns `true` if all coordinates are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.x0.is_finite() && self.y0.is_finite() && self.x1.is_finite() && self.y1.is_finite()
    }

    /// Returns `true` if the edge is horizontal or degenerate in Y.
    #[inline]
    pub fn is_horizontal(&self) -> bool {
        !self.is_finite() || (self.y1 - self.y0).abs() == 0.0
    }

    /// Returns the signed winding direction (`+1.0` or `-1.0`).
    #[inline]
    pub fn direction(&self) -> f32 {
        if self.invert { 1.0 } else { -1.0 }
    }

    /// Vertical span `y1 - y0`.
    #[inline]
    pub fn dy(&self) -> f32 {
        self.y1 - self.y0
    }

    /// Horizontal span `x1 - x0`.
    #[inline]
    pub fn dx(&self) -> f32 {
        self.x1 - self.x0
    }

    /// Returns the minimum X coordinate of the two endpoints.
    #[inline]
    pub fn min_x(&self) -> f32 {
        self.x0.min(self.x1)
    }

    /// Returns the maximum X coordinate of the two endpoints.
    #[inline]
    pub fn max_x(&self) -> f32 {
        self.x0.max(self.x1)
    }
}

/// Active scanline edge state mirroring `stbtt__active_edge`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ActiveEdge {
    /// Current X intersection at the top of the current scanline.
    pub fx: f32,
    /// Horizontal step per unit Y (`dx / dy`).
    pub fdx: f32,
    /// Vertical step per unit X (`dy / dx`), or `0.0` for vertical edges.
    pub fdy: f32,
    /// Signed winding contribution (`+1.0` or `-1.0`).
    pub direction: f32,
    /// Start Y coordinate of this edge.
    pub sy: f32,
    /// End Y coordinate of this edge.
    pub ey: f32,
}

impl ActiveEdge {
    /// Builds an active edge at scanline top `start_point`, mirroring
    /// `stbtt__new_active` with `off_x == 0.0`.
    ///
    /// Returns `None` if the edge is non-finite, horizontal, or produces
    /// non-finite slope values.
    #[inline]
    pub fn from_edge(edge: &RasterEdge, start_point: f32) -> Option<Self> {
        Self::from_edge_offset(edge, 0.0, start_point)
    }

    /// Builds an active edge shifted horizontally by `off_x` at scanline top
    /// `start_point`, mirroring `stbtt__new_active`.
    #[inline]
    pub fn from_edge_offset(edge: &RasterEdge, off_x: f32, start_point: f32) -> Option<Self> {
        if !edge.is_finite() || !off_x.is_finite() || !start_point.is_finite() {
            return None;
        }
        let dy = edge.y1 - edge.y0;
        if dy <= 0.0 || !dy.is_finite() {
            return None;
        }
        let dxdy = (edge.x1 - edge.x0) / dy;
        if !dxdy.is_finite() {
            return None;
        }
        let fdy = if dxdy != 0.0 {
            let inv = 1.0 / dxdy;
            if inv.is_finite() { inv } else { 0.0 }
        } else {
            0.0
        };
        let fx = (edge.x0 - off_x) + dxdy * (start_point - edge.y0);
        if !fx.is_finite() {
            return None;
        }
        Some(Self {
            fx,
            fdx: dxdy,
            fdy,
            direction: if edge.invert { 1.0 } else { -1.0 },
            sy: edge.y0,
            ey: edge.y1,
        })
    }

    /// Advances `fx` by one scanline step (`fx += fdx`).
    #[inline]
    pub fn advance(&mut self) {
        self.fx += self.fdx;
    }

    /// Returns `true` if this edge is still active on scanline top `scan_y_top`.
    #[inline]
    pub fn is_active_at(&self, scan_y_top: f32) -> bool {
        self.ey > scan_y_top
    }
}

/// 8-bit grayscale alpha bitmap mirroring `stbtt__bitmap`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RasterBitmap {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Bytes between consecutive scanlines (`stride >= w`).
    pub stride: usize,
    /// Row-major 8-bit coverage/SDF pixel buffer.
    pub pixels: Vec<u8>,
}

impl RasterBitmap {
    /// Allocates a tightly packed `w x h` zero-initialized bitmap.
    pub fn new(w: usize, h: usize) -> Self {
        Self::with_stride(w, h, w)
    }

    /// Allocates a `w x h` zero-initialized bitmap with explicit row stride.
    ///
    /// If `stride < w`, `stride` is raised to `w` to preserve memory safety.
    pub fn with_stride(w: usize, h: usize, stride: usize) -> Self {
        let effective_stride = stride.max(w);
        let len = effective_stride.checked_mul(h).unwrap_or(0);
        Self {
            w,
            h,
            stride: effective_stride,
            pixels: vec![0u8; len],
        }
    }

    /// Allocates a bitmap filled with `value`.
    pub fn filled(w: usize, h: usize, value: u8) -> Self {
        let len = w.checked_mul(h).unwrap_or(0);
        Self {
            w,
            h,
            stride: w,
            pixels: vec![value; len],
        }
    }

    /// Clears every pixel in the bitmap to `0`.
    pub fn clear(&mut self) {
        self.pixels.fill(0);
    }

    /// Clears every pixel in the bitmap to `value`.
    pub fn fill(&mut self, value: u8) {
        self.pixels.fill(value);
    }

    /// Returns `true` when either dimension is zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Reads the pixel at `(x, y)` without panicking, returning `None` if OOB.
    #[inline]
    pub fn get_checked(&self, x: usize, y: usize) -> Option<u8> {
        if x < self.w && y < self.h {
            self.pixels.get(y * self.stride + x).copied()
        } else {
            None
        }
    }

    /// Reads the pixel at `(x, y)`, returning `0` if out of bounds.
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.get_checked(x, y).unwrap_or(0)
    }

    /// Writes `value` at `(x, y)` when in bounds. Returns `true` if written.
    #[inline]
    pub fn set_checked(&mut self, x: usize, y: usize, value: u8) -> bool {
        if x < self.w && y < self.h {
            if let Some(slot) = self.pixels.get_mut(y * self.stride + x) {
                *slot = value;
                return true;
            }
        }
        false
    }

    /// Writes `value` at `(x, y)` when in bounds (no-op if out of bounds).
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, value: u8) {
        let _ = self.set_checked(x, y, value);
    }

    /// Returns an immutable view of scanline `y` (length `w`).
    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        let start = y * self.stride;
        &self.pixels[start..start + self.w]
    }

    /// Returns a mutable view of scanline `y` (length `w`).
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let start = y * self.stride;
        &mut self.pixels[start..start + self.w]
    }

    /// Sum of all pixel values as `u64` (coverage mass * 255).
    pub fn total_coverage_u64(&self) -> u64 {
        let mut sum = 0u64;
        for y in 0..self.h {
            for &p in self.row(y) {
                sum += u64::from(p);
            }
        }
        sum
    }

    /// Total normalized coverage area in pixels (`sum(pixel / 255.0)`).
    pub fn total_coverage_f64(&self) -> f64 {
        (self.total_coverage_u64() as f64) / 255.0
    }

    /// Count of pixels with value strictly greater than zero.
    pub fn nonzero_count(&self) -> usize {
        let mut count = 0usize;
        for y in 0..self.h {
            for &p in self.row(y) {
                if p > 0 {
                    count += 1;
                }
            }
        }
        count
    }

    /// Maximum pixel value in the bitmap.
    pub fn max_value(&self) -> u8 {
        let mut max_v = 0u8;
        for y in 0..self.h {
            for &p in self.row(y) {
                if p > max_v {
                    max_v = p;
                }
            }
        }
        max_v
    }

    /// Returns a horizontally mirrored copy of this bitmap.
    pub fn flip_x(&self) -> Self {
        let mut out = Self::new(self.w, self.h);
        for y in 0..self.h {
            let src = self.row(y);
            let dst = out.row_mut(y);
            for x in 0..self.w {
                dst[x] = src[self.w - 1 - x];
            }
        }
        out
    }

    /// Returns a vertically mirrored copy of this bitmap.
    pub fn flip_y(&self) -> Self {
        let mut out = Self::new(self.w, self.h);
        for y in 0..self.h {
            let src = self.row(self.h - 1 - y);
            let dst = out.row_mut(y);
            dst.copy_from_slice(src);
        }
        out
    }

    /// Extracts a tightly packed sub-rectangle clipped to bitmap bounds.
    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Self {
        let clamped_w = w.min(self.w.saturating_sub(x0));
        let clamped_h = h.min(self.h.saturating_sub(y0));
        let mut out = Self::new(clamped_w, clamped_h);
        for y in 0..clamped_h {
            let src = &self.row(y0 + y)[x0..x0 + clamped_w];
            out.row_mut(y).copy_from_slice(src);
        }
        out
    }

    /// Computes summary statistics for coverage verification and diagnostics.
    pub fn stats(&self) -> RasterStats {
        if self.is_empty() {
            return RasterStats::default();
        }
        let mut min_v = u8::MAX;
        let mut max_v = 0u8;
        let mut nonzero = 0usize;
        let mut full = 0usize;
        let mut edge = 0usize;
        let mut sum = 0u64;
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        for y in 0..self.h {
            let row = self.row(y);
            for (x, &p) in row.iter().enumerate() {
                if p < min_v {
                    min_v = p;
                }
                if p > max_v {
                    max_v = p;
                }
                if p > 0 {
                    nonzero += 1;
                    sum += u64::from(p);
                    if p == 255 {
                        full += 1;
                    } else {
                        edge += 1;
                    }
                    if x < min_x {
                        min_x = x;
                    }
                    if y < min_y {
                        min_y = y;
                    }
                    if x > max_x {
                        max_x = x;
                    }
                    if y > max_y {
                        max_y = y;
                    }
                }
            }
        }

        let bbox = if nonzero > 0 {
            Some((min_x, min_y, max_x + 1, max_y + 1))
        } else {
            None
        };

        RasterStats {
            min: min_v,
            max: max_v,
            nonzero_pixels: nonzero,
            full_pixels: full,
            edge_pixels: edge,
            total_coverage: (sum as f64) / 255.0,
            bbox,
        }
    }

    /// Bilinearly samples the bitmap at continuous pixel-center coordinates.
    ///
    /// Integer coordinates `(0.0, 0.0)` sample the center of pixel `(0, 0)`.
    /// Out-of-bounds samples are clamped to the nearest edge pixel.
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        if self.is_empty() || !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let max_x = (self.w - 1) as f32;
        let max_y = (self.h - 1) as f32;
        let cx = x.clamp(0.0, max_x);
        let cy = y.clamp(0.0, max_y);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = cx - (x0 as f32);
        let fy = cy - (y0 as f32);

        let v00 = f32::from(self.get(x0, y0));
        let v10 = f32::from(self.get(x1, y0));
        let v01 = f32::from(self.get(x0, y1));
        let v11 = f32::from(self.get(x1, y1));

        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        top + (bot - top) * fy
    }
}

/// Summary statistics computed from a [`RasterBitmap`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RasterStats {
    /// Minimum pixel value.
    pub min: u8,
    /// Maximum pixel value.
    pub max: u8,
    /// Number of pixels with value `> 0`.
    pub nonzero_pixels: usize,
    /// Number of pixels with value `== 255`.
    pub full_pixels: usize,
    /// Number of anti-aliased partial pixels (`1..=254`).
    pub edge_pixels: usize,
    /// Total integrated pixel coverage area (`sum / 255.0`).
    pub total_coverage: f64,
    /// Tight non-zero bounding box `(x0, y0, x1_excl, y1_excl)`.
    pub bbox: Option<(usize, usize, usize, usize)>,
}

/// Difference metrics returned by [`compare_bitmaps`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BitmapDiff {
    /// Maximum absolute per-pixel difference.
    pub max_abs_diff: u8,
    /// Sum of absolute per-pixel differences.
    pub total_abs_diff: u64,
    /// Mean absolute per-pixel difference across overlapping area.
    pub mean_abs_diff: f64,
    /// Count of pixels that differ between the two bitmaps.
    pub mismatch_count: usize,
    /// Whether the two bitmaps have identical dimensions.
    pub same_dimensions: bool,
}

/// Compares two bitmaps pixel-by-pixel across their common dimensions.
pub fn compare_bitmaps(a: &RasterBitmap, b: &RasterBitmap) -> BitmapDiff {
    let same_dimensions = a.w == b.w && a.h == b.h;
    let cw = a.w.min(b.w);
    let ch = a.h.min(b.h);
    let mut max_abs = 0u8;
    let mut total_abs = 0u64;
    let mut mismatches = 0usize;

    for y in 0..ch {
        let ra = a.row(y);
        let rb = b.row(y);
        for x in 0..cw {
            let d = ra[x].abs_diff(rb[x]);
            if d > 0 {
                mismatches += 1;
                total_abs += u64::from(d);
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
    }

    let area = (cw as f64) * (ch as f64);
    let mean_abs = if area > 0.0 {
        (total_abs as f64) / area
    } else {
        0.0
    };

    BitmapDiff {
        max_abs_diff: max_abs,
        total_abs_diff: total_abs,
        mean_abs_diff: mean_abs,
        mismatch_count: mismatches,
        same_dimensions,
    }
}

/// Formats a bitmap as an ASCII art grid for diagnostic inspection.
pub fn render_bitmap_ascii(bitmap: &RasterBitmap) -> String {
    const RAMP: &[u8; 10] = b" .:-=+*#%@";
    let mut out = String::with_capacity(bitmap.h * (bitmap.w + 1));
    for y in 0..bitmap.h {
        let row = bitmap.row(y);
        for &p in row {
            let idx = (usize::from(p) * (RAMP.len() - 1) + 127) / 255;
            out.push(RAMP[idx] as char);
        }
        let _ = writeln!(out);
    }
    out
}

/// Closed-contour polygonal outline ready for analytic scanline or SDF
/// rasterization.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RasterOutline {
    /// Ordered list of closed contours (last vertex connects back to first).
    pub contours: Vec<Vec<RasterPoint>>,
}

impl RasterOutline {
    /// Creates an empty outline with no contours.
    pub fn new() -> Self {
        Self {
            contours: Vec::new(),
        }
    }

    /// Adds a closed polygonal contour if it has at least 3 vertices.
    pub fn push_contour(&mut self, points: Vec<RasterPoint>) {
        if points.len() >= 3 {
            self.contours.push(points);
        }
    }

    /// Creates a clockwise axis-aligned rectangle outline (`+Y` downward).
    pub fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        let mut o = Self::new();
        o.push_contour(vec![
            RasterPoint::new(x0, y0),
            RasterPoint::new(x1, y0),
            RasterPoint::new(x1, y1),
            RasterPoint::new(x0, y1),
        ]);
        o
    }

    /// Creates a counter-clockwise axis-aligned rectangle outline.
    pub fn rect_ccw(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        let mut o = Self::new();
        o.push_contour(vec![
            RasterPoint::new(x0, y0),
            RasterPoint::new(x0, y1),
            RasterPoint::new(x1, y1),
            RasterPoint::new(x1, y0),
        ]);
        o
    }

    /// Creates a single-contour triangle outline.
    pub fn triangle(a: RasterPoint, b: RasterPoint, c: RasterPoint) -> Self {
        let mut o = Self::new();
        o.push_contour(vec![a, b, c]);
        o
    }

    /// Creates a single-contour regular polygon approximating a circle.
    pub fn circle(cx: f32, cy: f32, radius: f32, segments: usize) -> Self {
        let segs = segments.max(3);
        let mut pts = Vec::with_capacity(segs);
        for i in 0..segs {
            let angle = (i as f32) * TAU / (segs as f32);
            pts.push(RasterPoint::new(
                cx + radius * angle.cos(),
                cy + radius * angle.sin(),
            ));
        }
        let mut o = Self::new();
        o.push_contour(pts);
        o
    }

    /// Creates a ring outline (clockwise outer circle, counter-clockwise inner
    /// hole).
    pub fn ring(cx: f32, cy: f32, r_outer: f32, r_inner: f32, segments: usize) -> Self {
        let segs = segments.max(3);
        let mut outer = Vec::with_capacity(segs);
        let mut inner = Vec::with_capacity(segs);
        for i in 0..segs {
            let a_cw = (i as f32) * TAU / (segs as f32);
            outer.push(RasterPoint::new(
                cx + r_outer * a_cw.cos(),
                cy + r_outer * a_cw.sin(),
            ));
            let a_ccw = -a_cw;
            inner.push(RasterPoint::new(
                cx + r_inner * a_ccw.cos(),
                cy + r_inner * a_ccw.sin(),
            ));
        }
        let mut o = Self::new();
        o.push_contour(outer);
        o.push_contour(inner);
        o
    }

    /// Number of contours stored in this outline.
    #[inline]
    pub fn contour_count(&self) -> usize {
        self.contours.len()
    }

    /// Returns `true` when there are no contours.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    /// Computes the floating-point axis-aligned bounding box
    /// `(min_x, min_y, max_x, max_y)`.
    pub fn bounds(&self) -> Option<(f32, f32, f32, f32)> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut found = false;

        for contour in &self.contours {
            for p in contour {
                if !p.is_finite() {
                    continue;
                }
                found = true;
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
            }
        }

        if found {
            Some((min_x, min_y, max_x, max_y))
        } else {
            None
        }
    }

    /// Returns a translated copy of this outline.
    pub fn translated(&self, dx: f32, dy: f32) -> Self {
        let contours = self
            .contours
            .iter()
            .map(|c| {
                c.iter()
                    .map(|p| RasterPoint::new(p.x + dx, p.y + dy))
                    .collect()
            })
            .collect();
        Self { contours }
    }

    /// Returns a scaled copy of this outline.
    pub fn scaled(&self, sx: f32, sy: f32) -> Self {
        let contours = self
            .contours
            .iter()
            .map(|c| {
                c.iter()
                    .map(|p| RasterPoint::new(p.x * sx, p.y * sy))
                    .collect()
            })
            .collect();
        Self { contours }
    }

    /// Converts all closed contours into normalized [`RasterEdge`] segments,
    /// omitting horizontal and non-finite edges.
    pub fn to_edges(
        &self,
        scale_x: f32,
        scale_y: f32,
        shift_x: f32,
        shift_y: f32,
        invert_winding: bool,
    ) -> Vec<RasterEdge> {
        let total_pts: usize = self.contours.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total_pts);
        for contour in &self.contours {
            let n = contour.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let p0 = contour[i].transform(scale_x, scale_y, shift_x, shift_y);
                let p1 = contour[(i + 1) % n].transform(scale_x, scale_y, shift_x, shift_y);
                if !p0.is_finite() || !p1.is_finite() {
                    continue;
                }
                if (p1.y - p0.y).abs() == 0.0 {
                    continue;
                }
                edges.push(RasterEdge::from_points(
                    p0.x,
                    p0.y,
                    p1.x,
                    p1.y,
                    invert_winding,
                ));
            }
        }
        edges
    }

    /// Computes exact signed area using the shoelace formula (positive for CW
    /// contours in `+Y`-down screen coordinates).
    pub fn signed_area(&self) -> f64 {
        let mut total = 0.0f64;
        for contour in &self.contours {
            let n = contour.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let a = contour[i];
                let b = contour[(i + 1) % n];
                total += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
            }
        }
        total * 0.5
    }
}

/// Quadratic Bézier segment used by [`rasterize_sdf_quads`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct QuadCurve {
    /// Start point `P0`.
    pub p0: RasterPoint,
    /// Off-curve control point `P1`.
    pub p1: RasterPoint,
    /// End point `P2`.
    pub p2: RasterPoint,
}

impl QuadCurve {
    /// Constructs a quadratic Bézier curve from three control points.
    #[inline]
    pub const fn new(p0: RasterPoint, p1: RasterPoint, p2: RasterPoint) -> Self {
        Self { p0, p1, p2 }
    }

    /// Evaluates the curve at parameter `t` in `[0, 1]`.
    #[inline]
    pub fn eval(&self, t: f32) -> RasterPoint {
        let u = 1.0 - t;
        RasterPoint::new(
            u * u * self.p0.x + 2.0 * u * t * self.p1.x + t * t * self.p2.x,
            u * u * self.p0.y + 2.0 * u * t * self.p1.y + t * t * self.p2.y,
        )
    }

    /// Flattens this curve into `segments` line pieces appended to `out`.
    pub fn flatten_into(&self, segments: usize, out: &mut Vec<RasterPoint>) {
        let segs = segments.max(1);
        for i in 0..segs {
            let t = (i as f32) / (segs as f32);
            out.push(self.eval(t));
        }
    }
}

/// Parameters controlling [`rasterize_outline`] and
/// [`rasterize_outline_oversampled`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RasterConfig {
    /// Horizontal scale factor applied to outline coordinates.
    pub scale_x: f32,
    /// Vertical scale factor applied to outline coordinates.
    pub scale_y: f32,
    /// Subpixel horizontal shift applied after scaling.
    pub shift_x: f32,
    /// Subpixel vertical shift applied after scaling.
    pub shift_y: f32,
    /// Integer X origin offset in destination bitmap space.
    pub x_off: i32,
    /// Integer Y origin offset in destination bitmap space.
    pub y_off: i32,
    /// Flips edge winding direction (`stbtt__rasterize`'s `invert`).
    pub invert: bool,
    /// Horizontal oversampling factor (`1` disables oversampling).
    pub h_oversample: usize,
    /// Vertical oversampling factor (`1` disables oversampling).
    pub v_oversample: usize,
    /// Whether to run separable box prefilters after oversampled rendering.
    pub apply_prefilter: bool,
    /// Winding rule used to convert accumulated coverage to alpha.
    pub winding_rule: WindingRule,
}

impl Default for RasterConfig {
    fn default() -> Self {
        Self {
            scale_x: 1.0,
            scale_y: 1.0,
            shift_x: 0.0,
            shift_y: 0.0,
            x_off: 0,
            y_off: 0,
            invert: false,
            h_oversample: 1,
            v_oversample: 1,
            apply_prefilter: false,
            winding_rule: WindingRule::NonZero,
        }
    }
}

/// Parameters controlling signed distance field generation via
/// [`rasterize_sdf`] and [`rasterize_sdf_auto`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SdfConfig {
    /// Extra empty margin around the glyph bounding box in pixels.
    pub padding: i32,
    /// Value encoded precisely on the glyph contour boundary (`0..=255`).
    pub onedge_value: u8,
    /// Magnitude added/subtracted per pixel of Euclidean distance.
    pub pixel_dist_scale: f32,
    /// Horizontal scale factor applied to outline coordinates.
    pub scale_x: f32,
    /// Vertical scale factor applied to outline coordinates.
    pub scale_y: f32,
    /// Subpixel horizontal shift applied after scaling.
    pub shift_x: f32,
    /// Subpixel vertical shift applied after scaling.
    pub shift_y: f32,
    /// Integer X offset of the destination bitmap origin.
    pub x_off: i32,
    /// Integer Y offset of the destination bitmap origin.
    pub y_off: i32,
    /// Inverts inside/outside signed distance polarity.
    pub invert: bool,
    /// Winding rule used for inside/outside classification.
    pub winding_rule: WindingRule,
}

impl Default for SdfConfig {
    fn default() -> Self {
        Self {
            padding: 4,
            onedge_value: DEFAULT_SDF_ONEDGE_VALUE,
            pixel_dist_scale: DEFAULT_SDF_PIXEL_DIST_SCALE,
            scale_x: 1.0,
            scale_y: 1.0,
            shift_x: 0.0,
            shift_y: 0.0,
            x_off: 0,
            y_off: 0,
            invert: false,
            winding_rule: WindingRule::NonZero,
        }
    }
}

/// Reusable scratch allocations for [`rasterize_sorted_edges_with_scratch`].
#[derive(Clone, Debug, Default)]
pub struct RasterScratch {
    /// Currently active scanline edges.
    pub active: Vec<ActiveEdge>,
    /// Per-pixel fractional coverage deltas (`len == bitmap.w`).
    pub scanline: Vec<f32>,
    /// Prefix-sum winding fill deltas (`len == bitmap.w + 1`).
    pub scanline_fill: Vec<f32>,
}

impl RasterScratch {
    /// Creates an empty scratch pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensures buffers are sized and zeroed for a scanline of `width` pixels.
    pub fn prepare_scanline(&mut self, width: usize) {
        self.scanline.resize(width, 0.0);
        self.scanline.fill(0.0);
        let fill_len = width.saturating_add(1);
        self.scanline_fill.resize(fill_len, 0.0);
        self.scanline_fill.fill(0.0);
    }

    /// Resets active edge state without releasing backing capacity.
    pub fn clear_active(&mut self) {
        self.active.clear();
    }
}

// ---------------------------------------------------------------------------
// Exact `imstb_truetype.h` v2 analytic area helpers
// ---------------------------------------------------------------------------

/// Mirrors `stbtt__sized_trapezoid_area`.
#[inline]
fn sized_trapezoid_area(height: f32, top_width: f32, bottom_width: f32) -> f32 {
    (top_width + bottom_width) * 0.5 * height
}

/// Mirrors `stbtt__position_trapezoid_area`.
#[inline]
fn position_trapezoid_area(height: f32, tx0: f32, tx1: f32, bx0: f32, bx1: f32) -> f32 {
    sized_trapezoid_area(height, tx1 - tx0, bx1 - bx0)
}

/// Mirrors `stbtt__sized_triangle_area`.
#[inline]
fn sized_triangle_area(height: f32, width: f32) -> f32 {
    height * width * 0.5
}

/// Deterministically sorts raster edges by ascending `y0`, breaking ties by
/// `y1` then `x0`.
pub fn sort_raster_edges(edges: &mut [RasterEdge]) {
    edges.sort_by(|a, b| {
        a.y0.total_cmp(&b.y0)
            .then_with(|| a.y1.total_cmp(&b.y1))
            .then_with(|| a.x0.total_cmp(&b.x0))
    });
}

/// Exact safe-Rust 1:1 port of `stbtt__handle_clipped_edge`.
///
/// Accumulates the signed coverage contributed to pixel column `x` by the edge
/// sub-segment `(x0, y0) -> (x1, y1)` after clipping vertically to
/// `[e.sy, e.ey]`.
///
/// Out-of-bounds `x` indices and degenerate/non-finite segments are safely
/// ignored.
pub fn handle_clipped_edge(
    scanline: &mut [f32],
    x: i32,
    e: &ActiveEdge,
    mut x0: f32,
    mut y0: f32,
    mut x1: f32,
    mut y1: f32,
) {
    if x < 0 || (x as usize) >= scanline.len() {
        return;
    }
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    if y0 >= y1 || e.sy >= e.ey {
        return;
    }
    if y0 > e.ey || y1 < e.sy {
        return;
    }

    let orig_dx = x1 - x0;
    let orig_dy = y1 - y0;
    if y0 < e.sy {
        x0 += orig_dx * (e.sy - y0) / orig_dy;
        y0 = e.sy;
    }
    if y1 > e.ey {
        let cur_dy = y1 - y0;
        if cur_dy <= 0.0 {
            return;
        }
        x1 += (x1 - x0) * (e.ey - y1) / cur_dy;
        y1 = e.ey;
    }
    if y1 <= y0 {
        return;
    }

    let xf = x as f32;
    let xf_next = xf + 1.0;
    let ux = x as usize;
    let seg_h = y1 - y0;

    if x0 <= xf && x1 <= xf {
        scanline[ux] += e.direction * seg_h;
    } else if x0 >= xf_next && x1 >= xf_next {
        // Segment lies entirely to the right of pixel column `x`.
    } else {
        let avg_offset = 0.5 * ((x0 - xf) + (x1 - xf));
        let cov = (1.0 - avg_offset).clamp(0.0, 1.0);
        scanline[ux] += e.direction * seg_h * cov;
    }
}

/// Exact safe-Rust 1:1 port of `stbtt__fill_active_edges_new`.
///
/// Writes fractional edge coverage into `scanline` (length `len`) and full-row
/// winding step transitions into `scanline_fill` (length `len + 1`).
///
/// Note on indexing: `imstb_truetype.h` passes `scanline2 + 1` as
/// `scanline_fill`, so writing `scanline_fill[x + 1]` propagates coverage to
/// all pixels strictly to the right of column `x`. Using a slice of length
/// `len + 1` eliminates negative pointer indexing completely.
pub fn fill_active_edges_new(
    scanline: &mut [f32],
    scanline_fill: &mut [f32],
    len: usize,
    active_edges: &[ActiveEdge],
    y_top: f32,
) {
    if len == 0 || scanline.len() < len || scanline_fill.len() <= len {
        return;
    }
    let y_bottom = y_top + 1.0;
    let len_f = len as f32;

    for e in active_edges {
        if e.ey < y_top || e.sy > y_bottom || !e.fx.is_finite() || !e.fdx.is_finite() {
            continue;
        }

        if e.fdx == 0.0 {
            let x0 = e.fx;
            if x0 < len_f {
                let sy0 = e.sy.max(y_top);
                let sy1 = e.ey.min(y_bottom);
                if sy1 > sy0 {
                    if x0 >= 0.0 {
                        let ix0 = x0 as i32;
                        handle_clipped_edge(scanline, ix0, e, x0, y_top, x0, y_bottom);
                        let fill_idx = (ix0 as usize).saturating_add(1);
                        if fill_idx <= len {
                            scanline_fill[fill_idx] += e.direction * (sy1 - sy0);
                        }
                    } else {
                        scanline_fill[0] += e.direction * (sy1 - sy0);
                    }
                }
            }
            continue;
        }

        let mut x0 = e.fx;
        let dx = e.fdx;
        let mut xb = x0 + dx;
        let mut dy = e.fdy;

        let (mut x_top, mut sy0) = if e.sy > y_top {
            (x0 + dx * (e.sy - y_top), e.sy)
        } else {
            (x0, y_top)
        };
        let (mut x_bottom, mut sy1) = if e.ey < y_bottom {
            (x0 + dx * (e.ey - y_top), e.ey)
        } else {
            (xb, y_bottom)
        };

        if sy1 <= sy0 || !x_top.is_finite() || !x_bottom.is_finite() {
            continue;
        }

        if x_top >= 0.0 && x_bottom >= 0.0 && x_top < len_f && x_bottom < len_f {
            let ix_top = x_top as usize;
            let ix_bottom = x_bottom as usize;

            if ix_top == ix_bottom {
                let x = ix_top;
                let height = (sy1 - sy0) * e.direction;
                let right_edge = (x as f32) + 1.0;
                scanline[x] +=
                    position_trapezoid_area(height, x_top, right_edge, x_bottom, right_edge);
                scanline_fill[x + 1] += height;
            } else {
                if x_top > x_bottom {
                    sy0 = y_bottom - (sy0 - y_top);
                    sy1 = y_bottom - (sy1 - y_top);
                    std::mem::swap(&mut sy0, &mut sy1);
                    std::mem::swap(&mut x_bottom, &mut x_top);
                    dy = -dy;
                    std::mem::swap(&mut x0, &mut xb);
                }

                let x1 = x_top as usize;
                let x2 = x_bottom as usize;
                let x1_next = (x1 + 1) as f32;
                let x2_f = x2 as f32;

                let y_crossing = (y_top + dy * (x1_next - x0)).clamp(sy0, sy1);
                let mut y_final = (y_top + dy * (x2_f - x0)).clamp(y_crossing, sy1);

                let sign = e.direction;
                let mut area = sign * (y_crossing - sy0);
                scanline[x1] += sized_triangle_area(area, x1_next - x_top);

                if y_final > y_bottom {
                    let denom = x2 as i32 - (x1 + 1) as i32;
                    y_final = y_bottom;
                    if denom != 0 {
                        dy = (y_final - y_crossing) / (denom as f32);
                    }
                }

                let step = sign * dy;
                for item in scanline.iter_mut().take(x2).skip(x1 + 1) {
                    *item += area + step * 0.5;
                    area += step;
                }

                let tail_h = (sy1 - y_final).max(0.0);
                scanline[x2] += area
                    + sign * position_trapezoid_area(tail_h, x2_f, x2_f + 1.0, x_bottom, x2_f + 1.0);
                scanline_fill[x2 + 1] += sign * (sy1 - sy0);
            }
        } else {
            // Edge intersects or lies outside left/right bitmap boundaries.
            // Evaluate exact clipped coverage directly into each column so
            // left-of-viewport spans are properly accounted for without needing
            // negative `scanline_fill` indices.
            for x in 0..len {
                let x_i = x as i32;
                let y0 = y_top;
                let x1 = x as f32;
                let x2 = (x + 1) as f32;
                let x3 = xb;
                let y3 = y_bottom;
                let y1 = (x1 - x0) / dx + y_top;
                let y2 = (x2 - x0) / dx + y_top;

                if x0 < x1 && x3 > x2 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x1, y1);
                    handle_clipped_edge(scanline, x_i, e, x1, y1, x2, y2);
                    handle_clipped_edge(scanline, x_i, e, x2, y2, x3, y3);
                } else if x3 < x1 && x0 > x2 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x2, y2);
                    handle_clipped_edge(scanline, x_i, e, x2, y2, x1, y1);
                    handle_clipped_edge(scanline, x_i, e, x1, y1, x3, y3);
                } else if x0 < x1 && x3 > x1 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x1, y1);
                    handle_clipped_edge(scanline, x_i, e, x1, y1, x3, y3);
                } else if x3 < x1 && x0 > x1 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x1, y1);
                    handle_clipped_edge(scanline, x_i, e, x1, y1, x3, y3);
                } else if x0 < x2 && x3 > x2 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x2, y2);
                    handle_clipped_edge(scanline, x_i, e, x2, y2, x3, y3);
                } else if x3 < x2 && x0 > x2 {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x2, y2);
                    handle_clipped_edge(scanline, x_i, e, x2, y2, x3, y3);
                } else {
                    handle_clipped_edge(scanline, x_i, e, x0, y0, x3, y3);
                }
            }
        }
    }
}

/// Exact safe-Rust 1:1 port of `stbtt__rasterize_sorted_edges` using the
/// default [`WindingRule::NonZero`] fill rule.
pub fn rasterize_sorted_edges(
    result: &mut RasterBitmap,
    edges: &[RasterEdge],
    x_off: i32,
    y_off: i32,
) {
    let mut scratch = RasterScratch::new();
    rasterize_sorted_edges_with_scratch(
        result,
        edges,
        x_off,
        y_off,
        WindingRule::NonZero,
        &mut scratch,
    );
}

/// Variant of [`rasterize_sorted_edges`] accepting a caller-supplied
/// [`WindingRule`] and reusable [`RasterScratch`] buffers.
pub fn rasterize_sorted_edges_with_scratch(
    result: &mut RasterBitmap,
    edges: &[RasterEdge],
    x_off: i32,
    y_off: i32,
    winding_rule: WindingRule,
    scratch: &mut RasterScratch,
) {
    if result.is_empty() {
        return;
    }
    let w = result.w;
    let h = result.h;
    let off_x_f = x_off as f32;
    let off_y_f = y_off as f32;

    scratch.clear_active();
    let mut e_idx = 0usize;

    for j in 0..h {
        scratch.prepare_scanline(w);
        let scan_y_top = j as f32;
        let scan_y_bottom = scan_y_top + 1.0;

        // Remove edges whose bottom ended at or above this scanline.
        scratch.active.retain(|a| a.is_active_at(scan_y_top));

        // Activate all new edges starting at or before the bottom of this row.
        while e_idx < edges.len() && (edges[e_idx].y0 - off_y_f) <= scan_y_bottom {
            let edge = &edges[e_idx];
            e_idx += 1;
            if edge.is_horizontal() {
                continue;
            }
            let local_edge = RasterEdge {
                x0: edge.x0,
                y0: edge.y0 - off_y_f,
                x1: edge.x1,
                y1: edge.y1 - off_y_f,
                invert: edge.invert,
            };
            if local_edge.y1 <= scan_y_top {
                continue;
            }
            if let Some(ae) = ActiveEdge::from_edge_offset(&local_edge, off_x_f, scan_y_top) {
                if ae.ey > scan_y_top {
                    scratch.active.push(ae);
                }
            }
        }

        if !scratch.active.is_empty() {
            fill_active_edges_new(
                &mut scratch.scanline,
                &mut scratch.scanline_fill,
                w,
                &scratch.active,
                scan_y_top,
            );
        }

        let row = result.row_mut(j);
        let mut sum = 0.0f32;
        for i in 0..w {
            sum += scratch.scanline_fill[i];
            let k = scratch.scanline[i] + sum;
            let cov = winding_rule.coverage_from_winding(k);
            let m = (cov * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            row[i] = m;
        }

        for ae in &mut scratch.active {
            ae.advance();
        }
    }
}

/// Sorts `edges` and rasterizes them into `result` using
/// [`WindingRule::NonZero`].
pub fn rasterize_edges(
    result: &mut RasterBitmap,
    edges: &mut [RasterEdge],
    x_off: i32,
    y_off: i32,
) {
    sort_raster_edges(edges);
    rasterize_sorted_edges(result, edges, x_off, y_off);
}

/// Sorts `edges` and rasterizes them into `result` with the specified winding
/// rule.
pub fn rasterize_edges_with_rule(
    result: &mut RasterBitmap,
    edges: &mut [RasterEdge],
    x_off: i32,
    y_off: i32,
    winding_rule: WindingRule,
) {
    sort_raster_edges(edges);
    let mut scratch = RasterScratch::new();
    rasterize_sorted_edges_with_scratch(result, edges, x_off, y_off, winding_rule, &mut scratch);
}

/// Rasterizes a [`RasterOutline`] into a `w x h` anti-aliased bitmap using
/// `config`.
///
/// When `config.h_oversample > 1` or `config.v_oversample > 1`, this delegates
/// to [`rasterize_outline_oversampled`].
pub fn rasterize_outline(
    outline: &RasterOutline,
    w: usize,
    h: usize,
    config: &RasterConfig,
) -> RasterBitmap {
    let h_ov = config.h_oversample.max(1);
    let v_ov = config.v_oversample.max(1);
    if h_ov > 1 || v_ov > 1 {
        return rasterize_outline_oversampled(outline, w, h, config);
    }
    let mut bitmap = RasterBitmap::new(w, h);
    if bitmap.is_empty() || outline.is_empty() {
        return bitmap;
    }
    let mut edges = outline.to_edges(
        config.scale_x,
        config.scale_y,
        config.shift_x,
        config.shift_y,
        config.invert,
    );
    rasterize_edges_with_rule(
        &mut bitmap,
        &mut edges,
        config.x_off,
        config.y_off,
        config.winding_rule,
    );
    bitmap
}

/// Computes tight pixel bounds around a scaled [`RasterOutline`] and rasterizes
/// it with `padding` pixels on every side.
///
/// Returns `(bitmap, x_off, y_off)`.
pub fn rasterize_outline_auto(
    outline: &RasterOutline,
    padding: i32,
    config: &RasterConfig,
) -> (RasterBitmap, i32, i32) {
    let Some((min_x, min_y, max_x, max_y)) = outline.bounds() else {
        return (RasterBitmap::new(0, 0), 0, 0);
    };
    let sx0 = min_x * config.scale_x + config.shift_x;
    let sx1 = max_x * config.scale_x + config.shift_x;
    let sy0 = min_y * config.scale_y + config.shift_y;
    let sy1 = max_y * config.scale_y + config.shift_y;
    let (lo_x, hi_x) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
    let (lo_y, hi_y) = if sy0 <= sy1 { (sy0, sy1) } else { (sy1, sy0) };

    let pad = padding.max(0);
    let x_off = (lo_x.floor() as i32).saturating_sub(pad);
    let y_off = (lo_y.floor() as i32).saturating_sub(pad);
    let x1 = (hi_x.ceil() as i32).saturating_add(pad);
    let y1 = (hi_y.ceil() as i32).saturating_add(pad);

    let w = (x1 - x_off).max(0) as usize;
    let h = (y1 - y_off).max(0) as usize;
    let mut cfg = *config;
    cfg.x_off = x_off;
    cfg.y_off = y_off;
    (rasterize_outline(outline, w, h, &cfg), x_off, y_off)
}

// ---------------------------------------------------------------------------
// Separable box-filter oversampling (`stbtt__h_prefilter` / `v_prefilter`)
// ---------------------------------------------------------------------------

/// Applies the horizontal causal box prefilter mirroring `stbtt__h_prefilter`.
///
/// Uses a sliding window of width `kernel_width` across every scanline and
/// drains the tail cleanly so edge energy is preserved instead of clipped.
pub fn h_prefilter(bitmap: &mut RasterBitmap, kernel_width: usize) {
    if bitmap.is_empty() || kernel_width <= 1 {
        return;
    }
    let w = bitmap.w;
    let k = kernel_width.min(MAX_OVERSAMPLE_FACTOR);
    let half = (k as u32) / 2;
    let mut buf = vec![0u8; k];
    let mut src = vec![0u8; w];

    for y in 0..bitmap.h {
        let row = bitmap.row_mut(y);
        src.copy_from_slice(row);
        buf.fill(0);
        let mut total = 0u32;

        // Main sliding sum across the row.
        for x in 0..w {
            let slot = x % k;
            let outgoing = u32::from(buf[slot]);
            let incoming = u32::from(src[x]);
            total = total.wrapping_sub(outgoing).wrapping_add(incoming);
            buf[slot] = src[x];
            let avg = (total + half) / (k as u32);
            row[x] = avg.min(255) as u8;
        }
    }
}

/// Applies the energy-conserving horizontal box filter with tail drain into a
/// new bitmap widened by `kernel_width - 1` pixels (exact support of the box
/// convolution).
pub fn h_prefilter_full(bitmap: &RasterBitmap, kernel_width: usize) -> RasterBitmap {
    if bitmap.is_empty() || kernel_width <= 1 {
        return bitmap.clone();
    }
    let k = kernel_width.min(MAX_OVERSAMPLE_FACTOR);
    let out_w = bitmap.w + k - 1;
    let mut out = RasterBitmap::new(out_w, bitmap.h);
    let half = (k as u32) / 2;
    let mut buf = vec![0u8; k];

    for y in 0..bitmap.h {
        let src = bitmap.row(y);
        let dst = out.row_mut(y);
        buf.fill(0);
        let mut total = 0u32;

        for x in 0..out_w {
            let slot = x % k;
            let outgoing = u32::from(buf[slot]);
            let incoming_u8 = if x < bitmap.w { src[x] } else { 0 };
            total = total.wrapping_sub(outgoing).wrapping_add(u32::from(incoming_u8));
            buf[slot] = incoming_u8;
            let avg = (total + half) / (k as u32);
            dst[x] = avg.min(255) as u8;
        }
    }
    out
}

/// Applies the vertical causal box prefilter mirroring `stbtt__v_prefilter`.
pub fn v_prefilter(bitmap: &mut RasterBitmap, kernel_width: usize) {
    if bitmap.is_empty() || kernel_width <= 1 {
        return;
    }
    let h = bitmap.h;
    let k = kernel_width.min(MAX_OVERSAMPLE_FACTOR);
    let half = (k as u32) / 2;
    let mut buf = vec![0u8; k];
    let mut col = vec![0u8; h];

    for x in 0..bitmap.w {
        for y in 0..h {
            col[y] = bitmap.get(x, y);
        }
        buf.fill(0);
        let mut total = 0u32;
        for y in 0..h {
            let slot = y % k;
            let outgoing = u32::from(buf[slot]);
            let incoming = u32::from(col[y]);
            total = total.wrapping_sub(outgoing).wrapping_add(incoming);
            buf[slot] = col[y];
            let avg = (total + half) / (k as u32);
            bitmap.set(x, y, avg.min(255) as u8);
        }
    }
}

/// Applies the energy-conserving vertical box filter with tail drain into a
/// new bitmap taller by `kernel_width - 1` pixels.
pub fn v_prefilter_full(bitmap: &RasterBitmap, kernel_width: usize) -> RasterBitmap {
    if bitmap.is_empty() || kernel_width <= 1 {
        return bitmap.clone();
    }
    let k = kernel_width.min(MAX_OVERSAMPLE_FACTOR);
    let out_h = bitmap.h + k - 1;
    let mut out = RasterBitmap::new(bitmap.w, out_h);
    let half = (k as u32) / 2;
    let mut buf = vec![0u8; k];

    for x in 0..bitmap.w {
        buf.fill(0);
        let mut total = 0u32;
        for y in 0..out_h {
            let slot = y % k;
            let outgoing = u32::from(buf[slot]);
            let incoming_u8 = if y < bitmap.h { bitmap.get(x, y) } else { 0 };
            total = total.wrapping_sub(outgoing).wrapping_add(u32::from(incoming_u8));
            buf[slot] = incoming_u8;
            let avg = (total + half) / (k as u32);
            out.set(x, y, avg.min(255) as u8);
        }
    }
    out
}

/// Applies both horizontal and vertical causal box prefilters in-place.
pub fn apply_box_prefilter(bitmap: &mut RasterBitmap, h_kernel: usize, v_kernel: usize) {
    if h_kernel > 1 {
        h_prefilter(bitmap, h_kernel);
    }
    if v_kernel > 1 {
        v_prefilter(bitmap, v_kernel);
    }
}

/// Downsamples an oversampled bitmap by integer factors `(h_factor, v_factor)`
/// using exact area-conserving box integration.
pub fn downsample_box(src: &RasterBitmap, h_factor: usize, v_factor: usize) -> RasterBitmap {
    let hf = h_factor.max(1);
    let vf = v_factor.max(1);
    if src.is_empty() || (hf == 1 && vf == 1) {
        return src.clone();
    }
    let out_w = src.w.div_ceil(hf);
    let out_h = src.h.div_ceil(vf);
    let area = (hf * vf) as u32;
    let half = area / 2;
    let mut out = RasterBitmap::new(out_w, out_h);

    for oy in 0..out_h {
        let sy0 = oy * vf;
        let sy1 = (sy0 + vf).min(src.h);
        for ox in 0..out_w {
            let sx0 = ox * hf;
            let sx1 = (sx0 + hf).min(src.w);
            let mut sum = 0u32;
            for sy in sy0..sy1 {
                let row = src.row(sy);
                for &p in &row[sx0..sx1] {
                    sum += u32::from(p);
                }
            }
            let avg = (sum + half) / area;
            out.set(ox, oy, avg.min(255) as u8);
        }
    }
    out
}

/// Rasterizes an outline at `(w * h_oversample) x (h * v_oversample)`,
/// optionally runs separable box prefiltering, and box-downsamples to `w x h`.
pub fn rasterize_outline_oversampled(
    outline: &RasterOutline,
    w: usize,
    h: usize,
    config: &RasterConfig,
) -> RasterBitmap {
    let h_ov = config.h_oversample.clamp(1, MAX_OVERSAMPLE_FACTOR);
    let v_ov = config.v_oversample.clamp(1, MAX_OVERSAMPLE_FACTOR);
    if w == 0 || h == 0 || outline.is_empty() {
        return RasterBitmap::new(w, h);
    }

    let hi_w = w.saturating_mul(h_ov);
    let hi_h = h.saturating_mul(v_ov);
    let mut hi_bmp = RasterBitmap::new(hi_w, hi_h);
    let hf = h_ov as f32;
    let vf = v_ov as f32;

    let mut edges = outline.to_edges(
        config.scale_x * hf,
        config.scale_y * vf,
        config.shift_x * hf,
        config.shift_y * vf,
        config.invert,
    );
    let off_x = config.x_off.saturating_mul(h_ov as i32);
    let off_y = config.y_off.saturating_mul(v_ov as i32);
    rasterize_edges_with_rule(&mut hi_bmp, &mut edges, off_x, off_y, config.winding_rule);

    if config.apply_prefilter {
        apply_box_prefilter(&mut hi_bmp, h_ov, v_ov);
    }
    downsample_box(&hi_bmp, h_ov, v_ov)
}

// ---------------------------------------------------------------------------
// Signed Distance Field (SDF) generator (`stbtt_GetGlyphSDF`)
// ---------------------------------------------------------------------------

/// Counts horizontal ray crossings from `(px, py)` toward `(+infinity, py)`
/// using half-open Y intervals `[min(y0,y1), max(y0,y1))` to prevent
/// double-counting shared vertices.
pub fn compute_crossings_x(edges: &[RasterEdge], px: f32, py: f32) -> i32 {
    let mut winding = 0i32;
    for e in edges {
        if !e.is_finite() || e.is_horizontal() {
            continue;
        }
        // Edges are normalized so y0 <= y1.
        if e.y0 <= py && e.y1 > py {
            let t = (py - e.y0) / (e.y1 - e.y0);
            let ix = e.x0 + t * (e.x1 - e.x0);
            if ix > px {
                if e.invert {
                    winding += 1;
                } else {
                    winding -= 1;
                }
            }
        }
    }
    winding
}

/// Computes squared Euclidean distance from point `(px, py)` to segment
/// `(x0, y0) -> (x1, y1)`.
#[inline]
pub fn point_to_segment_dist_sq(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= SEG_LEN_SQ_EPSILON {
        let ex = px - x0;
        let ey = py - y0;
        return ex * ex + ey * ey;
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let qx = x0 + t * dx;
    let qy = y0 + t * dy;
    let ex = px - qx;
    let ey = py - qy;
    ex * ex + ey * ey
}

/// Solves the real roots of `x^3 + a*x^2 + b*x + c = 0` using Cardano's
/// depressed cubic formula (mirroring `stbtt__solve_cubic`).
///
/// Returns `(roots, count)` where the first `count` entries of `roots` are
/// valid real solutions.
pub fn solve_cubic_real_roots(a: f32, b: f32, c: f32) -> ([f32; 3], usize) {
    let mut r = [0.0f32; 3];
    let a64 = f64::from(a);
    let b64 = f64::from(b);
    let c64 = f64::from(c);

    let p = b64 - (a64 * a64) / 3.0;
    let p3 = p * p * p;
    let q = (2.0 * a64 * a64 * a64 - 9.0 * a64 * b64 + 27.0 * c64) / 27.0;
    let d = (q * q) / 4.0 + p3 / 27.0;
    let offset = a64 / 3.0;

    if d > 0.0 {
        let sq = d.sqrt();
        let u = (-q * 0.5 + sq).cbrt();
        let v = (-q * 0.5 - sq).cbrt();
        r[0] = (u + v - offset) as f32;
        (r, 1)
    } else if p.abs() <= 1e-12 {
        r[0] = ((-q).cbrt() - offset) as f32;
        (r, 1)
    } else {
        let rad = (-p3 / 27.0).max(0.0).sqrt();
        let cos_arg = if rad > 0.0 {
            (-q / (2.0 * rad)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let phi = cos_arg.acos();
        let t = 2.0 * (-p / 3.0).max(0.0).sqrt();
        r[0] = (t * (phi / 3.0).cos() - offset) as f32;
        r[1] = (t * ((phi + std::f64::consts::TAU) / 3.0).cos() - offset) as f32;
        r[2] = (t * ((phi + 2.0 * std::f64::consts::TAU) / 3.0).cos() - offset) as f32;
        (r, 3)
    }
}

/// Computes exact squared Euclidean distance from point `p` to a quadratic
/// Bézier curve using the derivative-dot-product cubic equation.
pub fn point_to_quad_bezier_dist_sq(p: RasterPoint, curve: &QuadCurve) -> f32 {
    let a = curve.p0.sub(p);
    let b = curve.p1.sub(curve.p0);
    let c = curve.p2.sub(curve.p1).sub(b);

    // Always test endpoints `t = 0` and `t = 1`.
    let mut best = a.dot(a);
    let end = curve.p2.sub(p);
    best = best.min(end.dot(end));

    // Minimize |a + 2 b t + c t^2|^2 -> c.c t^3 + 3 b.c t^2 + (2 b.b + a.c) t + a.b = 0.
    let cc = c.dot(c);
    if cc <= SEG_LEN_SQ_EPSILON {
        // Degenerate quadratic (collinear / linear): use segment distance.
        return best.min(point_to_segment_dist_sq(
            p.x, p.y, curve.p0.x, curve.p0.y, curve.p2.x, curve.p2.y,
        ));
    }

    let inv_cc = 1.0 / cc;
    let qa = 3.0 * b.dot(c) * inv_cc;
    let qb = (2.0 * b.dot(b) + a.dot(c)) * inv_cc;
    let qc = a.dot(b) * inv_cc;

    let (roots, count) = solve_cubic_real_roots(qa, qb, qc);
    for &t in &roots[..count] {
        if t > 0.0 && t < 1.0 && t.is_finite() {
            let q = curve.eval(t);
            let dx = q.x - p.x;
            let dy = q.y - p.y;
            best = best.min(dx * dx + dy * dy);
        }
    }
    best
}

/// Encodes a signed distance (positive inside, negative outside) as an 8-bit
/// SDF texel using `config`.
#[inline]
fn encode_sdf_value(signed_dist: f32, config: &SdfConfig) -> u8 {
    let raw = f32::from(config.onedge_value) + signed_dist * config.pixel_dist_scale;
    if !raw.is_finite() {
        return 0;
    }
    (raw + 0.5).clamp(0.0, 255.0) as u8
}

/// Generates a signed distance field bitmap of explicit size `w x h` from a
/// polygonal [`RasterOutline`].
///
/// Distance is measured from each pixel center `(x_off + x + 0.5, y_off + y + 0.5)`
/// to the closest outline segment. Pixels inside the contour are encoded
/// above `config.onedge_value`; pixels outside are encoded below it.
pub fn rasterize_sdf(
    outline: &RasterOutline,
    w: usize,
    h: usize,
    config: &SdfConfig,
) -> RasterBitmap {
    let mut bitmap = RasterBitmap::new(w, h);
    if bitmap.is_empty() || outline.is_empty() {
        return bitmap;
    }

    // Build all segments for distance queries (including horizontal edges!)
    // and normalized non-horizontal edges for exact winding parity.
    let total_pts: usize = outline.contours.iter().map(Vec::len).sum();
    let mut segments = Vec::with_capacity(total_pts);
    let mut crossing_edges = Vec::with_capacity(total_pts);

    for contour in &outline.contours {
        let n = contour.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let p0 = contour[i].transform(
                config.scale_x,
                config.scale_y,
                config.shift_x,
                config.shift_y,
            );
            let p1 = contour[(i + 1) % n].transform(
                config.scale_x,
                config.scale_y,
                config.shift_x,
                config.shift_y,
            );
            if !p0.is_finite() || !p1.is_finite() {
                continue;
            }
            segments.push((p0.x, p0.y, p1.x, p1.y));
            if (p1.y - p0.y).abs() > EDGE_EPSILON * 0.01 {
                crossing_edges.push(RasterEdge::from_points(p0.x, p0.y, p1.x, p1.y, false));
            }
        }
    }

    if segments.is_empty() {
        return bitmap;
    }

    for y in 0..h {
        let py = (config.y_off as f32) + (y as f32) + 0.5;
        let row = bitmap.row_mut(y);
        for (x, slot) in row.iter_mut().enumerate() {
            let px = (config.x_off as f32) + (x as f32) + 0.5;
            let mut min_dist_sq = f32::INFINITY;
            for &(x0, y0, x1, y1) in &segments {
                let d2 = point_to_segment_dist_sq(px, py, x0, y0, x1, y1);
                if d2 < min_dist_sq {
                    min_dist_sq = d2;
                }
            }
            let dist = if min_dist_sq.is_finite() {
                min_dist_sq.sqrt()
            } else {
                0.0
            };
            let crossings = compute_crossings_x(&crossing_edges, px, py);
            let mut inside = config.winding_rule.is_inside(crossings);
            if config.invert {
                inside = !inside;
            }
            let signed_dist = if inside { dist } else { -dist };
            *slot = encode_sdf_value(signed_dist, config);
        }
    }

    bitmap
}

/// Automatically computes padded bounding box dimensions matching
/// `stbtt_GetGlyphSDF` and renders the SDF bitmap.
///
/// Returns `(bitmap, x_off, y_off)`.
pub fn rasterize_sdf_auto(outline: &RasterOutline, config: &SdfConfig) -> (RasterBitmap, i32, i32) {
    let Some((min_x, min_y, max_x, max_y)) = outline.bounds() else {
        return (RasterBitmap::new(0, 0), 0, 0);
    };
    let sx0 = min_x * config.scale_x + config.shift_x;
    let sx1 = max_x * config.scale_x + config.shift_x;
    let sy0 = min_y * config.scale_y + config.shift_y;
    let sy1 = max_y * config.scale_y + config.shift_y;
    let (lo_x, hi_x) = if sx0 <= sx1 { (sx0, sx1) } else { (sx1, sx0) };
    let (lo_y, hi_y) = if sy0 <= sy1 { (sy0, sy1) } else { (sy1, sy0) };

    let pad = config.padding.max(0);
    let x_off = (lo_x.floor() as i32).saturating_sub(pad);
    let y_off = (lo_y.floor() as i32).saturating_sub(pad);
    let x1 = (hi_x.ceil() as i32).saturating_add(pad);
    let y1 = (hi_y.ceil() as i32).saturating_add(pad);
    let w = (x1 - x_off).max(0) as usize;
    let h = (y1 - y_off).max(0) as usize;

    let mut cfg = *config;
    cfg.x_off = x_off;
    cfg.y_off = y_off;
    (rasterize_sdf(outline, w, h, &cfg), x_off, y_off)
}

/// Generates an exact signed distance field from closed loops of quadratic
/// Bézier curves using [`point_to_quad_bezier_dist_sq`].
///
/// Inside/outside parity is evaluated on a flattened copy of the contours
/// (`flatten_steps` segments per curve).
pub fn rasterize_sdf_quads(
    contours: &[Vec<QuadCurve>],
    w: usize,
    h: usize,
    flatten_steps: usize,
    config: &SdfConfig,
) -> RasterBitmap {
    let mut bitmap = RasterBitmap::new(w, h);
    if bitmap.is_empty() || contours.is_empty() {
        return bitmap;
    }

    let steps = flatten_steps.max(4);
    let mut scaled_curves = Vec::new();
    let mut outline = RasterOutline::new();

    for contour in contours {
        if contour.is_empty() {
            continue;
        }
        let mut poly = Vec::with_capacity(contour.len() * steps);
        for curve in contour {
            let sc = QuadCurve::new(
                curve.p0.transform(
                    config.scale_x,
                    config.scale_y,
                    config.shift_x,
                    config.shift_y,
                ),
                curve.p1.transform(
                    config.scale_x,
                    config.scale_y,
                    config.shift_x,
                    config.shift_y,
                ),
                curve.p2.transform(
                    config.scale_x,
                    config.scale_y,
                    config.shift_x,
                    config.shift_y,
                ),
            );
            if !sc.p0.is_finite() || !sc.p1.is_finite() || !sc.p2.is_finite() {
                continue;
            }
            sc.flatten_into(steps, &mut poly);
            scaled_curves.push(sc);
        }
        outline.push_contour(poly);
    }

    if scaled_curves.is_empty() {
        return bitmap;
    }

    let crossing_edges = outline.to_edges(1.0, 1.0, 0.0, 0.0, false);

    for y in 0..h {
        let py = (config.y_off as f32) + (y as f32) + 0.5;
        let row = bitmap.row_mut(y);
        for (x, slot) in row.iter_mut().enumerate() {
            let px = (config.x_off as f32) + (x as f32) + 0.5;
            let p = RasterPoint::new(px, py);
            let mut min_dist_sq = f32::INFINITY;
            for curve in &scaled_curves {
                let d2 = point_to_quad_bezier_dist_sq(p, curve);
                if d2 < min_dist_sq {
                    min_dist_sq = d2;
                }
            }
            let dist = if min_dist_sq.is_finite() {
                min_dist_sq.sqrt()
            } else {
                0.0
            };
            let crossings = compute_crossings_x(&crossing_edges, px, py);
            let mut inside = config.winding_rule.is_inside(crossings);
            if config.invert {
                inside = !inside;
            }
            let signed_dist = if inside { dist } else { -dist };
            *slot = encode_sdf_value(signed_dist, config);
        }
    }

    bitmap
}

/// Reconstructs an anti-aliased alpha bitmap from an SDF bitmap using a linear
/// smoothstep ramp of width `transition_values` centered at `onedge_value`.
pub fn reconstruct_alpha_from_sdf(
    sdf: &RasterBitmap,
    onedge_value: u8,
    transition_values: f32,
) -> RasterBitmap {
    let mut out = RasterBitmap::new(sdf.w, sdf.h);
    let half = (transition_values.max(1.0)) * 0.5;
    let center = f32::from(onedge_value);
    let lo = center - half;
    let hi = center + half;
    let inv = 1.0 / (hi - lo);

    for y in 0..sdf.h {
        let src = sdf.row(y);
        let dst = out.row_mut(y);
        for x in 0..sdf.w {
            let t = ((f32::from(src[x]) - lo) * inv).clamp(0.0, 1.0);
            dst[x] = (t * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_f64(actual: f64, expected: f64, tol: f64, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: actual={actual:.6}, expected={expected:.6}, diff={:.6}, tol={tol:.6}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn test_bitmap_basics_and_stride() {
        let mut bmp = RasterBitmap::with_stride(4, 3, 8);
        assert_eq!(bmp.w, 4);
        assert_eq!(bmp.h, 3);
        assert_eq!(bmp.stride, 8);
        assert_eq!(bmp.pixels.len(), 24);
        assert!(!bmp.is_empty());

        assert!(bmp.set_checked(2, 1, 200));
        assert!(!bmp.set_checked(4, 1, 99));
        assert!(!bmp.set_checked(0, 3, 99));
        assert_eq!(bmp.get(2, 1), 200);
        assert_eq!(bmp.get(4, 1), 0);
        assert_eq!(bmp.get_checked(2, 1), Some(200));
        assert_eq!(bmp.get_checked(4, 1), None);
        assert_eq!(bmp.row(1), &[0, 0, 200, 0]);
        assert_eq!(bmp.nonzero_count(), 1);
        assert_eq!(bmp.max_value(), 200);

        let flipped_x = bmp.flip_x();
        assert_eq!(flipped_x.get(1, 1), 200);
        let flipped_y = bmp.flip_y();
        assert_eq!(flipped_y.get(2, 1), 200);

        let cropped = bmp.crop(1, 1, 3, 2);
        assert_eq!(cropped.w, 3);
        assert_eq!(cropped.h, 2);
        assert_eq!(cropped.get(1, 0), 200);

        let stats = bmp.stats();
        assert_eq!(stats.min, 0);
        assert_eq!(stats.max, 200);
        assert_eq!(stats.nonzero_pixels, 1);
        assert_eq!(stats.full_pixels, 0);
        assert_eq!(stats.edge_pixels, 1);
        assert_eq!(stats.bbox, Some((2, 1, 3, 2)));

        let ascii = render_bitmap_ascii(&bmp);
        assert_eq!(ascii.lines().count(), 3);
        bmp.clear();
        assert_eq!(bmp.total_coverage_u64(), 0);
    }

    #[test]
    fn test_bitmap_stride_floor_and_empty() {
        let bmp = RasterBitmap::with_stride(5, 2, 2);
        assert_eq!(bmp.stride, 5);
        assert_eq!(bmp.pixels.len(), 10);

        let empty = RasterBitmap::new(0, 10);
        assert!(empty.is_empty());
        assert_eq!(empty.stats(), RasterStats::default());
        assert_eq!(empty.sample_bilinear(0.0, 0.0), 0.0);
    }

    #[test]
    fn test_active_edge_creation_and_guards() {
        let horiz = RasterEdge::from_points(0.0, 5.0, 10.0, 5.0, false);
        assert!(horiz.is_horizontal());
        assert!(ActiveEdge::from_edge(&horiz, 5.0).is_none());

        let nan_edge = RasterEdge::from_points(f32::NAN, 0.0, 1.0, 2.0, false);
        assert!(ActiveEdge::from_edge(&nan_edge, 0.0).is_none());

        // Downward edge -> invert=true -> direction=+1.0
        let down = RasterEdge::from_points(2.0, 0.0, 6.0, 4.0, false);
        assert!(down.invert);
        let mut ae = ActiveEdge::from_edge_offset(&down, 1.0, 1.0).unwrap();
        assert!((ae.fx - 2.0).abs() < 1e-6); // 2 + 1.0*(1-0) - 1 = 2
        assert!((ae.fdx - 1.0).abs() < 1e-6);
        assert!((ae.fdy - 1.0).abs() < 1e-6);
        assert_eq!(ae.direction, 1.0);
        ae.advance();
        assert!((ae.fx - 3.0).abs() < 1e-6);

        // Upward edge -> endpoints swapped, invert=false -> direction=-1.0
        let up = RasterEdge::from_points(6.0, 4.0, 2.0, 0.0, false);
        assert!(!up.invert);
        assert_eq!(up.y0, 0.0);
        assert_eq!(up.y1, 4.0);
        let ae_up = ActiveEdge::from_edge(&up, 0.0).unwrap();
        assert_eq!(ae_up.direction, -1.0);
    }

    #[test]
    fn test_handle_clipped_edge_exact_cases() {
        let mut scanline = [0.0f32; 5];
        let e = ActiveEdge {
            fx: 2.5,
            fdx: 0.0,
            fdy: 0.0,
            direction: 1.0,
            sy: 0.25,
            ey: 0.75,
        };

        // Entirely to the left of pixel 3 -> full clipped height (0.5).
        handle_clipped_edge(&mut scanline, 3, &e, 2.5, 0.0, 2.5, 1.0);
        assert!((scanline[3] - 0.5).abs() < 1e-6);

        // Inside pixel 2 at x = 2.5 -> half coverage of height 0.5 = 0.25.
        handle_clipped_edge(&mut scanline, 2, &e, 2.5, 0.0, 2.5, 1.0);
        assert!((scanline[2] - 0.25).abs() < 1e-6);

        // Entirely to the right of pixel 1 -> zero contribution.
        handle_clipped_edge(&mut scanline, 1, &e, 2.5, 0.0, 2.5, 1.0);
        assert_eq!(scanline[1], 0.0);

        // Reversed y order and out-of-bounds x are safely ignored.
        handle_clipped_edge(&mut scanline, 2, &e, 2.5, 1.0, 2.5, 0.0);
        handle_clipped_edge(&mut scanline, -1, &e, 0.0, 0.0, 0.0, 1.0);
        handle_clipped_edge(&mut scanline, 5, &e, 0.0, 0.0, 0.0, 1.0);
        assert!((scanline[2] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_fill_active_edges_new_hand_traced_slopes() {
        // Case 1: Left-to-right edge (0.5, 0.125) -> (3.5, 0.875) across 4 px.
        let e1 = ActiveEdge {
            fx: 0.0,
            fdx: 4.0,
            fdy: 0.25,
            direction: 1.0,
            sy: 0.125,
            ey: 0.875,
        };
        let mut s = [0.0f32; 4];
        let mut f = [0.0f32; 5];
        fill_active_edges_new(&mut s, &mut f, 4, &[e1], 0.0);
        assert!((s[0] - 0.03125).abs() < 1e-5);
        assert!((s[1] - 0.25).abs() < 1e-5);
        assert!((s[2] - 0.50).abs() < 1e-5);
        assert!((s[3] - 0.71875).abs() < 1e-5);
        assert!((f[4] - 0.75).abs() < 1e-5);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.5).abs() < 1e-5);

        // Case 2: Right-to-left edge (x_top > x_bottom swap branch)
        // (1.5, 0.25) -> (0.5, 0.75) inside [0, 3].
        let e2 = ActiveEdge {
            fx: 2.0,
            fdx: -2.0,
            fdy: -0.5,
            direction: 1.0,
            sy: 0.25,
            ey: 0.75,
        };
        let mut s2 = [0.0f32; 3];
        let mut f2 = [0.0f32; 4];
        fill_active_edges_new(&mut s2, &mut f2, 3, &[e2], 0.0);
        assert!((s2[0] - 0.0625).abs() < 1e-5);
        assert!((s2[1] - 0.4375).abs() < 1e-5);
        assert_eq!(s2[2], 0.0);
        assert!((f2[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_fill_active_edges_new_vertical_and_left_clipped() {
        let vertical_left = ActiveEdge {
            fx: -2.5,
            fdx: 0.0,
            fdy: 0.0,
            direction: 1.0,
            sy: 0.0,
            ey: 1.0,
        };
        let mut s = [0.0f32; 4];
        let mut f = [0.0f32; 5];
        fill_active_edges_new(&mut s, &mut f, 4, &[vertical_left], 0.0);
        assert!((f[0] - 1.0).abs() < 1e-6);

        let vertical_in = ActiveEdge {
            fx: 1.25,
            fdx: 0.0,
            fdy: 0.0,
            direction: -1.0,
            sy: 0.0,
            ey: 1.0,
        };
        s.fill(0.0);
        f.fill(0.0);
        fill_active_edges_new(&mut s, &mut f, 4, &[vertical_in], 0.0);
        assert!((s[1] - (-0.75)).abs() < 1e-6);
        assert!((f[2] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_exact_integer_rectangle_coverage() {
        let outline = RasterOutline::rect(2.0, 3.0, 8.0, 9.0);
        let bmp = rasterize_outline(&outline, 12, 12, &RasterConfig::default());
        for y in 0..12 {
            for x in 0..12 {
                let expected = if (2..8).contains(&x) && (3..9).contains(&y) {
                    255
                } else {
                    0
                };
                assert_eq!(bmp.get(x, y), expected, "pixel ({x}, {y})");
            }
        }
        assert_close_f64(bmp.total_coverage_f64(), 36.0, 1e-6, "rect area");
    }

    #[test]
    fn test_subpixel_rectangle_area_conservation() {
        let w = 4.35f32;
        let h = 3.62f32;
        let expected_area = f64::from(w) * f64::from(h);
        for &ox in &[0.0f32, 0.25, 0.33, 0.5, 0.75, 0.91] {
            for &oy in &[0.0f32, 0.2, 0.5, 0.83] {
                let outline = RasterOutline::rect(2.0 + ox, 2.0 + oy, 2.0 + ox + w, 2.0 + oy + h);
                let bmp = rasterize_outline(&outline, 12, 12, &RasterConfig::default());
                assert_close_f64(
                    bmp.total_coverage_f64(),
                    expected_area,
                    0.08,
                    &format!("shift ({ox}, {oy})"),
                );
            }
        }
    }

    #[test]
    fn test_subpixel_shift_linear_ramp() {
        for step in 0..=10 {
            let frac = (step as f32) * 0.1;
            let outline = RasterOutline::rect(2.0 + frac, 1.0, 6.0, 4.0);
            let bmp = rasterize_outline(&outline, 8, 5, &RasterConfig::default());
            let expected = ((1.0 - frac) * 255.0).round() as i32;
            let actual = i32::from(bmp.get(2, 2));
            assert!(
                (actual - expected).abs() <= 1,
                "step={step}: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn test_diagonal_triangle_area_conservation() {
        let tri = RasterOutline::triangle(
            RasterPoint::new(2.0, 2.0),
            RasterPoint::new(14.0, 4.0),
            RasterPoint::new(5.0, 15.0),
        );
        let analytic_area = tri.signed_area().abs();
        let bmp = rasterize_outline(&tri, 18, 18, &RasterConfig::default());
        assert_close_f64(bmp.total_coverage_f64(), analytic_area, 0.15, "triangle area");
    }

    #[test]
    fn test_symmetry_square_diamond_circle() {
        let cfg = RasterConfig::default();

        // Centered square (even size, fractional margins)
        let sq = RasterOutline::rect(2.25, 2.25, 13.75, 13.75);
        let bmp_sq = rasterize_outline(&sq, 16, 16, &cfg);
        assert_eq!(compare_bitmaps(&bmp_sq, &bmp_sq.flip_x()).max_abs_diff, 0);
        assert_eq!(compare_bitmaps(&bmp_sq, &bmp_sq.flip_y()).max_abs_diff, 0);

        // Diamond
        let mut diamond = RasterOutline::new();
        diamond.push_contour(vec![
            RasterPoint::new(8.0, 1.5),
            RasterPoint::new(14.5, 8.0),
            RasterPoint::new(8.0, 14.5),
            RasterPoint::new(1.5, 8.0),
        ]);
        let bmp_d = rasterize_outline(&diamond, 16, 16, &cfg);
        assert!(compare_bitmaps(&bmp_d, &bmp_d.flip_x()).max_abs_diff <= 1);
        assert!(compare_bitmaps(&bmp_d, &bmp_d.flip_y()).max_abs_diff <= 1);

        // Circle
        let circle = RasterOutline::circle(10.0, 10.0, 7.2, 64);
        let bmp_c = rasterize_outline(&circle, 20, 20, &cfg);
        assert!(compare_bitmaps(&bmp_c, &bmp_c.flip_x()).max_abs_diff <= 1);
        assert!(compare_bitmaps(&bmp_c, &bmp_c.flip_y()).max_abs_diff <= 1);
        let expected_area = std::f64::consts::PI * 7.2 * 7.2;
        assert_close_f64(bmp_c.total_coverage_f64(), expected_area, 1.0, "circle area");
    }

    #[test]
    fn test_winding_cw_vs_ccw_equivalence() {
        let cw = RasterOutline::rect(1.3, 2.7, 9.4, 10.2);
        let ccw = RasterOutline::rect_ccw(1.3, 2.7, 9.4, 10.2);
        let bmp_cw = rasterize_outline(&cw, 12, 12, &RasterConfig::default());
        let bmp_ccw = rasterize_outline(&ccw, 12, 12, &RasterConfig::default());
        assert_eq!(compare_bitmaps(&bmp_cw, &bmp_ccw).max_abs_diff, 0);
    }

    #[test]
    fn test_winding_hole_nonzero_vs_evenodd() {
        // Opposite-winding inner square -> hole under both rules.
        let mut hole_opp = RasterOutline::rect(1.0, 1.0, 11.0, 11.0);
        hole_opp.push_contour(vec![
            RasterPoint::new(4.0, 4.0),
            RasterPoint::new(4.0, 8.0),
            RasterPoint::new(8.0, 8.0),
            RasterPoint::new(8.0, 4.0),
        ]);
        let bmp_nz = rasterize_outline(&hole_opp, 12, 12, &RasterConfig::default());
        let eo_cfg = RasterConfig {
            winding_rule: WindingRule::EvenOdd,
            ..RasterConfig::default()
        };
        let bmp_eo = rasterize_outline(&hole_opp, 12, 12, &eo_cfg);
        assert_eq!(bmp_nz.get(5, 5), 0);
        assert_eq!(bmp_nz.get(2, 2), 255);
        assert_close_f64(bmp_nz.total_coverage_f64(), 100.0 - 16.0, 1e-6, "ring area");
        assert_eq!(compare_bitmaps(&bmp_nz, &bmp_eo).max_abs_diff, 0);

        // Same-winding inner square -> filled under NonZero, hollow under EvenOdd.
        let mut same = RasterOutline::rect(1.0, 1.0, 11.0, 11.0);
        same.push_contour(vec![
            RasterPoint::new(4.0, 4.0),
            RasterPoint::new(8.0, 4.0),
            RasterPoint::new(8.0, 8.0),
            RasterPoint::new(4.0, 8.0),
        ]);
        let bmp_same_nz = rasterize_outline(&same, 12, 12, &RasterConfig::default());
        let bmp_same_eo = rasterize_outline(&same, 12, 12, &eo_cfg);
        assert_eq!(bmp_same_nz.get(5, 5), 255);
        assert_close_f64(bmp_same_nz.total_coverage_f64(), 100.0, 1e-6, "same nz");
        assert_eq!(bmp_same_eo.get(5, 5), 0);
        assert_close_f64(bmp_same_eo.total_coverage_f64(), 84.0, 1e-6, "same eo");
    }

    #[test]
    fn test_bowtie_self_intersecting_polygon() {
        let mut bowtie = RasterOutline::new();
        bowtie.push_contour(vec![
            RasterPoint::new(2.0, 2.0),
            RasterPoint::new(14.0, 14.0),
            RasterPoint::new(14.0, 2.0),
            RasterPoint::new(2.0, 14.0),
        ]);
        let bmp = rasterize_outline(&bowtie, 16, 16, &RasterConfig::default());
        assert!(compare_bitmaps(&bmp, &bmp.flip_x()).max_abs_diff <= 1);
        assert!(compare_bitmaps(&bmp, &bmp.flip_y()).max_abs_diff <= 1);
        // Two triangles each base 12, height 6 -> total area 72.
        assert_close_f64(bmp.total_coverage_f64(), 72.0, 0.5, "bowtie area");
    }

    #[test]
    fn test_clipping_offscreen_edges() {
        let large = RasterOutline::rect(-50.0, -30.0, 60.0, 40.0);
        let bmp_full = rasterize_outline(&large, 16, 12, &RasterConfig::default());
        assert_eq!(bmp_full.stats().full_pixels, 16 * 12);

        let partial = RasterOutline::rect(-20.0, 2.0, 5.5, 9.5);
        let clipped = RasterOutline::rect(0.0, 2.0, 5.5, 9.5);
        let a = rasterize_outline(&partial, 12, 12, &RasterConfig::default());
        let b = rasterize_outline(&clipped, 12, 12, &RasterConfig::default());
        assert_eq!(compare_bitmaps(&a, &b).max_abs_diff, 0);

        let right_partial = RasterOutline::rect(6.5, 2.0, 40.0, 9.5);
        let right_clipped = RasterOutline::rect(6.5, 2.0, 12.0, 9.5);
        let ra = rasterize_outline(&right_partial, 12, 12, &RasterConfig::default());
        let rb = rasterize_outline(&right_clipped, 12, 12, &RasterConfig::default());
        assert_eq!(compare_bitmaps(&ra, &rb).max_abs_diff, 0);
    }

    #[test]
    fn test_extreme_slopes_slivers_and_nan_inputs() {
        // Very shallow slant across 40 pixels.
        let mut shallow = RasterOutline::new();
        shallow.push_contour(vec![
            RasterPoint::new(0.0, 5.0),
            RasterPoint::new(40.0, 5.2),
            RasterPoint::new(40.0, 8.2),
            RasterPoint::new(0.0, 8.0),
        ]);
        let bmp_s = rasterize_outline(&shallow, 40, 12, &RasterConfig::default());
        assert_close_f64(bmp_s.total_coverage_f64(), 120.0, 0.25, "shallow area");

        // Sub-pixel thin sliver.
        let sliver = RasterOutline::rect(4.2, 2.0, 4.45, 10.0);
        let bmp_sliver = rasterize_outline(&sliver, 10, 12, &RasterConfig::default());
        assert_close_f64(bmp_sliver.total_coverage_f64(), 2.0, 0.05, "sliver area");

        // NaN / Inf contour points safely ignored.
        let mut bad = RasterOutline::new();
        bad.push_contour(vec![
            RasterPoint::new(f32::NAN, 1.0),
            RasterPoint::new(5.0, f32::INFINITY),
            RasterPoint::new(2.0, 3.0),
        ]);
        let bmp_bad = rasterize_outline(&bad, 8, 8, &RasterConfig::default());
        assert_eq!(bmp_bad.total_coverage_u64(), 0);
    }

    #[test]
    fn test_prefilter_energy_conservation_and_constant() {
        // Constant field stays constant under causal prefilter after warmup.
        let mut constant = RasterBitmap::filled(12, 8, 200);
        h_prefilter(&mut constant, 4);
        assert_eq!(constant.get(8, 4), 200);
        v_prefilter(&mut constant, 4);
        assert_eq!(constant.get(8, 6), 200);

        // Full-support box prefilter conserves impulse energy.
        let mut impulse = RasterBitmap::new(10, 10);
        impulse.set(3, 4, 255);
        let h_full = h_prefilter_full(&impulse, 4);
        assert_eq!(h_full.w, 13);
        assert_close_f64(h_full.total_coverage_f64(), 1.0, 0.02, "h impulse");

        let v_full = v_prefilter_full(&h_full, 4);
        assert_eq!(v_full.h, 13);
        assert_close_f64(v_full.total_coverage_f64(), 1.0, 0.05, "hv impulse");
    }

    #[test]
    fn test_oversampled_rasterize_and_downsample() {
        let outline = RasterOutline::circle(8.3, 7.7, 5.1, 48);
        let expected_area = std::f64::consts::PI * 5.1 * 5.1;

        for &(h_ov, v_ov) in &[(1, 1), (2, 2), (4, 2), (4, 4)] {
            let cfg = RasterConfig {
                h_oversample: h_ov,
                v_oversample: v_ov,
                apply_prefilter: false,
                ..RasterConfig::default()
            };
            let bmp = rasterize_outline(&outline, 16, 16, &cfg);
            assert_eq!(bmp.w, 16);
            assert_eq!(bmp.h, 16);
            assert_close_f64(
                bmp.total_coverage_f64(),
                expected_area,
                0.75,
                &format!("oversample {h_ov}x{v_ov}"),
            );
        }

        // Compare 4x4 oversampled circle against 1x1 analytic coverage.
        let a = rasterize_outline(&outline, 16, 16, &RasterConfig::default());
        let b = rasterize_outline(
            &outline,
            16,
            16,
            &RasterConfig {
                h_oversample: 4,
                v_oversample: 4,
                ..RasterConfig::default()
            },
        );
        let diff = compare_bitmaps(&a, &b);
        assert!(diff.mean_abs_diff < 1.5, "mean diff={}", diff.mean_abs_diff);
    }

    #[test]
    fn test_sdf_rect_distances_sign_and_symmetry() {
        let rect = RasterOutline::rect(6.0, 6.0, 14.0, 14.0);
        let cfg = SdfConfig {
            onedge_value: 128,
            pixel_dist_scale: 16.0,
            ..SdfConfig::default()
        };
        let sdf = rasterize_sdf(&rect, 20, 20, &cfg);

        // Center (9.5, 9.5) is 3.5 px inside -> 128 + 3.5 * 16 = 184.
        assert_eq!(sdf.get(9, 9), 184);
        // Just inside edge (6.5, 9.5) is 0.5 px inside -> 128 + 8 = 136.
        assert_eq!(sdf.get(6, 9), 136);
        // Just outside edge (5.5, 9.5) is 0.5 px outside -> 128 - 8 = 120.
        assert_eq!(sdf.get(5, 9), 120);
        // 3.5 px outside (2.5, 9.5) -> 128 - 56 = 72.
        assert_eq!(sdf.get(2, 9), 72);

        // Exact 4-way mirror symmetry.
        assert_eq!(compare_bitmaps(&sdf, &sdf.flip_x()).max_abs_diff, 0);
        assert_eq!(compare_bitmaps(&sdf, &sdf.flip_y()).max_abs_diff, 0);
    }

    #[test]
    fn test_sdf_circle_auto_hole_and_invert() {
        let ring = RasterOutline::ring(10.0, 10.0, 7.0, 3.0, 64);
        let cfg = SdfConfig {
            padding: 3,
            onedge_value: 128,
            pixel_dist_scale: 20.0,
            ..SdfConfig::default()
        };
        let (sdf, x_off, y_off) = rasterize_sdf_auto(&ring, &cfg);
        assert_eq!(x_off, 0);
        assert_eq!(y_off, 0);
        assert_eq!(sdf.w, 20);
        assert_eq!(sdf.h, 20);

        // Center lies inside the hole -> outside the ring (< onedge_value).
        assert!(sdf.get(10, 10) < 128);
        // Ring body at radius ~5.0 -> inside (> onedge_value).
        assert!(sdf.get(15, 10) > 128);
        // Outer corner -> clamped to 0.
        assert_eq!(sdf.get(0, 0), 0);

        // Invert flips signed distance polarity around onedge_value.
        let inv_cfg = SdfConfig {
            invert: true,
            ..cfg
        };
        let inv = rasterize_sdf(&ring, 20, 20, &inv_cfg);
        assert!(inv.get(10, 10) > 128);
        assert!(inv.get(15, 10) < 128);
    }

    #[test]
    fn test_solve_cubic_real_roots_and_quad_sdf() {
        // (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6 = 0
        let (roots, n) = solve_cubic_real_roots(-6.0, 11.0, -6.0);
        assert_eq!(n, 3);
        let mut sorted = roots[..3].to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        assert!((sorted[0] - 1.0).abs() < 1e-4);
        assert!((sorted[1] - 2.0).abs() < 1e-4);
        assert!((sorted[2] - 3.0).abs() < 1e-4);

        // Single real root: x^3 - 1 = 0 -> x = 1.
        let (r1, n1) = solve_cubic_real_roots(0.0, 0.0, -1.0);
        assert_eq!(n1, 1);
        assert!((r1[0] - 1.0).abs() < 1e-4);

        // Depressed-cubic edge case p == 0, q != 0: (x - 1)^3 + 8 = x^3 - 3x^2 + 3x + 7 = 0 -> x = -1.
        let (r2, n2) = solve_cubic_real_roots(-3.0, 3.0, 7.0);
        assert_eq!(n2, 1);
        assert!((r2[0] - (-1.0)).abs() < 1e-4);

        // Compare quadratic Bézier SDF against densely flattened polyline SDF.
        let contour = vec![
            QuadCurve::new(
                RasterPoint::new(4.0, 10.0),
                RasterPoint::new(4.0, 4.0),
                RasterPoint::new(10.0, 4.0),
            ),
            QuadCurve::new(
                RasterPoint::new(10.0, 4.0),
                RasterPoint::new(16.0, 4.0),
                RasterPoint::new(16.0, 10.0),
            ),
            QuadCurve::new(
                RasterPoint::new(16.0, 10.0),
                RasterPoint::new(16.0, 16.0),
                RasterPoint::new(10.0, 16.0),
            ),
            QuadCurve::new(
                RasterPoint::new(10.0, 16.0),
                RasterPoint::new(4.0, 16.0),
                RasterPoint::new(4.0, 10.0),
            ),
        ];
        let cfg = SdfConfig {
            onedge_value: 128,
            pixel_dist_scale: 24.0,
            ..SdfConfig::default()
        };
        let sdf_q = rasterize_sdf_quads(&[contour.clone()], 20, 20, 16, &cfg);

        let mut poly = Vec::new();
        for c in &contour {
            c.flatten_into(32, &mut poly);
        }
        let mut outline = RasterOutline::new();
        outline.push_contour(poly);
        let sdf_p = rasterize_sdf(&outline, 20, 20, &cfg);
        let diff = compare_bitmaps(&sdf_q, &sdf_p);
        assert!(diff.max_abs_diff <= 2, "max diff={}", diff.max_abs_diff);
    }

    #[test]
    fn test_sdf_empty_bilinear_and_reconstruct() {
        let empty = RasterOutline::new();
        let (sdf_e, _, _) = rasterize_sdf_auto(&empty, &SdfConfig::default());
        assert!(sdf_e.is_empty());

        let circle = RasterOutline::circle(10.0, 10.0, 6.0, 64);
        let sdf = rasterize_sdf(
            &circle,
            20,
            20,
            &SdfConfig {
                onedge_value: 128,
                pixel_dist_scale: 32.0,
                ..SdfConfig::default()
            },
        );
        // Bilinear sample on the boundary (x = 15.5, y = 9.5 in pixel-center coords).
        let boundary = sdf.sample_bilinear(15.5, 9.5);
        assert!((boundary - 128.0).abs() <= 4.0, "boundary={boundary}");

        let recon = reconstruct_alpha_from_sdf(&sdf, 128, 32.0);
        let exact = rasterize_outline(&circle, 20, 20, &RasterConfig::default());
        let diff = compare_bitmaps(&recon, &exact);
        assert!(diff.mean_abs_diff < 2.0, "mean diff={}", diff.mean_abs_diff);
    }

    #[test]
    fn test_scratch_reuse_determinism() {
        let shapes = [
            RasterOutline::rect(1.2, 2.3, 9.8, 11.4),
            RasterOutline::circle(8.0, 8.0, 5.5, 32),
            RasterOutline::ring(8.0, 8.0, 6.5, 3.0, 32),
        ];
        let mut scratch = RasterScratch::new();
        for shape in &shapes {
            let mut edges = shape.to_edges(1.0, 1.0, 0.0, 0.0, false);
            sort_raster_edges(&mut edges);
            let mut reused = RasterBitmap::new(16, 16);
            rasterize_sorted_edges_with_scratch(
                &mut reused,
                &edges,
                0,
                0,
                WindingRule::NonZero,
                &mut scratch,
            );
            let mut fresh = RasterBitmap::new(16, 16);
            rasterize_sorted_edges(&mut fresh, &edges, 0, 0);
            assert_eq!(compare_bitmaps(&reused, &fresh).max_abs_diff, 0);
        }
    }

    #[test]
    fn test_translation_shift_and_offset_invariance() {
        let base = RasterOutline::triangle(
            RasterPoint::new(1.5, 1.5),
            RasterPoint::new(7.5, 2.5),
            RasterPoint::new(3.5, 8.5),
        );
        let shifted_outline = base.translated(2.3, 1.7);
        let a = rasterize_outline(&shifted_outline, 14, 14, &RasterConfig::default());
        let b = rasterize_outline(
            &base,
            14,
            14,
            &RasterConfig {
                shift_x: 2.3,
                shift_y: 1.7,
                ..RasterConfig::default()
            },
        );
        assert_eq!(compare_bitmaps(&a, &b).max_abs_diff, 0);

        // Integer (x_off, y_off) shifts the viewport window identically.
        let win_a = rasterize_outline(&base, 8, 8, &RasterConfig::default());
        let win_b = rasterize_outline(
            &base.translated(3.0, 4.0),
            8,
            8,
            &RasterConfig {
                x_off: 3,
                y_off: 4,
                ..RasterConfig::default()
            },
        );
        assert_eq!(compare_bitmaps(&win_a, &win_b).max_abs_diff, 0);
    }

    #[test]
    fn test_winding_rule_helpers() {
        assert_eq!(WindingRule::NonZero.coverage_from_winding(0.0), 0.0);
        assert_eq!(WindingRule::NonZero.coverage_from_winding(-1.5), 1.0);
        assert_eq!(WindingRule::NonZero.coverage_from_winding(f32::NAN), 0.0);
        assert_eq!(WindingRule::EvenOdd.coverage_from_winding(2.0), 0.0);
        assert!((WindingRule::EvenOdd.coverage_from_winding(1.25) - 0.75).abs() < 1e-6);
        assert!(WindingRule::NonZero.is_inside(2));
        assert!(!WindingRule::EvenOdd.is_inside(2));
        assert!(WindingRule::EvenOdd.is_inside(-3));
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Index, IndexMut, Mul, MulAssign, Neg, Not, Sub, SubAssign,
};

// ---------------------------------------------------------------------------
// Vec2 (ImVec2)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    #[inline]
    pub fn length_sqr(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.length_sqr().sqrt()
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    #[inline]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self {
            x: self.x.max(min.x).min(max.x),
            y: self.y.max(min.y).min(max.y),
        }
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
        }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self {
            x: self.x.max(other.x),
            y: self.y.max(other.y),
        }
    }

    #[inline]
    pub fn floor(self) -> Self {
        Self {
            x: self.x.floor(),
            y: self.y.floor(),
        }
    }

    #[inline]
    pub fn round(self) -> Self {
        Self {
            x: self.x.round(),
            y: self.y.round(),
        }
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self {
            x: self.x.abs(),
            y: self.y.abs(),
        }
    }

    #[inline]
    pub fn normalized_or_zero(self) -> Self {
        let len_sq = self.length_sqr();
        if len_sq > 0.0 {
            let inv = len_sq.sqrt().recip();
            Self {
                x: self.x * inv,
                y: self.y * inv,
            }
        } else {
            Self::ZERO
        }
    }
}

impl From<[f32; 2]> for Vec2 {
    #[inline]
    fn from(v: [f32; 2]) -> Self {
        Self { x: v[0], y: v[1] }
    }
}

impl From<Vec2> for [f32; 2] {
    #[inline]
    fn from(v: Vec2) -> Self {
        [v.x, v.y]
    }
}

impl From<(f32, f32)> for Vec2 {
    #[inline]
    fn from((x, y): (f32, f32)) -> Self {
        Self { x, y }
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
        }
    }
}

impl Mul<Vec2> for f32 {
    type Output = Vec2;
    #[inline]
    fn mul(self, rhs: Vec2) -> Vec2 {
        Vec2 {
            x: self * rhs.x,
            y: self * rhs.y,
        }
    }
}

impl Mul<Vec2> for Vec2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.x * rhs.x,
            y: self.y * rhs.y,
        }
    }
}

impl MulAssign<f32> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, rhs: f32) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl MulAssign<Vec2> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        self.x *= rhs.x;
        self.y *= rhs.y;
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self {
            x: self.x / rhs,
            y: self.y / rhs,
        }
    }
}

impl Div<Vec2> for Vec2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            x: self.x / rhs.x,
            y: self.y / rhs.y,
        }
    }
}

impl DivAssign<f32> for Vec2 {
    #[inline]
    fn div_assign(&mut self, rhs: f32) {
        self.x /= rhs;
        self.y /= rhs;
    }
}

impl DivAssign<Vec2> for Vec2 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        self.x /= rhs.x;
        self.y /= rhs.y;
    }
}

impl Neg for Vec2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }
}

impl Index<usize> for Vec2 {
    type Output = f32;
    #[inline]
    fn index(&self, idx: usize) -> &f32 {
        match idx {
            0 => &self.x,
            1 => &self.y,
            _ => panic!("Vec2 index out of bounds: {idx}"),
        }
    }
}

impl IndexMut<usize> for Vec2 {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut f32 {
        match idx {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => panic!("Vec2 index out of bounds: {idx}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Vec4 (ImVec4)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };
    pub const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
        w: 1.0,
    };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[inline]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self {
            x: self.x.max(min.x).min(max.x),
            y: self.y.max(min.y).min(max.y),
            z: self.z.max(min.z).min(max.z),
            w: self.w.max(min.w).min(max.w),
        }
    }

    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self {
            x: self.x.min(other.x),
            y: self.y.min(other.y),
            z: self.z.min(other.z),
            w: self.w.min(other.w),
        }
    }

    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self {
            x: self.x.max(other.x),
            y: self.y.max(other.y),
            z: self.z.max(other.z),
            w: self.w.max(other.w),
        }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w
    }
}

impl From<[f32; 4]> for Vec4 {
    #[inline]
    fn from(v: [f32; 4]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
            w: v[3],
        }
    }
}

impl From<Vec4> for [f32; 4] {
    #[inline]
    fn from(v: Vec4) -> Self {
        [v.x, v.y, v.z, v.w]
    }
}

impl Add for Vec4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
            w: self.w + rhs.w,
        }
    }
}

impl Sub for Vec4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
            w: self.w - rhs.w,
        }
    }
}

impl Mul<f32> for Vec4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
            w: self.w * rhs,
        }
    }
}

impl Div<f32> for Vec4 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self {
            x: self.x / rhs,
            y: self.y / rhs,
            z: self.z / rhs,
            w: self.w / rhs,
        }
    }
}

impl Index<usize> for Vec4 {
    type Output = f32;
    #[inline]
    fn index(&self, idx: usize) -> &f32 {
        match idx {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            3 => &self.w,
            _ => panic!("Vec4 index out of bounds: {idx}"),
        }
    }
}

impl IndexMut<usize> for Vec4 {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut f32 {
        match idx {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            3 => &mut self.w,
            _ => panic!("Vec4 index out of bounds: {idx}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Rect (ImRect)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Rect {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect {
    pub const ZERO: Self = Self {
        min: Vec2::ZERO,
        max: Vec2::ZERO,
    };

    /// Matches Dear ImGui's default `ClipRectFullscreen` range.
    pub const FULLSCREEN: Self = Self::from_coords(-8192.0, -8192.0, 8192.0, 8192.0);

    /// Unbounded clip rect sentinel (`[-f32::MAX, +f32::MAX]`).
    pub const INFINITE: Self = Self::from_coords(-f32::MAX, -f32::MAX, f32::MAX, f32::MAX);

    #[inline]
    pub const fn new(min: Vec2, max: Vec2) -> Self {
        Self { min, max }
    }

    #[inline]
    pub const fn from_coords(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            min: Vec2::new(x1, y1),
            max: Vec2::new(x2, y2),
        }
    }

    #[inline]
    pub const fn from_vec4(v: Vec4) -> Self {
        Self {
            min: Vec2::new(v.x, v.y),
            max: Vec2::new(v.z, v.w),
        }
    }

    #[inline]
    pub fn from_pos_size(pos: Vec2, size: Vec2) -> Self {
        Self {
            min: pos,
            max: pos + size,
        }
    }

    #[inline]
    pub const fn to_vec4(self) -> Vec4 {
        Vec4::new(self.min.x, self.min.y, self.max.x, self.max.y)
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.min.x, self.min.y, self.max.x, self.max.y]
    }

    #[inline]
    pub fn width(self) -> f32 {
        self.max.x - self.min.x
    }

    #[inline]
    pub fn height(self) -> f32 {
        self.max.y - self.min.y
    }

    #[inline]
    pub fn size(self) -> Vec2 {
        Vec2::new(self.max.x - self.min.x, self.max.y - self.min.y)
    }

    #[inline]
    pub fn center(self) -> Vec2 {
        Vec2::new(
            (self.min.x + self.max.x) * 0.5,
            (self.min.y + self.max.y) * 0.5,
        )
    }

    #[inline]
    pub const fn tl(self) -> Vec2 {
        self.min
    }

    #[inline]
    pub const fn tr(self) -> Vec2 {
        Vec2::new(self.max.x, self.min.y)
    }

    #[inline]
    pub const fn bl(self) -> Vec2 {
        Vec2::new(self.min.x, self.max.y)
    }

    #[inline]
    pub const fn br(self) -> Vec2 {
        self.max
    }

    #[inline]
    pub fn area(self) -> f32 {
        (self.max.x - self.min.x) * (self.max.y - self.min.y)
    }

    #[inline]
    pub fn is_inverted(self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.min.x >= self.max.x || self.min.y >= self.max.y
    }

    /// Half-open point containment matching `ImRect::Contains(const ImVec2&)`.
    #[inline]
    pub fn contains(self, p: Vec2) -> bool {
        p.x >= self.min.x && p.y >= self.min.y && p.x < self.max.x && p.y < self.max.y
    }

    #[inline]
    pub fn contains_rect(self, r: Self) -> bool {
        r.min.x >= self.min.x
            && r.min.y >= self.min.y
            && r.max.x <= self.max.x
            && r.max.y <= self.max.y
    }

    #[inline]
    pub fn contains_with_pad(self, p: Vec2, pad: Vec2) -> bool {
        p.x >= self.min.x - pad.x
            && p.y >= self.min.y - pad.y
            && p.x < self.max.x + pad.x
            && p.y < self.max.y + pad.y
    }

    /// Strict overlap test matching `ImRect::Overlaps(const ImRect&)`.
    #[inline]
    pub fn overlaps(self, r: Self) -> bool {
        r.min.y < self.max.y && r.max.y > self.min.y && r.min.x < self.max.x && r.max.x > self.min.x
    }

    #[inline]
    pub fn expand(self, amount: f32) -> Self {
        Self {
            min: Vec2::new(self.min.x - amount, self.min.y - amount),
            max: Vec2::new(self.max.x + amount, self.max.y + amount),
        }
    }

    #[inline]
    pub fn expand_xy(self, amount: Vec2) -> Self {
        Self {
            min: Vec2::new(self.min.x - amount.x, self.min.y - amount.y),
            max: Vec2::new(self.max.x + amount.x, self.max.y + amount.y),
        }
    }

    #[inline]
    pub fn translate(self, d: Vec2) -> Self {
        Self {
            min: self.min + d,
            max: self.max + d,
        }
    }

    #[inline]
    pub fn floor(self) -> Self {
        Self {
            min: self.min.floor(),
            max: self.max.floor(),
        }
    }

    /// Clips `self` against `r`, matching `ImRect::ClipWith(const ImRect&)`.
    /// May produce an inverted rectangle if `self` and `r` do not overlap.
    #[inline]
    pub fn clip_with(self, r: Self) -> Self {
        Self {
            min: self.min.max(r.min),
            max: self.max.min(r.max),
        }
    }

    /// Full clip matching `ImRect::ClipWithFull(const ImRect&)`.
    /// Both `min` and `max` are clamped inside `r`.
    #[inline]
    pub fn clip_with_full(self, r: Self) -> Self {
        Self {
            min: self.min.clamp(r.min, r.max),
            max: self.max.clamp(r.min, r.max),
        }
    }

    #[inline]
    pub fn add_point(&mut self, p: Vec2) {
        if self.min.x > p.x {
            self.min.x = p.x;
        }
        if self.min.y > p.y {
            self.min.y = p.y;
        }
        if self.max.x < p.x {
            self.max.x = p.x;
        }
        if self.max.y < p.y {
            self.max.y = p.y;
        }
    }

    #[inline]
    pub fn add_rect(&mut self, r: Self) {
        if self.min.x > r.min.x {
            self.min.x = r.min.x;
        }
        if self.min.y > r.min.y {
            self.min.y = r.min.y;
        }
        if self.max.x < r.max.x {
            self.max.x = r.max.x;
        }
        if self.max.y < r.max.y {
            self.max.y = r.max.y;
        }
    }
}

// ---------------------------------------------------------------------------
// Color / IM_COL32 (RGBA8 packed little-endian: R in bits 0..8, A in 24..32)
// ---------------------------------------------------------------------------

pub const IM_COL32_R_SHIFT: u32 = 0;
pub const IM_COL32_G_SHIFT: u32 = 8;
pub const IM_COL32_B_SHIFT: u32 = 16;
pub const IM_COL32_A_SHIFT: u32 = 24;
pub const IM_COL32_A_MASK: u32 = 0xFF00_0000;

pub const IM_COL32_WHITE: u32 = im_col32(255, 255, 255, 255);
pub const IM_COL32_BLACK: u32 = im_col32(0, 0, 0, 255);
pub const IM_COL32_BLACK_TRANS: u32 = im_col32(0, 0, 0, 0);

#[inline]
pub const fn im_col32(r: u8, g: u8, b: u8, a: u8) -> u32 {
    ((a as u32) << IM_COL32_A_SHIFT)
        | ((b as u32) << IM_COL32_B_SHIFT)
        | ((g as u32) << IM_COL32_G_SHIFT)
        | ((r as u32) << IM_COL32_R_SHIFT)
}

#[inline]
pub const fn im_col32_r(col: u32) -> u8 {
    ((col >> IM_COL32_R_SHIFT) & 0xFF) as u8
}

#[inline]
pub const fn im_col32_g(col: u32) -> u8 {
    ((col >> IM_COL32_G_SHIFT) & 0xFF) as u8
}

#[inline]
pub const fn im_col32_b(col: u32) -> u8 {
    ((col >> IM_COL32_B_SHIFT) & 0xFF) as u8
}

#[inline]
pub const fn im_col32_a(col: u32) -> u8 {
    ((col >> IM_COL32_A_SHIFT) & 0xFF) as u8
}

#[inline]
fn saturate(f: f32) -> f32 {
    f.clamp(0.0, 1.0)
}

#[inline]
fn f32_to_u8_sat(f: f32) -> u8 {
    (saturate(f) * 255.0 + 0.5) as u8
}

/// Packed RGBA8 color matching Dear ImGui's `ImU32` / `IM_COL32` byte layout.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Color(pub u32);

impl Color {
    pub const WHITE: Self = Self(IM_COL32_WHITE);
    pub const BLACK: Self = Self(IM_COL32_BLACK);
    pub const BLACK_TRANS: Self = Self(IM_COL32_BLACK_TRANS);
    pub const TRANSPARENT: Self = Self(IM_COL32_BLACK_TRANS);
    pub const RED: Self = Self(im_col32(255, 0, 0, 255));
    pub const GREEN: Self = Self(im_col32(0, 255, 0, 255));
    pub const BLUE: Self = Self(im_col32(0, 0, 255, 255));

    #[inline]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(im_col32(r, g, b, a))
    }

    #[inline]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self(im_col32(r, g, b, 255))
    }

    #[inline]
    pub const fn from_u32(packed: u32) -> Self {
        Self(packed)
    }

    #[inline]
    pub const fn to_u32(self) -> u32 {
        self.0
    }

    /// Matches `ImGui::ColorConvertFloat4ToU32`.
    #[inline]
    pub fn from_vec4(v: Vec4) -> Self {
        Self(im_col32(
            f32_to_u8_sat(v.x),
            f32_to_u8_sat(v.y),
            f32_to_u8_sat(v.z),
            f32_to_u8_sat(v.w),
        ))
    }

    /// Matches `ImGui::ColorConvertU32ToFloat4`.
    #[inline]
    pub fn to_vec4(self) -> Vec4 {
        const S: f32 = 1.0 / 255.0;
        Vec4::new(
            self.r() as f32 * S,
            self.g() as f32 * S,
            self.b() as f32 * S,
            self.a() as f32 * S,
        )
    }

    #[inline]
    pub const fn r(self) -> u8 {
        im_col32_r(self.0)
    }

    #[inline]
    pub const fn g(self) -> u8 {
        im_col32_g(self.0)
    }

    #[inline]
    pub const fn b(self) -> u8 {
        im_col32_b(self.0)
    }

    #[inline]
    pub const fn a(self) -> u8 {
        im_col32_a(self.0)
    }

    #[inline]
    pub const fn with_alpha(self, a: u8) -> Self {
        Self((self.0 & !IM_COL32_A_MASK) | ((a as u32) << IM_COL32_A_SHIFT))
    }

    #[inline]
    pub fn with_alpha_f32(self, a: f32) -> Self {
        self.with_alpha(f32_to_u8_sat(a))
    }
}

impl From<u32> for Color {
    #[inline]
    fn from(v: u32) -> Self {
        Self(v)
    }
}

impl From<Color> for u32 {
    #[inline]
    fn from(c: Color) -> Self {
        c.0
    }
}

impl From<Vec4> for Color {
    #[inline]
    fn from(v: Vec4) -> Self {
        Self::from_vec4(v)
    }
}

impl From<Color> for Vec4 {
    #[inline]
    fn from(c: Color) -> Self {
        c.to_vec4()
    }
}

// ---------------------------------------------------------------------------
// Id, CRC32 hashing (ImHashData / ImHashStr), and FindRenderedTextEnd
// ---------------------------------------------------------------------------

#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(pub u32);

impl Id {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Standard IEEE CRC32 lookup table (polynomial `0xEDB88320`), matching Dear ImGui.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Hashes arbitrary bytes with CRC32, matching Dear ImGui's `ImHashData`.
#[inline]
pub fn hash_data(data: &[u8], seed: u32) -> Id {
    let mut crc = !seed;
    let mut i = 0;
    while i < data.len() {
        let b = data[i];
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize];
        i += 1;
    }
    Id(!crc)
}

/// Hashes a UTF-8 or raw byte label with Dear ImGui's `ImHashStr` rules.
///
/// Whenever `###` is encountered, the running CRC is reset to `!seed` before
/// hashing the `###` sequence and everything after it, so `"Visible###ID"`
/// and `"###ID"` produce the same [`Id`] for a given `seed`.
#[inline]
pub fn hash_str(bytes: &[u8], seed: u32) -> Id {
    let mut crc = !seed;
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        let c = bytes[i];
        if c == b'#' && i + 2 < len && bytes[i + 1] == b'#' && bytes[i + 2] == b'#' {
            crc = !seed;
        }
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ c as u32) & 0xFF) as usize];
        i += 1;
    }
    Id(!crc)
}

/// Returns the visible prefix of `text` up to the first `##` (which also stops
/// at `###`), matching Dear ImGui's `FindRenderedTextEnd`. Zero allocations.
#[inline]
pub fn find_rendered_text_end(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'#' && bytes[i + 1] == b'#' {
            return &text[..i];
        }
        i += 1;
    }
    text
}

// ---------------------------------------------------------------------------
// WindowIdx
// ---------------------------------------------------------------------------

#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowIdx(pub usize);

impl WindowIdx {
    pub const INVALID: Self = Self(usize::MAX);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != usize::MAX
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl Default for WindowIdx {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

// ---------------------------------------------------------------------------
// Bitflags helper macro (pure Rust, zero dependencies)
// ---------------------------------------------------------------------------

#[macro_export]
macro_rules! define_flags {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident($repr:ty) {
            $(
                $(#[$cmeta:meta])*
                const $const_name:ident = $const_val:expr;
            )*
        }
    ) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
        $vis struct $name(pub $repr);

        impl $name {
            $(
                $(#[$cmeta])*
                pub const $const_name: Self = Self($const_val);
            )*

            #[inline]
            pub const fn bits(self) -> $repr {
                self.0
            }

            #[inline]
            pub const fn from_bits_retain(bits: $repr) -> Self {
                Self(bits)
            }

            #[inline]
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            #[inline]
            pub const fn contains(self, other: Self) -> bool {
                (self.0 & other.0) == other.0
            }

            #[inline]
            pub const fn intersects(self, other: Self) -> bool {
                (self.0 & other.0) != 0
            }

            #[inline]
            pub fn insert(&mut self, other: Self) {
                self.0 |= other.0;
            }

            #[inline]
            pub fn remove(&mut self, other: Self) {
                self.0 &= !other.0;
            }

            #[inline]
            pub fn set(&mut self, other: Self, value: bool) {
                if value {
                    self.insert(other);
                } else {
                    self.remove(other);
                }
            }
        }

        impl core::ops::BitOr for $name {
            type Output = Self;
            #[inline]
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }

        impl core::ops::BitOrAssign for $name {
            #[inline]
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }

        impl core::ops::BitAnd for $name {
            type Output = Self;
            #[inline]
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }

        impl core::ops::BitAndAssign for $name {
            #[inline]
            fn bitand_assign(&mut self, rhs: Self) {
                self.0 &= rhs.0;
            }
        }

        impl core::ops::BitXor for $name {
            type Output = Self;
            #[inline]
            fn bitxor(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }

        impl core::ops::BitXorAssign for $name {
            #[inline]
            fn bitxor_assign(&mut self, rhs: Self) {
                self.0 ^= rhs.0;
            }
        }

        impl core::ops::Not for $name {
            type Output = Self;
            #[inline]
            fn not(self) -> Self {
                Self(!self.0)
            }
        }
    };
}

// ---------------------------------------------------------------------------
// WindowFlags (ImGuiWindowFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Window flags matching Dear ImGui's `ImGuiWindowFlags_`.
    pub struct WindowFlags(u32) {
        const NONE = 0;
        const NO_TITLE_BAR = 1 << 0;
        const NO_RESIZE = 1 << 1;
        const NO_MOVE = 1 << 2;
        const NO_SCROLLBAR = 1 << 3;
        const NO_SCROLL_WITH_MOUSE = 1 << 4;
        const NO_COLLAPSE = 1 << 5;
        const ALWAYS_AUTO_RESIZE = 1 << 6;
        const NO_BACKGROUND = 1 << 7;
        const NO_SAVED_SETTINGS = 1 << 8;
        const NO_MOUSE_INPUTS = 1 << 9;
        const MENU_BAR = 1 << 10;
        const HORIZONTAL_SCROLLBAR = 1 << 11;
        const NO_FOCUS_ON_APPEARING = 1 << 12;
        const NO_BRING_TO_FRONT_ON_FOCUS = 1 << 13;
        const ALWAYS_VERTICAL_SCROLLBAR = 1 << 14;
        const ALWAYS_HORIZONTAL_SCROLLBAR = 1 << 15;
        const NO_NAV_INPUTS = 1 << 16;
        const NO_NAV_FOCUS = 1 << 17;
        const UNSAVED_DOCUMENT = 1 << 18;
        const NO_NAV = Self::NO_NAV_INPUTS.0 | Self::NO_NAV_FOCUS.0;
        const NO_DECORATION = Self::NO_TITLE_BAR.0
            | Self::NO_RESIZE.0
            | Self::NO_SCROLLBAR.0
            | Self::NO_COLLAPSE.0;
        const NO_INPUTS = Self::NO_MOUSE_INPUTS.0
            | Self::NO_NAV_INPUTS.0
            | Self::NO_NAV_FOCUS.0;

        // Internal flags
        const CHILD_WINDOW = 1 << 24;
        const TOOLTIP = 1 << 25;
        const POPUP = 1 << 26;
        const MODAL = 1 << 27;
        const CHILD_MENU = 1 << 28;
    }
}

// ---------------------------------------------------------------------------
// DrawFlags (ImDrawFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Drawing primitive flags matching Dear ImGui's `ImDrawFlags_`.
    pub struct DrawFlags(u32) {
        const NONE = 0;
        const CLOSED = 1 << 0;
        const ROUND_CORNERS_TOP_LEFT = 1 << 4;
        const ROUND_CORNERS_TOP_RIGHT = 1 << 5;
        const ROUND_CORNERS_BOTTOM_LEFT = 1 << 6;
        const ROUND_CORNERS_BOTTOM_RIGHT = 1 << 7;
        const ROUND_CORNERS_NONE = 1 << 8;
        const ROUND_CORNERS_TOP = Self::ROUND_CORNERS_TOP_LEFT.0 | Self::ROUND_CORNERS_TOP_RIGHT.0;
        const ROUND_CORNERS_BOTTOM = Self::ROUND_CORNERS_BOTTOM_LEFT.0 | Self::ROUND_CORNERS_BOTTOM_RIGHT.0;
        const ROUND_CORNERS_LEFT = Self::ROUND_CORNERS_BOTTOM_LEFT.0 | Self::ROUND_CORNERS_TOP_LEFT.0;
        const ROUND_CORNERS_RIGHT = Self::ROUND_CORNERS_BOTTOM_RIGHT.0 | Self::ROUND_CORNERS_TOP_RIGHT.0;
        const ROUND_CORNERS_ALL = Self::ROUND_CORNERS_TOP_LEFT.0
            | Self::ROUND_CORNERS_TOP_RIGHT.0
            | Self::ROUND_CORNERS_BOTTOM_LEFT.0
            | Self::ROUND_CORNERS_BOTTOM_RIGHT.0;
        const ROUND_CORNERS_DEFAULT = Self::ROUND_CORNERS_ALL.0;
        const ROUND_CORNERS_MASK = Self::ROUND_CORNERS_ALL.0 | Self::ROUND_CORNERS_NONE.0;
    }
}

// ---------------------------------------------------------------------------
// ItemFlags (ImGuiItemFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Per-item behavior flags matching Dear ImGui's `ImGuiItemFlags_`.
    pub struct ItemFlags(u32) {
        const NONE = 0;
        const NO_TAB_STOP = 1 << 0;
        const NO_NAV = 1 << 1;
        const NO_NAV_DEFAULT_FOCUS = 1 << 2;
        const BUTTON_REPEAT = 1 << 3;
        const AUTO_CLOSE_POPUPS = 1 << 4;
        const ALLOW_DUPLICATE_ID = 1 << 5;
    }
}

// ---------------------------------------------------------------------------
// ButtonFlags (ImGuiButtonFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Button behavior flags matching Dear ImGui's `ImGuiButtonFlags_`.
    pub struct ButtonFlags(u32) {
        const NONE = 0;
        const MOUSE_BUTTON_LEFT = 1 << 0;
        const MOUSE_BUTTON_RIGHT = 1 << 1;
        const MOUSE_BUTTON_MIDDLE = 1 << 2;
        const MOUSE_BUTTON_MASK = Self::MOUSE_BUTTON_LEFT.0
            | Self::MOUSE_BUTTON_RIGHT.0
            | Self::MOUSE_BUTTON_MIDDLE.0;
        const ENABLE_NAV = 1 << 3;

        // Private / internal button behavior flags (ImGuiButtonFlagsPrivate_)
        const PRESSED_ON_CLICK = 1 << 4;
        const PRESSED_ON_CLICK_RELEASE = 1 << 5;
        const PRESSED_ON_CLICK_RELEASE_ANYWHERE = 1 << 6;
        const PRESSED_ON_RELEASE = 1 << 7;
        const PRESSED_ON_DOUBLE_CLICK = 1 << 8;
        const PRESSED_ON_DRAG_DROP_HOLD = 1 << 9;
        const FLATTEN_CHILDREN = 1 << 11;
        const ALLOW_OVERLAP = 1 << 12;
        const NO_KEY_MODS_ALLOWED = 1 << 14;
        const NO_HOLDING_ACTIVE_ID = 1 << 15;
        const NO_NAV_FOCUS = 1 << 16;
        const NO_HOVERED_ON_FOCUS = 1 << 17;
        const NO_SET_KEY_OWNER = 1 << 18;
        const NO_TEST_KEY_OWNER = 1 << 19;
        const NO_FOCUS = 1 << 20;
    }
}

// ---------------------------------------------------------------------------
// Col (ImGuiCol_)
// ---------------------------------------------------------------------------

/// Style color slots matching Dear ImGui's `ImGuiCol_`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Col {
    Text = 0,
    TextDisabled,
    WindowBg,
    ChildBg,
    PopupBg,
    Border,
    BorderShadow,
    FrameBg,
    FrameBgHovered,
    FrameBgActive,
    TitleBg,
    TitleBgActive,
    TitleBgCollapsed,
    MenuBarBg,
    ScrollbarBg,
    ScrollbarGrab,
    ScrollbarGrabHovered,
    ScrollbarGrabActive,
    CheckMark,
    SliderGrab,
    SliderGrabActive,
    Button,
    ButtonHovered,
    ButtonActive,
    Header,
    HeaderHovered,
    HeaderActive,
    Separator,
    SeparatorHovered,
    SeparatorActive,
    ResizeGrip,
    ResizeGripHovered,
    ResizeGripActive,
    InputTextCursor,
    TabHovered,
    Tab,
    TabSelected,
    TabSelectedOverline,
    TabDimmed,
    TabDimmedSelected,
    TabDimmedSelectedOverline,
    PlotLines,
    PlotLinesHovered,
    PlotHistogram,
    PlotHistogramHovered,
    TableHeaderBg,
    TableBorderStrong,
    TableBorderLight,
    TableRowBg,
    TableRowBgAlt,
    TextLink,
    TextSelectedBg,
    TreeLines,
    DragDropTarget,
    NavCursor,
    NavWindowingHighlight,
    NavWindowingDimBg,
    ModalWindowDimBg,
}

impl Col {
    pub const COUNT: usize = Self::ModalWindowDimBg as usize + 1;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Text => "Text",
            Self::TextDisabled => "TextDisabled",
            Self::WindowBg => "WindowBg",
            Self::ChildBg => "ChildBg",
            Self::PopupBg => "PopupBg",
            Self::Border => "Border",
            Self::BorderShadow => "BorderShadow",
            Self::FrameBg => "FrameBg",
            Self::FrameBgHovered => "FrameBgHovered",
            Self::FrameBgActive => "FrameBgActive",
            Self::TitleBg => "TitleBg",
            Self::TitleBgActive => "TitleBgActive",
            Self::TitleBgCollapsed => "TitleBgCollapsed",
            Self::MenuBarBg => "MenuBarBg",
            Self::ScrollbarBg => "ScrollbarBg",
            Self::ScrollbarGrab => "ScrollbarGrab",
            Self::ScrollbarGrabHovered => "ScrollbarGrabHovered",
            Self::ScrollbarGrabActive => "ScrollbarGrabActive",
            Self::CheckMark => "CheckMark",
            Self::SliderGrab => "SliderGrab",
            Self::SliderGrabActive => "SliderGrabActive",
            Self::Button => "Button",
            Self::ButtonHovered => "ButtonHovered",
            Self::ButtonActive => "ButtonActive",
            Self::Header => "Header",
            Self::HeaderHovered => "HeaderHovered",
            Self::HeaderActive => "HeaderActive",
            Self::Separator => "Separator",
            Self::SeparatorHovered => "SeparatorHovered",
            Self::SeparatorActive => "SeparatorActive",
            Self::ResizeGrip => "ResizeGrip",
            Self::ResizeGripHovered => "ResizeGripHovered",
            Self::ResizeGripActive => "ResizeGripActive",
            Self::InputTextCursor => "InputTextCursor",
            Self::TabHovered => "TabHovered",
            Self::Tab => "Tab",
            Self::TabSelected => "TabSelected",
            Self::TabSelectedOverline => "TabSelectedOverline",
            Self::TabDimmed => "TabDimmed",
            Self::TabDimmedSelected => "TabDimmedSelected",
            Self::TabDimmedSelectedOverline => "TabDimmedSelectedOverline",
            Self::PlotLines => "PlotLines",
            Self::PlotLinesHovered => "PlotLinesHovered",
            Self::PlotHistogram => "PlotHistogram",
            Self::PlotHistogramHovered => "PlotHistogramHovered",
            Self::TableHeaderBg => "TableHeaderBg",
            Self::TableBorderStrong => "TableBorderStrong",
            Self::TableBorderLight => "TableBorderLight",
            Self::TableRowBg => "TableRowBg",
            Self::TableRowBgAlt => "TableRowBgAlt",
            Self::TextLink => "TextLink",
            Self::TextSelectedBg => "TextSelectedBg",
            Self::TreeLines => "TreeLines",
            Self::DragDropTarget => "DragDropTarget",
            Self::NavCursor => "NavCursor",
            Self::NavWindowingHighlight => "NavWindowingHighlight",
            Self::NavWindowingDimBg => "NavWindowingDimBg",
            Self::ModalWindowDimBg => "ModalWindowDimBg",
        }
    }

    /// Returns the default dark theme color table matching Dear ImGui's `StyleColorsDark`.
    pub fn default_dark_palette() -> [Vec4; Self::COUNT] {
        let mut c = [Vec4::ZERO; Self::COUNT];
        c[Self::Text.index()] = Vec4::new(1.00, 1.00, 1.00, 1.00);
        c[Self::TextDisabled.index()] = Vec4::new(0.50, 0.50, 0.50, 1.00);
        c[Self::WindowBg.index()] = Vec4::new(0.06, 0.06, 0.06, 0.94);
        c[Self::ChildBg.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::PopupBg.index()] = Vec4::new(0.08, 0.08, 0.08, 0.94);
        c[Self::Border.index()] = Vec4::new(0.43, 0.43, 0.50, 0.50);
        c[Self::BorderShadow.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::FrameBg.index()] = Vec4::new(0.16, 0.29, 0.48, 0.54);
        c[Self::FrameBgHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 0.40);
        c[Self::FrameBgActive.index()] = Vec4::new(0.26, 0.59, 0.98, 0.67);
        c[Self::TitleBg.index()] = Vec4::new(0.04, 0.04, 0.04, 1.00);
        c[Self::TitleBgActive.index()] = Vec4::new(0.16, 0.29, 0.48, 1.00);
        c[Self::TitleBgCollapsed.index()] = Vec4::new(0.00, 0.00, 0.00, 0.51);
        c[Self::MenuBarBg.index()] = Vec4::new(0.14, 0.14, 0.14, 1.00);
        c[Self::ScrollbarBg.index()] = Vec4::new(0.02, 0.02, 0.02, 0.53);
        c[Self::ScrollbarGrab.index()] = Vec4::new(0.31, 0.31, 0.31, 1.00);
        c[Self::ScrollbarGrabHovered.index()] = Vec4::new(0.41, 0.41, 0.41, 1.00);
        c[Self::ScrollbarGrabActive.index()] = Vec4::new(0.51, 0.51, 0.51, 1.00);
        c[Self::CheckMark.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::SliderGrab.index()] = Vec4::new(0.24, 0.52, 0.88, 1.00);
        c[Self::SliderGrabActive.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::Button.index()] = Vec4::new(0.26, 0.59, 0.98, 0.40);
        c[Self::ButtonHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::ButtonActive.index()] = Vec4::new(0.06, 0.53, 0.98, 1.00);
        c[Self::Header.index()] = Vec4::new(0.26, 0.59, 0.98, 0.31);
        c[Self::HeaderHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 0.80);
        c[Self::HeaderActive.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::Separator.index()] = c[Self::Border.index()];
        c[Self::SeparatorHovered.index()] = Vec4::new(0.10, 0.40, 0.75, 0.78);
        c[Self::SeparatorActive.index()] = Vec4::new(0.10, 0.40, 0.75, 1.00);
        c[Self::ResizeGrip.index()] = Vec4::new(0.26, 0.59, 0.98, 0.20);
        c[Self::ResizeGripHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 0.67);
        c[Self::ResizeGripActive.index()] = Vec4::new(0.26, 0.59, 0.98, 0.95);
        c[Self::InputTextCursor.index()] = c[Self::Text.index()];
        c[Self::TabHovered.index()] = c[Self::HeaderHovered.index()];
        c[Self::Tab.index()] = Vec4::new(0.18, 0.35, 0.58, 0.86);
        c[Self::TabSelected.index()] = Vec4::new(0.20, 0.41, 0.68, 1.00);
        c[Self::TabSelectedOverline.index()] = c[Self::HeaderActive.index()];
        c[Self::TabDimmed.index()] = Vec4::new(0.07, 0.10, 0.15, 0.97);
        c[Self::TabDimmedSelected.index()] = Vec4::new(0.14, 0.26, 0.42, 1.00);
        c[Self::TabDimmedSelectedOverline.index()] = Vec4::new(0.50, 0.50, 0.50, 0.00);
        c[Self::PlotLines.index()] = Vec4::new(0.61, 0.61, 0.61, 1.00);
        c[Self::PlotLinesHovered.index()] = Vec4::new(1.00, 0.43, 0.35, 1.00);
        c[Self::PlotHistogram.index()] = Vec4::new(0.90, 0.70, 0.00, 1.00);
        c[Self::PlotHistogramHovered.index()] = Vec4::new(1.00, 0.60, 0.00, 1.00);
        c[Self::TableHeaderBg.index()] = Vec4::new(0.19, 0.19, 0.20, 1.00);
        c[Self::TableBorderStrong.index()] = Vec4::new(0.31, 0.31, 0.35, 1.00);
        c[Self::TableBorderLight.index()] = Vec4::new(0.23, 0.23, 0.25, 1.00);
        c[Self::TableRowBg.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::TableRowBgAlt.index()] = Vec4::new(1.00, 1.00, 1.00, 0.06);
        c[Self::TextLink.index()] = c[Self::HeaderActive.index()];
        c[Self::TextSelectedBg.index()] = Vec4::new(0.26, 0.59, 0.98, 0.35);
        c[Self::TreeLines.index()] = c[Self::Border.index()];
        c[Self::DragDropTarget.index()] = Vec4::new(1.00, 1.00, 0.00, 0.90);
        c[Self::NavCursor.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::NavWindowingHighlight.index()] = Vec4::new(1.00, 1.00, 1.00, 0.70);
        c[Self::NavWindowingDimBg.index()] = Vec4::new(0.80, 0.80, 0.80, 0.20);
        c[Self::ModalWindowDimBg.index()] = Vec4::new(0.80, 0.80, 0.80, 0.35);
        c
    }

    /// Returns the light theme color table matching Dear ImGui's `StyleColorsLight`.
    pub fn default_light_palette() -> [Vec4; Self::COUNT] {
        let mut c = Self::default_dark_palette();
        c[Self::Text.index()] = Vec4::new(0.00, 0.00, 0.00, 1.00);
        c[Self::TextDisabled.index()] = Vec4::new(0.60, 0.60, 0.60, 1.00);
        c[Self::WindowBg.index()] = Vec4::new(0.94, 0.94, 0.94, 1.00);
        c[Self::ChildBg.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::PopupBg.index()] = Vec4::new(1.00, 1.00, 1.00, 0.98);
        c[Self::Border.index()] = Vec4::new(0.00, 0.00, 0.00, 0.30);
        c[Self::BorderShadow.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::FrameBg.index()] = Vec4::new(1.00, 1.00, 1.00, 1.00);
        c[Self::FrameBgHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 0.40);
        c[Self::FrameBgActive.index()] = Vec4::new(0.26, 0.59, 0.98, 0.67);
        c[Self::TitleBg.index()] = Vec4::new(0.96, 0.96, 0.96, 1.00);
        c[Self::TitleBgActive.index()] = Vec4::new(0.82, 0.82, 0.82, 1.00);
        c[Self::TitleBgCollapsed.index()] = Vec4::new(1.00, 1.00, 1.00, 0.51);
        c[Self::MenuBarBg.index()] = Vec4::new(0.86, 0.86, 0.86, 1.00);
        c[Self::ScrollbarBg.index()] = Vec4::new(0.98, 0.98, 0.98, 0.53);
        c[Self::ScrollbarGrab.index()] = Vec4::new(0.69, 0.69, 0.69, 0.80);
        c[Self::ScrollbarGrabHovered.index()] = Vec4::new(0.49, 0.49, 0.49, 0.80);
        c[Self::ScrollbarGrabActive.index()] = Vec4::new(0.49, 0.49, 0.49, 1.00);
        c[Self::CheckMark.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::SliderGrab.index()] = Vec4::new(0.26, 0.59, 0.98, 0.78);
        c[Self::SliderGrabActive.index()] = Vec4::new(0.46, 0.54, 0.80, 0.60);
        c[Self::Button.index()] = Vec4::new(0.26, 0.59, 0.98, 0.40);
        c[Self::ButtonHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::ButtonActive.index()] = Vec4::new(0.06, 0.53, 0.98, 1.00);
        c[Self::Header.index()] = Vec4::new(0.26, 0.59, 0.98, 0.31);
        c[Self::HeaderHovered.index()] = Vec4::new(0.26, 0.59, 0.98, 0.80);
        c[Self::HeaderActive.index()] = Vec4::new(0.26, 0.59, 0.98, 1.00);
        c[Self::Separator.index()] = Vec4::new(0.39, 0.39, 0.39, 0.62);
        c[Self::TableHeaderBg.index()] = Vec4::new(0.78, 0.87, 0.98, 1.00);
        c[Self::TableBorderStrong.index()] = Vec4::new(0.57, 0.57, 0.64, 1.00);
        c[Self::TableBorderLight.index()] = Vec4::new(0.68, 0.68, 0.74, 1.00);
        c[Self::TableRowBg.index()] = Vec4::new(0.00, 0.00, 0.00, 0.00);
        c[Self::TableRowBgAlt.index()] = Vec4::new(0.30, 0.30, 0.30, 0.09);
        c[Self::Tab.index()] = Vec4::new(0.76, 0.80, 0.84, 0.93);
        c[Self::TabSelected.index()] = Vec4::new(0.60, 0.73, 0.88, 1.00);
        c[Self::TabHovered.index()] = c[Self::HeaderHovered.index()];
        c[Self::ModalWindowDimBg.index()] = Vec4::new(0.20, 0.20, 0.20, 0.35);
        c
    }

    /// Returns the classic theme color table matching Dear ImGui's `StyleColorsClassic`.
    pub fn default_classic_palette() -> [Vec4; Self::COUNT] {
        let mut c = Self::default_dark_palette();
        c[Self::Text.index()] = Vec4::new(0.90, 0.90, 0.90, 1.00);
        c[Self::TextDisabled.index()] = Vec4::new(0.60, 0.60, 0.60, 1.00);
        c[Self::WindowBg.index()] = Vec4::new(0.00, 0.00, 0.00, 0.85);
        c[Self::PopupBg.index()] = Vec4::new(0.11, 0.11, 0.14, 0.92);
        c[Self::Border.index()] = Vec4::new(0.50, 0.50, 0.50, 0.50);
        c[Self::FrameBg.index()] = Vec4::new(0.43, 0.43, 0.43, 0.39);
        c[Self::FrameBgHovered.index()] = Vec4::new(0.47, 0.47, 0.69, 0.40);
        c[Self::FrameBgActive.index()] = Vec4::new(0.42, 0.41, 0.64, 0.69);
        c[Self::TitleBg.index()] = Vec4::new(0.27, 0.27, 0.54, 0.83);
        c[Self::TitleBgActive.index()] = Vec4::new(0.32, 0.32, 0.63, 0.87);
        c[Self::TitleBgCollapsed.index()] = Vec4::new(0.40, 0.40, 0.80, 0.20);
        c[Self::MenuBarBg.index()] = Vec4::new(0.40, 0.40, 0.55, 0.80);
        c[Self::Button.index()] = Vec4::new(0.35, 0.40, 0.61, 0.62);
        c[Self::ButtonHovered.index()] = Vec4::new(0.40, 0.48, 0.71, 0.79);
        c[Self::ButtonActive.index()] = Vec4::new(0.46, 0.54, 0.80, 1.00);
        c[Self::Header.index()] = Vec4::new(0.40, 0.40, 0.90, 0.45);
        c[Self::HeaderHovered.index()] = Vec4::new(0.45, 0.45, 0.90, 0.80);
        c[Self::HeaderActive.index()] = Vec4::new(0.53, 0.53, 0.87, 0.80);
        c[Self::CheckMark.index()] = Vec4::new(0.90, 0.90, 0.90, 0.50);
        c[Self::SliderGrab.index()] = Vec4::new(1.00, 1.00, 1.00, 0.30);
        c[Self::SliderGrabActive.index()] = Vec4::new(0.41, 0.39, 0.80, 0.60);
        c[Self::TableHeaderBg.index()] = Vec4::new(0.27, 0.27, 0.38, 1.00);
        c[Self::TableBorderStrong.index()] = Vec4::new(0.31, 0.31, 0.45, 1.00);
        c[Self::TableBorderLight.index()] = Vec4::new(0.26, 0.26, 0.28, 1.00);
        c[Self::Tab.index()] = Vec4::new(0.34, 0.34, 0.68, 0.79);
        c[Self::TabSelected.index()] = Vec4::new(0.40, 0.40, 0.73, 0.84);
        c[Self::TabHovered.index()] = c[Self::HeaderHovered.index()];
        c[Self::ModalWindowDimBg.index()] = Vec4::new(0.20, 0.20, 0.20, 0.35);
        c
    }
}

// ---------------------------------------------------------------------------
// Cond (ImGuiCond_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Condition flags matching Dear ImGui's `ImGuiCond_`.
    pub struct Cond(u32) {
        const NONE = 0;
        const ALWAYS = 1 << 0;
        const ONCE = 1 << 1;
        const FIRST_USE_EVER = 1 << 2;
        const APPEARING = 1 << 3;
    }
}

// ---------------------------------------------------------------------------
// ItemStatusFlags (ImGuiItemStatusFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Internal item status flags matching Dear ImGui's `ImGuiItemStatusFlags_`.
    pub struct ItemStatusFlags(u32) {
        const NONE = 0;
        const HOVERED_RECT = 1 << 0;
        const HAS_DISPLAY_RECT = 1 << 1;
        const EDITED = 1 << 2;
        const TOGGLED_SELECTION = 1 << 3;
        const TOGGLED_OPEN = 1 << 4;
        const HAS_DEACTIVATED = 1 << 5;
        const DEACTIVATED = 1 << 6;
        const HOVERED_WINDOW = 1 << 7;
        const FOCUSED_BY_TABBING = 1 << 8;
        const VISIBLE = 1 << 9;
        const OPEN = 1 << 10;
    }
}

// ---------------------------------------------------------------------------
// HoveredFlags (ImGuiHoveredFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Hover query flags matching Dear ImGui's `ImGuiHoveredFlags_`.
    pub struct HoveredFlags(u32) {
        const NONE = 0;
        const CHILD_WINDOWS = 1 << 0;
        const ROOT_WINDOW = 1 << 1;
        const ANY_WINDOW = 1 << 2;
        const NO_POPUP_HIERARCHY = 1 << 3;
        const ALLOW_WHEN_BLOCKED_BY_POPUP = 1 << 5;
        const ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM = 1 << 7;
        const ALLOW_WHEN_OVERLAPPED_BY_ITEM = 1 << 8;
        const ALLOW_WHEN_OVERLAPPED_BY_WINDOW = 1 << 9;
        const ALLOW_WHEN_DISABLED = 1 << 10;
        const RECT_ONLY = Self::ALLOW_WHEN_BLOCKED_BY_POPUP.0
            | Self::ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM.0
            | Self::ALLOW_WHEN_OVERLAPPED_BY_ITEM.0
            | Self::ALLOW_WHEN_OVERLAPPED_BY_WINDOW.0;
        const ROOT_AND_CHILD_WINDOWS = Self::ROOT_WINDOW.0 | Self::CHILD_WINDOWS.0;
    }
}

// ---------------------------------------------------------------------------
// FocusedFlags (ImGuiFocusedFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Focus query flags matching Dear ImGui's `ImGuiFocusedFlags_`.
    pub struct FocusedFlags(u32) {
        const NONE = 0;
        const CHILD_WINDOWS = 1 << 0;
        const ROOT_WINDOW = 1 << 1;
        const ANY_WINDOW = 1 << 2;
        const NO_POPUP_HIERARCHY = 1 << 3;
        const ROOT_AND_CHILD_WINDOWS = Self::ROOT_WINDOW.0 | Self::CHILD_WINDOWS.0;
    }
}

// ---------------------------------------------------------------------------
// SliderFlags (ImGuiSliderFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Slider / Drag behavior flags matching Dear ImGui's `ImGuiSliderFlags_`.
    pub struct SliderFlags(u32) {
        const NONE = 0;
        const LOGARITHMIC = 1 << 5;
        const NO_ROUND_TO_FORMAT = 1 << 6;
        const NO_INPUT = 1 << 7;
        const WRAP_AROUND = 1 << 8;
        const CLAMP_ON_INPUT = 1 << 9;
        const CLAMP_ZERO_RANGE = 1 << 10;
        const ALWAYS_CLAMP = Self::CLAMP_ON_INPUT.0 | Self::CLAMP_ZERO_RANGE.0;
    }
}

// ---------------------------------------------------------------------------
// InputTextFlags (ImGuiInputTextFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// InputText behavior flags matching Dear ImGui's `ImGuiInputTextFlags_`.
    pub struct InputTextFlags(u32) {
        const NONE = 0;
        const CHARS_DECIMAL = 1 << 0;
        const CHARS_HEXADECIMAL = 1 << 1;
        const CHARS_UPPERCASE = 1 << 2;
        const CHARS_NO_BLANK = 1 << 3;
        const AUTO_SELECT_ALL = 1 << 4;
        const ENTER_RETURNS_TRUE = 1 << 5;
        const READ_ONLY = 1 << 14;
        const PASSWORD = 1 << 15;
    }
}

// ---------------------------------------------------------------------------
// NextWindowDataFlags (ImGuiNextWindowDataFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Internal flags tracking `set_next_window_*` calls for the next `begin`.
    pub struct NextWindowDataFlags(u32) {
        const NONE = 0;
        const HAS_POS = 1 << 0;
        const HAS_SIZE = 1 << 1;
        const HAS_CONTENT_SIZE = 1 << 2;
        const HAS_COLLAPSED = 1 << 3;
        const HAS_SIZE_CONSTRAINT = 1 << 4;
        const HAS_FOCUS = 1 << 5;
        const HAS_BG_ALPHA = 1 << 6;
        const HAS_SCROLL = 1 << 7;
    }
}

// ---------------------------------------------------------------------------
// Layout / Input enums
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LayoutType {
    Horizontal = 0,
    #[default]
    Vertical = 1,
}

#[repr(i32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Direction {
    #[default]
    None = -1,
    Left = 0,
    Right = 1,
    Up = 2,
    Down = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MouseButton {
    #[default]
    Left = 0,
    Right = 1,
    Middle = 2,
    Button3 = 3,
    Button4 = 4,
}

impl MouseButton {
    pub const COUNT: usize = 5;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Left),
            1 => Some(Self::Right),
            2 => Some(Self::Middle),
            3 => Some(Self::Button3),
            4 => Some(Self::Button4),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MouseCursor {
    None = 0,
    #[default]
    Arrow,
    TextInput,
    ResizeAll,
    ResizeNS,
    ResizeEW,
    ResizeNESW,
    ResizeNWSE,
    Hand,
    NotAllowed,
}

impl MouseCursor {
    pub const COUNT: usize = Self::NotAllowed as usize + 1;
}

/// Core keyboard keys matching Dear ImGui's `ImGuiKey_`.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Key {
    #[default]
    None = 0,
    Tab,
    LeftArrow,
    RightArrow,
    UpArrow,
    DownArrow,
    PageUp,
    PageDown,
    Home,
    End,
    Insert,
    Delete,
    Backspace,
    Space,
    Enter,
    Escape,
    KeyPadEnter,
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    LeftCtrl,
    LeftShift,
    LeftAlt,
    LeftSuper,
    RightCtrl,
    RightShift,
    RightAlt,
    RightSuper,
}

impl Key {
    pub const COUNT: usize = Self::RightSuper as usize + 1;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Safely converts a numeric key code (`0..Key::COUNT`) into a [`Key`].
    #[inline]
    pub const fn from_index(idx: u16) -> Option<Self> {
        Some(match idx {
            0 => Self::None,
            1 => Self::Tab,
            2 => Self::LeftArrow,
            3 => Self::RightArrow,
            4 => Self::UpArrow,
            5 => Self::DownArrow,
            6 => Self::PageUp,
            7 => Self::PageDown,
            8 => Self::Home,
            9 => Self::End,
            10 => Self::Insert,
            11 => Self::Delete,
            12 => Self::Backspace,
            13 => Self::Space,
            14 => Self::Enter,
            15 => Self::Escape,
            16 => Self::KeyPadEnter,
            17 => Self::A,
            18 => Self::B,
            19 => Self::C,
            20 => Self::D,
            21 => Self::E,
            22 => Self::F,
            23 => Self::G,
            24 => Self::H,
            25 => Self::I,
            26 => Self::J,
            27 => Self::K,
            28 => Self::L,
            29 => Self::M,
            30 => Self::N,
            31 => Self::O,
            32 => Self::P,
            33 => Self::Q,
            34 => Self::R,
            35 => Self::S,
            36 => Self::T,
            37 => Self::U,
            38 => Self::V,
            39 => Self::W,
            40 => Self::X,
            41 => Self::Y,
            42 => Self::Z,
            43 => Self::Num0,
            44 => Self::Num1,
            45 => Self::Num2,
            46 => Self::Num3,
            47 => Self::Num4,
            48 => Self::Num5,
            49 => Self::Num6,
            50 => Self::Num7,
            51 => Self::Num8,
            52 => Self::Num9,
            53 => Self::F1,
            54 => Self::F2,
            55 => Self::F3,
            56 => Self::F4,
            57 => Self::F5,
            58 => Self::F6,
            59 => Self::F7,
            60 => Self::F8,
            61 => Self::F9,
            62 => Self::F10,
            63 => Self::F11,
            64 => Self::F12,
            65 => Self::LeftCtrl,
            66 => Self::LeftShift,
            67 => Self::LeftAlt,
            68 => Self::LeftSuper,
            69 => Self::RightCtrl,
            70 => Self::RightShift,
            71 => Self::RightAlt,
            72 => Self::RightSuper,
            _ => return None,
        })
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataType {
    S32 = 0,
    U32,
    S64,
    U64,
    F32,
    F64,
}

// ---------------------------------------------------------------------------
// StyleVar (ImGuiStyleVar_) & Style (ImGuiStyle)
// ---------------------------------------------------------------------------

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StyleVar {
    Alpha = 0,
    DisabledAlpha,
    WindowPadding,
    WindowRounding,
    WindowBorderSize,
    WindowMinSize,
    WindowTitleAlign,
    ChildRounding,
    ChildBorderSize,
    PopupRounding,
    PopupBorderSize,
    FramePadding,
    FrameRounding,
    FrameBorderSize,
    ItemSpacing,
    ItemInnerSpacing,
    IndentSpacing,
    CellPadding,
    ScrollbarSize,
    ScrollbarRounding,
    GrabMinSize,
    GrabRounding,
    TabRounding,
    TabBorderSize,
    ButtonTextAlign,
    SelectableTextAlign,
    SeparatorTextBorderSize,
    SeparatorTextAlign,
    SeparatorTextPadding,
}

/// Visual style parameters matching Dear ImGui's `ImGuiStyle` defaults.
#[derive(Clone, Debug)]
pub struct Style {
    pub alpha: f32,
    pub disabled_alpha: f32,
    pub window_padding: Vec2,
    pub window_rounding: f32,
    pub window_border_size: f32,
    pub window_min_size: Vec2,
    pub window_title_align: Vec2,
    pub child_rounding: f32,
    pub child_border_size: f32,
    pub popup_rounding: f32,
    pub popup_border_size: f32,
    pub frame_padding: Vec2,
    pub frame_rounding: f32,
    pub frame_border_size: f32,
    pub item_spacing: Vec2,
    pub item_inner_spacing: Vec2,
    pub indent_spacing: f32,
    pub cell_padding: Vec2,
    pub scrollbar_size: f32,
    pub scrollbar_rounding: f32,
    pub grab_min_size: f32,
    pub grab_rounding: f32,
    pub tab_rounding: f32,
    pub tab_border_size: f32,
    pub button_text_align: Vec2,
    pub selectable_text_align: Vec2,
    pub separator_text_border_size: f32,
    pub separator_text_align: Vec2,
    pub separator_text_padding: Vec2,
    pub display_window_padding: Vec2,
    pub display_safe_area_padding: Vec2,
    pub mouse_cursor_scale: f32,
    pub anti_aliased_lines: bool,
    pub anti_aliased_fill: bool,
    pub colors: [Vec4; Col::COUNT],
}

impl Default for Style {
    fn default() -> Self {
        Self::dark()
    }
}

impl Style {
    /// Constructs a style matching Dear ImGui's default dark theme.
    pub fn dark() -> Self {
        Self {
            alpha: 1.0,
            disabled_alpha: 0.60,
            window_padding: Vec2::new(8.0, 8.0),
            window_rounding: 0.0,
            window_border_size: 1.0,
            window_min_size: Vec2::new(32.0, 32.0),
            window_title_align: Vec2::new(0.0, 0.5),
            child_rounding: 0.0,
            child_border_size: 1.0,
            popup_rounding: 0.0,
            popup_border_size: 1.0,
            frame_padding: Vec2::new(4.0, 3.0),
            frame_rounding: 0.0,
            frame_border_size: 0.0,
            item_spacing: Vec2::new(8.0, 4.0),
            item_inner_spacing: Vec2::new(4.0, 4.0),
            indent_spacing: 21.0,
            cell_padding: Vec2::new(4.0, 2.0),
            scrollbar_size: 14.0,
            scrollbar_rounding: 9.0,
            grab_min_size: 12.0,
            grab_rounding: 0.0,
            tab_rounding: 5.0,
            tab_border_size: 0.0,
            button_text_align: Vec2::new(0.5, 0.5),
            selectable_text_align: Vec2::new(0.0, 0.0),
            separator_text_border_size: 3.0,
            separator_text_align: Vec2::new(0.0, 0.5),
            separator_text_padding: Vec2::new(20.0, 3.0),
            display_window_padding: Vec2::new(19.0, 19.0),
            display_safe_area_padding: Vec2::new(3.0, 3.0),
            mouse_cursor_scale: 1.0,
            anti_aliased_lines: true,
            anti_aliased_fill: true,
            colors: Col::default_dark_palette(),
        }
    }

    /// Constructs a style matching Dear ImGui's light theme (`StyleColorsLight`).
    pub fn light() -> Self {
        let mut s = Self::dark();
        s.colors = Col::default_light_palette();
        s
    }

    /// Constructs a style matching Dear ImGui's classic theme (`StyleColorsClassic`).
    pub fn classic() -> Self {
        let mut s = Self::dark();
        s.colors = Col::default_classic_palette();
        s
    }

    #[inline]
    pub fn color(&self, col: Col) -> Vec4 {
        self.colors[col.index()]
    }

    /// Returns a packed RGBA8 color modulated by `self.alpha` (`ImGui::GetColorU32`).
    #[inline]
    pub fn color_u32(&self, col: Col) -> u32 {
        let mut c = self.colors[col.index()];
        c.w *= self.alpha;
        Color::from_vec4(c).to_u32()
    }

    /// Returns a packed RGBA8 color modulated by `self.alpha * alpha_mul`.
    #[inline]
    pub fn color_u32_alpha(&self, col: Col, alpha_mul: f32) -> u32 {
        let mut c = self.colors[col.index()];
        c.w *= self.alpha * alpha_mul;
        Color::from_vec4(c).to_u32()
    }

    /// Scales all spacing, padding, rounding, and border sizes (`ImGuiStyle::ScaleAllSizes`).
    pub fn scale_all_sizes(&mut self, scale_factor: f32) {
        self.window_padding = (self.window_padding * scale_factor).floor();
        self.window_rounding = (self.window_rounding * scale_factor).floor();
        self.window_min_size = (self.window_min_size * scale_factor).floor();
        self.child_rounding = (self.child_rounding * scale_factor).floor();
        self.popup_rounding = (self.popup_rounding * scale_factor).floor();
        self.frame_padding = (self.frame_padding * scale_factor).floor();
        self.frame_rounding = (self.frame_rounding * scale_factor).floor();
        self.item_spacing = (self.item_spacing * scale_factor).floor();
        self.item_inner_spacing = (self.item_inner_spacing * scale_factor).floor();
        self.cell_padding = (self.cell_padding * scale_factor).floor();
        self.indent_spacing = (self.indent_spacing * scale_factor).floor();
        self.scrollbar_size = (self.scrollbar_size * scale_factor).floor();
        self.scrollbar_rounding = (self.scrollbar_rounding * scale_factor).floor();
        self.grab_min_size = (self.grab_min_size * scale_factor).floor();
        self.grab_rounding = (self.grab_rounding * scale_factor).floor();
        self.tab_rounding = (self.tab_rounding * scale_factor).floor();
        self.separator_text_padding = (self.separator_text_padding * scale_factor).floor();
        self.display_window_padding = (self.display_window_padding * scale_factor).floor();
        self.display_safe_area_padding = (self.display_safe_area_padding * scale_factor).floor();
        self.mouse_cursor_scale = (self.mouse_cursor_scale * scale_factor).floor();
    }
}

// ---------------------------------------------------------------------------
// StackFmt - fixed-capacity UTF-8 formatting buffer (zero heap allocation)
// ---------------------------------------------------------------------------

/// Fixed-capacity stack UTF-8 buffer implementing [`core::fmt::Write`] for
/// zero-allocation per-frame formatting of widget labels and values.
#[derive(Clone, Debug)]
pub struct StackFmt<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for StackFmt<N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackFmt<N> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    #[inline]
    pub fn push_char(&mut self, ch: char) -> bool {
        let mut tmp = [0u8; 4];
        let s = ch.encode_utf8(&mut tmp);
        let bytes = s.as_bytes();
        if self.len + bytes.len() <= N {
            self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
            true
        } else {
            false
        }
    }
}

impl<const N: usize> core::fmt::Write for StackFmt<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let avail = N - self.len;
        if bytes.len() <= avail {
            self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
            Ok(())
        } else {
            let mut take = avail;
            while take > 0 && !s.is_char_boundary(take) {
                take -= 1;
            }
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            Err(core::fmt::Error)
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_rendered_text_end_conventions() {
        assert_eq!(find_rendered_text_end("Hello"), "Hello");
        assert_eq!(find_rendered_text_end("Label##HiddenID"), "Label");
        assert_eq!(find_rendered_text_end("Visible###ID"), "Visible");
        assert_eq!(find_rendered_text_end("##HiddenOnly"), "");
        assert_eq!(find_rendered_text_end("###IDOnly"), "");
        assert_eq!(find_rendered_text_end("Single#Hash"), "Single#Hash");
        assert_eq!(find_rendered_text_end("Zażółć##Id"), "Zażółć");
        assert_eq!(find_rendered_text_end(""), "");
        assert_eq!(find_rendered_text_end("#"), "#");
    }

    #[test]
    fn hash_str_triple_hash_resets_seed() {
        let seed = 0x1234_5678;
        let a = hash_str(b"Visible###ID", seed);
        let b = hash_str(b"Different###ID", seed);
        let c = hash_str(b"###ID", seed);
        assert_eq!(a, b);
        assert_eq!(b, c);
        assert!(a.is_valid());

        // Different seeds produce different IDs even after ###.
        assert_ne!(hash_str(b"Visible###ID", 1), hash_str(b"Visible###ID", 2));
    }

    #[test]
    fn hash_str_double_hash_includes_prefix() {
        let seed = 42;
        assert_ne!(hash_str(b"Label##A", seed), hash_str(b"Label##B", seed));
        assert_ne!(hash_str(b"Label##A", seed), hash_str(b"##A", seed));
        assert_eq!(hash_str(b"Label##A", seed), hash_data(b"Label##A", seed));
    }

    #[test]
    fn hash_data_matches_standard_crc32() {
        // IEEE CRC32("123456789") == 0xCBF43926
        assert_eq!(hash_data(b"123456789", 0), Id(0xCBF4_3926));
    }

    #[test]
    fn rect_geometry_matches_imgui() {
        let r = Rect::from_coords(10.0, 20.0, 110.0, 70.0);
        assert_eq!(r.width(), 100.0);
        assert_eq!(r.height(), 50.0);
        assert_eq!(r.center(), Vec2::new(60.0, 45.0));
        assert!(!r.is_empty());

        // Half-open [min, max)
        assert!(r.contains(Vec2::new(10.0, 20.0)));
        assert!(r.contains(Vec2::new(109.9, 69.9)));
        assert!(!r.contains(Vec2::new(110.0, 45.0)));
        assert!(!r.contains(Vec2::new(60.0, 70.0)));

        // Overlaps (strict)
        assert!(r.overlaps(Rect::from_coords(100.0, 60.0, 150.0, 100.0)));
        assert!(!r.overlaps(Rect::from_coords(110.0, 20.0, 150.0, 70.0)));

        // Expand outward
        let exp = r.expand(5.0);
        assert_eq!(exp, Rect::from_coords(5.0, 15.0, 115.0, 75.0));

        // ClipWith
        let clipped = r.clip_with(Rect::from_coords(50.0, 10.0, 80.0, 60.0));
        assert_eq!(clipped, Rect::from_coords(50.0, 20.0, 80.0, 60.0));

        // Non-overlapping ClipWith yields inverted rect; ClipWithFull clamps inside clip rect
        let disjoint = Rect::from_coords(200.0, 200.0, 250.0, 250.0);
        assert!(r.clip_with(disjoint).is_inverted());
        let full = r.clip_with_full(disjoint);
        assert_eq!(full, Rect::from_coords(200.0, 200.0, 200.0, 200.0));
        assert!(full.is_empty());
    }

    #[test]
    fn vec2_ops_and_helpers() {
        let a = Vec2::new(3.0, 4.0);
        let b = Vec2::new(1.0, 2.0);
        assert_eq!(a + b, Vec2::new(4.0, 6.0));
        assert_eq!(a - b, Vec2::new(2.0, 2.0));
        assert_eq!(a * 2.0, Vec2::new(6.0, 8.0));
        assert_eq!(2.0 * b, Vec2::new(2.0, 4.0));
        assert_eq!(a / 2.0, Vec2::new(1.5, 2.0));
        assert_eq!(a.length(), 5.0);
        assert_eq!(a.min(b), Vec2::new(1.0, 2.0));
        assert_eq!(a.max(b), Vec2::new(3.0, 4.0));
        assert_eq!(
            Vec2::new(-5.0, 10.0).clamp(Vec2::ZERO, Vec2::new(4.0, 8.0)),
            Vec2::new(0.0, 8.0)
        );
    }

    #[test]
    fn color_pack_unpack() {
        let c = Color::from_rgba(0x12, 0x34, 0x56, 0x78);
        assert_eq!(c.to_u32(), 0x7856_3412);
        assert_eq!((c.r(), c.g(), c.b(), c.a()), (0x12, 0x34, 0x56, 0x78));
        assert_eq!(c.with_alpha(0xFF).a(), 0xFF);
        assert_eq!(Color::from_vec4(Vec4::new(1.0, 0.0, 0.5, 1.0)).r(), 255);
        assert_eq!(Color::from_vec4(Vec4::new(1.0, 0.0, 0.5, 1.0)).g(), 0);
        assert_eq!(Color::from_vec4(Vec4::new(1.0, 0.0, 0.5, 1.0)).b(), 128);
        assert_eq!(Color::from_vec4(Vec4::new(1.0, 0.0, 0.5, 1.0)).a(), 255);
    }

    #[test]
    fn key_from_index_matches_enum_discriminants() {
        assert_eq!(Key::from_index(Key::None.index() as u16), Some(Key::None));
        assert_eq!(Key::from_index(Key::Tab.index() as u16), Some(Key::Tab));
        assert_eq!(Key::from_index(Key::A.index() as u16), Some(Key::A));
        assert_eq!(Key::from_index(Key::Z.index() as u16), Some(Key::Z));
        assert_eq!(Key::from_index(Key::Num0.index() as u16), Some(Key::Num0));
        assert_eq!(Key::from_index(Key::F1.index() as u16), Some(Key::F1));
        assert_eq!(Key::from_index(Key::F12.index() as u16), Some(Key::F12));
        assert_eq!(
            Key::from_index(Key::RightSuper.index() as u16),
            Some(Key::RightSuper)
        );
        assert_eq!(Key::from_index(Key::COUNT as u16), None);
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Scalar clamping, stepping, rounding, and slider-curve scaling ported from Dear ImGui.
//!
//! Covers Dear ImGui's `ScaleRatioFromValueT`, `ScaleValueFromRatioT`, `DragBehaviorT`
//! delta conversion, `DataTypeApplyOp`, `DataTypeClamp`, `AddClampOverflow` /
//! `SubClampOverflow`, `ImParseFormatPrecision`, and `RoundScalarWithFormatT` across
//! all 10 numeric types (`S8`, `U8`, `S16`, `U16`, `S32`, `U32`, `S64`, `U64`, `F32`,
//! `F64`).
//!
//! Design guarantees:
//! - Pure safe Rust (Edition 2024), zero external dependencies, zero `unsafe`,
//!   zero `static mut`, zero `Rc<RefCell<_>>`.
//! - Zero heap allocations on all hot paths.
//! - Panic-free overflow-safe integer arithmetic across full `i8..=u64` ranges using
//!   saturating ops and `i128`/`u128` intermediates for distance, wrap-around, and
//!   high-magnitude narrow-span ratio mapping.
//! - Exact roundtrip logarithmic mapping across strictly positive, strictly negative,
//!   zero-touching (`[0, max]` / `[min, 0]`), and zero-crossing (`[min, max]` with
//!   `min < 0 < max`) ranges.

use core::cmp::Ordering;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default zero-crossing epsilon used when no explicit format precision is supplied
/// for floating-point logarithmic sliders.
pub const DEFAULT_LOG_ZERO_EPSILON_F64: f64 = 1.0e-6;

/// Default zero-crossing epsilon used for 32-bit float logarithmic sliders without
/// an explicit format precision.
pub const DEFAULT_LOG_ZERO_EPSILON_F32: f64 = 1.0e-3;

/// Default linear threshold for [`SliderCurve::SymLog`] when none is configured.
pub const DEFAULT_SYMLOG_LINEAR_THRESHOLD: f64 = 1.0;

/// Divisor Dear ImGui uses when synthesizing a default drag speed from `v_max - v_min`.
pub const DEFAULT_DRAG_SPEED_RANGE_DIVISOR: f64 = 1000.0;

/// Default pixel span mapped across `[0.0, 1.0]` during logarithmic drag gestures when
/// the range is bounded and no explicit drag span is provided.
pub const DEFAULT_LOG_DRAG_PIXEL_SPAN: f64 = 200.0;

/// Default multiplier applied to drag speed when holding the slow modifier (e.g. Alt).
pub const DEFAULT_DRAG_SLOW_MULTIPLIER: f64 = 0.1;

/// Default multiplier applied to drag speed when holding the fast modifier (e.g. Shift).
pub const DEFAULT_DRAG_FAST_MULTIPLIER: f64 = 10.0;

/// Maximum decimal precision clamped when computing `0.1^precision` for logarithmic
/// epsilon derivation and fixed-point rounding.
pub const MAX_DECIMAL_PRECISION: i32 = 15;

// ---------------------------------------------------------------------------
// ScalarKind (`ImGuiDataType_`)
// ---------------------------------------------------------------------------

/// Numeric data type discriminant matching Dear ImGui's `ImGuiDataType_` enum.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    S8 = 0,
    U8 = 1,
    S16 = 2,
    U16 = 3,
    S32 = 4,
    U32 = 5,
    S64 = 6,
    U64 = 7,
    F32 = 8,
    F64 = 9,
}

impl ScalarKind {
    /// All 10 supported numeric scalar kinds in `ImGuiDataType_` discriminant order.
    pub const ALL: [ScalarKind; 10] = [
        Self::S8,
        Self::U8,
        Self::S16,
        Self::U16,
        Self::S32,
        Self::U32,
        Self::S64,
        Self::U64,
        Self::F32,
        Self::F64,
    ];

    /// Human-readable name matching Dear ImGui's `GDataTypeInfo::Name`.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::S8 => "S8",
            Self::U8 => "U8",
            Self::S16 => "S16",
            Self::U16 => "U16",
            Self::S32 => "S32",
            Self::U32 => "U32",
            Self::S64 => "S64",
            Self::U64 => "U64",
            Self::F32 => "float",
            Self::F64 => "double",
        }
    }

    /// Storage size in bytes matching Dear ImGui's `GDataTypeInfo::Size`.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::S8 | Self::U8 => 1,
            Self::S16 | Self::U16 => 2,
            Self::S32 | Self::U32 | Self::F32 => 4,
            Self::S64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// Default printf format string matching Dear ImGui's `GDataTypeInfo::PrintFmt`.
    #[inline]
    pub const fn default_fmt(self) -> &'static str {
        match self {
            Self::S8 | Self::S16 | Self::S32 => "%d",
            Self::U8 | Self::U16 | Self::U32 => "%u",
            Self::S64 => "%I64d",
            Self::U64 => "%I64u",
            Self::F32 => "%.3f",
            Self::F64 => "%.6f",
        }
    }

    /// Default scanf format string matching Dear ImGui's `GDataTypeInfo::ScanFmt`.
    #[inline]
    pub const fn scan_fmt(self) -> &'static str {
        match self {
            Self::S8 => "%hhd",
            Self::U8 => "%hhu",
            Self::S16 => "%hd",
            Self::U16 => "%hu",
            Self::S32 => "%d",
            Self::U32 => "%u",
            Self::S64 => "%I64d",
            Self::U64 => "%I64u",
            Self::F32 => "%f",
            Self::F64 => "%lf",
        }
    }

    /// Returns `true` for signed integer and floating-point types.
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::S8 | Self::S16 | Self::S32 | Self::S64 | Self::F32 | Self::F64
        )
    }

    /// Returns `true` for unsigned integer types (`U8`, `U16`, `U32`, `U64`).
    #[inline]
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Returns `true` for any integer type (`S8`..=`U64`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// Returns `true` for floating-point types (`F32`, `F64`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Returns the default decimal precision associated with [`Self::default_fmt`].
    #[inline]
    pub const fn default_decimal_precision(self) -> i32 {
        match self {
            Self::F32 => 3,
            Self::F64 => 6,
            _ => 0,
        }
    }

    /// Returns the minimum finite representable value as [`ScalarVal`].
    #[inline]
    pub const fn min_value(self) -> ScalarVal {
        match self {
            Self::S8 => ScalarVal::S8(i8::MIN),
            Self::U8 => ScalarVal::U8(u8::MIN),
            Self::S16 => ScalarVal::S16(i16::MIN),
            Self::U16 => ScalarVal::U16(u16::MIN),
            Self::S32 => ScalarVal::S32(i32::MIN),
            Self::U32 => ScalarVal::U32(u32::MIN),
            Self::S64 => ScalarVal::S64(i64::MIN),
            Self::U64 => ScalarVal::U64(u64::MIN),
            Self::F32 => ScalarVal::F32(-f32::MAX),
            Self::F64 => ScalarVal::F64(-f64::MAX),
        }
    }

    /// Returns the maximum finite representable value as [`ScalarVal`].
    #[inline]
    pub const fn max_value(self) -> ScalarVal {
        match self {
            Self::S8 => ScalarVal::S8(i8::MAX),
            Self::U8 => ScalarVal::U8(u8::MAX),
            Self::S16 => ScalarVal::S16(i16::MAX),
            Self::U16 => ScalarVal::U16(u16::MAX),
            Self::S32 => ScalarVal::S32(i32::MAX),
            Self::U32 => ScalarVal::U32(u32::MAX),
            Self::S64 => ScalarVal::S64(i64::MAX),
            Self::U64 => ScalarVal::U64(u64::MAX),
            Self::F32 => ScalarVal::F32(f32::MAX),
            Self::F64 => ScalarVal::F64(f64::MAX),
        }
    }

    /// Returns the zero value of this kind.
    #[inline]
    pub const fn zero(self) -> ScalarVal {
        match self {
            Self::S8 => ScalarVal::S8(0),
            Self::U8 => ScalarVal::U8(0),
            Self::S16 => ScalarVal::S16(0),
            Self::U16 => ScalarVal::U16(0),
            Self::S32 => ScalarVal::S32(0),
            Self::U32 => ScalarVal::U32(0),
            Self::S64 => ScalarVal::S64(0),
            Self::U64 => ScalarVal::U64(0),
            Self::F32 => ScalarVal::F32(0.0),
            Self::F64 => ScalarVal::F64(0.0),
        }
    }

    /// Returns the unit step value (`1` / `1.0`) of this kind.
    #[inline]
    pub const fn one(self) -> ScalarVal {
        match self {
            Self::S8 => ScalarVal::S8(1),
            Self::U8 => ScalarVal::U8(1),
            Self::S16 => ScalarVal::S16(1),
            Self::U16 => ScalarVal::U16(1),
            Self::S32 => ScalarVal::S32(1),
            Self::U32 => ScalarVal::U32(1),
            Self::S64 => ScalarVal::S64(1),
            Self::U64 => ScalarVal::U64(1),
            Self::F32 => ScalarVal::F32(1.0),
            Self::F64 => ScalarVal::F64(1.0),
        }
    }

    /// Returns the minimum finite representable value widened to `f64`.
    #[inline]
    pub const fn min_f64(self) -> f64 {
        match self {
            Self::S8 => i8::MIN as f64,
            Self::U8 => u8::MIN as f64,
            Self::S16 => i16::MIN as f64,
            Self::U16 => u16::MIN as f64,
            Self::S32 => i32::MIN as f64,
            Self::U32 => u32::MIN as f64,
            Self::S64 => i64::MIN as f64,
            Self::U64 => u64::MIN as f64,
            Self::F32 => -(f32::MAX as f64),
            Self::F64 => -f64::MAX,
        }
    }

    /// Returns the maximum finite representable value widened to `f64`.
    #[inline]
    pub const fn max_f64(self) -> f64 {
        match self {
            Self::S8 => i8::MAX as f64,
            Self::U8 => u8::MAX as f64,
            Self::S16 => i16::MAX as f64,
            Self::U16 => u16::MAX as f64,
            Self::S32 => i32::MAX as f64,
            Self::U32 => u32::MAX as f64,
            Self::S64 => i64::MAX as f64,
            Self::U64 => u64::MAX as f64,
            Self::F32 => f32::MAX as f64,
            Self::F64 => f64::MAX,
        }
    }

    /// Default drag speed matching Dear ImGui heuristics when no speed or range is given.
    #[inline]
    pub const fn default_drag_speed(self) -> f64 {
        match self {
            Self::F32 | Self::F64 => 0.01,
            _ => 1.0,
        }
    }

    /// Returns the `ScalarKind` matching a `u8` discriminant, or `None` if invalid.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::S8),
            1 => Some(Self::U8),
            2 => Some(Self::S16),
            3 => Some(Self::U16),
            4 => Some(Self::S32),
            5 => Some(Self::U32),
            6 => Some(Self::S64),
            7 => Some(Self::U64),
            8 => Some(Self::F32),
            9 => Some(Self::F64),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// ScalarVal (tagged value across all 10 numeric types)
// ---------------------------------------------------------------------------

/// Tagged numeric scalar holding any of Dear ImGui's 10 `ImGuiDataType_` values.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ScalarVal {
    S8(i8),
    U8(u8),
    S16(i16),
    U16(u16),
    S32(i32),
    U32(u32),
    S64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

impl ScalarVal {
    /// Returns the [`ScalarKind`] discriminant of this value.
    #[inline]
    pub const fn kind(self) -> ScalarKind {
        match self {
            Self::S8(_) => ScalarKind::S8,
            Self::U8(_) => ScalarKind::U8,
            Self::S16(_) => ScalarKind::S16,
            Self::U16(_) => ScalarKind::U16,
            Self::S32(_) => ScalarKind::S32,
            Self::U32(_) => ScalarKind::U32,
            Self::S64(_) => ScalarKind::S64,
            Self::U64(_) => ScalarKind::U64,
            Self::F32(_) => ScalarKind::F32,
            Self::F64(_) => ScalarKind::F64,
        }
    }

    /// Converts this value losslessly (except large `i64`/`u64`) to `f64`.
    #[inline]
    pub const fn to_f64(self) -> f64 {
        match self {
            Self::S8(v) => v as f64,
            Self::U8(v) => v as f64,
            Self::S16(v) => v as f64,
            Self::U16(v) => v as f64,
            Self::S32(v) => v as f64,
            Self::U32(v) => v as f64,
            Self::S64(v) => v as f64,
            Self::U64(v) => v as f64,
            Self::F32(v) => v as f64,
            Self::F64(v) => v,
        }
    }

    /// Converts this value to exact `i128` for integer kinds, or `None` for floats.
    #[inline]
    pub const fn as_i128_exact(self) -> Option<i128> {
        match self {
            Self::S8(v) => Some(v as i128),
            Self::U8(v) => Some(v as i128),
            Self::S16(v) => Some(v as i128),
            Self::U16(v) => Some(v as i128),
            Self::S32(v) => Some(v as i128),
            Self::U32(v) => Some(v as i128),
            Self::S64(v) => Some(v as i128),
            Self::U64(v) => Some(v as i128),
            Self::F32(_) | Self::F64(_) => None,
        }
    }

    /// Constructs a [`ScalarVal`] of `kind` from `f64`, rounding integers to nearest
    /// and clamping to `kind`'s finite representable range.
    ///
    /// `NaN` maps to `0` / `0.0` for integers and stays `NaN` for floats.
    #[inline]
    pub fn from_f64_clamped(kind: ScalarKind, v: f64) -> Self {
        match kind {
            ScalarKind::F32 => Self::F32(if v.is_nan() {
                f32::NAN
            } else {
                v.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32
            }),
            ScalarKind::F64 => Self::F64(v),
            _ => {
                if v.is_nan() {
                    return kind.zero();
                }
                let rounded = v.round();
                Self::from_f64_integer_clamped(kind, rounded)
            }
        }
    }

    /// Constructs a [`ScalarVal`] of `kind` from `f64`, truncating integers toward zero
    /// and clamping to `kind`'s representable range.
    #[inline]
    pub fn from_f64_trunc(kind: ScalarKind, v: f64) -> Self {
        match kind {
            ScalarKind::F32 => Self::F32(v as f32),
            ScalarKind::F64 => Self::F64(v),
            _ => {
                if v.is_nan() {
                    return kind.zero();
                }
                Self::from_f64_integer_clamped(kind, v.trunc())
            }
        }
    }

    /// Internal integer clamp helper carefully guarding `i64::MAX` / `u64::MAX` float
    /// rounding boundaries (since `i64::MAX as f64 == 2^63` and `u64::MAX as f64 == 2^64`).
    #[inline]
    fn from_f64_integer_clamped(kind: ScalarKind, v: f64) -> Self {
        match kind {
            ScalarKind::S8 => Self::S8(v.clamp(i8::MIN as f64, i8::MAX as f64) as i8),
            ScalarKind::U8 => Self::U8(v.clamp(0.0, u8::MAX as f64) as u8),
            ScalarKind::S16 => Self::S16(v.clamp(i16::MIN as f64, i16::MAX as f64) as i16),
            ScalarKind::U16 => Self::U16(v.clamp(0.0, u16::MAX as f64) as u16),
            ScalarKind::S32 => Self::S32(v.clamp(i32::MIN as f64, i32::MAX as f64) as i32),
            ScalarKind::U32 => Self::U32(v.clamp(0.0, u32::MAX as f64) as u32),
            ScalarKind::S64 => {
                // In Rust `as i64` saturates cleanly on float->int overflow in Rust 1.45+.
                if v <= i64::MIN as f64 {
                    Self::S64(i64::MIN)
                } else if v >= i64::MAX as f64 {
                    Self::S64(i64::MAX)
                } else {
                    Self::S64(v as i64)
                }
            }
            ScalarKind::U64 => {
                if v <= 0.0 {
                    Self::U64(0)
                } else if v >= u64::MAX as f64 {
                    Self::U64(u64::MAX)
                } else {
                    Self::U64(v as u64)
                }
            }
            ScalarKind::F32 | ScalarKind::F64 => unreachable!(),
        }
    }

    /// Constructs a [`ScalarVal`] of an integer `kind` from an exact `i128` with clamping.
    #[inline]
    pub fn from_i128_clamped(kind: ScalarKind, v: i128) -> Self {
        match kind {
            ScalarKind::S8 => Self::S8(v.clamp(i8::MIN as i128, i8::MAX as i128) as i8),
            ScalarKind::U8 => Self::U8(v.clamp(0, u8::MAX as i128) as u8),
            ScalarKind::S16 => Self::S16(v.clamp(i16::MIN as i128, i16::MAX as i128) as i16),
            ScalarKind::U16 => Self::U16(v.clamp(0, u16::MAX as i128) as u16),
            ScalarKind::S32 => Self::S32(v.clamp(i32::MIN as i128, i32::MAX as i128) as i32),
            ScalarKind::U32 => Self::U32(v.clamp(0, u32::MAX as i128) as u32),
            ScalarKind::S64 => Self::S64(v.clamp(i64::MIN as i128, i64::MAX as i128) as i64),
            ScalarKind::U64 => Self::U64(v.clamp(0, u64::MAX as i128) as u64),
            ScalarKind::F32 => Self::F32(v as f32),
            ScalarKind::F64 => Self::F64(v as f64),
        }
    }

    /// Converts this value into `target` [`ScalarKind`], clamping to `target`'s range.
    #[inline]
    pub fn cast_to(self, target: ScalarKind) -> Self {
        if self.kind() == target {
            return self;
        }
        if let Some(exact) = self.as_i128_exact() {
            return Self::from_i128_clamped(target, exact);
        }
        Self::from_f64_clamped(target, self.to_f64())
    }

    /// Returns `true` if this value is finite (always `true` for integers).
    #[inline]
    pub fn is_finite(self) -> bool {
        match self {
            Self::F32(v) => v.is_finite(),
            Self::F64(v) => v.is_finite(),
            _ => true,
        }
    }

    /// Returns `true` if this value is `NaN` (always `false` for integers).
    #[inline]
    pub fn is_nan(self) -> bool {
        match self {
            Self::F32(v) => v.is_nan(),
            Self::F64(v) => v.is_nan(),
            _ => false,
        }
    }

    /// Returns `true` if this value equals zero (including `-0.0`).
    #[inline]
    pub fn is_zero(self) -> bool {
        match self {
            Self::S8(v) => v == 0,
            Self::U8(v) => v == 0,
            Self::S16(v) => v == 0,
            Self::U16(v) => v == 0,
            Self::S32(v) => v == 0,
            Self::U32(v) => v == 0,
            Self::S64(v) => v == 0,
            Self::U64(v) => v == 0,
            Self::F32(v) => v == 0.0,
            Self::F64(v) => v == 0.0,
        }
    }

    /// Returns `true` if this value is strictly less than zero.
    #[inline]
    pub fn is_negative(self) -> bool {
        match self {
            Self::S8(v) => v < 0,
            Self::S16(v) => v < 0,
            Self::S32(v) => v < 0,
            Self::S64(v) => v < 0,
            Self::F32(v) => v < 0.0,
            Self::F64(v) => v < 0.0,
            Self::U8(_) | Self::U16(_) | Self::U32(_) | Self::U64(_) => false,
        }
    }

    /// Saturating absolute value. Unsigned values are returned unchanged.
    #[inline]
    pub fn abs(self) -> Self {
        match self {
            Self::S8(v) => Self::S8(v.saturating_abs()),
            Self::S16(v) => Self::S16(v.saturating_abs()),
            Self::S32(v) => Self::S32(v.saturating_abs()),
            Self::S64(v) => Self::S64(v.saturating_abs()),
            Self::F32(v) => Self::F32(v.abs()),
            Self::F64(v) => Self::F64(v.abs()),
            u @ (Self::U8(_) | Self::U16(_) | Self::U32(_) | Self::U64(_)) => u,
        }
    }

    /// Saturating negation for signed types; returns `0` for non-zero unsigned values.
    #[inline]
    pub fn saturating_neg(self) -> Self {
        match self {
            Self::S8(v) => Self::S8(v.saturating_neg()),
            Self::S16(v) => Self::S16(v.saturating_neg()),
            Self::S32(v) => Self::S32(v.saturating_neg()),
            Self::S64(v) => Self::S64(v.saturating_neg()),
            Self::F32(v) => Self::F32(-v),
            Self::F64(v) => Self::F64(-v),
            Self::U8(_) => Self::U8(0),
            Self::U16(_) => Self::U16(0),
            Self::U32(_) => Self::U32(0),
            Self::U64(_) => Self::U64(0),
        }
    }

    /// Exact comparison matching Dear ImGui's `DataTypeCompare`.
    ///
    /// Integer-to-integer comparisons use exact `i128` arithmetic (no `i64`/`u64`
    /// precision loss). Float comparisons return `None` when either operand is `NaN`.
    #[inline]
    pub fn compare(self, other: Self) -> Option<Ordering> {
        data_type_compare(self, other)
    }

    /// Clamps `self` to `[min, max]` preserving `self.kind()` and exact integer ordering.
    #[inline]
    pub fn clamp_to(self, min: Self, max: Self) -> Self {
        data_type_clamp(self, min, max)
    }

    /// Wraps `self` into `[min, max]` preserving `self.kind()`.
    #[inline]
    pub fn wrap_to(self, min: Self, max: Self) -> Self {
        data_type_wrap(self, min, max)
    }

    /// Applies an overflow-safe arithmetic step (`Add` or `Sub`).
    #[inline]
    pub fn apply_op(self, op: ScalarOp, rhs: Self) -> Self {
        data_type_apply_op(self.kind(), op, self, rhs)
    }

    /// Clamps or wraps `self` against `(min, max)` according to `flags`.
    #[inline]
    pub fn apply_clamp_flags(self, min: Self, max: Self, flags: ClampFlags) -> Self {
        data_type_clamp_ex(self, min, max, flags)
    }
}

// ---------------------------------------------------------------------------
// ClampFlags (matching ImGuiSliderFlags_ bit positions)
// ---------------------------------------------------------------------------

/// Behavior flags controlling clamping, rounding, wrapping, and scaling curves.
///
/// Bit positions match Dear ImGui's `ImGuiSliderFlags_` enum directly so flags can be
/// passed through with zero remapping.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClampFlags(u32);

impl ClampFlags {
    /// No special clamping, rounding, wrapping, or logarithmic scaling behavior.
    pub const NONE: Self = Self(0);

    /// Make widget logarithmic (linear near zero).
    /// Matches `ImGuiSliderFlags_Logarithmic` (`1 << 5`).
    pub const LOGARITHMIC: Self = Self(1 << 5);

    /// Disable rounding numeric value to match the display format precision.
    /// Matches `ImGuiSliderFlags_NoRoundToFormat` (`1 << 6`).
    pub const NO_ROUND_TO_FORMAT: Self = Self(1 << 6);

    /// Disable turning a slider/drag into a text input box via Ctrl+Click.
    /// Matches `ImGuiSliderFlags_NoInput` (`1 << 7`).
    pub const NO_INPUT: Self = Self(1 << 7);

    /// Wrap value around from `v_max` to `v_min` (and vice versa) when dragging/stepping.
    /// Matches `ImGuiSliderFlags_WrapAround` (`1 << 8`).
    pub const WRAP_AROUND: Self = Self(1 << 8);

    /// Clamp values entered via direct text input to `[v_min, v_max]`.
    /// Matches `ImGuiSliderFlags_ClampOnInput` (`1 << 9`).
    pub const CLAMP_ON_INPUT: Self = Self(1 << 9);

    /// Clamp value to `v_min` even when `v_min == v_max`.
    /// Matches `ImGuiSliderFlags_ClampZeroRange` (`1 << 10`).
    pub const CLAMP_ZERO_RANGE: Self = Self(1 << 10);

    /// Combine [`Self::CLAMP_ON_INPUT`] and [`Self::CLAMP_ZERO_RANGE`].
    /// Matches `ImGuiSliderFlags_AlwaysClamp`.
    pub const ALWAYS_CLAMP: Self = Self(Self::CLAMP_ON_INPUT.0 | Self::CLAMP_ZERO_RANGE.0);

    /// Mask of all recognized flag bits.
    const KNOWN_BITS: u32 = Self::LOGARITHMIC.0
        | Self::NO_ROUND_TO_FORMAT.0
        | Self::NO_INPUT.0
        | Self::WRAP_AROUND.0
        | Self::CLAMP_ON_INPUT.0
        | Self::CLAMP_ZERO_RANGE.0;

    /// Returns an empty flag set (`NONE`).
    #[inline]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Returns raw flag bits.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Constructs flags keeping only recognized bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::KNOWN_BITS)
    }

    /// Constructs flags only if all set bits are recognized.
    #[inline]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::KNOWN_BITS == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }

    /// Returns `true` if no bits are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if every bit in `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if any bit in `other` is set in `self`.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns the union (`self | other`).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns the intersection (`self & other`).
    #[inline]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Inserts all bits in `other`.
    #[inline]
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Clears all bits in `other`.
    #[inline]
    pub const fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Sets or clears all bits in `other` according to `enabled`.
    #[inline]
    pub const fn set(&mut self, other: Self, enabled: bool) {
        if enabled {
            self.insert(other);
        } else {
            self.remove(other);
        }
    }

    /// Returns `true` if [`Self::LOGARITHMIC`] is set.
    #[inline]
    pub const fn is_logarithmic(self) -> bool {
        self.contains(Self::LOGARITHMIC)
    }

    /// Returns `true` if rounding to format is enabled (`!NO_ROUND_TO_FORMAT`).
    #[inline]
    pub const fn should_round_to_format(self) -> bool {
        !self.contains(Self::NO_ROUND_TO_FORMAT)
    }

    /// Returns `true` if [`Self::WRAP_AROUND`] is set.
    #[inline]
    pub const fn is_wrap_around(self) -> bool {
        self.contains(Self::WRAP_AROUND)
    }

    /// Returns `true` if [`Self::CLAMP_ON_INPUT`] is set.
    #[inline]
    pub const fn should_clamp_on_input(self) -> bool {
        self.contains(Self::CLAMP_ON_INPUT)
    }

    /// Returns `true` if [`Self::CLAMP_ZERO_RANGE`] is set.
    #[inline]
    pub const fn should_clamp_zero_range(self) -> bool {
        self.contains(Self::CLAMP_ZERO_RANGE)
    }

    /// Returns `true` if both `CLAMP_ON_INPUT` and `CLAMP_ZERO_RANGE` are set.
    #[inline]
    pub const fn is_always_clamp(self) -> bool {
        self.contains(Self::ALWAYS_CLAMP)
    }
}

impl BitOr for ClampFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for ClampFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for ClampFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for ClampFlags {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for ClampFlags {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for ClampFlags {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for ClampFlags {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self((!self.0) & Self::KNOWN_BITS)
    }
}

// ---------------------------------------------------------------------------
// SliderCurve & SliderScaleParams
// ---------------------------------------------------------------------------

/// Mapping curve between scalar values and normalized slider ratios `t` in `[0.0, 1.0]`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum SliderCurve {
    /// Linear mapping (`t = (v - v_min) / (v_max - v_min)`).
    #[default]
    Linear,
    /// Logarithmic mapping matching `ImGuiSliderFlags_Logarithmic`.
    ///
    /// - Strictly positive `[v_min, v_max]` (`v_min > 0`): exact `ln(v / v_min) / ln(v_max / v_min)`.
    /// - Strictly negative `[v_min, v_max]` (`v_max < 0`): exact mirrored log curve.
    /// - Zero-touching (`[0, v_max]` or `[v_min, 0]`): smooth bijective `log1p(|v| / eps)`
    ///   curve with exact endpoints (`0 -> 0`, `v_max -> 1`) and zero flat spot inside `(0, eps)`.
    /// - Zero-crossing (`v_min < 0 < v_max`): places `0` at Dear ImGui's linear zero-point
    ///   `(-v_min) / (v_max - v_min)` and applies the smooth `log1p` curve independently on
    ///   each side so the mapping is continuous, strictly monotonic, and invertible everywhere.
    Logarithmic {
        /// Positive transition epsilon near zero. Values `<= 0.0` or non-finite select
        /// the automatic epsilon derived from decimal precision (`0.1^precision` for
        /// floats, `1.0` for integers).
        zero_epsilon: f64,
    },
    /// Legacy Dear ImGui power-curve mapping (`t^exponent`).
    Power {
        /// Exponent `> 0.0`. Non-positive or non-finite exponents degrade to linear (`1.0`).
        exponent: f64,
    },
    /// Symmetric signed logarithmic curve (`symlog`) with a `C^1`-smooth linear region
    /// around `0.0` and logarithmic tails for `|v| > linear_threshold`.
    SymLog {
        /// Positive half-width of the linear region around zero. Values `<= 0.0` or
        /// non-finite select [`DEFAULT_SYMLOG_LINEAR_THRESHOLD`].
        linear_threshold: f64,
    },
}

impl SliderCurve {
    /// Creates a logarithmic curve with automatic precision-derived zero epsilon.
    #[inline]
    pub const fn logarithmic() -> Self {
        Self::Logarithmic { zero_epsilon: 0.0 }
    }

    /// Creates a logarithmic curve with an explicit positive zero-transition epsilon.
    #[inline]
    pub const fn logarithmic_with_epsilon(zero_epsilon: f64) -> Self {
        Self::Logarithmic { zero_epsilon }
    }

    /// Creates a legacy power curve with the given exponent.
    #[inline]
    pub const fn power(exponent: f64) -> Self {
        Self::Power { exponent }
    }

    /// Creates a `C^1` symmetric logarithmic curve with the given linear threshold.
    #[inline]
    pub const fn symlog(linear_threshold: f64) -> Self {
        Self::SymLog { linear_threshold }
    }

    /// Derives the curve implied by `flags` (`LOGARITHMIC` vs `Linear`).
    #[inline]
    pub const fn from_flags(flags: ClampFlags) -> Self {
        if flags.is_logarithmic() {
            Self::logarithmic()
        } else {
            Self::Linear
        }
    }

    /// Resolves effective curve when both an explicit `SliderCurve` and `ClampFlags` are supplied.
    ///
    /// If `self` is [`Self::Linear`] and `flags` contains [`ClampFlags::LOGARITHMIC`],
    /// promotes to [`Self::logarithmic()`].
    #[inline]
    pub const fn resolve_with_flags(self, flags: ClampFlags) -> Self {
        match self {
            Self::Linear if flags.is_logarithmic() => Self::logarithmic(),
            other => other,
        }
    }

    /// Returns `true` if this curve is [`Self::Linear`].
    #[inline]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::Linear)
    }

    /// Returns `true` if this curve is [`Self::Logarithmic`].
    #[inline]
    pub const fn is_logarithmic(self) -> bool {
        matches!(self, Self::Logarithmic { .. })
    }

    /// Returns the effective sanitized power exponent (`1.0` for non-power or invalid curves).
    #[inline]
    pub fn effective_exponent(self) -> f64 {
        match self {
            Self::Power { exponent } if exponent.is_finite() && exponent > 0.0 => exponent,
            _ => 1.0,
        }
    }
}

/// Optional fine-tuning parameters for [`value_to_ratio_with_params`] and
/// [`ratio_to_value_with_params`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SliderScaleParams {
    /// Decimal precision (e.g. `3` for `"%.3f"`), used to compute Dear ImGui's
    /// automatic logarithmic zero epsilon `0.1^precision` when `curve` specifies `0.0`.
    pub decimal_precision: i32,
    /// Optional half-size of the normalized zero snap deadzone (in ratio space `[0, 1]`)
    /// for zero-crossing logarithmic sliders. `0.0` disables the deadzone (matches drags).
    pub zero_deadzone_halfsize: f64,
    /// Clamp the resulting normalized ratio to `[0.0, 1.0]` in `value_to_ratio`.
    pub clamp_ratio: bool,
}

impl Default for SliderScaleParams {
    #[inline]
    fn default() -> Self {
        Self {
            decimal_precision: -1,
            zero_deadzone_halfsize: 0.0,
            clamp_ratio: true,
        }
    }
}

impl SliderScaleParams {
    /// Constructs default parameters using the given scalar kind's default decimal precision.
    #[inline]
    pub const fn for_kind(kind: ScalarKind) -> Self {
        Self {
            decimal_precision: kind.default_decimal_precision(),
            zero_deadzone_halfsize: 0.0,
            clamp_ratio: true,
        }
    }

    /// Constructs parameters extracting decimal precision from a printf format string.
    #[inline]
    pub fn from_format(kind: ScalarKind, format: &str) -> Self {
        let prec = parse_format_precision(format, kind.default_decimal_precision());
        Self {
            decimal_precision: prec,
            zero_deadzone_halfsize: 0.0,
            clamp_ratio: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Arithmetic Op (`ImGuiDataTypeApplyOp`) & overflow-safe integer math
// ---------------------------------------------------------------------------

/// Arithmetic operation supported by Dear ImGui's `DataTypeApplyOp`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    Add,
    Sub,
}

impl ScalarOp {
    /// Converts `'+'` / `'-'` into a [`ScalarOp`], matching Dear ImGui's C API.
    #[inline]
    pub const fn from_char(op: char) -> Option<Self> {
        match op {
            '+' => Some(Self::Add),
            '-' => Some(Self::Sub),
            _ => None,
        }
    }

    /// Returns the character representation (`'+'` or `'-'`).
    #[inline]
    pub const fn as_char(self) -> char {
        match self {
            Self::Add => '+',
            Self::Sub => '-',
        }
    }
}

/// Overflow-safe signed 64-bit addition saturating to `[i64::MIN, i64::MAX]`.
#[inline]
pub const fn overflow_safe_i64_add(lhs: i64, rhs: i64) -> i64 {
    lhs.saturating_add(rhs)
}

/// Overflow-safe signed 64-bit subtraction saturating to `[i64::MIN, i64::MAX]`.
#[inline]
pub const fn overflow_safe_i64_sub(lhs: i64, rhs: i64) -> i64 {
    lhs.saturating_sub(rhs)
}

/// Overflow-safe signed 64-bit multiplication saturating to `[i64::MIN, i64::MAX]`.
#[inline]
pub const fn overflow_safe_i64_mul(lhs: i64, rhs: i64) -> i64 {
    lhs.saturating_mul(rhs)
}

/// Overflow-safe signed 64-bit addition returning `(saturated_result, did_overflow)`.
#[inline]
pub const fn overflow_safe_i64_add_with_flag(lhs: i64, rhs: i64) -> (i64, bool) {
    match lhs.checked_add(rhs) {
        Some(v) => (v, false),
        None => {
            if rhs > 0 {
                (i64::MAX, true)
            } else {
                (i64::MIN, true)
            }
        }
    }
}

/// Overflow-safe signed 64-bit subtraction returning `(saturated_result, did_overflow)`.
#[inline]
pub const fn overflow_safe_i64_sub_with_flag(lhs: i64, rhs: i64) -> (i64, bool) {
    match lhs.checked_sub(rhs) {
        Some(v) => (v, false),
        None => {
            if rhs > 0 {
                (i64::MIN, true)
            } else {
                (i64::MAX, true)
            }
        }
    }
}

/// Exact port of Dear ImGui's `AddClampOverflow<ImS64>(a, b, mn, mx)`.
///
/// Computes `a + b` without overflowing and clamps the result to `[min, max]`.
/// If `min > max`, the bounds are ordered safely via `(min.min(max), min.max(max))`
/// or clamped to the full `i64` range — here `min` and `max` are normalized.
#[inline]
pub const fn overflow_safe_i64_add_clamped(a: i64, b: i64, min: i64, max: i64) -> i64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let wide = (a as i128) + (b as i128);
    if wide < lo as i128 {
        lo
    } else if wide > hi as i128 {
        hi
    } else {
        wide as i64
    }
}

/// Exact port of Dear ImGui's `SubClampOverflow<ImS64>(a, b, mn, mx)`.
///
/// Computes `a - b` without overflowing and clamps the result to `[min, max]`.
#[inline]
pub const fn overflow_safe_i64_sub_clamped(a: i64, b: i64, min: i64, max: i64) -> i64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let wide = (a as i128) - (b as i128);
    if wide < lo as i128 {
        lo
    } else if wide > hi as i128 {
        hi
    } else {
        wide as i64
    }
}

/// Overflow-safe unsigned 64-bit addition saturating to `u64::MAX`.
#[inline]
pub const fn overflow_safe_u64_add(lhs: u64, rhs: u64) -> u64 {
    lhs.saturating_add(rhs)
}

/// Overflow-safe unsigned 64-bit subtraction saturating to `0`.
#[inline]
pub const fn overflow_safe_u64_sub(lhs: u64, rhs: u64) -> u64 {
    lhs.saturating_sub(rhs)
}

/// Exact port of Dear ImGui's `AddClampOverflow<ImU64>(a, b, mn, mx)`.
#[inline]
pub const fn overflow_safe_u64_add_clamped(a: u64, b: u64, min: u64, max: u64) -> u64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let wide = (a as u128) + (b as u128);
    if wide < lo as u128 {
        lo
    } else if wide > hi as u128 {
        hi
    } else {
        wide as u64
    }
}

/// Exact port of Dear ImGui's `SubClampOverflow<ImU64>(a, b, mn, mx)`.
#[inline]
pub const fn overflow_safe_u64_sub_clamped(a: u64, b: u64, min: u64, max: u64) -> u64 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    if b > a {
        lo
    } else {
        let diff = a - b;
        if diff < lo {
            lo
        } else if diff > hi {
            hi
        } else {
            diff
        }
    }
}

/// Applies a signed `i64` delta to an unsigned `u64` base with saturation to `[0, u64::MAX]`.
///
/// Preserves full 64-bit precision across `i64::MIN` and `u64::MAX`.
#[inline]
pub const fn overflow_safe_u64_add_signed(base: u64, delta: i64) -> u64 {
    let wide = (base as i128) + (delta as i128);
    if wide <= 0 {
        0
    } else if wide >= u64::MAX as i128 {
        u64::MAX
    } else {
        wide as u64
    }
}

/// Applies an overflow-safe arithmetic operation matching Dear ImGui's `DataTypeApplyOp`.
///
/// Both operands are cast to `kind` before applying `op`. Integer operations saturate
/// instead of wrapping or panicking; floating-point operations preserve IEEE-754 semantics.
pub fn data_type_apply_op(kind: ScalarKind, op: ScalarOp, lhs: ScalarVal, rhs: ScalarVal) -> ScalarVal {
    let a = lhs.cast_to(kind);
    let b = rhs.cast_to(kind);
    match (a, b, op) {
        (ScalarVal::S8(x), ScalarVal::S8(y), ScalarOp::Add) => ScalarVal::S8(x.saturating_add(y)),
        (ScalarVal::S8(x), ScalarVal::S8(y), ScalarOp::Sub) => ScalarVal::S8(x.saturating_sub(y)),
        (ScalarVal::U8(x), ScalarVal::U8(y), ScalarOp::Add) => ScalarVal::U8(x.saturating_add(y)),
        (ScalarVal::U8(x), ScalarVal::U8(y), ScalarOp::Sub) => ScalarVal::U8(x.saturating_sub(y)),
        (ScalarVal::S16(x), ScalarVal::S16(y), ScalarOp::Add) => {
            ScalarVal::S16(x.saturating_add(y))
        }
        (ScalarVal::S16(x), ScalarVal::S16(y), ScalarOp::Sub) => {
            ScalarVal::S16(x.saturating_sub(y))
        }
        (ScalarVal::U16(x), ScalarVal::U16(y), ScalarOp::Add) => {
            ScalarVal::U16(x.saturating_add(y))
        }
        (ScalarVal::U16(x), ScalarVal::U16(y), ScalarOp::Sub) => {
            ScalarVal::U16(x.saturating_sub(y))
        }
        (ScalarVal::S32(x), ScalarVal::S32(y), ScalarOp::Add) => {
            ScalarVal::S32(x.saturating_add(y))
        }
        (ScalarVal::S32(x), ScalarVal::S32(y), ScalarOp::Sub) => {
            ScalarVal::S32(x.saturating_sub(y))
        }
        (ScalarVal::U32(x), ScalarVal::U32(y), ScalarOp::Add) => {
            ScalarVal::U32(x.saturating_add(y))
        }
        (ScalarVal::U32(x), ScalarVal::U32(y), ScalarOp::Sub) => {
            ScalarVal::U32(x.saturating_sub(y))
        }
        (ScalarVal::S64(x), ScalarVal::S64(y), ScalarOp::Add) => {
            ScalarVal::S64(overflow_safe_i64_add(x, y))
        }
        (ScalarVal::S64(x), ScalarVal::S64(y), ScalarOp::Sub) => {
            ScalarVal::S64(overflow_safe_i64_sub(x, y))
        }
        (ScalarVal::U64(x), ScalarVal::U64(y), ScalarOp::Add) => {
            ScalarVal::U64(overflow_safe_u64_add(x, y))
        }
        (ScalarVal::U64(x), ScalarVal::U64(y), ScalarOp::Sub) => {
            ScalarVal::U64(overflow_safe_u64_sub(x, y))
        }
        (ScalarVal::F32(x), ScalarVal::F32(y), ScalarOp::Add) => ScalarVal::F32(x + y),
        (ScalarVal::F32(x), ScalarVal::F32(y), ScalarOp::Sub) => ScalarVal::F32(x - y),
        (ScalarVal::F64(x), ScalarVal::F64(y), ScalarOp::Add) => ScalarVal::F64(x + y),
        (ScalarVal::F64(x), ScalarVal::F64(y), ScalarOp::Sub) => ScalarVal::F64(x - y),
        _ => unreachable!("both operands were cast to `kind`"),
    }
}

// ---------------------------------------------------------------------------
// Comparison, clamping, and wrap-around
// ---------------------------------------------------------------------------

/// Compares two [`ScalarVal`] instances matching Dear ImGui's `DataTypeCompare`.
///
/// Uses exact `i128` comparison when both operands are integers, and `f64::partial_cmp`
/// otherwise (returning `None` if either value is `NaN`).
#[inline]
pub fn data_type_compare(lhs: ScalarVal, rhs: ScalarVal) -> Option<Ordering> {
    if let (Some(a), Some(b)) = (lhs.as_i128_exact(), rhs.as_i128_exact()) {
        return Some(a.cmp(&b));
    }
    lhs.to_f64().partial_cmp(&rhs.to_f64())
}

/// Returns `true` if a `(v_min, v_max)` range should be clamped under `flags`.
///
/// Mirrors Dear ImGui's `is_clamped` rule:
/// `(v_min < v_max) || (v_min == v_max && flags.contains(ClampFlags::CLAMP_ZERO_RANGE))`.
#[inline]
pub fn is_range_clamped(v_min: ScalarVal, v_max: ScalarVal, flags: ClampFlags) -> bool {
    match data_type_compare(v_min, v_max) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => flags.should_clamp_zero_range(),
        _ => false,
    }
}

/// Clamps `value` to `[min, max]` matching Dear ImGui's `DataTypeClamp`.
///
/// If `min > max`, bounds are swapped safely before clamping. `NaN` values are
/// preserved untouched for floating-point kinds.
pub fn data_type_clamp(value: ScalarVal, min: ScalarVal, max: ScalarVal) -> ScalarVal {
    let kind = value.kind();
    let v_min = min.cast_to(kind);
    let v_max = max.cast_to(kind);

    if let (Some(v), Some(a), Some(b)) = (
        value.as_i128_exact(),
        v_min.as_i128_exact(),
        v_max.as_i128_exact(),
    ) {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        return ScalarVal::from_i128_clamped(kind, v.clamp(lo, hi));
    }

    match kind {
        ScalarKind::F32 => {
            let ScalarVal::F32(v) = value else {
                unreachable!()
            };
            if v.is_nan() {
                return value;
            }
            let a = v_min.to_f64() as f32;
            let b = v_max.to_f64() as f32;
            if a.is_nan() || b.is_nan() {
                return value;
            }
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            ScalarVal::F32(v.clamp(lo, hi))
        }
        ScalarKind::F64 => {
            let ScalarVal::F64(v) = value else {
                unreachable!()
            };
            if v.is_nan() {
                return value;
            }
            let a = v_min.to_f64();
            let b = v_max.to_f64();
            if a.is_nan() || b.is_nan() {
                return value;
            }
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            ScalarVal::F64(v.clamp(lo, hi))
        }
        _ => unreachable!(),
    }
}

/// Wraps a signed 64-bit integer into the closed range `[v_min, v_max]`.
///
/// Uses `i128` arithmetic so even `[i64::MIN, i64::MAX]` never overflows.
/// If `v_min == v_max`, returns `v_min`. If `v_min > v_max`, swaps the bounds first.
#[inline]
pub const fn wrap_i64(v: i64, v_min: i64, v_max: i64) -> i64 {
    let (lo, hi) = if v_min <= v_max {
        (v_min, v_max)
    } else {
        (v_max, v_min)
    };
    if lo == hi {
        return lo;
    }
    let span = (hi as i128) - (lo as i128) + 1;
    let offset = (v as i128) - (lo as i128);
    let wrapped = offset.rem_euclid(span);
    ((lo as i128) + wrapped) as i64
}

/// Wraps an unsigned 64-bit integer into the closed range `[v_min, v_max]`.
///
/// Uses `u128`/`i128` arithmetic so even `[0, u64::MAX]` never overflows.
#[inline]
pub const fn wrap_u64(v: u64, v_min: u64, v_max: u64) -> u64 {
    let (lo, hi) = if v_min <= v_max {
        (v_min, v_max)
    } else {
        (v_max, v_min)
    };
    if lo == hi {
        return lo;
    }
    let span = (hi as u128) - (lo as u128) + 1;
    let wrapped = if v >= lo {
        ((v as u128) - (lo as u128)) % span
    } else {
        let under = (lo as u128) - (v as u128);
        let rem = under % span;
        if rem == 0 { 0 } else { span - rem }
    };
    ((lo as u128) + wrapped) as u64
}

/// Wraps a floating-point value into `[v_min, v_max]` using positive modulo.
///
/// Unlike integer wrap (closed discrete steps `span = max - min + 1`), continuous
/// float wrap uses period `max - min`, returning `v_min` when `v_min == v_max` and
/// preserving non-finite values unchanged.
#[inline]
pub fn wrap_f64(v: f64, v_min: f64, v_max: f64) -> f64 {
    if !v.is_finite() || !v_min.is_finite() || !v_max.is_finite() {
        return v;
    }
    let (lo, hi) = if v_min <= v_max {
        (v_min, v_max)
    } else {
        (v_max, v_min)
    };
    let span = hi - lo;
    if span <= 0.0 || !span.is_finite() {
        return lo;
    }
    let mut rem = (v - lo).rem_euclid(span);
    // Avoid producing -0.0 or drifting past `hi` due to rounding on tiny negative inputs.
    if rem == 0.0 || rem >= span {
        rem = 0.0;
    }
    normalize_signed_zero_f64(lo + rem)
}

/// Wraps `value` into `[min, max]` preserving `value.kind()`.
pub fn data_type_wrap(value: ScalarVal, min: ScalarVal, max: ScalarVal) -> ScalarVal {
    let kind = value.kind();
    let v_min = min.cast_to(kind);
    let v_max = max.cast_to(kind);

    match kind {
        ScalarKind::S8 | ScalarKind::S16 | ScalarKind::S32 | ScalarKind::S64 => {
            let v = value.as_i128_exact().unwrap_or(0) as i64;
            let a = v_min.as_i128_exact().unwrap_or(0) as i64;
            let b = v_max.as_i128_exact().unwrap_or(0) as i64;
            ScalarVal::from_i128_clamped(kind, wrap_i64(v, a, b) as i128)
        }
        ScalarKind::U8 | ScalarKind::U16 | ScalarKind::U32 | ScalarKind::U64 => {
            let v = value.as_i128_exact().unwrap_or(0) as u64;
            let a = v_min.as_i128_exact().unwrap_or(0) as u64;
            let b = v_max.as_i128_exact().unwrap_or(0) as u64;
            ScalarVal::from_i128_clamped(kind, wrap_u64(v, a, b) as i128)
        }
        ScalarKind::F32 => {
            let v = value.to_f64();
            let a = v_min.to_f64();
            let b = v_max.to_f64();
            if !v.is_finite() {
                value
            } else {
                ScalarVal::F32(wrap_f64(v, a, b) as f32)
            }
        }
        ScalarKind::F64 => {
            let v = value.to_f64();
            let a = v_min.to_f64();
            let b = v_max.to_f64();
            ScalarVal::F64(wrap_f64(v, a, b))
        }
    }
}

/// Applies clamping or wrapping against `(min, max)` according to `flags`.
///
/// - When `min < max` and `flags.is_wrap_around()` is set: wraps into `[min, max]`.
/// - When `min < max` otherwise: clamps to `[min, max]`.
/// - When `min == max` and `flags.should_clamp_zero_range()` is set: clamps to `min`.
/// - Otherwise returns `value` unchanged (unbounded).
#[inline]
pub fn data_type_clamp_ex(
    value: ScalarVal,
    min: ScalarVal,
    max: ScalarVal,
    flags: ClampFlags,
) -> ScalarVal {
    if !is_range_clamped(min, max, flags) {
        return value;
    }
    if flags.is_wrap_around() && data_type_compare(min, max) == Some(Ordering::Less) {
        data_type_wrap(value, min, max)
    } else {
        data_type_clamp(value, min, max)
    }
}

/// Clamps `value` after direct text input only if [`ClampFlags::CLAMP_ON_INPUT`] is set
/// (or [`ClampFlags::CLAMP_ZERO_RANGE`] on a zero-width range).
#[inline]
pub fn clamp_scalar_on_input(
    value: ScalarVal,
    v_min: ScalarVal,
    v_max: ScalarVal,
    flags: ClampFlags,
) -> ScalarVal {
    match data_type_compare(v_min, v_max) {
        Some(Ordering::Less) if flags.should_clamp_on_input() => {
            data_type_clamp(value, v_min, v_max)
        }
        Some(Ordering::Equal) if flags.should_clamp_zero_range() => v_min.cast_to(value.kind()),
        _ => value,
    }
}

// ---------------------------------------------------------------------------
// ScaleRatioFromValueT (`value_to_ratio`) & ScaleValueFromRatioT (`ratio_to_value`)
// ---------------------------------------------------------------------------

/// Normalizes `-0.0` to `+0.0`.
#[inline]
pub fn normalize_signed_zero_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Resolves the logarithmic zero-transition epsilon matching Dear ImGui's rule.
#[inline]
fn resolve_log_epsilon(
    kind: ScalarKind,
    custom_eps: f64,
    decimal_precision: i32,
) -> f64 {
    if custom_eps.is_finite() && custom_eps > 0.0 {
        return custom_eps;
    }
    if kind.is_integer() {
        return 1.0;
    }
    if decimal_precision >= 0 {
        let p = decimal_precision.min(MAX_DECIMAL_PRECISION);
        return 0.1_f64.powi(p);
    }
    match kind {
        ScalarKind::F32 => DEFAULT_LOG_ZERO_EPSILON_F32,
        ScalarKind::F64 => DEFAULT_LOG_ZERO_EPSILON_F64,
        _ => 1.0,
    }
}

/// Resolves the positive linear threshold for [`SliderCurve::SymLog`].
#[inline]
fn resolve_symlog_threshold(threshold: f64) -> f64 {
    if threshold.is_finite() && threshold > 0.0 {
        threshold
    } else {
        DEFAULT_SYMLOG_LINEAR_THRESHOLD
    }
}

/// Forward `C^1`-smooth symmetric log transform: linear on `[-t, t]`, log outside.
#[inline]
fn symlog_fwd(v: f64, threshold: f64) -> f64 {
    let av = v.abs();
    if av <= threshold {
        v / threshold
    } else {
        v.signum() * (1.0 + (av / threshold).ln())
    }
}

/// Exact inverse of [`symlog_fwd`].
#[inline]
fn symlog_inv(y: f64, threshold: f64) -> f64 {
    let ay = y.abs();
    if ay <= 1.0 {
        y * threshold
    } else {
        y.signum() * threshold * (ay - 1.0).exp()
    }
}

/// Smooth bijective logarithmic mapping on `[0.0, hi]` where `hi > 0.0`.
#[inline]
fn log_zero_to_pos_fwd(v: f64, hi: f64, eps: f64) -> f64 {
    if v <= 0.0 {
        return 0.0;
    }
    if v >= hi {
        return 1.0;
    }
    let denom = (hi / eps).ln_1p();
    if !denom.is_finite() || denom <= 0.0 {
        return v / hi;
    }
    ((v / eps).ln_1p() / denom).clamp(0.0, 1.0)
}

/// Exact inverse of [`log_zero_to_pos_fwd`] on `[0.0, 1.0]`.
#[inline]
fn log_zero_to_pos_inv(t: f64, hi: f64, eps: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return hi;
    }
    let denom = (hi / eps).ln_1p();
    if !denom.is_finite() || denom <= 0.0 {
        return t * hi;
    }
    (eps * (t * denom).exp_m1()).clamp(0.0, hi)
}

/// Core `f64` implementation of Dear ImGui's `ScaleRatioFromValueT`.
///
/// Handles reversed ranges (`v_min > v_max`), degenerate ranges (`v_min == v_max`),
/// non-finite inputs, and all four [`SliderCurve`] variants.
pub fn value_to_ratio_f64_with_params(
    kind: ScalarKind,
    v: f64,
    v_min: f64,
    v_max: f64,
    curve: SliderCurve,
    flags: ClampFlags,
    params: SliderScaleParams,
) -> f64 {
    if !v_min.is_finite() || !v_max.is_finite() || v_min == v_max {
        return 0.0;
    }
    if v.is_nan() {
        return 0.0;
    }

    let is_reversed = v_min > v_max;
    let lo = if is_reversed { v_max } else { v_min };
    let hi = if is_reversed { v_min } else { v_max };
    let v_clamped = v.clamp(lo, hi);
    let effective_curve = curve.resolve_with_flags(flags);

    let raw_t = match effective_curve {
        SliderCurve::Linear => {
            let span = hi - lo;
            if span == 0.0 || !span.is_finite() {
                0.0
            } else {
                (v_clamped - lo) / span
            }
        }
        SliderCurve::Logarithmic { zero_epsilon } => {
            let eps = resolve_log_epsilon(kind, zero_epsilon, params.decimal_precision);
            let dz = params.zero_deadzone_halfsize.clamp(0.0, 0.499);
            if lo > 0.0 {
                // Strictly positive: exact ln(v / lo) / ln(hi / lo).
                let ln_span = (hi / lo).ln();
                if !ln_span.is_finite() || ln_span <= 0.0 {
                    (v_clamped - lo) / (hi - lo)
                } else {
                    (v_clamped / lo).ln() / ln_span
                }
            } else if hi < 0.0 {
                // Strictly negative: exact mirror.
                let ln_span = (lo / hi).ln();
                if !ln_span.is_finite() || ln_span <= 0.0 {
                    (v_clamped - lo) / (hi - lo)
                } else {
                    1.0 - (v_clamped / hi).ln() / ln_span
                }
            } else if lo == 0.0 {
                // Zero-touching positive [0, hi].
                log_zero_to_pos_fwd(v_clamped, hi, eps)
            } else if hi == 0.0 {
                // Zero-touching negative [lo, 0].
                1.0 - log_zero_to_pos_fwd(-v_clamped, -lo, eps)
            } else {
                // Zero-crossing [lo, hi] with lo < 0 < hi.
                let zero_center = (-lo) / (hi - lo);
                let snap_l = (zero_center - dz).max(0.0);
                let snap_r = (zero_center + dz).min(1.0);
                if v_clamped == 0.0 {
                    zero_center
                } else if v_clamped < 0.0 {
                    let frac = log_zero_to_pos_fwd(-v_clamped, -lo, eps);
                    snap_l * (1.0 - frac)
                } else {
                    let frac = log_zero_to_pos_fwd(v_clamped, hi, eps);
                    snap_r + (1.0 - snap_r) * frac
                }
            }
        }
        SliderCurve::Power { exponent } => {
            let p = if exponent.is_finite() && exponent > 0.0 {
                exponent
            } else {
                1.0
            };
            if (p - 1.0).abs() <= f64::EPSILON {
                (v_clamped - lo) / (hi - lo)
            } else if lo < 0.0 && hi > 0.0 {
                let zero_center = (-lo) / (hi - lo);
                if v_clamped == 0.0 {
                    zero_center
                } else if v_clamped < 0.0 {
                    let frac = (-v_clamped / -lo).clamp(0.0, 1.0).powf(1.0 / p);
                    zero_center * (1.0 - frac)
                } else {
                    let frac = (v_clamped / hi).clamp(0.0, 1.0).powf(1.0 / p);
                    zero_center + (1.0 - zero_center) * frac
                }
            } else {
                let norm = ((v_clamped - lo) / (hi - lo)).clamp(0.0, 1.0);
                norm.powf(1.0 / p)
            }
        }
        SliderCurve::SymLog { linear_threshold } => {
            let th = resolve_symlog_threshold(linear_threshold);
            let y_lo = symlog_fwd(lo, th);
            let y_hi = symlog_fwd(hi, th);
            let y_v = symlog_fwd(v_clamped, th);
            let y_span = y_hi - y_lo;
            if !y_span.is_finite() || y_span == 0.0 {
                0.0
            } else {
                (y_v - y_lo) / y_span
            }
        }
    };

    let oriented = if is_reversed { 1.0 - raw_t } else { raw_t };
    let final_t = if params.clamp_ratio {
        oriented.clamp(0.0, 1.0)
    } else {
        oriented
    };
    normalize_signed_zero_f64(final_t)
}

/// Core `f64` implementation of Dear ImGui's `ScaleValueFromRatioT`.
///
/// Handles reversed ranges (`v_min > v_max`), degenerate ranges (`v_min == v_max`),
/// non-finite ratios, and all four [`SliderCurve`] variants.
pub fn ratio_to_value_f64_with_params(
    kind: ScalarKind,
    ratio: f64,
    v_min: f64,
    v_max: f64,
    curve: SliderCurve,
    flags: ClampFlags,
    params: SliderScaleParams,
) -> f64 {
    if !v_min.is_finite() || !v_max.is_finite() || v_min == v_max {
        return v_min;
    }
    let is_reversed = v_min > v_max;
    let lo = if is_reversed { v_max } else { v_min };
    let hi = if is_reversed { v_min } else { v_max };

    if ratio.is_nan() {
        return v_min;
    }
    let t_clamped = ratio.clamp(0.0, 1.0);
    if t_clamped == 0.0 {
        return v_min;
    }
    if t_clamped == 1.0 {
        return v_max;
    }

    let t = if is_reversed {
        1.0 - t_clamped
    } else {
        t_clamped
    };
    let effective_curve = curve.resolve_with_flags(flags);

    let result = match effective_curve {
        SliderCurve::Linear => lo + (hi - lo) * t,
        SliderCurve::Logarithmic { zero_epsilon } => {
            let eps = resolve_log_epsilon(kind, zero_epsilon, params.decimal_precision);
            let dz = params.zero_deadzone_halfsize.clamp(0.0, 0.499);
            if lo > 0.0 {
                let ln_lo = lo.ln();
                let ln_hi = hi.ln();
                (ln_lo + (ln_hi - ln_lo) * t).exp()
            } else if hi < 0.0 {
                let ln_lo = (-lo).ln();
                let ln_hi = (-hi).ln();
                -(ln_lo + (ln_hi - ln_lo) * t).exp()
            } else if lo == 0.0 {
                log_zero_to_pos_inv(t, hi, eps)
            } else if hi == 0.0 {
                -log_zero_to_pos_inv(1.0 - t, -lo, eps)
            } else {
                let zero_center = (-lo) / (hi - lo);
                let snap_l = (zero_center - dz).max(0.0);
                let snap_r = (zero_center + dz).min(1.0);
                if t >= snap_l && t <= snap_r {
                    0.0
                } else if t < snap_l {
                    let frac = if snap_l > 0.0 {
                        (snap_l - t) / snap_l
                    } else {
                        0.0
                    };
                    -log_zero_to_pos_inv(frac, -lo, eps)
                } else {
                    let denom = 1.0 - snap_r;
                    let frac = if denom > 0.0 { (t - snap_r) / denom } else { 0.0 };
                    log_zero_to_pos_inv(frac, hi, eps)
                }
            }
        }
        SliderCurve::Power { exponent } => {
            let p = if exponent.is_finite() && exponent > 0.0 {
                exponent
            } else {
                1.0
            };
            if (p - 1.0).abs() <= f64::EPSILON {
                lo + (hi - lo) * t
            } else if lo < 0.0 && hi > 0.0 {
                let zero_center = (-lo) / (hi - lo);
                if t == zero_center {
                    0.0
                } else if t < zero_center {
                    let frac = ((zero_center - t) / zero_center).clamp(0.0, 1.0);
                    lo * frac.powf(p)
                } else {
                    let frac = ((t - zero_center) / (1.0 - zero_center)).clamp(0.0, 1.0);
                    hi * frac.powf(p)
                }
            } else {
                lo + (hi - lo) * t.powf(p)
            }
        }
        SliderCurve::SymLog { linear_threshold } => {
            let th = resolve_symlog_threshold(linear_threshold);
            let y_lo = symlog_fwd(lo, th);
            let y_hi = symlog_fwd(hi, th);
            symlog_inv(y_lo + (y_hi - y_lo) * t, th)
        }
    };

    normalize_signed_zero_f64(result.clamp(lo, hi))
}

/// Converts a typed scalar `value` in `[v_min, v_max]` to a normalized ratio in `[0.0, 1.0]`.
///
/// Matches Dear ImGui's `ScaleRatioFromValueT` across all 10 [`ScalarKind`] variants,
/// using exact `i128` offset arithmetic for linear integer ranges so narrow spans at
/// huge `i64`/`u64` magnitudes do not lose precision.
pub fn value_to_ratio_with_params(
    kind: ScalarKind,
    value: ScalarVal,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
    flags: ClampFlags,
    params: SliderScaleParams,
) -> f64 {
    let effective_curve = curve.resolve_with_flags(flags);

    // Exact i128 path for linear integer ranges preserves precision for narrow spans
    // inside extreme i64/u64 magnitudes (e.g. [1e18, 1e18 + 10]).
    if effective_curve.is_linear() && kind.is_integer() {
        let a_val = v_min.cast_to(kind);
        let b_val = v_max.cast_to(kind);
        let v_val = value.cast_to(kind);
        if let (Some(v), Some(a), Some(b)) = (
            v_val.as_i128_exact(),
            a_val.as_i128_exact(),
            b_val.as_i128_exact(),
        ) {
            if a == b {
                return 0.0;
            }
            let is_reversed = a > b;
            let (lo, hi) = if is_reversed { (b, a) } else { (a, b) };
            let vc = v.clamp(lo, hi);
            let span = (hi - lo) as f64;
            let raw_t = ((vc - lo) as f64) / span;
            let oriented = if is_reversed { 1.0 - raw_t } else { raw_t };
            let out = if params.clamp_ratio {
                oriented.clamp(0.0, 1.0)
            } else {
                oriented
            };
            return normalize_signed_zero_f64(out);
        }
    }

    value_to_ratio_f64_with_params(
        kind,
        value.cast_to(kind).to_f64(),
        v_min.cast_to(kind).to_f64(),
        v_max.cast_to(kind).to_f64(),
        effective_curve,
        flags,
        params,
    )
}

/// Converts a normalized ratio in `[0.0, 1.0]` back to a typed [`ScalarVal`].
///
/// Matches Dear ImGui's `ScaleValueFromRatioT` across all 10 [`ScalarKind`] variants,
/// using exact `i128` offset arithmetic for linear integer ranges and rounding to format
/// for floats when [`ClampFlags::NO_ROUND_TO_FORMAT`] is not set and `params.decimal_precision >= 0`.
pub fn ratio_to_value_with_params(
    kind: ScalarKind,
    ratio: f64,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
    flags: ClampFlags,
    params: SliderScaleParams,
) -> ScalarVal {
    let effective_curve = curve.resolve_with_flags(flags);
    let a_val = v_min.cast_to(kind);
    let b_val = v_max.cast_to(kind);

    if effective_curve.is_linear() && kind.is_integer() {
        if let (Some(a), Some(b)) = (a_val.as_i128_exact(), b_val.as_i128_exact()) {
            if a == b || ratio.is_nan() {
                return a_val;
            }
            let t_clamped = ratio.clamp(0.0, 1.0);
            if t_clamped == 0.0 {
                return a_val;
            }
            if t_clamped == 1.0 {
                return b_val;
            }
            let is_reversed = a > b;
            let (lo, hi) = if is_reversed { (b, a) } else { (a, b) };
            let t = if is_reversed {
                1.0 - t_clamped
            } else {
                t_clamped
            };
            let span_u128 = (hi - lo) as u128;
            let delta_f = (t * (span_u128 as f64)).round().clamp(0.0, span_u128 as f64);
            let delta = (delta_f as u128).min(span_u128);
            let out = lo + (delta as i128);
            return ScalarVal::from_i128_clamped(kind, out);
        }
    }

    let raw = ratio_to_value_f64_with_params(
        kind,
        ratio,
        a_val.to_f64(),
        b_val.to_f64(),
        effective_curve,
        flags,
        params,
    );

    if kind.is_float() {
        let mut v = raw;
        if flags.should_round_to_format() && params.decimal_precision >= 0 {
            v = round_f64_to_precision(v, params.decimal_precision);
            let lo = a_val.to_f64().min(b_val.to_f64());
            let hi = a_val.to_f64().max(b_val.to_f64());
            v = v.clamp(lo, hi);
        }
        return ScalarVal::from_f64_clamped(kind, normalize_signed_zero_f64(v));
    }

    // For non-linear integer curves, round to nearest integer and clamp to bounds.
    let lo_i = a_val.as_i128_exact().unwrap_or(0);
    let hi_i = b_val.as_i128_exact().unwrap_or(0);
    let (lo, hi) = if lo_i <= hi_i {
        (lo_i, hi_i)
    } else {
        (hi_i, lo_i)
    };
    let rounded = ScalarVal::from_f64_clamped(kind, raw);
    let clamped = rounded.as_i128_exact().unwrap_or(lo).clamp(lo, hi);
    ScalarVal::from_i128_clamped(kind, clamped)
}

/// Convenience wrapper for [`value_to_ratio_with_params`] using default parameters for `kind`.
#[inline]
pub fn value_to_ratio(
    kind: ScalarKind,
    value: ScalarVal,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
    flags: ClampFlags,
) -> f64 {
    value_to_ratio_with_params(
        kind,
        value,
        v_min,
        v_max,
        curve,
        flags,
        SliderScaleParams::for_kind(kind),
    )
}

/// Convenience wrapper for [`ratio_to_value_with_params`] using default parameters for `kind`.
///
/// Leaves floats unrounded unless [`ratio_to_value_with_params`] /
/// [`ratio_to_value_with_format`] is called with an explicit precision.
#[inline]
pub fn ratio_to_value(
    kind: ScalarKind,
    ratio: f64,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
    flags: ClampFlags,
) -> ScalarVal {
    let mut params = SliderScaleParams::for_kind(kind);
    params.decimal_precision = -1;
    ratio_to_value_with_params(kind, ratio, v_min, v_max, curve, flags, params)
}

/// Converts a normalized ratio back to a [`ScalarVal`], deriving rounding precision and
/// logarithmic epsilon from a printf `format` string.
#[inline]
pub fn ratio_to_value_with_format(
    kind: ScalarKind,
    ratio: f64,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
    flags: ClampFlags,
    format: &str,
) -> ScalarVal {
    let params = SliderScaleParams::from_format(kind, format);
    ratio_to_value_with_params(kind, ratio, v_min, v_max, curve, flags, params)
}

/// Shorthand `f32` version of [`value_to_ratio`].
#[inline]
pub fn value_to_ratio_f32(
    value: f32,
    v_min: f32,
    v_max: f32,
    curve: SliderCurve,
    flags: ClampFlags,
) -> f32 {
    value_to_ratio_f64_with_params(
        ScalarKind::F32,
        value as f64,
        v_min as f64,
        v_max as f64,
        curve,
        flags,
        SliderScaleParams::for_kind(ScalarKind::F32),
    ) as f32
}

/// Shorthand `f32` version of [`ratio_to_value`].
#[inline]
pub fn ratio_to_value_f32(
    ratio: f32,
    v_min: f32,
    v_max: f32,
    curve: SliderCurve,
    flags: ClampFlags,
) -> f32 {
    ratio_to_value_f64_with_params(
        ScalarKind::F32,
        ratio as f64,
        v_min as f64,
        v_max as f64,
        curve,
        flags,
        SliderScaleParams::for_kind(ScalarKind::F32),
    ) as f32
}

/// Shorthand `f64` version of [`value_to_ratio`].
#[inline]
pub fn value_to_ratio_f64(
    value: f64,
    v_min: f64,
    v_max: f64,
    curve: SliderCurve,
    flags: ClampFlags,
) -> f64 {
    value_to_ratio_f64_with_params(
        ScalarKind::F64,
        value,
        v_min,
        v_max,
        curve,
        flags,
        SliderScaleParams::for_kind(ScalarKind::F64),
    )
}

/// Shorthand `f64` version of [`ratio_to_value`].
#[inline]
pub fn ratio_to_value_f64(
    ratio: f64,
    v_min: f64,
    v_max: f64,
    curve: SliderCurve,
    flags: ClampFlags,
) -> f64 {
    ratio_to_value_f64_with_params(
        ScalarKind::F64,
        ratio,
        v_min,
        v_max,
        curve,
        flags,
        SliderScaleParams::for_kind(ScalarKind::F64),
    )
}

// ---------------------------------------------------------------------------
// Printf format precision parsing & RoundScalarWithFormatT
// ---------------------------------------------------------------------------

/// Classification of a printf conversion specifier relevant to numeric rounding.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrintfFloatStyle {
    /// No conversion specifier or non-numeric specifier found.
    None,
    /// Integer specifier (`%d`, `%i`, `%u`, `%o`, `%x`, `%X`).
    Integer,
    /// Fixed-point floating specifier (`%f`, `%F`).
    Fixed,
    /// Scientific notation specifier (`%e`, `%E`).
    Scientific,
    /// General shortest-representation specifier (`%g`, `%G`).
    General,
}

/// Parsed rounding metadata extracted from a Dear ImGui printf format string.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FormatFloatInfo {
    /// Conversion specifier style.
    pub style: PrintfFloatStyle,
    /// Explicit precision (digits after `.`), or `None` if omitted or dynamic (`.*`).
    pub explicit_precision: Option<i32>,
    /// True if dynamic precision (`.*`) was encountered.
    pub has_dynamic_precision: bool,
}

impl FormatFloatInfo {
    /// Empty descriptor representing an unparsed or non-floating format.
    pub const NONE: Self = Self {
        style: PrintfFloatStyle::None,
        explicit_precision: None,
        has_dynamic_precision: false,
    };

    /// Returns the effective decimal precision using C printf default `6` when a float
    /// conversion omits an explicit precision, or `default_precision` otherwise.
    #[inline]
    pub const fn effective_precision(self, default_precision: i32) -> i32 {
        if self.has_dynamic_precision {
            return default_precision;
        }
        match self.style {
            PrintfFloatStyle::Integer => 0,
            PrintfFloatStyle::Fixed | PrintfFloatStyle::Scientific | PrintfFloatStyle::General => {
                match self.explicit_precision {
                    Some(p) => p,
                    None => 6,
                }
            }
            PrintfFloatStyle::None => default_precision,
        }
    }
}

/// Parses the first unescaped printf conversion specifier in `format` to determine its
/// floating-point style and precision.
///
/// Correctly skips literal prefixes/suffixes, escaped `%%`, flags (`- + # 0` and space),
/// minimum field width, and length modifiers (`hh`, `h`, `ll`, `l`, `j`, `z`, `t`, `L`,
/// `q`, `I64`, `I32`, `I`).
pub fn parse_format_float_info(format: &str) -> FormatFloatInfo {
    let bytes = format.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return FormatFloatInfo::NONE;
        }
        // Escaped literal '%'
        if bytes[i] == b'%' {
            i += 1;
            continue;
        }

        // Flags
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }

        // Width (skip digits or dynamic '*')
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }

        // Precision
        let mut explicit_precision = None;
        let mut has_dynamic_precision = false;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                has_dynamic_precision = true;
                i += 1;
            } else {
                let mut p: i32 = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    let digit = (bytes[i] - b'0') as i32;
                    p = p.saturating_mul(10).saturating_add(digit).min(MAX_DECIMAL_PRECISION);
                    i += 1;
                }
                explicit_precision = Some(p);
            }
        }

        // Length modifiers
        if i < bytes.len() {
            match bytes[i] {
                b'h' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'h' {
                        i += 1;
                    }
                }
                b'l' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'l' {
                        i += 1;
                    }
                }
                b'I' => {
                    i += 1;
                    if i + 1 < bytes.len()
                        && ((bytes[i] == b'6' && bytes[i + 1] == b'4')
                            || (bytes[i] == b'3' && bytes[i + 1] == b'2'))
                    {
                        i += 2;
                    }
                }
                b'j' | b'z' | b't' | b'L' | b'q' => {
                    i += 1;
                }
                _ => {}
            }
        }

        if i >= bytes.len() {
            return FormatFloatInfo::NONE;
        }

        let style = match bytes[i] {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => PrintfFloatStyle::Integer,
            b'f' | b'F' => PrintfFloatStyle::Fixed,
            b'e' | b'E' => PrintfFloatStyle::Scientific,
            b'g' | b'G' => PrintfFloatStyle::General,
            _ => PrintfFloatStyle::None,
        };

        return FormatFloatInfo {
            style,
            explicit_precision,
            has_dynamic_precision,
        };
    }

    FormatFloatInfo::NONE
}

/// Port of Dear ImGui's `ImParseFormatPrecision(const char* fmt, int default_precision)`.
#[inline]
pub fn parse_format_precision(format: &str, default_precision: i32) -> i32 {
    let info = parse_format_float_info(format);
    if info.has_dynamic_precision || info.style == PrintfFloatStyle::None {
        return default_precision;
    }
    if info.style == PrintfFloatStyle::Integer {
        return 0;
    }
    info.explicit_precision.unwrap_or(6)
}

/// Returns `true` if `format` uses scientific notation (`%e` or `%E`).
#[inline]
pub fn format_is_scientific(format: &str) -> bool {
    parse_format_float_info(format).style == PrintfFloatStyle::Scientific
}

/// Rounds an `f64` to `precision` decimal digits after the decimal point.
///
/// Guards against overflow when `|value| * 10^precision` exceeds `f64::MAX` and
/// normalizes `-0.0` to `+0.0`. Negative `precision` leaves `value` unchanged.
#[inline]
pub fn round_f64_to_precision(value: f64, precision: i32) -> f64 {
    if !value.is_finite() || precision < 0 {
        return value;
    }
    let p = precision.min(MAX_DECIMAL_PRECISION);
    if p == 0 {
        return normalize_signed_zero_f64(value.round());
    }
    let scale = 10_f64.powi(p);
    let scaled = value * scale;
    if !scaled.is_finite() {
        return value;
    }
    normalize_signed_zero_f64(scaled.round() / scale)
}

/// Rounds an `f32` to `precision` decimal digits after the decimal point.
#[inline]
pub fn round_f32_to_precision(value: f32, precision: i32) -> f32 {
    if !value.is_finite() || precision < 0 {
        return value;
    }
    round_f64_to_precision(value as f64, precision) as f32
}

/// Rounds an `f64` to `sig_digits` significant base-10 digits (used for `%e`/`%g`).
#[inline]
pub fn round_f64_to_significant_digits(value: f64, sig_digits: i32) -> f64 {
    if !value.is_finite() || value == 0.0 || sig_digits <= 0 {
        return normalize_signed_zero_f64(value);
    }
    let digits = sig_digits.min(MAX_DECIMAL_PRECISION);
    let exp10 = value.abs().log10().floor() as i32;
    let shift = digits - 1 - exp10;
    if shift >= 0 {
        let scale = 10_f64.powi(shift.min(308));
        let scaled = value * scale;
        if !scaled.is_finite() {
            return value;
        }
        normalize_signed_zero_f64(scaled.round() / scale)
    } else {
        let scale = 10_f64.powi((-shift).min(308));
        let scaled = value / scale;
        if !scaled.is_finite() || scaled == 0.0 {
            return value;
        }
        normalize_signed_zero_f64(scaled.round() * scale)
    }
}

/// Port of Dear ImGui's `RoundScalarWithFormatT`.
///
/// - Integer kinds are returned unchanged.
/// - Non-finite values (`NaN`, `±inf`) and dynamic formats (`%.*f`) are returned unchanged.
/// - `%f`/`%F` rounds to `precision` fractional decimal digits (default `6`).
/// - `%e`/`%E` rounds to `precision + 1` significant digits.
/// - `%g`/`%G` rounds to `max(precision, 1)` significant digits.
pub fn round_scalar_to_format(kind: ScalarKind, value: ScalarVal, format: &str) -> ScalarVal {
    if kind.is_integer() {
        return value.cast_to(kind);
    }
    let v = value.to_f64();
    if !v.is_finite() || format.is_empty() {
        return value.cast_to(kind);
    }

    let info = parse_format_float_info(format);
    if info.has_dynamic_precision {
        return value.cast_to(kind);
    }

    let rounded = match info.style {
        PrintfFloatStyle::Fixed => {
            let p = info.explicit_precision.unwrap_or(6);
            round_f64_to_precision(v, p)
        }
        PrintfFloatStyle::Scientific => {
            let p = info.explicit_precision.unwrap_or(6);
            round_f64_to_significant_digits(v, p.saturating_add(1))
        }
        PrintfFloatStyle::General => {
            let p = info.explicit_precision.unwrap_or(6).max(1);
            round_f64_to_significant_digits(v, p)
        }
        PrintfFloatStyle::Integer | PrintfFloatStyle::None => v,
    };

    match kind {
        ScalarKind::F32 => ScalarVal::F32(normalize_signed_zero_f64(rounded) as f32),
        ScalarKind::F64 => ScalarVal::F64(normalize_signed_zero_f64(rounded)),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Safe stepping (`step_scalar_safe`) & step snapping
// ---------------------------------------------------------------------------

/// Steps `value` by `step` using overflow-safe arithmetic and optional bounds clamping/wrapping.
///
/// Matches Dear ImGui's `InputScalar` `+/-` button stepping across all 10 numeric types.
/// If `v_min` and `v_max` are both `Some`, clamping or [`ClampFlags::WRAP_AROUND`] is
/// applied according to `flags`.
pub fn step_scalar_safe(
    kind: ScalarKind,
    value: ScalarVal,
    op: ScalarOp,
    step: ScalarVal,
    v_min: Option<ScalarVal>,
    v_max: Option<ScalarVal>,
    flags: ClampFlags,
) -> ScalarVal {
    let base = value.cast_to(kind);
    let delta = step.cast_to(kind);

    if kind.is_float() && !base.is_finite() {
        return base;
    }

    let stepped = if flags.is_wrap_around() {
        if let (Some(mn), Some(mx)) = (v_min, v_max) {
            let lo_v = mn.cast_to(kind);
            let hi_v = mx.cast_to(kind);
            if data_type_compare(lo_v, hi_v) == Some(Ordering::Less) {
                return step_with_wrap(kind, base, op, delta, lo_v, hi_v);
            }
        }
        data_type_apply_op(kind, op, base, delta)
    } else {
        data_type_apply_op(kind, op, base, delta)
    };

    let result = match (v_min, v_max) {
        (Some(mn), Some(mx)) => data_type_clamp_ex(stepped, mn, mx, flags),
        (Some(mn), None) => {
            if data_type_compare(stepped, mn) == Some(Ordering::Less) {
                mn.cast_to(kind)
            } else {
                stepped
            }
        }
        (None, Some(mx)) => {
            if data_type_compare(stepped, mx) == Some(Ordering::Greater) {
                mx.cast_to(kind)
            } else {
                stepped
            }
        }
        (None, None) => stepped,
    };

    if kind.is_float() {
        ScalarVal::from_f64_clamped(kind, normalize_signed_zero_f64(result.to_f64()))
    } else {
        result
    }
}

/// Internal wrap-aware step helper using `i128` for integers so stepping `i8::MAX + 1`
/// wraps cleanly to `i8::MIN` instead of saturating before wrap!
fn step_with_wrap(
    kind: ScalarKind,
    base: ScalarVal,
    op: ScalarOp,
    delta: ScalarVal,
    v_min: ScalarVal,
    v_max: ScalarVal,
) -> ScalarVal {
    if kind.is_integer() {
        let a = base.as_i128_exact().unwrap_or(0);
        let b = delta.as_i128_exact().unwrap_or(0);
        let lo = v_min.as_i128_exact().unwrap_or(0);
        let hi = v_max.as_i128_exact().unwrap_or(0);
        let span = (hi - lo) + 1;
        let raw = match op {
            ScalarOp::Add => a + b,
            ScalarOp::Sub => a - b,
        };
        let wrapped = lo + (raw - lo).rem_euclid(span);
        return ScalarVal::from_i128_clamped(kind, wrapped);
    }

    let stepped = match op {
        ScalarOp::Add => base.to_f64() + delta.to_f64(),
        ScalarOp::Sub => base.to_f64() - delta.to_f64(),
    };
    let wrapped = wrap_f64(stepped, v_min.to_f64(), v_max.to_f64());
    match kind {
        ScalarKind::F32 => ScalarVal::F32(wrapped as f32),
        ScalarKind::F64 => ScalarVal::F64(wrapped),
        _ => unreachable!(),
    }
}

/// Steps `value` safely and rounds floating-point results to `format` unless
/// [`ClampFlags::NO_ROUND_TO_FORMAT`] is set.
pub fn step_scalar_safe_with_format(
    kind: ScalarKind,
    value: ScalarVal,
    op: ScalarOp,
    step: ScalarVal,
    v_min: Option<ScalarVal>,
    v_max: Option<ScalarVal>,
    flags: ClampFlags,
    format: &str,
) -> ScalarVal {
    let stepped = step_scalar_safe(kind, value, op, step, v_min, v_max, flags);
    if kind.is_float() && flags.should_round_to_format() {
        let rounded = round_scalar_to_format(kind, stepped, format);
        if let (Some(mn), Some(mx)) = (v_min, v_max) {
            return data_type_clamp_ex(rounded, mn, mx, flags);
        }
        return rounded;
    }
    stepped
}

/// Snaps an `f64` value to the nearest multiple of `step` relative to `origin`.
///
/// Returns `value` unchanged when `step <= 0.0` or any input is non-finite.
#[inline]
pub fn snap_to_step(value: f64, step: f64, origin: f64) -> f64 {
    if !value.is_finite() || !step.is_finite() || !origin.is_finite() || step <= 0.0 {
        return value;
    }
    let idx = ((value - origin) / step).round();
    normalize_signed_zero_f64(origin + idx * step)
}

/// Snaps a [`ScalarVal`] to the nearest multiple of `step` relative to `origin`.
pub fn snap_scalar_to_step(value: ScalarVal, step: ScalarVal, origin: ScalarVal) -> ScalarVal {
    let kind = value.kind();
    let v = value.cast_to(kind);
    let s = step.cast_to(kind);
    let o = origin.cast_to(kind);

    if let (Some(vi), Some(si), Some(oi)) = (
        v.as_i128_exact(),
        s.as_i128_exact(),
        o.as_i128_exact(),
    ) {
        if si <= 0 {
            return v;
        }
        let rel = vi - oi;
        let half = si / 2;
        let q = if rel >= 0 {
            (rel + half) / si
        } else {
            (rel - half) / si
        };
        return ScalarVal::from_i128_clamped(kind, oi + q * si);
    }

    ScalarVal::from_f64_clamped(kind, snap_to_step(v.to_f64(), s.to_f64(), o.to_f64()))
}

// ---------------------------------------------------------------------------
// Drag delta conversion (`DragBehaviorT`)
// ---------------------------------------------------------------------------

/// Speed modifier active during a drag gesture (Shift/Alt in Dear ImGui).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DragModifier {
    #[default]
    Normal,
    Slow,
    Fast,
}

/// Configuration for [`drag_delta_to_value`], mirroring Dear ImGui's `DragBehaviorT` parameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DragConfig {
    /// Numeric type of the dragged scalar.
    pub kind: ScalarKind,
    /// Value change per pixel of mouse movement. `<= 0.0` triggers automatic computation
    /// via [`compute_auto_drag_speed`].
    pub v_speed: f64,
    /// Minimum bound (`v_min >= v_max` means unbounded unless `CLAMP_ZERO_RANGE` is set).
    pub v_min: ScalarVal,
    /// Maximum bound.
    pub v_max: ScalarVal,
    /// Clamping, wrapping, rounding, and logarithmic curve flags.
    pub flags: ClampFlags,
    /// Value-to-ratio mapping curve.
    pub curve: SliderCurve,
    /// Optional explicit decimal precision for float rounding; `None` disables format rounding.
    pub format_precision: Option<i32>,
    /// Optional pixel span across `[v_min, v_max]` for bounded logarithmic drags.
    pub log_pixel_span: f64,
    /// Speed multiplier when [`DragModifier::Slow`] is active.
    pub slow_multiplier: f64,
    /// Speed multiplier when [`DragModifier::Fast`] is active.
    pub fast_multiplier: f64,
    /// Currently active speed modifier.
    pub modifier: DragModifier,
}

impl DragConfig {
    /// Builds a default unbounded linear drag configuration for `kind`.
    pub fn new(kind: ScalarKind, v_speed: f64) -> Self {
        Self {
            kind,
            v_speed,
            v_min: kind.zero(),
            v_max: kind.zero(),
            flags: ClampFlags::NONE,
            curve: SliderCurve::Linear,
            format_precision: if kind.is_float() {
                Some(kind.default_decimal_precision())
            } else {
                None
            },
            log_pixel_span: DEFAULT_LOG_DRAG_PIXEL_SPAN,
            slow_multiplier: DEFAULT_DRAG_SLOW_MULTIPLIER,
            fast_multiplier: DEFAULT_DRAG_FAST_MULTIPLIER,
            modifier: DragModifier::Normal,
        }
    }

    /// Sets explicit min/max bounds.
    #[inline]
    pub fn with_bounds(mut self, v_min: ScalarVal, v_max: ScalarVal) -> Self {
        self.v_min = v_min;
        self.v_max = v_max;
        self
    }

    /// Sets [`ClampFlags`].
    #[inline]
    pub fn with_flags(mut self, flags: ClampFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Sets [`SliderCurve`].
    #[inline]
    pub fn with_curve(mut self, curve: SliderCurve) -> Self {
        self.curve = curve;
        self
    }

    /// Derives `format_precision` from a printf format string.
    #[inline]
    pub fn with_format(mut self, format: &str) -> Self {
        if self.kind.is_float() {
            let info = parse_format_float_info(format);
            self.format_precision = if info.has_dynamic_precision
                || info.style == PrintfFloatStyle::None
            {
                None
            } else {
                Some(info.effective_precision(self.kind.default_decimal_precision()))
            };
        } else {
            self.format_precision = None;
        }
        self
    }

    /// Sets the active speed modifier.
    #[inline]
    pub fn with_modifier(mut self, modifier: DragModifier) -> Self {
        self.modifier = modifier;
        self
    }

    /// Computes the effective speed multiplier for the current [`DragModifier`].
    #[inline]
    pub fn modifier_multiplier(&self) -> f64 {
        match self.modifier {
            DragModifier::Normal => 1.0,
            DragModifier::Slow => {
                if self.slow_multiplier.is_finite() && self.slow_multiplier > 0.0 {
                    self.slow_multiplier
                } else {
                    DEFAULT_DRAG_SLOW_MULTIPLIER
                }
            }
            DragModifier::Fast => {
                if self.fast_multiplier.is_finite() && self.fast_multiplier > 0.0 {
                    self.fast_multiplier
                } else {
                    DEFAULT_DRAG_FAST_MULTIPLIER
                }
            }
        }
    }

    /// Computes the effective drag speed per pixel including modifier scaling.
    #[inline]
    pub fn effective_speed(&self) -> f64 {
        let base = if self.v_speed.is_finite() && self.v_speed > 0.0 {
            self.v_speed
        } else {
            compute_auto_drag_speed(self.kind, self.v_min, self.v_max, self.curve)
        };
        base * self.modifier_multiplier()
    }
}

/// Persistent accumulator state mirroring Dear ImGui's `g.DragCurrentAccum`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DragAccumState {
    /// Accumulated sub-step or rounding-residual delta carried across frames.
    pub v_current_accum: f64,
    /// Set to `true` once any unapplied delta is accumulated.
    pub v_current_accum_dirty: bool,
    /// Last non-zero pixel delta processed.
    pub last_mouse_delta_px: f64,
}

impl DragAccumState {
    /// Creates a clean zeroed accumulator state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            v_current_accum: 0.0,
            v_current_accum_dirty: false,
            last_mouse_delta_px: 0.0,
        }
    }

    /// Resets the accumulator when a drag begins or ends.
    #[inline]
    pub fn reset(&mut self) {
        self.v_current_accum = 0.0;
        self.v_current_accum_dirty = false;
        self.last_mouse_delta_px = 0.0;
    }
}

/// Outcome returned by [`drag_delta_to_value`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DragStepResult {
    /// Updated scalar value.
    pub value: ScalarVal,
    /// `true` if `value` differs from the input `current`.
    pub changed: bool,
    /// `true` if bounds clamping took effect.
    pub clamped: bool,
    /// `true` if [`ClampFlags::WRAP_AROUND`] wrapped the value across a bound.
    pub wrapped: bool,
}

/// Computes Dear ImGui's default drag speed when `v_speed <= 0.0`.
///
/// For bounded ranges (`v_min < v_max`), returns `(v_max - v_min) / 1000.0` (floored at
/// `1.0` for integers so sub-pixel stalls are unlikely only when desired — actually
/// allows fractional accumulation so integers still work smoothly).
#[inline]
pub fn compute_auto_drag_speed(
    kind: ScalarKind,
    v_min: ScalarVal,
    v_max: ScalarVal,
    curve: SliderCurve,
) -> f64 {
    let a = v_min.cast_to(kind);
    let b = v_max.cast_to(kind);
    if data_type_compare(a, b) == Some(Ordering::Less) {
        if curve.is_logarithmic() {
            return 1.0;
        }
        let span = b.to_f64() - a.to_f64();
        if span.is_finite() && span > 0.0 {
            let speed = span / DEFAULT_DRAG_SPEED_RANGE_DIVISOR;
            if speed > 0.0 {
                return speed;
            }
        }
    }
    kind.default_drag_speed()
}

/// Converts a frame's mouse drag delta (`mouse_delta_px`) into an updated scalar value,
/// matching Dear ImGui's `DragBehaviorT`.
///
/// Features:
/// - **Linear integer dragging**: accumulates fractional pixel deltas in
///   `state.v_current_accum` and only steps when `|accum| >= 1.0`, preserving sub-unit
///   remainders across frames. Uses `i128` arithmetic for overflow safety and accurate
///   wrap-around across full `i64`/`u64` spans.
/// - **Linear float dragging**: carries any rounding residual (`raw - rounded`) in
///   `state.v_current_accum` so slow drags on coarse formats like `"%.2f"` never stall.
/// - **Non-linear dragging (`Logarithmic` / `Power` / `SymLog`)**: converts the current
///   value to normalized ratio `t`, advances `t` across `log_pixel_span`, and maps back
///   via [`ratio_to_value_with_params`]. For unbounded logarithmic drags, applies smooth
///   multiplicative scaling.
/// - **Bounds handling**: respects `WRAP_AROUND`, `CLAMP_ZERO_RANGE`, and
///   `NO_ROUND_TO_FORMAT`.
pub fn drag_delta_to_value(
    config: &DragConfig,
    state: &mut DragAccumState,
    current: ScalarVal,
    mouse_delta_px: f64,
) -> DragStepResult {
    let kind = config.kind;
    let cur = current.cast_to(kind);
    let lo_v = config.v_min.cast_to(kind);
    let hi_v = config.v_max.cast_to(kind);

    if !mouse_delta_px.is_finite() || mouse_delta_px == 0.0 {
        return DragStepResult {
            value: cur,
            changed: false,
            clamped: false,
            wrapped: false,
        };
    }

    state.last_mouse_delta_px = mouse_delta_px;
    let has_bounds = data_type_compare(lo_v, hi_v) == Some(Ordering::Less);
    let zero_clamped =
        data_type_compare(lo_v, hi_v) == Some(Ordering::Equal) && config.flags.should_clamp_zero_range();

    if zero_clamped {
        state.reset();
        let changed = cur != lo_v;
        return DragStepResult {
            value: lo_v,
            changed,
            clamped: true,
            wrapped: false,
        };
    }

    let effective_curve = config.curve.resolve_with_flags(config.flags);
    let speed = config.effective_speed();
    let mut clamped = false;
    let mut wrapped = false;

    let next_val = if !effective_curve.is_linear() && has_bounds {
        // Non-linear bounded drag operates in normalized ratio space [0, 1].
        let span_px = if config.log_pixel_span.is_finite() && config.log_pixel_span > 0.0 {
            config.log_pixel_span
        } else {
            DEFAULT_LOG_DRAG_PIXEL_SPAN
        };
        let params = SliderScaleParams {
            decimal_precision: config
                .format_precision
                .unwrap_or(kind.default_decimal_precision()),
            zero_deadzone_halfsize: 0.0,
            clamp_ratio: true,
        };
        let cur_t = value_to_ratio_with_params(
            kind,
            cur,
            lo_v,
            hi_v,
            effective_curve,
            config.flags,
            params,
        );
        let delta_t = (mouse_delta_px * config.modifier_multiplier()) / span_px;
        let mut target_t = cur_t + state.v_current_accum + delta_t;

        if config.flags.is_wrap_around() {
            if target_t < 0.0 || target_t > 1.0 {
                wrapped = true;
                target_t = target_t.rem_euclid(1.0);
            }
        } else if target_t < 0.0 {
            target_t = 0.0;
            clamped = true;
            state.v_current_accum = 0.0;
        } else if target_t > 1.0 {
            target_t = 1.0;
            clamped = true;
            state.v_current_accum = 0.0;
        }

        let mut rt_params = params;
        let rt_curve = match effective_curve {
            SliderCurve::Logarithmic { zero_epsilon } => SliderCurve::Logarithmic {
                zero_epsilon: resolve_log_epsilon(kind, zero_epsilon, params.decimal_precision),
            },
            other => other,
        };
        if !config.flags.should_round_to_format() || config.format_precision.is_none() {
            rt_params.decimal_precision = -1;
        }
        let candidate = ratio_to_value_with_params(
            kind,
            target_t,
            lo_v,
            hi_v,
            rt_curve,
            config.flags,
            rt_params,
        );
        if candidate == cur && !clamped && !wrapped {
            state.v_current_accum += delta_t;
            state.v_current_accum_dirty = true;
        } else {
            state.v_current_accum = 0.0;
            state.v_current_accum_dirty = false;
        }
        candidate
    } else if !effective_curve.is_linear() && !has_bounds && kind.is_float() {
        // Unbounded logarithmic drag scales multiplicatively around current value.
        let v = cur.to_f64();
        let step_ratio = mouse_delta_px * config.modifier_multiplier() * 0.02;
        let raw = if v == 0.0 {
            mouse_delta_px * speed
        } else {
            let scaled = if v > 0.0 {
                v * step_ratio.exp()
            } else {
                v * (-step_ratio).exp()
            };
            if scaled.is_finite() { scaled } else { v }
        };
        let candidate = if config.flags.should_round_to_format() {
            if let Some(p) = config.format_precision {
                round_f64_to_precision(raw, p)
            } else {
                raw
            }
        } else {
            raw
        };
        ScalarVal::from_f64_clamped(kind, normalize_signed_zero_f64(candidate))
    } else if kind.is_integer() {
        // Linear integer drag with sub-unit accumulation across frames.
        state.v_current_accum += mouse_delta_px * speed;
        state.v_current_accum_dirty = true;
        let whole = state.v_current_accum.trunc();
        if whole == 0.0 {
            return DragStepResult {
                value: cur,
                changed: false,
                clamped: false,
                wrapped: false,
            };
        }
        state.v_current_accum -= whole;
        let base_i = cur.as_i128_exact().unwrap_or(0);
        let delta_i = whole.clamp(i64::MIN as f64, i64::MAX as f64) as i128;
        let min_k = kind.min_value().as_i128_exact().unwrap_or(i64::MIN as i128);
        let max_k = kind.max_value().as_i128_exact().unwrap_or(i64::MAX as i128);
        let unwrapped = base_i + delta_i;
        let raw_i = unwrapped.clamp(min_k, max_k);

        if has_bounds {
            let lo_i = lo_v.as_i128_exact().unwrap_or(min_k);
            let hi_i = hi_v.as_i128_exact().unwrap_or(max_k);
            if config.flags.is_wrap_around() {
                if unwrapped < lo_i || unwrapped > hi_i {
                    wrapped = true;
                    let span = (hi_i - lo_i) + 1;
                    let w = lo_i + (unwrapped - lo_i).rem_euclid(span);
                    ScalarVal::from_i128_clamped(kind, w)
                } else {
                    ScalarVal::from_i128_clamped(kind, unwrapped)
                }
            } else if unwrapped < lo_i {
                clamped = true;
                state.v_current_accum = 0.0;
                ScalarVal::from_i128_clamped(kind, lo_i)
            } else if unwrapped > hi_i {
                clamped = true;
                state.v_current_accum = 0.0;
                ScalarVal::from_i128_clamped(kind, hi_i)
            } else {
                ScalarVal::from_i128_clamped(kind, raw_i)
            }
        } else {
            if unwrapped < min_k || unwrapped > max_k {
                clamped = true;
                state.v_current_accum = 0.0;
            }
            ScalarVal::from_i128_clamped(kind, raw_i)
        }
    } else {
        // Linear float drag keeping rounding residual in v_current_accum so coarse
        // formats never stall under slow mouse motion.
        let total_delta = state.v_current_accum + mouse_delta_px * speed;
        let raw = cur.to_f64() + total_delta;
        let mut candidate = if config.flags.should_round_to_format() {
            if let Some(p) = config.format_precision {
                round_f64_to_precision(raw, p)
            } else {
                raw
            }
        } else {
            raw
        };

        if has_bounds {
            let lo = lo_v.to_f64();
            let hi = hi_v.to_f64();
            if config.flags.is_wrap_around() {
                if candidate < lo || candidate > hi {
                    wrapped = true;
                    candidate = wrap_f64(raw, lo, hi);
                    if config.flags.should_round_to_format() {
                        if let Some(p) = config.format_precision {
                            candidate = round_f64_to_precision(candidate, p).clamp(lo, hi);
                        }
                    }
                    state.v_current_accum = 0.0;
                    state.v_current_accum_dirty = false;
                } else {
                    state.v_current_accum = raw - candidate;
                    state.v_current_accum_dirty = state.v_current_accum != 0.0;
                }
            } else if candidate < lo {
                clamped = true;
                candidate = lo;
                state.v_current_accum = 0.0;
                state.v_current_accum_dirty = false;
            } else if candidate > hi {
                clamped = true;
                candidate = hi;
                state.v_current_accum = 0.0;
                state.v_current_accum_dirty = false;
            } else {
                state.v_current_accum = raw - candidate;
                state.v_current_accum_dirty = state.v_current_accum != 0.0;
            }
        } else {
            state.v_current_accum = raw - candidate;
            state.v_current_accum_dirty = state.v_current_accum != 0.0;
        }

        ScalarVal::from_f64_clamped(kind, normalize_signed_zero_f64(candidate))
    };

    let changed = match (cur, next_val) {
        (ScalarVal::F32(a), ScalarVal::F32(b)) => a != b,
        (ScalarVal::F64(a), ScalarVal::F64(b)) => a != b,
        _ => cur != next_val,
    };

    DragStepResult {
        value: next_val,
        changed,
        clamped,
        wrapped,
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    // --- ScalarKind metadata ---

    #[test]
    fn scalar_kind_all_metadata() {
        assert_eq!(ScalarKind::ALL.len(), 10);
        for (idx, kind) in ScalarKind::ALL.iter().copied().enumerate() {
            assert_eq!(kind as usize, idx);
            assert_eq!(ScalarKind::from_u8(idx as u8), Some(kind));
            assert!(!kind.name().is_empty());
            assert!(kind.byte_size() == 1 || kind.byte_size() == 2 || kind.byte_size() == 4 || kind.byte_size() == 8);
            assert!(kind.default_fmt().contains('%'));
            assert!(kind.scan_fmt().contains('%'));
            assert_eq!(kind.is_integer(), !kind.is_float());
            assert_eq!(kind.zero().kind(), kind);
            assert_eq!(kind.one().kind(), kind);
            assert_eq!(kind.min_value().kind(), kind);
            assert_eq!(kind.max_value().kind(), kind);
            assert!(kind.zero().is_zero());
            assert!(!kind.one().is_zero());
            assert!(kind.min_f64() < kind.max_f64());
        }
        assert_eq!(ScalarKind::from_u8(10), None);
        assert_eq!(ScalarKind::from_u8(255), None);
    }

    #[test]
    fn scalar_kind_signedness_and_names() {
        assert_eq!(ScalarKind::S8.name(), "S8");
        assert_eq!(ScalarKind::U8.name(), "U8");
        assert_eq!(ScalarKind::F32.name(), "float");
        assert_eq!(ScalarKind::F64.name(), "double");
        assert!(ScalarKind::S8.is_signed());
        assert!(!ScalarKind::S8.is_unsigned());
        assert!(ScalarKind::U64.is_unsigned());
        assert!(!ScalarKind::U64.is_signed());
        assert!(ScalarKind::F32.is_signed());
        assert!(ScalarKind::F64.is_float());
    }

    // --- ScalarVal conversions & helpers ---

    #[test]
    fn scalar_val_from_f64_clamped_all_kinds() {
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S8, 999.0), ScalarVal::S8(i8::MAX));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S8, -999.0), ScalarVal::S8(i8::MIN));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U8, -5.0), ScalarVal::U8(0));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U8, 300.0), ScalarVal::U8(255));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S16, 40000.0), ScalarVal::S16(i16::MAX));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U16, -1.0), ScalarVal::U16(0));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S32, 2.7), ScalarVal::S32(3));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U32, 2.4), ScalarVal::U32(2));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S64, f64::INFINITY), ScalarVal::S64(i64::MAX));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S64, f64::NEG_INFINITY), ScalarVal::S64(i64::MIN));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U64, f64::INFINITY), ScalarVal::U64(u64::MAX));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::U64, f64::NEG_INFINITY), ScalarVal::U64(0));
        assert_eq!(ScalarVal::from_f64_clamped(ScalarKind::S32, f64::NAN), ScalarVal::S32(0));
        assert!(ScalarVal::from_f64_clamped(ScalarKind::F32, f64::NAN).is_nan());
        assert!(ScalarVal::from_f64_clamped(ScalarKind::F64, f64::NAN).is_nan());
    }

    #[test]
    fn scalar_val_trunc_and_abs_neg() {
        assert_eq!(ScalarVal::from_f64_trunc(ScalarKind::S32, 2.9), ScalarVal::S32(2));
        assert_eq!(ScalarVal::from_f64_trunc(ScalarKind::S32, -2.9), ScalarVal::S32(-2));
        assert_eq!(ScalarVal::S8(i8::MIN).abs(), ScalarVal::S8(i8::MAX));
        assert_eq!(ScalarVal::S64(i64::MIN).abs(), ScalarVal::S64(i64::MAX));
        assert_eq!(ScalarVal::U8(42).abs(), ScalarVal::U8(42));
        assert_eq!(ScalarVal::S8(i8::MIN).saturating_neg(), ScalarVal::S8(i8::MAX));
        assert_eq!(ScalarVal::U32(99).saturating_neg(), ScalarVal::U32(0));
        assert!(ScalarVal::S32(-1).is_negative());
        assert!(!ScalarVal::U32(0).is_negative());
        assert!(!ScalarVal::F32(f32::INFINITY).is_finite());
        assert!(ScalarVal::S64(i64::MAX).is_finite());
    }

    #[test]
    fn scalar_val_cross_type_exact_compare() {
        assert_eq!(
            data_type_compare(ScalarVal::S64(i64::MAX), ScalarVal::U64(i64::MAX as u64 + 1)),
            Some(Ordering::Less)
        );
        assert_eq!(
            data_type_compare(ScalarVal::S64(-1), ScalarVal::U64(0)),
            Some(Ordering::Less)
        );
        assert_eq!(
            data_type_compare(ScalarVal::S32(42), ScalarVal::U8(42)),
            Some(Ordering::Equal)
        );
        assert_eq!(
            data_type_compare(ScalarVal::F32(f32::NAN), ScalarVal::F32(0.0)),
            None
        );
    }

    // --- ClampFlags ---

    #[test]
    fn clamp_flags_match_dear_imgui_bits() {
        assert_eq!(ClampFlags::NONE.bits(), 0);
        assert_eq!(ClampFlags::LOGARITHMIC.bits(), 1 << 5);
        assert_eq!(ClampFlags::NO_ROUND_TO_FORMAT.bits(), 1 << 6);
        assert_eq!(ClampFlags::NO_INPUT.bits(), 1 << 7);
        assert_eq!(ClampFlags::WRAP_AROUND.bits(), 1 << 8);
        assert_eq!(ClampFlags::CLAMP_ON_INPUT.bits(), 1 << 9);
        assert_eq!(ClampFlags::CLAMP_ZERO_RANGE.bits(), 1 << 10);
        assert_eq!(
            ClampFlags::ALWAYS_CLAMP,
            ClampFlags::CLAMP_ON_INPUT | ClampFlags::CLAMP_ZERO_RANGE
        );
    }

    #[test]
    fn clamp_flags_bitops_and_predicates() {
        let mut f = ClampFlags::empty();
        assert!(f.is_empty());
        assert!(f.should_round_to_format());
        assert!(!f.is_logarithmic());

        f |= ClampFlags::LOGARITHMIC | ClampFlags::WRAP_AROUND;
        assert!(f.is_logarithmic());
        assert!(f.is_wrap_around());
        assert!(f.intersects(ClampFlags::LOGARITHMIC | ClampFlags::NO_INPUT));
        assert!(!f.contains(ClampFlags::NO_INPUT));

        f.set(ClampFlags::NO_ROUND_TO_FORMAT, true);
        assert!(!f.should_round_to_format());
        f.set(ClampFlags::NO_ROUND_TO_FORMAT, false);
        assert!(f.should_round_to_format());

        f ^= ClampFlags::WRAP_AROUND;
        assert!(!f.is_wrap_around());

        let inv = !ClampFlags::NONE;
        assert!(inv.is_always_clamp());
        assert!(inv.is_logarithmic());
        assert_eq!(ClampFlags::from_bits(inv.bits()), Some(inv));
        assert_eq!(ClampFlags::from_bits(1), None);
        assert_eq!(ClampFlags::from_bits_truncate(u32::MAX), inv);

        let inter = (ClampFlags::ALWAYS_CLAMP | ClampFlags::LOGARITHMIC)
            .intersection(ClampFlags::CLAMP_ON_INPUT | ClampFlags::NO_INPUT);
        assert_eq!(inter, ClampFlags::CLAMP_ON_INPUT);
    }

    // --- Overflow-safe integer arithmetic ---

    #[test]
    fn overflow_safe_i64_operations() {
        assert_eq!(overflow_safe_i64_add(i64::MAX, 1), i64::MAX);
        assert_eq!(overflow_safe_i64_add(i64::MAX, i64::MAX), i64::MAX);
        assert_eq!(overflow_safe_i64_add(i64::MIN, -1), i64::MIN);
        assert_eq!(overflow_safe_i64_add(i64::MIN, i64::MIN), i64::MIN);
        assert_eq!(overflow_safe_i64_add(10, -3), 7);

        assert_eq!(overflow_safe_i64_sub(i64::MIN, 1), i64::MIN);
        assert_eq!(overflow_safe_i64_sub(i64::MAX, -1), i64::MAX);
        assert_eq!(overflow_safe_i64_sub(10, 25), -15);

        assert_eq!(overflow_safe_i64_mul(i64::MAX, 2), i64::MAX);
        assert_eq!(overflow_safe_i64_mul(i64::MIN, 2), i64::MIN);
        assert_eq!(overflow_safe_i64_mul(-7, 6), -42);

        assert_eq!(overflow_safe_i64_add_with_flag(i64::MAX, 5), (i64::MAX, true));
        assert_eq!(overflow_safe_i64_add_with_flag(i64::MIN, -5), (i64::MIN, true));
        assert_eq!(overflow_safe_i64_add_with_flag(100, 23), (123, false));

        assert_eq!(overflow_safe_i64_sub_with_flag(i64::MIN, 1), (i64::MIN, true));
        assert_eq!(overflow_safe_i64_sub_with_flag(i64::MAX, -1), (i64::MAX, true));
        assert_eq!(overflow_safe_i64_sub_with_flag(100, 23), (77, false));

        assert_eq!(overflow_safe_i64_add_clamped(i64::MAX, 10, -50, 50), 50);
        assert_eq!(overflow_safe_i64_add_clamped(i64::MIN, -10, -50, 50), -50);
        assert_eq!(overflow_safe_i64_add_clamped(40, 15, -50, 50), 50);
        assert_eq!(overflow_safe_i64_sub_clamped(-40, 20, -50, 50), -50);
        assert_eq!(overflow_safe_i64_sub_clamped(i64::MAX, i64::MIN, -100, 100), 100);
    }

    #[test]
    fn overflow_safe_u64_operations() {
        assert_eq!(overflow_safe_u64_add(u64::MAX, 1), u64::MAX);
        assert_eq!(overflow_safe_u64_add(u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(overflow_safe_u64_sub(0, 1), 0);
        assert_eq!(overflow_safe_u64_sub(5, 100), 0);
        assert_eq!(overflow_safe_u64_add_clamped(u64::MAX, 100, 10, 200), 200);
        assert_eq!(overflow_safe_u64_sub_clamped(5, 10, 10, 200), 10);
        assert_eq!(overflow_safe_u64_add_signed(0, -1), 0);
        assert_eq!(overflow_safe_u64_add_signed(0, i64::MIN), 0);
        assert_eq!(overflow_safe_u64_add_signed(u64::MAX - 5, 100), u64::MAX);
        assert_eq!(overflow_safe_u64_add_signed(100, -30), 70);
    }

    #[test]
    fn data_type_apply_op_all_10_kinds() {
        assert_eq!(
            data_type_apply_op(ScalarKind::S8, ScalarOp::Add, ScalarVal::S8(120), ScalarVal::S8(20)),
            ScalarVal::S8(i8::MAX)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::S8, ScalarOp::Sub, ScalarVal::S8(-120), ScalarVal::S8(20)),
            ScalarVal::S8(i8::MIN)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::U8, ScalarOp::Add, ScalarVal::U8(250), ScalarVal::U8(20)),
            ScalarVal::U8(255)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::U8, ScalarOp::Sub, ScalarVal::U8(5), ScalarVal::U8(10)),
            ScalarVal::U8(0)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::S16, ScalarOp::Add, ScalarVal::S16(i16::MAX), ScalarVal::S16(1)),
            ScalarVal::S16(i16::MAX)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::U16, ScalarOp::Sub, ScalarVal::U16(0), ScalarVal::U16(1)),
            ScalarVal::U16(0)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::S32, ScalarOp::Add, ScalarVal::S32(i32::MAX), ScalarVal::S32(100)),
            ScalarVal::S32(i32::MAX)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::U32, ScalarOp::Add, ScalarVal::U32(u32::MAX), ScalarVal::U32(1)),
            ScalarVal::U32(u32::MAX)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::S64, ScalarOp::Sub, ScalarVal::S64(i64::MIN), ScalarVal::S64(1)),
            ScalarVal::S64(i64::MIN)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::U64, ScalarOp::Sub, ScalarVal::U64(0), ScalarVal::U64(10)),
            ScalarVal::U64(0)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::F32, ScalarOp::Add, ScalarVal::F32(1.5), ScalarVal::F32(2.25)),
            ScalarVal::F32(3.75)
        );
        assert_eq!(
            data_type_apply_op(ScalarKind::F64, ScalarOp::Sub, ScalarVal::F64(5.0), ScalarVal::F64(7.5)),
            ScalarVal::F64(-2.5)
        );
    }

    // --- Wrap-around & clamping ---

    #[test]
    fn wrap_i64_u64_f64_edge_cases() {
        assert_eq!(wrap_i64(10, 0, 9), 0);
        assert_eq!(wrap_i64(-1, 0, 9), 9);
        assert_eq!(wrap_i64(25, 0, 9), 5);
        assert_eq!(wrap_i64(-21, 0, 9), 9);
        assert_eq!(wrap_i64(i64::MAX, i64::MIN, i64::MAX), i64::MAX);
        assert_eq!(wrap_i64(i64::MIN, i64::MIN, i64::MAX), i64::MIN);
        assert_eq!(wrap_i64(5, 5, 5), 5);

        assert_eq!(wrap_u64(10, 0, 9), 0);
        assert_eq!(wrap_u64(u64::MAX, 0, u64::MAX), u64::MAX);
        assert_eq!(wrap_u64(0, 10, 20), 11);
        assert_eq!(wrap_u64(9, 10, 20), 20);

        assert!(approx_eq(wrap_f64(360.0, 0.0, 360.0), 0.0, 1e-12));
        assert!(approx_eq(wrap_f64(-90.0, 0.0, 360.0), 270.0, 1e-12));
        assert!(approx_eq(wrap_f64(450.0, 0.0, 360.0), 90.0, 1e-12));
        assert!(wrap_f64(f64::NAN, 0.0, 1.0).is_nan());
    }

    #[test]
    fn data_type_clamp_ex_flags() {
        // Zero range without CLAMP_ZERO_RANGE is unbounded.
        assert_eq!(
            data_type_clamp_ex(ScalarVal::S32(42), ScalarVal::S32(5), ScalarVal::S32(5), ClampFlags::NONE),
            ScalarVal::S32(42)
        );
        // Zero range with CLAMP_ZERO_RANGE clamps to v_min.
        assert_eq!(
            data_type_clamp_ex(
                ScalarVal::S32(42),
                ScalarVal::S32(5),
                ScalarVal::S32(5),
                ClampFlags::CLAMP_ZERO_RANGE
            ),
            ScalarVal::S32(5)
        );
        // Input clamp only triggers when CLAMP_ON_INPUT is set.
        assert_eq!(
            clamp_scalar_on_input(ScalarVal::S32(999), ScalarVal::S32(0), ScalarVal::S32(100), ClampFlags::NONE),
            ScalarVal::S32(999)
        );
        assert_eq!(
            clamp_scalar_on_input(
                ScalarVal::S32(999),
                ScalarVal::S32(0),
                ScalarVal::S32(100),
                ClampFlags::CLAMP_ON_INPUT
            ),
            ScalarVal::S32(100)
        );
        // WRAP_AROUND wraps into [min, max].
        assert_eq!(
            data_type_clamp_ex(
                ScalarVal::S32(101),
                ScalarVal::S32(0),
                ScalarVal::S32(100),
                ClampFlags::WRAP_AROUND
            ),
            ScalarVal::S32(0)
        );
    }

    // --- SliderCurve: value_to_ratio <-> ratio_to_value ---

    #[test]
    fn linear_ratio_roundtrip_all_10_kinds() {
        let cases: [(ScalarKind, ScalarVal, ScalarVal); 10] = [
            (ScalarKind::S8, ScalarVal::S8(-100), ScalarVal::S8(100)),
            (ScalarKind::U8, ScalarVal::U8(0), ScalarVal::U8(200)),
            (ScalarKind::S16, ScalarVal::S16(-1000), ScalarVal::S16(1000)),
            (ScalarKind::U16, ScalarVal::U16(100), ScalarVal::U16(2100)),
            (ScalarKind::S32, ScalarVal::S32(-5000), ScalarVal::S32(5000)),
            (ScalarKind::U32, ScalarVal::U32(0), ScalarVal::U32(10_000)),
            (ScalarKind::S64, ScalarVal::S64(-100_000), ScalarVal::S64(100_000)),
            (ScalarKind::U64, ScalarVal::U64(0), ScalarVal::U64(100_000)),
            (ScalarKind::F32, ScalarVal::F32(-50.0), ScalarVal::F32(50.0)),
            (ScalarKind::F64, ScalarVal::F64(-250.0), ScalarVal::F64(750.0)),
        ];
        for (kind, mn, mx) in cases {
            assert_eq!(value_to_ratio(kind, mn, mn, mx, SliderCurve::Linear, ClampFlags::NONE), 0.0);
            assert_eq!(value_to_ratio(kind, mx, mn, mx, SliderCurve::Linear, ClampFlags::NONE), 1.0);
            assert_eq!(ratio_to_value(kind, 0.0, mn, mx, SliderCurve::Linear, ClampFlags::NONE), mn);
            assert_eq!(ratio_to_value(kind, 1.0, mn, mx, SliderCurve::Linear, ClampFlags::NONE), mx);
            for step in 0..=10 {
                let t = step as f64 / 10.0;
                let v = ratio_to_value(kind, t, mn, mx, SliderCurve::Linear, ClampFlags::NONE);
                let t2 = value_to_ratio(kind, v, mn, mx, SliderCurve::Linear, ClampFlags::NONE);
                assert!(approx_eq(t, t2, 0.01), "kind={kind:?} t={t} t2={t2}");
            }
        }
    }

    #[test]
    fn linear_i64_narrow_span_huge_magnitude() {
        let lo = ScalarVal::S64(1_000_000_000_000_000_000);
        let mid = ScalarVal::S64(1_000_000_000_000_000_005);
        let hi = ScalarVal::S64(1_000_000_000_000_000_010);
        let t = value_to_ratio(ScalarKind::S64, mid, lo, hi, SliderCurve::Linear, ClampFlags::NONE);
        assert!(approx_eq(t, 0.5, 1e-12));
        let back = ratio_to_value(ScalarKind::S64, 0.5, lo, hi, SliderCurve::Linear, ClampFlags::NONE);
        assert_eq!(back, mid);
    }

    #[test]
    fn reversed_and_zero_ranges() {
        assert_eq!(value_to_ratio_f64(10.0, 10.0, 10.0, SliderCurve::Linear, ClampFlags::NONE), 0.0);
        assert_eq!(ratio_to_value_f64(0.5, 10.0, 10.0, SliderCurve::Linear, ClampFlags::NONE), 10.0);

        // Reversed range: v_min=100, v_max=0.
        assert!(approx_eq(value_to_ratio_f64(100.0, 100.0, 0.0, SliderCurve::Linear, ClampFlags::NONE), 0.0, 1e-12));
        assert!(approx_eq(value_to_ratio_f64(0.0, 100.0, 0.0, SliderCurve::Linear, ClampFlags::NONE), 1.0, 1e-12));
        assert!(approx_eq(value_to_ratio_f64(25.0, 100.0, 0.0, SliderCurve::Linear, ClampFlags::NONE), 0.75, 1e-12));
        assert!(approx_eq(ratio_to_value_f64(0.75, 100.0, 0.0, SliderCurve::Linear, ClampFlags::NONE), 25.0, 1e-12));

        // Reversed logarithmic range: v_min=1000, v_max=1.
        let t = value_to_ratio_f64(10.0, 1000.0, 1.0, SliderCurve::logarithmic(), ClampFlags::NONE);
        assert!(approx_eq(t, 2.0 / 3.0, 1e-12));
        let v = ratio_to_value_f64(t, 1000.0, 1.0, SliderCurve::logarithmic(), ClampFlags::NONE);
        assert!(approx_eq(v, 10.0, 1e-9));
    }

    #[test]
    fn logarithmic_positive_negative_zero_touching_and_crossing() {
        let log_curve = SliderCurve::logarithmic_with_epsilon(0.001);

        // Strictly positive [1, 1000]: geometric mean sqrt(1000), decade at 1/3 and 2/3.
        assert!(approx_eq(value_to_ratio_f64(10.0, 1.0, 1000.0, log_curve, ClampFlags::NONE), 1.0 / 3.0, 1e-12));
        assert!(approx_eq(ratio_to_value_f64(0.5, 1.0, 1000.0, log_curve, ClampFlags::NONE), 1000.0_f64.sqrt(), 1e-9));

        // Strictly negative [-1000, -1].
        let tn = value_to_ratio_f64(-10.0, -1000.0, -1.0, log_curve, ClampFlags::NONE);
        assert!(approx_eq(tn, 2.0 / 3.0, 1e-12));
        assert!(approx_eq(ratio_to_value_f64(tn, -1000.0, -1.0, log_curve, ClampFlags::NONE), -10.0, 1e-9));

        // Zero-touching [0, 100]: strictly monotonic, exact endpoints, accurate roundtrip everywhere.
        let mut prev_t = -1.0;
        for v in [0.0, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 50.0, 100.0] {
            let t = value_to_ratio_f64(v, 0.0, 100.0, log_curve, ClampFlags::NONE);
            assert!(t > prev_t, "not strictly monotonic at v={v}: t={t} <= prev={prev_t}");
            prev_t = t;
            let back = ratio_to_value_f64(t, 0.0, 100.0, log_curve, ClampFlags::NONE);
            assert!(approx_eq(v, back, 1e-9_f64.max(v * 1e-9)), "v={v} back={back}");
        }

        // Zero-touching negative [-100, 0].
        for v in [-100.0, -10.0, -1.0, -0.01, -0.0001, 0.0] {
            let t = value_to_ratio_f64(v, -100.0, 0.0, log_curve, ClampFlags::NONE);
            let back = ratio_to_value_f64(t, -100.0, 0.0, log_curve, ClampFlags::NONE);
            assert!(approx_eq(v, back, 1e-9_f64.max(v.abs() * 1e-9)), "v={v} back={back}");
        }

        // Zero-crossing asymmetric [-10, 100]: 0 maps to 10/110.
        let t0 = value_to_ratio_f64(0.0, -10.0, 100.0, log_curve, ClampFlags::NONE);
        assert!(approx_eq(t0, 10.0 / 110.0, 1e-12));
        for v in [-10.0, -1.0, -0.01, 0.0, 0.01, 1.0, 10.0, 100.0] {
            let t = value_to_ratio_f64(v, -10.0, 100.0, log_curve, ClampFlags::NONE);
            let back = ratio_to_value_f64(t, -10.0, 100.0, log_curve, ClampFlags::NONE);
            assert!(approx_eq(v, back, 1e-9_f64.max(v.abs() * 1e-9)), "v={v} back={back}");
        }

        // Flag-driven logarithmic promotion from Linear.
        let t_flag = value_to_ratio_f64(10.0, 1.0, 1000.0, SliderCurve::Linear, ClampFlags::LOGARITHMIC);
        assert!(approx_eq(t_flag, 1.0 / 3.0, 1e-12));
    }

    #[test]
    fn logarithmic_zero_deadzone_snaps_to_zero() {
        let params = SliderScaleParams {
            decimal_precision: 3,
            zero_deadzone_halfsize: 0.05,
            clamp_ratio: true,
        };
        let v = ratio_to_value_f64_with_params(
            ScalarKind::F64,
            0.52,
            -10.0,
            10.0,
            SliderCurve::logarithmic(),
            ClampFlags::NONE,
            params,
        );
        assert_eq!(v, 0.0);
        let pos = ratio_to_value_f64_with_params(
            ScalarKind::F64,
            0.75,
            -10.0,
            10.0,
            SliderCurve::logarithmic(),
            ClampFlags::NONE,
            params,
        );
        assert!(pos > 0.0);
    }

    #[test]
    fn power_and_symlog_curves_roundtrip() {
        let pow2 = SliderCurve::power(2.0);
        assert!(approx_eq(ratio_to_value_f64(0.5, 0.0, 100.0, pow2, ClampFlags::NONE), 25.0, 1e-12));
        assert!(approx_eq(value_to_ratio_f64(25.0, 0.0, 100.0, pow2, ClampFlags::NONE), 0.5, 1e-12));

        // Zero-crossing power curve.
        for v in [-100.0, -25.0, -1.0, 0.0, 1.0, 25.0, 100.0] {
            let t = value_to_ratio_f64(v, -100.0, 100.0, pow2, ClampFlags::NONE);
            let back = ratio_to_value_f64(t, -100.0, 100.0, pow2, ClampFlags::NONE);
            assert!(approx_eq(v, back, 1e-9), "pow2 v={v} back={back}");
        }

        // Invalid exponent degrades to linear.
        assert!(approx_eq(
            ratio_to_value_f64(0.5, 0.0, 100.0, SliderCurve::power(-3.0), ClampFlags::NONE),
            50.0,
            1e-12
        ));

        // SymLog curve roundtrips over 12 orders of magnitude.
        let symlog = SliderCurve::symlog(1.0);
        for v in [-1e6, -1000.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 1000.0, 1e6] {
            let t = value_to_ratio_f64(v, -1e6, 1e6, symlog, ClampFlags::NONE);
            let back = ratio_to_value_f64(t, -1e6, 1e6, symlog, ClampFlags::NONE);
            assert!(approx_eq(v, back, 1e-6_f64.max(v.abs() * 1e-9)), "symlog v={v} back={back}");
        }
    }

    // --- Format precision parsing & rounding ---

    #[test]
    fn parse_format_precision_cases() {
        assert_eq!(parse_format_precision("%.3f", -1), 3);
        assert_eq!(parse_format_precision("%.0f", -1), 0);
        assert_eq!(parse_format_precision("%.f", -1), 0);
        assert_eq!(parse_format_precision("%f", -1), 6);
        assert_eq!(parse_format_precision("%8.2f ms", -1), 2);
        assert_eq!(parse_format_precision("100%% %.4f!", -1), 4);
        assert_eq!(parse_format_precision("%.3e", -1), 3);
        assert_eq!(parse_format_precision("%E", -1), 6);
        assert_eq!(parse_format_precision("%.4g", -1), 4);
        assert_eq!(parse_format_precision("%G", -1), 6);
        assert_eq!(parse_format_precision("%d", -1), 0);
        assert_eq!(parse_format_precision("%.2d", -1), 0);
        assert_eq!(parse_format_precision("0x%08X", -1), 0);
        assert_eq!(parse_format_precision("%I64d", -1), 0);
        assert_eq!(parse_format_precision("%.*f", 3), 3);
        assert_eq!(parse_format_precision("plain text", 5), 5);
        assert_eq!(parse_format_precision("", 5), 5);
        assert!(format_is_scientific("%.2e"));
        assert!(!format_is_scientific("%.2f"));
    }

    #[test]
    fn round_scalar_to_format_all_styles() {
        assert_eq!(
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(3.141_592_6), "%.2f"),
            ScalarVal::F64(3.14)
        );
        assert_eq!(
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(-0.0001), "%.2f"),
            ScalarVal::F64(0.0)
        );
        // Verify positive zero bit pattern.
        if let ScalarVal::F64(z) =
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(-0.0001), "%.2f")
        {
            assert!(z.is_sign_positive());
        }
        assert_eq!(
            round_scalar_to_format(ScalarKind::F32, ScalarVal::F32(1.23456), "%.2f"),
            ScalarVal::F32(1.23)
        );
        // Scientific: %.2e has 3 significant digits.
        if let ScalarVal::F64(s) =
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(12345.0), "%.2e")
        {
            assert!(approx_eq(s, 12300.0, 1e-6));
        }
        // General: %.3g has 3 significant digits.
        if let ScalarVal::F64(g) =
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(0.00123456), "%.3g")
        {
            assert!(approx_eq(g, 0.00123, 1e-12));
        }
        // Integer is untouched.
        assert_eq!(
            round_scalar_to_format(ScalarKind::S32, ScalarVal::S32(42), "%.2f"),
            ScalarVal::S32(42)
        );
        // Non-finite values pass through untouched.
        assert!(round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(f64::NAN), "%.2f").is_nan());
        assert_eq!(
            round_scalar_to_format(ScalarKind::F64, ScalarVal::F64(f64::INFINITY), "%.2f"),
            ScalarVal::F64(f64::INFINITY)
        );
        // Overflow guard on huge value * 10^15.
        let huge = ScalarVal::F64(1.0e305);
        assert_eq!(round_scalar_to_format(ScalarKind::F64, huge, "%.10f"), huge);
    }

    // --- Safe stepping ---

    #[test]
    fn step_scalar_safe_saturate_and_wrap() {
        // S8 saturation
        assert_eq!(
            step_scalar_safe(
                ScalarKind::S8,
                ScalarVal::S8(i8::MAX),
                ScalarOp::Add,
                ScalarVal::S8(1),
                None,
                None,
                ClampFlags::NONE
            ),
            ScalarVal::S8(i8::MAX)
        );
        // S8 wrap around across full type bounds
        assert_eq!(
            step_scalar_safe(
                ScalarKind::S8,
                ScalarVal::S8(i8::MAX),
                ScalarOp::Add,
                ScalarVal::S8(1),
                Some(ScalarVal::S8(i8::MIN)),
                Some(ScalarVal::S8(i8::MAX)),
                ClampFlags::WRAP_AROUND
            ),
            ScalarVal::S8(i8::MIN)
        );
        assert_eq!(
            step_scalar_safe(
                ScalarKind::U8,
                ScalarVal::U8(0),
                ScalarOp::Sub,
                ScalarVal::U8(1),
                Some(ScalarVal::U8(0)),
                Some(ScalarVal::U8(255)),
                ClampFlags::WRAP_AROUND
            ),
            ScalarVal::U8(255)
        );
        // S64 bounded wrap
        assert_eq!(
            step_scalar_safe(
                ScalarKind::S64,
                ScalarVal::S64(i64::MAX),
                ScalarOp::Add,
                ScalarVal::S64(1),
                Some(ScalarVal::S64(i64::MIN)),
                Some(ScalarVal::S64(i64::MAX)),
                ClampFlags::WRAP_AROUND
            ),
            ScalarVal::S64(i64::MIN)
        );
        // Float stepping with format rounding
        assert_eq!(
            step_scalar_safe_with_format(
                ScalarKind::F64,
                ScalarVal::F64(0.1),
                ScalarOp::Add,
                ScalarVal::F64(0.2),
                Some(ScalarVal::F64(0.0)),
                Some(ScalarVal::F64(1.0)),
                ClampFlags::NONE,
                "%.2f"
            ),
            ScalarVal::F64(0.3)
        );
        // NO_ROUND_TO_FORMAT preserves raw IEEE-754 sum
        assert_eq!(
            step_scalar_safe_with_format(
                ScalarKind::F64,
                ScalarVal::F64(0.1),
                ScalarOp::Add,
                ScalarVal::F64(0.2),
                Some(ScalarVal::F64(0.0)),
                Some(ScalarVal::F64(1.0)),
                ClampFlags::NO_ROUND_TO_FORMAT,
                "%.2f"
            ),
            ScalarVal::F64(0.1 + 0.2)
        );
    }

    #[test]
    fn snap_scalar_to_step_int_and_float() {
        assert_eq!(
            snap_scalar_to_step(ScalarVal::S32(13), ScalarVal::S32(5), ScalarVal::S32(0)),
            ScalarVal::S32(15)
        );
        assert_eq!(
            snap_scalar_to_step(ScalarVal::S32(-13), ScalarVal::S32(5), ScalarVal::S32(0)),
            ScalarVal::S32(-15)
        );
        assert!(approx_eq(snap_to_step(0.37, 0.25, 0.0), 0.25, 1e-12));
        assert!(approx_eq(snap_to_step(0.38, 0.25, 0.0), 0.5, 1e-12));
        assert!(approx_eq(snap_to_step(1.23, 0.0, 0.0), 1.23, 1e-12));
    }

    // --- Drag delta conversion ---

    #[test]
    fn drag_delta_integer_sub_unit_accumulation() {
        let cfg = DragConfig::new(ScalarKind::S32, 0.25)
            .with_bounds(ScalarVal::S32(0), ScalarVal::S32(10));
        let mut state = DragAccumState::new();
        let mut val = ScalarVal::S32(0);

        for i in 1..=3 {
            let res = drag_delta_to_value(&cfg, &mut state, val, 1.0);
            assert!(!res.changed, "frame {i} should not step yet");
            val = res.value;
        }
        let res = drag_delta_to_value(&cfg, &mut state, val, 1.0);
        assert!(res.changed);
        assert_eq!(res.value, ScalarVal::S32(1));
        assert!(approx_eq(state.v_current_accum, 0.0, 1e-12));
    }

    #[test]
    fn drag_delta_float_rounding_residual_prevents_stall() {
        let cfg = DragConfig::new(ScalarKind::F64, 0.004)
            .with_bounds(ScalarVal::F64(0.0), ScalarVal::F64(10.0))
            .with_format("%.2f");
        let mut state = DragAccumState::new();
        let mut val = ScalarVal::F64(0.0);

        // First pixel (0.004) rounds to 0.00, residual kept.
        let r1 = drag_delta_to_value(&cfg, &mut state, val, 1.0);
        assert_eq!(r1.value, ScalarVal::F64(0.0));
        assert!(state.v_current_accum_dirty);
        val = r1.value;

        // Second pixel (0.008 total) rounds to 0.01!
        let r2 = drag_delta_to_value(&cfg, &mut state, val, 1.0);
        assert!(r2.changed);
        assert_eq!(r2.value, ScalarVal::F64(0.01));
    }

    #[test]
    fn drag_delta_modifiers_wrap_and_clamp() {
        let mut cfg = DragConfig::new(ScalarKind::S32, 1.0)
            .with_bounds(ScalarVal::S32(0), ScalarVal::S32(9))
            .with_flags(ClampFlags::WRAP_AROUND);
        let mut state = DragAccumState::new();

        let wrapped = drag_delta_to_value(&cfg, &mut state, ScalarVal::S32(9), 2.0);
        assert!(wrapped.wrapped);
        assert_eq!(wrapped.value, ScalarVal::S32(1));

        // Fast modifier multiplies delta by 10.
        cfg.flags = ClampFlags::NONE;
        cfg.modifier = DragModifier::Fast;
        cfg.v_max = ScalarVal::S32(100);
        state.reset();
        let fast = drag_delta_to_value(&cfg, &mut state, ScalarVal::S32(0), 3.0);
        assert_eq!(fast.value, ScalarVal::S32(30));

        // Slow modifier multiplies delta by 0.1 (10 px = 1 step).
        cfg.modifier = DragModifier::Slow;
        state.reset();
        let slow = drag_delta_to_value(&cfg, &mut state, ScalarVal::S32(0), 10.0);
        assert_eq!(slow.value, ScalarVal::S32(1));

        // CLAMP_ZERO_RANGE clamps immediately when v_min == v_max.
        let zcfg = DragConfig::new(ScalarKind::S32, 1.0)
            .with_bounds(ScalarVal::S32(7), ScalarVal::S32(7))
            .with_flags(ClampFlags::CLAMP_ZERO_RANGE);
        state.reset();
        let zres = drag_delta_to_value(&zcfg, &mut state, ScalarVal::S32(3), 5.0);
        assert!(zres.clamped);
        assert!(zres.changed);
        assert_eq!(zres.value, ScalarVal::S32(7));
    }

    #[test]
    fn drag_delta_logarithmic_bounded_and_unbounded() {
        let cfg = DragConfig::new(ScalarKind::F64, 1.0)
            .with_bounds(ScalarVal::F64(1.0), ScalarVal::F64(1000.0))
            .with_curve(SliderCurve::logarithmic())
            .with_flags(ClampFlags::NO_ROUND_TO_FORMAT);
        let mut state = DragAccumState::new();

        // Moving 1/3 of DEFAULT_LOG_DRAG_PIXEL_SPAN from 1.0 lands on 10.0.
        let res = drag_delta_to_value(
            &cfg,
            &mut state,
            ScalarVal::F64(1.0),
            DEFAULT_LOG_DRAG_PIXEL_SPAN / 3.0,
        );
        assert!(res.changed);
        assert!(approx_eq(res.value.to_f64(), 10.0, 1e-9));

        // Unbounded logarithmic drag scales multiplicatively.
        let unb = DragConfig::new(ScalarKind::F64, 1.0)
            .with_curve(SliderCurve::logarithmic())
            .with_flags(ClampFlags::NO_ROUND_TO_FORMAT);
        state.reset();
        let r_up = drag_delta_to_value(&unb, &mut state, ScalarVal::F64(10.0), 10.0);
        assert!(r_up.value.to_f64() > 10.0);
        let r_dn = drag_delta_to_value(&unb, &mut state, r_up.value, -10.0);
        assert!(approx_eq(r_dn.value.to_f64(), 10.0, 1e-9));

        // Negative unbounded log drag increases toward zero when dragging right.
        state.reset();
        let r_neg_up = drag_delta_to_value(&unb, &mut state, ScalarVal::F64(-10.0), 10.0);
        assert!(r_neg_up.value.to_f64() > -10.0);
        let r_neg_back = drag_delta_to_value(&unb, &mut state, r_neg_up.value, -10.0);
        assert!(approx_eq(r_neg_back.value.to_f64(), -10.0, 1e-9));

        // Bounded zero-touching log drag with NO_ROUND_TO_FORMAT and custom format_precision
        // keeps consistent zero_epsilon between value_to_ratio and ratio_to_value.
        let zt = DragConfig::new(ScalarKind::F64, 1.0)
            .with_bounds(ScalarVal::F64(0.0), ScalarVal::F64(100.0))
            .with_curve(SliderCurve::logarithmic())
            .with_format("%.2f")
            .with_flags(ClampFlags::NO_ROUND_TO_FORMAT);
        state.reset();
        let zt_up = drag_delta_to_value(&zt, &mut state, ScalarVal::F64(1.0), 20.0);
        let zt_back = drag_delta_to_value(&zt, &mut state, zt_up.value, -20.0);
        assert!(approx_eq(zt_back.value.to_f64(), 1.0, 1e-9));

        // U64 boundary clamp reports clamped == true even at type minimum.
        let ucfg = DragConfig::new(ScalarKind::U64, 1.0)
            .with_bounds(ScalarVal::U64(0), ScalarVal::U64(100));
        state.reset();
        let ures = drag_delta_to_value(&ucfg, &mut state, ScalarVal::U64(0), -5.0);
        assert!(ures.clamped);
        assert_eq!(ures.value, ScalarVal::U64(0));
    }
}

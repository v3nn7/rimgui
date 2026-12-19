// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Printf-lite Dear ImGui scalar formatting into [`StackFmt`] with zero heap allocations.
//!
//! Ports Dear ImGui's format parsing utilities (`ImParseFormatFindStart`,
//! `ImParseFormatFindEnd`, `ImParseFormatTrimDecorations`, `ImParseFormatPrecision`)
//! and scalar formatting (`ImGui::DataTypeFormatString`) to safe, allocation-free Rust.
//!
//! Supported format specifiers:
//! - Flags: `-`, `+`, ` `, `#`, `0`
//! - Width: decimal minimum field width
//! - Precision: `.N` (or `.` for `0`)
//! - Length modifiers: `hh`, `h`, `l`, `ll`, `j`, `z`, `t`, `L`, `q`, `I32`, `I64`, `I`
//! - Conversions: `%d`, `%i`, `%u`, `%o`, `%x`, `%X`, `%f`, `%F`, `%e`, `%E`, `%g`, `%G`
//! - Literal prefix/suffix text with `%%` unescaped to `%`

use core::fmt::Write as _;

use crate::types::{DataType, StackFmt};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MAX_WIDTH: usize = 4096;
const MAX_PRECISION: usize = 128;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Typed scalar value matching [`DataType`] variants (`ImGuiDataType_`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ScalarValue {
    S32(i32),
    U32(u32),
    S64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

impl ScalarValue {
    /// Returns the corresponding [`DataType`] discriminant.
    #[inline]
    pub const fn data_type(self) -> DataType {
        match self {
            Self::S32(_) => DataType::S32,
            Self::U32(_) => DataType::U32,
            Self::S64(_) => DataType::S64,
            Self::U64(_) => DataType::U64,
            Self::F32(_) => DataType::F32,
            Self::F64(_) => DataType::F64,
        }
    }

    #[inline]
    fn as_signed_i64(self) -> i64 {
        match self {
            Self::S32(v) => v as i64,
            Self::U32(v) => (v as i32) as i64,
            Self::S64(v) => v,
            Self::U64(v) => v as i64,
            Self::F32(v) => (v as f64).round() as i64,
            Self::F64(v) => v.round() as i64,
        }
    }

    #[inline]
    fn as_unsigned_u64(self) -> u64 {
        match self {
            Self::S32(v) => (v as u32) as u64,
            Self::U32(v) => v as u64,
            Self::S64(v) => v as u64,
            Self::U64(v) => v,
            Self::F32(v) => (v as f64).round() as i64 as u64,
            Self::F64(v) => v.round() as i64 as u64,
        }
    }

    #[inline]
    fn as_f64(self) -> f64 {
        match self {
            Self::S32(v) => v as f64,
            Self::U32(v) => v as f64,
            Self::S64(v) => v as f64,
            Self::U64(v) => v as f64,
            // Matches C variadic printf promotion from float to double.
            Self::F32(v) => v as f64,
            Self::F64(v) => v,
        }
    }
}

/// Optional C printf length modifier accepted in scalar format strings.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LengthMod {
    #[default]
    None,
    Hh,
    H,
    L,
    Ll,
    J,
    Z,
    T,
    BigL,
    Q,
    I32,
    I64,
    I,
}

/// Supported printf-lite conversion specifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConversionKind {
    SignedDec,
    UnsignedDec,
    Octal,
    HexLower,
    HexUpper,
    FixedLower,
    FixedUpper,
    ExpLower,
    ExpUpper,
    GeneralLower,
    GeneralUpper,
}

impl ConversionKind {
    /// Returns `true` for integer conversions (`d`, `i`, `u`, `o`, `x`, `X`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::SignedDec
                | Self::UnsignedDec
                | Self::Octal
                | Self::HexLower
                | Self::HexUpper
        )
    }

    /// Returns `true` for floating-point conversions (`f`, `F`, `e`, `E`, `g`, `G`).
    #[inline]
    pub const fn is_float(self) -> bool {
        !self.is_integer()
    }
}

/// Parsed printf-lite conversion specification.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FormatSpec {
    pub alt_form: bool,
    pub zero_pad: bool,
    pub left_align: bool,
    pub plus_sign: bool,
    pub space_sign: bool,
    pub width: Option<usize>,
    pub precision: Option<usize>,
    pub length: LengthMod,
    pub kind: ConversionKind,
}

/// Format string split into literal prefix, optional first conversion specifier,
/// and literal suffix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParsedFormat<'a> {
    pub prefix: &'a str,
    pub spec: Option<FormatSpec>,
    pub raw_spec: &'a str,
    pub suffix: &'a str,
}

// ---------------------------------------------------------------------------
// Default formats (GDataTypeInfo)
// ---------------------------------------------------------------------------

/// Returns Dear ImGui's default print format string for `data_type`
/// (`GDataTypeInfo[data_type].PrintFmt`).
#[inline]
pub const fn default_format_for_data_type(data_type: DataType) -> &'static str {
    match data_type {
        DataType::S32 => "%d",
        DataType::U32 => "%u",
        DataType::S64 => "%lld",
        DataType::U64 => "%llu",
        DataType::F32 => "%.3f",
        DataType::F64 => "%f",
    }
}

// ---------------------------------------------------------------------------
// Format string parsing (ImParseFormat*)
// ---------------------------------------------------------------------------

/// Finds the byte offset of the first non-escaped `%` conversion specifier
/// (`ImParseFormatFindStart`). Returns `fmt.len()` if none is found.
pub fn parse_format_find_start(fmt: &str) -> usize {
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                i += 2;
                continue;
            }
            return i;
        }
        i += 1;
    }
    bytes.len()
}

/// Given a slice starting at `%`, returns the byte offset immediately after the
/// conversion specifier (`ImParseFormatFindEnd`).
///
/// If the specifier is malformed or truncated, stops at the first unrecognized
/// byte (preserving valid UTF-8 boundaries).
pub fn parse_format_find_end(fmt: &str) -> usize {
    let bytes = fmt.as_bytes();
    if bytes.is_empty() || bytes[0] != b'%' {
        return 0;
    }
    if bytes.len() >= 2 && bytes[1] == b'%' {
        return 2;
    }

    let mut i = 1;

    // Flags
    while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
        i += 1;
    }

    // Width (digits or dynamic '*')
    if i < bytes.len() && bytes[i] == b'*' {
        i += 1;
    } else {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }

    // Precision ('.' followed by digits or '*')
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
    }

    // Length modifier
    let (_, len_bytes) = parse_length_mod(&bytes[i..]);
    i += len_bytes;

    // Conversion character
    if i < bytes.len() && is_conversion_byte(bytes[i]) {
        i += 1;
    }

    i
}

/// Returns the first conversion specifier substring without surrounding literals
/// (`ImParseFormatTrimDecorations`). Returns `""` if no specifier is present.
pub fn parse_format_trim_decorations(fmt: &str) -> &str {
    let start = parse_format_find_start(fmt);
    if start >= fmt.len() {
        return "";
    }
    let end = start + parse_format_find_end(&fmt[start..]);
    &fmt[start..end]
}

/// Writes the first conversion specifier substring without surrounding literals
/// into `out` (`ImParseFormatTrimDecorations`), clearing `out` first.
///
/// Returns `true` if the trimmed format fit in `out`.
pub fn parse_format_trim_decorations_into<const N: usize>(
    fmt: &str,
    out: &mut StackFmt<N>,
) -> bool {
    out.clear();
    let trimmed = parse_format_trim_decorations(fmt);
    push_str(out, trimmed)
}

/// Parses the explicit decimal precision of the first conversion specifier in
/// `fmt`, returning `default_precision` when none is specified
/// (`ImParseFormatPrecision`).
pub fn parse_format_precision(fmt: &str, default_precision: i32) -> i32 {
    let parsed = parse_format_spec(fmt);
    match parsed.spec.and_then(|s| s.precision) {
        Some(p) => p.min(i32::MAX as usize) as i32,
        None => default_precision,
    }
}

/// Parses `fmt` into its literal prefix, optional first conversion specifier,
/// and literal suffix.
///
/// If a `%` sequence uses an unsupported conversion character or is truncated,
/// `spec` is `None` and the raw bytes are treated as literal text.
pub fn parse_format_spec(fmt: &str) -> ParsedFormat<'_> {
    let start = parse_format_find_start(fmt);
    if start >= fmt.len() {
        return ParsedFormat {
            prefix: fmt,
            spec: None,
            raw_spec: "",
            suffix: "",
        };
    }

    let tail = &fmt[start..];
    let bytes = tail.as_bytes();
    let mut i = 1;

    let mut alt_form = false;
    let mut zero_pad = false;
    let mut left_align = false;
    let mut plus_sign = false;
    let mut space_sign = false;

    while i < bytes.len() {
        match bytes[i] {
            b'-' => left_align = true,
            b'+' => plus_sign = true,
            b' ' => space_sign = true,
            b'#' => alt_form = true,
            b'0' => zero_pad = true,
            _ => break,
        }
        i += 1;
    }

    // Per C printf, '-' overrides '0' and '+' overrides ' '.
    if left_align {
        zero_pad = false;
    }
    if plus_sign {
        space_sign = false;
    }

    let (width, width_len) = parse_decimal_opt(&bytes[i..]);
    let width = width.map(|w| w.min(MAX_WIDTH));
    i += width_len;

    let precision = if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            None
        } else {
            let (prec, prec_len) = parse_decimal_opt(&bytes[i..]);
            i += prec_len;
            Some(prec.unwrap_or(0).min(MAX_PRECISION))
        }
    } else {
        None
    };

    let (length, len_bytes) = parse_length_mod(&bytes[i..]);
    i += len_bytes;

    let kind = if i < bytes.len() {
        byte_to_conversion(bytes[i])
    } else {
        None
    };

    if let Some(kind) = kind {
        let end = start + i + 1;
        ParsedFormat {
            prefix: &fmt[..start],
            spec: Some(FormatSpec {
                alt_form,
                zero_pad,
                left_align,
                plus_sign,
                space_sign,
                width,
                precision,
                length,
                kind,
            }),
            raw_spec: &fmt[start..end],
            suffix: &fmt[end..],
        }
    } else {
        // Malformed or unsupported specifier: preserve literally without failing.
        let end = start + i.min(tail.len());
        ParsedFormat {
            prefix: &fmt[..start],
            spec: None,
            raw_spec: &fmt[start..end],
            suffix: &fmt[end..],
        }
    }
}

// ---------------------------------------------------------------------------
// Formatting entry points (ImGui::DataTypeFormatString)
// ---------------------------------------------------------------------------

/// Clears `out` and formats `value` using printf-lite format string `fmt`.
///
/// Returns `true` if the complete formatted output fit in `out`, or `false` if
/// truncated. Zero heap allocations.
#[inline]
pub fn format_scalar<const N: usize>(
    out: &mut StackFmt<N>,
    value: ScalarValue,
    fmt: &str,
) -> bool {
    out.clear();
    append_scalar(out, value, fmt)
}

/// Appends `value` formatted using printf-lite format string `fmt` to `out`
/// without clearing existing contents.
///
/// Returns `true` if the complete formatted output fit in `out`, or `false` if
/// truncated. Zero heap allocations.
pub fn append_scalar<const N: usize>(
    out: &mut StackFmt<N>,
    value: ScalarValue,
    fmt: &str,
) -> bool {
    let parsed = parse_format_spec(fmt);

    if !write_literal(out, parsed.prefix) {
        return false;
    }

    if let Some(spec) = parsed.spec {
        if !write_spec_value(out, spec, value) {
            return false;
        }
    } else if !parsed.raw_spec.is_empty() && !push_str(out, parsed.raw_spec) {
        return false;
    }

    write_literal(out, parsed.suffix)
}

/// Clears `out` and formats `value` for `data_type` using `fmt`, falling back to
/// [`default_format_for_data_type`] when `fmt` is `None` or empty
/// (`ImGui::DataTypeFormatString`).
///
/// Returns `true` if the complete formatted output fit in `out`.
#[inline]
pub fn format_scalar_ex<const N: usize>(
    out: &mut StackFmt<N>,
    data_type: DataType,
    value: ScalarValue,
    fmt: Option<&str>,
) -> bool {
    let effective = match fmt {
        Some(s) if !s.is_empty() => s,
        _ => default_format_for_data_type(data_type),
    };
    format_scalar(out, value, effective)
}

/// Clears `out` and formats an `i32` with printf-lite format `fmt`.
#[inline]
pub fn format_i32<const N: usize>(out: &mut StackFmt<N>, value: i32, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::S32(value), fmt)
}

/// Clears `out` and formats a `u32` with printf-lite format `fmt`.
#[inline]
pub fn format_u32<const N: usize>(out: &mut StackFmt<N>, value: u32, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::U32(value), fmt)
}

/// Clears `out` and formats an `i64` with printf-lite format `fmt`.
#[inline]
pub fn format_i64<const N: usize>(out: &mut StackFmt<N>, value: i64, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::S64(value), fmt)
}

/// Clears `out` and formats a `u64` with printf-lite format `fmt`.
#[inline]
pub fn format_u64<const N: usize>(out: &mut StackFmt<N>, value: u64, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::U64(value), fmt)
}

/// Clears `out` and formats an `f32` with printf-lite format `fmt`.
#[inline]
pub fn format_f32<const N: usize>(out: &mut StackFmt<N>, value: f32, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::F32(value), fmt)
}

/// Clears `out` and formats an `f64` with printf-lite format `fmt`.
#[inline]
pub fn format_f64<const N: usize>(out: &mut StackFmt<N>, value: f64, fmt: &str) -> bool {
    format_scalar(out, ScalarValue::F64(value), fmt)
}

// ---------------------------------------------------------------------------
// Internal parsing helpers
// ---------------------------------------------------------------------------

#[inline]
fn is_conversion_byte(b: u8) -> bool {
    byte_to_conversion(b).is_some()
}

#[inline]
fn byte_to_conversion(b: u8) -> Option<ConversionKind> {
    match b {
        b'd' | b'i' => Some(ConversionKind::SignedDec),
        b'u' => Some(ConversionKind::UnsignedDec),
        b'o' => Some(ConversionKind::Octal),
        b'x' => Some(ConversionKind::HexLower),
        b'X' => Some(ConversionKind::HexUpper),
        b'f' => Some(ConversionKind::FixedLower),
        b'F' => Some(ConversionKind::FixedUpper),
        b'e' => Some(ConversionKind::ExpLower),
        b'E' => Some(ConversionKind::ExpUpper),
        b'g' => Some(ConversionKind::GeneralLower),
        b'G' => Some(ConversionKind::GeneralUpper),
        _ => None,
    }
}

fn parse_decimal_opt(bytes: &[u8]) -> (Option<usize>, usize) {
    let mut i = 0;
    let mut val: usize = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        let digit = (bytes[i] - b'0') as usize;
        val = val.saturating_mul(10).saturating_add(digit);
        i += 1;
    }
    if i == 0 {
        (None, 0)
    } else {
        (Some(val), i)
    }
}

fn parse_length_mod(bytes: &[u8]) -> (LengthMod, usize) {
    if bytes.starts_with(b"I64") {
        (LengthMod::I64, 3)
    } else if bytes.starts_with(b"I32") {
        (LengthMod::I32, 3)
    } else if bytes.starts_with(b"hh") {
        (LengthMod::Hh, 2)
    } else if bytes.starts_with(b"ll") {
        (LengthMod::Ll, 2)
    } else if let Some(&b) = bytes.first() {
        match b {
            b'h' => (LengthMod::H, 1),
            b'l' => (LengthMod::L, 1),
            b'j' => (LengthMod::J, 1),
            b'z' => (LengthMod::Z, 1),
            b't' => (LengthMod::T, 1),
            b'L' => (LengthMod::BigL, 1),
            b'q' => (LengthMod::Q, 1),
            b'I' => (LengthMod::I, 1),
            _ => (LengthMod::None, 0),
        }
    } else {
        (LengthMod::None, 0)
    }
}

// ---------------------------------------------------------------------------
// Internal formatting helpers
// ---------------------------------------------------------------------------

#[inline]
fn push_str<const N: usize>(out: &mut StackFmt<N>, s: &str) -> bool {
    out.write_str(s).is_ok()
}

#[inline]
fn push_repeat<const N: usize>(out: &mut StackFmt<N>, ch: char, count: usize) -> bool {
    for _ in 0..count {
        if !out.push_char(ch) {
            return false;
        }
    }
    true
}

/// Copies a literal segment, unescaping `%%` into `%`.
fn write_literal<const N: usize>(out: &mut StackFmt<N>, literal: &str) -> bool {
    let mut rest = literal;
    while let Some(pos) = rest.find("%%") {
        if !push_str(out, &rest[..pos]) {
            return false;
        }
        if !out.push_char('%') {
            return false;
        }
        rest = &rest[pos + 2..];
    }
    push_str(out, rest)
}

fn write_spec_value<const N: usize>(
    out: &mut StackFmt<N>,
    spec: FormatSpec,
    value: ScalarValue,
) -> bool {
    if spec.kind.is_integer() {
        write_integer(out, spec, value)
    } else {
        write_float(out, spec, value.as_f64())
    }
}

fn write_integer<const N: usize>(
    out: &mut StackFmt<N>,
    spec: FormatSpec,
    value: ScalarValue,
) -> bool {
    let (base, digits_tbl): (u64, &[u8; 16]) = match spec.kind {
        ConversionKind::SignedDec | ConversionKind::UnsignedDec => (10, HEX_LOWER),
        ConversionKind::Octal => (8, HEX_LOWER),
        ConversionKind::HexLower => (16, HEX_LOWER),
        ConversionKind::HexUpper => (16, HEX_UPPER),
        _ => unreachable!(),
    };

    let (prefix_str, mag): (&str, u64) = if spec.kind == ConversionKind::SignedDec {
        let signed = value.as_signed_i64();
        if signed < 0 {
            ("-", signed.unsigned_abs())
        } else if spec.plus_sign {
            ("+", signed as u64)
        } else if spec.space_sign {
            (" ", signed as u64)
        } else {
            ("", signed as u64)
        }
    } else {
        let unsigned = value.as_unsigned_u64();
        let alt_prefix = if spec.alt_form && unsigned != 0 {
            match spec.kind {
                ConversionKind::HexLower => "0x",
                ConversionKind::HexUpper => "0X",
                _ => "",
            }
        } else {
            ""
        };
        (alt_prefix, unsigned)
    };

    // Format magnitude backwards into a fixed stack buffer.
    let mut digit_buf = [0u8; 64];
    let mut pos = digit_buf.len();
    if mag == 0 {
        // C printf: "%.0d" of 0 produces no digits, except "%#.0o" keeps "0".
        if spec.precision != Some(0) || (spec.kind == ConversionKind::Octal && spec.alt_form) {
            pos -= 1;
            digit_buf[pos] = b'0';
        }
    } else {
        let mut v = mag;
        while v > 0 {
            pos -= 1;
            digit_buf[pos] = digits_tbl[(v % base) as usize];
            v /= base;
        }
    }

    let digit_bytes = &digit_buf[pos..];
    let digit_str = core::str::from_utf8(digit_bytes).unwrap_or("");
    let mut prec_zeros = spec
        .precision
        .map(|p| p.saturating_sub(digit_bytes.len()))
        .unwrap_or(0);

    // C printf: "%#o" ensures at least one leading zero when value != 0.
    if spec.kind == ConversionKind::Octal && spec.alt_form && mag != 0 && prec_zeros == 0 {
        prec_zeros = 1;
    }

    let core_len = prefix_str.len() + prec_zeros + digit_bytes.len();
    let pad = spec.width.unwrap_or(0).saturating_sub(core_len);
    // C printf: explicit precision disables the '0' flag for integer conversions.
    let use_zero_pad = spec.zero_pad && !spec.left_align && spec.precision.is_none();

    if spec.left_align {
        push_str(out, prefix_str)
            && push_repeat(out, '0', prec_zeros)
            && push_str(out, digit_str)
            && push_repeat(out, ' ', pad)
    } else if use_zero_pad {
        push_str(out, prefix_str)
            && push_repeat(out, '0', pad + prec_zeros)
            && push_str(out, digit_str)
    } else {
        push_repeat(out, ' ', pad)
            && push_str(out, prefix_str)
            && push_repeat(out, '0', prec_zeros)
            && push_str(out, digit_str)
    }
}

fn write_float<const N: usize>(out: &mut StackFmt<N>, spec: FormatSpec, value: f64) -> bool {
    let upper = matches!(
        spec.kind,
        ConversionKind::FixedUpper | ConversionKind::ExpUpper | ConversionKind::GeneralUpper
    );

    if value.is_nan() {
        let body = if upper { "NAN" } else { "nan" };
        return write_padded_sign_body(out, spec, "", body, false);
    }

    let sign = if value.is_sign_negative() {
        "-"
    } else if spec.plus_sign {
        "+"
    } else if spec.space_sign {
        " "
    } else {
        ""
    };

    if value.is_infinite() {
        let body = if upper { "INF" } else { "inf" };
        return write_padded_sign_body(out, spec, sign, body, false);
    }

    let abs_val = value.abs();
    let mut body = StackFmt::<512>::new();
    let formatted_ok = match spec.kind {
        ConversionKind::FixedLower | ConversionKind::FixedUpper => {
            let prec = spec.precision.unwrap_or(6);
            write_fixed_body(&mut body, abs_val, prec, spec.alt_form)
        }
        ConversionKind::ExpLower | ConversionKind::ExpUpper => {
            let prec = spec.precision.unwrap_or(6);
            write_exp_body(&mut body, abs_val, prec, spec.alt_form, upper, false)
        }
        ConversionKind::GeneralLower | ConversionKind::GeneralUpper => {
            let prec = spec.precision.unwrap_or(6).max(1);
            write_general_body(&mut body, abs_val, prec, spec.alt_form, upper)
        }
        _ => unreachable!(),
    };

    if !formatted_ok {
        // Fallback: stream directly for extreme fixed-point magnitudes exceeding scratch size.
        if matches!(
            spec.kind,
            ConversionKind::FixedLower | ConversionKind::FixedUpper
        ) {
            let prec = spec.precision.unwrap_or(6);
            return push_str(out, sign) && write_fixed_body(out, abs_val, prec, spec.alt_form);
        }
        return false;
    }

    write_padded_sign_body(out, spec, sign, body.as_str(), spec.zero_pad)
}

fn write_padded_sign_body<const N: usize>(
    out: &mut StackFmt<N>,
    spec: FormatSpec,
    sign: &str,
    body: &str,
    allow_zero_pad: bool,
) -> bool {
    let content_len = sign.len() + body.len();
    let pad = spec.width.unwrap_or(0).saturating_sub(content_len);
    let use_zero_pad = allow_zero_pad && !spec.left_align;

    if spec.left_align {
        push_str(out, sign) && push_str(out, body) && push_repeat(out, ' ', pad)
    } else if use_zero_pad {
        push_str(out, sign) && push_repeat(out, '0', pad) && push_str(out, body)
    } else {
        push_repeat(out, ' ', pad) && push_str(out, sign) && push_str(out, body)
    }
}

fn write_fixed_body<const N: usize>(
    out: &mut StackFmt<N>,
    abs_val: f64,
    prec: usize,
    alt_form: bool,
) -> bool {
    if write!(out, "{abs_val:.prec$}").is_err() {
        return false;
    }
    if alt_form && prec == 0 && !out.as_str().contains('.') && !out.push_char('.') {
        return false;
    }
    true
}

fn write_exp_body<const N: usize>(
    out: &mut StackFmt<N>,
    abs_val: f64,
    prec: usize,
    alt_form: bool,
    upper: bool,
    trim_trailing_zeros: bool,
) -> bool {
    let mut raw = StackFmt::<256>::new();
    if write!(&mut raw, "{abs_val:.prec$e}").is_err() {
        return false;
    }
    normalize_exp_into(out, raw.as_str(), alt_form, upper, trim_trailing_zeros)
}

fn write_general_body<const N: usize>(
    out: &mut StackFmt<N>,
    abs_val: f64,
    prec: usize,
    alt_form: bool,
    upper: bool,
) -> bool {
    // Format in scientific notation with `prec - 1` fractional digits first so
    // rounding carry (e.g. 9.999 -> 1.00e+01) yields the exact C printf exponent.
    let mut sci = StackFmt::<256>::new();
    let sci_prec = prec - 1;
    if write!(&mut sci, "{abs_val:.sci_prec$e}").is_err() {
        return false;
    }

    let sci_str = sci.as_str();
    let Some(e_pos) = sci_str.find('e') else {
        return false;
    };
    let exp = parse_signed_i32(&sci_str[e_pos + 1..]);
    let trim = !alt_form;

    if exp < -4 || exp >= prec as i32 {
        normalize_exp_into(out, sci_str, alt_form, upper, trim)
    } else {
        let fixed_prec = (prec as i32 - 1 - exp) as usize;
        let mut fixed = StackFmt::<512>::new();
        if write!(&mut fixed, "{abs_val:.fixed_prec$}").is_err() {
            return false;
        }
        let s = if trim {
            trim_trailing_frac_zeros(fixed.as_str())
        } else {
            fixed.as_str()
        };
        if !push_str(out, s) {
            return false;
        }
        if alt_form && fixed_prec == 0 && !s.contains('.') && !out.push_char('.') {
            return false;
        }
        true
    }
}

/// Converts Rust's scientific format (e.g. `1.23e4`, `1e-3`) to C printf form
/// (e.g. `1.23e+04`, `1.e-03`) with explicit sign and at least 2 exponent digits.
fn normalize_exp_into<const N: usize>(
    out: &mut StackFmt<N>,
    raw_sci: &str,
    alt_form: bool,
    upper: bool,
    trim_trailing_zeros: bool,
) -> bool {
    let Some(e_pos) = raw_sci.find('e') else {
        return push_str(out, raw_sci);
    };

    let raw_mantissa = &raw_sci[..e_pos];
    let mantissa = if trim_trailing_zeros {
        trim_trailing_frac_zeros(raw_mantissa)
    } else {
        raw_mantissa
    };

    if !push_str(out, mantissa) {
        return false;
    }
    if alt_form && !mantissa.contains('.') && !out.push_char('.') {
        return false;
    }

    let exp_raw = &raw_sci[e_pos + 1..];
    let (exp_sign, exp_digits) = if let Some(rest) = exp_raw.strip_prefix('-') {
        ('-', rest)
    } else if let Some(rest) = exp_raw.strip_prefix('+') {
        ('+', rest)
    } else {
        ('+', exp_raw)
    };

    let exp_char = if upper { 'E' } else { 'e' };
    if !out.push_char(exp_char) || !out.push_char(exp_sign) {
        return false;
    }
    if exp_digits.len() == 1 && !out.push_char('0') {
        return false;
    }
    push_str(out, exp_digits)
}

fn trim_trailing_frac_zeros(s: &str) -> &str {
    let Some(dot) = s.find('.') else {
        return s;
    };
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > dot + 1 && bytes[end - 1] == b'0' {
        end -= 1;
    }
    if end == dot + 1 {
        end = dot;
    }
    &s[..end]
}

fn parse_signed_i32(s: &str) -> i32 {
    let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    let mut val: i32 = 0;
    for &b in digits.as_bytes() {
        if b.is_ascii_digit() {
            val = val.saturating_mul(10).saturating_add((b - b'0') as i32);
        }
    }
    if neg { -val } else { val }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt<const N: usize>(value: ScalarValue, spec: &str) -> StackFmt<N> {
        let mut buf = StackFmt::<N>::new();
        assert!(format_scalar(&mut buf, value, spec));
        buf
    }

    #[test]
    fn parse_find_start_end_and_trim() {
        assert_eq!(parse_format_find_start("plain"), 5);
        assert_eq!(parse_format_find_start("100%%"), 5);
        assert_eq!(parse_format_find_start("100%% %.2f%%"), 6);
        assert_eq!(parse_format_find_end("%.2f%%"), 4);
        assert_eq!(parse_format_find_end("%02X"), 4);
        assert_eq!(parse_format_find_end("%lld ms"), 4);
        assert_eq!(parse_format_find_end("%I64u"), 5);
        assert_eq!(parse_format_find_end("%%"), 2);
        assert_eq!(parse_format_find_end("%"), 1);

        assert_eq!(parse_format_trim_decorations("Ratio: %.3f rad"), "%.3f");
        assert_eq!(parse_format_trim_decorations("%% %02X %%"), "%02X");
        assert_eq!(parse_format_trim_decorations("no spec"), "");

        let mut trimmed = StackFmt::<16>::new();
        assert!(parse_format_trim_decorations_into("val=%+08.2f!", &mut trimmed));
        assert_eq!(trimmed.as_str(), "%+08.2f");
    }

    #[test]
    fn parse_precision_semantics() {
        assert_eq!(parse_format_precision("%.3f", 6), 3);
        assert_eq!(parse_format_precision("%.0f", 6), 0);
        assert_eq!(parse_format_precision("%.f", 6), 0);
        assert_eq!(parse_format_precision("%f", 6), 6);
        assert_eq!(parse_format_precision("%10.2f", 3), 2);
        assert_eq!(parse_format_precision("%% %.4e%%", 2), 4);
        assert_eq!(parse_format_precision("%d", -1), -1);
        assert_eq!(parse_format_precision("%.*f", 3), 3);
    }

    #[test]
    fn signed_and_unsigned_integers() {
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "%d").as_str(), "0");
        assert_eq!(fmt::<64>(ScalarValue::S32(-42), "%d").as_str(), "-42");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "%+d").as_str(), "+42");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "% d").as_str(), " 42");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "%+ d").as_str(), "+42");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "%5d").as_str(), "   42");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "%-5d").as_str(), "42   ");
        assert_eq!(fmt::<64>(ScalarValue::S32(-7), "%05d").as_str(), "-0007");
        assert_eq!(fmt::<64>(ScalarValue::S32(7), "%05.2d").as_str(), "   07");
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "%.0d").as_str(), "");
        assert_eq!(fmt::<64>(ScalarValue::S32(i32::MIN), "%d").as_str(), "-2147483648");
        assert_eq!(
            fmt::<64>(ScalarValue::S64(i64::MIN), "%lld").as_str(),
            "-9223372036854775808"
        );
        assert_eq!(
            fmt::<64>(ScalarValue::U32(u32::MAX), "%u").as_str(),
            "4294967295"
        );
        assert_eq!(
            fmt::<64>(ScalarValue::U32(u32::MAX), "%d").as_str(),
            "-1"
        );
        assert_eq!(
            fmt::<64>(ScalarValue::U64(u64::MAX), "%llu").as_str(),
            "18446744073709551615"
        );
        assert_eq!(
            fmt::<64>(ScalarValue::S64(-123), "%I64d").as_str(),
            "-123"
        );
    }

    #[test]
    fn hex_and_octal_formatting() {
        assert_eq!(fmt::<64>(ScalarValue::U32(0x0A), "%02X").as_str(), "0A");
        assert_eq!(fmt::<64>(ScalarValue::U32(0x00), "%02X").as_str(), "00");
        assert_eq!(fmt::<64>(ScalarValue::U32(0xFF), "%02X").as_str(), "FF");
        assert_eq!(fmt::<64>(ScalarValue::U32(0x1A3), "%02X").as_str(), "1A3");
        assert_eq!(fmt::<64>(ScalarValue::U32(0x0A), "%02x").as_str(), "0a");
        assert_eq!(fmt::<64>(ScalarValue::U32(0x0A), "%#04X").as_str(), "0X0A");
        assert_eq!(fmt::<64>(ScalarValue::U32(0x0A), "%#x").as_str(), "0xa");
        assert_eq!(fmt::<64>(ScalarValue::U32(0), "%#X").as_str(), "0");
        assert_eq!(
            fmt::<64>(ScalarValue::S32(-1), "%X").as_str(),
            "FFFFFFFF"
        );
        assert_eq!(
            fmt::<64>(ScalarValue::U32(0xDEAD_BEEF), "0x%08X").as_str(),
            "0xDEADBEEF"
        );
        assert_eq!(fmt::<64>(ScalarValue::U32(0), "%#o").as_str(), "0");
        assert_eq!(fmt::<64>(ScalarValue::U32(0), "%#.0o").as_str(), "0");
        assert_eq!(fmt::<64>(ScalarValue::U32(8), "%#o").as_str(), "010");
        assert_eq!(fmt::<64>(ScalarValue::U32(8), "%#.3o").as_str(), "010");
        assert_eq!(fmt::<64>(ScalarValue::U32(8), "%#.2o").as_str(), "010");
    }

    #[test]
    fn fixed_and_scientific_floats() {
        assert_eq!(fmt::<64>(ScalarValue::F64(core::f64::consts::PI), "%.2f").as_str(), "3.14");
        assert_eq!(fmt::<64>(ScalarValue::F64(core::f64::consts::PI), "%.3f").as_str(), "3.142");
        assert_eq!(fmt::<64>(ScalarValue::F64(2.5), "%f").as_str(), "2.500000");
        assert_eq!(fmt::<64>(ScalarValue::F64(2.0), "%.0f").as_str(), "2");
        assert_eq!(fmt::<64>(ScalarValue::F64(2.0), "%#.0f").as_str(), "2.");
        assert_eq!(fmt::<64>(ScalarValue::F64(-0.0), "%.2f").as_str(), "-0.00");
        assert_eq!(fmt::<64>(ScalarValue::F64(1.5), "%08.2f").as_str(), "00001.50");
        assert_eq!(fmt::<64>(ScalarValue::F64(-1.5), "%08.2f").as_str(), "-0001.50");
        assert_eq!(fmt::<64>(ScalarValue::F64(1.5), "%+8.2f").as_str(), "   +1.50");
        assert_eq!(fmt::<64>(ScalarValue::F64(1.5), "%-8.2f").as_str(), "1.50    ");

        assert_eq!(fmt::<64>(ScalarValue::F64(0.0), "%.2e").as_str(), "0.00e+00");
        assert_eq!(fmt::<64>(ScalarValue::F64(1234.5), "%.2e").as_str(), "1.23e+03");
        assert_eq!(fmt::<64>(ScalarValue::F64(1234.5), "%.2E").as_str(), "1.23E+03");
        assert_eq!(fmt::<64>(ScalarValue::F64(0.0012), "%.2e").as_str(), "1.20e-03");
        assert_eq!(fmt::<64>(ScalarValue::F64(1e123), "%.0e").as_str(), "1e+123");
        assert_eq!(fmt::<64>(ScalarValue::F64(1e123), "%#.0e").as_str(), "1.e+123");

        assert_eq!(fmt::<64>(ScalarValue::F64(f64::INFINITY), "%08.2f").as_str(), "     inf");
        assert_eq!(fmt::<64>(ScalarValue::F64(f64::NEG_INFINITY), "%F").as_str(), "-INF");
        assert_eq!(fmt::<64>(ScalarValue::F64(f64::NAN), "%f").as_str(), "nan");
        assert_eq!(fmt::<64>(ScalarValue::F64(f64::NAN), "%E").as_str(), "NAN");
    }

    #[test]
    fn general_float_formatting() {
        assert_eq!(fmt::<64>(ScalarValue::F64(0.0), "%g").as_str(), "0");
        assert_eq!(fmt::<64>(ScalarValue::F64(0.0), "%#g").as_str(), "0.00000");
        assert_eq!(fmt::<64>(ScalarValue::F64(123456.7), "%g").as_str(), "123457");
        assert_eq!(fmt::<64>(ScalarValue::F64(1234567.0), "%g").as_str(), "1.23457e+06");
        assert_eq!(fmt::<64>(ScalarValue::F64(0.0001), "%g").as_str(), "0.0001");
        assert_eq!(fmt::<64>(ScalarValue::F64(0.00001), "%g").as_str(), "1e-05");
        assert_eq!(fmt::<64>(ScalarValue::F64(99.999), "%.3g").as_str(), "100");
        assert_eq!(fmt::<64>(ScalarValue::F64(999.99), "%.3g").as_str(), "1e+03");
        assert_eq!(fmt::<64>(ScalarValue::F64(1.0), "%#.3g").as_str(), "1.00");
        assert_eq!(fmt::<64>(ScalarValue::F64(0.0001), "%#.3g").as_str(), "0.000100");
    }

    #[test]
    fn literals_escapes_and_utf8() {
        assert_eq!(fmt::<64>(ScalarValue::F32(50.0), "%.1f%%").as_str(), "50.0%");
        assert_eq!(fmt::<64>(ScalarValue::S32(42), "%% %d %%").as_str(), "% 42 %");
        assert_eq!(fmt::<64>(ScalarValue::S32(16), "%d ms").as_str(), "16 ms");
        assert_eq!(fmt::<64>(ScalarValue::F64(21.5), "%.1f°C").as_str(), "21.5°C");
        assert_eq!(fmt::<64>(ScalarValue::F64(9.99), "€%.2f").as_str(), "€9.99");
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "100%% ready").as_str(), "100% ready");
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "plain").as_str(), "plain");
        // Malformed specifier stays literal and does not panic on UTF-8.
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "bad %é").as_str(), "bad %é");
        assert_eq!(fmt::<64>(ScalarValue::S32(0), "end %").as_str(), "end %");
    }

    #[test]
    fn ex_defaults_typed_helpers_and_truncation() {
        let mut buf = StackFmt::<32>::new();
        assert!(format_scalar_ex(&mut buf, DataType::S32, ScalarValue::S32(-9), None));
        assert_eq!(buf.as_str(), "-9");

        assert!(format_scalar_ex(&mut buf, DataType::F32, ScalarValue::F32(1.25), Some("")));
        assert_eq!(buf.as_str(), "1.250");

        assert!(format_scalar_ex(&mut buf, DataType::U32, ScalarValue::U32(255), Some("%02X")));
        assert_eq!(buf.as_str(), "FF");

        assert!(format_i32(&mut buf, 7, "%03d"));
        assert_eq!(buf.as_str(), "007");
        assert!(format_u32(&mut buf, 10, "%X"));
        assert_eq!(buf.as_str(), "A");
        assert!(format_i64(&mut buf, -5, "%lld"));
        assert_eq!(buf.as_str(), "-5");
        assert!(format_u64(&mut buf, 99, "%llu"));
        assert_eq!(buf.as_str(), "99");
        assert!(format_f32(&mut buf, 3.5, "%.1f"));
        assert_eq!(buf.as_str(), "3.5");
        assert!(format_f64(&mut buf, 12.0, "%.2e"));
        assert_eq!(buf.as_str(), "1.20e+01");

        // append_scalar preserves existing buffer content.
        buf.clear();
        assert!(append_scalar(&mut buf, ScalarValue::S32(10), "x=%d"));
        assert!(append_scalar(&mut buf, ScalarValue::S32(20), ", y=%d"));
        assert_eq!(buf.as_str(), "x=10, y=20");

        // Truncation returns false without panicking.
        let mut tiny = StackFmt::<4>::new();
        assert!(!format_scalar(&mut tiny, ScalarValue::S32(123456), "%d"));
        assert_eq!(tiny.as_str(), "1234");
    }
}

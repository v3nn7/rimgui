// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe-Rust `printf`-style scalar format parser, zero-allocation formatter
//! ([`StackFmt`]), and tolerant scalar text parser matching Dear ImGui's
//! `DataTypeFormatString` / `DataTypeApplyFromText`.
//!
//! Supported `printf` conversion specifiers:
//! - Flags: `-` (left-align), `+` (always sign), `' '` (space sign), `#` (alternate form),
//!   `0` (zero-pad)
//! - Width: decimal minimum field width (up to [`MAX_WIDTH`])
//! - Precision: `.N` or bare `.` (meaning `0`), up to [`MAX_PRECISION`]
//! - Length modifiers: `hh`, `h`, `l`, `ll`, `j`, `z`, `t`, `L`, `q`, `I32`, `I64`, `I`
//! - Conversions: `d`, `i`, `u`, `x`, `X`, `o`, `f`, `F`, `e`, `E`, `g`, `G`
//! - Literal prefix and suffix text around the conversion (e.g. `"%.2f ms"`, `"0x%08X"`,
//!   `"$%.2f"`, `"%d%%"`), with `%%` unescaped to `%`
//!
//! Supported text parsing features (`DataTypeApplyFromText`):
//! - Automatic stripping of matching prefix/suffix literals from a format string
//! - Radix inference from the format specifier (`%x`/`%X` -> 16, `%o` -> 8, `%d`/`%i`/`%u` -> 10)
//!   and numeric prefixes (`0x`/`0X`, `0o`/`0O`, `0b`/`0B`)
//! - Optional visual separators (`_` underscores, opt-in `,` thousands commas)
//! - Exact signed/unsigned overflow checking including `i32::MIN` and `i64::MIN`
//! - Special floating-point tokens (`inf`, `+inf`, `-inf`, `infinity`, `nan`, `-nan`, `-0.0`)
//! - Scientific notation floats (`1e-3`, `6.022E+23`, `.5`, `5.`)
//! - Both lenient Dear ImGui mode (allowing trailing junk and missing decorations) and strict mode
//!
//! This module contains zero external dependencies, zero `unsafe`, zero `static mut`,
//! and performs zero heap allocations across its formatting and parsing APIs.

use core::fmt::Write as _;
use core::ops::{BitAnd, BitOr, BitOrAssign};

use crate::types::{DataType, StackFmt};

// ---------------------------------------------------------------------------
// Module constants
// ---------------------------------------------------------------------------

/// Lowercase hexadecimal digit table.
const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Uppercase hexadecimal digit table.
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Maximum accepted minimum field width in a parsed format specifier.
pub const MAX_WIDTH: usize = 4096;

/// Maximum accepted precision in a parsed format specifier.
pub const MAX_PRECISION: usize = 128;

/// Stack scratch size for `f`/`F` formatting (`f64::MAX` has 309 integer digits
/// + `.` + up to [`MAX_PRECISION`] fractional digits = 438 bytes <= 512).
const FLOAT_FIXED_SCRATCH: usize = 512;

/// Stack scratch size for `e`/`E` and `g`/`G` scientific formatting
/// (`1 + 1 + MAX_PRECISION + 1 + 1 + 3 = 135 <= 192`).
const FLOAT_EXP_SCRATCH: usize = 192;

/// Maximum number of digits needed for an unsigned 64-bit integer in base 8 (22 digits).
const MAX_INT_DIGITS: usize = 64;

// ---------------------------------------------------------------------------
// Flags, Kind, Length, Spec
// ---------------------------------------------------------------------------

/// Bitflags representing standard C `printf` format flags (`-`, `+`, `' '`, `#`, `0`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PrintfFlags(u8);

impl PrintfFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// `-` flag: left-justify within the given field width (overrides `ZERO_PAD`).
    pub const LEFT_ALIGN: Self = Self(1 << 0);
    /// `+` flag: always emit an explicit `+` or `-` sign for signed/float conversions
    /// (overrides `SPACE_SIGN`).
    pub const PLUS_SIGN: Self = Self(1 << 1);
    /// `' '` flag: emit a leading space for non-negative signed/float conversions.
    pub const SPACE_SIGN: Self = Self(1 << 2);
    /// `#` flag: alternate form (`0` for octal, `0x`/`0X` for nonzero hex, always decimal
    /// point for floats, retain trailing zeros for `g`/`G`).
    pub const ALT_FORM: Self = Self(1 << 3);
    /// `0` flag: left-pad numeric values with zeros instead of spaces (ignored when
    /// `LEFT_ALIGN` is set, or for integers when an explicit precision is given).
    pub const ZERO_PAD: Self = Self(1 << 4);

    /// Returns an empty flag set.
    #[inline]
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Returns the raw bit pattern.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Constructs flags from raw bits, discarding unknown bits.
    #[inline]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & 0b0001_1111)
    }

    /// Returns `true` if no flags are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if every bit in `other` is set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns the union of `self` and `other`.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Inserts all bits from `other` into `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Removes all bits in `other` from `self`.
    #[inline]
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Returns `true` if [`Self::LEFT_ALIGN`] (`-`) is set.
    #[inline]
    pub const fn left_align(self) -> bool {
        self.contains(Self::LEFT_ALIGN)
    }

    /// Returns `true` if [`Self::PLUS_SIGN`] (`+`) is set.
    #[inline]
    pub const fn plus_sign(self) -> bool {
        self.contains(Self::PLUS_SIGN)
    }

    /// Returns `true` if [`Self::SPACE_SIGN`] (`' '`) is set.
    #[inline]
    pub const fn space_sign(self) -> bool {
        self.contains(Self::SPACE_SIGN)
    }

    /// Returns `true` if [`Self::ALT_FORM`] (`#`) is set.
    #[inline]
    pub const fn alt_form(self) -> bool {
        self.contains(Self::ALT_FORM)
    }

    /// Returns `true` if [`Self::ZERO_PAD`] (`0`) is set.
    #[inline]
    pub const fn zero_pad(self) -> bool {
        self.contains(Self::ZERO_PAD)
    }

    /// Normalizes conflicting C99 flags: `-` clears `0`, and `+` clears `' '`.
    #[inline]
    pub const fn normalize(self) -> Self {
        let mut bits = self.0;
        if (bits & Self::LEFT_ALIGN.0) != 0 {
            bits &= !Self::ZERO_PAD.0;
        }
        if (bits & Self::PLUS_SIGN.0) != 0 {
            bits &= !Self::SPACE_SIGN.0;
        }
        Self(bits)
    }
}

impl BitOr for PrintfFlags {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for PrintfFlags {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitOrAssign for PrintfFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Supported scalar `printf` conversion specifiers (`d/i/u/x/X/o/f/F/e/E/g/G`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrintfKind {
    /// `%d` — signed decimal integer.
    D,
    /// `%i` — signed decimal integer (synonym of `%d` for formatting).
    I,
    /// `%u` — unsigned decimal integer.
    U,
    /// `%x` — unsigned lowercase hexadecimal integer.
    XLower,
    /// `%X` — unsigned uppercase hexadecimal integer.
    XUpper,
    /// `%o` — unsigned octal integer.
    O,
    /// `%f` — fixed-point decimal float (`inf`, `nan`).
    FLower,
    /// `%F` — fixed-point decimal float (`INF`, `NAN`).
    FUpper,
    /// `%e` — scientific notation float (`e`, `inf`, `nan`).
    ELower,
    /// `%E` — scientific notation float (`E`, `INF`, `NAN`).
    EUpper,
    /// `%g` — general shortest-form float (`e`/`f`, `inf`, `nan`).
    GLower,
    /// `%G` — general shortest-form float (`E`/`F`, `INF`, `NAN`).
    GUpper,
}

impl PrintfKind {
    /// Parses a single ASCII conversion specifier byte.
    #[inline]
    pub const fn from_byte(b: u8) -> Option<Self> {
        match b {
            b'd' => Some(Self::D),
            b'i' => Some(Self::I),
            b'u' => Some(Self::U),
            b'x' => Some(Self::XLower),
            b'X' => Some(Self::XUpper),
            b'o' => Some(Self::O),
            b'f' => Some(Self::FLower),
            b'F' => Some(Self::FUpper),
            b'e' => Some(Self::ELower),
            b'E' => Some(Self::EUpper),
            b'g' => Some(Self::GLower),
            b'G' => Some(Self::GUpper),
            _ => None,
        }
    }

    /// Returns the canonical ASCII conversion character.
    #[inline]
    pub const fn as_char(self) -> char {
        match self {
            Self::D => 'd',
            Self::I => 'i',
            Self::U => 'u',
            Self::XLower => 'x',
            Self::XUpper => 'X',
            Self::O => 'o',
            Self::FLower => 'f',
            Self::FUpper => 'F',
            Self::ELower => 'e',
            Self::EUpper => 'E',
            Self::GLower => 'g',
            Self::GUpper => 'G',
        }
    }

    /// Returns `true` for integer conversions (`d`, `i`, `u`, `o`, `x`, `X`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::D | Self::I | Self::U | Self::O | Self::XLower | Self::XUpper
        )
    }

    /// Returns `true` for signed integer conversions (`d`, `i`).
    #[inline]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::D | Self::I)
    }

    /// Returns `true` for unsigned integer conversions (`u`, `o`, `x`, `X`).
    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U | Self::O | Self::XLower | Self::XUpper)
    }

    /// Returns `true` for floating-point conversions (`f`, `F`, `e`, `E`, `g`, `G`).
    #[inline]
    pub const fn is_float(self) -> bool {
        !self.is_integer()
    }

    /// Returns `true` for uppercase conversions (`X`, `F`, `E`, `G`).
    #[inline]
    pub const fn is_uppercase(self) -> bool {
        matches!(self, Self::XUpper | Self::FUpper | Self::EUpper | Self::GUpper)
    }

    /// Returns the numeric base for integer conversions (`8`, `10`, or `16`),
    /// or `None` for floating-point conversions.
    #[inline]
    pub const fn radix(self) -> Option<u32> {
        match self {
            Self::D | Self::I | Self::U => Some(10),
            Self::O => Some(8),
            Self::XLower | Self::XUpper => Some(16),
            Self::FLower
            | Self::FUpper
            | Self::ELower
            | Self::EUpper
            | Self::GLower
            | Self::GUpper => None,
        }
    }
}

/// Optional C/MSVC `printf` length modifier preceding the conversion character.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrintfLength {
    /// No length modifier.
    #[default]
    None,
    /// `hh` (`signed char` / `unsigned char`).
    Hh,
    /// `h` (`short` / `unsigned short`).
    H,
    /// `l` (`long` / `unsigned long`).
    L,
    /// `ll` (`long long` / `unsigned long long`).
    Ll,
    /// `j` (`intmax_t` / `uintmax_t`).
    J,
    /// `z` (`size_t` / `ssize_t`).
    Z,
    /// `t` (`ptrdiff_t`).
    T,
    /// `L` (`long double`).
    BigL,
    /// `q` (BSD/legacy 64-bit).
    Q,
    /// `I32` (MSVC 32-bit).
    I32,
    /// `I64` (MSVC 64-bit).
    I64,
    /// `I` (MSVC pointer-width).
    I,
}

impl PrintfLength {
    /// Parses a length modifier from the start of `bytes`, returning
    /// `(modifier, bytes_consumed)`.
    #[inline]
    pub const fn parse_prefix(bytes: &[u8]) -> (Self, usize) {
        if bytes.is_empty() {
            return (Self::None, 0);
        }
        match bytes[0] {
            b'h' => {
                if bytes.len() >= 2 && bytes[1] == b'h' {
                    (Self::Hh, 2)
                } else {
                    (Self::H, 1)
                }
            }
            b'l' => {
                if bytes.len() >= 2 && bytes[1] == b'l' {
                    (Self::Ll, 2)
                } else {
                    (Self::L, 1)
                }
            }
            b'j' => (Self::J, 1),
            b'z' => (Self::Z, 1),
            b't' => (Self::T, 1),
            b'L' => (Self::BigL, 1),
            b'q' => (Self::Q, 1),
            b'I' => {
                if bytes.len() >= 3 && bytes[1] == b'3' && bytes[2] == b'2' {
                    (Self::I32, 3)
                } else if bytes.len() >= 3 && bytes[1] == b'6' && bytes[2] == b'4' {
                    (Self::I64, 3)
                } else {
                    (Self::I, 1)
                }
            }
            _ => (Self::None, 0),
        }
    }
}

/// Parsed `printf` conversion specification together with its byte span inside
/// the original format string.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PrintfSpec {
    /// Active format flags (`-`, `+`, `' '`, `#`, `0`).
    pub flags: PrintfFlags,
    /// Optional minimum field width.
    pub width: Option<usize>,
    /// Optional explicit precision (`.N`, or `Some(0)` for bare `.`).
    pub precision: Option<usize>,
    /// Optional length modifier (`ll`, `I64`, `z`, etc.).
    pub length: PrintfLength,
    /// Conversion character (`d/i/u/x/X/o/f/F/e/E/g/G`).
    pub kind: PrintfKind,
    /// Byte offset of the leading `%` in the source format string.
    pub spec_start: usize,
    /// Exclusive byte offset just past the conversion character.
    pub spec_end: usize,
}

impl PrintfSpec {
    /// Creates a minimal default specification for `kind`.
    #[inline]
    pub const fn default_for(kind: PrintfKind) -> Self {
        Self {
            flags: PrintfFlags::NONE,
            width: None,
            precision: None,
            length: PrintfLength::None,
            kind,
            spec_start: 0,
            spec_end: 0,
        }
    }

    /// Returns the effective precision according to C99 rules:
    /// - Integer conversions default to `1` when omitted.
    /// - `f`/`F`/`e`/`E`/`g`/`G` default to `6` when omitted.
    /// - For `g`/`G`, an explicit precision of `0` is treated as `1`.
    #[inline]
    pub const fn effective_precision(&self) -> usize {
        match self.kind {
            PrintfKind::D
            | PrintfKind::I
            | PrintfKind::U
            | PrintfKind::O
            | PrintfKind::XLower
            | PrintfKind::XUpper => match self.precision {
                Some(p) => p,
                None => 1,
            },
            PrintfKind::FLower | PrintfKind::FUpper | PrintfKind::ELower | PrintfKind::EUpper => {
                match self.precision {
                    Some(p) => {
                        if p > MAX_PRECISION {
                            MAX_PRECISION
                        } else {
                            p
                        }
                    }
                    None => 6,
                }
            }
            PrintfKind::GLower | PrintfKind::GUpper => match self.precision {
                Some(0) => 1,
                Some(p) => {
                    if p > MAX_PRECISION {
                        MAX_PRECISION
                    } else {
                        p
                    }
                }
                None => 6,
            },
        }
    }

    /// Returns the raw literal prefix slice preceding this specifier inside `fmt`.
    #[inline]
    pub fn prefix_in<'a>(&self, fmt: &'a str) -> &'a str {
        let end = self.spec_start.min(fmt.len());
        fmt.get(..end).unwrap_or("")
    }

    /// Returns the raw conversion specifier slice inside `fmt`.
    #[inline]
    pub fn raw_spec_in<'a>(&self, fmt: &'a str) -> &'a str {
        if self.spec_start <= self.spec_end && self.spec_end <= fmt.len() {
            fmt.get(self.spec_start..self.spec_end).unwrap_or("")
        } else {
            ""
        }
    }

    /// Returns the raw literal suffix slice following this specifier inside `fmt`.
    #[inline]
    pub fn suffix_in<'a>(&self, fmt: &'a str) -> &'a str {
        let start = self.spec_end.min(fmt.len());
        fmt.get(start..).unwrap_or("")
    }

    /// Returns `true` if `self` is compatible with formatting `dt`.
    #[inline]
    pub const fn matches_data_type(&self, dt: DataType) -> bool {
        match dt {
            DataType::S32 | DataType::U32 | DataType::S64 | DataType::U64 => {
                self.kind.is_integer()
            }
            DataType::F32 | DataType::F64 => self.kind.is_float(),
        }
    }
}

/// A parsed format string split into literal prefix, conversion specification,
/// and literal suffix (e.g. `"0x%08X"` -> prefix `"0x"`, spec `%08X`, suffix `""`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParsedFormat<'a> {
    /// Raw prefix text before `%` (may contain `%%` escapes).
    pub prefix: &'a str,
    /// Parsed first conversion specifier.
    pub spec: PrintfSpec,
    /// Raw suffix text after the conversion character (may contain `%%` escapes).
    pub suffix: &'a str,
}

impl<'a> ParsedFormat<'a> {
    /// Returns `true` if either prefix or suffix literal text is non-empty.
    #[inline]
    pub const fn has_decorations(&self) -> bool {
        !self.prefix.is_empty() || !self.suffix.is_empty()
    }

    /// Returns the trimmed conversion specifier slice from the original format string.
    #[inline]
    pub fn trimmed(&self, original: &'a str) -> &'a str {
        self.spec.raw_spec_in(original)
    }

    /// Writes the unescaped prefix (`%%` -> `%`) into `out`.
    #[inline]
    pub fn write_prefix<const N: usize>(&self, out: &mut StackFmt<N>) -> Result<(), FormatError> {
        write_unescaped_literal(self.prefix, out)
    }

    /// Writes the unescaped suffix (`%%` -> `%`) into `out`.
    #[inline]
    pub fn write_suffix<const N: usize>(&self, out: &mut StackFmt<N>) -> Result<(), FormatError> {
        write_unescaped_literal(self.suffix, out)
    }

    /// Strips matching prefix and suffix literals (unescaping `%%` -> `%`) from
    /// user-entered `text`.
    ///
    /// When `strict` is `false` (Dear ImGui default), missing prefix or suffix
    /// decorations are silently skipped so users can type raw numbers like
    /// `"12.5"` into a `"%.2f ms"` field. When `strict` is `true`, missing
    /// non-empty prefix/suffix literals return `Err(ScalarParseError::InvalidSyntax)`.
    pub fn strip_from_input<'b>(
        &self,
        text: &'b str,
        strict: bool,
    ) -> Result<&'b str, ScalarParseError> {
        let mut s = text.trim();

        if !self.prefix.is_empty() {
            let trimmed_raw_prefix = self.prefix.trim_start();
            if let Some(rest) = match_unescaped_prefix(s, trimmed_raw_prefix) {
                s = rest;
            } else if strict {
                // Also try matching exact prefix (including any leading spaces).
                if let Some(rest) = match_unescaped_prefix(text, self.prefix) {
                    s = rest;
                } else {
                    return Err(ScalarParseError::InvalidSyntax);
                }
            }
        }

        if !self.suffix.is_empty() {
            let trimmed_raw_suffix = self.suffix.trim_end();
            if let Some(rest) = match_unescaped_suffix(s, trimmed_raw_suffix) {
                s = rest;
            } else if let Some(rest) = match_unescaped_suffix(s, self.suffix.trim()) {
                s = rest;
            } else if strict {
                return Err(ScalarParseError::InvalidSyntax);
            }
        }

        Ok(s.trim())
    }
}

// ---------------------------------------------------------------------------
// Scalar value & Error types
// ---------------------------------------------------------------------------

/// Typed scalar value matching [`DataType`] (`ImGuiDataType_`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ScalarVal {
    S32(i32),
    U32(u32),
    S64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
}

impl ScalarVal {
    /// Returns the corresponding [`DataType`] tag.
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

    /// Converts this value as a signed `i64` (bit-preserving for 64-bit, sign-extending
    /// for `S32`, zero-extending for `U32`, rounding for floats).
    #[inline]
    pub fn as_i64(self) -> i64 {
        match self {
            Self::S32(v) => v as i64,
            Self::U32(v) => v as i64,
            Self::S64(v) => v,
            Self::U64(v) => v as i64,
            Self::F32(v) => (v as f64).round() as i64,
            Self::F64(v) => v.round() as i64,
        }
    }

    /// Converts this value as an unsigned `u64` (zero-extending `U32`, masking
    /// `S32` to 32 bits matching C variadic `printf("%X", int)`).
    #[inline]
    pub fn as_u64(self) -> u64 {
        match self {
            Self::S32(v) => (v as u32) as u64,
            Self::U32(v) => v as u64,
            Self::S64(v) => v as u64,
            Self::U64(v) => v,
            Self::F32(v) => (v as f64).round() as i64 as u64,
            Self::F64(v) => v.round() as i64 as u64,
        }
    }

    /// Converts this value to `f64` (matching C variadic `float` -> `double` promotion).
    #[inline]
    pub fn as_f64(self) -> f64 {
        match self {
            Self::S32(v) => v as f64,
            Self::U32(v) => v as f64,
            Self::S64(v) => v as f64,
            Self::U64(v) => v as f64,
            Self::F32(v) => v as f64,
            Self::F64(v) => v,
        }
    }
}

/// Errors produced by [`parse_printf_spec`] and [`parse_format_parts`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrintfParseError {
    /// Format string was empty.
    EmptyFormat,
    /// No unescaped `%` conversion specifier was found.
    MissingSpecifier,
    /// Format string ended before a conversion character was reached.
    UnterminatedSpecifier,
    /// Conversion character is not one of `d/i/u/x/X/o/f/F/e/E/g/G`.
    InvalidConversion(char),
    /// Field width exceeded [`MAX_WIDTH`] or overflowed `usize`.
    WidthOverflow,
    /// Precision exceeded [`MAX_PRECISION`] or overflowed `usize`.
    PrecisionOverflow,
    /// Dynamic `*` width is not supported for scalar format strings.
    DynamicWidthUnsupported,
    /// Dynamic `.*` precision is not supported for scalar format strings.
    DynamicPrecisionUnsupported,
}

/// Errors produced by formatting functions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FormatError {
    /// The destination [`StackFmt`] (or internal scratch buffer) could not hold the output.
    BufferOverflow,
    /// The conversion specifier kind does not match the formatter being invoked
    /// (e.g. passing `%f` to [`format_i64_spec`] or `%d` to [`format_f64_spec`]).
    KindMismatch,
    /// The format string itself failed to parse.
    InvalidFormat(PrintfParseError),
}

impl From<PrintfParseError> for FormatError {
    #[inline]
    fn from(err: PrintfParseError) -> Self {
        Self::InvalidFormat(err)
    }
}

/// Errors produced by scalar text parsing functions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScalarParseError {
    /// Input contained no parseable digits or tokens after trimming/stripping.
    Empty,
    /// Input did not match valid numeric syntax or required decorations.
    InvalidSyntax,
    /// Parsed magnitude exceeded the target type's maximum representable value.
    Overflow,
    /// Parsed value was below the target type's minimum (e.g. negative input for unsigned).
    Underflow,
    /// Encountered a digit invalid for the selected radix.
    InvalidDigit,
    /// Non-whitespace characters remained after parsing in strict mode.
    TrailingChars,
}

/// Configuration controlling how [`parse_scalar_text_with_options`] parses user input.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ParseOptions {
    /// Accept `0x`/`0X` prefixes for hexadecimal integer literals.
    pub allow_hex_prefix: bool,
    /// Accept `0o`/`0O` prefixes for octal integer literals.
    pub allow_octal_prefix: bool,
    /// Accept `0b`/`0B` prefixes for binary integer literals.
    pub allow_binary_prefix: bool,
    /// Skip ASCII `_` visual digit separators (e.g. `1_000_000`).
    pub allow_underscores: bool,
    /// Skip ASCII `,` thousands separators (e.g. `1,234.56`). Off by default.
    pub allow_thousands_commas: bool,
    /// Accept `inf`, `infinity`, and `nan` (case-insensitive, optionally signed) for floats.
    pub allow_special_floats: bool,
    /// Ignore trailing characters after the parsed number (matching `sscanf`/`strtod`
    /// behavior in Dear ImGui's `DataTypeApplyFromText`).
    pub allow_trailing_junk: bool,
    /// Strip prefix/suffix literals inferred from the format string (e.g. `"%.2f ms"`).
    pub strip_format_decorations: bool,
    /// Require prefix/suffix literals to be present when stripping decorations.
    pub strict_decorations: bool,
    /// Explicit radix override (`2..=36`), taking precedence over format specifier & prefixes.
    pub base_override: Option<u32>,
}

impl Default for ParseOptions {
    #[inline]
    fn default() -> Self {
        Self::lenient()
    }
}

impl ParseOptions {
    /// Dear ImGui-compatible lenient parsing options: strips format decorations
    /// gracefully, accepts `0x`/`0o`/`0b`, `_`, special floats, and trailing junk.
    #[inline]
    pub const fn lenient() -> Self {
        Self {
            allow_hex_prefix: true,
            allow_octal_prefix: true,
            allow_binary_prefix: true,
            allow_underscores: true,
            allow_thousands_commas: false,
            allow_special_floats: true,
            allow_trailing_junk: true,
            strip_format_decorations: true,
            strict_decorations: false,
            base_override: None,
        }
    }

    /// Strict parsing options: rejects trailing characters and requires matching
    /// format decorations when a format string is supplied.
    #[inline]
    pub const fn strict() -> Self {
        Self {
            allow_hex_prefix: true,
            allow_octal_prefix: true,
            allow_binary_prefix: true,
            allow_underscores: false,
            allow_thousands_commas: false,
            allow_special_floats: true,
            allow_trailing_junk: false,
            strip_format_decorations: true,
            strict_decorations: true,
            base_override: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Format scanning & parsing helpers (ImParseFormat*)
// ---------------------------------------------------------------------------

/// Returns the byte index of the first unescaped `%` conversion specifier in `fmt`,
/// skipping `%%` escapes (`ImParseFormatFindStart`).
///
/// Returns `None` if no unescaped `%` exists.
pub fn find_format_start(fmt: &str) -> Option<usize> {
    let bytes = fmt.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                i += 2;
                continue;
            }
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Given a slice starting at `'%'`, returns the exclusive byte offset just past
/// the conversion specifier (`ImParseFormatFindEnd`).
///
/// If the slice does not begin with `'%'`, returns `0`.
pub fn find_format_end(fmt_from_percent: &str) -> usize {
    let bytes = fmt_from_percent.as_bytes();
    if bytes.is_empty() || bytes[0] != b'%' {
        return 0;
    }

    let mut i = 1;

    // Flags
    while i < bytes.len()
        && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0')
    {
        i += 1;
    }

    // Width (decimal digits or '*')
    if i < bytes.len() && bytes[i] == b'*' {
        i += 1;
    } else {
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }

    // Precision ('.' followed by decimal digits or '*')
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
    let (_, len_bytes) = PrintfLength::parse_prefix(&bytes[i..]);
    i += len_bytes;

    // Conversion character
    if i < bytes.len() && PrintfKind::from_byte(bytes[i]).is_some() {
        i += 1;
    }

    i
}

/// Returns the first conversion specifier substring without surrounding literals
/// (`ImParseFormatTrimDecorations`). Returns `""` if no specifier is present.
pub fn trim_decorations(fmt: &str) -> &str {
    match find_format_start(fmt) {
        Some(start) => {
            let end = start + find_format_end(&fmt[start..]);
            &fmt[start..end]
        }
        None => "",
    }
}

/// Clears `out` and writes the trimmed conversion specifier substring without
/// surrounding literals (`ImParseFormatTrimDecorations`).
///
/// Returns `true` if the trimmed specifier fit in `out`.
pub fn trim_decorations_to<const N: usize>(fmt: &str, out: &mut StackFmt<N>) -> bool {
    out.clear();
    let trimmed = trim_decorations(fmt);
    out.write_str(trimmed).is_ok()
}

/// Parses the explicit decimal precision of the first conversion specifier in
/// `fmt`, returning `default_precision` when none is specified or `fmt` is invalid
/// (`ImParseFormatPrecision`).
pub fn parse_format_precision(fmt: &str, default_precision: i32) -> i32 {
    match parse_printf_spec(fmt) {
        Ok(spec) => match spec.precision {
            Some(p) => p.min(i32::MAX as usize) as i32,
            None => default_precision,
        },
        Err(_) => default_precision,
    }
}

/// Returns the canonical Dear ImGui default format string for `data_type`.
#[inline]
pub const fn default_format_for_data_type(data_type: DataType) -> &'static str {
    match data_type {
        DataType::S32 | DataType::S64 => "%d",
        DataType::U32 | DataType::U64 => "%u",
        DataType::F32 => "%.3f",
        DataType::F64 => "%.6f",
    }
}

/// Returns `fmt` if it contains a valid conversion specifier matching `data_type`,
/// otherwise falls back to [`default_format_for_data_type`].
pub fn sanitize_format_for_data_type(fmt: &str, data_type: DataType) -> &str {
    match parse_printf_spec(fmt) {
        Ok(spec) if spec.matches_data_type(data_type) => fmt,
        _ => default_format_for_data_type(data_type),
    }
}

/// Parses a decimal integer from the start of `bytes`, returning
/// `(Some(value), consumed)` when at least one digit is present, or `(None, 0)`.
fn parse_bounded_decimal(
    bytes: &[u8],
    max_value: usize,
) -> Result<(Option<usize>, usize), ()> {
    let mut i = 0;
    let mut val: usize = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        let digit = (bytes[i] - b'0') as usize;
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or(())?;
        if val > max_value {
            return Err(());
        }
        i += 1;
    }
    if i == 0 {
        Ok((None, 0))
    } else {
        Ok((Some(val), i))
    }
}

/// Parses the first `printf` conversion specification found in `fmt`.
///
/// Prefix and suffix literals (including escaped `%%`) are allowed around the
/// conversion specifier; their boundaries are recorded in [`PrintfSpec::spec_start`]
/// and [`PrintfSpec::spec_end`].
pub fn parse_printf_spec(fmt: &str) -> Result<PrintfSpec, PrintfParseError> {
    if fmt.is_empty() {
        return Err(PrintfParseError::EmptyFormat);
    }

    let start = find_format_start(fmt).ok_or(PrintfParseError::MissingSpecifier)?;
    let tail = &fmt[start..];
    let bytes = tail.as_bytes();
    let mut i = 1; // skip '%'

    // 1. Flags
    let mut flags = PrintfFlags::NONE;
    while i < bytes.len() {
        match bytes[i] {
            b'-' => flags.insert(PrintfFlags::LEFT_ALIGN),
            b'+' => flags.insert(PrintfFlags::PLUS_SIGN),
            b' ' => flags.insert(PrintfFlags::SPACE_SIGN),
            b'#' => flags.insert(PrintfFlags::ALT_FORM),
            b'0' => flags.insert(PrintfFlags::ZERO_PAD),
            _ => break,
        }
        i += 1;
    }
    flags = flags.normalize();

    // 2. Width
    let width = if i < bytes.len() && bytes[i] == b'*' {
        return Err(PrintfParseError::DynamicWidthUnsupported);
    } else {
        let (w, consumed) = parse_bounded_decimal(&bytes[i..], MAX_WIDTH)
            .map_err(|()| PrintfParseError::WidthOverflow)?;
        i += consumed;
        w
    };

    // 3. Precision
    let precision = if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        if i < bytes.len() && bytes[i] == b'*' {
            return Err(PrintfParseError::DynamicPrecisionUnsupported);
        }
        let (p, consumed) = parse_bounded_decimal(&bytes[i..], MAX_PRECISION)
            .map_err(|()| PrintfParseError::PrecisionOverflow)?;
        i += consumed;
        // Bare "." (e.g. "%.f" or "%.d") means precision 0 per C99.
        Some(p.unwrap_or(0))
    } else {
        None
    };

    // 4. Length modifier
    let (length, len_bytes) = PrintfLength::parse_prefix(&bytes[i..]);
    i += len_bytes;

    // 5. Conversion character
    if i >= bytes.len() {
        return Err(PrintfParseError::UnterminatedSpecifier);
    }
    let kind = match PrintfKind::from_byte(bytes[i]) {
        Some(k) => k,
        None => {
            let ch = tail[i..].chars().next().unwrap_or('?');
            return Err(PrintfParseError::InvalidConversion(ch));
        }
    };
    i += 1;

    Ok(PrintfSpec {
        flags,
        width,
        precision,
        length,
        kind,
        spec_start: start,
        spec_end: start + i,
    })
}

/// Parses `fmt` into its raw literal prefix, parsed [`PrintfSpec`], and raw literal suffix.
pub fn parse_format_parts(fmt: &str) -> Result<ParsedFormat<'_>, PrintfParseError> {
    let spec = parse_printf_spec(fmt)?;
    Ok(ParsedFormat {
        prefix: spec.prefix_in(fmt),
        spec,
        suffix: spec.suffix_in(fmt),
    })
}

// ---------------------------------------------------------------------------
// Literal unescaping & decoration matching helpers
// ---------------------------------------------------------------------------

/// Writes a literal slice into `out`, unescaping `%%` sequences into a single `%`.
fn write_unescaped_literal<const N: usize>(
    raw: &str,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    let mut rest = raw;
    while let Some(pos) = rest.find('%') {
        if pos > 0 {
            push_str(out, &rest[..pos])?;
        }
        push_ascii(out, b'%')?;
        let after = &rest[pos + 1..];
        if let Some(after_second) = after.strip_prefix('%') {
            rest = after_second;
        } else {
            rest = after;
        }
    }
    if !rest.is_empty() {
        push_str(out, rest)?;
    }
    Ok(())
}

/// Returns the byte length of `raw` after unescaping `%%` -> `%`.
fn unescaped_byte_len(raw: &str) -> usize {
    let bytes = raw.as_bytes();
    let mut i = 0;
    let mut len = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() && bytes[i + 1] == b'%' {
            len += 1;
            i += 2;
        } else {
            len += 1;
            i += 1;
        }
    }
    len
}

/// If `input` begins with the unescaped form of `raw_pattern`, returns the remaining slice.
fn match_unescaped_prefix<'a>(input: &'a str, raw_pattern: &str) -> Option<&'a str> {
    let ib = input.as_bytes();
    let pb = raw_pattern.as_bytes();
    let mut ii = 0;
    let mut pi = 0;

    while pi < pb.len() {
        let expected = if pb[pi] == b'%' {
            pi += if pi + 1 < pb.len() && pb[pi + 1] == b'%' {
                2
            } else {
                1
            };
            b'%'
        } else {
            let b = pb[pi];
            pi += 1;
            b
        };

        if ii >= ib.len() || ib[ii] != expected {
            return None;
        }
        ii += 1;
    }

    input.get(ii..)
}

/// If `input` ends with the unescaped form of `raw_pattern`, returns the leading slice.
fn match_unescaped_suffix<'a>(input: &'a str, raw_pattern: &str) -> Option<&'a str> {
    let needed = unescaped_byte_len(raw_pattern);
    if needed > input.len() {
        return None;
    }
    let split = input.len() - needed;
    if !input.is_char_boundary(split) {
        return None;
    }
    let tail = &input[split..];
    match match_unescaped_prefix(tail, raw_pattern) {
        Some("") => Some(&input[..split]),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// StackFmt writing primitives
// ---------------------------------------------------------------------------

#[inline]
fn push_str<const N: usize>(out: &mut StackFmt<N>, s: &str) -> Result<(), FormatError> {
    out.write_str(s).map_err(|_| FormatError::BufferOverflow)
}

#[inline]
fn push_ascii<const N: usize>(out: &mut StackFmt<N>, b: u8) -> Result<(), FormatError> {
    debug_assert!(b < 0x80);
    if out.push_char(b as char) {
        Ok(())
    } else {
        Err(FormatError::BufferOverflow)
    }
}

#[inline]
fn push_repeat<const N: usize>(
    out: &mut StackFmt<N>,
    b: u8,
    count: usize,
) -> Result<(), FormatError> {
    for _ in 0..count {
        push_ascii(out, b)?;
    }
    Ok(())
}

/// Emits `prefix` + `body` into `out` applying minimum field width, left-align,
/// and optional zero-padding (which is placed *after* `prefix`).
fn emit_padded<const N: usize>(
    out: &mut StackFmt<N>,
    prefix: &[u8],
    zero_pad_count: usize,
    body: &[u8],
    width: usize,
    left_align: bool,
    zero_pad: bool,
) -> Result<(), FormatError> {
    let content_len = prefix.len() + zero_pad_count + body.len();
    let pad_len = width.saturating_sub(content_len);

    if !left_align && !zero_pad && pad_len > 0 {
        push_repeat(out, b' ', pad_len)?;
    }

    for &b in prefix {
        push_ascii(out, b)?;
    }

    if !left_align && zero_pad && pad_len > 0 {
        push_repeat(out, b'0', pad_len)?;
    }

    if zero_pad_count > 0 {
        push_repeat(out, b'0', zero_pad_count)?;
    }

    if let Ok(s) = core::str::from_utf8(body) {
        push_str(out, s)?;
    } else {
        return Err(FormatError::BufferOverflow);
    }

    if left_align && pad_len > 0 {
        push_repeat(out, b' ', pad_len)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Integer formatting
// ---------------------------------------------------------------------------

/// Encodes `value` into `buf` in base `radix` (8, 10, or 16), returning the
/// slice containing the digits in big-endian order. Returns an empty slice when
/// `value == 0` so callers can apply C99 `%.0d` rules directly.
fn encode_u64_digits<'a>(
    mut value: u64,
    radix: u64,
    uppercase: bool,
    buf: &'a mut [u8; MAX_INT_DIGITS],
) -> &'a [u8] {
    if value == 0 {
        return &[];
    }
    let table = if uppercase { HEX_UPPER } else { HEX_LOWER };
    let mut pos = buf.len();
    while value != 0 {
        let digit = (value % radix) as usize;
        value /= radix;
        pos -= 1;
        buf[pos] = table[digit];
    }
    &buf[pos..]
}

/// Core integer formatter implementing C99 rules for sign, alternate form,
/// precision, width, left-align, and zero-padding.
fn format_int_core<const N: usize>(
    magnitude: u64,
    is_negative: bool,
    is_signed_kind: bool,
    spec: &PrintfSpec,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    let radix = spec.kind.radix().ok_or(FormatError::KindMismatch)? as u64;
    let uppercase = spec.kind.is_uppercase();
    let alt_form = spec.flags.alt_form();
    let left_align = spec.flags.left_align();
    let width = spec.width.unwrap_or(0);

    // Per C99 §7.21.6.1, '-' overrides '0', and explicit precision ignores '0'.
    let zero_pad = spec.flags.zero_pad() && !left_align && spec.precision.is_none();

    let mut digits_buf = [0u8; MAX_INT_DIGITS];
    let digits = encode_u64_digits(magnitude, radix, uppercase, &mut digits_buf);

    let min_digits = spec.precision.unwrap_or(1);
    let mut prec_zeros = min_digits.saturating_sub(digits.len());

    // Prefix buffer: at most 2 bytes ('-', '+', ' ', "0x", "0X").
    let mut prefix_buf = [0u8; 2];
    let mut prefix_len = 0;

    if is_signed_kind {
        if is_negative {
            prefix_buf[0] = b'-';
            prefix_len = 1;
        } else if spec.flags.plus_sign() {
            prefix_buf[0] = b'+';
            prefix_len = 1;
        } else if spec.flags.space_sign() {
            prefix_buf[0] = b' ';
            prefix_len = 1;
        }
    } else if alt_form {
        match spec.kind {
            PrintfKind::XLower if magnitude != 0 => {
                prefix_buf = [b'0', b'x'];
                prefix_len = 2;
            }
            PrintfKind::XUpper if magnitude != 0 => {
                prefix_buf = [b'0', b'X'];
                prefix_len = 2;
            }
            PrintfKind::O => {
                // C99: '%#o' increases precision if needed to force a leading '0'.
                if prec_zeros == 0 && (digits.is_empty() || digits[0] != b'0') {
                    prec_zeros = 1;
                }
            }
            _ => {}
        }
    }

    emit_padded(
        out,
        &prefix_buf[..prefix_len],
        prec_zeros,
        digits,
        width,
        left_align,
        zero_pad,
    )
}

/// Formats a signed 64-bit integer using `spec` into `out` without heap allocation.
///
/// For `d`/`i` conversions, `value` is formatted with sign handling (safe for
/// `i64::MIN` via [`i64::unsigned_abs`]). For `u`/`o`/`x`/`X`, `value` is
/// reinterpreted as `u64` in two's complement, matching C `printf`.
///
/// Returns [`FormatError::KindMismatch`] if `spec.kind` is a floating-point conversion.
pub fn format_i64_spec<const N: usize>(
    value: i64,
    spec: &PrintfSpec,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    if !spec.kind.is_integer() {
        return Err(FormatError::KindMismatch);
    }
    if spec.kind.is_signed_int() {
        format_int_core(value.unsigned_abs(), value < 0, true, spec, out)
    } else {
        format_int_core(value as u64, false, false, spec, out)
    }
}

/// Formats an unsigned 64-bit integer using `spec` into `out` without heap allocation.
///
/// For `d`/`i` conversions, `value` is reinterpreted as `i64`, matching C `printf`.
///
/// Returns [`FormatError::KindMismatch`] if `spec.kind` is a floating-point conversion.
pub fn format_u64_spec<const N: usize>(
    value: u64,
    spec: &PrintfSpec,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    if !spec.kind.is_integer() {
        return Err(FormatError::KindMismatch);
    }
    if spec.kind.is_signed_int() {
        let signed = value as i64;
        format_int_core(signed.unsigned_abs(), signed < 0, true, spec, out)
    } else {
        format_int_core(value, false, false, spec, out)
    }
}

// ---------------------------------------------------------------------------
// Floating-point formatting
// ---------------------------------------------------------------------------

/// Trims trailing ASCII `'0'` bytes from a slice.
#[inline]
fn trim_trailing_zeros(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b'0' {
        end -= 1;
    }
    &bytes[..end]
}

/// Appends the formatted scientific exponent (`e`/`E`, sign, at least 2 digits) to `dst`.
fn push_exponent<const N: usize>(
    dst: &mut StackFmt<N>,
    exp: i32,
    uppercase: bool,
) -> Result<(), FormatError> {
    push_ascii(dst, if uppercase { b'E' } else { b'e' })?;
    push_ascii(dst, if exp >= 0 { b'+' } else { b'-' })?;
    let abs_exp = exp.unsigned_abs();
    if abs_exp < 10 {
        push_ascii(dst, b'0')?;
        push_ascii(dst, b'0' + abs_exp as u8)?;
    } else {
        write!(dst, "{}", abs_exp).map_err(|_| FormatError::BufferOverflow)?;
    }
    Ok(())
}

/// Parses a signed base-10 exponent from `s` (e.g. `"3"`, `"-12"`).
fn parse_exp_i32(s: &str) -> Result<i32, FormatError> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(FormatError::BufferOverflow);
    }
    let (neg, digits) = match bytes[0] {
        b'-' => (true, &bytes[1..]),
        b'+' => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    let mut val: i32 = 0;
    for &b in digits {
        if !b.is_ascii_digit() {
            return Err(FormatError::BufferOverflow);
        }
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as i32))
            .ok_or(FormatError::BufferOverflow)?;
    }
    Ok(if neg { -val } else { val })
}

/// Formats `abs_val` (finite, non-negative) using `%f`/`%F` rules into `body`.
fn build_float_fixed(
    abs_val: f64,
    prec: usize,
    alt_form: bool,
    body: &mut StackFmt<FLOAT_FIXED_SCRATCH>,
) -> Result<(), FormatError> {
    write!(body, "{:.*}", prec, abs_val).map_err(|_| FormatError::BufferOverflow)?;
    if alt_form && prec == 0 && !body.as_str().contains('.') {
        push_ascii(body, b'.')?;
    }
    Ok(())
}

/// Formats `abs_val` (finite, non-negative) using `%e`/`%E` rules into `body`.
fn build_float_exp(
    abs_val: f64,
    prec: usize,
    alt_form: bool,
    uppercase: bool,
    body: &mut StackFmt<FLOAT_FIXED_SCRATCH>,
) -> Result<(), FormatError> {
    let mut scratch = StackFmt::<FLOAT_EXP_SCRATCH>::new();
    write!(&mut scratch, "{:.*e}", prec, abs_val).map_err(|_| FormatError::BufferOverflow)?;

    let s = scratch.as_str();
    let e_pos = s.find('e').ok_or(FormatError::BufferOverflow)?;
    let mantissa = &s[..e_pos];
    let exp = parse_exp_i32(&s[e_pos + 1..])?;

    push_str(body, mantissa)?;
    if alt_form && prec == 0 && !mantissa.contains('.') {
        push_ascii(body, b'.')?;
    }
    push_exponent(body, exp, uppercase)
}

/// Formats `abs_val` (finite, non-negative) using C99 `%g`/`%G` rules into `body`.
///
/// The exponent threshold decision (`exp < -4 || exp >= p`) is evaluated *after*
/// rounding to `p` significant digits, so boundary carries like `9.999999e-5`
/// with `p = 6` cleanly select fixed form (`0.0001`).
fn build_float_general(
    abs_val: f64,
    prec: usize,
    alt_form: bool,
    uppercase: bool,
    body: &mut StackFmt<FLOAT_FIXED_SCRATCH>,
) -> Result<(), FormatError> {
    let p = prec.max(1).min(MAX_PRECISION);
    let sci_prec = p - 1;

    let mut scratch = StackFmt::<FLOAT_EXP_SCRATCH>::new();
    write!(&mut scratch, "{:.*e}", sci_prec, abs_val).map_err(|_| FormatError::BufferOverflow)?;

    let s = scratch.as_str();
    let e_pos = s.find('e').ok_or(FormatError::BufferOverflow)?;
    let mantissa = &s[..e_pos];
    let exp = parse_exp_i32(&s[e_pos + 1..])?;

    // Collect pure significant digits without the decimal point.
    let mut digits = [0u8; MAX_PRECISION + 2];
    let mut digits_len = 0usize;
    for &b in mantissa.as_bytes() {
        if b.is_ascii_digit() {
            if digits_len >= digits.len() {
                return Err(FormatError::BufferOverflow);
            }
            digits[digits_len] = b;
            digits_len += 1;
        }
    }
    if digits_len == 0 {
        return Err(FormatError::BufferOverflow);
    }

    let use_exp = exp < -4 || exp >= p as i32;
    if use_exp {
        push_ascii(body, digits[0])?;
        let raw_frac = &digits[1..digits_len];
        let frac = if alt_form {
            raw_frac
        } else {
            trim_trailing_zeros(raw_frac)
        };
        if !frac.is_empty() || alt_form {
            push_ascii(body, b'.')?;
            for &b in frac {
                push_ascii(body, b)?;
            }
        }
        push_exponent(body, exp, uppercase)
    } else if exp < 0 {
        // 0.000...<digits>
        push_str(body, "0.")?;
        let leading_zeros = (-exp - 1) as usize;
        push_repeat(body, b'0', leading_zeros)?;
        let frac = if alt_form {
            &digits[..digits_len]
        } else {
            trim_trailing_zeros(&digits[..digits_len])
        };
        for &b in frac {
            push_ascii(body, b)?;
        }
        Ok(())
    } else {
        // <int_digits>[.<frac>]
        let int_digits = (exp as usize) + 1;
        if int_digits >= digits_len {
            for &b in &digits[..digits_len] {
                push_ascii(body, b)?;
            }
            push_repeat(body, b'0', int_digits - digits_len)?;
            if alt_form {
                push_ascii(body, b'.')?;
            }
            Ok(())
        } else {
            for &b in &digits[..int_digits] {
                push_ascii(body, b)?;
            }
            let raw_frac = &digits[int_digits..digits_len];
            let frac = if alt_form {
                raw_frac
            } else {
                trim_trailing_zeros(raw_frac)
            };
            if !frac.is_empty() || alt_form {
                push_ascii(body, b'.')?;
                for &b in frac {
                    push_ascii(body, b)?;
                }
            }
            Ok(())
        }
    }
}

/// Formats a 64-bit IEEE 754 float using `spec` into `out` without heap allocation.
///
/// Handles `-0.0`, `inf`/`INF`, `nan`/`NAN`, flags (`-`, `+`, `' '`, `#`, `0`),
/// field width, and precision for all of `f`, `F`, `e`, `E`, `g`, `G`.
///
/// Returns [`FormatError::KindMismatch`] if `spec.kind` is an integer conversion.
pub fn format_f64_spec<const N: usize>(
    value: f64,
    spec: &PrintfSpec,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    if !spec.kind.is_float() {
        return Err(FormatError::KindMismatch);
    }

    let is_neg = value.is_sign_negative();
    let uppercase = spec.kind.is_uppercase();
    let alt_form = spec.flags.alt_form();
    let left_align = spec.flags.left_align();
    let width = spec.width.unwrap_or(0);

    let mut sign_buf = [0u8; 1];
    let sign_len = if is_neg {
        sign_buf[0] = b'-';
        1
    } else if spec.flags.plus_sign() {
        sign_buf[0] = b'+';
        1
    } else if spec.flags.space_sign() {
        sign_buf[0] = b' ';
        1
    } else {
        0
    };

    // Per C99, infinities and NaNs are never zero-padded.
    if value.is_nan() {
        let token = if uppercase { b"NAN" } else { b"nan" };
        return emit_padded(out, &sign_buf[..sign_len], 0, token, width, left_align, false);
    }
    if value.is_infinite() {
        let token = if uppercase { b"INF" } else { b"inf" };
        return emit_padded(out, &sign_buf[..sign_len], 0, token, width, left_align, false);
    }

    let zero_pad = spec.flags.zero_pad() && !left_align;
    let abs_val = value.abs();
    let prec = spec.effective_precision();

    let mut body = StackFmt::<FLOAT_FIXED_SCRATCH>::new();
    match spec.kind {
        PrintfKind::FLower | PrintfKind::FUpper => {
            build_float_fixed(abs_val, prec, alt_form, &mut body)?;
        }
        PrintfKind::ELower | PrintfKind::EUpper => {
            build_float_exp(abs_val, prec, alt_form, uppercase, &mut body)?;
        }
        PrintfKind::GLower | PrintfKind::GUpper => {
            build_float_general(abs_val, prec, alt_form, uppercase, &mut body)?;
        }
        _ => return Err(FormatError::KindMismatch),
    }

    emit_padded(
        out,
        &sign_buf[..sign_len],
        0,
        body.as_str().as_bytes(),
        width,
        left_align,
        zero_pad,
    )
}

// ---------------------------------------------------------------------------
// Full format string wrappers (prefix + spec + suffix)
// ---------------------------------------------------------------------------

/// Formats a signed 64-bit integer using a complete format string (with optional
/// literal prefix/suffix and `%%` escapes) into `out`.
pub fn format_i64_fmt<const N: usize>(
    value: i64,
    fmt: &str,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    let parts = parse_format_parts(fmt)?;
    parts.write_prefix(out)?;
    format_i64_spec(value, &parts.spec, out)?;
    parts.write_suffix(out)
}

/// Formats an unsigned 64-bit integer using a complete format string (with optional
/// literal prefix/suffix and `%%` escapes) into `out`.
pub fn format_u64_fmt<const N: usize>(
    value: u64,
    fmt: &str,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    let parts = parse_format_parts(fmt)?;
    parts.write_prefix(out)?;
    format_u64_spec(value, &parts.spec, out)?;
    parts.write_suffix(out)
}

/// Formats a 64-bit float using a complete format string (with optional literal
/// prefix/suffix and `%%` escapes) into `out`.
pub fn format_f64_fmt<const N: usize>(
    value: f64,
    fmt: &str,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    let parts = parse_format_parts(fmt)?;
    parts.write_prefix(out)?;
    format_f64_spec(value, &parts.spec, out)?;
    parts.write_suffix(out)
}

/// Formats a typed [`ScalarVal`] using `fmt` into `out` (`ImGui::DataTypeFormatString`).
///
/// Clears `out` before writing. If `fmt` is invalid or has a conversion kind
/// incompatible with `value.data_type()`, falls back to
/// [`default_format_for_data_type`] just like safe Dear ImGui wrappers.
pub fn format_data_type<const N: usize>(
    value: ScalarVal,
    fmt: &str,
    out: &mut StackFmt<N>,
) -> Result<(), FormatError> {
    out.clear();
    let effective = sanitize_format_for_data_type(fmt, value.data_type());
    let parts = parse_format_parts(effective)?;
    parts.write_prefix(out)?;
    match value {
        ScalarVal::S32(v) => format_i64_spec(
            if parts.spec.kind.is_signed_int() {
                v as i64
            } else {
                (v as u32) as i64
            },
            &parts.spec,
            out,
        )?,
        ScalarVal::U32(v) => format_u64_spec(v as u64, &parts.spec, out)?,
        ScalarVal::S64(v) => format_i64_spec(v, &parts.spec, out)?,
        ScalarVal::U64(v) => format_u64_spec(v, &parts.spec, out)?,
        ScalarVal::F32(v) => format_f64_spec(v as f64, &parts.spec, out)?,
        ScalarVal::F64(v) => format_f64_spec(v, &parts.spec, out)?,
    }
    parts.write_suffix(out)
}

// ---------------------------------------------------------------------------
// Scalar text parsing (DataTypeApplyFromText)
// ---------------------------------------------------------------------------

/// Strips leading optional `+`/`-` sign, returning `(is_negative, remaining)`.
#[inline]
fn take_sign(s: &str) -> (bool, &str) {
    if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    }
}

/// Converts an ASCII digit byte to its numeric value for `radix` (`2..=36`).
#[inline]
fn digit_value(b: u8, radix: u32) -> Option<u32> {
    let v = match b {
        b'0'..=b'9' => (b - b'0') as u32,
        b'a'..=b'z' => (b - b'a') as u32 + 10,
        b'A'..=b'Z' => (b - b'A') as u32 + 10,
        _ => return None,
    };
    if v < radix { Some(v) } else { None }
}

/// Resolves the integer radix and slices past any matching base prefix (`0x`, `0o`, `0b`).
fn detect_int_radix<'a>(
    s: &'a str,
    spec_radix: Option<u32>,
    options: &ParseOptions,
) -> (u32, &'a str) {
    if let Some(forced) = options.base_override {
        let clamped = forced.clamp(2, 36);
        let rest = if clamped == 16 {
            s.strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s)
        } else if clamped == 8 {
            s.strip_prefix("0o")
                .or_else(|| s.strip_prefix("0O"))
                .unwrap_or(s)
        } else if clamped == 2 {
            s.strip_prefix("0b")
                .or_else(|| s.strip_prefix("0B"))
                .unwrap_or(s)
        } else {
            s
        };
        return (clamped, rest);
    }

    if let Some(r) = spec_radix {
        let rest = match r {
            16 => s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s),
            8 => s
                .strip_prefix("0o")
                .or_else(|| s.strip_prefix("0O"))
                .unwrap_or(s),
            _ => s,
        };
        return (r, rest);
    }

    if options.allow_hex_prefix {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            return (16, rest);
        }
    }
    if options.allow_octal_prefix {
        if let Some(rest) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
            return (8, rest);
        }
    }
    if options.allow_binary_prefix {
        if let Some(rest) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
            return (2, rest);
        }
    }

    (10, s)
}

/// Parses an unsigned magnitude into `u64` in `radix`, returning `(magnitude, bytes_consumed)`.
fn parse_u64_magnitude(
    s: &str,
    radix: u32,
    max_magnitude: u64,
    options: &ParseOptions,
) -> Result<(u64, usize), ScalarParseError> {
    let bytes = s.as_bytes();
    let mut acc: u64 = 0;
    let mut i = 0;
    let mut saw_digit = false;
    let radix64 = radix as u64;
    let mut overflowed = false;

    while i < bytes.len() {
        let b = bytes[i];
        if (options.allow_underscores && b == b'_')
            || (options.allow_thousands_commas && b == b',')
        {
            if !saw_digit {
                break;
            }
            // Don't consume a trailing separator as part of the number.
            if i + 1 >= bytes.len() || digit_value(bytes[i + 1], radix).is_none() {
                break;
            }
            i += 1;
            continue;
        }

        if let Some(d) = digit_value(b, radix) {
            saw_digit = true;
            if !overflowed {
                match acc.checked_mul(radix64).and_then(|v| v.checked_add(d as u64)) {
                    Some(next) if next <= max_magnitude => acc = next,
                    _ => overflowed = true,
                }
            }
            i += 1;
        } else {
            break;
        }
    }

    if !saw_digit {
        return Err(if bytes.is_empty() {
            ScalarParseError::Empty
        } else {
            ScalarParseError::InvalidDigit
        });
    }

    if !options.allow_trailing_junk {
        let rem = s[i..].trim();
        if !rem.is_empty() {
            // Distinguish digits invalid for the active radix (e.g. '9' in octal,
            // 'g' in hex) from non-numeric trailing units (e.g. "42px").
            let first = rem.as_bytes()[0];
            let invalid_radix_digit = (first.is_ascii_digit()
                || (radix > 10 && first.is_ascii_alphanumeric()))
                && digit_value(first, radix).is_none();
            if invalid_radix_digit {
                return Err(ScalarParseError::InvalidDigit);
            }
            return Err(ScalarParseError::TrailingChars);
        }
    }

    if overflowed {
        return Err(ScalarParseError::Overflow);
    }

    Ok((acc, i))
}

/// Parses a signed integer using an explicit `radix` (`2..=36`).
pub fn parse_i64_radix(
    text: &str,
    radix: u32,
    options: &ParseOptions,
) -> Result<i64, ScalarParseError> {
    let mut opts = *options;
    opts.base_override = Some(radix.clamp(2, 36));
    parse_signed_int_core(text, i64::MIN, i64::MAX, None, &opts)
}

/// Parses an unsigned integer using an explicit `radix` (`2..=36`).
pub fn parse_u64_radix(
    text: &str,
    radix: u32,
    options: &ParseOptions,
) -> Result<u64, ScalarParseError> {
    let mut opts = *options;
    opts.base_override = Some(radix.clamp(2, 36));
    parse_unsigned_int_core(text, u64::MAX, None, &opts)
}

/// Parses a signed integer bounded by `[min_val, max_val]`, accurately handling
/// `min_val == i64::MIN` and `min_val == i32::MIN` without overflow.
fn parse_signed_int_core(
    text: &str,
    min_val: i64,
    max_val: i64,
    spec_radix: Option<u32>,
    options: &ParseOptions,
) -> Result<i64, ScalarParseError> {
    let s = text.trim();
    if s.is_empty() {
        return Err(ScalarParseError::Empty);
    }
    let (neg, after_sign) = take_sign(s);
    if after_sign.is_empty() {
        return Err(ScalarParseError::InvalidSyntax);
    }

    let (radix, digits_str) = detect_int_radix(after_sign, spec_radix, options);
    let max_mag = if neg {
        min_val.unsigned_abs()
    } else {
        max_val as u64
    };

    match parse_u64_magnitude(digits_str, radix, max_mag, options) {
        Ok((mag, _)) => {
            if neg {
                if mag == 0 {
                    Ok(0)
                } else if mag == (i64::MIN.unsigned_abs()) {
                    Ok(i64::MIN)
                } else {
                    Ok(-(mag as i64))
                }
            } else {
                Ok(mag as i64)
            }
        }
        Err(ScalarParseError::Overflow) if neg => Err(ScalarParseError::Underflow),
        Err(e) => Err(e),
    }
}

/// Parses an unsigned integer bounded by `[0, max_val]`.
fn parse_unsigned_int_core(
    text: &str,
    max_val: u64,
    spec_radix: Option<u32>,
    options: &ParseOptions,
) -> Result<u64, ScalarParseError> {
    let s = text.trim();
    if s.is_empty() {
        return Err(ScalarParseError::Empty);
    }
    let (neg, after_sign) = take_sign(s);
    if after_sign.is_empty() {
        return Err(ScalarParseError::InvalidSyntax);
    }

    let (radix, digits_str) = detect_int_radix(after_sign, spec_radix, options);
    let (mag, _) = parse_u64_magnitude(digits_str, radix, max_val, options)?;
    if neg && mag != 0 {
        return Err(ScalarParseError::Underflow);
    }
    Ok(mag)
}

/// Checks for case-insensitive ASCII prefix match, returning the byte length if matched.
#[inline]
fn strip_ascii_ci_prefix<'a>(s: &'a str, pat: &str) -> Option<&'a str> {
    if s.len() < pat.len() {
        return None;
    }
    let head = s.get(..pat.len())?;
    if head.eq_ignore_ascii_case(pat) {
        Some(&s[pat.len()..])
    } else {
        None
    }
}

/// Scans a floating-point token from the start of `s`, copying cleaned bytes
/// (with optional `_` / `,` separators stripped) into `clean`.
///
/// Returns `Ok(token_end_offset_in_s)` on success.
fn scan_float_token(
    s: &str,
    options: &ParseOptions,
    clean: &mut StackFmt<256>,
) -> Result<usize, ScalarParseError> {
    let bytes = s.as_bytes();
    let mut i = 0;

    // Optional sign
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        push_ascii(clean, bytes[i]).map_err(|_| ScalarParseError::Overflow)?;
        i += 1;
    }

    if i >= bytes.len() {
        return Err(ScalarParseError::InvalidSyntax);
    }

    // Special float literals
    if options.allow_special_floats {
        let rem = &s[i..];
        if let Some(after) = strip_ascii_ci_prefix(rem, "infinity") {
            let consumed = i + (rem.len() - after.len());
            push_str(clean, "inf").map_err(|_| ScalarParseError::Overflow)?;
            return Ok(consumed);
        }
        if let Some(after) = strip_ascii_ci_prefix(rem, "inf") {
            let consumed = i + (rem.len() - after.len());
            push_str(clean, "inf").map_err(|_| ScalarParseError::Overflow)?;
            return Ok(consumed);
        }
        if let Some(after) = strip_ascii_ci_prefix(rem, "nan") {
            let consumed = i + (rem.len() - after.len());
            push_str(clean, "NaN").map_err(|_| ScalarParseError::Overflow)?;
            return Ok(consumed);
        }
    }

    let mut saw_int_digit = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            saw_int_digit = true;
            push_ascii(clean, b).map_err(|_| ScalarParseError::Overflow)?;
            i += 1;
        } else if (options.allow_underscores && b == b'_')
            || (options.allow_thousands_commas && b == b',')
        {
            if !saw_int_digit || i + 1 >= bytes.len() || !bytes[i + 1].is_ascii_digit() {
                break;
            }
            i += 1;
        } else {
            break;
        }
    }

    let mut saw_frac_digit = false;
    if i < bytes.len() && bytes[i] == b'.' {
        push_ascii(clean, b'.').map_err(|_| ScalarParseError::Overflow)?;
        i += 1;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_digit() {
                saw_frac_digit = true;
                push_ascii(clean, b).map_err(|_| ScalarParseError::Overflow)?;
                i += 1;
            } else if options.allow_underscores && b == b'_' {
                if !saw_frac_digit || i + 1 >= bytes.len() || !bytes[i + 1].is_ascii_digit() {
                    break;
                }
                i += 1;
            } else {
                break;
            }
        }
    }

    if !saw_int_digit && !saw_frac_digit {
        return Err(ScalarParseError::InvalidSyntax);
    }

    // Optional exponent (only commit if at least one exponent digit follows).
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let save_i = i;
        let mut j = i + 1;
        let mut exp_sign: Option<u8> = None;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            exp_sign = Some(bytes[j]);
            j += 1;
        }
        if j < bytes.len() && bytes[j].is_ascii_digit() {
            push_ascii(clean, b'e').map_err(|_| ScalarParseError::Overflow)?;
            if let Some(sb) = exp_sign {
                push_ascii(clean, sb).map_err(|_| ScalarParseError::Overflow)?;
            }
            while j < bytes.len() {
                let b = bytes[j];
                if b.is_ascii_digit() {
                    push_ascii(clean, b).map_err(|_| ScalarParseError::Overflow)?;
                    j += 1;
                } else if options.allow_underscores && b == b'_' {
                    if j + 1 >= bytes.len() || !bytes[j + 1].is_ascii_digit() {
                        break;
                    }
                    j += 1;
                } else {
                    break;
                }
            }
            i = j;
        } else {
            // Trailing 'e' without digits (e.g. "10em" unit): don't consume 'e'.
            i = save_i;
        }
    }

    Ok(i)
}

/// Parses a 64-bit floating-point value using optional format decoration stripping
/// and custom [`ParseOptions`].
pub fn parse_f64_with_options(
    text: &str,
    format: Option<&str>,
    options: &ParseOptions,
) -> Result<f64, ScalarParseError> {
    let mut s = text.trim();
    if options.strip_format_decorations {
        if let Some(fmt) = format {
            if let Ok(parts) = parse_format_parts(fmt) {
                s = parts.strip_from_input(s, options.strict_decorations)?;
            }
        }
    }

    if s.is_empty() {
        return Err(ScalarParseError::Empty);
    }

    let mut clean = StackFmt::<256>::new();
    let consumed = scan_float_token(s, options, &mut clean)?;
    if !options.allow_trailing_junk && !s[consumed..].trim().is_empty() {
        return Err(ScalarParseError::TrailingChars);
    }

    let token = clean.as_str();
    let parsed: f64 = token.parse().map_err(|_| ScalarParseError::InvalidSyntax)?;

    // Reject finite-looking inputs that overflowed f64 to infinity.
    let is_explicit_inf = token.ends_with("inf");
    if parsed.is_infinite() && !is_explicit_inf {
        return Err(ScalarParseError::Overflow);
    }

    Ok(parsed)
}

/// Parses user text into a typed [`ScalarVal`] according to `data_type`, an optional
/// format string, and explicit [`ParseOptions`].
pub fn parse_scalar_text_with_options(
    text: &str,
    data_type: DataType,
    format: Option<&str>,
    options: &ParseOptions,
) -> Result<ScalarVal, ScalarParseError> {
    let parsed_parts = format.and_then(|fmt| parse_format_parts(fmt).ok());
    let mut s = text.trim();

    if options.strip_format_decorations {
        if let Some(ref parts) = parsed_parts {
            s = parts.strip_from_input(s, options.strict_decorations)?;
        }
    }

    if s.is_empty() {
        return Err(ScalarParseError::Empty);
    }

    let spec_radix = parsed_parts.as_ref().and_then(|p| p.spec.kind.radix());

    match data_type {
        DataType::S32 => {
            let v = parse_signed_int_core(s, i32::MIN as i64, i32::MAX as i64, spec_radix, options)?;
            Ok(ScalarVal::S32(v as i32))
        }
        DataType::U32 => {
            let v = parse_unsigned_int_core(s, u32::MAX as u64, spec_radix, options)?;
            Ok(ScalarVal::U32(v as u32))
        }
        DataType::S64 => {
            let v = parse_signed_int_core(s, i64::MIN, i64::MAX, spec_radix, options)?;
            Ok(ScalarVal::S64(v))
        }
        DataType::U64 => {
            let v = parse_unsigned_int_core(s, u64::MAX, spec_radix, options)?;
            Ok(ScalarVal::U64(v))
        }
        DataType::F32 => {
            // Re-run float scanner on already-stripped `s` with no double-strip.
            let mut no_strip = *options;
            no_strip.strip_format_decorations = false;
            let val = parse_f64_with_options(s, None, &no_strip)?;
            if val.is_finite() {
                let f = val as f32;
                if f.is_infinite() {
                    return Err(ScalarParseError::Overflow);
                }
                Ok(ScalarVal::F32(f))
            } else {
                Ok(ScalarVal::F32(val as f32))
            }
        }
        DataType::F64 => {
            let mut no_strip = *options;
            no_strip.strip_format_decorations = false;
            let val = parse_f64_with_options(s, None, &no_strip)?;
            Ok(ScalarVal::F64(val))
        }
    }
}

/// Parses user text into a typed [`ScalarVal`] using lenient Dear ImGui options
/// (`ImGui::DataTypeApplyFromText`).
#[inline]
pub fn parse_scalar_text(
    text: &str,
    data_type: DataType,
    format: Option<&str>,
) -> Result<ScalarVal, ScalarParseError> {
    parse_scalar_text_with_options(text, data_type, format, &ParseOptions::lenient())
}

/// Parses user text into a typed [`ScalarVal`] using strict validation options.
#[inline]
pub fn parse_scalar_text_strict(
    text: &str,
    data_type: DataType,
    format: Option<&str>,
) -> Result<ScalarVal, ScalarParseError> {
    parse_scalar_text_with_options(text, data_type, format, &ParseOptions::strict())
}

/// Parses text as `i32` with optional format string decorations/radix.
#[inline]
pub fn parse_i32_text(text: &str, format: Option<&str>) -> Result<i32, ScalarParseError> {
    match parse_scalar_text(text, DataType::S32, format)? {
        ScalarVal::S32(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Parses text as `u32` with optional format string decorations/radix.
#[inline]
pub fn parse_u32_text(text: &str, format: Option<&str>) -> Result<u32, ScalarParseError> {
    match parse_scalar_text(text, DataType::U32, format)? {
        ScalarVal::U32(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Parses text as `i64` with optional format string decorations/radix.
#[inline]
pub fn parse_i64_text(text: &str, format: Option<&str>) -> Result<i64, ScalarParseError> {
    match parse_scalar_text(text, DataType::S64, format)? {
        ScalarVal::S64(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Parses text as `u64` with optional format string decorations/radix.
#[inline]
pub fn parse_u64_text(text: &str, format: Option<&str>) -> Result<u64, ScalarParseError> {
    match parse_scalar_text(text, DataType::U64, format)? {
        ScalarVal::U64(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Parses text as `f32` with optional format string decorations.
#[inline]
pub fn parse_f32_text(text: &str, format: Option<&str>) -> Result<f32, ScalarParseError> {
    match parse_scalar_text(text, DataType::F32, format)? {
        ScalarVal::F32(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Parses text as `f64` with optional format string decorations.
#[inline]
pub fn parse_f64_text(text: &str, format: Option<&str>) -> Result<f64, ScalarParseError> {
    match parse_scalar_text(text, DataType::F64, format)? {
        ScalarVal::F64(v) => Ok(v),
        _ => Err(ScalarParseError::InvalidSyntax),
    }
}

/// Direct equivalent of Dear ImGui's `ImGui::DataTypeApplyFromText`.
///
/// Parses `text` according to `data_type` and `format`. If parsing succeeds and
/// the resulting value differs from `current` (comparing floats bitwise so
/// `-0.0` vs `+0.0` and `NaN` updates are tracked accurately), returns
/// `(true, new_value)`. Otherwise returns `(false, current)`.
pub fn data_type_apply_from_text(
    text: &str,
    data_type: DataType,
    format: &str,
    current: ScalarVal,
) -> (bool, ScalarVal) {
    let next = match parse_scalar_text(text, data_type, Some(format)) {
        Ok(v) => v,
        Err(_) => return (false, current),
    };
    let same = match (current, next) {
        (ScalarVal::S32(a), ScalarVal::S32(b)) => a == b,
        (ScalarVal::U32(a), ScalarVal::U32(b)) => a == b,
        (ScalarVal::S64(a), ScalarVal::S64(b)) => a == b,
        (ScalarVal::U64(a), ScalarVal::U64(b)) => a == b,
        (ScalarVal::F32(a), ScalarVal::F32(b)) => a.to_bits() == b.to_bits(),
        (ScalarVal::F64(a), ScalarVal::F64(b)) => a.to_bits() == b.to_bits(),
        _ => false,
    };
    if same {
        (false, current)
    } else {
        (true, next)
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt_i64(val: i64, spec_str: &str) -> String {
        let spec = parse_printf_spec(spec_str).expect("valid spec");
        let mut buf = StackFmt::<512>::new();
        format_i64_spec(val, &spec, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    fn fmt_u64(val: u64, spec_str: &str) -> String {
        let spec = parse_printf_spec(spec_str).expect("valid spec");
        let mut buf = StackFmt::<512>::new();
        format_u64_spec(val, &spec, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    fn fmt_f64(val: f64, spec_str: &str) -> String {
        let spec = parse_printf_spec(spec_str).expect("valid spec");
        let mut buf = StackFmt::<512>::new();
        format_f64_spec(val, &spec, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    fn fmt_i64_full(val: i64, fmt: &str) -> String {
        let mut buf = StackFmt::<512>::new();
        format_i64_fmt(val, fmt, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    fn fmt_u64_full(val: u64, fmt: &str) -> String {
        let mut buf = StackFmt::<512>::new();
        format_u64_fmt(val, fmt, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    fn fmt_f64_full(val: f64, fmt: &str) -> String {
        let mut buf = StackFmt::<512>::new();
        format_f64_fmt(val, fmt, &mut buf).expect("format ok");
        buf.as_str().to_owned()
    }

    // ---- PrintfFlags tests ------------------------------------------------

    #[test]
    fn flags_basic_ops_and_normalization() {
        let mut f = PrintfFlags::empty();
        assert!(f.is_empty());
        assert_eq!(f.bits(), 0);

        f |= PrintfFlags::LEFT_ALIGN | PrintfFlags::ZERO_PAD;
        assert!(f.left_align());
        assert!(f.zero_pad());
        let n = f.normalize();
        assert!(n.left_align());
        assert!(!n.zero_pad());

        let mut g = PrintfFlags::PLUS_SIGN | PrintfFlags::SPACE_SIGN;
        g.insert(PrintfFlags::ALT_FORM);
        let gn = g.normalize();
        assert!(gn.plus_sign());
        assert!(!gn.space_sign());
        assert!(gn.alt_form());

        g.remove(PrintfFlags::ALT_FORM);
        assert!(!g.contains(PrintfFlags::ALT_FORM));
        assert_eq!(
            (PrintfFlags::ALT_FORM & PrintfFlags::from_bits_truncate(0xFF)),
            PrintfFlags::ALT_FORM
        );
    }

    // ---- PrintfKind tests -------------------------------------------------

    #[test]
    fn kind_classification_all_twelve() {
        let ints = [
            ('d', PrintfKind::D, Some(10), true, false),
            ('i', PrintfKind::I, Some(10), true, false),
            ('u', PrintfKind::U, Some(10), false, false),
            ('o', PrintfKind::O, Some(8), false, false),
            ('x', PrintfKind::XLower, Some(16), false, false),
            ('X', PrintfKind::XUpper, Some(16), false, true),
        ];
        for (ch, expected, radix, signed, upper) in ints {
            let k = PrintfKind::from_byte(ch as u8).unwrap();
            assert_eq!(k, expected);
            assert_eq!(k.as_char(), ch);
            assert!(k.is_integer());
            assert!(!k.is_float());
            assert_eq!(k.is_signed_int(), signed);
            assert_eq!(k.is_unsigned_int(), !signed);
            assert_eq!(k.radix(), radix);
            assert_eq!(k.is_uppercase(), upper);
        }

        let floats = [
            ('f', PrintfKind::FLower, false),
            ('F', PrintfKind::FUpper, true),
            ('e', PrintfKind::ELower, false),
            ('E', PrintfKind::EUpper, true),
            ('g', PrintfKind::GLower, false),
            ('G', PrintfKind::GUpper, true),
        ];
        for (ch, expected, upper) in floats {
            let k = PrintfKind::from_byte(ch as u8).unwrap();
            assert_eq!(k, expected);
            assert_eq!(k.as_char(), ch);
            assert!(k.is_float());
            assert!(!k.is_integer());
            assert!(!k.is_signed_int());
            assert!(!k.is_unsigned_int());
            assert_eq!(k.radix(), None);
            assert_eq!(k.is_uppercase(), upper);
        }

        assert_eq!(PrintfKind::from_byte(b's'), None);
        assert_eq!(PrintfKind::from_byte(b'p'), None);
        assert_eq!(PrintfKind::from_byte(b'c'), None);
    }

    // ---- Format scanning & parsing tests ----------------------------------

    #[test]
    fn find_start_and_end_with_escapes() {
        assert_eq!(find_format_start("hello"), None);
        assert_eq!(find_format_start("100%%"), None);
        assert_eq!(find_format_start("%% value: %d"), Some(10));
        assert_eq!(find_format_start("0x%08X"), Some(2));
        assert_eq!(find_format_start("%.2f ms"), Some(0));

        assert_eq!(find_format_end("abc"), 0);
        assert_eq!(find_format_end(""), 0);
        assert_eq!(find_format_end("%d ms"), 2);
        assert_eq!(find_format_end("%+010.4llf!"), 10);
        assert_eq!(find_format_end("%I64u"), 5);
        assert_eq!(find_format_end("%I32d"), 5);
        assert_eq!(find_format_end("%Id"), 3);
    }

    #[test]
    fn trim_decorations_and_precision_helpers() {
        assert_eq!(trim_decorations("%.2f ms"), "%.2f");
        assert_eq!(trim_decorations("0x%08X"), "%08X");
        assert_eq!(trim_decorations("Value: %+06d units"), "%+06d");
        assert_eq!(trim_decorations("no spec"), "");
        assert_eq!(trim_decorations("50%% done"), "");

        let mut buf = StackFmt::<16>::new();
        assert!(trim_decorations_to("fps: %.1f Hz", &mut buf));
        assert_eq!(buf.as_str(), "%.1f");

        let mut tiny = StackFmt::<2>::new();
        assert!(!trim_decorations_to("%.12f", &mut tiny));

        assert_eq!(parse_format_precision("%.2f ms", 3), 2);
        assert_eq!(parse_format_precision("%.f", 3), 0);
        assert_eq!(parse_format_precision("%.0f", 3), 0);
        assert_eq!(parse_format_precision("%f", 3), 3);
        assert_eq!(parse_format_precision("%d", 0), 0);
        assert_eq!(parse_format_precision("plain", 5), 5);
    }

    #[test]
    fn parse_spec_all_length_modifiers() {
        let cases = [
            ("%hhd", PrintfLength::Hh),
            ("%hd", PrintfLength::H),
            ("%ld", PrintfLength::L),
            ("%lld", PrintfLength::Ll),
            ("%jd", PrintfLength::J),
            ("%zd", PrintfLength::Z),
            ("%td", PrintfLength::T),
            ("%Lf", PrintfLength::BigL),
            ("%qd", PrintfLength::Q),
            ("%I32d", PrintfLength::I32),
            ("%I64u", PrintfLength::I64),
            ("%Ix", PrintfLength::I),
            ("%d", PrintfLength::None),
        ];
        for (fmt, expected_len) in cases {
            let spec = parse_printf_spec(fmt).unwrap();
            assert_eq!(spec.length, expected_len, "for {}", fmt);
        }
    }

    #[test]
    fn parse_spec_errors() {
        assert_eq!(parse_printf_spec(""), Err(PrintfParseError::EmptyFormat));
        assert_eq!(
            parse_printf_spec("plain text"),
            Err(PrintfParseError::MissingSpecifier)
        );
        assert_eq!(
            parse_printf_spec("100%%"),
            Err(PrintfParseError::MissingSpecifier)
        );
        assert_eq!(
            parse_printf_spec("%"),
            Err(PrintfParseError::UnterminatedSpecifier)
        );
        assert_eq!(
            parse_printf_spec("%08"),
            Err(PrintfParseError::UnterminatedSpecifier)
        );
        assert_eq!(
            parse_printf_spec("%ll"),
            Err(PrintfParseError::UnterminatedSpecifier)
        );
        assert_eq!(
            parse_printf_spec("%q"),
            Err(PrintfParseError::UnterminatedSpecifier)
        );
        assert_eq!(
            parse_printf_spec("%s"),
            Err(PrintfParseError::InvalidConversion('s'))
        );
        assert_eq!(
            parse_printf_spec("%p"),
            Err(PrintfParseError::InvalidConversion('p'))
        );
        assert_eq!(
            parse_printf_spec("%*d"),
            Err(PrintfParseError::DynamicWidthUnsupported)
        );
        assert_eq!(
            parse_printf_spec("%.*f"),
            Err(PrintfParseError::DynamicPrecisionUnsupported)
        );
        assert_eq!(
            parse_printf_spec("%99999d"),
            Err(PrintfParseError::WidthOverflow)
        );
        assert_eq!(
            parse_printf_spec("%.999f"),
            Err(PrintfParseError::PrecisionOverflow)
        );
    }

    #[test]
    fn parse_format_parts_spans() {
        let p = parse_format_parts("FPS: %.2f ms").unwrap();
        assert_eq!(p.prefix, "FPS: ");
        assert_eq!(p.suffix, " ms");
        assert_eq!(p.trimmed("FPS: %.2f ms"), "%.2f");
        assert!(p.has_decorations());
        assert_eq!(p.spec.precision, Some(2));
        assert_eq!(p.spec.kind, PrintfKind::FLower);

        let bare = parse_format_parts("%d").unwrap();
        assert!(!bare.has_decorations());
    }

    #[test]
    fn sanitize_format_matches_data_type() {
        assert_eq!(sanitize_format_for_data_type("%08X", DataType::U32), "%08X");
        assert_eq!(sanitize_format_for_data_type("%.2f", DataType::S32), "%d");
        assert_eq!(sanitize_format_for_data_type("%d", DataType::F32), "%.3f");
        assert_eq!(sanitize_format_for_data_type("bad", DataType::F64), "%.6f");
        assert_eq!(sanitize_format_for_data_type("%u", DataType::U64), "%u");
    }

    // ---- Integer formatting tests -----------------------------------------

    #[test]
    fn format_signed_decimal_edges() {
        assert_eq!(fmt_i64(0, "%d"), "0");
        assert_eq!(fmt_i64(42, "%d"), "42");
        assert_eq!(fmt_i64(-42, "%d"), "-42");
        assert_eq!(fmt_i64(42, "%i"), "42");
        assert_eq!(fmt_i64(42, "%+d"), "+42");
        assert_eq!(fmt_i64(0, "%+d"), "+0");
        assert_eq!(fmt_i64(-42, "%+d"), "-42");
        assert_eq!(fmt_i64(42, "% d"), " 42");
        assert_eq!(fmt_i64(-42, "% d"), "-42");
        assert_eq!(fmt_i64(42, "%+ d"), "+42");
        assert_eq!(fmt_i64(i64::MAX, "%d"), "9223372036854775807");
        assert_eq!(fmt_i64(i64::MIN, "%d"), "-9223372036854775808");
    }

    #[test]
    fn format_integer_width_precision_flags() {
        assert_eq!(fmt_i64(42, "%5d"), "   42");
        assert_eq!(fmt_i64(42, "%-5d"), "42   ");
        assert_eq!(fmt_i64(42, "%05d"), "00042");
        assert_eq!(fmt_i64(-42, "%05d"), "-0042");
        assert_eq!(fmt_i64(42, "%+05d"), "+0042");
        assert_eq!(fmt_i64(42, "% 05d"), " 0042");
        assert_eq!(fmt_i64(42, "%-05d"), "42   ");
        assert_eq!(fmt_i64(42, "%05.3d"), "  042");
        assert_eq!(fmt_i64(-42, "%06.3d"), "  -042");
        assert_eq!(fmt_i64(0, "%.0d"), "");
        assert_eq!(fmt_i64(0, "%+.0d"), "+");
        assert_eq!(fmt_i64(0, "%5.0d"), "     ");
        assert_eq!(fmt_i64(0, "%.d"), "");
        assert_eq!(fmt_i64(0, "%.4d"), "0000");
    }

    #[test]
    fn format_unsigned_hex_and_octal() {
        assert_eq!(fmt_u64(0, "%u"), "0");
        assert_eq!(fmt_u64(u64::MAX, "%u"), "18446744073709551615");
        assert_eq!(fmt_u64(0xDEADBEEF, "%x"), "deadbeef");
        assert_eq!(fmt_u64(0xDEADBEEF, "%X"), "DEADBEEF");
        assert_eq!(fmt_u64(0x2A, "%#x"), "0x2a");
        assert_eq!(fmt_u64(0x2A, "%#X"), "0X2A");
        assert_eq!(fmt_u64(0, "%#x"), "0");
        assert_eq!(fmt_u64(0, "%#X"), "0");
        assert_eq!(fmt_u64(0, "%#.0x"), "");
        assert_eq!(fmt_u64(0x2A, "%#08X"), "0X00002A");
        assert_eq!(fmt_u64(0x2A, "%#8X"), "    0X2A");
        assert_eq!(fmt_u64(0x2A, "%#-8X"), "0X2A    ");
        assert_eq!(fmt_u64(0x2A, "%#08.4x"), "  0x002a");
        assert_eq!(fmt_u64(0, "%#08.4x"), "    0000");
        assert_eq!(fmt_u64(0, "%o"), "0");
        assert_eq!(fmt_u64(8, "%o"), "10");
        assert_eq!(fmt_u64(8, "%#o"), "010");
        assert_eq!(fmt_u64(0, "%#o"), "0");
        assert_eq!(fmt_u64(0, "%.0o"), "");
        assert_eq!(fmt_u64(0, "%#.0o"), "0");
        assert_eq!(fmt_u64(8, "%#.4o"), "0010");
        assert_eq!(fmt_u64(8, "%#05o"), "00010");
        assert_eq!(fmt_u64(8, "%#5o"), "  010");
        assert_eq!(fmt_u64(8, "%#-5o"), "010  ");
        assert_eq!(fmt_u64(0o777, "%o"), "777");
        assert_eq!(fmt_i64(-1, "%x"), "ffffffffffffffff");
        assert_eq!(fmt_u64(u64::MAX, "%d"), "-1");
    }

    #[test]
    fn format_integer_kind_mismatch() {
        let spec = parse_printf_spec("%.2f").unwrap();
        let mut buf = StackFmt::<32>::new();
        assert_eq!(format_i64_spec(1, &spec, &mut buf), Err(FormatError::KindMismatch));
        assert_eq!(format_u64_spec(1, &spec, &mut buf), Err(FormatError::KindMismatch));
    }

    // ---- Floating-point formatting tests ----------------------------------

    #[test]
    fn format_float_fixed() {
        assert_eq!(fmt_f64(0.0, "%f"), "0.000000");
        assert_eq!(fmt_f64(-0.0, "%.2f"), "-0.00");
        assert_eq!(fmt_f64(3.14159, "%.2f"), "3.14");
        assert_eq!(fmt_f64(3.14159, "%.0f"), "3");
        assert_eq!(fmt_f64(3.14159, "%#.0f"), "3.");
        assert_eq!(fmt_f64(3.14159, "%#.f"), "3.");
        assert_eq!(fmt_f64(2.5, "%+.1f"), "+2.5");
        assert_eq!(fmt_f64(2.5, "% .1f"), " 2.5");
        assert_eq!(fmt_f64(-2.5, "%08.2f"), "-0002.50");
        assert_eq!(fmt_f64(2.5, "%-8.2f"), "2.50    ");
        assert_eq!(fmt_f64(2.5, "%8.2f"), "    2.50");
        assert_eq!(fmt_f64(12.345, "%.2F"), "12.35");
        assert_eq!(fmt_f64(9.996, "%.2f"), "10.00");
    }

    #[test]
    fn format_float_scientific() {
        assert_eq!(fmt_f64(0.0, "%.2e"), "0.00e+00");
        assert_eq!(fmt_f64(-0.0, "%.2E"), "-0.00E+00");
        assert_eq!(fmt_f64(0.0, "%.0e"), "0e+00");
        assert_eq!(fmt_f64(0.0, "%#.0e"), "0.e+00");
        assert_eq!(fmt_f64(1234.5, "%.2e"), "1.23e+03");
        assert_eq!(fmt_f64(1234.5, "%.2E"), "1.23E+03");
        assert_eq!(fmt_f64(0.00042, "%.3e"), "4.200e-04");
        assert_eq!(fmt_f64(1.5e100, "%.1e"), "1.5e+100");
        assert_eq!(fmt_f64(1.5e-100, "%.1E"), "1.5E-100");
        assert_eq!(fmt_f64(9.9, "%.0e"), "1e+01");
        assert_eq!(fmt_f64(9.9, "%#.0e"), "1.e+01");
        assert_eq!(fmt_f64(-12.5, "%+012.2e"), "-0001.25e+01");
    }

    #[test]
    fn format_float_general() {
        assert_eq!(fmt_f64(0.0, "%g"), "0");
        assert_eq!(fmt_f64(-0.0, "%g"), "-0");
        assert_eq!(fmt_f64(0.0, "%#g"), "0.00000");
        assert_eq!(fmt_f64(0.0, "%#.1g"), "0.");
        assert_eq!(fmt_f64(1.5, "%.4g"), "1.5");
        assert_eq!(fmt_f64(1.5, "%#.4g"), "1.500");
        assert_eq!(fmt_f64(123456.0, "%g"), "123456");
        assert_eq!(fmt_f64(123456.0, "%#g"), "123456.");
        assert_eq!(fmt_f64(1234567.0, "%g"), "1.23457e+06");
        assert_eq!(fmt_f64(1234567.0, "%G"), "1.23457E+06");
        assert_eq!(fmt_f64(1000000.0, "%g"), "1e+06");
        assert_eq!(fmt_f64(1000000.0, "%#g"), "1.00000e+06");
        assert_eq!(fmt_f64(0.0001, "%g"), "0.0001");
        assert_eq!(fmt_f64(0.0001, "%#g"), "0.000100000");
        assert_eq!(fmt_f64(0.00009, "%g"), "9e-05");
        assert_eq!(fmt_f64(0.00009, "%#g"), "9.00000e-05");
        assert_eq!(fmt_f64(0.00009999999, "%g"), "0.0001");
        assert_eq!(fmt_f64(120.0, "%.2g"), "1.2e+02");
        assert_eq!(fmt_f64(120.0, "%.4g"), "120");
        assert_eq!(fmt_f64(120.0, "%#.4g"), "120.0");
        assert_eq!(fmt_f64(1200.0, "%.3g"), "1.2e+03");
        assert_eq!(fmt_f64(1200.0, "%#.3g"), "1.20e+03");
        assert_eq!(fmt_f64(0.00123, "%.2G"), "0.0012");
        assert_eq!(fmt_f64(9.99, "%.2g"), "10");
        assert_eq!(fmt_f64(9.99, "%#.2g"), "10.");
        assert_eq!(fmt_f64(100.0, "%.0g"), "1e+02");
        assert_eq!(fmt_f64(100.0, "%#.0g"), "1.e+02");
    }

    #[test]
    fn format_float_special_values() {
        assert_eq!(fmt_f64(f64::INFINITY, "%f"), "inf");
        assert_eq!(fmt_f64(f64::NEG_INFINITY, "%f"), "-inf");
        assert_eq!(fmt_f64(f64::INFINITY, "%+F"), "+INF");
        assert_eq!(fmt_f64(f64::INFINITY, "%08e"), "     inf");
        assert_eq!(fmt_f64(f64::NEG_INFINITY, "%-6G"), "-INF  ");
        assert_eq!(fmt_f64(f64::NAN.copysign(1.0), "%f"), "nan");
        assert_eq!(fmt_f64(f64::NAN.copysign(1.0), "%+F"), "+NAN");
        assert_eq!(fmt_f64(f64::NAN.copysign(-1.0), "%g"), "-nan");
        assert_eq!(fmt_f64(f64::NAN.copysign(1.0), "%06f"), "   nan");
    }

    #[test]
    fn format_float_kind_mismatch_and_overflow() {
        let spec = parse_printf_spec("%d").unwrap();
        let mut buf = StackFmt::<32>::new();
        assert_eq!(format_f64_spec(1.0, &spec, &mut buf), Err(FormatError::KindMismatch));

        let fspec = parse_printf_spec("%.10f").unwrap();
        let mut tiny = StackFmt::<4>::new();
        assert_eq!(
            format_f64_spec(1.23456, &fspec, &mut tiny),
            Err(FormatError::BufferOverflow)
        );
    }

    // ---- Prefix/suffix literal formatting tests ---------------------------

    #[test]
    fn format_with_prefix_suffix_and_escapes() {
        assert_eq!(fmt_f64_full(16.666, "%.2f ms"), "16.67 ms");
        assert_eq!(fmt_u64_full(0xBEEF, "0x%08X"), "0x0000BEEF");
        assert_eq!(fmt_f64_full(42.5, "$%.2f USD"), "$42.50 USD");
        assert_eq!(fmt_i64_full(75, "%d%%"), "75%");
        assert_eq!(fmt_i64_full(42, "%% value: %d"), "% value: 42");
        assert_eq!(fmt_f64_full(12.3, "%.1f µs"), "12.3 µs");
        assert_eq!(fmt_f64_full(21.0, "%.0f°C"), "21°C");
    }

    #[test]
    fn format_data_type_all_variants() {
        let mut buf = StackFmt::<64>::new();
        format_data_type(ScalarVal::S32(-7), "%d", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "-7");

        format_data_type(ScalarVal::S32(-1), "%08X", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "FFFFFFFF");

        format_data_type(ScalarVal::U32(255), "0x%04X", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "0x00FF");

        format_data_type(ScalarVal::S64(i64::MIN), "%lld", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "-9223372036854775808");

        format_data_type(ScalarVal::U64(42), "%llu px", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "42 px");

        format_data_type(ScalarVal::F32(1.5), "%.2f", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "1.50");

        format_data_type(ScalarVal::F64(3.14159265), "bad_fmt", &mut buf).unwrap();
        assert_eq!(buf.as_str(), "3.141593");
    }

    // ---- Scalar text parsing tests ----------------------------------------

    #[test]
    fn parse_integers_decimal_and_bounds() {
        assert_eq!(parse_i32_text("0", None), Ok(0));
        assert_eq!(parse_i32_text("  +42  ", None), Ok(42));
        assert_eq!(parse_i32_text("-42", None), Ok(-42));
        assert_eq!(parse_i32_text("077", Some("%d")), Ok(77));
        assert_eq!(parse_i32_text("1_000_000", None), Ok(1_000_000));
        assert_eq!(parse_i32_text("2147483647", None), Ok(i32::MAX));
        assert_eq!(parse_i32_text("-2147483648", None), Ok(i32::MIN));
        assert_eq!(parse_i32_text("2147483648", None), Err(ScalarParseError::Overflow));
        assert_eq!(parse_i32_text("-2147483649", None), Err(ScalarParseError::Underflow));

        assert_eq!(parse_i64_text("9223372036854775807", None), Ok(i64::MAX));
        assert_eq!(parse_i64_text("-9223372036854775808", None), Ok(i64::MIN));
        assert_eq!(
            parse_i64_text("9223372036854775808", None),
            Err(ScalarParseError::Overflow)
        );
        assert_eq!(
            parse_i64_text("-9223372036854775809", None),
            Err(ScalarParseError::Underflow)
        );

        assert_eq!(parse_u32_text("4294967295", None), Ok(u32::MAX));
        assert_eq!(parse_u32_text("-0", None), Ok(0));
        assert_eq!(parse_u32_text("-1", None), Err(ScalarParseError::Underflow));
        assert_eq!(parse_u32_text("4294967296", None), Err(ScalarParseError::Overflow));

        assert_eq!(parse_u64_text("18446744073709551615", None), Ok(u64::MAX));
        assert_eq!(
            parse_u64_text("18446744073709551616", None),
            Err(ScalarParseError::Overflow)
        );
    }

    #[test]
    fn parse_integers_hex_octal_binary() {
        assert_eq!(parse_u32_text("0x00FF", Some("0x%04X")), Ok(0xFF));
        assert_eq!(parse_u32_text("00FF", Some("0x%04X")), Ok(0xFF));
        assert_eq!(parse_u32_text("0xDEAD_BEEF", Some("%X")), Ok(0xDEADBEEF));
        assert_eq!(parse_u32_text("ff", Some("%x")), Ok(255));
        assert_eq!(parse_i32_text("-0x10", None), Ok(-16));
        assert_eq!(parse_i32_text("-0x80000000", None), Ok(i32::MIN));
        assert_eq!(parse_u32_text("077", Some("%o")), Ok(63));
        assert_eq!(parse_u32_text("0o77", None), Ok(63));
        assert_eq!(parse_u32_text("0b1010_0101", None), Ok(0b1010_0101));

        let opts = ParseOptions::strict();
        assert_eq!(parse_i64_radix("zz", 36, &opts), Ok(1295));
        assert_eq!(parse_u64_radix("10110", 2, &opts), Ok(22));
        assert_eq!(parse_i64_radix("19", 8, &opts), Err(ScalarParseError::InvalidDigit));
    }

    #[test]
    fn parse_floats_and_decorations() {
        assert_eq!(parse_f64_text("3.14", None), Ok(3.14));
        assert_eq!(parse_f64_text("  -0.5  ", None), Ok(-0.5));
        assert_eq!(parse_f64_text(".25", None), Ok(0.25));
        assert_eq!(parse_f64_text("5.", None), Ok(5.0));
        assert_eq!(parse_f64_text("1e-3", None), Ok(0.001));
        assert_eq!(parse_f64_text("6.022E+23", None), Ok(6.022e23));
        assert_eq!(parse_f64_text("12.50 ms", Some("%.2f ms")), Ok(12.5));
        assert_eq!(parse_f64_text("12.50", Some("%.2f ms")), Ok(12.5));
        assert_eq!(parse_f64_text("75.5%", Some("%.1f%%")), Ok(75.5));
        assert_eq!(parse_f64_text("10em", None), Ok(10.0));
        assert_eq!(parse_f64_text("1_000.5", None), Ok(1000.5));

        assert!(parse_f64_text("inf", None).unwrap().is_infinite());
        assert!(parse_f64_text("-infinity", None).unwrap().is_sign_negative());
        assert!(parse_f64_text("NaN", None).unwrap().is_nan());
        assert!(parse_f64_text("-0.0", None).unwrap().is_sign_negative());
        assert_eq!(parse_f64_text("1e400", None), Err(ScalarParseError::Overflow));
        assert_eq!(parse_f32_text("1e40", None), Err(ScalarParseError::Overflow));
        assert!(parse_f32_text("inf", None).unwrap().is_infinite());

        let mut commas = ParseOptions::lenient();
        commas.allow_thousands_commas = true;
        assert_eq!(
            parse_f64_with_options("$1,234.56 USD", Some("$%.2f USD"), &commas),
            Ok(1234.56)
        );
    }

    #[test]
    fn parse_strict_vs_lenient() {
        assert_eq!(parse_i32_text("42px", None), Ok(42));
        assert_eq!(
            parse_scalar_text_strict("42px", DataType::S32, None),
            Err(ScalarParseError::TrailingChars)
        );
        assert_eq!(
            parse_scalar_text_strict("12.50", DataType::F64, Some("%.2f ms")),
            Err(ScalarParseError::InvalidSyntax)
        );
        assert_eq!(
            parse_scalar_text_strict("12.50 ms", DataType::F64, Some("%.2f ms")),
            Ok(ScalarVal::F64(12.5))
        );
        assert_eq!(
            parse_scalar_text_strict("0x00FF", DataType::U32, Some("0x%04X")),
            Ok(ScalarVal::U32(255))
        );
        assert_eq!(
            parse_scalar_text_strict("", DataType::S32, None),
            Err(ScalarParseError::Empty)
        );
        assert_eq!(
            parse_scalar_text_strict("-", DataType::S32, None),
            Err(ScalarParseError::InvalidSyntax)
        );
        assert_eq!(
            parse_scalar_text_strict("   ", DataType::F64, None),
            Err(ScalarParseError::Empty)
        );
        assert_eq!(
            parse_scalar_text_strict("abc", DataType::F64, None),
            Err(ScalarParseError::InvalidSyntax)
        );
        assert_eq!(
            parse_scalar_text_strict("% value: 42", DataType::S32, Some("%% value: %d")),
            Ok(ScalarVal::S32(42))
        );
    }

    #[test]
    fn parse_utf8_unit_decorations() {
        assert_eq!(parse_f64_text("12.3 µs", Some("%.1f µs")), Ok(12.3));
        assert_eq!(parse_f64_text("21°C", Some("%.0f°C")), Ok(21.0));
        assert_eq!(
            parse_scalar_text_strict("€99.95", DataType::F64, Some("€%.2f")),
            Ok(ScalarVal::F64(99.95))
        );
    }

    #[test]
    fn data_type_apply_from_text_behavior() {
        let (changed, val) =
            data_type_apply_from_text("12.50 ms", DataType::F64, "%.2f ms", ScalarVal::F64(1.0));
        assert!(changed);
        assert_eq!(val, ScalarVal::F64(12.5));

        let (changed, val) =
            data_type_apply_from_text("12.50 ms", DataType::F64, "%.2f ms", ScalarVal::F64(12.5));
        assert!(!changed);
        assert_eq!(val, ScalarVal::F64(12.5));

        let (changed, val) =
            data_type_apply_from_text("not_a_num", DataType::S32, "%d", ScalarVal::S32(7));
        assert!(!changed);
        assert_eq!(val, ScalarVal::S32(7));

        let (changed, val) =
            data_type_apply_from_text("-0.0", DataType::F64, "%.1f", ScalarVal::F64(0.0));
        assert!(changed);
        match val {
            ScalarVal::F64(v) => assert!(v.is_sign_negative()),
            _ => panic!("expected F64"),
        }
    }

    // ---- Format <-> Parse roundtrip tests ---------------------------------

    #[test]
    fn roundtrip_formatted_scalars() {
        let mut buf = StackFmt::<128>::new();

        for &v in &[i32::MIN, -12345, -1, 0, 1, 42, i32::MAX] {
            format_data_type(ScalarVal::S32(v), "%d pts", &mut buf).unwrap();
            assert_eq!(parse_i32_text(buf.as_str(), Some("%d pts")), Ok(v));
        }

        for &v in &[0u32, 1, 0xFF, 0x1234_5678, u32::MAX] {
            format_data_type(ScalarVal::U32(v), "0x%08X", &mut buf).unwrap();
            assert_eq!(parse_u32_text(buf.as_str(), Some("0x%08X")), Ok(v));
        }

        for &v in &[0u64, 7, 0o755, 0o12345670] {
            format_data_type(ScalarVal::U64(v), "%#o", &mut buf).unwrap();
            assert_eq!(parse_u64_text(buf.as_str(), Some("%#o")), Ok(v));
        }

        for &v in &[-123.45_f64, -0.0, 0.0, 0.5, 16.67, 9999.99] {
            format_data_type(ScalarVal::F64(v), "%.2f ms", &mut buf).unwrap();
            let parsed = parse_f64_text(buf.as_str(), Some("%.2f ms")).unwrap();
            assert!((parsed - v).abs() < 1e-12);
            assert_eq!(parsed.is_sign_negative(), v.is_sign_negative());
        }
    }

    #[test]
    fn scalar_val_conversions() {
        assert_eq!(ScalarVal::S32(-1).data_type(), DataType::S32);
        assert_eq!(ScalarVal::U32(1).data_type(), DataType::U32);
        assert_eq!(ScalarVal::S64(-1).data_type(), DataType::S64);
        assert_eq!(ScalarVal::U64(1).data_type(), DataType::U64);
        assert_eq!(ScalarVal::F32(1.0).data_type(), DataType::F32);
        assert_eq!(ScalarVal::F64(1.0).data_type(), DataType::F64);

        assert_eq!(ScalarVal::S32(-1).as_u64(), u32::MAX as u64);
        assert_eq!(ScalarVal::S32(-1).as_i64(), -1);
        assert_eq!(ScalarVal::F64(2.7).as_i64(), 3);
        assert_eq!(ScalarVal::U32(9).as_f64(), 9.0);
    }

    #[test]
    fn spec_effective_precision_and_slice_accessors() {
        let int_default = parse_printf_spec("%d").unwrap();
        assert_eq!(int_default.effective_precision(), 1);
        assert_eq!(parse_printf_spec("%.0d").unwrap().effective_precision(), 0);

        let f_default = parse_printf_spec("%f").unwrap();
        assert_eq!(f_default.effective_precision(), 6);
        assert_eq!(parse_printf_spec("%.0f").unwrap().effective_precision(), 0);

        let g_zero = parse_printf_spec("%.0g").unwrap();
        assert_eq!(g_zero.effective_precision(), 1);
        assert_eq!(parse_printf_spec("%g").unwrap().effective_precision(), 6);

        let full = "pre:%.3f:post";
        let s = parse_printf_spec(full).unwrap();
        assert_eq!(s.prefix_in(full), "pre:");
        assert_eq!(s.raw_spec_in(full), "%.3f");
        assert_eq!(s.suffix_in(full), ":post");
    }

    #[test]
    fn large_precision_and_f64_max_fixed() {
        let huge = fmt_f64(f64::MAX, "%.2f");
        assert!(huge.ends_with(".00"));
        assert!(huge.starts_with("17976931348623157"));

        let precise = fmt_f64(1.5, "%.40f");
        assert_eq!(precise.len(), 42); // "1." + 40 digits
        assert!(precise.starts_with("1.5000000000"));
    }

    #[test]
    fn zero_alloc_reusable_stack_buffer() {
        let mut buf = StackFmt::<64>::new();
        for i in 0..10 {
            format_data_type(ScalarVal::S32(i), "item #%02d", &mut buf).unwrap();
            assert_eq!(buf.len(), 8);
            assert!(buf.as_str().starts_with("item #0"));
        }
    }
}

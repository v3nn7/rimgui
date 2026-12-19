// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure safe Rust SVG path parser, arc-to-Bézier converter, flattener,
//! concave/hole-aware triangulator, and [`DrawList`] emitter.
//!
//! Covers:
//! - [`SvgCmd`] — all SVG 1.1 / SVG 2 path commands (`M`, `m`, `L`, `l`, `H`,
//!   `h`, `V`, `v`, `C`, `c`, `S`, `s`, `Q`, `q`, `T`, `t`, `A`, `a`, `Z`, `z`)
//! - [`SvgParseError`] — byte-accurate parse diagnostics implementing
//!   [`core::fmt::Display`] and [`std::error::Error`]
//! - [`parse_svg_path`] — full SVG path grammar including packed numbers
//!   (`10-20`, `1.5.5`, `.5.6`, `1e-5.5`), compact arc flags (`01`, `10`, `11`),
//!   and implicit command repetition (`M` → `L`, `m` → `l`)
//! - [`arc_endpoint_to_center`] & [`arc_to_cubics`] — exact W3C SVG 1.1
//!   Appendix F.6 elliptical arc conversion in `f64` precision
//! - [`flatten_svg_commands`] & [`flatten_svg_commands_ex`] — adaptive
//!   de Casteljau Bézier flattening with smooth-curve control-point reflection
//! - [`svg_bounds`], [`svg_control_bounds`], [`svg_subpaths_bounds`]
//! - [`SvgTransform`] — lightweight 2D affine transform with
//!   [`SvgTransform::fit_into_rect`]
//! - [`SvgFillRule`] (`NonZero` / `EvenOdd`) with self-contained ear-clipping
//!   triangulation and hole bridging
//! - [`draw_svg_path_stroke`], [`draw_svg_path_stroke_ex`],
//!   [`draw_svg_commands_stroke`], [`draw_svg_path_fill`],
//!   [`draw_svg_path_fill_ex`], [`draw_svg_commands_fill`]
//! - Built-in 24×24 viewBox UI icon constants (`ICON_*` and
//!   [`ALL_SAMPLE_ICONS`])
//!
//! Zero external dependencies, zero `unsafe`, zero `static mut`, and zero
//! `Rc<RefCell<_>>`.

use core::f64::consts::{FRAC_PI_2, TAU};
use core::fmt;

use crate::draw::DrawList;
use crate::types::{DrawFlags, IM_COL32_A_MASK, Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default flatness tolerance (in path coordinates) when flattening curves.
pub const DEFAULT_FLATTEN_TOLERANCE: f32 = 0.25;

/// Default maximum adaptive de Casteljau recursion depth per curve segment.
pub const DEFAULT_MAX_SUBDIVISION_DEPTH: u8 = 10;

/// Default epsilon used to collapse duplicate consecutive flattened points.
pub const DEFAULT_DEDUP_EPSILON: f32 = 1e-5;

/// Standard icon coordinate space size for all built-in `ICON_*` constants.
pub const ICON_VIEWBOX_SIZE: f32 = 24.0;

// ---------------------------------------------------------------------------
// Built-in 24x24 SVG icon path constants
// ---------------------------------------------------------------------------

/// Solid play triangle (24×24 viewBox).
pub const ICON_PLAY: &str = "M6 4 L20 12 L6 20 Z";

/// Two vertical pause bars (24×24 viewBox).
pub const ICON_PAUSE: &str = "M6 4 H10 V20 H6 Z M14 4 H18 V20 H14 Z";

/// Solid stop square (24×24 viewBox).
pub const ICON_STOP: &str = "M5 5 H19 V19 H5 Z";

/// Checkmark stroke icon (24×24 viewBox).
pub const ICON_CHECK: &str = "M4 12.5 L9.5 18 L20 6.5";

/// Cross / close icon (24×24 viewBox).
pub const ICON_CLOSE: &str = "M6 6 L18 18 M18 6 L6 18";

/// Plus / add icon (24×24 viewBox).
pub const ICON_PLUS: &str = "M12 5 V19 M5 12 H19";

/// Minus / subtract icon (24×24 viewBox).
pub const ICON_MINUS: &str = "M5 12 H19";

/// Right-pointing arrow (24×24 viewBox).
pub const ICON_ARROW_RIGHT: &str = "M4 12 H19 M13 6 L19 12 L13 18";

/// Left-pointing arrow (24×24 viewBox).
pub const ICON_ARROW_LEFT: &str = "M20 12 H5 M11 6 L5 12 L11 18";

/// Up-pointing arrow (24×24 viewBox).
pub const ICON_ARROW_UP: &str = "M12 20 V5 M6 11 L12 5 L18 11";

/// Down-pointing arrow (24×24 viewBox).
pub const ICON_ARROW_DOWN: &str = "M12 4 V19 M6 13 L12 19 L18 13";

/// Right-pointing chevron (24×24 viewBox).
pub const ICON_CHEVRON_RIGHT: &str = "M9 6 L15 12 L9 18";

/// Down-pointing chevron (24×24 viewBox).
pub const ICON_CHEVRON_DOWN: &str = "M6 9 L12 15 L18 9";

/// Magnifying glass search icon using circular arcs (24×24 viewBox).
pub const ICON_SEARCH: &str =
    "M10.5 4 A6.5 6.5 0 1 0 10.5 17 A6.5 6.5 0 1 0 10.5 4 Z M15.2 15.2 L20 20";

/// Gear / settings icon with circular inner cutout (24×24 viewBox).
pub const ICON_GEAR: &str = "M12 2 H14 L14.6 5.1 A7.1 7.1 0 0 1 16.5 5.9 L19.1 4.1 L20.5 5.5 L18.7 8.1 A7.1 7.1 0 0 1 19.5 10 L22.6 10.6 V12.6 L19.5 13.2 A7.1 7.1 0 0 1 18.7 15.1 L20.5 17.7 L19.1 19.1 L16.5 17.3 A7.1 7.1 0 0 1 14.6 18.1 L14 21.2 H10 L9.4 18.1 A7.1 7.1 0 0 1 7.5 17.3 L4.9 19.1 L3.5 17.7 L5.3 15.1 A7.1 7.1 0 0 1 4.5 13.2 L1.4 12.6 V10.6 L4.5 10 A7.1 7.1 0 0 1 5.3 8.1 L3.5 5.5 L4.9 4.1 L7.5 5.9 A7.1 7.1 0 0 1 9.4 5.1 L10 2 Z M12 8.2 A3.4 3.4 0 1 0 12 15 A3.4 3.4 0 1 0 12 8.2 Z";

/// House / home icon (24×24 viewBox).
pub const ICON_HOME: &str = "M3 11 L12 3 L21 11 H18.5 V20 H14 V14 H10 V20 H5.5 V11 Z";

/// Heart icon using cubic Bézier curves (24×24 viewBox).
pub const ICON_HEART: &str = "M12 20.5 C12 20.5 4 15.2 4 9.2 C4 6.2 6.3 4 9 4 C10.6 4 11.5 4.8 12 5.9 C12.5 4.8 13.4 4 15 4 C17.7 4 20 6.2 20 9.2 C20 15.2 12 20.5 12 20.5 Z";

/// Five-pointed concave star icon (24×24 viewBox).
pub const ICON_STAR: &str = "M12 2.5 L14.9 8.6 L21.6 9.5 L16.7 14.2 L17.9 20.9 L12 17.7 L6.1 20.9 L7.3 14.2 L2.4 9.5 L9.1 8.6 Z";

/// Folder icon (24×24 viewBox).
pub const ICON_FOLDER: &str = "M3 6.5 H9.5 L11.5 8.5 H21 V19 H3 Z";

/// Document / file icon with folded corner (24×24 viewBox).
pub const ICON_FILE: &str = "M6 3 H14.5 L19 7.5 V21 H6 Z M14.5 3 V7.5 H19";

/// Trash can icon (24×24 viewBox).
pub const ICON_TRASH: &str =
    "M4 7 H20 M9 7 V4.5 H15 V7 M6.5 7 L7.5 20 H16.5 L17.5 7 M10 11 V17 M14 11 V17";

/// Warning triangle with exclamation mark (24×24 viewBox).
pub const ICON_WARNING: &str = "M12 3 L22 20 H2 Z M12 9 V14 M12 16.5 V17.5";

/// Info circle icon using elliptical arcs (24×24 viewBox).
pub const ICON_INFO: &str =
    "M12 3 A9 9 0 1 0 12 21 A9 9 0 1 0 12 3 Z M12 11 V16 M12 7.5 V8.5";

/// Padlock icon with arc shackle (24×24 viewBox).
pub const ICON_LOCK: &str = "M7 11 V7.5 A5 5 0 0 1 17 7.5 V11 M5 11 H19 V20 H5 Z";

/// Eye / visibility icon using quadratic Bézier curves (24×24 viewBox).
pub const ICON_EYE: &str =
    "M2 12 Q12 3 22 12 Q12 21 2 12 Z M12 9 A3 3 0 1 0 12 15 A3 3 0 1 0 12 9 Z";

/// Circular refresh icon using arcs and arrowhead (24×24 viewBox).
pub const ICON_REFRESH: &str =
    "M19.5 12 A7.5 7.5 0 1 1 17.3 6.7 L20 9.4 M20 4 V9.4 H14.6";

/// Pencil / edit icon (24×24 viewBox).
pub const ICON_EDIT: &str = "M4 20 H8 L19 9 L15 5 L4 16 Z M13.5 6.5 L17.5 10.5";

/// Complete catalog of `(name, svg_path_data)` pairs for all built-in icons.
pub const ALL_SAMPLE_ICONS: &[(&str, &str)] = &[
    ("play", ICON_PLAY),
    ("pause", ICON_PAUSE),
    ("stop", ICON_STOP),
    ("check", ICON_CHECK),
    ("close", ICON_CLOSE),
    ("plus", ICON_PLUS),
    ("minus", ICON_MINUS),
    ("arrow_right", ICON_ARROW_RIGHT),
    ("arrow_left", ICON_ARROW_LEFT),
    ("arrow_up", ICON_ARROW_UP),
    ("arrow_down", ICON_ARROW_DOWN),
    ("chevron_right", ICON_CHEVRON_RIGHT),
    ("chevron_down", ICON_CHEVRON_DOWN),
    ("search", ICON_SEARCH),
    ("gear", ICON_GEAR),
    ("home", ICON_HOME),
    ("heart", ICON_HEART),
    ("star", ICON_STAR),
    ("folder", ICON_FOLDER),
    ("file", ICON_FILE),
    ("trash", ICON_TRASH),
    ("warning", ICON_WARNING),
    ("info", ICON_INFO),
    ("lock", ICON_LOCK),
    ("eye", ICON_EYE),
    ("refresh", ICON_REFRESH),
    ("edit", ICON_EDIT),
];

// ---------------------------------------------------------------------------
// SvgParseError
// ---------------------------------------------------------------------------

/// Error returned by [`parse_svg_path`] when encountering invalid SVG path data.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SvgParseError {
    /// Unexpected character at `byte_offset`.
    UnexpectedChar { byte_offset: usize, ch: char },
    /// Input ended while more tokens were expected.
    UnexpectedEof {
        byte_offset: usize,
        expected: &'static str,
    },
    /// Unknown path command letter at `byte_offset`.
    InvalidCommand { byte_offset: usize, ch: char },
    /// Malformed numeric literal starting at `byte_offset`.
    InvalidNumber { byte_offset: usize },
    /// Elliptical arc flag was neither `'0'` nor `'1'`.
    InvalidArcFlag { byte_offset: usize, ch: char },
    /// First command in a non-empty SVG path was not `M` or `m`.
    MissingInitialMoveTo { byte_offset: usize, ch: char },
    /// Numeric literal overflowed finite `f32` range.
    NumberOverflow { byte_offset: usize },
}

impl SvgParseError {
    /// Returns the zero-based byte offset in the input string where the error occurred.
    #[inline]
    pub const fn byte_offset(&self) -> usize {
        match *self {
            Self::UnexpectedChar { byte_offset, .. }
            | Self::UnexpectedEof { byte_offset, .. }
            | Self::InvalidCommand { byte_offset, .. }
            | Self::InvalidNumber { byte_offset }
            | Self::InvalidArcFlag { byte_offset, .. }
            | Self::MissingInitialMoveTo { byte_offset, .. }
            | Self::NumberOverflow { byte_offset } => byte_offset,
        }
    }
}

impl fmt::Display for SvgParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedChar { byte_offset, ch } => {
                write!(f, "unexpected character {ch:?} at byte {byte_offset}")
            }
            Self::UnexpectedEof {
                byte_offset,
                expected,
            } => write!(
                f,
                "unexpected end of input at byte {byte_offset}, expected {expected}"
            ),
            Self::InvalidCommand { byte_offset, ch } => {
                write!(f, "invalid SVG command {ch:?} at byte {byte_offset}")
            }
            Self::InvalidNumber { byte_offset } => {
                write!(f, "invalid number at byte {byte_offset}")
            }
            Self::InvalidArcFlag { byte_offset, ch } => {
                write!(
                    f,
                    "invalid arc flag {ch:?} at byte {byte_offset} (expected '0' or '1')"
                )
            }
            Self::MissingInitialMoveTo { byte_offset, ch } => {
                write!(
                    f,
                    "SVG path must begin with 'M' or 'm', found {ch:?} at byte {byte_offset}"
                )
            }
            Self::NumberOverflow { byte_offset } => {
                write!(f, "number overflows finite f32 at byte {byte_offset}")
            }
        }
    }
}

impl std::error::Error for SvgParseError {}

// ---------------------------------------------------------------------------
// SvgCmd
// ---------------------------------------------------------------------------

/// A single parsed SVG path command (`d` attribute instruction).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SvgCmd {
    /// `M` / `m` — start a new subpath at `(x, y)`.
    MoveTo { rel: bool, x: f32, y: f32 },
    /// `L` / `l` — straight line to `(x, y)`.
    LineTo { rel: bool, x: f32, y: f32 },
    /// `H` / `h` — horizontal line to `x`.
    HLineTo { rel: bool, x: f32 },
    /// `V` / `v` — vertical line to `y`.
    VLineTo { rel: bool, y: f32 },
    /// `C` / `c` — cubic Bézier curve with control points `(x1, y1)`, `(x2, y2)` and end `(x, y)`.
    CubicTo {
        rel: bool,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        x: f32,
        y: f32,
    },
    /// `S` / `s` — smooth cubic Bézier curve with reflected first control point.
    SmoothCubicTo {
        rel: bool,
        x2: f32,
        y2: f32,
        x: f32,
        y: f32,
    },
    /// `Q` / `q` — quadratic Bézier curve with control point `(x1, y1)` and end `(x, y)`.
    QuadTo {
        rel: bool,
        x1: f32,
        y1: f32,
        x: f32,
        y: f32,
    },
    /// `T` / `t` — smooth quadratic Bézier curve with reflected control point.
    SmoothQuadTo { rel: bool, x: f32, y: f32 },
    /// `A` / `a` — elliptical arc parameterized by radii, rotation (degrees), flags, and endpoint.
    ArcTo {
        rel: bool,
        rx: f32,
        ry: f32,
        x_axis_rotation: f32,
        large_arc: bool,
        sweep: bool,
        x: f32,
        y: f32,
    },
    /// `Z` / `z` — close the current subpath back to its initial point.
    ClosePath,
}

impl SvgCmd {
    /// Returns `true` if this command uses relative coordinates.
    #[inline]
    pub const fn is_relative(&self) -> bool {
        match *self {
            Self::MoveTo { rel, .. }
            | Self::LineTo { rel, .. }
            | Self::HLineTo { rel, .. }
            | Self::VLineTo { rel, .. }
            | Self::CubicTo { rel, .. }
            | Self::SmoothCubicTo { rel, .. }
            | Self::QuadTo { rel, .. }
            | Self::SmoothQuadTo { rel, .. }
            | Self::ArcTo { rel, .. } => rel,
            Self::ClosePath => false,
        }
    }

    /// Returns the canonical SVG command letter matching this variant and relativity.
    #[inline]
    pub const fn command_char(&self) -> char {
        match *self {
            Self::MoveTo { rel: false, .. } => 'M',
            Self::MoveTo { rel: true, .. } => 'm',
            Self::LineTo { rel: false, .. } => 'L',
            Self::LineTo { rel: true, .. } => 'l',
            Self::HLineTo { rel: false, .. } => 'H',
            Self::HLineTo { rel: true, .. } => 'h',
            Self::VLineTo { rel: false, .. } => 'V',
            Self::VLineTo { rel: true, .. } => 'v',
            Self::CubicTo { rel: false, .. } => 'C',
            Self::CubicTo { rel: true, .. } => 'c',
            Self::SmoothCubicTo { rel: false, .. } => 'S',
            Self::SmoothCubicTo { rel: true, .. } => 's',
            Self::QuadTo { rel: false, .. } => 'Q',
            Self::QuadTo { rel: true, .. } => 'q',
            Self::SmoothQuadTo { rel: false, .. } => 'T',
            Self::SmoothQuadTo { rel: true, .. } => 't',
            Self::ArcTo { rel: false, .. } => 'A',
            Self::ArcTo { rel: true, .. } => 'a',
            Self::ClosePath => 'Z',
        }
    }

    /// Converts this command to absolute coordinates relative to `current`.
    #[inline]
    pub fn to_absolute(&self, current: Vec2) -> Self {
        match *self {
            Self::MoveTo { rel: true, x, y } => Self::MoveTo {
                rel: false,
                x: current.x + x,
                y: current.y + y,
            },
            Self::LineTo { rel: true, x, y } => Self::LineTo {
                rel: false,
                x: current.x + x,
                y: current.y + y,
            },
            Self::HLineTo { rel: true, x } => Self::HLineTo {
                rel: false,
                x: current.x + x,
            },
            Self::VLineTo { rel: true, y } => Self::VLineTo {
                rel: false,
                y: current.y + y,
            },
            Self::CubicTo {
                rel: true,
                x1,
                y1,
                x2,
                y2,
                x,
                y,
            } => Self::CubicTo {
                rel: false,
                x1: current.x + x1,
                y1: current.y + y1,
                x2: current.x + x2,
                y2: current.y + y2,
                x: current.x + x,
                y: current.y + y,
            },
            Self::SmoothCubicTo {
                rel: true,
                x2,
                y2,
                x,
                y,
            } => Self::SmoothCubicTo {
                rel: false,
                x2: current.x + x2,
                y2: current.y + y2,
                x: current.x + x,
                y: current.y + y,
            },
            Self::QuadTo {
                rel: true,
                x1,
                y1,
                x,
                y,
            } => Self::QuadTo {
                rel: false,
                x1: current.x + x1,
                y1: current.y + y1,
                x: current.x + x,
                y: current.y + y,
            },
            Self::SmoothQuadTo { rel: true, x, y } => Self::SmoothQuadTo {
                rel: false,
                x: current.x + x,
                y: current.y + y,
            },
            Self::ArcTo {
                rel: true,
                rx,
                ry,
                x_axis_rotation,
                large_arc,
                sweep,
                x,
                y,
            } => Self::ArcTo {
                rel: false,
                rx,
                ry,
                x_axis_rotation,
                large_arc,
                sweep,
                x: current.x + x,
                y: current.y + y,
            },
            other => other,
        }
    }
}

// ---------------------------------------------------------------------------
// SVG path parser (SVG 1.1 / SVG 2 grammar)
// ---------------------------------------------------------------------------

#[inline]
const fn is_svg_wsp(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C)
}

#[inline]
const fn is_svg_command(b: u8) -> bool {
    matches!(
        b,
        b'M' | b'm'
            | b'L'
            | b'l'
            | b'H'
            | b'h'
            | b'V'
            | b'v'
            | b'C'
            | b'c'
            | b'S'
            | b's'
            | b'Q'
            | b'q'
            | b'T'
            | b't'
            | b'A'
            | b'a'
            | b'Z'
            | b'z'
    )
}

#[inline]
const fn starts_number(b: u8) -> bool {
    b.is_ascii_digit() || b == b'+' || b == b'-' || b == b'.'
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    #[inline]
    fn skip_wsp(&mut self) {
        while let Some(b) = self.peek_byte() {
            if is_svg_wsp(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    /// Consumes optional SVG `comma-wsp` separator between arguments of a command.
    fn skip_comma_wsp(&mut self) {
        self.skip_wsp();
        if self.peek_byte() == Some(b',') {
            self.pos += 1;
            self.skip_wsp();
        }
    }

    /// Parses one SVG floating-point number without requiring trailing delimiter.
    ///
    /// Handles packed forms such as `10-20`, `1.5.5`, `.5.6`, `1e-5.5`, and
    /// rejects malformed tokens like `.`, `-`, `+`, `1e`, or `1e+`.
    fn parse_number(&mut self, first_in_cmd: bool) -> Result<f32, SvgParseError> {
        if first_in_cmd {
            self.skip_wsp();
        } else {
            self.skip_comma_wsp();
        }

        let start = self.pos;
        let Some(first) = self.peek_byte() else {
            return Err(SvgParseError::UnexpectedEof {
                byte_offset: start,
                expected: "number",
            });
        };

        if !starts_number(first) {
            let ch = self.peek_char().unwrap_or('\0');
            return Err(SvgParseError::UnexpectedChar {
                byte_offset: start,
                ch,
            });
        }

        // Optional sign
        if matches!(self.peek_byte(), Some(b'+' | b'-')) {
            self.pos += 1;
        }

        // Integer digits
        let int_start = self.pos;
        while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let has_int_digits = self.pos > int_start;

        // Optional fractional part
        let mut has_frac_digits = false;
        if self.peek_byte() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            has_frac_digits = self.pos > frac_start;
        }

        if !has_int_digits && !has_frac_digits {
            return Err(SvgParseError::InvalidNumber { byte_offset: start });
        }

        // Optional exponent
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(SvgParseError::InvalidNumber { byte_offset: start });
            }
        }

        let token = &self.src[start..self.pos];
        let val_f64 = token
            .parse::<f64>()
            .map_err(|_| SvgParseError::InvalidNumber { byte_offset: start })?;
        if !val_f64.is_finite() {
            return Err(SvgParseError::NumberOverflow { byte_offset: start });
        }
        let val_f32 = val_f64 as f32;
        if !val_f32.is_finite() {
            return Err(SvgParseError::NumberOverflow { byte_offset: start });
        }
        Ok(val_f32)
    }

    /// Parses a single SVG arc flag (`'0'` or `'1'`). Whitespace/comma before
    /// the flag is optional so compact syntax like `a5 5 0 0110 0` works.
    fn parse_arc_flag(&mut self) -> Result<bool, SvgParseError> {
        self.skip_comma_wsp();
        let offset = self.pos;
        let Some(b) = self.peek_byte() else {
            return Err(SvgParseError::UnexpectedEof {
                byte_offset: offset,
                expected: "arc flag ('0' or '1')",
            });
        };
        match b {
            b'0' => {
                self.pos += 1;
                Ok(false)
            }
            b'1' => {
                self.pos += 1;
                Ok(true)
            }
            _ => {
                let ch = self.peek_char().unwrap_or('\0');
                Err(SvgParseError::InvalidArcFlag {
                    byte_offset: offset,
                    ch,
                })
            }
        }
    }

    /// Returns `true` if another argument follows for the active command
    /// (handling optional commas while rejecting stray/double commas).
    fn has_more_args(&mut self) -> Result<bool, SvgParseError> {
        let saved = self.pos;
        self.skip_wsp();
        let had_comma = if self.peek_byte() == Some(b',') {
            self.pos += 1;
            self.skip_wsp();
            true
        } else {
            false
        };

        let result = match self.peek_byte() {
            Some(b) if starts_number(b) => Ok(true),
            Some(_) if had_comma => {
                let ch = self.peek_char().unwrap_or('\0');
                Err(SvgParseError::UnexpectedChar {
                    byte_offset: self.pos,
                    ch,
                })
            }
            None if had_comma => Err(SvgParseError::UnexpectedEof {
                byte_offset: self.pos,
                expected: "number after comma",
            }),
            _ => Ok(false),
        };

        // Rewind so `parse_number` sees the exact delimiter state.
        if matches!(result, Ok(true)) {
            self.pos = saved;
        }
        result
    }
}

/// Parses an SVG path data string (`d` attribute) into a sequence of [`SvgCmd`].
///
/// Empty or whitespace-only strings return `Ok(Vec::new())`.
/// Per SVG 1.1 / SVG 2:
/// - A non-empty path must start with `M` or `m`.
/// - If the very first command is `m`, its initial coordinate pair is treated
///   as absolute `M` and any implicit trailing pairs are treated as relative `l`.
/// - Implicit pairs after `M` become `L`.
pub fn parse_svg_path(d: &str) -> Result<Vec<SvgCmd>, SvgParseError> {
    let mut parser = Parser::new(d);
    let mut cmds = Vec::new();
    let mut active_cmd: Option<u8> = None;
    let mut first_command = true;

    loop {
        parser.skip_wsp();
        let Some(b) = parser.peek_byte() else {
            break;
        };

        let cmd_byte = if is_svg_command(b) {
            parser.pos += 1;
            if first_command && !matches!(b, b'M' | b'm') {
                return Err(SvgParseError::MissingInitialMoveTo {
                    byte_offset: parser.pos - 1,
                    ch: b as char,
                });
            }
            b
        } else if first_command {
            let ch = parser.peek_char().unwrap_or('\0');
            return if ch.is_ascii_alphabetic() {
                Err(SvgParseError::InvalidCommand {
                    byte_offset: parser.pos,
                    ch,
                })
            } else {
                Err(SvgParseError::UnexpectedChar {
                    byte_offset: parser.pos,
                    ch,
                })
            };
        } else if let Some(prev) = active_cmd {
            if matches!(prev, b'Z' | b'z') {
                let ch = parser.peek_char().unwrap_or('\0');
                return if ch.is_ascii_alphabetic() {
                    Err(SvgParseError::InvalidCommand {
                        byte_offset: parser.pos,
                        ch,
                    })
                } else {
                    Err(SvgParseError::UnexpectedChar {
                        byte_offset: parser.pos,
                        ch,
                    })
                };
            }
            if starts_number(b) {
                match prev {
                    b'M' => b'L',
                    b'm' => b'l',
                    other => other,
                }
            } else {
                let ch = parser.peek_char().unwrap_or('\0');
                return if ch.is_ascii_alphabetic() {
                    Err(SvgParseError::InvalidCommand {
                        byte_offset: parser.pos,
                        ch,
                    })
                } else {
                    Err(SvgParseError::UnexpectedChar {
                        byte_offset: parser.pos,
                        ch,
                    })
                };
            }
        } else {
            let ch = parser.peek_char().unwrap_or('\0');
            return Err(SvgParseError::UnexpectedChar {
                byte_offset: parser.pos,
                ch,
            });
        };

        let is_initial_lowercase_m = first_command && cmd_byte == b'm';
        first_command = false;

        match cmd_byte {
            b'Z' | b'z' => {
                cmds.push(SvgCmd::ClosePath);
                active_cmd = Some(cmd_byte);
            }
            b'M' | b'm' => {
                let rel_cmd = cmd_byte == b'm';
                let x = parser.parse_number(true)?;
                let y = parser.parse_number(false)?;
                cmds.push(SvgCmd::MoveTo {
                    rel: if is_initial_lowercase_m {
                        false
                    } else {
                        rel_cmd
                    },
                    x,
                    y,
                });
                // Subsequent implicit coordinate pairs after M/m are L/l.
                while parser.has_more_args()? {
                    let lx = parser.parse_number(false)?;
                    let ly = parser.parse_number(false)?;
                    cmds.push(SvgCmd::LineTo {
                        rel: rel_cmd,
                        x: lx,
                        y: ly,
                    });
                }
                active_cmd = Some(if rel_cmd { b'l' } else { b'L' });
            }
            b'L' | b'l' => {
                let rel = cmd_byte == b'l';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x = parser.parse_number(first)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::LineTo { rel, x, y });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'H' | b'h' => {
                let rel = cmd_byte == b'h';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x = parser.parse_number(first)?;
                    cmds.push(SvgCmd::HLineTo { rel, x });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'V' | b'v' => {
                let rel = cmd_byte == b'v';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let y = parser.parse_number(first)?;
                    cmds.push(SvgCmd::VLineTo { rel, y });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'C' | b'c' => {
                let rel = cmd_byte == b'c';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x1 = parser.parse_number(first)?;
                    let y1 = parser.parse_number(false)?;
                    let x2 = parser.parse_number(false)?;
                    let y2 = parser.parse_number(false)?;
                    let x = parser.parse_number(false)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::CubicTo {
                        rel,
                        x1,
                        y1,
                        x2,
                        y2,
                        x,
                        y,
                    });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'S' | b's' => {
                let rel = cmd_byte == b's';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x2 = parser.parse_number(first)?;
                    let y2 = parser.parse_number(false)?;
                    let x = parser.parse_number(false)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::SmoothCubicTo {
                        rel,
                        x2,
                        y2,
                        x,
                        y,
                    });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'Q' | b'q' => {
                let rel = cmd_byte == b'q';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x1 = parser.parse_number(first)?;
                    let y1 = parser.parse_number(false)?;
                    let x = parser.parse_number(false)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::QuadTo { rel, x1, y1, x, y });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'T' | b't' => {
                let rel = cmd_byte == b't';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let x = parser.parse_number(first)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::SmoothQuadTo { rel, x, y });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            b'A' | b'a' => {
                let rel = cmd_byte == b'a';
                let mut first = true;
                while first || parser.has_more_args()? {
                    let rx = parser.parse_number(first)?;
                    let ry = parser.parse_number(false)?;
                    let x_axis_rotation = parser.parse_number(false)?;
                    let large_arc = parser.parse_arc_flag()?;
                    let sweep = parser.parse_arc_flag()?;
                    let x = parser.parse_number(false)?;
                    let y = parser.parse_number(false)?;
                    cmds.push(SvgCmd::ArcTo {
                        rel,
                        rx,
                        ry,
                        x_axis_rotation,
                        large_arc,
                        sweep,
                        x,
                        y,
                    });
                    first = false;
                }
                active_cmd = Some(cmd_byte);
            }
            _ => unreachable!("is_svg_command filtered command bytes"),
        }
    }

    Ok(cmds)
}

// ---------------------------------------------------------------------------
// Transform, fill rule, flatten options & subpath types
// ---------------------------------------------------------------------------

/// 2D affine transform matrix `[a, b, c, d, tx, ty]`:
/// `x' = a*x + c*y + tx`, `y' = b*x + d*y + ty`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvgTransform {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Default for SvgTransform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl SvgTransform {
    /// Identity transform.
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    /// Creates a pure translation transform.
    #[inline]
    pub const fn translate(tx: f32, ty: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty,
        }
    }

    /// Creates a non-uniform scale transform.
    #[inline]
    pub const fn scale(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Creates a uniform scale + translation transform (`p' = origin + p * scale`).
    #[inline]
    pub const fn from_origin_scale(origin: Vec2, scale: f32) -> Self {
        Self {
            a: scale,
            b: 0.0,
            c: 0.0,
            d: scale,
            tx: origin.x,
            ty: origin.y,
        }
    }

    /// Creates a clockwise rotation transform (in screen space, +Y down).
    #[inline]
    pub fn rotate_radians(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            tx: 0.0,
            ty: 0.0,
        }
    }

    /// Computes a uniform aspect-preserving transform fitting `src_bounds`
    /// centered inside `dst_rect`.
    pub fn fit_into_rect(src_bounds: Rect, dst_rect: Rect) -> Self {
        let sw = src_bounds.width();
        let sh = src_bounds.height();
        let dw = dst_rect.width();
        let dh = dst_rect.height();
        if sw <= 1e-6 || sh <= 1e-6 || dw <= 0.0 || dh <= 0.0 {
            return Self::translate(dst_rect.min.x, dst_rect.min.y);
        }
        let scale = (dw / sw).min(dh / sh);
        let src_center = src_bounds.center();
        let dst_center = dst_rect.center();
        Self {
            a: scale,
            b: 0.0,
            c: 0.0,
            d: scale,
            tx: dst_center.x - src_center.x * scale,
            ty: dst_center.y - src_center.y * scale,
        }
    }

    /// Returns `self ∘ other` (applies `other` first, then `self`).
    #[inline]
    pub fn then(self, other: Self) -> Self {
        Self {
            a: self.a * other.a + self.c * other.b,
            b: self.b * other.a + self.d * other.b,
            c: self.a * other.c + self.c * other.d,
            d: self.b * other.c + self.d * other.d,
            tx: self.a * other.tx + self.c * other.ty + self.tx,
            ty: self.b * other.tx + self.d * other.ty + self.ty,
        }
    }

    /// Applies this affine transform to a 2D point.
    #[inline]
    pub fn apply(self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.a * p.x + self.c * p.y + self.tx,
            self.b * p.x + self.d * p.y + self.ty,
        )
    }

    /// Returns the approximate maximum axis scale factor (for adjusting curve tolerance).
    #[inline]
    pub fn max_scale(self) -> f32 {
        let sx = (self.a * self.a + self.b * self.b).sqrt();
        let sy = (self.c * self.c + self.d * self.d).sqrt();
        sx.max(sy)
    }
}

/// SVG fill rule controlling how overlapping/nested subpaths determine interior.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SvgFillRule {
    /// Non-zero winding rule (`fill-rule="nonzero"`, SVG default).
    #[default]
    NonZero,
    /// Even-odd parity rule (`fill-rule="evenodd"`).
    EvenOdd,
}

/// Configuration options for flattening SVG curves into polylines.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvgFlattenOptions {
    /// Maximum allowed chord-to-curve deviation (in output space units).
    pub tolerance: f32,
    /// Safety cap on adaptive de Casteljau subdivision depth.
    pub max_depth: u8,
    /// Epsilon distance below which consecutive flattened points are merged.
    pub dedup_epsilon: f32,
    /// Optional 2D affine transform applied in path space prior to output.
    pub transform: SvgTransform,
}

impl Default for SvgFlattenOptions {
    #[inline]
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_FLATTEN_TOLERANCE,
            max_depth: DEFAULT_MAX_SUBDIVISION_DEPTH,
            dedup_epsilon: DEFAULT_DEDUP_EPSILON,
            transform: SvgTransform::IDENTITY,
        }
    }
}

/// A single flattened polyline subpath emitted by [`flatten_svg_commands`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SvgSubpath {
    pub points: Vec<Vec2>,
    pub closed: bool,
}

impl SvgSubpath {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Computes the signed shoelace area (positive for CW in screen space `+Y down`).
    pub fn signed_area(&self) -> f32 {
        signed_area(&self.points)
    }

    /// Computes the axis-aligned bounding box of this subpath's vertices.
    pub fn bounds(&self) -> Option<Rect> {
        let mut iter = self.points.iter().copied();
        let first = iter.next()?;
        let mut min = first;
        let mut max = first;
        for p in iter {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Rect::new(min, max))
    }
}

// ---------------------------------------------------------------------------
// Exact W3C SVG 1.1 Appendix F.6 elliptical arc conversion
// ---------------------------------------------------------------------------

/// Center parameterization of an elliptical SVG arc (in `f64` precision).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CenterArcParams {
    pub cx: f64,
    pub cy: f64,
    pub rx: f64,
    pub ry: f64,
    /// X-axis rotation in radians.
    pub phi: f64,
    /// Start angle in radians.
    pub theta1: f64,
    /// Sweep angle delta in radians (positive for clockwise in screen space).
    pub dtheta: f64,
}

impl CenterArcParams {
    /// Evaluates a point along the ellipse at parameter angle `theta` (radians).
    #[inline]
    pub fn sample_point(&self, theta: f64) -> Vec2 {
        let (sin_phi, cos_phi) = self.phi.sin_cos();
        let (sin_t, cos_t) = theta.sin_cos();
        let x = self.cx + self.rx * cos_t * cos_phi - self.ry * sin_t * sin_phi;
        let y = self.cy + self.rx * cos_t * sin_phi + self.ry * sin_t * cos_phi;
        Vec2::new(x as f32, y as f32)
    }

    /// Evaluates the derivative `dP/dtheta` of the ellipse at parameter angle `theta`.
    #[inline]
    fn sample_deriv(&self, theta: f64) -> (f64, f64) {
        let (sin_phi, cos_phi) = self.phi.sin_cos();
        let (sin_t, cos_t) = theta.sin_cos();
        let dx = -self.rx * sin_t * cos_phi - self.ry * cos_t * sin_phi;
        let dy = -self.rx * sin_t * sin_phi + self.ry * cos_t * cos_phi;
        (dx, dy)
    }
}

/// Converts an SVG endpoint-parameterized arc into its W3C SVG 1.1 Appendix F.6
/// center parameterization.
///
/// Returns `None` if the arc is degenerate (identical endpoints or zero radius)
/// and should be treated as either a no-op or a straight line to `end`.
pub fn arc_endpoint_to_center(
    start: Vec2,
    rx_in: f32,
    ry_in: f32,
    x_axis_rotation_deg: f32,
    large_arc: bool,
    sweep: bool,
    end: Vec2,
) -> Option<CenterArcParams> {
    let x1 = start.x as f64;
    let y1 = start.y as f64;
    let x2 = end.x as f64;
    let y2 = end.y as f64;

    if (x1 - x2).abs() <= 1e-9 && (y1 - y2).abs() <= 1e-9 {
        return None;
    }

    let mut rx = (rx_in as f64).abs();
    let mut ry = (ry_in as f64).abs();
    if rx <= 1e-9 || ry <= 1e-9 {
        return None;
    }

    let phi = (x_axis_rotation_deg as f64).to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    // F.6.5 Step 1: Compute (x1', y1') in rotated midpoint frame.
    let dx2 = (x1 - x2) * 0.5;
    let dy2 = (y1 - y2) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    // F.6.6 Step 3: Ensure radii are large enough to reach both endpoints.
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;
    let mut rx_sq = rx * rx;
    let mut ry_sq = ry * ry;
    let lambda = x1p_sq / rx_sq + y1p_sq / ry_sq;
    if lambda > 1.0 {
        let scale = lambda.sqrt();
        rx *= scale;
        ry *= scale;
        rx_sq = rx * rx;
        ry_sq = ry * ry;
    }

    // F.6.5 Step 2: Compute (cx', cy').
    let num = (rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq).max(0.0);
    let den = (rx_sq * y1p_sq + ry_sq * x1p_sq).max(1e-30);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    // F.6.5 Step 3: Transform (cx', cy') back to (cx, cy).
    let cx = cos_phi * cxp - sin_phi * cyp + (x1 + x2) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (y1 + y2) * 0.5;

    // F.6.5 Step 4: Compute theta1 and dtheta.
    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);

    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    Some(CenterArcParams {
        cx,
        cy,
        rx,
        ry,
        phi,
        theta1,
        dtheta,
    })
}

/// Signed angle from vector `u` to vector `v` in `[-PI, PI]`.
#[inline]
fn vec_angle(ux: f64, uy: f64, vx: f64, vy: f64) -> f64 {
    let cross = ux * vy - uy * vx;
    let dot = ux * vx + uy * vy;
    cross.atan2(dot)
}

/// A cubic Bézier segment `(p0, p1, p2, p3)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CubicBezier {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
    pub p3: Vec2,
}

impl CubicBezier {
    /// Evaluates the cubic Bézier at parameter `t ∈ [0, 1]`.
    #[inline]
    pub fn eval(self, t: f32) -> Vec2 {
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let w0 = mt2 * mt;
        let w1 = 3.0 * mt2 * t;
        let w2 = 3.0 * mt * t2;
        let w3 = t2 * t;
        self.p0 * w0 + self.p1 * w1 + self.p2 * w2 + self.p3 * w3
    }

    /// Splits this cubic Bézier in half at `t = 0.5` using de Casteljau's algorithm.
    #[inline]
    pub fn split_half(self) -> (Self, Self) {
        let p01 = (self.p0 + self.p1) * 0.5;
        let p12 = (self.p1 + self.p2) * 0.5;
        let p23 = (self.p2 + self.p3) * 0.5;
        let p012 = (p01 + p12) * 0.5;
        let p123 = (p12 + p23) * 0.5;
        let mid = (p012 + p123) * 0.5;
        (
            Self {
                p0: self.p0,
                p1: p01,
                p2: p012,
                p3: mid,
            },
            Self {
                p0: mid,
                p1: p123,
                p2: p23,
                p3: self.p3,
            },
        )
    }

    /// Elevates a quadratic Bézier `(p0, p1, p2)` exactly into a cubic Bézier.
    #[inline]
    pub fn from_quadratic(p0: Vec2, p1: Vec2, p2: Vec2) -> Self {
        const TWO_THIRDS: f32 = 2.0 / 3.0;
        Self {
            p0,
            p1: p0 + (p1 - p0) * TWO_THIRDS,
            p2: p2 + (p1 - p2) * TWO_THIRDS,
            p3: p2,
        }
    }
}

/// Converts an SVG elliptical arc into one or more [`CubicBezier`] segments
/// each spanning at most `π / 2` radians.
///
/// Uses the exact midpoint tangent scale `k = (4/3) * tan(Δθ / 4)`, keeping
/// radial error under `0.03%` for quarter-circle spans.
#[allow(clippy::too_many_arguments)]
pub fn arc_to_cubics(
    start: Vec2,
    rx: f32,
    ry: f32,
    x_axis_rotation_deg: f32,
    large_arc: bool,
    sweep: bool,
    end: Vec2,
) -> Vec<CubicBezier> {
    let Some(center) = arc_endpoint_to_center(
        start,
        rx,
        ry,
        x_axis_rotation_deg,
        large_arc,
        sweep,
        end,
    ) else {
        return Vec::new();
    };

    let seg_count = ((center.dtheta.abs() / FRAC_PI_2).ceil() as usize).max(1);
    let step = center.dtheta / seg_count as f64;
    let k = (4.0 / 3.0) * (step * 0.25).tan();

    let (sin_phi, cos_phi) = center.phi.sin_cos();
    let mut out = Vec::with_capacity(seg_count);
    let mut prev_pt = start;

    for i in 0..seg_count {
        let a1 = center.theta1 + step * i as f64;
        let a2 = if i + 1 == seg_count {
            center.theta1 + center.dtheta
        } else {
            center.theta1 + step * (i + 1) as f64
        };

        let (s1, c1) = a1.sin_cos();
        let (s2, c2) = a2.sin_cos();

        let p0x = center.cx + center.rx * c1 * cos_phi - center.ry * s1 * sin_phi;
        let p0y = center.cy + center.rx * c1 * sin_phi + center.ry * s1 * cos_phi;
        let (d1x, d1y) = center.sample_deriv(a1);

        let p3x = center.cx + center.rx * c2 * cos_phi - center.ry * s2 * sin_phi;
        let p3y = center.cy + center.rx * c2 * sin_phi + center.ry * s2 * cos_phi;
        let (d2x, d2y) = center.sample_deriv(a2);

        let p1 = Vec2::new((p0x + k * d1x) as f32, (p0y + k * d1y) as f32);
        let p2 = Vec2::new((p3x - k * d2x) as f32, (p3y - k * d2y) as f32);
        let p3 = if i + 1 == seg_count {
            end
        } else {
            Vec2::new(p3x as f32, p3y as f32)
        };

        out.push(CubicBezier {
            p0: prev_pt,
            p1,
            p2,
            p3,
        });
        prev_pt = p3;
    }

    out
}

/// Returns the squared flatness error of a cubic Bézier relative to chord `p0 → p3`.
#[inline]
fn cubic_flatness_sq(c: CubicBezier) -> f32 {
    let chord = c.p3 - c.p0;
    let chord_len_sq = chord.length_sqr();
    if chord_len_sq <= 1e-12 {
        return (c.p1 - c.p0).length_sqr().max((c.p2 - c.p0).length_sqr());
    }
    let d1 = {
        let v = c.p1 - c.p0;
        let cross = v.x * chord.y - v.y * chord.x;
        (cross * cross) / chord_len_sq
    };
    let d2 = {
        let v = c.p2 - c.p0;
        let cross = v.x * chord.y - v.y * chord.x;
        (cross * cross) / chord_len_sq
    };
    // Also guard against control points overshooting beyond endpoints along the chord.
    let ux = (c.p1 - c.p0).dot(chord);
    let vx = (c.p2 - c.p0).dot(chord);
    let over1 = if ux < 0.0 {
        (c.p1 - c.p0).length_sqr()
    } else if ux > chord_len_sq {
        (c.p1 - c.p3).length_sqr()
    } else {
        0.0
    };
    let over2 = if vx < 0.0 {
        (c.p2 - c.p0).length_sqr()
    } else if vx > chord_len_sq {
        (c.p2 - c.p3).length_sqr()
    } else {
        0.0
    };
    d1.max(d2).max(over1).max(over2)
}

fn flatten_cubic_recursive(
    c: CubicBezier,
    tol_sq: f32,
    depth: u8,
    dedup_sq: f32,
    out: &mut Vec<Vec2>,
) {
    if depth == 0 || cubic_flatness_sq(c) <= tol_sq {
        push_dedup(out, c.p3, dedup_sq);
        return;
    }
    let (left, right) = c.split_half();
    flatten_cubic_recursive(left, tol_sq, depth - 1, dedup_sq, out);
    flatten_cubic_recursive(right, tol_sq, depth - 1, dedup_sq, out);
}

#[inline]
fn push_dedup(out: &mut Vec<Vec2>, p: Vec2, dedup_sq: f32) {
    if let Some(&last) = out.last()
        && (p - last).length_sqr() <= dedup_sq
    {
        return;
    }
    out.push(p);
}

// ---------------------------------------------------------------------------
// Flattening & bounds calculation
// ---------------------------------------------------------------------------

/// Flattens a slice of [`SvgCmd`] into polyline subpaths using default options
/// with the given chord flatness `tolerance`.
pub fn flatten_svg_commands(cmds: &[SvgCmd], tolerance: f32) -> Vec<SvgSubpath> {
    let opts = SvgFlattenOptions {
        tolerance: tolerance.max(1e-4),
        ..SvgFlattenOptions::default()
    };
    flatten_svg_commands_ex(cmds, opts)
}

/// Flattens a slice of [`SvgCmd`] into polyline subpaths using explicit
/// [`SvgFlattenOptions`] (including affine transform, max depth, and dedup epsilon).
pub fn flatten_svg_commands_ex(cmds: &[SvgCmd], options: SvgFlattenOptions) -> Vec<SvgSubpath> {
    let tol = options.tolerance.max(1e-4);
    let max_scale = options.transform.max_scale().max(1e-6);
    // Convert output-space tolerance into path-space tolerance so curves stay
    // crisp even when rendered at large scales.
    let path_tol = (tol / max_scale).max(1e-5);
    let tol_sq = path_tol * path_tol;
    let dedup_sq = (options.dedup_epsilon / max_scale).powi(2);

    let mut subpaths: Vec<SvgSubpath> = Vec::new();
    let mut current: Option<SvgSubpath> = None;
    let mut cur = Vec2::ZERO;
    let mut subpath_start = Vec2::ZERO;
    let mut last_cubic_ctrl: Option<Vec2> = None;
    let mut last_quad_ctrl: Option<Vec2> = None;

    let flush_current = |subpaths: &mut Vec<SvgSubpath>, current: &mut Option<SvgSubpath>| {
        if let Some(mut sp) = current.take() {
            if sp.closed && sp.points.len() >= 2 {
                let first = sp.points[0];
                let last = *sp.points.last().unwrap();
                if (first - last).length_sqr() <= dedup_sq {
                    sp.points.pop();
                }
            }
            if !sp.points.is_empty() {
                subpaths.push(sp);
            }
        }
    };

    fn ensure_subpath(current: &mut Option<SvgSubpath>, start: Vec2) -> &mut SvgSubpath {
        current.get_or_insert_with(|| SvgSubpath {
            points: vec![start],
            closed: false,
        })
    }

    for &cmd in cmds {
        match cmd {
            SvgCmd::MoveTo { rel, x, y } => {
                flush_current(&mut subpaths, &mut current);
                let p = if rel {
                    Vec2::new(cur.x + x, cur.y + y)
                } else {
                    Vec2::new(x, y)
                };
                cur = p;
                subpath_start = p;
                current = Some(SvgSubpath {
                    points: vec![p],
                    closed: false,
                });
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::LineTo { rel, x, y } => {
                let p = if rel {
                    Vec2::new(cur.x + x, cur.y + y)
                } else {
                    Vec2::new(x, y)
                };
                let sp = ensure_subpath(&mut current, cur);
                push_dedup(&mut sp.points, p, dedup_sq);
                cur = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::HLineTo { rel, x } => {
                let p = Vec2::new(if rel { cur.x + x } else { x }, cur.y);
                let sp = ensure_subpath(&mut current, cur);
                push_dedup(&mut sp.points, p, dedup_sq);
                cur = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::VLineTo { rel, y } => {
                let p = Vec2::new(cur.x, if rel { cur.y + y } else { y });
                let sp = ensure_subpath(&mut current, cur);
                push_dedup(&mut sp.points, p, dedup_sq);
                cur = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::CubicTo {
                rel,
                x1,
                y1,
                x2,
                y2,
                x,
                y,
            } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let p1 = off + Vec2::new(x1, y1);
                let p2 = off + Vec2::new(x2, y2);
                let p3 = off + Vec2::new(x, y);
                let sp = ensure_subpath(&mut current, cur);
                flatten_cubic_recursive(
                    CubicBezier {
                        p0: cur,
                        p1,
                        p2,
                        p3,
                    },
                    tol_sq,
                    options.max_depth,
                    dedup_sq,
                    &mut sp.points,
                );
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            SvgCmd::SmoothCubicTo {
                rel,
                x2,
                y2,
                x,
                y,
            } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let p1 = last_cubic_ctrl.map_or(cur, |prev| cur * 2.0 - prev);
                let p2 = off + Vec2::new(x2, y2);
                let p3 = off + Vec2::new(x, y);
                let sp = ensure_subpath(&mut current, cur);
                flatten_cubic_recursive(
                    CubicBezier {
                        p0: cur,
                        p1,
                        p2,
                        p3,
                    },
                    tol_sq,
                    options.max_depth,
                    dedup_sq,
                    &mut sp.points,
                );
                cur = p3;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            SvgCmd::QuadTo { rel, x1, y1, x, y } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let q1 = off + Vec2::new(x1, y1);
                let q2 = off + Vec2::new(x, y);
                let cubic = CubicBezier::from_quadratic(cur, q1, q2);
                let sp = ensure_subpath(&mut current, cur);
                flatten_cubic_recursive(
                    cubic,
                    tol_sq,
                    options.max_depth,
                    dedup_sq,
                    &mut sp.points,
                );
                cur = q2;
                last_quad_ctrl = Some(q1);
                last_cubic_ctrl = None;
            }
            SvgCmd::SmoothQuadTo { rel, x, y } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let q1 = last_quad_ctrl.map_or(cur, |prev| cur * 2.0 - prev);
                let q2 = off + Vec2::new(x, y);
                let cubic = CubicBezier::from_quadratic(cur, q1, q2);
                let sp = ensure_subpath(&mut current, cur);
                flatten_cubic_recursive(
                    cubic,
                    tol_sq,
                    options.max_depth,
                    dedup_sq,
                    &mut sp.points,
                );
                cur = q2;
                last_quad_ctrl = Some(q1);
                last_cubic_ctrl = None;
            }
            SvgCmd::ArcTo {
                rel,
                rx,
                ry,
                x_axis_rotation,
                large_arc,
                sweep,
                x,
                y,
            } => {
                let end = if rel {
                    Vec2::new(cur.x + x, cur.y + y)
                } else {
                    Vec2::new(x, y)
                };
                let sp = ensure_subpath(&mut current, cur);
                if (end - cur).length_sqr() > dedup_sq {
                    let cubics =
                        arc_to_cubics(cur, rx, ry, x_axis_rotation, large_arc, sweep, end);
                    if cubics.is_empty() {
                        push_dedup(&mut sp.points, end, dedup_sq);
                    } else {
                        for cubic in cubics {
                            flatten_cubic_recursive(
                                cubic,
                                tol_sq,
                                options.max_depth,
                                dedup_sq,
                                &mut sp.points,
                            );
                        }
                    }
                }
                cur = end;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::ClosePath => {
                if let Some(sp) = current.as_mut() {
                    sp.closed = true;
                }
                flush_current(&mut subpaths, &mut current);
                cur = subpath_start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
        }
    }

    flush_current(&mut subpaths, &mut current);

    if options.transform != SvgTransform::IDENTITY {
        for sp in &mut subpaths {
            for p in &mut sp.points {
                *p = options.transform.apply(*p);
            }
        }
    }

    subpaths
}

/// Computes the combined axis-aligned bounding box of flattened subpaths.
pub fn svg_subpaths_bounds(subpaths: &[SvgSubpath]) -> Option<Rect> {
    let mut result: Option<Rect> = None;
    for sp in subpaths {
        if let Some(b) = sp.bounds() {
            result = Some(match result {
                Some(r) => Rect::new(r.min.min(b.min), r.max.max(b.max)),
                None => b,
            });
        }
    }
    result
}

/// Computes the tight axis-aligned bounding box of an SVG command list by
/// flattening curves at a fine default tolerance.
pub fn svg_bounds(cmds: &[SvgCmd]) -> Option<Rect> {
    if cmds.is_empty() {
        return None;
    }
    let subpaths = flatten_svg_commands(cmds, DEFAULT_FLATTEN_TOLERANCE * 0.5);
    svg_subpaths_bounds(&subpaths)
}

/// Computes a conservative control-hull bounding box directly from command
/// endpoints and Bézier control points (arcs contribute their converted cubic
/// control hulls).
pub fn svg_control_bounds(cmds: &[SvgCmd]) -> Option<Rect> {
    if cmds.is_empty() {
        return None;
    }
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut include = |p: Vec2| {
        if p.x.is_finite() && p.y.is_finite() {
            min = min.min(p);
            max = max.max(p);
        }
    };

    let mut cur = Vec2::ZERO;
    let mut start = Vec2::ZERO;
    let mut last_cubic_ctrl: Option<Vec2> = None;
    let mut last_quad_ctrl: Option<Vec2> = None;
    let mut any = false;

    for &cmd in cmds {
        match cmd {
            SvgCmd::MoveTo { rel, x, y } => {
                cur = if rel {
                    cur + Vec2::new(x, y)
                } else {
                    Vec2::new(x, y)
                };
                start = cur;
                include(cur);
                any = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::LineTo { rel, x, y } => {
                include(cur);
                cur = if rel {
                    cur + Vec2::new(x, y)
                } else {
                    Vec2::new(x, y)
                };
                include(cur);
                any = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::HLineTo { rel, x } => {
                include(cur);
                cur.x = if rel { cur.x + x } else { x };
                include(cur);
                any = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::VLineTo { rel, y } => {
                include(cur);
                cur.y = if rel { cur.y + y } else { y };
                include(cur);
                any = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::CubicTo {
                rel,
                x1,
                y1,
                x2,
                y2,
                x,
                y,
            } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let p1 = off + Vec2::new(x1, y1);
                let p2 = off + Vec2::new(x2, y2);
                let p3 = off + Vec2::new(x, y);
                include(cur);
                include(p1);
                include(p2);
                include(p3);
                cur = p3;
                any = true;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            SvgCmd::SmoothCubicTo {
                rel,
                x2,
                y2,
                x,
                y,
            } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let p1 = last_cubic_ctrl.map_or(cur, |prev| cur * 2.0 - prev);
                let p2 = off + Vec2::new(x2, y2);
                let p3 = off + Vec2::new(x, y);
                include(cur);
                include(p1);
                include(p2);
                include(p3);
                cur = p3;
                any = true;
                last_cubic_ctrl = Some(p2);
                last_quad_ctrl = None;
            }
            SvgCmd::QuadTo { rel, x1, y1, x, y } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let q1 = off + Vec2::new(x1, y1);
                let q2 = off + Vec2::new(x, y);
                include(cur);
                include(q1);
                include(q2);
                cur = q2;
                any = true;
                last_quad_ctrl = Some(q1);
                last_cubic_ctrl = None;
            }
            SvgCmd::SmoothQuadTo { rel, x, y } => {
                let off = if rel { cur } else { Vec2::ZERO };
                let q1 = last_quad_ctrl.map_or(cur, |prev| cur * 2.0 - prev);
                let q2 = off + Vec2::new(x, y);
                include(cur);
                include(q1);
                include(q2);
                cur = q2;
                any = true;
                last_quad_ctrl = Some(q1);
                last_cubic_ctrl = None;
            }
            SvgCmd::ArcTo {
                rel,
                rx,
                ry,
                x_axis_rotation,
                large_arc,
                sweep,
                x,
                y,
            } => {
                let end = if rel {
                    cur + Vec2::new(x, y)
                } else {
                    Vec2::new(x, y)
                };
                include(cur);
                for c in arc_to_cubics(cur, rx, ry, x_axis_rotation, large_arc, sweep, end) {
                    include(c.p0);
                    include(c.p1);
                    include(c.p2);
                    include(c.p3);
                }
                include(end);
                cur = end;
                any = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            SvgCmd::ClosePath => {
                cur = start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
        }
    }

    if any { Some(Rect::new(min, max)) } else { None }
}

// ---------------------------------------------------------------------------
// Self-contained concave + hole-bridging ear-clipping triangulator
// ---------------------------------------------------------------------------

#[inline]
fn cross2d(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// Signed shoelace area (positive for clockwise winding in screen space `+Y down`).
fn signed_area(pts: &[Vec2]) -> f32 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        sum += (p.x as f64) * (q.y as f64) - (q.x as f64) * (p.y as f64);
    }
    (sum * 0.5) as f32
}

/// Returns `true` if `p` lies strictly inside or on the boundary of triangle `(a, b, c)`
/// assuming clockwise orientation in screen space (`cross2d >= 0`).
#[inline]
fn point_in_triangle_cw(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    const EPS: f32 = -1e-5;
    cross2d(a, b, p) >= EPS && cross2d(b, c, p) >= EPS && cross2d(c, a, p) >= EPS
}

/// Computes the winding number of point `p` with respect to closed polygon `poly`.
fn winding_number(p: Vec2, poly: &[Vec2]) -> i32 {
    let n = poly.len();
    if n < 3 {
        return 0;
    }
    let mut wn = 0_i32;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if a.y <= p.y {
            if b.y > p.y && cross2d(a, b, p) > 0.0 {
                wn += 1;
            }
        } else if b.y <= p.y && cross2d(a, b, p) < 0.0 {
            wn -= 1;
        }
    }
    wn
}

/// Removes adjacent duplicate or nearly identical vertices from a closed ring.
fn clean_ring(mut pts: Vec<Vec2>) -> Vec<Vec2> {
    pts.dedup_by(|a, b| (*a - *b).length_sqr() <= 1e-10);
    while pts.len() >= 2 && (pts[0] - *pts.last().unwrap()).length_sqr() <= 1e-10 {
        pts.pop();
    }
    pts
}

/// Bridges a CCW hole polygon into a CW outer polygon using David Eberly's
/// rightmost-vertex horizontal ray visibility method.
fn bridge_hole(outer: &[Vec2], hole: &[Vec2]) -> Vec<Vec2> {
    if hole.is_empty() || outer.is_empty() {
        return outer.to_vec();
    }

    // Step 1: Find rightmost vertex `M` of the hole (tie-break by min y).
    let mut m_idx = 0;
    for (i, &p) in hole.iter().enumerate().skip(1) {
        if p.x > hole[m_idx].x || (p.x == hole[m_idx].x && p.y < hole[m_idx].y) {
            m_idx = i;
        }
    }
    let m = hole[m_idx];

    // Step 2: Shoot horizontal ray (+X) from `M` to find closest intersection with `outer`.
    let n = outer.len();
    let mut best_x = f32::INFINITY;
    let mut best_edge_end = 0;
    let mut hit_vertex: Option<usize> = None;

    for i in 0..n {
        let j = (i + 1) % n;
        let a = outer[i];
        let b = outer[j];
        if (a.y <= m.y && b.y > m.y) || (b.y <= m.y && a.y > m.y) {
            let t = (m.y - a.y) / (b.y - a.y);
            let ix = a.x + t * (b.x - a.x);
            if ix >= m.x - 1e-5 && ix < best_x {
                best_x = ix;
                best_edge_end = if a.x > b.x { i } else { j };
                hit_vertex = if (ix - a.x).abs() <= 1e-5 && (m.y - a.y).abs() <= 1e-5 {
                    Some(i)
                } else if (ix - b.x).abs() <= 1e-5 && (m.y - b.y).abs() <= 1e-5 {
                    Some(j)
                } else {
                    None
                };
            }
        }
    }

    let bridge_idx = if let Some(vi) = hit_vertex {
        vi
    } else if best_x.is_finite() {
        let p_pos = outer[best_edge_end];
        let i_pt = Vec2::new(best_x, m.y);
        // Check if any reflex vertex of `outer` lies inside triangle (M, I, P).
        let mut chosen = best_edge_end;
        let mut best_tan = f32::INFINITY;
        let area_sign = cross2d(m, i_pt, p_pos);
        for (idx, &v) in outer.iter().enumerate() {
            if idx == best_edge_end || v.x < m.x {
                continue;
            }
            let prev = outer[(idx + n - 1) % n];
            let next = outer[(idx + 1) % n];
            // Only reflex vertices can block visibility (in CW screen space, cross < 0).
            if cross2d(prev, v, next) >= 0.0 {
                continue;
            }
            let inside = if area_sign >= 0.0 {
                point_in_triangle_cw(v, m, i_pt, p_pos)
            } else {
                point_in_triangle_cw(v, m, p_pos, i_pt)
            };
            if inside {
                let dx = (v.x - m.x).max(1e-6);
                let tan = (v.y - m.y).abs() / dx;
                if tan < best_tan
                    || ((tan - best_tan).abs() <= 1e-6
                        && (v - m).length_sqr() < (outer[chosen] - m).length_sqr())
                {
                    best_tan = tan;
                    chosen = idx;
                }
            }
        }
        chosen
    } else {
        // Fallback: closest vertex on outer ring.
        let mut closest = 0;
        let mut best_d2 = f32::INFINITY;
        for (i, &v) in outer.iter().enumerate() {
            let d2 = (v - m).length_sqr();
            if d2 < best_d2 {
                best_d2 = d2;
                closest = i;
            }
        }
        closest
    };

    // Step 3: Stitch outer[0..=bridge_idx] + hole[m_idx..] + hole[..=m_idx] + outer[bridge_idx..].
    let mut merged = Vec::with_capacity(n + hole.len() + 2);
    merged.extend_from_slice(&outer[..=bridge_idx]);
    for k in 0..=hole.len() {
        merged.push(hole[(m_idx + k) % hole.len()]);
    }
    merged.extend_from_slice(&outer[bridge_idx..]);
    merged
}

/// Triangulates a simple CW polygon using ear clipping, appending triangle index
/// triples into `out_indices` referencing `verts`.
fn ear_clip_cw(verts: &[Vec2], out_indices: &mut Vec<u32>) {
    let n = verts.len();
    if n < 3 {
        return;
    }
    let mut indices: Vec<u32> = (0..n as u32).collect();
    let mut guard = n * n + 16;

    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let len = indices.len();
        let mut clipped = false;

        for i in 0..len {
            let prev = indices[(i + len - 1) % len];
            let curr = indices[i];
            let next = indices[(i + 1) % len];
            let a = verts[prev as usize];
            let b = verts[curr as usize];
            let c = verts[next as usize];

            // Must be strictly convex in CW screen space (+Y down => cross > 0).
            if cross2d(a, b, c) <= 1e-6 {
                continue;
            }

            let mut contains_other = false;
            for (k, &idx) in indices.iter().enumerate() {
                if k == (i + len - 1) % len || k == i || k == (i + 1) % len {
                    continue;
                }
                let p = verts[idx as usize];
                // Ignore coincident bridge seam vertices.
                if (p - a).length_sqr() <= 1e-10
                    || (p - b).length_sqr() <= 1e-10
                    || (p - c).length_sqr() <= 1e-10
                {
                    continue;
                }
                if point_in_triangle_cw(p, a, b, c) {
                    contains_other = true;
                    break;
                }
            }

            if !contains_other {
                out_indices.push(prev);
                out_indices.push(curr);
                out_indices.push(next);
                indices.remove(i);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Relax collinear tolerance once to resolve bridge-adjacent flat ears.
            let mut removed_collinear = false;
            for i in 0..indices.len() {
                let len = indices.len();
                let prev = indices[(i + len - 1) % len];
                let curr = indices[i];
                let next = indices[(i + 1) % len];
                let a = verts[prev as usize];
                let b = verts[curr as usize];
                let c = verts[next as usize];
                if cross2d(a, b, c).abs() <= 1e-4 {
                    indices.remove(i);
                    removed_collinear = true;
                    break;
                }
            }
            if !removed_collinear {
                // Degenerate or self-intersecting fallback: stop cleanly.
                break;
            }
        }
    }

    if indices.len() == 3 {
        let a = verts[indices[0] as usize];
        let b = verts[indices[1] as usize];
        let c = verts[indices[2] as usize];
        if cross2d(a, b, c) >= 0.0 {
            out_indices.push(indices[0]);
            out_indices.push(indices[1]);
            out_indices.push(indices[2]);
        } else {
            out_indices.push(indices[0]);
            out_indices.push(indices[2]);
            out_indices.push(indices[1]);
        }
    }
}

/// Triangulates a set of closed SVG subpaths respecting `fill_rule`, returning
/// `(vertices, triangle_indices)` with clockwise winding in screen space.
fn triangulate_subpaths(subpaths: &[SvgSubpath], fill_rule: SvgFillRule) -> (Vec<Vec2>, Vec<u32>) {
    // Collect valid rings with non-zero area.
    let mut rings: Vec<(Vec<Vec2>, f32)> = Vec::new();
    for sp in subpaths {
        if sp.points.len() < 3 {
            continue;
        }
        let cleaned = clean_ring(sp.points.clone());
        if cleaned.len() < 3 {
            continue;
        }
        let area = signed_area(&cleaned);
        if area.abs() > 1e-5 {
            rings.push((cleaned, area));
        }
    }
    if rings.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Fast path: single simple polygon.
    if rings.len() == 1 {
        let (mut pts, area) = rings.pop().unwrap();
        if area < 0.0 {
            pts.reverse();
        }
        let mut idx = Vec::new();
        ear_clip_cw(&pts, &mut idx);
        return (pts, idx);
    }

    // Determine parent container for each ring using point-in-polygon winding.
    // Sort largest absolute area first so parents always precede children.
    rings.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let count = rings.len();
    let mut parent: Vec<Option<usize>> = vec![None; count];
    let mut depth: Vec<usize> = vec![0; count];

    for i in 1..count {
        let probe = rings[i].0[0];
        let mut found_parent = None;
        for j in (0..i).rev() {
            if winding_number(probe, &rings[j].0) != 0 {
                found_parent = Some(j);
                break;
            }
        }
        parent[i] = found_parent;
        depth[i] = found_parent.map_or(0, |p| depth[p] + 1);
    }

    // Classify each ring as solid outer boundary or hole.
    let mut is_hole = vec![false; count];
    match fill_rule {
        SvgFillRule::EvenOdd => {
            for i in 0..count {
                is_hole[i] = (depth[i] % 2) == 1;
            }
        }
        SvgFillRule::NonZero => {
            // Compute cumulative signed winding contribution at each ring's interior.
            for i in 0..count {
                let mut total_wn = if rings[i].1 > 0.0 { 1 } else { -1 };
                let mut p = parent[i];
                while let Some(pi) = p {
                    total_wn += if rings[pi].1 > 0.0 { 1 } else { -1 };
                    p = parent[pi];
                }
                if let Some(pi) = parent[i] {
                    // A nested ring cuts a hole if parent is filled and net winding cancels to 0.
                    is_hole[i] = !is_hole[pi] && total_wn == 0;
                } else {
                    is_hole[i] = false;
                }
            }
        }
    }

    let mut out_verts = Vec::new();
    let mut out_indices = Vec::new();

    for i in 0..count {
        if is_hole[i] {
            continue;
        }
        // Normalize outer ring to CW.
        let mut outer = rings[i].0.clone();
        if rings[i].1 < 0.0 {
            outer.reverse();
        }

        // Gather direct child holes, sorted by max x descending for robust bridging.
        let mut child_holes: Vec<usize> = (0..count)
            .filter(|&j| is_hole[j] && parent[j] == Some(i))
            .collect();
        child_holes.sort_by(|&a, &b| {
            let max_a = rings[a]
                .0
                .iter()
                .map(|p| p.x)
                .fold(f32::NEG_INFINITY, f32::max);
            let max_b = rings[b]
                .0
                .iter()
                .map(|p| p.x)
                .fold(f32::NEG_INFINITY, f32::max);
            max_b.total_cmp(&max_a)
        });

        for h_idx in child_holes {
            // Normalize hole ring to CCW so Eberly's bridge preserves outer CW winding.
            let mut hole = rings[h_idx].0.clone();
            if rings[h_idx].1 > 0.0 {
                hole.reverse();
            }
            outer = bridge_hole(&outer, &hole);
        }

        let base_vtx = out_verts.len() as u32;
        let mut local_idx = Vec::new();
        ear_clip_cw(&outer, &mut local_idx);
        out_verts.extend_from_slice(&outer);
        for idx in local_idx {
            out_indices.push(base_vtx + idx);
        }
    }

    (out_verts, out_indices)
}

// ---------------------------------------------------------------------------
// DrawList emitters
// ---------------------------------------------------------------------------

/// Parses `d` and strokes every subpath onto `draw_list` at `origin` with
/// uniform `scale`, color `col`, and line `thickness`.
pub fn draw_svg_path_stroke(
    draw_list: &mut DrawList,
    d: &str,
    origin: Vec2,
    scale: f32,
    col: u32,
    thickness: f32,
) -> Result<(), SvgParseError> {
    let cmds = parse_svg_path(d)?;
    let opts = SvgFlattenOptions {
        transform: SvgTransform::from_origin_scale(origin, scale),
        ..SvgFlattenOptions::default()
    };
    draw_svg_commands_stroke_ex(draw_list, &cmds, opts, col, thickness);
    Ok(())
}

/// Parses `d` and strokes every subpath using explicit [`SvgFlattenOptions`].
pub fn draw_svg_path_stroke_ex(
    draw_list: &mut DrawList,
    d: &str,
    options: SvgFlattenOptions,
    col: u32,
    thickness: f32,
) -> Result<(), SvgParseError> {
    let cmds = parse_svg_path(d)?;
    draw_svg_commands_stroke_ex(draw_list, &cmds, options, col, thickness);
    Ok(())
}

/// Strokes pre-parsed SVG commands onto `draw_list`.
pub fn draw_svg_commands_stroke(
    draw_list: &mut DrawList,
    cmds: &[SvgCmd],
    origin: Vec2,
    scale: f32,
    col: u32,
    thickness: f32,
) {
    let opts = SvgFlattenOptions {
        transform: SvgTransform::from_origin_scale(origin, scale),
        ..SvgFlattenOptions::default()
    };
    draw_svg_commands_stroke_ex(draw_list, cmds, opts, col, thickness);
}

/// Strokes pre-parsed SVG commands onto `draw_list` with explicit [`SvgFlattenOptions`].
pub fn draw_svg_commands_stroke_ex(
    draw_list: &mut DrawList,
    cmds: &[SvgCmd],
    options: SvgFlattenOptions,
    col: u32,
    thickness: f32,
) {
    if cmds.is_empty() || (col & IM_COL32_A_MASK) == 0 || thickness <= 0.0 {
        return;
    }
    let subpaths = flatten_svg_commands_ex(cmds, options);
    for sp in &subpaths {
        if sp.points.len() >= 2 {
            let flags = if sp.closed {
                DrawFlags::CLOSED
            } else {
                DrawFlags::NONE
            };
            draw_list.add_polyline(&sp.points, col, flags, thickness);
        }
    }
}

/// Parses `d` and fills all subpaths (supporting concave polygons and holes)
/// onto `draw_list` using the default non-zero fill rule.
pub fn draw_svg_path_fill(
    draw_list: &mut DrawList,
    d: &str,
    origin: Vec2,
    scale: f32,
    col: u32,
) -> Result<(), SvgParseError> {
    let cmds = parse_svg_path(d)?;
    let opts = SvgFlattenOptions {
        transform: SvgTransform::from_origin_scale(origin, scale),
        ..SvgFlattenOptions::default()
    };
    draw_svg_commands_fill_ex(draw_list, &cmds, opts, SvgFillRule::NonZero, col);
    Ok(())
}

/// Parses `d` and fills all subpaths using explicit [`SvgFlattenOptions`] and [`SvgFillRule`].
pub fn draw_svg_path_fill_ex(
    draw_list: &mut DrawList,
    d: &str,
    options: SvgFlattenOptions,
    fill_rule: SvgFillRule,
    col: u32,
) -> Result<(), SvgParseError> {
    let cmds = parse_svg_path(d)?;
    draw_svg_commands_fill_ex(draw_list, &cmds, options, fill_rule, col);
    Ok(())
}

/// Fills pre-parsed SVG commands onto `draw_list` using the default non-zero fill rule.
pub fn draw_svg_commands_fill(
    draw_list: &mut DrawList,
    cmds: &[SvgCmd],
    origin: Vec2,
    scale: f32,
    col: u32,
) {
    let opts = SvgFlattenOptions {
        transform: SvgTransform::from_origin_scale(origin, scale),
        ..SvgFlattenOptions::default()
    };
    draw_svg_commands_fill_ex(draw_list, cmds, opts, SvgFillRule::NonZero, col);
}

/// Fills pre-parsed SVG commands onto `draw_list` as a single seamless indexed
/// triangle mesh (zero internal AA fringe seams) respecting `fill_rule`.
pub fn draw_svg_commands_fill_ex(
    draw_list: &mut DrawList,
    cmds: &[SvgCmd],
    options: SvgFlattenOptions,
    fill_rule: SvgFillRule,
    col: u32,
) {
    if cmds.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    let subpaths = flatten_svg_commands_ex(cmds, options);
    let (verts, indices) = triangulate_subpaths(&subpaths, fill_rule);
    if verts.is_empty() || indices.is_empty() {
        return;
    }

    let uv = draw_list.tex_uv_white_pixel;
    let pre_vtx_len = draw_list.vtx_buffer.len() as u32;
    draw_list.prim_reserve(indices.len(), verts.len());
    let vtx_offset = draw_list.cmd_buffer.last().map_or(0, |c| c.vtx_offset);
    let base_idx = pre_vtx_len - vtx_offset;

    for &idx in &indices {
        draw_list.prim_write_idx(base_idx + idx);
    }
    for &pos in &verts {
        draw_list.prim_write_vtx(pos, uv, col);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IM_COL32_WHITE;
    use core::f64::consts::PI;

    fn assert_approx(actual: f32, expected: f32, tol: f32, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    fn assert_vec2_approx(actual: Vec2, expected: Vec2, tol: f32, label: &str) {
        assert_approx(actual.x, expected.x, tol, &format!("{label}.x"));
        assert_approx(actual.y, expected.y, tol, &format!("{label}.y"));
    }

    fn assert_draw_list_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                let abs_idx = (cmd.vtx_offset + idx) as usize;
                assert!(
                    abs_idx < list.vtx_buffer.len(),
                    "vertex index {abs_idx} >= len {}",
                    list.vtx_buffer.len()
                );
                let v = list.vtx_buffer[abs_idx];
                assert!(
                    v.pos[0].is_finite() && v.pos[1].is_finite(),
                    "non-finite vertex pos: {:?}",
                    v.pos
                );
            }
        }
    }

    fn mesh_total_area(verts: &[Vec2], indices: &[u32]) -> f32 {
        assert_eq!(indices.len() % 3, 0);
        let mut area = 0.0_f32;
        for tri in indices.chunks_exact(3) {
            let a = verts[tri[0] as usize];
            let b = verts[tri[1] as usize];
            let c = verts[tri[2] as usize];
            area += cross2d(a, b, c) * 0.5;
        }
        area
    }

    // -----------------------------------------------------------------------
    // Parser tests
    // -----------------------------------------------------------------------

    #[test]
    fn parse_empty_and_whitespace() {
        assert_eq!(parse_svg_path("").unwrap(), vec![]);
        assert_eq!(parse_svg_path("   \t\r\n\x0C  ").unwrap(), vec![]);
    }

    #[test]
    fn parse_all_commands_absolute_and_relative() {
        let path = "\
            M 1 2 L 3 4 H 5 V 6 C 7 8 9 10 11 12 S 13 14 15 16 \
            Q 17 18 19 20 T 21 22 A 5 10 45 1 0 25 26 Z \
            m 1 2 l 3 4 h 5 v 6 c 7 8 9 10 11 12 s 13 14 15 16 \
            q 17 18 19 20 t 21 22 a 5 10 45 0 1 25 26 z";
        let cmds = parse_svg_path(path).unwrap();
        assert_eq!(cmds.len(), 20);
        assert_eq!(
            cmds[0],
            SvgCmd::MoveTo {
                rel: false,
                x: 1.0,
                y: 2.0
            }
        );
        assert_eq!(
            cmds[1],
            SvgCmd::LineTo {
                rel: false,
                x: 3.0,
                y: 4.0
            }
        );
        assert_eq!(cmds[2], SvgCmd::HLineTo { rel: false, x: 5.0 });
        assert_eq!(cmds[3], SvgCmd::VLineTo { rel: false, y: 6.0 });
        assert_eq!(
            cmds[4],
            SvgCmd::CubicTo {
                rel: false,
                x1: 7.0,
                y1: 8.0,
                x2: 9.0,
                y2: 10.0,
                x: 11.0,
                y: 12.0,
            }
        );
        assert_eq!(
            cmds[5],
            SvgCmd::SmoothCubicTo {
                rel: false,
                x2: 13.0,
                y2: 14.0,
                x: 15.0,
                y: 16.0,
            }
        );
        assert_eq!(
            cmds[6],
            SvgCmd::QuadTo {
                rel: false,
                x1: 17.0,
                y1: 18.0,
                x: 19.0,
                y: 20.0,
            }
        );
        assert_eq!(
            cmds[7],
            SvgCmd::SmoothQuadTo {
                rel: false,
                x: 21.0,
                y: 22.0
            }
        );
        assert_eq!(
            cmds[8],
            SvgCmd::ArcTo {
                rel: false,
                rx: 5.0,
                ry: 10.0,
                x_axis_rotation: 45.0,
                large_arc: true,
                sweep: false,
                x: 25.0,
                y: 26.0,
            }
        );
        assert_eq!(cmds[9], SvgCmd::ClosePath);

        assert_eq!(cmds[10].command_char(), 'm');
        assert!(cmds[10].is_relative());
        assert_eq!(cmds[11].command_char(), 'l');
        assert_eq!(cmds[12].command_char(), 'h');
        assert_eq!(cmds[13].command_char(), 'v');
        assert_eq!(cmds[14].command_char(), 'c');
        assert_eq!(cmds[15].command_char(), 's');
        assert_eq!(cmds[16].command_char(), 'q');
        assert_eq!(cmds[17].command_char(), 't');
        assert_eq!(cmds[18].command_char(), 'a');
        assert_eq!(cmds[19], SvgCmd::ClosePath);
        assert_eq!(cmds[19].command_char(), 'Z');
    }

    #[test]
    fn parse_initial_lowercase_moveto_is_absolute_then_relative_lineto() {
        let cmds = parse_svg_path("m 10 20 5 6 7 8").unwrap();
        assert_eq!(
            cmds,
            vec![
                SvgCmd::MoveTo {
                    rel: false,
                    x: 10.0,
                    y: 20.0
                },
                SvgCmd::LineTo {
                    rel: true,
                    x: 5.0,
                    y: 6.0
                },
                SvgCmd::LineTo {
                    rel: true,
                    x: 7.0,
                    y: 8.0
                },
            ]
        );
    }

    #[test]
    fn parse_implicit_command_repetition() {
        let cmds = parse_svg_path("M0 0 10 0 10 10 H20 30 V5 15").unwrap();
        assert_eq!(
            cmds,
            vec![
                SvgCmd::MoveTo {
                    rel: false,
                    x: 0.0,
                    y: 0.0
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: 10.0,
                    y: 0.0
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: 10.0,
                    y: 10.0
                },
                SvgCmd::HLineTo {
                    rel: false,
                    x: 20.0
                },
                SvgCmd::HLineTo {
                    rel: false,
                    x: 30.0
                },
                SvgCmd::VLineTo { rel: false, y: 5.0 },
                SvgCmd::VLineTo {
                    rel: false,
                    y: 15.0
                },
            ]
        );
    }

    #[test]
    fn parse_packed_numbers_and_exponents() {
        let cmds = parse_svg_path("M10-20L1.5.5-.5-.6+10+20 1e-2-3E+1").unwrap();
        assert_eq!(
            cmds,
            vec![
                SvgCmd::MoveTo {
                    rel: false,
                    x: 10.0,
                    y: -20.0
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: 1.5,
                    y: 0.5
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: -0.5,
                    y: -0.6
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: 10.0,
                    y: 20.0
                },
                SvgCmd::LineTo {
                    rel: false,
                    x: 0.01,
                    y: -30.0
                },
            ]
        );
    }

    #[test]
    fn parse_exponent_followed_by_dot_number() {
        let cmds = parse_svg_path("M1e-2.5 2e+1.25").unwrap();
        assert_eq!(cmds.len(), 2);
        assert_eq!(
            cmds[0],
            SvgCmd::MoveTo {
                rel: false,
                x: 0.01,
                y: 0.5
            }
        );
        assert_eq!(
            cmds[1],
            SvgCmd::LineTo {
                rel: false,
                x: 20.0,
                y: 0.25
            }
        );
    }

    #[test]
    fn parse_compact_arc_flags() {
        let cmds = parse_svg_path("M0 0a5 5 0 0110 0 5 5 0 11-10 0 5,5,0,10-5-5").unwrap();
        assert_eq!(
            cmds,
            vec![
                SvgCmd::MoveTo {
                    rel: false,
                    x: 0.0,
                    y: 0.0
                },
                SvgCmd::ArcTo {
                    rel: true,
                    rx: 5.0,
                    ry: 5.0,
                    x_axis_rotation: 0.0,
                    large_arc: false,
                    sweep: true,
                    x: 10.0,
                    y: 0.0,
                },
                SvgCmd::ArcTo {
                    rel: true,
                    rx: 5.0,
                    ry: 5.0,
                    x_axis_rotation: 0.0,
                    large_arc: true,
                    sweep: true,
                    x: -10.0,
                    y: 0.0,
                },
                SvgCmd::ArcTo {
                    rel: true,
                    rx: 5.0,
                    ry: 5.0,
                    x_axis_rotation: 0.0,
                    large_arc: true,
                    sweep: false,
                    x: -5.0,
                    y: -5.0,
                },
            ]
        );
    }

    #[test]
    fn parse_commas_and_mixed_whitespace() {
        let err_before_z = parse_svg_path("\n\tM 0 , 0 \t L\r\n10, 20 , 30\x0C40, Z").unwrap_err();
        assert!(matches!(
            err_before_z,
            SvgParseError::UnexpectedChar { ch: 'Z', .. }
        ));

        let err_before_l = parse_svg_path("M 0 , 0 , L 10 10").unwrap_err();
        assert!(matches!(
            err_before_l,
            SvgParseError::UnexpectedChar { ch: 'L', .. }
        ));

        let ok = parse_svg_path("\n\tM 0 , 0 \t L\r\n10, 20 , 30\x0C40 Z").unwrap();
        assert_eq!(ok.len(), 4);
    }

    #[test]
    fn parse_to_absolute_conversion() {
        let cur = Vec2::new(10.0, 20.0);
        let c = SvgCmd::CubicTo {
            rel: true,
            x1: 1.0,
            y1: 2.0,
            x2: 3.0,
            y2: 4.0,
            x: 5.0,
            y: 6.0,
        };
        assert_eq!(
            c.to_absolute(cur),
            SvgCmd::CubicTo {
                rel: false,
                x1: 11.0,
                y1: 22.0,
                x2: 13.0,
                y2: 24.0,
                x: 15.0,
                y: 26.0,
            }
        );
        assert_eq!(
            SvgCmd::HLineTo { rel: true, x: 5.0 }.to_absolute(cur),
            SvgCmd::HLineTo {
                rel: false,
                x: 15.0
            }
        );
        assert_eq!(
            SvgCmd::VLineTo { rel: true, y: -5.0 }.to_absolute(cur),
            SvgCmd::VLineTo {
                rel: false,
                y: 15.0
            }
        );
        assert_eq!(SvgCmd::ClosePath.to_absolute(cur), SvgCmd::ClosePath);
    }

    #[test]
    fn parse_error_variants_and_display() {
        let err = parse_svg_path("L 10 20").unwrap_err();
        assert!(matches!(
            err,
            SvgParseError::MissingInitialMoveTo {
                byte_offset: 0,
                ch: 'L'
            }
        ));
        assert_eq!(err.byte_offset(), 0);
        assert!(err.to_string().contains('L'));

        let err = parse_svg_path("X 1 2").unwrap_err();
        assert!(matches!(
            err,
            SvgParseError::InvalidCommand {
                byte_offset: 0,
                ch: 'X'
            }
        ));
        assert!(err.to_string().contains("invalid SVG command"));

        let err = parse_svg_path("M 0 0 @").unwrap_err();
        assert!(matches!(
            err,
            SvgParseError::UnexpectedChar {
                byte_offset: 6,
                ch: '@'
            }
        ));

        let err = parse_svg_path("M 0 0 L 10").unwrap_err();
        assert!(matches!(err, SvgParseError::UnexpectedEof { .. }));
        assert!(err.to_string().contains("unexpected end of input"));

        let err = parse_svg_path("M . 0").unwrap_err();
        assert!(matches!(err, SvgParseError::InvalidNumber { .. }));

        let err = parse_svg_path("M - 0").unwrap_err();
        assert!(matches!(err, SvgParseError::InvalidNumber { .. }));

        let err = parse_svg_path("M 1e+ 0").unwrap_err();
        assert!(matches!(err, SvgParseError::InvalidNumber { .. }));

        let err = parse_svg_path("M 0 0 A 5 5 0 2 0 10 0").unwrap_err();
        assert!(matches!(err, SvgParseError::InvalidArcFlag { ch: '2', .. }));
        assert!(err.to_string().contains("arc flag"));

        let err = parse_svg_path("M 1e999 0").unwrap_err();
        assert!(matches!(err, SvgParseError::NumberOverflow { .. }));
        assert!(err.to_string().contains("overflow"));

        // Number directly after Z is rejected.
        let err = parse_svg_path("M 0 0 L 10 10 Z 5 5").unwrap_err();
        assert!(matches!(err, SvgParseError::UnexpectedChar { .. }));

        // Double comma rejected.
        let err = parse_svg_path("M 0,,0").unwrap_err();
        assert!(matches!(err, SvgParseError::UnexpectedChar { ch: ',', .. }));

        // Trailing comma rejected.
        let err = parse_svg_path("M 0 0,").unwrap_err();
        assert!(matches!(err, SvgParseError::UnexpectedEof { .. }));

        // Leading comma before first arg rejected.
        let err = parse_svg_path("M,0 0").unwrap_err();
        assert!(matches!(err, SvgParseError::UnexpectedChar { ch: ',', .. }));

        // Overflow past f32::MAX but finite in f64.
        let err = parse_svg_path("M 1e50 0").unwrap_err();
        assert!(matches!(err, SvgParseError::NumberOverflow { .. }));
    }

    // -----------------------------------------------------------------------
    // Arc-to-cubic Bézier tests (W3C SVG 1.1 Appendix F.6)
    // -----------------------------------------------------------------------

    #[test]
    fn arc_degenerate_same_endpoint_and_zero_radius() {
        let p = Vec2::new(10.0, 20.0);
        assert!(arc_endpoint_to_center(p, 5.0, 5.0, 0.0, false, true, p).is_none());
        assert!(arc_to_cubics(p, 5.0, 5.0, 0.0, false, true, p).is_empty());

        let q = Vec2::new(30.0, 20.0);
        assert!(arc_endpoint_to_center(p, 0.0, 5.0, 0.0, false, true, q).is_none());
        assert!(arc_endpoint_to_center(p, 5.0, 0.0, 0.0, false, true, q).is_none());
        assert!(arc_to_cubics(p, 0.0, 5.0, 0.0, false, true, q).is_empty());
    }

    #[test]
    fn arc_negative_radii_and_radius_scale_up() {
        let p0 = Vec2::new(0.0, 0.0);
        let p1 = Vec2::new(20.0, 0.0);

        // Negative radii treated as absolute.
        let c1 = arc_endpoint_to_center(p0, -10.0, -10.0, 0.0, false, true, p1).unwrap();
        let c2 = arc_endpoint_to_center(p0, 10.0, 10.0, 0.0, false, true, p1).unwrap();
        assert_approx(c1.rx as f32, c2.rx as f32, 1e-5, "rx");
        assert_approx(c1.ry as f32, c2.ry as f32, 1e-5, "ry");

        // Radii too small (5, 5 for span 20) must scale up to (10, 10).
        let scaled = arc_endpoint_to_center(p0, 5.0, 5.0, 0.0, false, true, p1).unwrap();
        assert_approx(scaled.rx as f32, 10.0, 1e-4, "scaled.rx");
        assert_approx(scaled.ry as f32, 10.0, 1e-4, "scaled.ry");
        assert_approx(scaled.cx as f32, 10.0, 1e-4, "scaled.cx");
        assert_approx(scaled.cy as f32, 0.0, 1e-4, "scaled.cy");
    }

    #[test]
    fn arc_all_four_flag_combinations_satisfy_ellipse_and_endpoints() {
        let start = Vec2::new(10.0, 0.0);
        let end = Vec2::new(0.0, 10.0);

        for (large_arc, sweep) in [(false, false), (false, true), (true, false), (true, true)] {
            let center =
                arc_endpoint_to_center(start, 10.0, 10.0, 0.0, large_arc, sweep, end).unwrap();
            let cubics = arc_to_cubics(start, 10.0, 10.0, 0.0, large_arc, sweep, end);
            assert!(!cubics.is_empty());

            if large_arc {
                assert!(
                    center.dtheta.abs() > PI - 1e-3,
                    "large_arc expected |dtheta| >= PI, got {}",
                    center.dtheta
                );
            } else {
                assert!(
                    center.dtheta.abs() <= PI + 1e-3,
                    "small arc expected |dtheta| <= PI, got {}",
                    center.dtheta
                );
            }
            if sweep {
                assert!(center.dtheta > 0.0);
            } else {
                assert!(center.dtheta < 0.0);
            }

            assert_vec2_approx(cubics.first().unwrap().p0, start, 1e-4, "arc start");
            assert_vec2_approx(cubics.last().unwrap().p3, end, 1e-4, "arc end");

            // Check continuity and radial accuracy against true circle.
            for (ci, cubic) in cubics.iter().enumerate() {
                if ci > 0 {
                    assert_vec2_approx(cubic.p0, cubics[ci - 1].p3, 1e-4, "arc continuity");
                }
                for step in 0..=16 {
                    let t = step as f32 / 16.0;
                    let p = cubic.eval(t);
                    let dx = p.x as f64 - center.cx;
                    let dy = p.y as f64 - center.cy;
                    let r = (dx * dx + dy * dy).sqrt();
                    assert_approx(r as f32, center.rx as f32, 0.005, "radial error");
                }
            }
        }
    }

    #[test]
    fn arc_rotated_ellipse_samples_stay_on_ellipse() {
        let start = Vec2::new(10.0, 5.0);
        let end = Vec2::new(-4.0, 18.0);
        let rx = 20.0;
        let ry = 10.0;
        let rot_deg = 35.0;

        let center = arc_endpoint_to_center(start, rx, ry, rot_deg, true, true, end).unwrap();
        let cubics = arc_to_cubics(start, rx, ry, rot_deg, true, true, end);
        assert!(cubics.len() >= 2 && cubics.len() <= 4);

        let (sin_p, cos_p) = center.phi.sin_cos();
        for cubic in &cubics {
            for s in 0..=16 {
                let p = cubic.eval(s as f32 / 16.0);
                let dx = p.x as f64 - center.cx;
                let dy = p.y as f64 - center.cy;
                let ex = cos_p * dx + sin_p * dy;
                let ey = -sin_p * dx + cos_p * dy;
                let eq = (ex * ex) / (center.rx * center.rx) + (ey * ey) / (center.ry * center.ry);
                assert_approx(eq as f32, 1.0, 0.003, "ellipse equation");
            }
        }
    }

    #[test]
    fn arc_segment_split_counts_match_quarter_circle_rule() {
        // 90 deg -> 1 cubic
        let c90 = arc_to_cubics(Vec2::new(10.0, 0.0), 10.0, 10.0, 0.0, false, true, Vec2::new(0.0, 10.0));
        assert_eq!(c90.len(), 1);
        // 180 deg -> 2 cubics
        let c180 = arc_to_cubics(Vec2::new(10.0, 0.0), 10.0, 10.0, 0.0, false, true, Vec2::new(-10.0, 0.0));
        assert_eq!(c180.len(), 2);
        // 270 deg -> 3 cubics
        let c270 = arc_to_cubics(Vec2::new(10.0, 0.0), 10.0, 10.0, 0.0, true, true, Vec2::new(0.0, -10.0));
        assert_eq!(c270.len(), 3);
        // ~354 deg -> 4 cubics
        let end = Vec2::new(10.0 * (0.1_f32).cos(), -10.0 * (0.1_f32).sin());
        let c354 = arc_to_cubics(Vec2::new(10.0, 0.0), 10.0, 10.0, 0.0, true, true, end);
        assert_eq!(c354.len(), 4);
    }

    // -----------------------------------------------------------------------
    // Flattening & bounds tests
    // -----------------------------------------------------------------------

    #[test]
    fn flatten_smooth_cubic_and_quad_reflection() {
        // C(0,0 -> 10,10) with c2=(10,0) then S reflects c1=(10,20).
        let cmds = parse_svg_path("M0 0 C0 10 10 0 10 10 S20 20 20 10").unwrap();
        let sp = flatten_svg_commands(&cmds, 0.1);
        assert_eq!(sp.len(), 1);
        assert_vec2_approx(*sp[0].points.first().unwrap(), Vec2::new(0.0, 0.0), 1e-4, "start");
        assert_vec2_approx(*sp[0].points.last().unwrap(), Vec2::new(20.0, 10.0), 1e-4, "end");
        // Verify reflected peak y > 10.0 because reflected c1 is (10, 20).
        let max_y = sp[0]
            .points
            .iter()
            .map(|p| p.y)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(max_y > 14.0, "expected smooth cubic peak > 14.0, got {max_y}");

        // Smooth quad wave Q + T.
        let qcmds = parse_svg_path("M0 0 Q10 20 20 0 T40 0").unwrap();
        let qsp = flatten_svg_commands(&qcmds, 0.1);
        assert_eq!(qsp.len(), 1);
        let min_y = qsp[0]
            .points
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        assert!(min_y < -8.0, "expected reflected quad trough < -8.0, got {min_y}");

        // S after L does NOT reflect previous cubic ctrl (treated as p1 = cur).
        let break_cmds = parse_svg_path("M0 0 C0 20 10 20 10 0 L20 0 S30 10 30 0").unwrap();
        let bsp = flatten_svg_commands(&break_cmds, 0.1);
        let tail_min_y = bsp[0]
            .points
            .iter()
            .filter(|p| p.x > 20.1)
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min);
        assert!(tail_min_y >= -1e-4, "unexpected reflection after L: {tail_min_y}");
    }

    #[test]
    fn flatten_close_path_and_implicit_continuation() {
        let cmds = parse_svg_path("M0 0 L10 0 L10 10 Z L0 20").unwrap();
        let sps = flatten_svg_commands(&cmds, 0.25);
        assert_eq!(sps.len(), 2);
        assert!(sps[0].closed);
        assert!(!sps[1].closed);
        assert_vec2_approx(sps[1].points[0], Vec2::new(0.0, 0.0), 1e-4, "cont start");
        assert_vec2_approx(sps[1].points[1], Vec2::new(0.0, 20.0), 1e-4, "cont end");
    }

    #[test]
    fn flatten_tolerance_controls_density() {
        let cmds = parse_svg_path("M0 0 C0 100 100 100 100 0").unwrap();
        let coarse = flatten_svg_commands(&cmds, 4.0);
        let fine = flatten_svg_commands(&cmds, 0.2);
        assert!(
            fine[0].points.len() > coarse[0].points.len(),
            "fine ({}) should have more points than coarse ({})",
            fine[0].points.len(),
            coarse[0].points.len()
        );
    }

    #[test]
    fn bounds_tight_vs_control_hull() {
        assert_eq!(svg_bounds(&[]), None);
        assert_eq!(svg_control_bounds(&[]), None);

        let cmds = parse_svg_path("M10 20 C10 100 90 100 90 20").unwrap();
        let tight = svg_bounds(&cmds).unwrap();
        let hull = svg_control_bounds(&cmds).unwrap();
        assert!(hull.contains_rect(Rect::new(tight.min + Vec2::splat(0.0), tight.max)));
        assert!(tight.max.y < hull.max.y, "curve peaks strictly inside control hull");
        assert_approx(tight.min.x, 10.0, 0.2, "min.x");
        assert_approx(tight.max.x, 90.0, 0.2, "max.x");
        assert_approx(tight.max.y, 80.0, 0.5, "cubic peak y");
    }

    #[test]
    fn transform_compose_rotate_and_fit_rect() {
        let t = SvgTransform::translate(10.0, 20.0).then(SvgTransform::scale(2.0, 3.0));
        assert_vec2_approx(t.apply(Vec2::new(5.0, 4.0)), Vec2::new(20.0, 32.0), 1e-4, "compose");

        let r = SvgTransform::rotate_radians(core::f32::consts::FRAC_PI_2);
        assert_vec2_approx(r.apply(Vec2::new(1.0, 0.0)), Vec2::new(0.0, 1.0), 1e-4, "rot90");

        let src = Rect::from_coords(0.0, 0.0, 20.0, 10.0);
        let dst = Rect::from_coords(100.0, 50.0, 200.0, 150.0); // 100x100
        let fit = SvgTransform::fit_into_rect(src, dst);
        let fitted_tl = fit.apply(src.min);
        let fitted_br = fit.apply(src.max);
        assert_approx(fitted_br.x - fitted_tl.x, 100.0, 1e-3, "fit width");
        assert_approx(fitted_br.y - fitted_tl.y, 50.0, 1e-3, "fit height");
        assert_approx((fitted_tl.y + fitted_br.y) * 0.5, 100.0, 1e-3, "centered y");
    }

    // -----------------------------------------------------------------------
    // Triangulation & fill rule tests
    // -----------------------------------------------------------------------

    #[test]
    fn triangulate_concave_l_shape_and_star_conserve_area() {
        // L-shape: 100x100 minus top-right 60x60 = 6400.
        let l_cmds = parse_svg_path("M0 0 H40 V60 H100 V100 H0 Z").unwrap();
        let l_sps = flatten_svg_commands(&l_cmds, 0.25);
        let (verts, idx) = triangulate_subpaths(&l_sps, SvgFillRule::NonZero);
        assert_approx(mesh_total_area(&verts, &idx), 6400.0, 1e-2, "L-shape area");

        // Reversed (CCW) winding produces identical positive area.
        let l_rev = parse_svg_path("M0 0 V100 H100 V60 H40 V0 Z").unwrap();
        let l_rev_sps = flatten_svg_commands(&l_rev, 0.25);
        let (vr, ir) = triangulate_subpaths(&l_rev_sps, SvgFillRule::NonZero);
        assert_approx(mesh_total_area(&vr, &ir), 6400.0, 1e-2, "CCW L-shape area");

        // 5-pointed star matches shoelace area.
        let star_cmds = parse_svg_path(ICON_STAR).unwrap();
        let star_sps = flatten_svg_commands(&star_cmds, 0.25);
        let expected = star_sps[0].signed_area().abs();
        let (sv, si) = triangulate_subpaths(&star_sps, SvgFillRule::NonZero);
        assert_approx(mesh_total_area(&sv, &si), expected, 1e-2, "star area");
    }

    #[test]
    fn triangulate_square_with_hole_and_nested_island() {
        // Outer 100x100 (CW), inner hole 60x60 (CCW) => area = 10000 - 3600 = 6400.
        let ring_nonzero =
            parse_svg_path("M0 0 H100 V100 H0 Z M20 20 V80 H80 V20 Z").unwrap();
        let sps_nz = flatten_svg_commands(&ring_nonzero, 0.25);
        let (v, i) = triangulate_subpaths(&sps_nz, SvgFillRule::NonZero);
        assert_approx(mesh_total_area(&v, &i), 6400.0, 1e-1, "NonZero ring area");

        // EvenOdd treats same-winding inner square as a hole too.
        let ring_same_winding =
            parse_svg_path("M0 0 H100 V100 H0 Z M20 20 H80 V80 H20 Z").unwrap();
        let sps_eo = flatten_svg_commands(&ring_same_winding, 0.25);
        let (ve, ie) = triangulate_subpaths(&sps_eo, SvgFillRule::EvenOdd);
        assert_approx(mesh_total_area(&ve, &ie), 6400.0, 1e-1, "EvenOdd ring area");

        // 3 levels: 100x100 outer - 60x60 hole + 20x20 island = 6800.
        let nested =
            parse_svg_path("M0 0 H100 V100 H0 Z M20 20 H80 V80 H20 Z M40 40 H60 V60 H40 Z").unwrap();
        let sps_n = flatten_svg_commands(&nested, 0.25);
        let (vn, in_) = triangulate_subpaths(&sps_n, SvgFillRule::EvenOdd);
        assert_approx(mesh_total_area(&vn, &in_), 6800.0, 1e-1, "nested island area");
    }

    // -----------------------------------------------------------------------
    // DrawList emission & sample icon catalog tests
    // -----------------------------------------------------------------------

    #[test]
    fn draw_stroke_and_fill_emit_valid_geometry() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        draw_svg_path_stroke(&mut dl, ICON_SEARCH, Vec2::new(10.0, 10.0), 2.0, IM_COL32_WHITE, 2.0)
            .unwrap();
        let stroke_vtx = dl.vtx_buffer.len();
        assert!(stroke_vtx > 0);
        assert_draw_list_valid(&dl);

        draw_svg_path_fill(&mut dl, ICON_GEAR, Vec2::new(80.0, 10.0), 2.0, IM_COL32_WHITE)
            .unwrap();
        assert!(dl.vtx_buffer.len() > stroke_vtx);
        assert_draw_list_valid(&dl);

        // Transparent color emits no additional vertices while still validating syntax.
        let prev_vtx = dl.vtx_buffer.len();
        draw_svg_path_fill(&mut dl, ICON_PLAY, Vec2::ZERO, 1.0, 0x00FF_FFFF).unwrap();
        assert_eq!(dl.vtx_buffer.len(), prev_vtx);
        assert!(draw_svg_path_stroke(&mut dl, "BAD", Vec2::ZERO, 1.0, 0x00FF_FFFF, 1.0).is_err());
    }

    #[test]
    fn draw_fill_ex_evenodd_with_multiple_subpaths() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        draw_svg_path_fill_ex(
            &mut dl,
            ICON_EYE,
            SvgFlattenOptions::default(),
            SvgFillRule::EvenOdd,
            IM_COL32_WHITE,
        )
        .unwrap();
        assert!(!dl.vtx_buffer.is_empty());
        assert_eq!(dl.idx_buffer.len() % 3, 0);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn all_sample_icons_parse_bound_stroke_and_fill_cleanly() {
        assert!(ALL_SAMPLE_ICONS.len() >= 25);
        for &(name, d) in ALL_SAMPLE_ICONS {
            let cmds = parse_svg_path(d).unwrap_or_else(|e| panic!("icon {name} failed parse: {e}"));
            assert!(!cmds.is_empty(), "icon {name} parsed to empty cmd list");

            let bounds = svg_bounds(&cmds).unwrap_or_else(|| panic!("icon {name} has no bounds"));
            assert!(
                bounds.min.x >= -2.0
                    && bounds.min.y >= -2.0
                    && bounds.max.x <= ICON_VIEWBOX_SIZE + 2.0
                    && bounds.max.y <= ICON_VIEWBOX_SIZE + 2.0,
                "icon {name} bounds out of viewBox: {bounds:?}"
            );

            let mut dl = DrawList::new();
            dl.reset_for_new_frame();
            draw_svg_commands_stroke(&mut dl, &cmds, Vec2::ZERO, 1.0, IM_COL32_WHITE, 1.5);
            assert!(!dl.vtx_buffer.is_empty(), "icon {name} emitted no stroke vertices");
            assert_draw_list_valid(&dl);

            dl.reset_for_new_frame();
            draw_svg_commands_fill(&mut dl, &cmds, Vec2::ZERO, 1.0, IM_COL32_WHITE);
            assert_draw_list_valid(&dl);
        }
    }
}

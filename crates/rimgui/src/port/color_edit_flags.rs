// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Full [`ColorEditFlags`] bitmask, display mode cycling (RGB/HSV/Hex),
//! luminance/contrast helpers, and zero-allocation `color_tooltip` formatting,
//! ported 1:1 from Dear ImGui (`ImGuiColorEditFlags_`, `ImGui::ColorTooltip`).

use core::fmt::Write as _;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    Color, StackFmt, Vec2, Vec4, find_rendered_text_end, im_col32_b, im_col32_g, im_col32_r,
};
use crate::widgets::{
    begin_tooltip, color_button, end_tooltip, hsv_to_rgb, rgb_to_hsv, separator, text_unformatted,
};

// ---------------------------------------------------------------------------
// ColorEditFlags (ImGuiColorEditFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags for `color_edit*`, `color_picker*`, and `color_button` matching
    /// Dear ImGui's `ImGuiColorEditFlags_` (1.91.8+ / 1.92 bit layout).
    pub struct ColorEditFlags(u32) {
        const NONE = 0;

        /// ColorEdit, ColorPicker, ColorButton: ignore Alpha component
        /// (reads only 3 components from the input).
        const NO_ALPHA = 1 << 1;
        /// ColorEdit: disable picker when clicking on color square.
        const NO_PICKER = 1 << 2;
        /// ColorEdit: disable toggling options menu when right-clicking on
        /// inputs or small preview.
        const NO_OPTIONS = 1 << 3;
        /// ColorEdit, ColorPicker: disable color square preview next to inputs.
        const NO_SMALL_PREVIEW = 1 << 4;
        /// ColorEdit, ColorPicker: disable input sliders/text widgets.
        const NO_INPUTS = 1 << 5;
        /// ColorEdit, ColorPicker, ColorButton: disable tooltip when hovering
        /// the color preview.
        const NO_TOOLTIP = 1 << 6;
        /// ColorEdit, ColorPicker: disable display of inline text label.
        const NO_LABEL = 1 << 7;
        /// ColorPicker: disable bigger color preview on right side of picker.
        const NO_SIDE_PREVIEW = 1 << 8;
        /// ColorEdit: disable drag and drop target.
        /// ColorButton: disable drag and drop source.
        const NO_DRAG_DROP = 1 << 9;
        /// ColorButton: disable border (which is enforced by default).
        const NO_BORDER = 1 << 10;

        // Alpha preview options (Dear ImGui 1.91.8+ / 1.92)
        /// ColorEdit, ColorPicker, ColorButton: disable alpha preview (render
        /// swatch as opaque).
        const ALPHA_OPAQUE = 1 << 11;
        /// ColorEdit, ColorPicker, ColorButton: disable checkerboard background
        /// behind translucent preview.
        const ALPHA_NO_BG = 1 << 12;
        /// ColorEdit, ColorPicker, ColorButton: show half opaque / half
        /// transparent preview over checkerboard.
        const ALPHA_PREVIEW_HALF = 1 << 13;

        // User options (right-click widget to change some of them).
        /// ColorEdit, ColorPicker: show vertical alpha bar/gradient in picker.
        const ALPHA_BAR = 1 << 16;
        /// Legacy Dear ImGui <1.91.8 `ImGuiColorEditFlags_AlphaPreview` bit
        /// (1 << 17). Kept distinct for compatibility.
        const ALPHA_PREVIEW = 1 << 17;
        /// ColorEdit, ColorPicker: allow values outside `[0.0, 1.0]` range.
        const HDR = 1 << 19;
        /// ColorEdit: override display mode to RGB.
        const DISPLAY_RGB = 1 << 20;
        /// ColorEdit: override display mode to HSV.
        const DISPLAY_HSV = 1 << 21;
        /// ColorEdit: override display mode to Hex (`#RRGGBB` / `#RRGGBBAA`).
        const DISPLAY_HEX = 1 << 22;
        /// ColorEdit, ColorPicker, ColorButton: format values in `0..=255` range.
        const UINT8 = 1 << 23;
        /// ColorEdit, ColorPicker, ColorButton: format values in `0.0..=1.0` range.
        const FLOAT = 1 << 24;
        /// ColorPicker: bar for Hue, rectangle for Sat/Value.
        const PICKER_HUE_BAR = 1 << 25;
        /// ColorPicker: wheel for Hue, triangle for Sat/Value.
        const PICKER_HUE_WHEEL = 1 << 26;
        /// ColorEdit, ColorPicker: input and output data in RGB format.
        const INPUT_RGB = 1 << 27;
        /// ColorEdit, ColorPicker: input and output data in HSV format.
        const INPUT_HSV = 1 << 28;

        // Defaults and internal masks
        /// Default user options (`Uint8 | DisplayRGB | InputRGB | PickerHueBar`).
        const DEFAULT_OPTIONS = Self::UINT8.0
            | Self::DISPLAY_RGB.0
            | Self::INPUT_RGB.0
            | Self::PICKER_HUE_BAR.0;
        const ALPHA_PREVIEW_MASK = Self::ALPHA_OPAQUE.0
            | Self::ALPHA_NO_BG.0
            | Self::ALPHA_PREVIEW_HALF.0
            | Self::ALPHA_PREVIEW.0;
        const ALPHA_MASK = Self::NO_ALPHA.0 | Self::ALPHA_PREVIEW_MASK.0;
        const DISPLAY_MASK = Self::DISPLAY_RGB.0
            | Self::DISPLAY_HSV.0
            | Self::DISPLAY_HEX.0;
        const DATA_TYPE_MASK = Self::UINT8.0 | Self::FLOAT.0;
        const PICKER_MASK = Self::PICKER_HUE_WHEEL.0 | Self::PICKER_HUE_BAR.0;
        const INPUT_MASK = Self::INPUT_RGB.0 | Self::INPUT_HSV.0;
    }
}

impl ColorEditFlags {
    /// Returns `true` when alpha editing/display is enabled (`!NO_ALPHA`).
    #[inline]
    pub const fn has_alpha(self) -> bool {
        !self.contains(Self::NO_ALPHA)
    }

    /// Returns `true` when HDR mode is enabled (`HDR`).
    #[inline]
    pub const fn is_hdr(self) -> bool {
        self.contains(Self::HDR)
    }

    /// Returns the active display mode (`RGB`, `HSV`, or `Hex`).
    #[inline]
    pub const fn display_mode(self) -> ColorDisplayMode {
        ColorDisplayMode::from_flags(self)
    }

    /// Returns a copy with its display-mode bits replaced by `mode`.
    #[inline]
    pub const fn with_display_mode(self, mode: ColorDisplayMode) -> Self {
        Self((self.0 & !Self::DISPLAY_MASK.0) | mode.flag().0)
    }

    /// Cycles display mode forward: `RGB -> HSV -> Hex -> RGB`.
    #[inline]
    pub const fn cycle_display_mode(self) -> Self {
        self.with_display_mode(self.display_mode().next())
    }

    /// Cycles display mode backward: `RGB -> Hex -> HSV -> RGB`.
    #[inline]
    pub const fn cycle_display_mode_prev(self) -> Self {
        self.with_display_mode(self.display_mode().prev())
    }

    /// Returns the active numeric display format (`Uint8` or `Float`).
    #[inline]
    pub const fn data_type(self) -> ColorDataType {
        ColorDataType::from_flags(self)
    }

    /// Returns a copy with its data-type bits replaced by `data_type`.
    #[inline]
    pub const fn with_data_type(self, data_type: ColorDataType) -> Self {
        Self((self.0 & !Self::DATA_TYPE_MASK.0) | data_type.flag().0)
    }

    /// Toggles between `UINT8` and `FLOAT`.
    #[inline]
    pub const fn toggle_data_type(self) -> Self {
        self.with_data_type(self.data_type().toggle())
    }

    /// Returns the active color picker shape (`HueBar` or `HueWheel`).
    #[inline]
    pub const fn picker_mode(self) -> ColorPickerMode {
        ColorPickerMode::from_flags(self)
    }

    /// Returns a copy with its picker-mode bits replaced by `mode`.
    #[inline]
    pub const fn with_picker_mode(self, mode: ColorPickerMode) -> Self {
        Self((self.0 & !Self::PICKER_MASK.0) | mode.flag().0)
    }

    /// Toggles between `PICKER_HUE_BAR` and `PICKER_HUE_WHEEL`.
    #[inline]
    pub const fn toggle_picker_mode(self) -> Self {
        self.with_picker_mode(self.picker_mode().toggle())
    }

    /// Returns the active input/output color space (`Rgb` or `Hsv`).
    #[inline]
    pub const fn input_mode(self) -> ColorInputMode {
        ColorInputMode::from_flags(self)
    }

    /// Returns a copy with its input-mode bits replaced by `mode`.
    #[inline]
    pub const fn with_input_mode(self, mode: ColorInputMode) -> Self {
        Self((self.0 & !Self::INPUT_MASK.0) | mode.flag().0)
    }

    /// Toggles between `INPUT_RGB` and `INPUT_HSV`.
    #[inline]
    pub const fn toggle_input_mode(self) -> Self {
        self.with_input_mode(self.input_mode().toggle())
    }

    /// Returns the resolved alpha preview mode for swatch rendering.
    #[inline]
    pub const fn alpha_preview_mode(self) -> ColorAlphaPreviewMode {
        ColorAlphaPreviewMode::from_flags(self)
    }

    /// Returns a copy with alpha-preview bits replaced by `mode`.
    #[inline]
    pub const fn with_alpha_preview_mode(self, mode: ColorAlphaPreviewMode) -> Self {
        Self((self.0 & !Self::ALPHA_PREVIEW_MASK.0) | mode.flag().0)
    }

    /// Cycles alpha preview mode: `Checkerboard -> Half -> Opaque -> NoBg -> Checkerboard`.
    #[inline]
    pub const fn cycle_alpha_preview_mode(self) -> Self {
        self.with_alpha_preview_mode(self.alpha_preview_mode().next())
    }
}

// ---------------------------------------------------------------------------
// Mutually exclusive option enums & cycling
// ---------------------------------------------------------------------------

/// Color editor display mode (`DISPLAY_RGB` / `DISPLAY_HSV` / `DISPLAY_HEX`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorDisplayMode {
    #[default]
    Rgb = 0,
    Hsv = 1,
    Hex = 2,
}

impl ColorDisplayMode {
    /// All modes in Dear ImGui's standard cycling order.
    pub const ALL: [Self; 3] = [Self::Rgb, Self::Hsv, Self::Hex];

    /// Extracts the active display mode from `flags` (`RGB` takes precedence,
    /// then `HSV`, then `Hex`, defaulting to `Rgb`).
    #[inline]
    pub const fn from_flags(flags: ColorEditFlags) -> Self {
        if flags.contains(ColorEditFlags::DISPLAY_RGB) {
            Self::Rgb
        } else if flags.contains(ColorEditFlags::DISPLAY_HSV) {
            Self::Hsv
        } else if flags.contains(ColorEditFlags::DISPLAY_HEX) {
            Self::Hex
        } else {
            Self::Rgb
        }
    }

    /// Returns the corresponding [`ColorEditFlags`] bit.
    #[inline]
    pub const fn flag(self) -> ColorEditFlags {
        match self {
            Self::Rgb => ColorEditFlags::DISPLAY_RGB,
            Self::Hsv => ColorEditFlags::DISPLAY_HSV,
            Self::Hex => ColorEditFlags::DISPLAY_HEX,
        }
    }

    /// Next display mode in Dear ImGui's cycle order (`RGB -> HSV -> Hex -> RGB`).
    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::Rgb => Self::Hsv,
            Self::Hsv => Self::Hex,
            Self::Hex => Self::Rgb,
        }
    }

    /// Previous display mode (`RGB -> Hex -> HSV -> RGB`).
    #[inline]
    pub const fn prev(self) -> Self {
        match self {
            Self::Rgb => Self::Hex,
            Self::Hsv => Self::Rgb,
            Self::Hex => Self::Hsv,
        }
    }

    /// Short UI label for this display mode.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Hsv => "HSV",
            Self::Hex => "Hex",
        }
    }
}

/// Numeric formatting mode (`UINT8` vs `FLOAT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorDataType {
    #[default]
    Uint8 = 0,
    Float = 1,
}

impl ColorDataType {
    #[inline]
    pub const fn from_flags(flags: ColorEditFlags) -> Self {
        if flags.contains(ColorEditFlags::FLOAT) {
            Self::Float
        } else {
            Self::Uint8
        }
    }

    #[inline]
    pub const fn flag(self) -> ColorEditFlags {
        match self {
            Self::Uint8 => ColorEditFlags::UINT8,
            Self::Float => ColorEditFlags::FLOAT,
        }
    }

    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::Uint8 => Self::Float,
            Self::Float => Self::Uint8,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Uint8 => "0..255",
            Self::Float => "0.00..1.00",
        }
    }
}

/// Color picker geometry (`PICKER_HUE_BAR` vs `PICKER_HUE_WHEEL`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorPickerMode {
    #[default]
    HueBar = 0,
    HueWheel = 1,
}

impl ColorPickerMode {
    #[inline]
    pub const fn from_flags(flags: ColorEditFlags) -> Self {
        if flags.contains(ColorEditFlags::PICKER_HUE_WHEEL) {
            Self::HueWheel
        } else {
            Self::HueBar
        }
    }

    #[inline]
    pub const fn flag(self) -> ColorEditFlags {
        match self {
            Self::HueBar => ColorEditFlags::PICKER_HUE_BAR,
            Self::HueWheel => ColorEditFlags::PICKER_HUE_WHEEL,
        }
    }

    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::HueBar => Self::HueWheel,
            Self::HueWheel => Self::HueBar,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::HueBar => "Hue Bar",
            Self::HueWheel => "Hue Wheel",
        }
    }
}

/// Input/output color space (`INPUT_RGB` vs `INPUT_HSV`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorInputMode {
    #[default]
    Rgb = 0,
    Hsv = 1,
}

impl ColorInputMode {
    #[inline]
    pub const fn from_flags(flags: ColorEditFlags) -> Self {
        if flags.contains(ColorEditFlags::INPUT_RGB) {
            Self::Rgb
        } else if flags.contains(ColorEditFlags::INPUT_HSV) {
            Self::Hsv
        } else {
            Self::Rgb
        }
    }

    #[inline]
    pub const fn flag(self) -> ColorEditFlags {
        match self {
            Self::Rgb => ColorEditFlags::INPUT_RGB,
            Self::Hsv => ColorEditFlags::INPUT_HSV,
        }
    }

    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::Rgb => Self::Hsv,
            Self::Hsv => Self::Rgb,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Hsv => "HSV",
        }
    }
}

/// Resolved swatch alpha preview mode for `color_button` / `color_edit*`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColorAlphaPreviewMode {
    /// Draw translucent swatch over a 2-tone checkerboard (default in RimGui).
    #[default]
    Checkerboard = 0,
    /// Left half opaque RGB, right half translucent over checkerboard.
    Half = 1,
    /// Ignore alpha when drawing the swatch (render solid RGB).
    Opaque = 2,
    /// Blend directly over the widget background with no checkerboard.
    NoBg = 3,
}

impl ColorAlphaPreviewMode {
    /// Resolves preview mode from `flags`. `NO_ALPHA` forces [`Self::Opaque`].
    #[inline]
    pub const fn from_flags(flags: ColorEditFlags) -> Self {
        if flags.contains(ColorEditFlags::NO_ALPHA) || flags.contains(ColorEditFlags::ALPHA_OPAQUE) {
            Self::Opaque
        } else if flags.contains(ColorEditFlags::ALPHA_NO_BG) {
            Self::NoBg
        } else if flags.contains(ColorEditFlags::ALPHA_PREVIEW_HALF) {
            Self::Half
        } else {
            Self::Checkerboard
        }
    }

    #[inline]
    pub const fn flag(self) -> ColorEditFlags {
        match self {
            Self::Checkerboard => ColorEditFlags::NONE,
            Self::Half => ColorEditFlags::ALPHA_PREVIEW_HALF,
            Self::Opaque => ColorEditFlags::ALPHA_OPAQUE,
            Self::NoBg => ColorEditFlags::ALPHA_NO_BG,
        }
    }

    #[inline]
    pub const fn next(self) -> Self {
        match self {
            Self::Checkerboard => Self::Half,
            Self::Half => Self::Opaque,
            Self::Opaque => Self::NoBg,
            Self::NoBg => Self::Checkerboard,
        }
    }
}

/// Cycles the display mode bits inside `flags` forward (`RGB -> HSV -> Hex -> RGB`).
#[inline]
pub const fn cycle_color_display_mode(flags: ColorEditFlags) -> ColorEditFlags {
    flags.cycle_display_mode()
}

/// Cycles the display mode bits inside `flags` backward (`RGB -> Hex -> HSV -> RGB`).
#[inline]
pub const fn cycle_color_display_mode_prev(flags: ColorEditFlags) -> ColorEditFlags {
    flags.cycle_display_mode_prev()
}

/// Canonicalizes mutually exclusive mask groups so at most one bit is set in
/// each group (`Display`, `DataType`, `Picker`, `Input`, `AlphaPreview`).
#[inline]
pub const fn sanitize_color_edit_flags(flags: ColorEditFlags) -> ColorEditFlags {
    let mut out = flags.0;

    if (out & ColorEditFlags::DISPLAY_MASK.0) != 0 {
        let mode = ColorDisplayMode::from_flags(ColorEditFlags(out));
        out = (out & !ColorEditFlags::DISPLAY_MASK.0) | mode.flag().0;
    }

    if (out & ColorEditFlags::DATA_TYPE_MASK.0) != 0 {
        let dt = ColorDataType::from_flags(ColorEditFlags(out));
        out = (out & !ColorEditFlags::DATA_TYPE_MASK.0) | dt.flag().0;
    }

    if (out & ColorEditFlags::PICKER_MASK.0) != 0 {
        let pm = ColorPickerMode::from_flags(ColorEditFlags(out));
        out = (out & !ColorEditFlags::PICKER_MASK.0) | pm.flag().0;
    }

    if (out & ColorEditFlags::INPUT_MASK.0) != 0 {
        let im = ColorInputMode::from_flags(ColorEditFlags(out));
        out = (out & !ColorEditFlags::INPUT_MASK.0) | im.flag().0;
    }

    if (out & ColorEditFlags::ALPHA_PREVIEW_MASK.0) != 0 {
        let ap = if (out & ColorEditFlags::ALPHA_OPAQUE.0) != 0 {
            ColorEditFlags::ALPHA_OPAQUE.0
        } else if (out & ColorEditFlags::ALPHA_NO_BG.0) != 0 {
            ColorEditFlags::ALPHA_NO_BG.0
        } else if (out & ColorEditFlags::ALPHA_PREVIEW_HALF.0) != 0 {
            ColorEditFlags::ALPHA_PREVIEW_HALF.0
        } else {
            ColorEditFlags::ALPHA_PREVIEW.0
        };
        out = (out & !ColorEditFlags::ALPHA_PREVIEW_MASK.0) | ap;
    }

    ColorEditFlags(out)
}

/// Normalizes a `SetColorEditOptions` value by filling any unset option group
/// from [`ColorEditFlags::DEFAULT_OPTIONS`], matching Dear ImGui.
#[inline]
pub const fn normalize_color_edit_options(options: ColorEditFlags) -> ColorEditFlags {
    let mut out = options.0;
    let defaults = ColorEditFlags::DEFAULT_OPTIONS.0;

    if (out & ColorEditFlags::DISPLAY_MASK.0) == 0 {
        out |= defaults & ColorEditFlags::DISPLAY_MASK.0;
    }
    if (out & ColorEditFlags::DATA_TYPE_MASK.0) == 0 {
        out |= defaults & ColorEditFlags::DATA_TYPE_MASK.0;
    }
    if (out & ColorEditFlags::PICKER_MASK.0) == 0 {
        out |= defaults & ColorEditFlags::PICKER_MASK.0;
    }
    if (out & ColorEditFlags::INPUT_MASK.0) == 0 {
        out |= defaults & ColorEditFlags::INPUT_MASK.0;
    }

    sanitize_color_edit_flags(ColorEditFlags(out))
}

/// Merges per-widget `flags` with persistent `user_options` (e.g.
/// `g.ColorEditOptions`), matching Dear ImGui's flag resolution in
/// `ColorEdit4` / `ColorPicker4`.
#[inline]
pub const fn resolve_color_edit_flags(
    flags: ColorEditFlags,
    user_options: ColorEditFlags,
) -> ColorEditFlags {
    let opts = normalize_color_edit_options(user_options).0;
    let mut out = flags.0;

    if (out & ColorEditFlags::DISPLAY_MASK.0) == 0 {
        out |= opts & ColorEditFlags::DISPLAY_MASK.0;
    }
    if (out & ColorEditFlags::DATA_TYPE_MASK.0) == 0 {
        out |= opts & ColorEditFlags::DATA_TYPE_MASK.0;
    }
    if (out & ColorEditFlags::PICKER_MASK.0) == 0 {
        out |= opts & ColorEditFlags::PICKER_MASK.0;
    }
    if (out & ColorEditFlags::INPUT_MASK.0) == 0 {
        out |= opts & ColorEditFlags::INPUT_MASK.0;
    }
    if (out & ColorEditFlags::ALPHA_PREVIEW_MASK.0) == 0 {
        out |= opts & ColorEditFlags::ALPHA_PREVIEW_MASK.0;
    }

    let other_opts = !(ColorEditFlags::DISPLAY_MASK.0
        | ColorEditFlags::DATA_TYPE_MASK.0
        | ColorEditFlags::PICKER_MASK.0
        | ColorEditFlags::INPUT_MASK.0
        | ColorEditFlags::ALPHA_PREVIEW_MASK.0);
    out |= opts & other_opts;

    sanitize_color_edit_flags(ColorEditFlags(out))
}

// ---------------------------------------------------------------------------
// Luminance & contrast helpers (BT.601, BT.709, WCAG 2.1)
// ---------------------------------------------------------------------------

/// WCAG 2.1 minimum contrast ratio for normal-sized text (AA).
pub const WCAG_AA_NORMAL: f32 = 4.5;
/// WCAG 2.1 minimum contrast ratio for large text (AA).
pub const WCAG_AA_LARGE: f32 = 3.0;
/// WCAG 2.1 enhanced contrast ratio for normal-sized text (AAA).
pub const WCAG_AAA_NORMAL: f32 = 7.0;
/// WCAG 2.1 enhanced contrast ratio for large text (AAA).
pub const WCAG_AAA_LARGE: f32 = 4.5;

#[inline]
fn f32_to_u8_sat(f: f32) -> u8 {
    if f.is_nan() {
        0
    } else {
        (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    }
}

/// Converts a single sRGB channel to linear light (IEC 61966-2-1).
/// Negative or NaN inputs clamp to `0.0`; HDR values `> 1.0` continue along the curve.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c.is_nan() || c <= 0.0 {
        0.0
    } else if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Converts a single linear-light channel to sRGB (IEC 61966-2-1).
/// Negative or NaN inputs clamp to `0.0`; HDR values `> 1.0` continue along the curve.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c.is_nan() || c <= 0.0 {
        0.0
    } else if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// ITU-R BT.601 perceived luma (`0.299 R + 0.587 G + 0.114 B`).
/// Matches the fast luma calculation used by RimGui's `progress_bar_ex`.
#[inline]
pub fn luminance_bt601(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// ITU-R BT.601 perceived luma on a packed `IM_COL32` color in `[0.0, 255.0]`.
#[inline]
pub fn luminance_bt601_u8(col: Color) -> f32 {
    let raw = col.to_u32();
    luminance_bt601(
        im_col32_r(raw) as f32,
        im_col32_g(raw) as f32,
        im_col32_b(raw) as f32,
    )
}

/// ITU-R BT.601 perceived luma on a packed `IM_COL32` color normalized to `[0.0, 1.0]`.
#[inline]
pub fn luminance_bt601_u32(col: u32) -> f32 {
    luminance_bt601_u8(Color(col)) * (1.0 / 255.0)
}

/// Linear-light ITU-R BT.709 luminance (`0.2126 R + 0.7152 G + 0.0722 B`).
#[inline]
pub fn luminance_bt709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// WCAG 2.1 relative luminance from sRGB `[0.0, 1.0]` components.
#[inline]
pub fn relative_luminance(r: f32, g: f32, b: f32) -> f32 {
    luminance_bt709(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))
}

/// WCAG 2.1 relative luminance of a [`Vec4`] sRGB color (alpha ignored).
#[inline]
pub fn relative_luminance_vec4(col: Vec4) -> f32 {
    relative_luminance(col.x, col.y, col.z)
}

/// WCAG 2.1 relative luminance of a packed sRGB [`Color`] (alpha ignored).
#[inline]
pub fn relative_luminance_color(col: Color) -> f32 {
    relative_luminance_vec4(col.to_vec4())
}

/// WCAG 2.1 contrast ratio between two relative luminances (`1.0..=21.0`).
#[inline]
pub fn contrast_ratio(l1: f32, l2: f32) -> f32 {
    let a = if l1.is_nan() { 0.0 } else { l1.max(0.0) };
    let b = if l2.is_nan() { 0.0 } else { l2.max(0.0) };
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    (hi + 0.05) / (lo + 0.05)
}

/// WCAG 2.1 contrast ratio between two sRGB [`Vec4`] colors (alpha ignored).
#[inline]
pub fn color_contrast_ratio(a: Vec4, b: Vec4) -> f32 {
    contrast_ratio(relative_luminance_vec4(a), relative_luminance_vec4(b))
}

/// WCAG 2.1 contrast ratio between two packed sRGB [`Color`] values (alpha ignored).
#[inline]
pub fn color_contrast_ratio_u32(a: Color, b: Color) -> f32 {
    contrast_ratio(relative_luminance_color(a), relative_luminance_color(b))
}

/// Returns `true` when `fg` against `bg` meets WCAG 2.1 AA for normal text (`>= 4.5`).
#[inline]
pub fn meets_wcag_aa(fg: Vec4, bg: Vec4) -> bool {
    color_contrast_ratio(fg, bg) >= WCAG_AA_NORMAL
}

/// Returns `true` when `fg` against `bg` meets WCAG 2.1 AA for large text (`>= 3.0`).
#[inline]
pub fn meets_wcag_aa_large(fg: Vec4, bg: Vec4) -> bool {
    color_contrast_ratio(fg, bg) >= WCAG_AA_LARGE
}

/// Returns `true` when `fg` against `bg` meets WCAG 2.1 AAA for normal text (`>= 7.0`).
#[inline]
pub fn meets_wcag_aaa(fg: Vec4, bg: Vec4) -> bool {
    color_contrast_ratio(fg, bg) >= WCAG_AAA_NORMAL
}

/// Returns `true` when an sRGB color in `[0.0, 1.0]` is perceptually light
/// (`BT.601 luma > 0.5`).
#[inline]
pub fn is_light_color(r: f32, g: f32, b: f32) -> bool {
    luminance_bt601(r, g, b) > 0.5
}

/// Returns `true` when light text should receive a dark drop shadow for legibility,
/// matching RimGui's `progress_bar_ex` threshold (`BT.601 luma > 128.0`).
#[inline]
pub fn needs_dark_text_shadow(text_col: u32) -> bool {
    luminance_bt601_u8(Color(text_col)) > 128.0
}

/// Picks [`Color::BLACK`] or [`Color::WHITE`] maximizing WCAG 2.1 contrast ratio
/// against background `bg`.
#[inline]
pub fn contrasting_bw(bg: Vec4) -> Color {
    let l_bg = relative_luminance_vec4(bg);
    let c_black = contrast_ratio(l_bg, 0.0);
    let c_white = contrast_ratio(1.0, l_bg);
    if c_black >= c_white {
        Color::BLACK
    } else {
        Color::WHITE
    }
}

/// Fast BT.601 black/white foreground selector for packed `IM_COL32` backgrounds.
#[inline]
pub fn contrasting_bw_bt601(bg: Color) -> Color {
    if luminance_bt601_u8(bg) > 128.0 {
        Color::BLACK
    } else {
        Color::WHITE
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation color formatting & ColorTooltip
// ---------------------------------------------------------------------------

/// Converts `col` from HSV to RGB if `INPUT_HSV` is set, otherwise returns `col` unchanged.
#[inline]
pub fn color_to_rgb_if_hsv(col: [f32; 4], flags: ColorEditFlags) -> [f32; 4] {
    if flags.contains(ColorEditFlags::INPUT_HSV) {
        let (r, g, b) = hsv_to_rgb(col[0], col[1], col[2]);
        [r, g, b, col[3]]
    } else {
        col
    }
}

/// Formats `col` as uppercase `#RRGGBB` (when `NO_ALPHA`) or `#RRGGBBAA`
/// into a fixed-capacity [`StackFmt`] buffer with zero heap allocation.
pub fn format_color_hex<const N: usize>(
    out: &mut StackFmt<N>,
    col: [f32; 4],
    flags: ColorEditFlags,
) -> core::fmt::Result {
    let rgb = color_to_rgb_if_hsv(col, flags);
    let r = f32_to_u8_sat(rgb[0]);
    let g = f32_to_u8_sat(rgb[1]);
    let b = f32_to_u8_sat(rgb[2]);
    if flags.has_alpha() {
        let a = f32_to_u8_sat(rgb[3]);
        write!(out, "#{r:02X}{g:02X}{b:02X}{a:02X}")
    } else {
        write!(out, "#{r:02X}{g:02X}{b:02X}")
    }
}

/// Formats color components according to `flags`' active [`ColorDisplayMode`]
/// (`RGB`, `HSV`, or `Hex`) and [`ColorDataType`] (`UINT8` or `FLOAT`).
/// Zero heap allocations.
pub fn format_color_components<const N: usize>(
    out: &mut StackFmt<N>,
    col: [f32; 4],
    flags: ColorEditFlags,
) -> core::fmt::Result {
    let alpha = flags.has_alpha();
    match flags.display_mode() {
        ColorDisplayMode::Hex => format_color_hex(out, col, flags),
        ColorDisplayMode::Rgb => {
            let rgb = color_to_rgb_if_hsv(col, flags);
            match flags.data_type() {
                ColorDataType::Uint8 => {
                    let r = f32_to_u8_sat(rgb[0]);
                    let g = f32_to_u8_sat(rgb[1]);
                    let b = f32_to_u8_sat(rgb[2]);
                    if alpha {
                        let a = f32_to_u8_sat(rgb[3]);
                        write!(out, "R:{r}, G:{g}, B:{b}, A:{a}")
                    } else {
                        write!(out, "R:{r}, G:{g}, B:{b}")
                    }
                }
                ColorDataType::Float => {
                    if alpha {
                        write!(
                            out,
                            "R:{:.3}, G:{:.3}, B:{:.3}, A:{:.3}",
                            rgb[0], rgb[1], rgb[2], rgb[3]
                        )
                    } else {
                        write!(out, "R:{:.3}, G:{:.3}, B:{:.3}", rgb[0], rgb[1], rgb[2])
                    }
                }
            }
        }
        ColorDisplayMode::Hsv => {
            let (h, s, v) = if flags.contains(ColorEditFlags::INPUT_HSV) {
                (col[0], col[1], col[2])
            } else {
                rgb_to_hsv(col[0], col[1], col[2])
            };
            match flags.data_type() {
                ColorDataType::Uint8 => {
                    let h8 = f32_to_u8_sat(h);
                    let s8 = f32_to_u8_sat(s);
                    let v8 = f32_to_u8_sat(v);
                    if alpha {
                        let a8 = f32_to_u8_sat(col[3]);
                        write!(out, "H:{h8}, S:{s8}, V:{v8}, A:{a8}")
                    } else {
                        write!(out, "H:{h8}, S:{s8}, V:{v8}")
                    }
                }
                ColorDataType::Float => {
                    if alpha {
                        write!(
                            out,
                            "H:{h:.3}, S:{s:.3}, V:{v:.3}, A:{:.3}",
                            col[3]
                        )
                    } else {
                        write!(out, "H:{h:.3}, S:{s:.3}, V:{v:.3}")
                    }
                }
            }
        }
    }
}

/// Formats Dear ImGui's `ColorTooltip` text into a caller-supplied [`StackFmt`].
///
/// Output format (when `NO_TOOLTIP` is not set):
/// ```text
/// <optional visible label>
/// #RRGGBBAA
/// R:r, G:g, B:b, A:a
/// (rf, gf, bf, af)
/// ```
/// Omits the alpha channel when [`ColorEditFlags::NO_ALPHA`] is set.
#[inline]
pub fn format_color_tooltip<const N: usize>(
    out: &mut StackFmt<N>,
    text: &str,
    col: [f32; 4],
    flags: ColorEditFlags,
) -> core::fmt::Result {
    format_color_tooltip_ex(out, text, col, flags, false)
}

/// Extended `ColorTooltip` text formatter with optional HSV line
/// (`H:h, S:s, V:v`). Zero heap allocations.
pub fn format_color_tooltip_ex<const N: usize>(
    out: &mut StackFmt<N>,
    text: &str,
    col: [f32; 4],
    flags: ColorEditFlags,
    include_hsv: bool,
) -> core::fmt::Result {
    if flags.contains(ColorEditFlags::NO_TOOLTIP) {
        return Ok(());
    }

    let visible = find_rendered_text_end(text);
    if !visible.is_empty() {
        writeln!(out, "{visible}")?;
    }

    let rgb = color_to_rgb_if_hsv(col, flags);
    let r = f32_to_u8_sat(rgb[0]);
    let g = f32_to_u8_sat(rgb[1]);
    let b = f32_to_u8_sat(rgb[2]);
    let alpha = flags.has_alpha();

    if alpha {
        let a = f32_to_u8_sat(rgb[3]);
        write!(
            out,
            "#{r:02X}{g:02X}{b:02X}{a:02X}\nR:{r}, G:{g}, B:{b}, A:{a}\n({:.3}, {:.3}, {:.3}, {:.3})",
            rgb[0], rgb[1], rgb[2], rgb[3]
        )?;
    } else {
        write!(
            out,
            "#{r:02X}{g:02X}{b:02X}\nR:{r}, G:{g}, B:{b}\n({:.3}, {:.3}, {:.3})",
            rgb[0], rgb[1], rgb[2]
        )?;
    }

    if include_hsv {
        let (h, s, v) = if flags.contains(ColorEditFlags::INPUT_HSV) {
            (col[0], col[1], col[2])
        } else {
            rgb_to_hsv(rgb[0], rgb[1], rgb[2])
        };
        write!(
            out,
            "\nH:{}, S:{}, V:{}",
            f32_to_u8_sat(h),
            f32_to_u8_sat(s),
            f32_to_u8_sat(v)
        )?;
    }

    Ok(())
}

/// Renders Dear ImGui's color tooltip window (`ImGui::ColorTooltip`).
/// Does nothing when [`ColorEditFlags::NO_TOOLTIP`] is set.
#[inline]
pub fn color_tooltip(ctx: &mut Context, text: &str, col: [f32; 4], flags: ColorEditFlags) {
    color_tooltip_ex(ctx, text, col, flags, true);
}

/// Extended `color_tooltip` with optional preview swatch and automatic HSV
/// readout when [`ColorEditFlags::DISPLAY_HSV`] is set.
pub fn color_tooltip_ex(
    ctx: &mut Context,
    text: &str,
    col: [f32; 4],
    flags: ColorEditFlags,
    show_swatch: bool,
) {
    if flags.contains(ColorEditFlags::NO_TOOLTIP) {
        return;
    }
    if !begin_tooltip(ctx) {
        return;
    }

    let visible = find_rendered_text_end(text);
    if !visible.is_empty() {
        text_unformatted(ctx, visible);
        separator(ctx);
    }

    if show_swatch {
        let mut preview = color_to_rgb_if_hsv(col, flags);
        if !flags.has_alpha() || flags.alpha_preview_mode() == ColorAlphaPreviewMode::Opaque {
            preview[3] = 1.0;
        }
        let sz = ctx.get_frame_height() * 2.0;
        let _ = color_button(ctx, "##preview", preview, Vec2::splat(sz));
        let sp = ctx.style.item_spacing.x;
        ctx.same_line_ex(0.0, sp);
    }

    let mut body = StackFmt::<256>::new();
    let include_hsv = flags.contains(ColorEditFlags::DISPLAY_HSV);
    let _ = format_color_tooltip_ex(&mut body, "", col, flags, include_hsv);
    ctx.begin_group();
    text_unformatted(ctx, body.as_str());
    ctx.end_group();

    end_tooltip(ctx);
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_edit_flags_bit_positions_and_masks() {
        assert_eq!(ColorEditFlags::NONE.bits(), 0);
        assert_eq!(ColorEditFlags::NO_ALPHA.bits(), 1 << 1);
        assert_eq!(ColorEditFlags::NO_PICKER.bits(), 1 << 2);
        assert_eq!(ColorEditFlags::NO_OPTIONS.bits(), 1 << 3);
        assert_eq!(ColorEditFlags::NO_SMALL_PREVIEW.bits(), 1 << 4);
        assert_eq!(ColorEditFlags::NO_INPUTS.bits(), 1 << 5);
        assert_eq!(ColorEditFlags::NO_TOOLTIP.bits(), 1 << 6);
        assert_eq!(ColorEditFlags::NO_LABEL.bits(), 1 << 7);
        assert_eq!(ColorEditFlags::NO_SIDE_PREVIEW.bits(), 1 << 8);
        assert_eq!(ColorEditFlags::NO_DRAG_DROP.bits(), 1 << 9);
        assert_eq!(ColorEditFlags::NO_BORDER.bits(), 1 << 10);
        assert_eq!(ColorEditFlags::ALPHA_OPAQUE.bits(), 1 << 11);
        assert_eq!(ColorEditFlags::ALPHA_NO_BG.bits(), 1 << 12);
        assert_eq!(ColorEditFlags::ALPHA_PREVIEW_HALF.bits(), 1 << 13);
        assert_eq!(ColorEditFlags::ALPHA_BAR.bits(), 1 << 16);
        assert_eq!(ColorEditFlags::ALPHA_PREVIEW.bits(), 1 << 17);
        assert_eq!(ColorEditFlags::HDR.bits(), 1 << 19);
        assert_eq!(ColorEditFlags::DISPLAY_RGB.bits(), 1 << 20);
        assert_eq!(ColorEditFlags::DISPLAY_HSV.bits(), 1 << 21);
        assert_eq!(ColorEditFlags::DISPLAY_HEX.bits(), 1 << 22);
        assert_eq!(ColorEditFlags::UINT8.bits(), 1 << 23);
        assert_eq!(ColorEditFlags::FLOAT.bits(), 1 << 24);
        assert_eq!(ColorEditFlags::PICKER_HUE_BAR.bits(), 1 << 25);
        assert_eq!(ColorEditFlags::PICKER_HUE_WHEEL.bits(), 1 << 26);
        assert_eq!(ColorEditFlags::INPUT_RGB.bits(), 1 << 27);
        assert_eq!(ColorEditFlags::INPUT_HSV.bits(), 1 << 28);

        assert!(ColorEditFlags::DEFAULT_OPTIONS.contains(ColorEditFlags::UINT8));
        assert!(ColorEditFlags::DEFAULT_OPTIONS.contains(ColorEditFlags::DISPLAY_RGB));
        assert!(ColorEditFlags::DEFAULT_OPTIONS.contains(ColorEditFlags::INPUT_RGB));
        assert!(ColorEditFlags::DEFAULT_OPTIONS.contains(ColorEditFlags::PICKER_HUE_BAR));

        // Masks are disjoint.
        assert_eq!(
            (ColorEditFlags::DISPLAY_MASK & ColorEditFlags::DATA_TYPE_MASK).bits(),
            0
        );
        assert_eq!(
            (ColorEditFlags::PICKER_MASK & ColorEditFlags::INPUT_MASK).bits(),
            0
        );
        assert_eq!(
            (ColorEditFlags::ALPHA_MASK & ColorEditFlags::DISPLAY_MASK).bits(),
            0
        );
    }

    #[test]
    fn display_mode_cycling_round_trips() {
        let base = ColorEditFlags::NO_ALPHA | ColorEditFlags::FLOAT | ColorEditFlags::DISPLAY_RGB;
        assert_eq!(base.display_mode(), ColorDisplayMode::Rgb);

        let hsv = cycle_color_display_mode(base);
        assert_eq!(hsv.display_mode(), ColorDisplayMode::Hsv);
        assert!(hsv.contains(ColorEditFlags::NO_ALPHA | ColorEditFlags::FLOAT));
        assert!(!hsv.contains(ColorEditFlags::DISPLAY_RGB));
        assert!(hsv.contains(ColorEditFlags::DISPLAY_HSV));

        let hex = cycle_color_display_mode(hsv);
        assert_eq!(hex.display_mode(), ColorDisplayMode::Hex);
        assert!(!hex.contains(ColorEditFlags::DISPLAY_HSV));

        let back = cycle_color_display_mode(hex);
        assert_eq!(back, base);

        assert_eq!(cycle_color_display_mode_prev(base), hex);
        assert_eq!(cycle_color_display_mode_prev(hex), hsv);
        assert_eq!(cycle_color_display_mode_prev(hsv), base);
    }

    #[test]
    fn toggle_helpers_preserve_unrelated_flags() {
        let f = ColorEditFlags::HDR | ColorEditFlags::ALPHA_BAR | ColorEditFlags::UINT8;
        let f2 = f.toggle_data_type();
        assert_eq!(f2.data_type(), ColorDataType::Float);
        assert!(f2.is_hdr());
        assert!(f2.contains(ColorEditFlags::ALPHA_BAR));
        assert!(!f2.contains(ColorEditFlags::UINT8));
        assert_eq!(f2.toggle_data_type().data_type(), ColorDataType::Uint8);

        let p = ColorEditFlags::PICKER_HUE_BAR.toggle_picker_mode();
        assert_eq!(p.picker_mode(), ColorPickerMode::HueWheel);
        assert_eq!(p.toggle_picker_mode().picker_mode(), ColorPickerMode::HueBar);

        let i = ColorEditFlags::INPUT_RGB.toggle_input_mode();
        assert_eq!(i.input_mode(), ColorInputMode::Hsv);
        assert_eq!(i.toggle_input_mode().input_mode(), ColorInputMode::Rgb);
    }

    #[test]
    fn alpha_preview_mode_resolution_and_cycle() {
        assert_eq!(
            ColorEditFlags::NONE.alpha_preview_mode(),
            ColorAlphaPreviewMode::Checkerboard
        );
        assert_eq!(
            ColorEditFlags::ALPHA_PREVIEW_HALF.alpha_preview_mode(),
            ColorAlphaPreviewMode::Half
        );
        assert_eq!(
            ColorEditFlags::ALPHA_OPAQUE.alpha_preview_mode(),
            ColorAlphaPreviewMode::Opaque
        );
        assert_eq!(
            ColorEditFlags::ALPHA_NO_BG.alpha_preview_mode(),
            ColorAlphaPreviewMode::NoBg
        );
        // NO_ALPHA overrides preview flags.
        assert_eq!(
            (ColorEditFlags::NO_ALPHA | ColorEditFlags::ALPHA_NO_BG).alpha_preview_mode(),
            ColorAlphaPreviewMode::Opaque
        );

        let f = ColorEditFlags::NONE
            .cycle_alpha_preview_mode();
        assert_eq!(f.alpha_preview_mode(), ColorAlphaPreviewMode::Half);
        let f = f.cycle_alpha_preview_mode();
        assert_eq!(f.alpha_preview_mode(), ColorAlphaPreviewMode::Opaque);
        let f = f.cycle_alpha_preview_mode();
        assert_eq!(f.alpha_preview_mode(), ColorAlphaPreviewMode::NoBg);
        let f = f.cycle_alpha_preview_mode();
        assert_eq!(f.alpha_preview_mode(), ColorAlphaPreviewMode::Checkerboard);
    }

    #[test]
    fn normalize_and_resolve_options_preserve_explicit_overrides() {
        let user = ColorEditFlags::FLOAT | ColorEditFlags::PICKER_HUE_WHEEL | ColorEditFlags::ALPHA_NO_BG;
        let normalized = normalize_color_edit_options(user);
        assert_eq!(normalized.data_type(), ColorDataType::Float);
        assert_eq!(normalized.picker_mode(), ColorPickerMode::HueWheel);
        assert_eq!(normalized.display_mode(), ColorDisplayMode::Rgb);
        assert_eq!(normalized.input_mode(), ColorInputMode::Rgb);

        let widget = ColorEditFlags::DISPLAY_HEX | ColorEditFlags::ALPHA_OPAQUE;
        let resolved = resolve_color_edit_flags(widget, user);
        assert_eq!(resolved.display_mode(), ColorDisplayMode::Hex);
        assert_eq!(resolved.data_type(), ColorDataType::Float);
        assert_eq!(resolved.picker_mode(), ColorPickerMode::HueWheel);
        // Explicit ALPHA_OPAQUE is not overwritten by user's ALPHA_NO_BG.
        assert_eq!(resolved.alpha_preview_mode(), ColorAlphaPreviewMode::Opaque);
        assert!(!resolved.contains(ColorEditFlags::ALPHA_NO_BG));

        // Multiple bits in one group collapse cleanly.
        let messy = ColorEditFlags::DISPLAY_HSV | ColorEditFlags::DISPLAY_HEX | ColorEditFlags::INPUT_RGB | ColorEditFlags::INPUT_HSV;
        let clean = sanitize_color_edit_flags(messy);
        assert_eq!(clean.bits() & ColorEditFlags::DISPLAY_MASK.bits(), ColorEditFlags::DISPLAY_HSV.bits());
        assert_eq!(clean.bits() & ColorEditFlags::INPUT_MASK.bits(), ColorEditFlags::INPUT_RGB.bits());
    }

    #[test]
    fn luminance_and_wcag_contrast() {
        // Black vs white contrast is exact 21:1.
        let ratio_bw = color_contrast_ratio(Vec4::new(0.0, 0.0, 0.0, 1.0), Vec4::ONE);
        assert!((ratio_bw - 21.0).abs() < 1e-4);
        assert!(meets_wcag_aaa(Vec4::new(0.0, 0.0, 0.0, 1.0), Vec4::ONE));
        assert!(meets_wcag_aa(Vec4::new(0.0, 0.0, 0.0, 1.0), Vec4::ONE));
        assert!(meets_wcag_aa_large(Vec4::new(0.0, 0.0, 0.0, 1.0), Vec4::ONE));

        // Identical colors have contrast 1:1.
        let mid = Vec4::new(0.5, 0.5, 0.5, 1.0);
        assert!((color_contrast_ratio(mid, mid) - 1.0).abs() < 1e-6);
        assert!(!meets_wcag_aa_large(mid, mid));

        // sRGB round-trip.
        for &v in &[0.0_f32, 0.01, 0.04045, 0.2, 0.5, 0.8, 1.0] {
            let rt = linear_to_srgb(srgb_to_linear(v));
            assert!((rt - v).abs() < 1e-5, "sRGB round-trip failed for {v}: {rt}");
        }
        assert_eq!(srgb_to_linear(-1.0), 0.0);
        assert_eq!(srgb_to_linear(f32::NAN), 0.0);
        assert_eq!(linear_to_srgb(-0.5), 0.0);
        assert_eq!(linear_to_srgb(f32::NAN), 0.0);

        // Foreground picker & drop shadow threshold.
        assert_eq!(contrasting_bw(Vec4::new(0.0, 0.0, 0.0, 1.0)), Color::WHITE);
        assert_eq!(contrasting_bw(Vec4::ONE), Color::BLACK);
        assert_eq!(contrasting_bw_bt601(Color::BLACK), Color::WHITE);
        assert_eq!(contrasting_bw_bt601(Color::WHITE), Color::BLACK);
        assert!(needs_dark_text_shadow(Color::WHITE.to_u32()));
        assert!(!needs_dark_text_shadow(Color::BLACK.to_u32()));
        assert!(is_light_color(1.0, 1.0, 0.0));
        assert!(!is_light_color(0.0, 0.0, 1.0));
        assert!((luminance_bt601_u32(Color::WHITE.to_u32()) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn format_color_hex_and_components() {
        let mut buf = StackFmt::<128>::new();
        let col = [1.0, 0.5, 0.0, 1.0];

        format_color_hex(&mut buf, col, ColorEditFlags::NONE).unwrap();
        assert_eq!(buf.as_str(), "#FF8000FF");

        buf.clear();
        format_color_hex(&mut buf, col, ColorEditFlags::NO_ALPHA).unwrap();
        assert_eq!(buf.as_str(), "#FF8000");

        buf.clear();
        format_color_components(&mut buf, col, ColorEditFlags::DISPLAY_RGB | ColorEditFlags::UINT8).unwrap();
        assert_eq!(buf.as_str(), "R:255, G:128, B:0, A:255");

        buf.clear();
        format_color_components(
            &mut buf,
            col,
            ColorEditFlags::DISPLAY_RGB | ColorEditFlags::FLOAT | ColorEditFlags::NO_ALPHA,
        )
        .unwrap();
        assert_eq!(buf.as_str(), "R:1.000, G:0.500, B:0.000");

        buf.clear();
        format_color_components(
            &mut buf,
            [0.0, 1.0, 1.0, 0.5],
            ColorEditFlags::DISPLAY_HSV | ColorEditFlags::INPUT_HSV | ColorEditFlags::UINT8,
        )
        .unwrap();
        assert_eq!(buf.as_str(), "H:0, S:255, V:255, A:128");

        buf.clear();
        format_color_components(
            &mut buf,
            [0.0, 1.0, 1.0, 1.0],
            ColorEditFlags::DISPLAY_HEX | ColorEditFlags::INPUT_HSV | ColorEditFlags::NO_ALPHA,
        )
        .unwrap();
        assert_eq!(buf.as_str(), "#FF0000");
    }

    #[test]
    fn format_color_tooltip_matches_imgui_format() {
        let mut buf = StackFmt::<256>::new();
        let col = [1.0, 0.0, 0.5, 0.5];

        format_color_tooltip(&mut buf, "Tint##hidden", col, ColorEditFlags::NONE).unwrap();
        assert_eq!(
            buf.as_str(),
            "Tint\n#FF008080\nR:255, G:0, B:128, A:128\n(1.000, 0.000, 0.500, 0.500)"
        );

        buf.clear();
        format_color_tooltip(&mut buf, "", col, ColorEditFlags::NO_ALPHA).unwrap();
        assert_eq!(
            buf.as_str(),
            "#FF0080\nR:255, G:0, B:128\n(1.000, 0.000, 0.500)"
        );

        buf.clear();
        format_color_tooltip(&mut buf, "Ignored", col, ColorEditFlags::NO_TOOLTIP).unwrap();
        assert!(buf.is_empty());

        // INPUT_HSV converts to RGB before formatting, and optional HSV line appends.
        buf.clear();
        format_color_tooltip_ex(
            &mut buf,
            "",
            [0.0, 1.0, 1.0, 1.0],
            ColorEditFlags::INPUT_HSV | ColorEditFlags::NO_ALPHA,
            true,
        )
        .unwrap();
        assert_eq!(
            buf.as_str(),
            "#FF0000\nR:255, G:0, B:0\n(1.000, 0.000, 0.000)\nH:0, S:255, V:255"
        );

        // Out-of-range and NaN components saturate safely for hex/u8 display.
        buf.clear();
        format_color_hex(&mut buf, [2.0, -0.5, f32::NAN, 1.5], ColorEditFlags::NONE).unwrap();
        assert_eq!(buf.as_str(), "#FF0000FF");
    }
}

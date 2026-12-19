// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! UTF-8-aware, zero-allocation port of Dear ImGui's text measurement, word
//! wrapping, clipped rendering, and ellipsis truncation routines:
//!
//! - `ImFont::CalcTextSizeA` -> [`calc_text_size_a`], [`calc_text_size_a_ex`]
//! - `ImFont::CalcWordWrapPositionA` -> [`calc_word_wrap_position_a`], [`calc_word_wrap_position_a_ex`]
//! - `ImFont::RenderText` -> [`render_text_font`]
//! - `ImGui::RenderText` -> [`render_text`], [`render_text_ex`]
//! - `ImGui::RenderTextClipped` / `RenderTextClippedEx` -> [`render_text_clipped`], [`render_text_clipped_ex`]
//! - `ImGui::RenderTextWrapped` -> [`render_text_wrapped`]
//! - `ImGui::RenderTextEllipsis` -> [`render_text_ellipsis`], [`render_text_ellipsis_ctx`]
//!
//! Source references: `imgui_draw.cpp` and `imgui_widgets.cpp`.
//!
//! All routines operate directly on borrowed `&str` slices and existing
//! [`FontAtlas`] / [`DrawList`] buffers with zero heap allocations and no
//! `unsafe` code. Non-breaking spaces (`\u{00A0}`) are intentionally preserved
//! as unbreakable glue so Polish single-letter conjunctions and prepositions
//! (e.g. `w\u{00A0}domu`, `i\u{00A0}kota`, `z\u{00A0}nami`) stay attached to
//! the following word.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::draw::{DrawList, FontAtlas};
use crate::types::{Col, IM_COL32_A_MASK, Rect, Vec2, find_rendered_text_end};

/// Default ASCII ellipsis suffix used by [`render_text_ellipsis_ctx`].
pub const DEFAULT_ELLIPSIS_STR: &str = "...";

/// Typographic single-glyph Unicode horizontal ellipsis (`U+2026`).
pub const UNICODE_ELLIPSIS_STR: &str = "\u{2026}";

// ---------------------------------------------------------------------------
// Flags, options & result types
// ---------------------------------------------------------------------------

define_flags! {
    /// Optional Unicode line-breaking extensions beyond Dear ImGui's default
    /// whitespace-only `CalcWordWrapPositionA` rules.
    pub struct WordWrapFlags(u32) {
        /// Strict Dear ImGui 1:1 behavior: break only at breakable blank
        /// characters ([`is_word_wrap_blank`]). Non-breaking spaces (`\u{00A0}`)
        /// are never split.
        const NONE = 0;
        /// Also permit breaking immediately after `-`, en-dash (`\u{2013}`),
        /// em-dash (`\u{2014}`), and soft hyphen (`\u{00AD}`).
        const BREAK_AFTER_HYPHEN = 1 << 0;
        /// Also permit breaking at zero-width space (`\u{200B}`).
        const BREAK_ZERO_WIDTH_SPACE = 1 << 1;
        /// Also permit breaking between CJK ideographs, hiragana, katakana,
        /// and Hangul syllables.
        const BREAK_CJK = 1 << 2;
        /// Convenience mask enabling all Unicode-aware break opportunities.
        const UNICODE = (1 << 0) | (1 << 1) | (1 << 2);
    }
}

/// Output of [`calc_text_size_a`] and [`calc_text_size_a_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct CalcTextSizeResult {
    /// Measured bounding box `(width, height)` in pixels.
    pub size: Vec2,
    /// Byte index in the input `&str` where measurement stopped (equals
    /// `text.len()` when the entire string fit within `max_width`).
    /// Always lies on a valid UTF-8 character boundary.
    pub remaining: usize,
}

/// Parameters controlling low-level [`render_text_font`] rendering.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RenderTextOptions {
    /// Target font size in pixels. Values `<= 0.0` use `atlas.font_size`.
    pub size: f32,
    /// Horizontal wrap width in pixels. Values `<= 0.0` disable wrapping.
    pub wrap_width: f32,
    /// Scissor/cull rectangle in screen space.
    pub clip_rect: Rect,
    /// When `true`, clips partially overlapping glyph quads and interpolates
    /// their UVs on the CPU (matches `ImFont::RenderText`'s `cpu_fine_clip`).
    pub cpu_fine_clip: bool,
    /// When `true`, stops rendering at the first `##` / `###` marker via
    /// [`find_rendered_text_end`].
    pub hide_text_after_double_hash: bool,
    /// Optional Unicode word-breaking rules.
    pub wrap_flags: WordWrapFlags,
}

impl Default for RenderTextOptions {
    #[inline]
    fn default() -> Self {
        Self {
            size: 0.0,
            wrap_width: 0.0,
            clip_rect: Rect::FULLSCREEN,
            cpu_fine_clip: false,
            hide_text_after_double_hash: false,
            wrap_flags: WordWrapFlags::NONE,
        }
    }
}

impl RenderTextOptions {
    /// Builds options using `size`, `wrap_width`, and `clip_rect` with CPU
    /// fine clipping off and strict Dear ImGui word-wrapping rules.
    #[inline]
    pub const fn new(size: f32, wrap_width: f32, clip_rect: Rect) -> Self {
        Self {
            size,
            wrap_width,
            clip_rect,
            cpu_fine_clip: false,
            hide_text_after_double_hash: false,
            wrap_flags: WordWrapFlags::NONE,
        }
    }

    #[inline]
    pub const fn with_cpu_fine_clip(mut self, enabled: bool) -> Self {
        self.cpu_fine_clip = enabled;
        self
    }

    #[inline]
    pub const fn with_hide_hash(mut self, hide: bool) -> Self {
        self.hide_text_after_double_hash = hide;
        self
    }

    #[inline]
    pub const fn with_wrap_flags(mut self, flags: WordWrapFlags) -> Self {
        self.wrap_flags = flags;
        self
    }
}

/// Metrics returned by [`render_text_font`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct TextRenderMetrics {
    /// Number of visible glyph quads emitted into the [`DrawList`].
    pub glyphs_emitted: usize,
    /// Maximum pen X reached across all processed lines (before final cull).
    pub max_x: f32,
    /// Bottom Y coordinate of the last processed line.
    pub end_y: f32,
}

/// Result returned by [`render_text_ellipsis`] and [`render_text_ellipsis_ctx`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EllipsisResult {
    /// `true` when the text exceeded `ellipsis_max_x` and an ellipsis was drawn.
    pub truncated: bool,
    /// Byte offset inside the displayed text where prefix truncation occurred
    /// (equals the rendered line length when not truncated).
    /// Always lies on a valid UTF-8 character boundary.
    pub prefix_end: usize,
    /// Total rendered width including the ellipsis suffix (when truncated).
    pub rendered_width: f32,
    /// Measured width of the ellipsis string itself (`0.0` when not truncated).
    pub ellipsis_width: f32,
}

// ---------------------------------------------------------------------------
// Unicode & Polish character classification helpers
// ---------------------------------------------------------------------------

/// Returns `true` if `ch` is a breakable blank character matching Dear ImGui's
/// `ImCharIsBlankW` plus Unicode breakable spaces.
///
/// Intentionally returns `false` for non-breaking space (`\u{00A0}`) so
/// Polish orphan-prevention glue (`w\u{00A0}domu`, `i\u{00A0}ty`, etc.) is
/// never broken across lines.
#[inline]
pub const fn is_word_wrap_blank(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

/// Returns `true` for zero-width soft break markers (`\u{200B}`).
#[inline]
pub const fn is_zero_width_break(ch: char) -> bool {
    ch == '\u{200B}'
}

/// Returns `true` for hyphen/dash characters where breaking immediately after
/// the glyph is allowed when [`WordWrapFlags::BREAK_AFTER_HYPHEN`] is active.
#[inline]
pub const fn is_hyphen_break_char(ch: char) -> bool {
    matches!(ch, '-' | '\u{2013}' | '\u{2014}' | '\u{00AD}')
}

/// Returns `true` for common CJK ideographs, Hiragana, Katakana, and Hangul
/// syllables that may wrap between adjacent characters when
/// [`WordWrapFlags::BREAK_CJK`] is active.
#[inline]
pub const fn is_cjk_breakable(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
    )
}

/// Returns the unscaled horizontal advance of `ch` in `atlas`.
///
/// Zero-width break controls (`\u{200B}`, `\u{00AD}`) advance by `0.0` unless
/// explicitly populated with a glyph in `atlas`.
#[inline]
pub fn glyph_advance(atlas: &FontAtlas, ch: char) -> f32 {
    if let Some(g) = atlas.glyph(ch) {
        return g.advance_x;
    }
    if ch == '\u{200B}' || ch == '\u{00AD}' {
        return 0.0;
    }
    atlas.fallback_advance_x
}

/// Computes the scale multiplier converting `atlas.font_size` to `size`.
///
/// Guards against zero/non-finite `atlas.font_size` or `size`.
#[inline]
pub fn font_scale_for_size(atlas: &FontAtlas, size: f32) -> f32 {
    if size <= 0.0 || !size.is_finite() {
        return 1.0;
    }
    if atlas.font_size > 0.0 && atlas.font_size.is_finite() {
        size / atlas.font_size
    } else {
        1.0
    }
}

/// Computes the effective wrap width in pixels for an item starting at `pos_x`
/// given the window's `dc.text_wrap_pos` and `work_rect.max.x`, matching Dear
/// ImGui's `ImGui::CalcWrapWidthForPos`.
#[inline]
pub fn calc_wrap_width_for_pos(pos_x: f32, wrap_pos_x: f32, work_rect_max_x: f32) -> f32 {
    if wrap_pos_x < 0.0 {
        return 0.0;
    }
    let target = if wrap_pos_x == 0.0 {
        work_rect_max_x
    } else {
        wrap_pos_x
    };
    if target > pos_x {
        target - pos_x
    } else {
        1.0
    }
}

/// Advances past leading breakable blanks (and zero-width spaces) plus at most
/// one newline (`\n` or `\r\n`), matching Dear ImGui's
/// `CalcWordWrapNextLineStartA`.
///
/// `byte_idx` must be on a valid UTF-8 boundary (clamped to `text.len()`).
pub fn calc_word_wrap_next_line_start_a(text: &str, byte_idx: usize) -> usize {
    let mut idx = byte_idx.min(text.len());
    while !text.is_char_boundary(idx) && idx < text.len() {
        idx += 1;
    }

    while idx < text.len() {
        let Some(ch) = text[idx..].chars().next() else {
            break;
        };
        if is_word_wrap_blank(ch) || is_zero_width_break(ch) {
            idx += ch.len_utf8();
        } else {
            break;
        }
    }

    if idx < text.len() {
        let bytes = text.as_bytes();
        if bytes[idx] == b'\r' && idx + 1 < bytes.len() && bytes[idx + 1] == b'\n' {
            idx += 2;
        } else if bytes[idx] == b'\n' {
            idx += 1;
        }
    }
    idx
}

/// Helper matching Dear ImGui's `CalcTextSizeA` width for an ellipsis string.
#[inline]
pub fn calc_ellipsis_width(atlas: &FontAtlas, size: f32, ellipsis: &str) -> f32 {
    if ellipsis.is_empty() {
        return 0.0;
    }
    let eff_size = if size > 0.0 { size } else { atlas.font_size };
    calc_text_size_a(atlas, eff_size, f32::MAX, 0.0, ellipsis)
        .size
        .x
}

// ---------------------------------------------------------------------------
// ImFont::CalcWordWrapPositionA
// ---------------------------------------------------------------------------

/// Computes the byte offset where `text` should wrap to fit within
/// `wrap_width` pixels at `scale`, matching Dear ImGui's
/// `ImFont::CalcWordWrapPositionA` 1:1.
///
/// Always returns a valid UTF-8 character boundary in `0..=text.len()`.
#[inline]
pub fn calc_word_wrap_position_a(
    atlas: &FontAtlas,
    scale: f32,
    text: &str,
    wrap_width: f32,
) -> usize {
    calc_word_wrap_position_a_ex(atlas, scale, text, wrap_width, WordWrapFlags::NONE)
}

/// Extended variant of [`calc_word_wrap_position_a`] supporting optional
/// Unicode break rules via [`WordWrapFlags`].
///
/// Zero heap allocation; guaranteed to advance by at least one character on
/// non-empty strings so callers can loop without risk of infinite looping.
pub fn calc_word_wrap_position_a_ex(
    atlas: &FontAtlas,
    scale: f32,
    text: &str,
    wrap_width: f32,
    flags: WordWrapFlags,
) -> usize {
    if text.is_empty() || scale <= 0.0 || !scale.is_finite() || !wrap_width.is_finite() {
        return text.len();
    }

    let scaled_wrap_width = wrap_width / scale;
    let break_hyphen = flags.contains(WordWrapFlags::BREAK_AFTER_HYPHEN);
    let break_zwsp = flags.contains(WordWrapFlags::BREAK_ZERO_WIDTH_SPACE);
    let break_cjk = flags.contains(WordWrapFlags::BREAK_CJK);

    let mut line_width = 0.0_f32;
    let mut word_width = 0.0_f32;
    let mut blank_width = 0.0_f32;
    let mut word_wrap_eol: Option<usize> = None;

    let mut idx = 0usize;
    while idx < text.len() {
        let Some(ch) = text[idx..].chars().next() else {
            break;
        };
        let next_idx = idx + ch.len_utf8();

        if ch == '\n' {
            line_width = 0.0;
            word_width = 0.0;
            blank_width = 0.0;
            word_wrap_eol = None;
            idx = next_idx;
            continue;
        }
        if ch == '\r' {
            idx = next_idx;
            continue;
        }

        if break_zwsp && is_zero_width_break(ch) {
            if word_width > 0.0 || blank_width > 0.0 {
                line_width += word_width + blank_width;
                word_width = 0.0;
                blank_width = 0.0;
                word_wrap_eol = Some(next_idx);
            }
            idx = next_idx;
            continue;
        }

        let char_width = glyph_advance(atlas, ch);

        if is_word_wrap_blank(ch) {
            if word_width > 0.0 {
                word_wrap_eol = Some(idx);
                line_width += word_width + blank_width;
                word_width = 0.0;
                blank_width = 0.0;
            }
            blank_width += char_width;
        } else if (break_hyphen && is_hyphen_break_char(ch))
            || (break_cjk && is_cjk_breakable(ch))
        {
            if line_width + word_width + blank_width + char_width > scaled_wrap_width {
                if let Some(eol) = word_wrap_eol {
                    return eol;
                }
                return if idx > 0 { idx } else { next_idx };
            }
            line_width += word_width + blank_width + char_width;
            word_width = 0.0;
            blank_width = 0.0;
            word_wrap_eol = Some(next_idx);
            idx = next_idx;
            continue;
        } else {
            word_width += char_width;
        }

        if line_width + word_width + blank_width > scaled_wrap_width {
            if let Some(eol) = word_wrap_eol {
                return eol;
            }
            // Word alone exceeds `wrap_width`: force break on a valid UTF-8
            // char boundary, always consuming at least one character.
            return if idx > 0 { idx } else { next_idx };
        }

        idx = next_idx;
    }

    text.len()
}

// ---------------------------------------------------------------------------
// ImFont::CalcTextSizeA
// ---------------------------------------------------------------------------

/// Measures UTF-8 `text` rendered at `size` pixels with optional horizontal
/// stopping limit `max_width` and word-wrap width `wrap_width`, matching Dear
/// ImGui's `ImFont::CalcTextSizeA` 1:1.
///
/// - Pass `max_width = f32::MAX` for unbounded measurement.
/// - Pass `wrap_width <= 0.0` to disable word wrapping.
/// - Empty text returns `Vec2::new(0.0, size)`.
/// - Trailing `\n` does not add an extra blank line height (matches ImGui).
#[inline]
pub fn calc_text_size_a(
    atlas: &FontAtlas,
    size: f32,
    max_width: f32,
    wrap_width: f32,
    text: &str,
) -> CalcTextSizeResult {
    calc_text_size_a_ex(
        atlas,
        size,
        max_width,
        wrap_width,
        text,
        false,
        WordWrapFlags::NONE,
    )
}

/// Extended variant of [`calc_text_size_a`] supporting `##`/`###` stripping
/// and [`WordWrapFlags`].
pub fn calc_text_size_a_ex(
    atlas: &FontAtlas,
    size: f32,
    max_width: f32,
    wrap_width: f32,
    text: &str,
    hide_text_after_double_hash: bool,
    flags: WordWrapFlags,
) -> CalcTextSizeResult {
    let display = if hide_text_after_double_hash {
        find_rendered_text_end(text)
    } else {
        text
    };

    let eff_size = if size > 0.0 { size } else { atlas.font_size };
    let line_height = eff_size;
    let scale = font_scale_for_size(atlas, eff_size);
    let word_wrap_enabled = wrap_width > 0.0 && wrap_width.is_finite();

    let mut text_size = Vec2::ZERO;
    let mut line_width = 0.0_f32;
    let mut word_wrap_eol: Option<usize> = None;

    let mut idx = 0usize;
    let len = display.len();
    while idx < len {
        if word_wrap_enabled {
            let eol = match word_wrap_eol {
                Some(e) => e,
                None => {
                    let remain_w = (wrap_width - line_width).max(0.0);
                    let e = idx
                        + calc_word_wrap_position_a_ex(atlas, scale, &display[idx..], remain_w, flags);
                    word_wrap_eol = Some(e);
                    e
                }
            };

            if idx >= eol {
                if text_size.x < line_width {
                    text_size.x = line_width;
                }
                text_size.y += line_height;
                line_width = 0.0;
                word_wrap_eol = None;
                idx = calc_word_wrap_next_line_start_a(display, idx);
                continue;
            }
        }

        let Some(ch) = display[idx..].chars().next() else {
            break;
        };
        let next_idx = idx + ch.len_utf8();

        if ch == '\n' {
            if text_size.x < line_width {
                text_size.x = line_width;
            }
            text_size.y += line_height;
            line_width = 0.0;
            word_wrap_eol = None;
            idx = next_idx;
            continue;
        }
        if ch == '\r' {
            idx = next_idx;
            continue;
        }

        let char_width = glyph_advance(atlas, ch) * scale;
        if line_width + char_width > max_width {
            break;
        }

        line_width += char_width;
        idx = next_idx;
    }

    if text_size.x < line_width {
        text_size.x = line_width;
    }
    if line_width > 0.0 || text_size.y == 0.0 {
        text_size.y += line_height;
    }

    CalcTextSizeResult {
        size: text_size,
        remaining: idx,
    }
}

// ---------------------------------------------------------------------------
// ImFont::RenderText
// ---------------------------------------------------------------------------

/// Renders UTF-8 `text` into `draw_list` using glyphs from `atlas` with full
/// Dear ImGui `ImFont::RenderText` semantics: wrapping, coarse line/glyph
/// culling, optional CPU fine clipping with UV interpolation, and `##` hiding.
///
/// When `atlas.glyphs` is empty (no rasterizer attached yet), no placeholder
/// quads are emitted, matching `DrawList::add_text_with_atlas`.
pub fn render_text_font(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    pos: Vec2,
    col: u32,
    text: &str,
    opts: &RenderTextOptions,
) -> TextRenderMetrics {
    let display = if opts.hide_text_after_double_hash {
        find_rendered_text_end(text)
    } else {
        text
    };

    let mut metrics = TextRenderMetrics {
        glyphs_emitted: 0,
        max_x: pos.x,
        end_y: pos.y,
    };

    if display.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return metrics;
    }

    let eff_size = if opts.size > 0.0 {
        opts.size
    } else {
        atlas.font_size
    };
    let line_height = eff_size;
    let scale = font_scale_for_size(atlas, eff_size);
    let word_wrap_enabled = opts.wrap_width > 0.0 && opts.wrap_width.is_finite();
    let clip = opts.clip_rect;

    let mut x = pos.x;
    let mut y = pos.y;

    // Coarse early exit when starting completely below the clip rectangle.
    if y > clip.max.y {
        metrics.end_y = y;
        return metrics;
    }

    let emit_quads = !atlas.glyphs.is_empty();
    let pushed_tex = emit_quads && atlas.tex_id != draw_list.current_texture_id();
    if pushed_tex {
        draw_list.push_texture_id(atlas.tex_id);
    }

    let mut word_wrap_eol: Option<usize> = None;
    let mut idx = 0usize;
    let len = display.len();

    while idx < len {
        if word_wrap_enabled {
            let eol = match word_wrap_eol {
                Some(e) => e,
                None => {
                    let remain_w = (opts.wrap_width - (x - pos.x)).max(0.0);
                    let e = idx
                        + calc_word_wrap_position_a_ex(
                            atlas,
                            scale,
                            &display[idx..],
                            remain_w,
                            opts.wrap_flags,
                        );
                    word_wrap_eol = Some(e);
                    e
                }
            };

            if idx >= eol {
                if x > metrics.max_x {
                    metrics.max_x = x;
                }
                x = pos.x;
                y += line_height;
                word_wrap_eol = None;
                idx = calc_word_wrap_next_line_start_a(display, idx);
                if y > clip.max.y {
                    break;
                }
                continue;
            }
        }

        let Some(ch) = display[idx..].chars().next() else {
            break;
        };
        let next_idx = idx + ch.len_utf8();

        if ch == '\n' {
            if x > metrics.max_x {
                metrics.max_x = x;
            }
            x = pos.x;
            y += line_height;
            word_wrap_eol = None;
            idx = next_idx;
            if y > clip.max.y {
                break;
            }
            continue;
        }
        if ch == '\r' {
            idx = next_idx;
            continue;
        }

        let char_width = glyph_advance(atlas, ch) * scale;

        // Coarse vertical skip for lines completely above the clip rect.
        let line_visible_y = y + line_height >= clip.min.y;
        if emit_quads
            && line_visible_y
            && let Some(g) = atlas.glyph(ch)
            && g.x1 > g.x0
            && g.y1 > g.y0
        {
            let mut x1 = x + g.x0 * scale;
            let mut y1 = y + g.y0 * scale;
            let mut x2 = x + g.x1 * scale;
            let mut y2 = y + g.y1 * scale;

            if x1 <= clip.max.x && x2 >= clip.min.x && y1 <= clip.max.y && y2 >= clip.min.y {
                let mut u1 = g.u0;
                let mut v1 = g.v0;
                let mut u2 = g.u1;
                let mut v2 = g.v1;

                if opts.cpu_fine_clip {
                    if x1 < clip.min.x {
                        u1 += (1.0 - (x2 - clip.min.x) / (x2 - x1)) * (u2 - u1);
                        x1 = clip.min.x;
                    }
                    if y1 < clip.min.y {
                        v1 += (1.0 - (y2 - clip.min.y) / (y2 - y1)) * (v2 - v1);
                        y1 = clip.min.y;
                    }
                    if x2 > clip.max.x {
                        u2 -= (1.0 - (clip.max.x - x1) / (x2 - x1)) * (u2 - u1);
                        x2 = clip.max.x;
                    }
                    if y2 > clip.max.y {
                        v2 -= (1.0 - (clip.max.y - y1) / (y2 - y1)) * (v2 - v1);
                        y2 = clip.max.y;
                    }
                }

                if x2 > x1 && y2 > y1 {
                    draw_list.prim_reserve(6, 4);
                    draw_list.prim_rect_uv(
                        Vec2::new(x1, y1),
                        Vec2::new(x2, y2),
                        Vec2::new(u1, v1),
                        Vec2::new(u2, v2),
                        col,
                    );
                    metrics.glyphs_emitted += 1;
                }
            }
        }

        x += char_width;
        idx = next_idx;
    }

    if x > metrics.max_x {
        metrics.max_x = x;
    }
    metrics.end_y = if x > pos.x || y == pos.y {
        y + line_height
    } else {
        y
    };

    if pushed_tex {
        draw_list.pop_texture_id();
    }

    metrics
}

// ---------------------------------------------------------------------------
// ImGui::RenderText & ImGui::RenderTextWrapped
// ---------------------------------------------------------------------------

/// Renders text at `pos` inside the current window using `Col::Text` and the
/// window's active `text_wrap_pos` (`ImGui::RenderText`).
pub fn render_text(ctx: &mut Context, pos: Vec2, text: &str, hide_text_after_double_hash: bool) {
    let win = ctx.current_window();
    if win.skip_items {
        return;
    }
    let wrap_width = calc_wrap_width_for_pos(pos.x, win.dc.text_wrap_pos, win.work_rect.max.x);
    let col = ctx.get_color_u32(Col::Text);
    render_text_ex(ctx, pos, text, hide_text_after_double_hash, col, wrap_width);
}

/// Renders text at `pos` inside the current window with explicit packed RGBA8
/// color `col` and `wrap_width` (`<= 0.0` disables wrapping).
pub fn render_text_ex(
    ctx: &mut Context,
    pos: Vec2,
    text: &str,
    hide_text_after_double_hash: bool,
    col: u32,
    wrap_width: f32,
) {
    let win = ctx.current_window();
    if win.skip_items || text.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return;
    }
    let dl_idx = win.draw_list_idx;
    let clip_rect = win.clip_rect;
    let opts = RenderTextOptions::new(ctx.fonts.font_size, wrap_width, clip_rect)
        .with_hide_hash(hide_text_after_double_hash);
    render_text_font(&mut ctx.draw_lists[dl_idx], &ctx.fonts, pos, col, text, &opts);
}

/// Renders word-wrapped text at `pos` using `Col::Text` without allocating
/// (`ImGui::RenderTextWrapped`).
pub fn render_text_wrapped(ctx: &mut Context, pos: Vec2, text: &str, wrap_width: f32) {
    let win = ctx.current_window();
    if win.skip_items || text.is_empty() {
        return;
    }
    let col = ctx.get_color_u32(Col::Text);
    render_text_ex(ctx, pos, text, false, col, wrap_width);
}

// ---------------------------------------------------------------------------
// ImGui::RenderTextClipped & RenderTextClippedEx
// ---------------------------------------------------------------------------

/// Low-level aligned and clipped text renderer matching Dear ImGui's
/// `ImGui::RenderTextClippedEx`.
///
/// Alignment pins the text origin to at least `pos_min` (`max(pos_min, ...)`)
/// so overflowing text stays anchored on its leading edge while its trailing
/// edge is clipped cleanly.
///
/// Returns `true` when a scissor clip rectangle had to be pushed.
#[allow(clippy::too_many_arguments)]
pub fn render_text_clipped_ex(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    pos_min: Vec2,
    pos_max: Vec2,
    text: &str,
    col: u32,
    text_size_if_known: Option<Vec2>,
    align: Vec2,
    clip_rect: Option<Rect>,
    hide_text_after_double_hash: bool,
) -> bool {
    let display = if hide_text_after_double_hash {
        find_rendered_text_end(text)
    } else {
        text
    };
    if display.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return false;
    }

    let clip = clip_rect.unwrap_or_else(|| Rect::new(pos_min, pos_max));
    let text_size = text_size_if_known
        .unwrap_or_else(|| calc_text_size_a(atlas, atlas.font_size, f32::MAX, 0.0, display).size);

    // Match ImGui's `ImMax(pos_min, pos_min + (pos_max - pos_min - text_size) * align)`
    // followed by truncation for crisp pixel alignment.
    let mut pos = pos_min;
    if align.x > 0.0 {
        pos.x = pos
            .x
            .max(pos.x + (pos_max.x - pos.x - text_size.x) * align.x);
    }
    if align.y > 0.0 {
        pos.y = pos
            .y
            .max(pos.y + (pos_max.y - pos.y - text_size.y) * align.y);
    }
    pos.x = pos.x.trunc();
    pos.y = pos.y.trunc();

    let need_clipping = pos.x + text_size.x >= clip.max.x
        || pos.y + text_size.y >= clip.max.y
        || pos.x < clip.min.x
        || pos.y < clip.min.y;

    if need_clipping {
        draw_list.push_clip_rect(clip.min, clip.max, true);
    }

    let opts = RenderTextOptions::new(atlas.font_size, 0.0, clip);
    render_text_font(draw_list, atlas, pos, col, display, &opts);

    if need_clipping {
        draw_list.pop_clip_rect();
    }

    need_clipping
}

/// Renders aligned, clipped text inside the current window using `Col::Text`
/// (`ImGui::RenderTextClipped`).
pub fn render_text_clipped(
    ctx: &mut Context,
    pos_min: Vec2,
    pos_max: Vec2,
    text: &str,
    text_size_if_known: Option<Vec2>,
    align: Vec2,
    clip_rect: Option<Rect>,
) {
    let win = ctx.current_window();
    if win.skip_items || text.is_empty() {
        return;
    }
    let dl_idx = win.draw_list_idx;
    let col = ctx.get_color_u32(Col::Text);
    render_text_clipped_ex(
        &mut ctx.draw_lists[dl_idx],
        &ctx.fonts,
        pos_min,
        pos_max,
        text,
        col,
        text_size_if_known,
        align,
        clip_rect,
        true,
    );
}

// ---------------------------------------------------------------------------
// ImGui::RenderTextEllipsis
// ---------------------------------------------------------------------------

/// Renders single-line text clipped to `clip_max_x`, reserving space for
/// `ellipsis_str` so overflowing text terminates cleanly with an ellipsis
/// inside `ellipsis_max_x` (`ImGui::RenderTextEllipsis`).
///
/// Zero heap allocation: slices `text` strictly on a UTF-8 character boundary
/// returned by [`calc_text_size_a`].
///
/// - If `text` contains a newline (`\n`), only the first line is evaluated for
///   ellipsis truncation.
/// - `##` / `###` hidden ID suffixes are stripped automatically via
///   [`find_rendered_text_end`].
/// - If even `ellipsis_str` does not fit within `ellipsis_max_x - pos_min.x`,
///   no prefix characters are emitted and the ellipsis is clipped to
///   `clip_max_x`.
#[allow(clippy::too_many_arguments)]
pub fn render_text_ellipsis(
    draw_list: &mut DrawList,
    atlas: &FontAtlas,
    pos_min: Vec2,
    pos_max: Vec2,
    clip_max_x: f32,
    ellipsis_max_x: f32,
    text: &str,
    col: u32,
    text_size_if_known: Option<Vec2>,
    ellipsis_str: &str,
) -> EllipsisResult {
    let display = find_rendered_text_end(text);
    // Operate on the first visible line without allocating.
    let line = match display.find('\n') {
        Some(nl) => display[..nl].strip_suffix('\r').unwrap_or(&display[..nl]),
        None => display,
    };

    if line.is_empty() || (col & IM_COL32_A_MASK) == 0 {
        return EllipsisResult::default();
    }

    let font_size = atlas.font_size;
    let text_size = text_size_if_known
        .unwrap_or_else(|| calc_text_size_a(atlas, font_size, f32::MAX, 0.0, line).size);

    let avail_w = (ellipsis_max_x - pos_min.x).max(0.0);
    let clip_max_x_eff = clip_max_x.max(pos_min.x);
    let clip_max_y_eff = pos_max.y.max(pos_min.y);
    let clip_rect = Rect::from_coords(pos_min.x, pos_min.y, clip_max_x_eff, clip_max_y_eff);

    // Fast path: full line fits inside `ellipsis_max_x`.
    if text_size.x <= avail_w {
        let need_clip = pos_min.x + text_size.x > clip_max_x_eff
            || pos_min.y + text_size.y > clip_max_y_eff;
        if need_clip {
            draw_list.push_clip_rect(clip_rect.min, clip_rect.max, true);
        }
        let opts = RenderTextOptions::new(font_size, 0.0, clip_rect);
        render_text_font(draw_list, atlas, pos_min, col, line, &opts);
        if need_clip {
            draw_list.pop_clip_rect();
        }
        return EllipsisResult {
            truncated: false,
            prefix_end: line.len(),
            rendered_width: text_size.x,
            ellipsis_width: 0.0,
        };
    }

    // Overflow path: reserve exact width for `ellipsis_str` and truncate on a
    // valid UTF-8 character boundary, never drawing past `clip_max_x`.
    let ellipsis_w = calc_ellipsis_width(atlas, font_size, ellipsis_str);
    let max_prefix_w = (avail_w - ellipsis_w).max(0.0);
    let prefix = calc_text_size_a(atlas, font_size, max_prefix_w, 0.0, line);
    let prefix_str = &line[..prefix.remaining];

    draw_list.push_clip_rect(clip_rect.min, clip_rect.max, true);
    let opts = RenderTextOptions::new(font_size, 0.0, clip_rect);
    if !prefix_str.is_empty() {
        render_text_font(draw_list, atlas, pos_min, col, prefix_str, &opts);
    }
    if !ellipsis_str.is_empty() {
        let ell_pos = Vec2::new(pos_min.x + prefix.size.x, pos_min.y);
        render_text_font(draw_list, atlas, ell_pos, col, ellipsis_str, &opts);
    }
    draw_list.pop_clip_rect();

    EllipsisResult {
        truncated: true,
        prefix_end: prefix.remaining,
        rendered_width: prefix.size.x + ellipsis_w,
        ellipsis_width: ellipsis_w,
    }
}

/// Convenience wrapper for [`render_text_ellipsis`] rendering into the current
/// window with `Col::Text` and [`DEFAULT_ELLIPSIS_STR`].
pub fn render_text_ellipsis_ctx(
    ctx: &mut Context,
    pos_min: Vec2,
    pos_max: Vec2,
    clip_max_x: f32,
    ellipsis_max_x: f32,
    text: &str,
    text_size_if_known: Option<Vec2>,
) -> EllipsisResult {
    let win = ctx.current_window();
    if win.skip_items || text.is_empty() {
        return EllipsisResult::default();
    }
    let dl_idx = win.draw_list_idx;
    let col = ctx.get_color_u32(Col::Text);
    render_text_ellipsis(
        &mut ctx.draw_lists[dl_idx],
        &ctx.fonts,
        pos_min,
        pos_max,
        clip_max_x,
        ellipsis_max_x,
        text,
        col,
        text_size_if_known,
        DEFAULT_ELLIPSIS_STR,
    )
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::types::{Cond, IM_COL32_WHITE};

    /// Builds a deterministic monospace atlas with Polish diacritics, ellipsis,
    /// NBSP, ZWSP, and CJK glyphs for testing exact layout math and quad output.
    fn make_test_atlas(advance: f32, font_size: f32) -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 7;
        atlas.font_size = font_size;
        atlas.fallback_advance_x = advance;

        let sample_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,!?-_:;/()ąęćłńóśźżĄĘĆŁŃÓŚŹŻ\u{00A0}\u{2013}\u{2014}\u{2026}日本語";
        for ch in sample_chars.chars() {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: if ch == '\u{2026}' {
                        advance * 1.5
                    } else if ch == '.' {
                        advance * 0.5
                    } else {
                        advance
                    },
                    x0: 0.0,
                    y0: 0.0,
                    x1: advance,
                    y1: font_size,
                    u0: 0.0,
                    v0: 0.0,
                    u1: 1.0,
                    v1: 1.0,
                },
            );
        }
        atlas
    }

    #[test]
    fn calc_text_size_a_empty_newlines_and_max_width() {
        let atlas = make_test_atlas(6.0, 12.0);

        let empty = calc_text_size_a(&atlas, 12.0, f32::MAX, 0.0, "");
        assert_eq!(empty.size, Vec2::new(0.0, 12.0));
        assert_eq!(empty.remaining, 0);

        // Trailing newline does not add an extra line height (matches ImGui).
        let trailing = calc_text_size_a(&atlas, 12.0, f32::MAX, 0.0, "AB\n");
        assert_eq!(trailing.size, Vec2::new(12.0, 12.0));
        assert_eq!(trailing.remaining, 3);

        let two_lines = calc_text_size_a(&atlas, 12.0, f32::MAX, 0.0, "AB\nCDEF");
        assert_eq!(two_lines.size, Vec2::new(24.0, 24.0));
        assert_eq!(two_lines.remaining, 7);

        // `max_width` stops before overflowing character and returns byte index.
        let capped = calc_text_size_a(&atlas, 12.0, 15.0, 0.0, "ABCDE");
        assert_eq!(capped.size, Vec2::new(12.0, 12.0));
        assert_eq!(capped.remaining, 2);

        // Scale multiplier doubles measured width and line height.
        let scaled = calc_text_size_a(&atlas, 24.0, f32::MAX, 0.0, "AB");
        assert_eq!(scaled.size, Vec2::new(24.0, 24.0));
    }

    #[test]
    fn calc_text_size_a_hides_double_hash_suffix() {
        let atlas = make_test_atlas(6.0, 12.0);
        let res = calc_text_size_a_ex(
            &atlas,
            12.0,
            f32::MAX,
            0.0,
            "Zażółć##HiddenID",
            true,
            WordWrapFlags::NONE,
        );
        // "Zażółć" is 6 chars * 6.0 = 36.0 (10 UTF-8 bytes).
        assert_eq!(res.size, Vec2::new(36.0, 12.0));
        assert_eq!(res.remaining, "Zażółć".len());
    }

    #[test]
    fn word_wrap_ascii_and_forced_mid_word_break() {
        let atlas = make_test_atlas(6.0, 12.0);

        let s = "Hello world foo";
        // 10 chars = 60px -> breaks at space after "Hello" (byte 5).
        let brk = calc_word_wrap_position_a(&atlas, 1.0, s, 60.0);
        assert_eq!(brk, 5);
        assert_eq!(&s[..brk], "Hello");
        assert_eq!(calc_word_wrap_next_line_start_a(s, brk), 6);

        // 11 chars = 66px -> "Hello world" fits, breaks at byte 11 before "foo".
        let brk2 = calc_word_wrap_position_a(&atlas, 1.0, s, 66.0);
        assert_eq!(brk2, 11);
        assert_eq!(&s[..brk2], "Hello world");

        // Single overlong word forces break at char boundary; width <= 0 always progresses.
        let long = "Supercalifragilistic";
        assert_eq!(calc_word_wrap_position_a(&atlas, 1.0, long, 30.0), 5);
        assert_eq!(calc_word_wrap_position_a(&atlas, 1.0, long, 0.0), 1);

        // Full wrapped measurement.
        let wrapped = calc_text_size_a(&atlas, 12.0, f32::MAX, 60.0, s);
        assert_eq!(wrapped.size, Vec2::new(54.0, 24.0));
    }

    #[test]
    fn word_wrap_polish_utf8_and_nbsp_glue() {
        let atlas = make_test_atlas(6.0, 12.0);

        let pl = "Zażółć gęślą jaźń";
        // "Zażółć" (36px) + ' ' (6px) + "gęślą" (30px) = 72px > 50px -> break at byte 10.
        let brk = calc_word_wrap_position_a(&atlas, 1.0, pl, 50.0);
        assert!(pl.is_char_boundary(brk));
        assert_eq!(&pl[..brk], "Zażółć");
        let next = calc_word_wrap_next_line_start_a(pl, brk);
        assert_eq!(&pl[next..], "gęślą jaźń");

        // Forced mid-word break inside multi-byte Polish word never splits a codepoint.
        let forced = calc_word_wrap_position_a(&atlas, 1.0, pl, 20.0);
        assert!(pl.is_char_boundary(forced));
        assert_eq!(&pl[..forced], "Zaż");

        // Polish non-breaking space `\u{00A0}` keeps "w\u{00A0}las" glued together.
        assert!(!is_word_wrap_blank('\u{00A0}'));
        let nbsp = "Idę w\u{00A0}las";
        let nbsp_brk = calc_word_wrap_position_a(&atlas, 1.0, nbsp, 40.0);
        assert!(nbsp.is_char_boundary(nbsp_brk));
        assert_eq!(&nbsp[..nbsp_brk], "Idę");
        let nbsp_next = calc_word_wrap_next_line_start_a(nbsp, nbsp_brk);
        assert_eq!(&nbsp[nbsp_next..], "w\u{00A0}las");
    }

    #[test]
    fn word_wrap_unicode_hyphen_zwsp_and_cjk_modes() {
        let atlas = make_test_atlas(6.0, 12.0);

        let hyphen = "biało-czerwony";
        let h_brk = calc_word_wrap_position_a_ex(
            &atlas,
            1.0,
            hyphen,
            48.0,
            WordWrapFlags::BREAK_AFTER_HYPHEN,
        );
        assert!(hyphen.is_char_boundary(h_brk));
        assert_eq!(&hyphen[..h_brk], "biało-");
        assert_eq!(&hyphen[h_brk..], "czerwony");

        let zwsp = "alpha\u{200B}beta";
        let z_brk = calc_word_wrap_position_a_ex(
            &atlas,
            1.0,
            zwsp,
            42.0,
            WordWrapFlags::BREAK_ZERO_WIDTH_SPACE,
        );
        assert_eq!(&zwsp[..z_brk], "alpha\u{200B}");
        assert_eq!(&zwsp[z_brk..], "beta");

        let cjk = "日本語テスト";
        let c_brk = calc_word_wrap_position_a_ex(&atlas, 1.0, cjk, 20.0, WordWrapFlags::BREAK_CJK);
        assert!(cjk.is_char_boundary(c_brk));
        assert_eq!(&cjk[..c_brk], "日本語");
        assert_eq!(&cjk[c_brk..], "テスト");
    }

    #[test]
    fn render_text_font_culls_and_cpu_fine_clips() {
        let atlas = make_test_atlas(6.0, 12.0);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        // Completely above clip rect -> zero quads.
        let opts_above =
            RenderTextOptions::new(12.0, 0.0, Rect::from_coords(0.0, 100.0, 200.0, 200.0));
        let m0 = render_text_font(&mut dl, &atlas, Vec2::new(0.0, 0.0), IM_COL32_WHITE, "ABC", &opts_above);
        assert_eq!(m0.glyphs_emitted, 0);

        // CPU fine clip cuts halfway through glyph 2 (`[0..12]` -> `[0..9]`).
        let opts_clip = RenderTextOptions::new(12.0, 0.0, Rect::from_coords(0.0, 0.0, 9.0, 12.0))
            .with_cpu_fine_clip(true);
        let m1 = render_text_font(&mut dl, &atlas, Vec2::new(0.0, 0.0), IM_COL32_WHITE, "ABC", &opts_clip);
        assert_eq!(m1.glyphs_emitted, 2);
        // Last vertex of clipped 2nd quad must clamp X to 9.0 and UV.u to 0.5.
        let right_top_vtx = dl.vtx_buffer[dl.vtx_buffer.len() - 3];
        assert!((right_top_vtx.pos[0] - 9.0).abs() < 1e-4);
        assert!((right_top_vtx.uv[0] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn render_text_clipped_aligns_and_pushes_clip_only_on_overflow() {
        let atlas = make_test_atlas(6.0, 12.0);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        // Fits cleanly: no extra clip rect command pushed.
        let clipped_no = render_text_clipped_ex(
            &mut dl,
            &atlas,
            Vec2::new(10.0, 10.0),
            Vec2::new(110.0, 40.0),
            "Hi",
            IM_COL32_WHITE,
            None,
            Vec2::new(0.5, 0.5),
            None,
            true,
        );
        assert!(!clipped_no);
        // Centered horizontally: 10 + (100 - 12) * 0.5 = 54.0.
        assert!((dl.vtx_buffer[0].pos[0] - 54.0).abs() < 1e-4);
        // Centered vertically: 10 + (30 - 12) * 0.5 = 19.0.
        assert!((dl.vtx_buffer[0].pos[1] - 19.0).abs() < 1e-4);

        // Overflows right edge: pins left edge to pos_min.x and pushes clip rect.
        dl.clear();
        dl.reset_for_new_frame();
        let clipped_yes = render_text_clipped_ex(
            &mut dl,
            &atlas,
            Vec2::new(10.0, 10.0),
            Vec2::new(30.0, 30.0),
            "VeryLongText",
            IM_COL32_WHITE,
            None,
            Vec2::new(1.0, 0.5),
            None,
            true,
        );
        assert!(clipped_yes);
        assert!((dl.vtx_buffer[0].pos[0] - 10.0).abs() < 1e-4);
    }

    #[test]
    fn render_text_ellipsis_reserves_width_and_handles_unicode() {
        let atlas = make_test_atlas(6.0, 12.0);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();

        // Fits without ellipsis.
        let fit = render_text_ellipsis(
            &mut dl,
            &atlas,
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 20.0),
            100.0,
            100.0,
            "Krótki",
            IM_COL32_WHITE,
            None,
            DEFAULT_ELLIPSIS_STR,
        );
        assert!(!fit.truncated);
        assert_eq!(fit.prefix_end, "Krótki".len());
        assert_eq!(fit.ellipsis_width, 0.0);

        // Overflow with ASCII "..." (3 * 3.0 = 9.0px): avail 36px -> max prefix 27px -> 4 chars.
        dl.clear();
        dl.reset_for_new_frame();
        let text = "Zażółć gęślą jaźń";
        let trunc = render_text_ellipsis(
            &mut dl,
            &atlas,
            Vec2::new(0.0, 0.0),
            Vec2::new(36.0, 20.0),
            36.0,
            36.0,
            text,
            IM_COL32_WHITE,
            None,
            DEFAULT_ELLIPSIS_STR,
        );
        assert!(trunc.truncated);
        assert!(text.is_char_boundary(trunc.prefix_end));
        assert_eq!(&text[..trunc.prefix_end], "Zażó");
        assert!((trunc.ellipsis_width - 9.0).abs() < 1e-4);
        assert!((trunc.rendered_width - 33.0).abs() < 1e-4);
        assert!(trunc.rendered_width <= 36.0);

        // Unicode single-glyph ellipsis (`…`, 9.0px wide in test atlas).
        dl.clear();
        dl.reset_for_new_frame();
        let trunc_uni = render_text_ellipsis(
            &mut dl,
            &atlas,
            Vec2::new(0.0, 0.0),
            Vec2::new(36.0, 20.0),
            36.0,
            36.0,
            text,
            IM_COL32_WHITE,
            None,
            UNICODE_ELLIPSIS_STR,
        );
        assert!(trunc_uni.truncated);
        assert_eq!(&text[..trunc_uni.prefix_end], "Zażó");
        // 4 prefix quads + 1 ellipsis quad = 5 quads = 20 vertices.
        assert_eq!(dl.vtx_buffer.len(), 20);
    }

    #[test]
    fn context_wrappers_render_into_active_window() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.fonts = make_test_atlas(6.0, 12.0);

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(200.0, 150.0), Cond::ALWAYS);
        assert!(ctx.begin("TextWrapTest"));

        render_text(&mut ctx, Vec2::new(20.0, 40.0), "Hello##Id", true);
        render_text_wrapped(
            &mut ctx,
            Vec2::new(20.0, 60.0),
            "Zażółć gęślą jaźń w\u{00A0}domu",
            72.0,
        );
        render_text_clipped(
            &mut ctx,
            Vec2::new(20.0, 100.0),
            Vec2::new(120.0, 120.0),
            "Aligned",
            None,
            Vec2::new(0.5, 0.5),
            None,
        );
        let ell = render_text_ellipsis_ctx(
            &mut ctx,
            Vec2::new(20.0, 130.0),
            Vec2::new(80.0, 145.0),
            80.0,
            80.0,
            "Bardzo długi tekst z polskimi znakami",
            None,
        );
        assert!(ell.truncated);

        ctx.end();
        let data = ctx.render();
        assert!(data.valid);
        assert!(!data.vertices.is_empty());
        assert!(!data.indices.is_empty());
    }
}

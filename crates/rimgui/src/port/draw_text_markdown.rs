// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation Markdown parser and RimGui renderer (`imgui_markdown`-style).
//!
//! Provides both pure parsing primitives and an immediate-mode RimGui widget
//! renderer with zero heap allocations, zero external dependencies, and zero
//! `unsafe` code:
//!
//! - Block classification: [`MdBlockKind`], [`MdFenceState`], [`MdParsedLine`],
//!   [`parse_markdown_line`], [`parse_markdown_line_ex`]
//! - Inline span parser: [`MdSpanStyle`], [`MdSpan`], [`InlineSpanIter`],
//!   [`parse_inline_spans`], [`parse_inline_spans_ex`],
//!   [`parse_inline_spans_into`], [`parse_inline_spans_visit`]
//! - Renderer & configuration: [`MarkdownConfig`], [`MdLinkClick`],
//!   [`MarkdownRenderStats`], [`measure_markdown_height`],
//!   [`render_markdown`], [`render_markdown_ex`]
//!
//! ## Supported Markdown Features
//!
//! - ATX headings `#` through `######` (with dedicated H1..H3 visual emphasis
//!   and optional bottom divider rules)
//! - Unordered bullet lists (`-`, `*`, `+`) with nested indentation levels
//! - Ordered numbered lists (`1.`, `2)`) with nested indentation levels
//! - Blockquotes (`>`, `>>`, `> >`) with continuous left accent bars
//! - Horizontal rules / thematic breaks (`---`, `***`, `___`)
//! - Fenced code blocks (```` ```lang ```` and `~~~lang`) with matching fence
//!   character/length tracking, background panel, border, and language badge
//! - Inline code spans (`` `code` `` and multi-backtick `` ``a ` b`` ``)
//! - Bold (`**...**`, `__...__`), italic (`*...*`, `_..._`), bold+italic
//!   (`***...***`, `___...___`), and strikethrough (`~~...~~`) with nesting
//! - Intraword underscore suppression so identifiers like `foo_bar_baz` stay
//!   literal plain text
//! - Inline links (`[label](url)`, `[label](url "title")`, balanced parens in
//!   URLs, angle-bracket destinations) and autolinks (`<https://...>`,
//!   `<mailto:...>`)
//! - Backslash ASCII punctuation escapes (`\*`, `\_`, `` \` ``, `\[`, `\\`)
//! - UTF-8-safe word wrapping preserving non-breaking spaces (`\u{00A0}`)

use crate::context::Context;
use crate::define_flags;
use crate::draw::{DrawList, FontAtlas};
use crate::types::{
    ButtonFlags, Col, Color, DrawFlags, IM_COL32_A_MASK, IM_COL32_A_SHIFT, MouseCursor, Rect, Vec2,
    Vec4, hash_data, im_col32_a, im_col32_b, im_col32_g, im_col32_r,
};
use crate::widgets::{begin_tooltip, button_behavior, end_tooltip, text_unformatted};

// ---------------------------------------------------------------------------
// Internal constants
// ---------------------------------------------------------------------------

/// Maximum nesting depth of active inline emphasis delimiters tracked on the
/// stack by [`InlineSpanIter`].
const MAX_INLINE_DELIMS: usize = 16;

/// Maximum heading level supported by ATX syntax (`######`).
const MAX_HEADING_LEVEL: u8 = 6;

/// Maximum leading ASCII spaces allowed before ATX headings, fences, HRs, or
/// list markers (per CommonMark indented code threshold).
const MAX_BLOCK_LEADING_SPACES: u16 = 3;

/// Maximum digits parsed in an ordered list marker (`1..=9` per CommonMark).
const MAX_ORDERED_LIST_DIGITS: usize = 9;

/// Idle underline alpha multiplier for clickable links.
const LINK_IDLE_UNDERLINE_ALPHA: f32 = 0.72;

/// RGB brightening factor applied to hovered links when no custom hover color
/// is configured.
const LINK_HOVER_BRIGHTEN: f32 = 1.22;

/// Default tab expansion width for code lines and indentation measurement.
const DEFAULT_TAB_WIDTH: u16 = 4;

/// Default number of leading spaces per nested list depth level.
const DEFAULT_LIST_INDENT_SPACES: u16 = 2;

/// Maximum bytes used on the stack when formatting an ordered list number
/// (e.g. `"4294967295. "`).
const LIST_NUM_BUF_LEN: usize = 16;

// ---------------------------------------------------------------------------
// Block types & fence state
// ---------------------------------------------------------------------------

/// Structural classification of a single Markdown line produced by
/// [`parse_markdown_line`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MdBlockKind {
    /// Blank or whitespace-only line.
    #[default]
    Blank,
    /// Regular paragraph text line.
    Paragraph,
    /// ATX heading (`#` .. `######`). `level` is always in `1..=6`.
    Heading(u8),
    /// Unordered list item (`- `, `* `, `+ `).
    BulletItem {
        /// Zero-based nesting depth computed from leading indentation.
        depth: u8,
        /// Marker character (`'-'`, `'*'`, or `'+'`).
        marker: char,
    },
    /// Ordered list item (`1. `, `2) `, etc.).
    NumberedItem {
        /// Zero-based nesting depth computed from leading indentation.
        depth: u8,
        /// Parsed ordinal number (e.g. `1`, `2`, `10`).
        number: u32,
        /// Marker delimiter character (`'.'` or `')'`).
        delimiter: char,
    },
    /// Blockquote line (`> ...`, `>> ...`, `> > ...`).
    Blockquote {
        /// Nesting depth (`1` for `>`, `2` for `>>`, etc.).
        depth: u8,
    },
    /// Horizontal rule / thematic break (`---`, `***`, `___`).
    HorizontalRule,
    /// Opening or closing fenced code block delimiter line.
    CodeFence {
        /// `true` when opening a code fence, `false` when closing it.
        opening: bool,
        /// Fence character (``'`'`` or `'~'`).
        fence_char: char,
        /// Number of repeated fence characters (`>= 3`).
        fence_len: u8,
    },
    /// Verbatim content line inside an active fenced code block.
    CodeLine,
}

impl MdBlockKind {
    /// Returns `true` if this line is blank.
    #[inline]
    pub const fn is_blank(self) -> bool {
        matches!(self, Self::Blank)
    }

    /// Returns `true` if this line is an ATX heading.
    #[inline]
    pub const fn is_heading(self) -> bool {
        matches!(self, Self::Heading(_))
    }

    /// Returns the heading level (`1..=6`) when this line is a heading.
    #[inline]
    pub const fn heading_level(self) -> Option<u8> {
        match self {
            Self::Heading(lvl) => Some(lvl),
            _ => None,
        }
    }

    /// Returns `true` for either bullet or numbered list items.
    #[inline]
    pub const fn is_list_item(self) -> bool {
        matches!(self, Self::BulletItem { .. } | Self::NumberedItem { .. })
    }

    /// Returns the zero-based nesting depth if this line is a list item.
    #[inline]
    pub const fn list_depth(self) -> Option<u8> {
        match self {
            Self::BulletItem { depth, .. } | Self::NumberedItem { depth, .. } => Some(depth),
            _ => None,
        }
    }

    /// Returns `true` if this line is a blockquote line.
    #[inline]
    pub const fn is_blockquote(self) -> bool {
        matches!(self, Self::Blockquote { .. })
    }

    /// Returns the blockquote nesting depth (`>= 1`) if applicable.
    #[inline]
    pub const fn blockquote_depth(self) -> u8 {
        match self {
            Self::Blockquote { depth } => depth,
            _ => 0,
        }
    }

    /// Returns `true` if this line is a code fence marker or code line.
    #[inline]
    pub const fn is_code(self) -> bool {
        matches!(self, Self::CodeFence { .. } | Self::CodeLine)
    }
}

/// Cross-line state tracking whether the parser is currently inside a fenced
/// code block (```` ``` ```` or `~~~`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MdFenceState {
    /// `true` while inside an open fenced code block.
    pub active: bool,
    /// Opening fence character (``'`'`` or `'~'`).
    pub fence_char: char,
    /// Opening fence delimiter length (`>= 3`).
    pub fence_len: u8,
}

impl MdFenceState {
    /// Returns an inactive initial fence state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            active: false,
            fence_char: '\0',
            fence_len: 0,
        }
    }

    /// Returns `true` if currently inside a fenced code block.
    #[inline]
    pub const fn is_active(self) -> bool {
        self.active
    }

    /// Resets the state to outside any fenced code block.
    #[inline]
    pub fn reset(&mut self) {
        self.active = false;
        self.fence_char = '\0';
        self.fence_len = 0;
    }

    /// Returns `true` if a delimiter run `(ch, len)` closes the active fence.
    #[inline]
    pub const fn matches_closing(self, ch: char, len: u8) -> bool {
        self.active && ch == self.fence_char && len >= self.fence_len
    }
}

/// Result of parsing a single Markdown line via [`parse_markdown_line`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MdParsedLine<'a> {
    /// Block classification for this line.
    pub kind: MdBlockKind,
    /// Line payload with trailing `\r\n`/`\n` and block prefixes stripped.
    pub content: &'a str,
    /// Optional info-string language identifier on opening code fences (e.g. `"rust"`).
    pub lang: &'a str,
    /// Leading indentation width in columns (after tab expansion).
    pub indent_cols: u16,
    /// Original line slice with trailing `\r\n`/`\n` stripped.
    pub raw: &'a str,
}

impl<'a> MdParsedLine<'a> {
    /// Returns `true` when the parsed line is a blank line.
    #[inline]
    pub const fn is_blank(&self) -> bool {
        self.kind.is_blank()
    }
}

// ---------------------------------------------------------------------------
// Inline span styles, spans, and link click payload
// ---------------------------------------------------------------------------

define_flags! {
    /// Bitmask of inline formatting styles active over an [`MdSpan`].
    pub struct MdSpanStyle(u8) {
        /// Plain unstyled text.
        const NONE = 0;
        /// Strong emphasis (`**text**`, `__text__`).
        const BOLD = 1 << 0;
        /// Emphasis (`*text*`, `_text_`).
        const ITALIC = 1 << 1;
        /// Inline monospace code span (`` `code` ``).
        const CODE = 1 << 2;
        /// Clickable hyperlink (`[label](url)` or `<https://...>`).
        const LINK = 1 << 3;
        /// Deleted / strikethrough text (`~~text~~`).
        const STRIKETHROUGH = 1 << 4;
        /// Heading text modifier set by the renderer for heading spans.
        const HEADING = 1 << 5;
        /// Marks a [`Self::LINK`] span that originated from an angle-bracket autolink.
        const AUTOLINK = 1 << 6;
    }
}

impl MdSpanStyle {
    /// Returns `true` if bold styling is active.
    #[inline]
    pub const fn is_bold(self) -> bool {
        self.contains(Self::BOLD)
    }

    /// Returns `true` if italic styling is active.
    #[inline]
    pub const fn is_italic(self) -> bool {
        self.contains(Self::ITALIC)
    }

    /// Returns `true` if inline code styling is active.
    #[inline]
    pub const fn is_code(self) -> bool {
        self.contains(Self::CODE)
    }

    /// Returns `true` if link styling is active.
    #[inline]
    pub const fn is_link(self) -> bool {
        self.contains(Self::LINK)
    }

    /// Returns `true` if strikethrough styling is active.
    #[inline]
    pub const fn is_strikethrough(self) -> bool {
        self.contains(Self::STRIKETHROUGH)
    }

    /// Returns `true` if the span is an autolink.
    #[inline]
    pub const fn is_autolink(self) -> bool {
        self.contains(Self::AUTOLINK)
    }

    /// Returns `true` when no inline styling flags are active.
    #[inline]
    pub const fn is_plain(self) -> bool {
        self.is_empty()
    }
}

/// A single styled slice borrowed directly from the source Markdown text.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MdSpan<'a> {
    /// Visible text slice (without Markdown delimiter punctuation).
    pub text: &'a str,
    /// Inline style flags active over [`Self::text`].
    pub style: MdSpanStyle,
    /// Target URL when [`MdSpanStyle::LINK`] is set; empty otherwise.
    pub url: &'a str,
    /// Optional link title (from `[text](url "title")`); empty otherwise.
    pub title: &'a str,
}

impl<'a> MdSpan<'a> {
    /// Creates an unstyled plain text span.
    #[inline]
    pub const fn plain(text: &'a str) -> Self {
        Self {
            text,
            style: MdSpanStyle::NONE,
            url: "",
            title: "",
        }
    }

    /// Creates a styled non-link text span.
    #[inline]
    pub const fn styled(text: &'a str, style: MdSpanStyle) -> Self {
        Self {
            text,
            style,
            url: "",
            title: "",
        }
    }

    /// Creates an inline code span.
    #[inline]
    pub const fn code(text: &'a str) -> Self {
        Self {
            text,
            style: MdSpanStyle::CODE,
            url: "",
            title: "",
        }
    }

    /// Creates a link span carrying `url`, optional `title`, and `style`.
    #[inline]
    pub const fn link(text: &'a str, url: &'a str, title: &'a str, style: MdSpanStyle) -> Self {
        Self {
            text,
            style,
            url,
            title,
        }
    }

    /// Returns `true` when `text` is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

/// Metadata returned by [`render_markdown`] when the user activates a link.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MdLinkClick<'a> {
    /// Visible label text of the clicked link (borrowed from the source `md`).
    pub label: &'a str,
    /// Destination URL of the clicked link (borrowed from the source `md`).
    pub url: &'a str,
    /// Optional link title attribute (borrowed from the source `md`).
    pub title: &'a str,
    /// Zero-based line index within `md` containing the clicked link.
    pub line_index: usize,
    /// Zero-based byte offset of the link's text slice within `md`.
    pub byte_offset: usize,
    /// `true` when the clicked link was parsed from an angle-bracket autolink.
    pub is_autolink: bool,
}

/// Lightweight layout and emission counters returned by [`render_markdown_ex`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct MarkdownRenderStats {
    /// Total source lines processed.
    pub lines_processed: usize,
    /// Number of headings rendered.
    pub headings_rendered: usize,
    /// Number of bullet or numbered list items rendered.
    pub list_items_rendered: usize,
    /// Number of blockquote lines rendered.
    pub blockquote_lines_rendered: usize,
    /// Number of fenced code blocks rendered.
    pub code_blocks_rendered: usize,
    /// Number of horizontal rules rendered.
    pub horizontal_rules_rendered: usize,
    /// Number of clickable link segments registered.
    pub link_segments_rendered: usize,
    /// Final bounding size of the rendered Markdown block in pixels.
    pub total_size: Vec2,
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Visual and behavioral configuration for [`render_markdown`].
///
/// Any `Option<u32>` color field left as `None` resolves automatically from the
/// active RimGui [`Context`] style palette so dark, light, and classic themes
/// work out of the box.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkdownConfig {
    /// Font scale multipliers for ATX heading levels `H1..=H6`.
    pub heading_scales: [f32; 6],
    /// Extra vertical space inserted above headings `H1..=H6`.
    pub heading_spacing_top: [f32; 6],
    /// Extra vertical space inserted below headings `H1..=H6`.
    pub heading_spacing_bottom: [f32; 6],
    /// Whether to draw a divider rule beneath headings `H1..=H6`.
    pub heading_underlines: [bool; 6],
    /// Stroke thickness for heading divider rules.
    pub heading_underline_thickness: f32,
    /// Optional explicit RGBA8 color overrides for headings `H1..=H6`.
    pub heading_colors: [Option<u32>; 6],

    /// Optional body text color override (defaults to `Col::Text`).
    pub body_color: Option<u32>,
    /// Optional bold text color override (defaults to body color).
    pub bold_color: Option<u32>,
    /// Optional italic text color override (defaults to body color).
    pub italic_color: Option<u32>,
    /// Horizontal offset in unscaled pixels for the synthetic bold double-pass.
    pub bold_offset_px: f32,
    /// Horizontal top-edge shear factor for synthetic italic rendering.
    pub italic_shear: f32,
    /// Optional strikethrough line color override.
    pub strikethrough_color: Option<u32>,

    /// Optional idle hyperlink color override (defaults to `Col::TextLink`).
    pub link_color: Option<u32>,
    /// Optional hovered hyperlink color override.
    pub link_hover_color: Option<u32>,
    /// Optional active/pressed hyperlink color override.
    pub link_active_color: Option<u32>,
    /// Draw underline beneath hyperlinks.
    pub link_underline: bool,
    /// Draw hyperlink underline only while hovered, held, or keyboard-focused.
    pub link_underline_on_hover_only: bool,
    /// Switch `ctx.mouse_cursor` to [`MouseCursor::Hand`] on link hover.
    pub link_hand_cursor: bool,
    /// Display a tooltip showing the target URL on link hover.
    pub link_show_url_tooltip: bool,

    /// Optional inline/block code text color override.
    pub code_text_color: Option<u32>,
    /// Optional inline code pill background color override.
    pub code_bg_color: Option<u32>,
    /// Optional fenced code block panel background color override.
    pub code_block_bg_color: Option<u32>,
    /// Optional fenced code block border color override.
    pub code_block_border_color: Option<u32>,
    /// Optional fenced code block language label color override.
    pub code_block_lang_color: Option<u32>,
    /// Horizontal/vertical padding around inline code spans.
    pub code_padding: Vec2,
    /// Horizontal/vertical inner padding inside fenced code blocks.
    pub code_block_padding: Vec2,
    /// Corner rounding radius for fenced code block panels.
    pub code_block_rounding: f32,
    /// Corner rounding radius for inline code pills.
    pub code_inline_rounding: f32,
    /// Display the opening fence language tag in the top-right corner.
    pub code_block_show_language: bool,
    /// Draw raw opening/closing fence lines instead of hiding them.
    pub show_code_fence_markers: bool,

    /// Optional blockquote vertical accent bar color override.
    pub blockquote_bar_color: Option<u32>,
    /// Optional blockquote subtle background tint color override.
    pub blockquote_bg_color: Option<u32>,
    /// Optional blockquote text color override.
    pub blockquote_text_color: Option<u32>,
    /// Width of the vertical accent bar per blockquote nesting level.
    pub blockquote_bar_width: f32,
    /// Horizontal indent per blockquote nesting level.
    pub blockquote_indent: f32,

    /// Horizontal indent width per unordered bullet list depth level.
    pub bullet_indent: f32,
    /// Radius of filled/hollow bullet markers in pixels.
    pub bullet_radius: f32,
    /// Optional bullet marker color override.
    pub bullet_color: Option<u32>,
    /// Horizontal indent width per ordered list depth level.
    pub numbered_indent: f32,

    /// Optional horizontal rule line color override.
    pub hr_color: Option<u32>,
    /// Horizontal rule stroke thickness in pixels.
    pub hr_thickness: f32,
    /// Vertical padding above and below horizontal rules.
    pub hr_spacing_y: f32,

    /// Line height multiplier applied to `font_size * scale`.
    pub line_spacing_scale: f32,
    /// Extra vertical space inserted for blank paragraph separator lines.
    pub paragraph_spacing: f32,
    /// Maximum wrap width in pixels. Values `<= 0.0` use the current window's
    /// available work width.
    pub wrap_width: f32,
    /// Spaces per tab stop during block indentation and code rendering.
    pub tab_width: u16,
    /// Spaces per nesting level in bullet and numbered lists.
    pub list_indent_spaces: u16,
    /// Interpret backslash ASCII punctuation escapes in inline text.
    pub allow_escape_sequences: bool,
    /// Parse angle-bracket `<https://...>` and `<mailto:...>` autolinks.
    pub allow_autolinks: bool,
}

impl Default for MarkdownConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkdownConfig {
    /// Creates a balanced default configuration that inherits colors from the
    /// active RimGui style theme.
    pub const fn new() -> Self {
        Self {
            heading_scales: [1.70, 1.40, 1.18, 1.05, 1.00, 0.95],
            heading_spacing_top: [10.0, 8.0, 6.0, 4.0, 3.0, 2.0],
            heading_spacing_bottom: [4.0, 3.0, 2.0, 2.0, 1.0, 1.0],
            heading_underlines: [true, true, false, false, false, false],
            heading_underline_thickness: 1.0,
            heading_colors: [None; 6],

            body_color: None,
            bold_color: None,
            italic_color: None,
            bold_offset_px: 0.75,
            italic_shear: 0.22,
            strikethrough_color: None,

            link_color: None,
            link_hover_color: None,
            link_active_color: None,
            link_underline: true,
            link_underline_on_hover_only: false,
            link_hand_cursor: true,
            link_show_url_tooltip: true,

            code_text_color: None,
            code_bg_color: None,
            code_block_bg_color: None,
            code_block_border_color: None,
            code_block_lang_color: None,
            code_padding: Vec2::new(3.0, 1.0),
            code_block_padding: Vec2::new(8.0, 6.0),
            code_block_rounding: 3.0,
            code_inline_rounding: 2.0,
            code_block_show_language: true,
            show_code_fence_markers: false,

            blockquote_bar_color: None,
            blockquote_bg_color: None,
            blockquote_text_color: None,
            blockquote_bar_width: 3.0,
            blockquote_indent: 12.0,

            bullet_indent: 16.0,
            bullet_radius: 2.2,
            bullet_color: None,
            numbered_indent: 22.0,

            hr_color: None,
            hr_thickness: 1.0,
            hr_spacing_y: 6.0,

            line_spacing_scale: 1.25,
            paragraph_spacing: 5.0,
            wrap_width: 0.0,
            tab_width: DEFAULT_TAB_WIDTH,
            list_indent_spaces: DEFAULT_LIST_INDENT_SPACES,
            allow_escape_sequences: true,
            allow_autolinks: true,
        }
    }

    /// Creates a tighter configuration suitable for tooltips and sidebars.
    pub const fn compact() -> Self {
        let mut cfg = Self::new();
        cfg.heading_scales = [1.35, 1.20, 1.08, 1.00, 0.96, 0.92];
        cfg.heading_spacing_top = [5.0, 4.0, 3.0, 2.0, 2.0, 1.0];
        cfg.heading_spacing_bottom = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0];
        cfg.heading_underlines = [true, false, false, false, false, false];
        cfg.code_block_padding = Vec2::new(5.0, 4.0);
        cfg.hr_spacing_y = 3.0;
        cfg.line_spacing_scale = 1.15;
        cfg.paragraph_spacing = 3.0;
        cfg.bullet_indent = 13.0;
        cfg.numbered_indent = 18.0;
        cfg.blockquote_indent = 9.0;
        cfg
    }

    /// Creates a preset with explicit dark-mode colors.
    pub const fn dark() -> Self {
        let mut cfg = Self::new();
        let h1 = Color::from_rgba(240, 245, 255, 255).to_u32();
        let h2 = Color::from_rgba(220, 232, 250, 255).to_u32();
        let h3 = Color::from_rgba(195, 215, 245, 255).to_u32();
        cfg.heading_colors = [Some(h1), Some(h2), Some(h3), None, None, None];
        cfg.code_text_color = Some(Color::from_rgba(245, 210, 150, 255).to_u32());
        cfg.code_bg_color = Some(Color::from_rgba(52, 62, 78, 190).to_u32());
        cfg.code_block_bg_color = Some(Color::from_rgba(24, 28, 36, 235).to_u32());
        cfg.code_block_border_color = Some(Color::from_rgba(78, 88, 108, 180).to_u32());
        cfg.blockquote_bar_color = Some(Color::from_rgba(92, 150, 235, 220).to_u32());
        cfg.blockquote_bg_color = Some(Color::from_rgba(45, 65, 95, 55).to_u32());
        cfg.blockquote_text_color = Some(Color::from_rgba(192, 200, 212, 255).to_u32());
        cfg
    }

    /// Creates a preset with explicit light-mode colors.
    pub const fn light() -> Self {
        let mut cfg = Self::new();
        let h1 = Color::from_rgba(20, 32, 54, 255).to_u32();
        let h2 = Color::from_rgba(32, 50, 78, 255).to_u32();
        let h3 = Color::from_rgba(46, 68, 102, 255).to_u32();
        cfg.heading_colors = [Some(h1), Some(h2), Some(h3), None, None, None];
        cfg.body_color = Some(Color::from_rgba(26, 30, 36, 255).to_u32());
        cfg.code_text_color = Some(Color::from_rgba(156, 46, 30, 255).to_u32());
        cfg.code_bg_color = Some(Color::from_rgba(222, 228, 236, 220).to_u32());
        cfg.code_block_bg_color = Some(Color::from_rgba(234, 238, 244, 255).to_u32());
        cfg.code_block_border_color = Some(Color::from_rgba(182, 190, 204, 255).to_u32());
        cfg.blockquote_bar_color = Some(Color::from_rgba(52, 112, 200, 220).to_u32());
        cfg.blockquote_bg_color = Some(Color::from_rgba(216, 228, 244, 90).to_u32());
        cfg.blockquote_text_color = Some(Color::from_rgba(78, 88, 102, 255).to_u32());
        cfg
    }

    /// Overrides the maximum wrapping width in pixels (`<= 0.0` = auto).
    #[inline]
    pub const fn with_wrap_width(mut self, width: f32) -> Self {
        self.wrap_width = width;
        self
    }

    /// Controls whether link URL tooltips are shown on hover.
    #[inline]
    pub const fn with_link_tooltips(mut self, enabled: bool) -> Self {
        self.link_show_url_tooltip = enabled;
        self
    }

    /// Controls whether link underlines are only drawn while hovered/focused.
    #[inline]
    pub const fn with_hover_underlines(mut self, hover_only: bool) -> Self {
        self.link_underline_on_hover_only = hover_only;
        self
    }

    /// Returns the clamped scale multiplier for heading `level` (`1..=6`).
    #[inline]
    pub fn heading_scale(&self, level: u8) -> f32 {
        let idx = heading_index(level);
        let s = self.heading_scales[idx];
        if s > 0.0 && s.is_finite() { s } else { 1.0 }
    }

    /// Resolves body color against `ctx`.
    #[inline]
    pub fn resolve_body_color(&self, ctx: &Context) -> u32 {
        self.body_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::Text))
    }

    /// Resolves heading color for `level` (`1..=6`).
    #[inline]
    pub fn resolve_heading_color(&self, ctx: &Context, level: u8) -> u32 {
        self.heading_colors[heading_index(level)].unwrap_or_else(|| self.resolve_body_color(ctx))
    }

    /// Resolves inline/block code text color.
    #[inline]
    pub fn resolve_code_text_color(&self, ctx: &Context) -> u32 {
        self.code_text_color
            .unwrap_or_else(|| self.resolve_body_color(ctx))
    }

    /// Resolves inline code pill background color.
    #[inline]
    pub fn resolve_code_bg_color(&self, ctx: &Context) -> u32 {
        self.code_bg_color
            .unwrap_or_else(|| scale_alpha(ctx.get_color_u32(Col::FrameBg), 0.72))
    }

    /// Resolves fenced code block background color.
    #[inline]
    pub fn resolve_code_block_bg_color(&self, ctx: &Context) -> u32 {
        self.code_block_bg_color
            .unwrap_or_else(|| darken_rgb(ctx.get_color_u32(Col::FrameBg), 0.65))
    }

    /// Resolves fenced code block border color.
    #[inline]
    pub fn resolve_code_block_border_color(&self, ctx: &Context) -> u32 {
        self.code_block_border_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::Border))
    }

    /// Resolves fenced code block language label color.
    #[inline]
    pub fn resolve_code_block_lang_color(&self, ctx: &Context) -> u32 {
        self.code_block_lang_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::TextDisabled))
    }

    /// Resolves blockquote accent bar color.
    #[inline]
    pub fn resolve_blockquote_bar_color(&self, ctx: &Context) -> u32 {
        self.blockquote_bar_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::Separator))
    }

    /// Resolves blockquote subtle background tint color.
    #[inline]
    pub fn resolve_blockquote_bg_color(&self, ctx: &Context) -> u32 {
        self.blockquote_bg_color
            .unwrap_or_else(|| scale_alpha(ctx.get_color_u32(Col::FrameBg), 0.22))
    }

    /// Resolves blockquote text color.
    #[inline]
    pub fn resolve_blockquote_text_color(&self, ctx: &Context) -> u32 {
        self.blockquote_text_color.unwrap_or_else(|| {
            lerp_color(
                self.resolve_body_color(ctx),
                ctx.get_color_u32(Col::TextDisabled),
                0.45,
            )
        })
    }

    /// Resolves bullet marker color.
    #[inline]
    pub fn resolve_bullet_color(&self, ctx: &Context) -> u32 {
        self.bullet_color
            .unwrap_or_else(|| self.resolve_body_color(ctx))
    }

    /// Resolves horizontal rule color.
    #[inline]
    pub fn resolve_hr_color(&self, ctx: &Context) -> u32 {
        self.hr_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::Separator))
    }

    /// Resolves strikethrough stroke color.
    #[inline]
    pub fn resolve_strikethrough_color(&self, ctx: &Context) -> u32 {
        self.strikethrough_color
            .unwrap_or_else(|| scale_alpha(self.resolve_body_color(ctx), 0.78))
    }

    /// Resolves `(text_col, underline_col)` for a link interaction state.
    pub fn resolve_link_colors(
        &self,
        ctx: &Context,
        hovered: bool,
        held: bool,
        focused: bool,
    ) -> (u32, u32) {
        let base = self
            .link_color
            .unwrap_or_else(|| ctx.get_color_u32(Col::TextLink));
        if held && hovered {
            let active = self
                .link_active_color
                .unwrap_or_else(|| ctx.get_color_u32(Col::ButtonActive));
            (active, active)
        } else if hovered || held || focused {
            let hov = self
                .link_hover_color
                .unwrap_or_else(|| brighten_rgb(base, LINK_HOVER_BRIGHTEN));
            (hov, hov)
        } else {
            (base, scale_alpha(base, LINK_IDLE_UNDERLINE_ALPHA))
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation block / line parser
// ---------------------------------------------------------------------------

/// Parses a single Markdown line into an [`MdParsedLine`] using zero heap
/// allocations and default tab/list indentation settings.
///
/// Pass a mutable [`MdFenceState`] across consecutive lines of a document so
/// fenced code blocks (```` ``` ```` and `~~~`) are tracked faithfully.
#[inline]
pub fn parse_markdown_line<'a>(line: &'a str, fence: &mut MdFenceState) -> MdParsedLine<'a> {
    parse_markdown_line_ex(line, fence, DEFAULT_TAB_WIDTH, DEFAULT_LIST_INDENT_SPACES)
}

/// Extended variant of [`parse_markdown_line`] accepting explicit `tab_width`
/// and `list_indent_spaces` values.
pub fn parse_markdown_line_ex<'a>(
    line: &'a str,
    fence: &mut MdFenceState,
    tab_width: u16,
    list_indent_spaces: u16,
) -> MdParsedLine<'a> {
    let raw = strip_line_ending(line);
    let tab_w = tab_width.max(1);
    let indent_step = list_indent_spaces.max(1);
    let (indent_cols, rest) = measure_leading_indent(raw, tab_w);

    // 1. Inside an active fenced code block: only a matching closing fence exits.
    if fence.active {
        if indent_cols <= MAX_BLOCK_LEADING_SPACES
            && let Some((fence_char, fence_len, info)) = parse_fence_run(rest)
            && fence.matches_closing(fence_char, fence_len)
            && is_ascii_blank(info)
        {
            fence.reset();
            return MdParsedLine {
                kind: MdBlockKind::CodeFence {
                    opening: false,
                    fence_char,
                    fence_len,
                },
                content: "",
                lang: "",
                indent_cols,
                raw,
            };
        }
        return MdParsedLine {
            kind: MdBlockKind::CodeLine,
            content: raw,
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 2. Blank line.
    if rest.is_empty() {
        return MdParsedLine {
            kind: MdBlockKind::Blank,
            content: "",
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 3. Opening fenced code block (``` or ~~~).
    if indent_cols <= MAX_BLOCK_LEADING_SPACES
        && let Some((fence_char, fence_len, info)) = parse_fence_run(rest)
    {
        // Per CommonMark, backtick fence info strings may not contain backticks.
        let valid_info = fence_char != '`' || !info.contains('`');
        if valid_info {
            let lang = info
                .trim_matches(|c: char| c == ' ' || c == '\t')
                .split(|c: char| c == ' ' || c == '\t')
                .next()
                .unwrap_or("");
            fence.active = true;
            fence.fence_char = fence_char;
            fence.fence_len = fence_len;
            return MdParsedLine {
                kind: MdBlockKind::CodeFence {
                    opening: true,
                    fence_char,
                    fence_len,
                },
                content: info.trim_matches(|c: char| c == ' ' || c == '\t'),
                lang,
                indent_cols,
                raw,
            };
        }
    }

    // 4. Blockquote (`> ...`, `>> ...`, `> > ...`).
    if indent_cols <= MAX_BLOCK_LEADING_SPACES
        && let Some((depth, content)) = parse_blockquote_prefix(rest)
    {
        return MdParsedLine {
            kind: MdBlockKind::Blockquote { depth },
            content,
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 5. Horizontal rule (`---`, `***`, `___`), checked before bullet markers
    //    so `***` and `- - -` are not misclassified as bullets.
    if indent_cols <= MAX_BLOCK_LEADING_SPACES && is_horizontal_rule(rest) {
        return MdParsedLine {
            kind: MdBlockKind::HorizontalRule,
            content: "",
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 6. ATX Heading (`#` .. `######` followed by blank or end-of-line).
    if indent_cols <= MAX_BLOCK_LEADING_SPACES
        && let Some((level, content)) = parse_atx_heading(rest)
    {
        return MdParsedLine {
            kind: MdBlockKind::Heading(level),
            content,
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 7. Unordered bullet list item (`-`, `*`, `+`).
    if let Some((marker, content)) = parse_bullet_prefix(rest) {
        let depth = (indent_cols / indent_step).min(u8::MAX as u16) as u8;
        return MdParsedLine {
            kind: MdBlockKind::BulletItem { depth, marker },
            content,
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 8. Ordered numbered list item (`1. `, `2) `).
    if let Some((number, delimiter, content)) = parse_numbered_prefix(rest) {
        let depth = (indent_cols / indent_step).min(u8::MAX as u16) as u8;
        return MdParsedLine {
            kind: MdBlockKind::NumberedItem {
                depth,
                number,
                delimiter,
            },
            content,
            lang: "",
            indent_cols,
            raw,
        };
    }

    // 9. Fallback: plain paragraph line.
    MdParsedLine {
        kind: MdBlockKind::Paragraph,
        content: rest,
        lang: "",
        indent_cols,
        raw,
    }
}

/// Strips a single trailing `\r\n`, `\n`, or `\r` from `line`.
#[inline]
pub fn strip_line_ending(line: &str) -> &str {
    if let Some(s) = line.strip_suffix('\n') {
        s.strip_suffix('\r').unwrap_or(s)
    } else {
        line.strip_suffix('\r').unwrap_or(line)
    }
}

/// Counts leading ASCII space/tab indentation columns and returns `(cols, rest)`.
fn measure_leading_indent(line: &str, tab_width: u16) -> (u16, &str) {
    let bytes = line.as_bytes();
    let mut cols: u16 = 0;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b' ' => {
                cols = cols.saturating_add(1);
                i += 1;
            }
            b'\t' => {
                let rem = cols % tab_width;
                cols = cols.saturating_add(tab_width - rem);
                i += 1;
            }
            _ => break,
        }
    }
    (cols, &line[i..])
}

#[inline]
fn is_ascii_blank(s: &str) -> bool {
    s.bytes().all(|b| b == b' ' || b == b'\t')
}

/// Parses a code fence run (`>= 3` repeated ``'`'`` or `'~'`).
fn parse_fence_run(s: &str) -> Option<(char, u8, &str)> {
    let bytes = s.as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let ch = bytes[0];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let mut n = 0usize;
    while n < bytes.len() && bytes[n] == ch {
        n += 1;
    }
    if n < 3 {
        return None;
    }
    Some((ch as char, n.min(u8::MAX as usize) as u8, &s[n..]))
}

/// Parses one or more leading `>` blockquote markers (with optional single
/// space/tab after each marker).
fn parse_blockquote_prefix(s: &str) -> Option<(u8, &str)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'>') {
        return None;
    }
    let mut i = 0usize;
    let mut depth: u8 = 0;
    while i < bytes.len() && bytes[i] == b'>' {
        depth = depth.saturating_add(1);
        i += 1;
        if i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        // Allow optional extra spaces before a nested `>`.
        let mut peek = i;
        while peek < bytes.len() && bytes[peek] == b' ' {
            peek += 1;
        }
        if peek < bytes.len() && bytes[peek] == b'>' {
            i = peek;
        } else {
            break;
        }
    }
    Some((depth, &s[i..]))
}

/// Returns `true` if `s` is a thematic break (`---`, `***`, `___`, optionally
/// interspersed with spaces/tabs).
fn is_horizontal_rule(s: &str) -> bool {
    let bytes = s.as_bytes();
    let Some(&marker) = bytes.first() else {
        return false;
    };
    if !matches!(marker, b'-' | b'*' | b'_') {
        return false;
    }
    let mut count = 0usize;
    for &b in bytes {
        if b == marker {
            count += 1;
        } else if b != b' ' && b != b'\t' {
            return false;
        }
    }
    count >= 3
}

/// Parses an ATX heading (`#` .. `######`) and strips any optional closing `#`
/// sequence preceded by whitespace.
fn parse_atx_heading(s: &str) -> Option<(u8, &str)> {
    let bytes = s.as_bytes();
    let mut level = 0usize;
    while level < bytes.len() && bytes[level] == b'#' {
        level += 1;
    }
    if level == 0 || level > MAX_HEADING_LEVEL as usize {
        return None;
    }
    if level < bytes.len() && bytes[level] != b' ' && bytes[level] != b'\t' {
        return None;
    }
    let mut content = &s[level..];
    content = content.trim_start_matches(|c: char| c == ' ' || c == '\t');
    content = content.trim_end_matches(|c: char| c == ' ' || c == '\t');

    // Strip optional closing ATX `#` sequence if preceded by whitespace or alone.
    let cb = content.as_bytes();
    if !cb.is_empty() && cb[cb.len() - 1] == b'#' {
        let mut end = cb.len();
        while end > 0 && cb[end - 1] == b'#' {
            end -= 1;
        }
        if end == 0 {
            content = "";
        } else if cb[end - 1] == b' ' || cb[end - 1] == b'\t' {
            content = content[..end].trim_end_matches(|c: char| c == ' ' || c == '\t');
        }
    }

    Some((level as u8, content))
}

/// Parses an unordered list bullet marker (`-`, `*`, or `+`).
fn parse_bullet_prefix(s: &str) -> Option<(char, &str)> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let marker = bytes[0];
    if !matches!(marker, b'-' | b'*' | b'+') {
        return None;
    }
    if bytes.len() == 1 {
        return Some((marker as char, ""));
    }
    if bytes[1] == b' ' || bytes[1] == b'\t' {
        let content = s[2..].trim_start_matches(|c: char| c == ' ' || c == '\t');
        return Some((marker as char, content));
    }
    None
}

/// Parses an ordered list marker (`1. `, `2) `, etc., up to 9 digits).
fn parse_numbered_prefix(s: &str) -> Option<(u32, char, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut value: u32 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        if i >= MAX_ORDERED_LIST_DIGITS {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add((bytes[i] - b'0') as u32)?;
        i += 1;
    }
    if i == 0 || i >= bytes.len() {
        return None;
    }
    let delim = bytes[i];
    if delim != b'.' && delim != b')' {
        return None;
    }
    i += 1;
    if i == bytes.len() {
        return Some((value, delim as char, ""));
    }
    if bytes[i] == b' ' || bytes[i] == b'\t' {
        let content = s[i + 1..].trim_start_matches(|c: char| c == ' ' || c == '\t');
        return Some((value, delim as char, content));
    }
    None
}

// ---------------------------------------------------------------------------
// Zero-allocation inline span parser
// ---------------------------------------------------------------------------

/// Internal delimiter kind tracked on [`InlineSpanIter`]'s fixed stack.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DelimKind {
    Star1,
    Star2,
    Star3,
    Under1,
    Under2,
    Under3,
    Tilde2,
}

impl DelimKind {
    #[inline]
    const fn marker_byte(self) -> u8 {
        match self {
            Self::Star1 | Self::Star2 | Self::Star3 => b'*',
            Self::Under1 | Self::Under2 | Self::Under3 => b'_',
            Self::Tilde2 => b'~',
        }
    }

    #[inline]
    const fn marker_len(self) -> usize {
        match self {
            Self::Star1 | Self::Under1 => 1,
            Self::Star2 | Self::Under2 | Self::Tilde2 => 2,
            Self::Star3 | Self::Under3 => 3,
        }
    }

    #[inline]
    const fn style_bits(self) -> MdSpanStyle {
        match self {
            Self::Star1 | Self::Under1 => MdSpanStyle::ITALIC,
            Self::Star2 | Self::Under2 => MdSpanStyle::BOLD,
            Self::Star3 | Self::Under3 => MdSpanStyle(MdSpanStyle::BOLD.0 | MdSpanStyle::ITALIC.0),
            Self::Tilde2 => MdSpanStyle::STRIKETHROUGH,
        }
    }
}

/// Zero-allocation pull iterator yielding [`MdSpan`] slices borrowed from an
/// input Markdown string.
///
/// Construct via [`parse_inline_spans`] or [`parse_inline_spans_ex`].
#[derive(Clone, Debug)]
pub struct InlineSpanIter<'a> {
    src: &'a str,
    pos: usize,
    allow_escapes: bool,
    allow_autolinks: bool,
    style: MdSpanStyle,
    in_link: bool,
    link_url: &'a str,
    link_title: &'a str,
    link_end: usize,
    link_after: usize,
    link_delim_floor: usize,
    delim_stack: [DelimKind; MAX_INLINE_DELIMS],
    delim_len: usize,
}

/// Returns a zero-allocation iterator over inline [`MdSpan`] slices in `text`.
///
/// Backslash escapes and angle-bracket autolinks are enabled by default.
#[inline]
pub fn parse_inline_spans<'a>(text: &'a str) -> InlineSpanIter<'a> {
    parse_inline_spans_ex(text, true, true)
}

/// Extended variant of [`parse_inline_spans`] allowing callers to toggle
/// backslash escapes and angle-bracket autolink recognition.
#[inline]
pub const fn parse_inline_spans_ex<'a>(
    text: &'a str,
    allow_escapes: bool,
    allow_autolinks: bool,
) -> InlineSpanIter<'a> {
    InlineSpanIter {
        src: text,
        pos: 0,
        allow_escapes,
        allow_autolinks,
        style: MdSpanStyle::NONE,
        in_link: false,
        link_url: "",
        link_title: "",
        link_end: 0,
        link_after: 0,
        link_delim_floor: 0,
        delim_stack: [DelimKind::Star1; MAX_INLINE_DELIMS],
        delim_len: 0,
    }
}

/// Parses inline spans from `text` into the caller-supplied slice `out`,
/// returning the number of spans written. Zero heap allocations.
pub fn parse_inline_spans_into<'a>(text: &'a str, out: &mut [MdSpan<'a>]) -> usize {
    let mut written = 0usize;
    for span in parse_inline_spans(text) {
        if written >= out.len() {
            break;
        }
        out[written] = span;
        written += 1;
    }
    written
}

/// Visits every parsed inline [`MdSpan`] in `text` via `on_span` with zero
/// heap allocations and no output capacity limit.
#[inline]
pub fn parse_inline_spans_visit<'a>(text: &'a str, mut on_span: impl FnMut(MdSpan<'a>)) {
    for span in parse_inline_spans(text) {
        on_span(span);
    }
}

impl<'a> InlineSpanIter<'a> {
    #[inline]
    fn active_limit(&self) -> usize {
        if self.in_link {
            self.link_end
        } else {
            self.src.len()
        }
    }

    #[inline]
    fn recompute_style(&mut self) {
        let mut s = MdSpanStyle::NONE;
        for i in 0..self.delim_len {
            s.insert(self.delim_stack[i].style_bits());
        }
        if self.in_link {
            s.insert(MdSpanStyle::LINK);
        }
        self.style = s;
    }

    #[inline]
    fn make_span(&self, text: &'a str, extra: MdSpanStyle) -> MdSpan<'a> {
        let style = self.style | extra;
        if self.in_link {
            MdSpan::link(text, self.link_url, self.link_title, style)
        } else {
            MdSpan::styled(text, style)
        }
    }

    #[inline]
    fn exit_link_if_at_end(&mut self) {
        if self.in_link && self.pos >= self.link_end {
            self.pos = self.link_after;
            self.in_link = false;
            self.link_url = "";
            self.link_title = "";
            self.delim_len = self.link_delim_floor;
            self.recompute_style();
        }
    }

    #[inline]
    fn can_close_top_delim(&self, bytes: &[u8], limit: usize) -> bool {
        if self.delim_len == 0 {
            return false;
        }
        let top = self.delim_stack[self.delim_len - 1];
        let b = top.marker_byte();
        let need = top.marker_len();
        if self.pos + need > limit {
            return false;
        }
        if !bytes[self.pos..self.pos + need].iter().all(|&x| x == b) {
            return false;
        }
        if b == b'_' && !can_close_underscore(self.src, self.pos, self.pos + need, limit) {
            return false;
        }
        true
    }

    #[inline]
    fn try_close_top_delim(&mut self, bytes: &[u8], limit: usize) -> bool {
        if !self.can_close_top_delim(bytes, limit) {
            return false;
        }
        let need = self.delim_stack[self.delim_len - 1].marker_len();
        self.pos += need;
        self.delim_len -= 1;
        self.recompute_style();
        true
    }

    fn peek_open_delim(&self, bytes: &[u8], limit: usize) -> Option<(DelimKind, usize)> {
        if self.delim_len >= MAX_INLINE_DELIMS {
            return None;
        }
        let b = bytes[self.pos];
        if !matches!(b, b'*' | b'_' | b'~') {
            return None;
        }
        let run = count_byte_run(bytes, self.pos, limit, b);

        // Match the delimiter run length exactly so an unclosed multi-char run
        // (e.g. `**`) never pairs with another byte inside the same run.
        if b == b'~' {
            if run >= 2
                && !self.style.is_strikethrough()
                && find_closing_delim(self.src, self.pos + run, limit, b'~', 2, self.allow_escapes)
                    .is_some()
            {
                return Some((DelimKind::Tilde2, 2));
            }
            return None;
        }

        let is_under = b == b'_';
        if run >= 3
            && !self.style.is_bold()
            && !self.style.is_italic()
            && (!is_under || can_open_underscore(self.src, self.pos, self.pos + 3, limit))
            && find_closing_delim(self.src, self.pos + 3, limit, b, 3, self.allow_escapes).is_some()
        {
            let kind = if is_under {
                DelimKind::Under3
            } else {
                DelimKind::Star3
            };
            return Some((kind, 3));
        }

        if run == 2
            && !self.style.is_bold()
            && (!is_under || can_open_underscore(self.src, self.pos, self.pos + 2, limit))
            && find_closing_delim(self.src, self.pos + 2, limit, b, 2, self.allow_escapes).is_some()
        {
            let kind = if is_under {
                DelimKind::Under2
            } else {
                DelimKind::Star2
            };
            return Some((kind, 2));
        }

        if run == 1
            && !self.style.is_italic()
            && (!is_under || can_open_underscore(self.src, self.pos, self.pos + 1, limit))
            && find_closing_delim(self.src, self.pos + 1, limit, b, 1, self.allow_escapes).is_some()
        {
            let kind = if is_under {
                DelimKind::Under1
            } else {
                DelimKind::Star1
            };
            return Some((kind, 1));
        }

        None
    }

    fn try_open_delim(&mut self, bytes: &[u8], limit: usize) -> bool {
        let Some((kind, advance)) = self.peek_open_delim(bytes, limit) else {
            return false;
        };
        self.delim_stack[self.delim_len] = kind;
        self.delim_len += 1;
        self.pos += advance;
        self.recompute_style();
        true
    }

    /// Returns `true` if `self.pos` begins an active inline construct (closing
    /// delimiter, valid escape, matched code span, link, autolink, or opening
    /// delimiter). Used to keep literal punctuation (e.g. intraword `_` or
    /// unclosed `*`/`**`/`~~`) coalesced inside a single plain text span.
    fn starts_active_token(&self, bytes: &[u8], limit: usize) -> bool {
        if self.can_close_top_delim(bytes, limit) {
            return true;
        }
        let b = bytes[self.pos];
        match b {
            b'\\' => {
                self.allow_escapes
                    && self.pos + 1 < limit
                    && is_ascii_md_escapable(bytes[self.pos + 1])
            }
            b'`' => {
                let tick_len = count_byte_run(bytes, self.pos, limit, b'`');
                find_closing_backticks(bytes, self.pos + tick_len, limit, tick_len).is_some()
            }
            b'[' => !self.in_link && parse_inline_link(self.src, self.pos, self.allow_escapes).is_some(),
            b'<' => {
                !self.in_link
                    && self.allow_autolinks
                    && parse_autolink(self.src, self.pos, limit).is_some()
            }
            b'*' | b'_' | b'~' => self.peek_open_delim(bytes, limit).is_some(),
            _ => false,
        }
    }
}

impl<'a> Iterator for InlineSpanIter<'a> {
    type Item = MdSpan<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.src.as_bytes();

        loop {
            self.exit_link_if_at_end();
            let limit = self.active_limit();
            if self.pos >= limit {
                if self.in_link {
                    continue;
                }
                return None;
            }

            // 1. Check whether the current byte closes the top open delimiter.
            if self.try_close_top_delim(bytes, limit) {
                continue;
            }

            let b = bytes[self.pos];

            // 2. Backslash escape of ASCII punctuation.
            if b == b'\\' && self.allow_escapes && self.pos + 1 < limit {
                let next_b = bytes[self.pos + 1];
                if is_ascii_md_escapable(next_b) {
                    let ch_slice = &self.src[self.pos + 1..self.pos + 2];
                    self.pos += 2;
                    return Some(self.make_span(ch_slice, MdSpanStyle::NONE));
                }
            }

            // 3. Inline code span (`...` or ``...``).
            if b == b'`' {
                let tick_len = count_byte_run(bytes, self.pos, limit, b'`');
                let after_open = self.pos + tick_len;
                if let Some(close_start) = find_closing_backticks(bytes, after_open, limit, tick_len)
                {
                    let inner = trim_code_span_padding(&self.src[after_open..close_start]);
                    self.pos = close_start + tick_len;
                    if !inner.is_empty() {
                        return Some(self.make_span(inner, MdSpanStyle::CODE));
                    }
                    continue;
                }
                // Unmatched backtick run: emit verbatim so we never stall.
                let raw_ticks = &self.src[self.pos..after_open];
                self.pos = after_open;
                return Some(self.make_span(raw_ticks, MdSpanStyle::NONE));
            }

            // 4. Inline link `[label](url "title")` (not nested inside another link).
            if b == b'['
                && !self.in_link
                && let Some(parsed) = parse_inline_link(self.src, self.pos, self.allow_escapes)
            {
                self.in_link = true;
                self.link_url = parsed.url;
                self.link_title = parsed.title;
                self.link_end = parsed.label_end;
                self.link_after = parsed.after_pos;
                self.link_delim_floor = self.delim_len;
                self.pos = parsed.label_start;
                self.recompute_style();
                continue;
            }

            // 5. Angle-bracket autolink `<https://...>` / `<mailto:...>`.
            if b == b'<'
                && !self.in_link
                && self.allow_autolinks
                && let Some((url, after_pos)) = parse_autolink(self.src, self.pos, limit)
            {
                self.pos = after_pos;
                return Some(MdSpan::link(
                    url,
                    url,
                    "",
                    self.style | MdSpanStyle::LINK | MdSpanStyle::AUTOLINK,
                ));
            }

            // 6. Opening emphasis / strikethrough delimiter.
            if matches!(b, b'*' | b'_' | b'~') && self.try_open_delim(bytes, limit) {
                continue;
            }

            // 7. Plain text run up to the next active inline construct.
            let start = self.pos;
            if matches!(b, b'*' | b'_' | b'~' | b'`') {
                self.pos += count_byte_run(bytes, self.pos, limit, b);
            } else {
                self.pos = advance_one_byte_or_char(self.src, self.pos, limit);
            }
            while self.pos < limit {
                let nb = bytes[self.pos];
                if is_inline_special_byte(nb, self.allow_escapes, self.allow_autolinks) {
                    if self.starts_active_token(bytes, limit) {
                        break;
                    }
                    if matches!(nb, b'*' | b'_' | b'~' | b'`') {
                        self.pos += count_byte_run(bytes, self.pos, limit, nb);
                        continue;
                    }
                }
                self.pos = advance_one_byte_or_char(self.src, self.pos, limit);
            }
            if self.pos > start {
                return Some(self.make_span(&self.src[start..self.pos], MdSpanStyle::NONE));
            }
        }
    }
}

#[inline]
fn is_inline_special_byte(b: u8, allow_escapes: bool, allow_autolinks: bool) -> bool {
    matches!(b, b'*' | b'_' | b'~' | b'`' | b'[')
        || (allow_escapes && b == b'\\')
        || (allow_autolinks && b == b'<')
}

#[inline]
fn is_ascii_md_escapable(b: u8) -> bool {
    b.is_ascii_punctuation()
}

#[inline]
fn count_byte_run(bytes: &[u8], start: usize, limit: usize, target: u8) -> usize {
    let mut i = start;
    while i < limit && bytes[i] == target {
        i += 1;
    }
    i - start
}

/// Advances past one ASCII byte (guaranteed char boundary) or one UTF-8 char.
#[inline]
fn advance_one_byte_or_char(src: &str, pos: usize, limit: usize) -> usize {
    if pos >= limit {
        return limit;
    }
    let b = src.as_bytes()[pos];
    if b < 0x80 {
        pos + 1
    } else {
        src[pos..limit]
            .chars()
            .next()
            .map_or(limit, |c| (pos + c.len_utf8()).min(limit))
    }
}

#[inline]
fn prev_char(src: &str, pos: usize) -> Option<char> {
    src[..pos].chars().next_back()
}

#[inline]
fn next_char(src: &str, pos: usize, limit: usize) -> Option<char> {
    src[pos..limit].chars().next()
}

/// CommonMark-style intraword underscore suppression for opening `_`..`___`.
#[inline]
fn can_open_underscore(src: &str, start: usize, end: usize, limit: usize) -> bool {
    let after = next_char(src, end, limit);
    if after.is_none() || after.is_some_and(char::is_whitespace) {
        return false;
    }
    let before = prev_char(src, start);
    if let Some(p) = before
        && p.is_alphanumeric()
    {
        return false;
    }
    true
}

/// CommonMark-style intraword underscore suppression for closing `_`..`___`.
#[inline]
fn can_close_underscore(src: &str, start: usize, end: usize, limit: usize) -> bool {
    let before = prev_char(src, start);
    if before.is_none() || before.is_some_and(char::is_whitespace) {
        return false;
    }
    let after = next_char(src, end, limit);
    if let Some(n) = after
        && n.is_alphanumeric()
    {
        return false;
    }
    true
}

/// Searches forward for an exact-length backtick closing run (`tick_len`).
fn find_closing_backticks(bytes: &[u8], start: usize, limit: usize, tick_len: usize) -> Option<usize> {
    let mut i = start;
    while i < limit {
        if bytes[i] == b'`' {
            let run = count_byte_run(bytes, i, limit, b'`');
            if run == tick_len {
                return Some(i);
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

/// CommonMark rule: strip one leading and one trailing ASCII space from a code
/// span if it starts and ends with `' '` and is not solely spaces.
#[inline]
fn trim_code_span_padding(inner: &str) -> &str {
    let bytes = inner.as_bytes();
    if bytes.len() >= 2
        && bytes[0] == b' '
        && bytes[bytes.len() - 1] == b' '
        && bytes.iter().any(|&b| b != b' ')
    {
        &inner[1..inner.len() - 1]
    } else {
        inner
    }
}

/// Searches forward for a matching closing delimiter run of `(marker, len)`,
/// skipping escaped characters and inline code spans.
fn find_closing_delim(
    src: &str,
    start: usize,
    limit: usize,
    marker: u8,
    len: usize,
    allow_escapes: bool,
) -> Option<usize> {
    let bytes = src.as_bytes();
    // An opening delimiter immediately followed by whitespace is not emphasis.
    if start >= limit || next_char(src, start, limit).is_some_and(char::is_whitespace) {
        return None;
    }
    let mut i = start;
    while i < limit {
        let b = bytes[i];
        if b == b'\\' && allow_escapes && i + 1 < limit && bytes[i + 1].is_ascii() {
            i += 2;
            continue;
        }
        if b == b'`' {
            let tick_len = count_byte_run(bytes, i, limit, b'`');
            if let Some(close) = find_closing_backticks(bytes, i + tick_len, limit, tick_len) {
                i = close + tick_len;
            } else {
                i += tick_len;
            }
            continue;
        }
        if b == marker {
            let run = count_byte_run(bytes, i, limit, marker);
            if run >= len {
                let valid = if marker == b'_' {
                    can_close_underscore(src, i, i + len, limit)
                } else {
                    prev_char(src, i).is_some_and(|c| !c.is_whitespace())
                };
                if valid {
                    return Some(i);
                }
            }
            i += run;
            continue;
        }
        i += 1;
    }
    None
}

struct ParsedInlineLink<'a> {
    label_start: usize,
    label_end: usize,
    url: &'a str,
    title: &'a str,
    after_pos: usize,
}

/// Parses `[label](url)` or `[label](url "title")` starting at `start` (`'['`).
fn parse_inline_link<'a>(
    src: &'a str,
    start: usize,
    allow_escapes: bool,
) -> Option<ParsedInlineLink<'a>> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    if start >= len || bytes[start] != b'[' {
        return None;
    }

    // Find matching closing `]` respecting escapes, code spans, and nested `[]`.
    let mut i = start + 1;
    let mut bracket_depth: usize = 0;
    let mut label_end = None;
    while i < len {
        let b = bytes[i];
        if b == b'\\' && allow_escapes && i + 1 < len && bytes[i + 1].is_ascii() {
            i += 2;
            continue;
        }
        if b == b'`' {
            let tick_len = count_byte_run(bytes, i, len, b'`');
            if let Some(close) = find_closing_backticks(bytes, i + tick_len, len, tick_len) {
                i = close + tick_len;
            } else {
                i += tick_len;
            }
            continue;
        }
        if b == b'[' {
            bracket_depth += 1;
        } else if b == b']' {
            if bracket_depth == 0 {
                label_end = Some(i);
                break;
            }
            bracket_depth -= 1;
        }
        i += 1;
    }

    let label_end = label_end?;
    // Require `(` immediately after `]`.
    if label_end + 1 >= len || bytes[label_end + 1] != b'(' {
        return None;
    }

    let mut p = label_end + 2;
    while p < len && matches!(bytes[p], b' ' | b'\t') {
        p += 1;
    }

    // Parse destination URL (either `<...>` or balanced-paren unbracketed).
    let url: &'a str;
    if p < len && bytes[p] == b'<' {
        let url_start = p + 1;
        p = url_start;
        while p < len && bytes[p] != b'>' && bytes[p] != b'\n' && bytes[p] != b'\r' {
            if bytes[p] == b'\\' && allow_escapes && p + 1 < len && bytes[p + 1].is_ascii() {
                p += 2;
            } else {
                p += 1;
            }
        }
        if p >= len || bytes[p] != b'>' {
            return None;
        }
        url = &src[url_start..p];
        p += 1;
    } else {
        let url_start = p;
        let mut paren_depth: usize = 0;
        while p < len {
            let b = bytes[p];
            if b == b'\\' && allow_escapes && p + 1 < len && bytes[p + 1].is_ascii() {
                p += 2;
                continue;
            }
            if b == b'(' {
                paren_depth += 1;
            } else if b == b')' {
                if paren_depth == 0 {
                    break;
                }
                paren_depth -= 1;
            } else if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            p += 1;
        }
        if paren_depth != 0 {
            return None;
        }
        url = &src[url_start..p];
    }

    while p < len && matches!(bytes[p], b' ' | b'\t') {
        p += 1;
    }

    // Optional quoted title ("..." or '...').
    let mut title: &'a str = "";
    if p < len && (bytes[p] == b'"' || bytes[p] == b'\'') {
        let quote = bytes[p];
        let title_start = p + 1;
        p = title_start;
        while p < len && bytes[p] != quote {
            if bytes[p] == b'\\' && allow_escapes && p + 1 < len && bytes[p + 1].is_ascii() {
                p += 2;
            } else {
                p += 1;
            }
        }
        if p >= len || bytes[p] != quote {
            return None;
        }
        title = &src[title_start..p];
        p += 1;
        while p < len && matches!(bytes[p], b' ' | b'\t') {
            p += 1;
        }
    }

    if p >= len || bytes[p] != b')' {
        return None;
    }

    Some(ParsedInlineLink {
        label_start: start + 1,
        label_end,
        url,
        title,
        after_pos: p + 1,
    })
}

/// Parses an angle-bracket autolink (`<http://...>`, `<https://...>`, `<mailto:...>`).
fn parse_autolink<'a>(src: &'a str, start: usize, limit: usize) -> Option<(&'a str, usize)> {
    let bytes = src.as_bytes();
    if start >= limit || bytes[start] != b'<' {
        return None;
    }
    let mut p = start + 1;
    while p < limit {
        let b = bytes[p];
        if b == b'>' {
            let inner = &src[start + 1..p];
            if is_autolink_url(inner) {
                return Some((inner, p + 1));
            }
            return None;
        }
        if b == b'<' || b.is_ascii_whitespace() {
            return None;
        }
        p += 1;
    }
    None
}

#[inline]
fn is_autolink_url(s: &str) -> bool {
    if s.len() < 4 {
        return false;
    }
    // Check ASCII scheme prefix case-insensitively without allocation.
    let bytes = s.as_bytes();
    if starts_with_ignore_ascii_case(bytes, b"https://")
        || starts_with_ignore_ascii_case(bytes, b"http://")
        || starts_with_ignore_ascii_case(bytes, b"ftp://")
        || starts_with_ignore_ascii_case(bytes, b"mailto:")
    {
        return !s.contains(' ') && s.len() > 7;
    }
    false
}

#[inline]
fn starts_with_ignore_ascii_case(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if haystack.len() < needle_lower.len() {
        return false;
    }
    haystack[..needle_lower.len()]
        .iter()
        .zip(needle_lower.iter())
        .all(|(&a, &b)| a.to_ascii_lowercase() == b)
}

// ---------------------------------------------------------------------------
// RimGui Renderer
// ---------------------------------------------------------------------------

/// Renders a Markdown document into the current RimGui window with zero heap
/// allocations, returning the first clicked link (if any).
#[inline]
pub fn render_markdown<'a>(
    ctx: &mut Context,
    md: &'a str,
    config: &MarkdownConfig,
) -> Option<MdLinkClick<'a>> {
    render_markdown_ex(ctx, md, config).0
}

/// Estimates the rendered height (in pixels) of `md` for a given `wrap_width`
/// and `config` without modifying the window cursor or emitting draw commands.
pub fn measure_markdown_height(
    atlas: &FontAtlas,
    md: &str,
    wrap_width: f32,
    config: &MarkdownConfig,
) -> f32 {
    let effective_wrap = if wrap_width > 0.0 {
        wrap_width
    } else if config.wrap_width > 0.0 {
        config.wrap_width
    } else {
        f32::MAX
    };
    let font_size = atlas.font_size.max(1.0);
    let mut y = 0.0_f32;
    let mut fence = MdFenceState::new();
    let mut lines = md.split_inclusive('\n');

    while let Some(raw_line) = lines.next() {
        let parsed = parse_markdown_line_ex(
            raw_line,
            &mut fence,
            config.tab_width,
            config.list_indent_spaces,
        );
        match parsed.kind {
            MdBlockKind::Blank => {
                y += config.paragraph_spacing;
            }
            MdBlockKind::HorizontalRule => {
                y += config.hr_spacing_y * 2.0 + config.hr_thickness;
            }
            MdBlockKind::Heading(level) => {
                let idx = heading_index(level);
                let scale = config.heading_scale(level);
                let line_h = (font_size * scale * config.line_spacing_scale).ceil();
                y += config.heading_spacing_top[idx];
                let num_lines = count_wrapped_lines(
                    atlas,
                    parsed.content,
                    scale,
                    effective_wrap,
                    config,
                    MdSpanStyle::BOLD | MdSpanStyle::HEADING,
                );
                y += num_lines as f32 * line_h;
                if config.heading_underlines[idx] {
                    y += 2.0 + config.heading_underline_thickness;
                }
                y += config.heading_spacing_bottom[idx];
            }
            MdBlockKind::BulletItem { depth, .. } => {
                let indent = (depth as f32 + 1.0) * config.bullet_indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let num_lines = count_wrapped_lines(
                    atlas,
                    parsed.content,
                    1.0,
                    (effective_wrap - indent).max(font_size),
                    config,
                    MdSpanStyle::NONE,
                );
                y += num_lines as f32 * line_h;
            }
            MdBlockKind::NumberedItem { depth, .. } => {
                let indent = (depth as f32 + 1.0) * config.numbered_indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let num_lines = count_wrapped_lines(
                    atlas,
                    parsed.content,
                    1.0,
                    (effective_wrap - indent).max(font_size),
                    config,
                    MdSpanStyle::NONE,
                );
                y += num_lines as f32 * line_h;
            }
            MdBlockKind::Blockquote { depth } => {
                let indent = depth as f32 * config.blockquote_indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let num_lines = count_wrapped_lines(
                    atlas,
                    parsed.content,
                    1.0,
                    (effective_wrap - indent).max(font_size),
                    config,
                    MdSpanStyle::NONE,
                );
                y += num_lines as f32 * line_h;
            }
            MdBlockKind::CodeFence { opening: true, .. } => {
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let mut code_lines = 0usize;
                if config.show_code_fence_markers {
                    code_lines += 1;
                }
                while let Some(inner_raw) = lines.next() {
                    let inner = parse_markdown_line_ex(
                        inner_raw,
                        &mut fence,
                        config.tab_width,
                        config.list_indent_spaces,
                    );
                    if matches!(inner.kind, MdBlockKind::CodeFence { opening: false, .. }) {
                        if config.show_code_fence_markers {
                            code_lines += 1;
                        }
                        break;
                    }
                    code_lines += 1;
                }
                y += config.code_block_padding.y * 2.0 + code_lines.max(1) as f32 * line_h + 4.0;
            }
            MdBlockKind::CodeFence { opening: false, .. } | MdBlockKind::CodeLine => {
                y += (font_size * config.line_spacing_scale).ceil();
            }
            MdBlockKind::Paragraph => {
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let num_lines = count_wrapped_lines(
                    atlas,
                    parsed.content,
                    1.0,
                    effective_wrap,
                    config,
                    MdSpanStyle::NONE,
                );
                y += num_lines as f32 * line_h;
            }
        }
    }

    y
}

/// Extended variant of [`render_markdown`] that also returns
/// [`MarkdownRenderStats`].
pub fn render_markdown_ex<'a>(
    ctx: &mut Context,
    md: &'a str,
    config: &MarkdownConfig,
) -> (Option<MdLinkClick<'a>>, MarkdownRenderStats) {
    let mut stats = MarkdownRenderStats::default();
    let (skip_items, dl_idx, start_pos, base_x, work_max_x, win_clip, seed) = {
        let win = ctx.current_window();
        let seed = win.id_stack.last().copied().unwrap_or(win.id).raw();
        let base_x = win.dc.cursor_pos.x;
        (
            win.skip_items,
            win.draw_list_idx,
            win.dc.cursor_pos,
            base_x,
            win.work_rect.max.x,
            win.clip_rect,
            seed,
        )
    };
    if skip_items {
        return (None, stats);
    }

    let font_size = ctx.fonts.font_size.max(1.0);
    let wrap_max_x = if config.wrap_width > 0.0 {
        base_x + config.wrap_width
    } else if work_max_x > base_x {
        work_max_x
    } else {
        base_x + 4096.0
    };

    let mut cursor_y = start_pos.y;
    let mut max_x_reached = base_x;
    let mut clicked: Option<MdLinkClick<'a>> = None;
    let mut hovered_tooltip_url: Option<&'a str> = None;
    let mut fence = MdFenceState::new();
    let mut byte_cursor: usize = 0;
    let mut line_index: usize = 0;

    let mut iter = md.split_inclusive('\n');
    while let Some(raw_line) = iter.next() {
        let line_byte_start = byte_cursor;
        byte_cursor += raw_line.len();
        let cur_line_idx = line_index;
        line_index += 1;
        stats.lines_processed += 1;

        let parsed = parse_markdown_line_ex(
            raw_line,
            &mut fence,
            config.tab_width,
            config.list_indent_spaces,
        );

        match parsed.kind {
            MdBlockKind::Blank => {
                cursor_y += config.paragraph_spacing;
            }
            MdBlockKind::HorizontalRule => {
                stats.horizontal_rules_rendered += 1;
                cursor_y += config.hr_spacing_y;
                let hr_y = cursor_y.floor();
                let hr_col = config.resolve_hr_color(ctx);
                if wrap_max_x > base_x && config.hr_thickness > 0.0 {
                    ctx.draw_lists[dl_idx].add_line(
                        Vec2::new(base_x, hr_y),
                        Vec2::new(wrap_max_x, hr_y),
                        hr_col,
                        config.hr_thickness,
                    );
                    max_x_reached = max_x_reached.max(wrap_max_x);
                }
                cursor_y += config.hr_thickness + config.hr_spacing_y;
            }
            MdBlockKind::Heading(level) => {
                stats.headings_rendered += 1;
                let idx = heading_index(level);
                let scale = config.heading_scale(level);
                let line_h = (font_size * scale * config.line_spacing_scale).ceil();
                cursor_y += config.heading_spacing_top[idx];
                let h_col = config.resolve_heading_color(ctx, level);

                let content_offset = slice_byte_offset(md, parsed.content, line_byte_start);
                let mut layout = InlineLayoutState {
                    base_x,
                    wrap_max_x,
                    pen_x: base_x,
                    pen_y: cursor_y,
                    line_h,
                    scale,
                    max_x_reached,
                    base_col: h_col,
                    base_style: MdSpanStyle::BOLD | MdSpanStyle::HEADING,
                    win_clip,
                    dl_idx,
                    md_seed: seed,
                    line_index: cur_line_idx,
                    content_byte_offset: content_offset,
                    link_seg_counter: 0,
                    stats: &mut stats,
                    clicked: &mut clicked,
                    hovered_tooltip_url: &mut hovered_tooltip_url,
                };
                render_inline_text(ctx, parsed.content, config, &mut layout);
                cursor_y = layout.pen_y + line_h;
                max_x_reached = layout.max_x_reached;

                if config.heading_underlines[idx] && config.heading_underline_thickness > 0.0 {
                    let ul_y = (cursor_y + 1.0).floor();
                    let ul_col = config.resolve_hr_color(ctx);
                    ctx.draw_lists[dl_idx].add_line(
                        Vec2::new(base_x, ul_y),
                        Vec2::new(wrap_max_x, ul_y),
                        ul_col,
                        config.heading_underline_thickness,
                    );
                    max_x_reached = max_x_reached.max(wrap_max_x);
                    cursor_y += 2.0 + config.heading_underline_thickness;
                }
                cursor_y += config.heading_spacing_bottom[idx];
            }
            MdBlockKind::BulletItem { depth, marker: _ } => {
                stats.list_items_rendered += 1;
                let indent = (depth as f32 + 1.0) * config.bullet_indent;
                let text_x = base_x + indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let bullet_col = config.resolve_bullet_color(ctx);
                let marker_cx = text_x - config.bullet_indent * 0.48;
                let marker_cy = cursor_y + font_size * 0.5;
                let r = config.bullet_radius.max(1.0);

                match depth {
                    0 => {
                        ctx.draw_lists[dl_idx].add_circle_filled_ex(
                            Vec2::new(marker_cx, marker_cy),
                            r,
                            bullet_col,
                            10,
                        );
                    }
                    1 => {
                        ctx.draw_lists[dl_idx].add_circle_ex(
                            Vec2::new(marker_cx, marker_cy),
                            r,
                            bullet_col,
                            10,
                            1.0,
                        );
                    }
                    _ => {
                        let s = r * 0.85;
                        ctx.draw_lists[dl_idx].add_rect_filled(
                            Vec2::new(marker_cx - s, marker_cy - s),
                            Vec2::new(marker_cx + s, marker_cy + s),
                            bullet_col,
                        );
                    }
                }

                let content_offset = slice_byte_offset(md, parsed.content, line_byte_start);
                let body_col = config.resolve_body_color(ctx);
                let mut layout = InlineLayoutState {
                    base_x: text_x,
                    wrap_max_x: wrap_max_x.max(text_x + font_size),
                    pen_x: text_x,
                    pen_y: cursor_y,
                    line_h,
                    scale: 1.0,
                    max_x_reached,
                    base_col: body_col,
                    base_style: MdSpanStyle::NONE,
                    win_clip,
                    dl_idx,
                    md_seed: seed,
                    line_index: cur_line_idx,
                    content_byte_offset: content_offset,
                    link_seg_counter: 0,
                    stats: &mut stats,
                    clicked: &mut clicked,
                    hovered_tooltip_url: &mut hovered_tooltip_url,
                };
                render_inline_text(ctx, parsed.content, config, &mut layout);
                cursor_y = layout.pen_y + line_h;
                max_x_reached = layout.max_x_reached;
            }
            MdBlockKind::NumberedItem {
                depth,
                number,
                delimiter,
            } => {
                stats.list_items_rendered += 1;
                let indent = (depth as f32 + 1.0) * config.numbered_indent;
                let text_x = base_x + indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let body_col = config.resolve_body_color(ctx);

                // Format ordinal number on the stack (zero heap allocation).
                let mut num_buf = [0u8; LIST_NUM_BUF_LEN];
                let num_str = format_list_number_stack(number, delimiter, &mut num_buf);
                let num_w = calc_scaled_text_width(&ctx.fonts, num_str, 1.0);
                let num_x = (text_x - num_w - 4.0).max(base_x + depth as f32 * config.numbered_indent);
                draw_styled_text_clipped(
                    &mut ctx.draw_lists[dl_idx],
                    &ctx.fonts,
                    Vec2::new(num_x, cursor_y),
                    num_str,
                    body_col,
                    1.0,
                    false,
                    false,
                    config.bold_offset_px,
                    config.italic_shear,
                    win_clip,
                );

                let content_offset = slice_byte_offset(md, parsed.content, line_byte_start);
                let mut layout = InlineLayoutState {
                    base_x: text_x,
                    wrap_max_x: wrap_max_x.max(text_x + font_size),
                    pen_x: text_x,
                    pen_y: cursor_y,
                    line_h,
                    scale: 1.0,
                    max_x_reached,
                    base_col: body_col,
                    base_style: MdSpanStyle::NONE,
                    win_clip,
                    dl_idx,
                    md_seed: seed,
                    line_index: cur_line_idx,
                    content_byte_offset: content_offset,
                    link_seg_counter: 0,
                    stats: &mut stats,
                    clicked: &mut clicked,
                    hovered_tooltip_url: &mut hovered_tooltip_url,
                };
                render_inline_text(ctx, parsed.content, config, &mut layout);
                cursor_y = layout.pen_y + line_h;
                max_x_reached = layout.max_x_reached;
            }
            MdBlockKind::Blockquote { depth } => {
                stats.blockquote_lines_rendered += 1;
                let indent = depth as f32 * config.blockquote_indent;
                let text_x = base_x + indent;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let start_q_y = cursor_y;
                let quote_col = config.resolve_blockquote_text_color(ctx);
                let bar_col = config.resolve_blockquote_bar_color(ctx);
                let bg_col = config.resolve_blockquote_bg_color(ctx);

                // Draw the background tint and left accent bar behind the line
                // using a zero-alloc wrapped-line measurement pass.
                let num_lines = count_wrapped_lines(
                    &ctx.fonts,
                    parsed.content,
                    1.0,
                    (wrap_max_x - text_x).max(font_size),
                    config,
                    MdSpanStyle::NONE,
                );
                let block_end_y = start_q_y + num_lines as f32 * line_h;

                if (bg_col & IM_COL32_A_MASK) != 0 && wrap_max_x > base_x {
                    ctx.draw_lists[dl_idx].add_rect_filled(
                        Vec2::new(base_x, start_q_y),
                        Vec2::new(wrap_max_x, block_end_y),
                        bg_col,
                    );
                }
                for d in 0..depth {
                    let bx = base_x + d as f32 * config.blockquote_indent;
                    ctx.draw_lists[dl_idx].add_rect_filled(
                        Vec2::new(bx, start_q_y),
                        Vec2::new(bx + config.blockquote_bar_width.max(1.0), block_end_y),
                        bar_col,
                    );
                }

                let content_offset = slice_byte_offset(md, parsed.content, line_byte_start);
                let mut layout = InlineLayoutState {
                    base_x: text_x,
                    wrap_max_x: wrap_max_x.max(text_x + font_size),
                    pen_x: text_x,
                    pen_y: start_q_y,
                    line_h,
                    scale: 1.0,
                    max_x_reached: max_x_reached.max(wrap_max_x),
                    base_col: quote_col,
                    base_style: MdSpanStyle::NONE,
                    win_clip,
                    dl_idx,
                    md_seed: seed,
                    line_index: cur_line_idx,
                    content_byte_offset: content_offset,
                    link_seg_counter: 0,
                    stats: &mut stats,
                    clicked: &mut clicked,
                    hovered_tooltip_url: &mut hovered_tooltip_url,
                };
                render_inline_text(ctx, parsed.content, config, &mut layout);
                cursor_y = block_end_y.max(layout.pen_y + line_h);
                max_x_reached = layout.max_x_reached;
            }
            MdBlockKind::CodeFence { opening: true, .. } => {
                stats.code_blocks_rendered += 1;
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let lang = parsed.lang;

                // Zero-alloc peek pass to count code lines so the background
                // panel and border are drawn cleanly behind the code text.
                let mut peek_fence = fence;
                let mut peek_iter = iter.clone();
                let mut code_line_count: usize = usize::from(config.show_code_fence_markers);
                while let Some(peek_raw) = peek_iter.next() {
                    let peek_parsed = parse_markdown_line_ex(
                        peek_raw,
                        &mut peek_fence,
                        config.tab_width,
                        config.list_indent_spaces,
                    );
                    if matches!(
                        peek_parsed.kind,
                        MdBlockKind::CodeFence { opening: false, .. }
                    ) {
                        if config.show_code_fence_markers {
                            code_line_count += 1;
                        }
                        break;
                    }
                    code_line_count += 1;
                }

                let box_h =
                    config.code_block_padding.y * 2.0 + code_line_count.max(1) as f32 * line_h;
                let box_min = Vec2::new(base_x, cursor_y);
                let box_max = Vec2::new(wrap_max_x.max(base_x + 1.0), cursor_y + box_h);

                let bg_col = config.resolve_code_block_bg_color(ctx);
                let border_col = config.resolve_code_block_border_color(ctx);
                let code_col = config.resolve_code_text_color(ctx);
                let lang_col = config.resolve_code_block_lang_color(ctx);

                ctx.draw_lists[dl_idx].add_rect_filled_ex(
                    box_min,
                    box_max,
                    bg_col,
                    config.code_block_rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
                ctx.draw_lists[dl_idx].add_rect_ex(
                    box_min,
                    box_max,
                    border_col,
                    config.code_block_rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    1.0,
                );

                // Optional language label in top-right corner of the code block.
                if config.code_block_show_language && !lang.is_empty() && !config.show_code_fence_markers
                {
                    let lw = calc_scaled_text_width(&ctx.fonts, lang, 0.85);
                    let lx = box_max.x - lw - config.code_block_padding.x;
                    let ly = box_min.y + 2.0;
                    if lx > box_min.x + config.code_block_padding.x {
                        draw_styled_text_clipped(
                            &mut ctx.draw_lists[dl_idx],
                            &ctx.fonts,
                            Vec2::new(lx, ly),
                            lang,
                            lang_col,
                            0.85,
                            false,
                            false,
                            0.0,
                            0.0,
                            win_clip,
                        );
                    }
                }

                // Clip code content to the interior of the code panel.
                let inner_clip = Rect::new(box_min, box_max).clip_with(win_clip);
                ctx.draw_lists[dl_idx].push_clip_rect(inner_clip.min, inner_clip.max, false);

                let mut code_y = box_min.y + config.code_block_padding.y;
                let code_x = box_min.x + config.code_block_padding.x;

                if config.show_code_fence_markers {
                    draw_styled_text_clipped(
                        &mut ctx.draw_lists[dl_idx],
                        &ctx.fonts,
                        Vec2::new(code_x, code_y),
                        parsed.raw,
                        lang_col,
                        1.0,
                        false,
                        false,
                        0.0,
                        0.0,
                        inner_clip,
                    );
                    code_y += line_h;
                }

                while let Some(inner_raw) = iter.next() {
                    byte_cursor += inner_raw.len();
                    line_index += 1;
                    stats.lines_processed += 1;
                    let inner = parse_markdown_line_ex(
                        inner_raw,
                        &mut fence,
                        config.tab_width,
                        config.list_indent_spaces,
                    );
                    if matches!(inner.kind, MdBlockKind::CodeFence { opening: false, .. }) {
                        if config.show_code_fence_markers {
                            draw_styled_text_clipped(
                                &mut ctx.draw_lists[dl_idx],
                                &ctx.fonts,
                                Vec2::new(code_x, code_y),
                                inner.raw,
                                lang_col,
                                1.0,
                                false,
                                false,
                                0.0,
                                0.0,
                                inner_clip,
                            );
                        }
                        break;
                    }
                    draw_tabbed_code_line(
                        &mut ctx.draw_lists[dl_idx],
                        &ctx.fonts,
                        Vec2::new(code_x, code_y),
                        inner.content,
                        code_col,
                        config.tab_width,
                        inner_clip,
                    );
                    code_y += line_h;
                }

                ctx.draw_lists[dl_idx].pop_clip_rect();
                max_x_reached = max_x_reached.max(box_max.x);
                cursor_y = box_max.y + 4.0;
            }
            MdBlockKind::CodeFence { opening: false, .. } | MdBlockKind::CodeLine => {
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let code_col = config.resolve_code_text_color(ctx);
                draw_tabbed_code_line(
                    &mut ctx.draw_lists[dl_idx],
                    &ctx.fonts,
                    Vec2::new(base_x, cursor_y),
                    parsed.content,
                    code_col,
                    config.tab_width,
                    win_clip,
                );
                cursor_y += line_h;
            }
            MdBlockKind::Paragraph => {
                let line_h = (font_size * config.line_spacing_scale).ceil();
                let body_col = config.resolve_body_color(ctx);
                let content_offset = slice_byte_offset(md, parsed.content, line_byte_start);
                let mut layout = InlineLayoutState {
                    base_x,
                    wrap_max_x,
                    pen_x: base_x,
                    pen_y: cursor_y,
                    line_h,
                    scale: 1.0,
                    max_x_reached,
                    base_col: body_col,
                    base_style: MdSpanStyle::NONE,
                    win_clip,
                    dl_idx,
                    md_seed: seed,
                    line_index: cur_line_idx,
                    content_byte_offset: content_offset,
                    link_seg_counter: 0,
                    stats: &mut stats,
                    clicked: &mut clicked,
                    hovered_tooltip_url: &mut hovered_tooltip_url,
                };
                render_inline_text(ctx, parsed.content, config, &mut layout);
                cursor_y = layout.pen_y + line_h;
                max_x_reached = layout.max_x_reached;
            }
        }
    }

    let total_size = Vec2::new(
        (max_x_reached - base_x).max(0.0),
        (cursor_y - start_pos.y).max(0.0),
    );
    stats.total_size = total_size;

    // Advance the window cursor cleanly via RimGui's standard `item_size`.
    ctx.set_cursor_screen_pos(start_pos);
    ctx.item_size(total_size, -1.0);

    // Emit deferred URL tooltip without perturbing the markdown layout cursor.
    if config.link_show_url_tooltip
        && let Some(url) = hovered_tooltip_url
        && !url.is_empty()
    {
        let saved_item = ctx.last_item_data;
        if begin_tooltip(ctx) {
            text_unformatted(ctx, url);
            end_tooltip(ctx);
        }
        ctx.last_item_data = saved_item;
    }

    (clicked, stats)
}

// ---------------------------------------------------------------------------
// Inline layout & rendering helpers (zero allocation)
// ---------------------------------------------------------------------------

struct InlineLayoutState<'a, 'b> {
    base_x: f32,
    wrap_max_x: f32,
    pen_x: f32,
    pen_y: f32,
    line_h: f32,
    scale: f32,
    max_x_reached: f32,
    base_col: u32,
    base_style: MdSpanStyle,
    win_clip: Rect,
    dl_idx: usize,
    md_seed: u32,
    line_index: usize,
    content_byte_offset: usize,
    link_seg_counter: u32,
    stats: &'b mut MarkdownRenderStats,
    clicked: &'b mut Option<MdLinkClick<'a>>,
    hovered_tooltip_url: &'b mut Option<&'a str>,
}

fn render_inline_text<'a>(
    ctx: &mut Context,
    text: &'a str,
    config: &MarkdownConfig,
    state: &mut InlineLayoutState<'a, '_>,
) {
    if text.is_empty() {
        return;
    }

    let font_size = ctx.fonts.font_size.max(1.0);
    let max_line_w = (state.wrap_max_x - state.base_x).max(font_size);

    for span in parse_inline_spans_ex(text, config.allow_escape_sequences, config.allow_autolinks) {
        if span.text.is_empty() {
            continue;
        }
        let eff_style = state.base_style | span.style;
        let is_bold = eff_style.is_bold();
        let is_italic = eff_style.is_italic();
        let is_code = eff_style.is_code();
        let is_link = eff_style.is_link();
        let is_strike = eff_style.is_strikethrough();
        let pad_x = if is_code { config.code_padding.x } else { 0.0 };
        let pad_y = if is_code { config.code_padding.y } else { 0.0 };
        let span_offset = state.content_byte_offset + slice_byte_offset(text, span.text, 0);

        let mut word_iter = WordChunkIter::new(span.text);
        while let Some((chunk, is_ws)) = word_iter.next() {
            let mut slice = chunk;
            if is_ws && state.pen_x <= state.base_x + 0.01 {
                // Skip leading breakable spaces at the beginning of a line.
                continue;
            }

            let chunk_w = calc_scaled_text_width(&ctx.fonts, slice, state.scale)
                + if is_code { pad_x * 2.0 } else { 0.0 };

            // Wrap before this chunk if it overflows the current line.
            if state.pen_x > state.base_x + 0.01 && state.pen_x + chunk_w > state.wrap_max_x {
                state.pen_x = state.base_x;
                state.pen_y += state.line_h;
                if is_ws {
                    continue;
                }
            }

            // If an unbreakable chunk still exceeds the entire line width, split
            // cleanly on UTF-8 char boundaries.
            while !slice.is_empty() {
                let avail_w = (state.wrap_max_x - state.pen_x).max(0.0);
                let full_w = calc_scaled_text_width(&ctx.fonts, slice, state.scale)
                    + if is_code { pad_x * 2.0 } else { 0.0 };
                let (part, rest) = if full_w <= max_line_w || full_w <= avail_w {
                    (slice, "")
                } else {
                    let target = (avail_w - if is_code { pad_x * 2.0 } else { 0.0 }).max(0.0);
                    let split = find_char_fit_end(&ctx.fonts, slice, state.scale, target);
                    if split == 0 {
                        if state.pen_x > state.base_x + 0.01 {
                            state.pen_x = state.base_x;
                            state.pen_y += state.line_h;
                            continue;
                        }
                        let one = slice.chars().next().map_or(slice.len(), char::len_utf8);
                        slice.split_at(one)
                    } else {
                        slice.split_at(split)
                    }
                };

                let text_w = calc_scaled_text_width(&ctx.fonts, part, state.scale);
                let seg_w = text_w + if is_code { pad_x * 2.0 } else { 0.0 };
                let seg_h = (font_size * state.scale).max(1.0);
                let pos = Vec2::new(state.pen_x, state.pen_y);
                let text_pos = Vec2::new(pos.x + pad_x, pos.y);
                let bb = Rect::from_pos_size(pos, Vec2::new(seg_w, seg_h));

                // Register interactive link hitbox before choosing colors.
                let mut draw_col = if is_code {
                    config.resolve_code_text_color(ctx)
                } else if is_bold {
                    config.bold_color.unwrap_or(state.base_col)
                } else if is_italic {
                    config.italic_color.unwrap_or(state.base_col)
                } else {
                    state.base_col
                };
                let mut underline_col = 0u32;
                let mut show_underline = false;

                if is_link {
                    let seg_idx = state.link_seg_counter;
                    state.link_seg_counter = state.link_seg_counter.wrapping_add(1);
                    state.stats.link_segments_rendered += 1;

                    let id = make_link_id(
                        state.md_seed,
                        state.line_index,
                        span_offset,
                        seg_idx,
                        span.url,
                    );
                    let _visible = ctx.item_add(bb, id);
                    let (pressed, hovered, held) =
                        button_behavior(ctx, bb, id, ButtonFlags::NONE);
                    let focused = !ctx.is_disabled()
                        && ctx.nav_cursor_visible
                        && ctx.nav_id == id
                        && ctx.current_window_idx == ctx.nav_window_idx;

                    if (hovered || held) && config.link_hand_cursor {
                        ctx.mouse_cursor = MouseCursor::Hand;
                    }
                    if hovered && config.link_show_url_tooltip && !span.url.is_empty() {
                        *state.hovered_tooltip_url = Some(span.url);
                    }
                    if pressed && state.clicked.is_none() {
                        *state.clicked = Some(MdLinkClick {
                            label: span.text,
                            url: span.url,
                            title: span.title,
                            line_index: state.line_index,
                            byte_offset: span_offset,
                            is_autolink: eff_style.is_autolink(),
                        });
                    }

                    let (lt_col, ul_col) = config.resolve_link_colors(ctx, hovered, held, focused);
                    draw_col = lt_col;
                    underline_col = ul_col;
                    show_underline = config.link_underline
                        && (!config.link_underline_on_hover_only || hovered || held || focused);
                }

                // Inline code pill background.
                if is_code {
                    let bg_col = config.resolve_code_bg_color(ctx);
                    let pill_min = Vec2::new(pos.x, pos.y - pad_y * 0.5);
                    let pill_max = Vec2::new(pos.x + seg_w, pos.y + seg_h + pad_y * 0.5);
                    ctx.draw_lists[state.dl_idx].add_rect_filled_ex(
                        pill_min,
                        pill_max,
                        bg_col,
                        config.code_inline_rounding,
                        DrawFlags::ROUND_CORNERS_ALL,
                    );
                }

                // Text glyphs (skipped automatically when atlas has no glyphs).
                draw_styled_text_clipped(
                    &mut ctx.draw_lists[state.dl_idx],
                    &ctx.fonts,
                    text_pos,
                    part,
                    draw_col,
                    state.scale,
                    is_bold,
                    is_italic,
                    config.bold_offset_px,
                    config.italic_shear,
                    state.win_clip,
                );

                // Link underline.
                if show_underline && text_w > 0.0 {
                    let ul_y = (text_pos.y + seg_h - 1.0).floor();
                    ctx.draw_lists[state.dl_idx].add_line(
                        Vec2::new(text_pos.x, ul_y),
                        Vec2::new(text_pos.x + text_w, ul_y),
                        underline_col,
                        1.0,
                    );
                }

                // Strikethrough horizontal line.
                if is_strike && text_w > 0.0 {
                    let st_col = config.resolve_strikethrough_color(ctx);
                    let st_y = (text_pos.y + seg_h * 0.52).floor();
                    ctx.draw_lists[state.dl_idx].add_line(
                        Vec2::new(text_pos.x, st_y),
                        Vec2::new(text_pos.x + text_w, st_y),
                        st_col,
                        1.0,
                    );
                }

                state.pen_x += seg_w;
                state.max_x_reached = state.max_x_reached.max(state.pen_x);
                slice = rest;
                if !slice.is_empty() {
                    state.pen_x = state.base_x;
                    state.pen_y += state.line_h;
                }
            }
        }
    }
}

/// Counts how many wrapped visual lines `text` occupies for `max_width`.
fn count_wrapped_lines(
    atlas: &FontAtlas,
    text: &str,
    scale: f32,
    max_width: f32,
    config: &MarkdownConfig,
    base_style: MdSpanStyle,
) -> usize {
    if text.is_empty() {
        return 1;
    }
    let font_size = atlas.font_size.max(1.0);
    let max_w = max_width.max(font_size);
    let mut pen_x = 0.0_f32;
    let mut lines = 1usize;

    for span in parse_inline_spans_ex(text, config.allow_escape_sequences, config.allow_autolinks) {
        if span.text.is_empty() {
            continue;
        }
        let is_code = (base_style | span.style).is_code();
        let pad_x = if is_code { config.code_padding.x * 2.0 } else { 0.0 };

        for (chunk, is_ws) in WordChunkIter::new(span.text) {
            if is_ws && pen_x <= 0.01 {
                continue;
            }
            let chunk_w = calc_scaled_text_width(atlas, chunk, scale) + pad_x;
            if pen_x > 0.01 && pen_x + chunk_w > max_w {
                pen_x = 0.0;
                lines += 1;
                if is_ws {
                    continue;
                }
            }
            let mut slice = chunk;
            while !slice.is_empty() {
                let avail = (max_w - pen_x).max(0.0);
                let full_w = calc_scaled_text_width(atlas, slice, scale) + pad_x;
                if full_w <= max_w || full_w <= avail {
                    pen_x += full_w;
                    break;
                }
                let split = find_char_fit_end(atlas, slice, scale, (avail - pad_x).max(0.0));
                if split == 0 {
                    if pen_x > 0.01 {
                        pen_x = 0.0;
                        lines += 1;
                        continue;
                    }
                    let one = slice.chars().next().map_or(slice.len(), char::len_utf8);
                    pen_x += calc_scaled_text_width(atlas, &slice[..one], scale) + pad_x;
                    slice = &slice[one..];
                } else {
                    slice = &slice[split..];
                    pen_x = 0.0;
                    lines += 1;
                }
            }
        }
    }

    lines
}

/// Zero-allocation iterator splitting a string into alternating breakable
/// whitespace chunks and unbreakable word chunks (keeping `\u{00A0}` glued).
struct WordChunkIter<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> WordChunkIter<'a> {
    #[inline]
    const fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }
}

impl<'a> Iterator for WordChunkIter<'a> {
    type Item = (&'a str, bool);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.src.len() {
            return None;
        }
        let start = self.pos;
        let mut chars = self.src[start..].char_indices();
        let (_, first) = chars.next()?;
        let is_ws = is_breakable_ws(first);
        let mut end = start + first.len_utf8();
        for (rel, ch) in chars {
            if is_breakable_ws(ch) != is_ws {
                end = start + rel;
                break;
            }
            end = start + rel + ch.len_utf8();
        }
        self.pos = end;
        Some((&self.src[start..end], is_ws))
    }
}

/// Non-breaking spaces (`\u{00A0}`) intentionally return `false` so glued
/// tokens never split across lines.
#[inline]
const fn is_breakable_ws(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\t' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

#[inline]
fn calc_scaled_text_width(atlas: &FontAtlas, text: &str, scale: f32) -> f32 {
    let s = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    let mut w = 0.0_f32;
    for ch in text.chars() {
        if ch == '\r' || ch == '\n' {
            continue;
        }
        w += atlas
            .glyph(ch)
            .map_or(atlas.fallback_advance_x, |g| g.advance_x);
    }
    w * s
}

/// Returns the largest UTF-8 byte boundary prefix of `text` fitting within `max_w`.
fn find_char_fit_end(atlas: &FontAtlas, text: &str, scale: f32, max_w: f32) -> usize {
    let s = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    let mut w = 0.0_f32;
    let mut end = 0usize;
    for (idx, ch) in text.char_indices() {
        let adv = atlas
            .glyph(ch)
            .map_or(atlas.fallback_advance_x, |g| g.advance_x)
            * s;
        if w + adv > max_w {
            return end;
        }
        w += adv;
        end = idx + ch.len_utf8();
    }
    end
}

/// Renders UTF-8 text into `dl` with optional scaling, synthetic bold
/// double-pass, and synthetic italic horizontal shear.
#[allow(clippy::too_many_arguments)]
fn draw_styled_text_clipped(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    pos: Vec2,
    text: &str,
    col: u32,
    scale: f32,
    bold: bool,
    italic: bool,
    bold_offset_px: f32,
    italic_shear: f32,
    clip_rect: Rect,
) {
    if text.is_empty() || (col & IM_COL32_A_MASK) == 0 || atlas.glyphs.is_empty() {
        return;
    }
    let s = if scale > 0.0 && scale.is_finite() {
        scale
    } else {
        1.0
    };
    let shear = if italic { italic_shear } else { 0.0 };
    let passes = if bold && bold_offset_px > 0.0 { 2 } else { 1 };

    dl.push_texture_id(atlas.tex_id);
    for pass in 0..passes {
        let x_off = if pass == 1 { bold_offset_px * s } else { 0.0 };
        let mut pen_x = pos.x + x_off;
        let pen_y = pos.y;
        for ch in text.chars() {
            if ch == '\r' || ch == '\n' {
                continue;
            }
            if let Some(g) = atlas.glyph(ch) {
                if g.x1 > g.x0 && g.y1 > g.y0 {
                    let x0 = pen_x + g.x0 * s;
                    let y0 = pen_y + g.y0 * s;
                    let x1 = pen_x + g.x1 * s;
                    let y1 = pen_y + g.y1 * s;
                    if x1 >= clip_rect.min.x
                        && x0 <= clip_rect.max.x
                        && y1 >= clip_rect.min.y
                        && y0 <= clip_rect.max.y
                    {
                        let top_skew = (y1 - y0) * shear;
                        let a = Vec2::new(x0 + top_skew, y0);
                        let b = Vec2::new(x1 + top_skew, y0);
                        let c = Vec2::new(x1, y1);
                        let d = Vec2::new(x0, y1);
                        let uv_a = Vec2::new(g.u0, g.v0);
                        let uv_b = Vec2::new(g.u1, g.v0);
                        let uv_c = Vec2::new(g.u1, g.v1);
                        let uv_d = Vec2::new(g.u0, g.v1);
                        dl.prim_reserve(6, 4);
                        dl.prim_quad_uv(a, b, c, d, uv_a, uv_b, uv_c, uv_d, col);
                    }
                }
                pen_x += g.advance_x * s;
            } else {
                pen_x += atlas.fallback_advance_x * s;
            }
        }
    }
    dl.pop_texture_id();
}

/// Renders a single verbatim code line with tab-stop expansion and zero
/// heap allocations.
fn draw_tabbed_code_line(
    dl: &mut DrawList,
    atlas: &FontAtlas,
    pos: Vec2,
    text: &str,
    col: u32,
    tab_width: u16,
    clip_rect: Rect,
) {
    if text.is_empty() || (col & IM_COL32_A_MASK) == 0 || atlas.glyphs.is_empty() {
        return;
    }
    let tw = tab_width.max(1) as usize;
    let space_w = atlas
        .glyph(' ')
        .map_or(atlas.fallback_advance_x, |g| g.advance_x);
    let mut pen_x = pos.x;
    let pen_y = pos.y;
    let mut col_idx = 0usize;

    dl.push_texture_id(atlas.tex_id);
    for ch in text.chars() {
        if ch == '\t' {
            let add = tw - (col_idx % tw);
            col_idx += add;
            pen_x += space_w * add as f32;
            continue;
        }
        if ch == '\r' || ch == '\n' {
            continue;
        }
        col_idx += 1;
        if let Some(g) = atlas.glyph(ch) {
            if g.x1 > g.x0 && g.y1 > g.y0 {
                let x0 = pen_x + g.x0;
                let y0 = pen_y + g.y0;
                let x1 = pen_x + g.x1;
                let y1 = pen_y + g.y1;
                if x1 >= clip_rect.min.x
                    && x0 <= clip_rect.max.x
                    && y1 >= clip_rect.min.y
                    && y0 <= clip_rect.max.y
                {
                    dl.prim_reserve(6, 4);
                    dl.prim_quad_uv(
                        Vec2::new(x0, y0),
                        Vec2::new(x1, y0),
                        Vec2::new(x1, y1),
                        Vec2::new(x0, y1),
                        Vec2::new(g.u0, g.v0),
                        Vec2::new(g.u1, g.v0),
                        Vec2::new(g.u1, g.v1),
                        Vec2::new(g.u0, g.v1),
                        col,
                    );
                }
            }
            pen_x += g.advance_x;
        } else {
            pen_x += atlas.fallback_advance_x;
        }
    }
    dl.pop_texture_id();
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------

#[inline]
const fn heading_index(level: u8) -> usize {
    if level <= 1 {
        0
    } else if level >= MAX_HEADING_LEVEL {
        (MAX_HEADING_LEVEL - 1) as usize
    } else {
        (level - 1) as usize
    }
}

/// Computes the byte offset of a borrowed sub-slice `sub` inside `outer`
/// without heap allocation, falling back to `fallback` if disjoint.
#[inline]
fn slice_byte_offset(outer: &str, sub: &str, fallback: usize) -> usize {
    let outer_addr = outer.as_ptr() as usize;
    let sub_addr = sub.as_ptr() as usize;
    if sub_addr >= outer_addr && sub_addr <= outer_addr + outer.len() {
        sub_addr - outer_addr
    } else {
        fallback
    }
}

/// Formats an ordered list marker like `"12."` or `"3)"` into a stack buffer.
fn format_list_number_stack<'a>(
    mut number: u32,
    delimiter: char,
    buf: &'a mut [u8; LIST_NUM_BUF_LEN],
) -> &'a str {
    let mut i = LIST_NUM_BUF_LEN;
    i -= 1;
    buf[i] = if delimiter == ')' { b')' } else { b'.' };
    if number == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while number > 0 && i > 0 {
            i -= 1;
            buf[i] = b'0' + (number % 10) as u8;
            number /= 10;
        }
    }
    core::str::from_utf8(&buf[i..]).unwrap_or("1.")
}

/// Generates a deterministic RimGui ID for a hyperlink segment.
fn make_link_id(
    seed: u32,
    line_index: usize,
    byte_offset: usize,
    seg_idx: u32,
    url: &str,
) -> crate::types::Id {
    let mut id = hash_data(&(line_index as u64).to_le_bytes(), seed);
    id = hash_data(&(byte_offset as u64).to_le_bytes(), id.raw());
    id = hash_data(&seg_idx.to_le_bytes(), id.raw());
    hash_data(url.as_bytes(), id.raw())
}

#[inline]
fn scale_alpha(col: u32, factor: f32) -> u32 {
    let a = ((im_col32_a(col) as f32) * factor.clamp(0.0, 1.0)).round() as u32;
    (col & !IM_COL32_A_MASK) | (a << IM_COL32_A_SHIFT)
}

#[inline]
fn brighten_rgb(col: u32, factor: f32) -> u32 {
    let f = factor.max(0.0);
    let v = Vec4::new(
        (im_col32_r(col) as f32 / 255.0 * f).clamp(0.0, 1.0),
        (im_col32_g(col) as f32 / 255.0 * f).clamp(0.0, 1.0),
        (im_col32_b(col) as f32 / 255.0 * f).clamp(0.0, 1.0),
        im_col32_a(col) as f32 / 255.0,
    );
    Color::from_vec4(v).to_u32()
}

#[inline]
fn darken_rgb(col: u32, factor: f32) -> u32 {
    brighten_rgb(col, factor.clamp(0.0, 1.0))
}

#[inline]
fn lerp_color(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let va = Color::from_u32(a).to_vec4();
    let vb = Color::from_u32(b).to_vec4();
    Color::from_vec4(Vec4::new(
        va.x * inv + vb.x * t,
        va.y * inv + vb.y * t,
        va.z * inv + vb.z * t,
        va.w * inv + vb.w * t,
    ))
    .to_u32()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin_font::build_builtin_font_atlas;
    use crate::types::{Cond, MouseButton, WindowFlags};

    fn setup_ctx_with_font() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        build_builtin_font_atlas(&mut ctx.fonts, 1);
        ctx
    }

    fn begin_md_window(ctx: &mut Context) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(420.0, 360.0), Cond::ALWAYS);
        let open = ctx.begin_ex(
            "MarkdownTest",
            None,
            WindowFlags::NO_TITLE_BAR | WindowFlags::NO_RESIZE | WindowFlags::NO_MOVE,
        );
        assert!(open);
    }

    #[test]
    fn parse_headings_levels_and_closing_hashes() {
        let mut fence = MdFenceState::new();
        let h1 = parse_markdown_line("# Title\n", &mut fence);
        assert_eq!(h1.kind, MdBlockKind::Heading(1));
        assert_eq!(h1.content, "Title");
        assert_eq!(h1.kind.heading_level(), Some(1));

        let h2 = parse_markdown_line("## Subtitle ##\r\n", &mut fence);
        assert_eq!(h2.kind, MdBlockKind::Heading(2));
        assert_eq!(h2.content, "Subtitle");

        let h3 = parse_markdown_line("   ### Indented H3 ###   ", &mut fence);
        assert_eq!(h3.kind, MdBlockKind::Heading(3));
        assert_eq!(h3.content, "Indented H3");
        assert_eq!(h3.indent_cols, 3);

        let h6 = parse_markdown_line("###### Six", &mut fence);
        assert_eq!(h6.kind, MdBlockKind::Heading(6));
        assert_eq!(h6.content, "Six");

        // Seven hashes or missing space are paragraphs per CommonMark.
        assert_eq!(
            parse_markdown_line("####### Seven", &mut fence).kind,
            MdBlockKind::Paragraph
        );
        assert_eq!(
            parse_markdown_line("#NoSpace", &mut fence).kind,
            MdBlockKind::Paragraph
        );
        // Empty heading is valid.
        let empty = parse_markdown_line("##", &mut fence);
        assert_eq!(empty.kind, MdBlockKind::Heading(2));
        assert_eq!(empty.content, "");
        // Closing hashes attached directly to text stay part of the title.
        let attached = parse_markdown_line("# C#", &mut fence);
        assert_eq!(attached.kind, MdBlockKind::Heading(1));
        assert_eq!(attached.content, "C#");
        // Four leading spaces is not an ATX heading.
        assert_eq!(
            parse_markdown_line("    # Too Indented", &mut fence).kind,
            MdBlockKind::Paragraph
        );
    }

    #[test]
    fn parse_bullets_and_numbered_lists_with_nesting() {
        let mut fence = MdFenceState::new();

        let b0 = parse_markdown_line("- top item", &mut fence);
        assert_eq!(
            b0.kind,
            MdBlockKind::BulletItem {
                depth: 0,
                marker: '-'
            }
        );
        assert_eq!(b0.content, "top item");

        let b1 = parse_markdown_line("  * nested star", &mut fence);
        assert_eq!(
            b1.kind,
            MdBlockKind::BulletItem {
                depth: 1,
                marker: '*'
            }
        );
        assert_eq!(b1.content, "nested star");

        let b2 = parse_markdown_line("    + level two", &mut fence);
        assert_eq!(
            b2.kind,
            MdBlockKind::BulletItem {
                depth: 2,
                marker: '+'
            }
        );
        assert_eq!(b2.content, "level two");

        let b_tab = parse_markdown_line("\t- tab indented", &mut fence);
        assert_eq!(
            b_tab.kind,
            MdBlockKind::BulletItem {
                depth: 2,
                marker: '-'
            }
        );

        let n1 = parse_markdown_line("1. First", &mut fence);
        assert_eq!(
            n1.kind,
            MdBlockKind::NumberedItem {
                depth: 0,
                number: 1,
                delimiter: '.'
            }
        );
        assert_eq!(n1.content, "First");

        let n2 = parse_markdown_line("  42) Answer", &mut fence);
        assert_eq!(
            n2.kind,
            MdBlockKind::NumberedItem {
                depth: 1,
                number: 42,
                delimiter: ')'
            }
        );
        assert_eq!(n2.content, "Answer");

        // Reject missing space or > 9 digits.
        assert_eq!(
            parse_markdown_line("1.nospace", &mut fence).kind,
            MdBlockKind::Paragraph
        );
        assert_eq!(
            parse_markdown_line("1234567890. too big", &mut fence).kind,
            MdBlockKind::Paragraph
        );
        assert!(b0.kind.is_list_item());
        assert_eq!(b1.kind.list_depth(), Some(1));
        assert_eq!(n2.kind.list_depth(), Some(1));
    }

    #[test]
    fn parse_blockquotes_and_horizontal_rules() {
        let mut fence = MdFenceState::new();

        let q1 = parse_markdown_line("> Quoted text", &mut fence);
        assert_eq!(q1.kind, MdBlockKind::Blockquote { depth: 1 });
        assert_eq!(q1.content, "Quoted text");
        assert_eq!(q1.kind.blockquote_depth(), 1);

        let q2 = parse_markdown_line(">> Double quoted", &mut fence);
        assert_eq!(q2.kind, MdBlockKind::Blockquote { depth: 2 });
        assert_eq!(q2.content, "Double quoted");

        let q3 = parse_markdown_line("> > > Triple spaced", &mut fence);
        assert_eq!(q3.kind, MdBlockKind::Blockquote { depth: 3 });
        assert_eq!(q3.content, "Triple spaced");

        for hr in ["---", "***", "___", "- - -", "  *  *  *  ", "_____"] {
            let p = parse_markdown_line(hr, &mut fence);
            assert_eq!(p.kind, MdBlockKind::HorizontalRule, "failed for {hr:?}");
        }
        assert_eq!(
            parse_markdown_line("--", &mut fence).kind,
            MdBlockKind::Paragraph
        );
        assert_eq!(
            parse_markdown_line("- a - b -", &mut fence).kind,
            MdBlockKind::BulletItem {
                depth: 0,
                marker: '-'
            }
        );
    }

    #[test]
    fn parse_code_fences_track_char_and_length() {
        let mut fence = MdFenceState::new();
        assert!(!fence.is_active());

        let open = parse_markdown_line("````rust\n", &mut fence);
        assert_eq!(
            open.kind,
            MdBlockKind::CodeFence {
                opening: true,
                fence_char: '`',
                fence_len: 4
            }
        );
        assert_eq!(open.lang, "rust");
        assert!(fence.is_active());

        // Shorter backtick fence and tilde fence must NOT close a 4-backtick fence.
        let inner1 = parse_markdown_line("```", &mut fence);
        assert_eq!(inner1.kind, MdBlockKind::CodeLine);
        assert_eq!(inner1.content, "```");
        assert!(fence.is_active());

        let inner2 = parse_markdown_line("~~~~", &mut fence);
        assert_eq!(inner2.kind, MdBlockKind::CodeLine);
        assert!(fence.is_active());

        // Headings/bullets inside a fence remain verbatim CodeLines.
        let inner3 = parse_markdown_line("# not a heading", &mut fence);
        assert_eq!(inner3.kind, MdBlockKind::CodeLine);
        assert_eq!(inner3.content, "# not a heading");

        // Closing fence with >= 4 backticks closes the block.
        let close = parse_markdown_line("`````", &mut fence);
        assert_eq!(
            close.kind,
            MdBlockKind::CodeFence {
                opening: false,
                fence_char: '`',
                fence_len: 5
            }
        );
        assert!(!fence.is_active());

        // Backtick info string containing another backtick is inline code, not a fence.
        let not_fence = parse_markdown_line("```inline` text", &mut fence);
        assert_eq!(not_fence.kind, MdBlockKind::Paragraph);
        assert!(!fence.is_active());

        // Tilde fence opens and closes cleanly.
        let t_open = parse_markdown_line("~~~wgsl", &mut fence);
        assert_eq!(
            t_open.kind,
            MdBlockKind::CodeFence {
                opening: true,
                fence_char: '~',
                fence_len: 3
            }
        );
        assert_eq!(t_open.lang, "wgsl");
        let t_close = parse_markdown_line("~~~", &mut fence);
        assert_eq!(
            t_close.kind,
            MdBlockKind::CodeFence {
                opening: false,
                fence_char: '~',
                fence_len: 3
            }
        );
        assert!(!fence.is_active());
    }

    #[test]
    fn parse_inline_emphasis_and_nesting() {
        let spans: Vec<_> = parse_inline_spans("a **bold** and *italic* and ***both***").collect();
        assert_eq!(spans.len(), 6);
        assert_eq!(spans[0], MdSpan::plain("a "));
        assert_eq!(spans[1], MdSpan::styled("bold", MdSpanStyle::BOLD));
        assert_eq!(spans[2], MdSpan::plain(" and "));
        assert_eq!(spans[3], MdSpan::styled("italic", MdSpanStyle::ITALIC));
        assert_eq!(spans[4], MdSpan::plain(" and "));
        assert_eq!(
            spans[5],
            MdSpan::styled("both", MdSpanStyle::BOLD | MdSpanStyle::ITALIC)
        );

        let nested: Vec<_> = parse_inline_spans("**outer *inner* end**").collect();
        assert_eq!(nested.len(), 3);
        assert_eq!(nested[0], MdSpan::styled("outer ", MdSpanStyle::BOLD));
        assert_eq!(
            nested[1],
            MdSpan::styled("inner", MdSpanStyle::BOLD | MdSpanStyle::ITALIC)
        );
        assert_eq!(nested[2], MdSpan::styled(" end", MdSpanStyle::BOLD));

        let strike: Vec<_> = parse_inline_spans("~~old **new**~~").collect();
        assert_eq!(strike.len(), 2);
        assert_eq!(
            strike[0],
            MdSpan::styled("old ", MdSpanStyle::STRIKETHROUGH)
        );
        assert_eq!(
            strike[1],
            MdSpan::styled("new", MdSpanStyle::STRIKETHROUGH | MdSpanStyle::BOLD)
        );

        // Intraword underscores stay plain text.
        let ident: Vec<_> = parse_inline_spans("use render_markdown_line here").collect();
        assert_eq!(ident.len(), 1);
        assert_eq!(ident[0], MdSpan::plain("use render_markdown_line here"));

        // Standalone underscores still produce italics.
        let u_em: Vec<_> = parse_inline_spans("(_hello_)").collect();
        assert_eq!(u_em.len(), 3);
        assert_eq!(u_em[0], MdSpan::plain("("));
        assert_eq!(u_em[1], MdSpan::styled("hello", MdSpanStyle::ITALIC));
        assert_eq!(u_em[2], MdSpan::plain(")"));
    }

    #[test]
    fn parse_inline_code_escapes_and_unclosed_delims() {
        let code: Vec<_> = parse_inline_spans("run `cargo test` now").collect();
        assert_eq!(code.len(), 3);
        assert_eq!(code[1], MdSpan::code("cargo test"));

        // Double backtick fence containing a single backtick and outer spaces.
        let nested_bt: Vec<_> = parse_inline_spans("`` a ` b ``").collect();
        assert_eq!(nested_bt.len(), 1);
        assert_eq!(nested_bt[0], MdSpan::code("a ` b"));

        // Escapes prevent formatting without allocating a new string.
        let escaped: Vec<_> = parse_inline_spans(r"\*raw\* \`tick\`").collect();
        assert!(escaped.iter().all(|s| s.style.is_plain()));
        let joined: String = escaped.iter().map(|s| s.text).collect();
        assert_eq!(joined, "*raw* `tick`");

        // Unclosed delimiters are emitted as literal text without looping.
        let unclosed: Vec<_> = parse_inline_spans("a *b **c `d ~~e").collect();
        let joined_u: String = unclosed.iter().map(|s| s.text).collect();
        assert_eq!(joined_u, "a *b **c `d ~~e");
    }

    #[test]
    fn parse_inline_links_titles_balanced_parens_and_autolinks() {
        let spans: Vec<_> =
            parse_inline_spans(r#"See [Rust](https://www.rust-lang.org "Lang")!"#).collect();
        assert_eq!(spans.len(), 3);
        assert_eq!(
            spans[1],
            MdSpan::link(
                "Rust",
                "https://www.rust-lang.org",
                "Lang",
                MdSpanStyle::LINK
            )
        );

        let wiki: Vec<_> =
            parse_inline_spans("[Wiki](https://en.wikipedia.org/wiki/Rust_(programming_language))")
                .collect();
        assert_eq!(wiki.len(), 1);
        assert_eq!(
            wiki[0].url,
            "https://en.wikipedia.org/wiki/Rust_(programming_language)"
        );

        let styled_link: Vec<_> = parse_inline_spans("[**Docs** `v1`](https://docs.rs)").collect();
        assert_eq!(styled_link.len(), 3);
        assert_eq!(
            styled_link[0],
            MdSpan::link("Docs", "https://docs.rs", "", MdSpanStyle::LINK | MdSpanStyle::BOLD)
        );
        assert_eq!(
            styled_link[1],
            MdSpan::link(" ", "https://docs.rs", "", MdSpanStyle::LINK)
        );
        assert_eq!(
            styled_link[2],
            MdSpan::link("v1", "https://docs.rs", "", MdSpanStyle::LINK | MdSpanStyle::CODE)
        );

        let auto: Vec<_> = parse_inline_spans("Visit <https://example.org> today").collect();
        assert_eq!(auto.len(), 3);
        assert_eq!(
            auto[1],
            MdSpan::link(
                "https://example.org",
                "https://example.org",
                "",
                MdSpanStyle::LINK | MdSpanStyle::AUTOLINK
            )
        );

        let angle_url: Vec<_> = parse_inline_spans("[Guide](<https://example.com/a b>)").collect();
        assert_eq!(angle_url.len(), 1);
        assert_eq!(angle_url[0].url, "https://example.com/a b");
    }

    #[test]
    fn parse_inline_spans_into_and_visit_match_iterator() {
        let input = "Hi **bold** `code` [link](https://x.io)";
        let mut buf = [MdSpan::plain(""); 3];
        let count = parse_inline_spans_into(input, &mut buf);
        assert_eq!(count, 3);
        assert_eq!(buf[0].text, "Hi ");
        assert_eq!(buf[1].text, "bold");
        assert!(buf[1].style.is_bold());

        let mut visited = 0usize;
        parse_inline_spans_visit(input, |_| visited += 1);
        assert_eq!(visited, parse_inline_spans(input).count());
    }

    #[test]
    fn list_number_formatter_and_word_chunk_nbsp() {
        let mut buf = [0u8; LIST_NUM_BUF_LEN];
        assert_eq!(format_list_number_stack(0, '.', &mut buf), "0.");
        assert_eq!(format_list_number_stack(1, '.', &mut buf), "1.");
        assert_eq!(format_list_number_stack(42, ')', &mut buf), "42)");
        assert_eq!(
            format_list_number_stack(u32::MAX, '.', &mut buf),
            "4294967295."
        );

        // Non-breaking space stays glued inside one word chunk.
        let chunks: Vec<_> = WordChunkIter::new("w\u{00A0}domu i\u{00A0}kota").collect();
        assert_eq!(
            chunks,
            vec![("w\u{00A0}domu", false), (" ", true), ("i\u{00A0}kota", false)]
        );
    }

    #[test]
    fn render_markdown_emits_geometry_and_stats() {
        let mut ctx = setup_ctx_with_font();
        let cfg = MarkdownConfig::dark();
        let doc = "\
# Heading One
## Heading Two
### Heading Three

Paragraph with **bold**, *italic*, ~~strike~~, and `code`.

- Bullet A
  - Bullet B
1. First item
2. Second item

> Quote line
>> Nested quote

---

```rust
fn main() {
\tprintln!(\"hi\");
}
```
";
        begin_md_window(&mut ctx);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let (click, stats) = render_markdown_ex(&mut ctx, doc, &cfg);
        let vtx_after = ctx.draw_lists[dl_idx].vtx_buffer.len();
        ctx.end();
        ctx.render();

        assert!(click.is_none());
        assert!(vtx_after > vtx_before);
        assert_eq!(stats.headings_rendered, 3);
        assert_eq!(stats.list_items_rendered, 4);
        assert_eq!(stats.blockquote_lines_rendered, 2);
        assert_eq!(stats.code_blocks_rendered, 1);
        assert_eq!(stats.horizontal_rules_rendered, 1);
        assert!(stats.total_size.y > 0.0);

        let est_h = measure_markdown_height(&ctx.fonts, doc, 400.0, &cfg);
        assert!(est_h > 0.0);
    }

    #[test]
    fn render_markdown_empty_and_headless_atlas() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let cfg = MarkdownConfig::compact();

        begin_md_window(&mut ctx);
        let (click_empty, stats_empty) = render_markdown_ex(&mut ctx, "", &cfg);
        assert!(click_empty.is_none());
        assert_eq!(stats_empty.lines_processed, 0);
        assert_eq!(stats_empty.total_size.y, 0.0);

        // Headless atlas (empty glyph map) still emits structural geometry cleanly.
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        let (_, stats) = render_markdown_ex(&mut ctx, "---\n- item\n[go](https://x.io)", &cfg);
        assert!(ctx.draw_lists[dl_idx].vtx_buffer.len() > vtx_before);
        assert_eq!(stats.horizontal_rules_rendered, 1);
        assert_eq!(stats.list_items_rendered, 1);
        assert_eq!(stats.link_segments_rendered, 1);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn render_markdown_link_hover_tooltip_and_click() {
        let mut ctx = setup_ctx_with_font();
        let cfg = MarkdownConfig::new();
        let doc = "[RimGui](https://example.org/rimgui)";

        // Frame 1: lay out and discover the link center inside the window.
        begin_md_window(&mut ctx);
        let start = ctx.get_cursor_screen_pos();
        let click1 = render_markdown(&mut ctx, doc, &cfg);
        assert!(click1.is_none());
        ctx.end();
        ctx.render();

        let link_pos = Vec2::new(start.x + 12.0, start.y + 4.0);

        // Frame 2: hover shows hand cursor and tooltip window.
        ctx.add_mouse_pos_event(link_pos.x, link_pos.y);
        begin_md_window(&mut ctx);
        let click2 = render_markdown(&mut ctx, doc, &cfg);
        assert!(click2.is_none());
        assert_eq!(ctx.mouse_cursor, MouseCursor::Hand);
        assert!(ctx.find_window_by_name("##Tooltip_00").is_some());
        ctx.end();
        ctx.render();

        // Frame 3: mouse down inside link.
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_md_window(&mut ctx);
        assert!(render_markdown(&mut ctx, doc, &cfg).is_none());
        ctx.end();
        ctx.render();

        // Frame 4: mouse release inside link activates click and returns MdLinkClick.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_md_window(&mut ctx);
        let click4 = render_markdown(&mut ctx, doc, &cfg).expect("expected link click");
        assert_eq!(click4.label, "RimGui");
        assert_eq!(click4.url, "https://example.org/rimgui");
        assert_eq!(click4.line_index, 0);
        assert!(!click4.is_autolink);
        ctx.end();
        ctx.render();
    }

    #[test]
    fn render_markdown_unicode_polish_and_wrapping() {
        let mut ctx = setup_ctx_with_font();
        let cfg = MarkdownConfig::light().with_wrap_width(90.0);
        let doc = "Zażółć gęślą jaźń w\u{00A0}domu oraz bardzo_dlugi_identyfikator_rust";

        begin_md_window(&mut ctx);
        let (click, stats) = render_markdown_ex(&mut ctx, doc, &cfg);
        ctx.end();
        ctx.render();

        assert!(click.is_none());
        assert!(stats.total_size.y > ctx.fonts.font_size * 1.5);
    }

    #[test]
    fn render_markdown_autolink_and_code_block_markers() {
        let mut ctx = setup_ctx_with_font();
        let mut cfg = MarkdownConfig::new();
        cfg.show_code_fence_markers = true;
        let doc = "Auto: <https://example.com>\n```sh\necho ok\n```";

        begin_md_window(&mut ctx);
        let (_, stats) = render_markdown_ex(&mut ctx, doc, &cfg);
        ctx.end();
        ctx.render();

        assert_eq!(stats.link_segments_rendered, 1);
        assert_eq!(stats.code_blocks_rendered, 1);
        assert_eq!(stats.lines_processed, 4);
    }
}

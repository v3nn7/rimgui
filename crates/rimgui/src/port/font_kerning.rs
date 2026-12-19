// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation glyph shaping, kerning, ligature substitution, tab-stop
//! resolution, font fallback chaining, pen snapping, and visual-bounds helpers
//! for [`FontAtlas`].
//!
//! # Overview
//!
//! - [`KerningPair`] / [`KerningTable`]: sorted, deduplicated pair kerning
//!   table queried via binary search in `O(log n)` time, including a realistic
//!   Latin + Polish diacritic preset ([`KerningTable::common_latin_and_polish_preset`]).
//! - [`LigatureRule`] / [`LigatureTable`]: fixed-capacity, longest-match-first
//!   substitution rules covering standard typographic ligatures (`fi`, `fl`,
//!   `ffi`, `ffl`) and common programming ligatures (`->`, `=>`, `!=`).
//! - [`TabStop`] / [`TabStopList`]: sorted tab-stop positions with configurable
//!   repeating interval fallback and left/center/right alignment helpers.
//! - [`TextMetricsOptions`] / [`SnapMode`]: scaling, tracking, word spacing,
//!   line-height scaling, kerning, ligature, HiDPI pen-snapping, truncation,
//!   and Polish NBSP options.
//! - [`GlyphFallbackChain`] / [`ResolvedGlyph`]: non-owning, zero-allocation
//!   font fallback chain with baseline alignment across fonts of differing
//!   native sizes.
//! - [`shape_line_zero_alloc`] / [`measure_line_zero_alloc`]: allocation-free
//!   single-line shaper outputting [`ShapedGlyph`] records into a caller-owned
//!   slice, complete with overflow counting for two-pass sizing.
//! - [`snap_pen_x`]: HiDPI-aware horizontal pen position snapper.
//! - [`calc_visual_bounds`] / [`calc_ink_overhang`] / [`hit_test_x`] /
//!   [`caret_x_for_byte_offset`]: tight ink bounding boxes, overhang metrics,
//!   and caret hit-testing utilities.
//!
//! # Coordinate Convention
//!
//! Matches `rimgui::draw::DrawList` and Dear ImGui's baked `ImFontGlyph`
//! layout (Y-down screen space):
//!
//! - `origin.y` is the **line top**.
//! - `baseline_y = origin.y + primary.ascent * scale`.
//! - `FontGlyph::y0` and `FontGlyph::y1` are downward offsets from the owning
//!   font's line top. For a fallback font with a different native ascent,
//!   `y_offset = primary_ascent_scaled - fallback_ascent_scaled` aligns both
//!   baselines while keeping the primary font's `y_offset == 0.0`.
//! - A glyph has visible ink if and only if `x1 > x0 && y1 > y0`.
//!
//! # Safety & Allocation Guarantee
//!
//! Pure safe Rust (Edition 2024): zero external dependencies, zero `unsafe`,
//! zero `static mut`, zero `Rc<RefCell<_>>`. [`shape_line_zero_alloc`] performs
//! zero heap allocations.

use core::cmp::Ordering;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::draw::{FontAtlas, FontGlyph};
use crate::types::{Rect, Vec2, find_rendered_text_end};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default number of space advances per automatic tab stop when no explicit
/// stop or interval is configured.
pub const DEFAULT_TAB_WIDTH_SPACES: f32 = 4.0;

/// Fallback factor multiplied by `font_size` when a font lacks an explicit
/// space glyph and has a non-positive `fallback_advance_x`.
pub const DEFAULT_SPACE_ADVANCE_FACTOR: f32 = 0.55;

/// Default Unicode replacement character (`U+FFFD`).
pub const DEFAULT_REPLACEMENT_CHAR: char = '\u{FFFD}';

/// Maximum UTF-32 codepoint length of a single [`LigatureRule`] input sequence.
pub const MAX_LIGATURE_LEN: usize = 8;

/// Maximum number of fallback fonts stored inline in a [`GlyphFallbackChain`]
/// without referencing an external slice.
pub const MAX_INLINE_FALLBACKS: usize = 8;

/// Non-breaking space (`U+00A0`), common in Polish typography to keep
/// single-letter prepositions/conjunctions attached to the following word.
pub const NBSP_CHAR: char = '\u{00A0}';

/// Epsilon used when comparing tab-stop positions for forward advancement.
const TAB_STOP_EPSILON: f32 = 1e-4;

/// Unicode codepoint for standard ligature `fi` (`U+FB01`).
pub const LIGATURE_FI: char = '\u{FB01}';
/// Unicode codepoint for standard ligature `fl` (`U+FB02`).
pub const LIGATURE_FL: char = '\u{FB02}';
/// Unicode codepoint for standard ligature `ffi` (`U+FB03`).
pub const LIGATURE_FFI: char = '\u{FB03}';
/// Unicode codepoint for standard ligature `ffl` (`U+FB04`).
pub const LIGATURE_FFL: char = '\u{FB04}';
/// Unicode codepoint for programming ligature `->` (`U+2192`).
pub const LIGATURE_ARROW: char = '\u{2192}';
/// Unicode codepoint for programming ligature `=>` (`U+21D2`).
pub const LIGATURE_FAT_ARROW: char = '\u{21D2}';
/// Unicode codepoint for programming ligature `!=` (`U+2260`).
pub const LIGATURE_NOT_EQUAL: char = '\u{2260}';

// ---------------------------------------------------------------------------
// Character classification helpers
// ---------------------------------------------------------------------------

/// Returns `true` if `ch` is a Unicode combining mark whose horizontal advance
/// should normally be zero and which should not break kerning across a base
/// character (e.g. combining acute `U+0301` or combining ogonek `U+0328` used
/// in NFD-decomposed Polish text).
#[inline]
pub const fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    (cp >= 0x0300 && cp <= 0x036F)
        || (cp >= 0x1AB0 && cp <= 0x1AFF)
        || (cp >= 0x1DC0 && cp <= 0x1DFF)
        || (cp >= 0x20D0 && cp <= 0x20FF)
        || (cp >= 0xFE20 && cp <= 0xFE2F)
}

/// Returns `true` if `ch` is a zero-width formatting/control codepoint that
/// occupies no horizontal space during line shaping.
#[inline]
pub const fn is_zero_width_format(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}' // Soft hyphen
            | '\u{200B}' // Zero-width space
            | '\u{200C}' // Zero-width non-joiner
            | '\u{200D}' // Zero-width joiner
            | '\u{2060}' // Word joiner
            | '\u{FEFF}' // Byte order mark / ZWNBSP
    )
}

/// Returns `true` if `ch` is treated as a horizontal space subject to
/// [`TextMetricsOptions::word_spacing`].
#[inline]
pub const fn is_word_space(ch: char) -> bool {
    matches!(
        ch,
        ' ' | '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

/// Returns `true` if a glyph has visible ink bounds in `FontAtlas` space.
#[inline]
fn glyph_has_ink(g: &FontGlyph) -> bool {
    g.x1 > g.x0 && g.y1 > g.y0
}

/// Normalizes `-0.0` to `+0.0` so signed zero never leaks into comparisons.
#[inline]
fn clean_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Packs two Unicode scalar values into a single strictly ordered 64-bit key.
#[inline]
const fn pack_kerning_key(left: char, right: char) -> u64 {
    ((left as u64) << 32) | (right as u64)
}

/// Computes a safe positive font scale ratio for a target pixel size.
#[inline]
fn compute_scale(native_size: f32, target_size: f32) -> f32 {
    if !native_size.is_finite() || native_size <= 0.0 {
        return 1.0;
    }
    if !target_size.is_finite() || target_size <= 0.0 {
        return 1.0;
    }
    target_size / native_size
}

/// Returns the best available single-space advance for `atlas` in unscaled pixels.
#[inline]
fn raw_space_advance(atlas: &FontAtlas) -> f32 {
    if let Some(space) = atlas.glyph(' ') {
        if space.advance_x.is_finite() && space.advance_x > 0.0 {
            return space.advance_x;
        }
    }
    if atlas.fallback_advance_x.is_finite() && atlas.fallback_advance_x > 0.0 {
        return atlas.fallback_advance_x;
    }
    let size = if atlas.font_size.is_finite() && atlas.font_size > 0.0 {
        atlas.font_size
    } else {
        13.0
    };
    size * DEFAULT_SPACE_ADVANCE_FACTOR
}

// ---------------------------------------------------------------------------
// KerningPair & KerningTable
// ---------------------------------------------------------------------------

/// A single pairwise kerning adjustment between adjacent characters.
///
/// Negative `advance_offset` pulls `right` closer to `left` (e.g. `AV`, `To`,
/// `Ły`); positive values push them apart.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct KerningPair {
    /// Leading (left) character of the pair.
    pub left: char,
    /// Trailing (right) character of the pair.
    pub right: char,
    /// Horizontal pen adjustment in pixels (or unscaled font pixels).
    pub advance_offset: f32,
}

impl KerningPair {
    /// Creates a new kerning pair `(left, right) -> advance_offset`.
    #[inline]
    pub const fn new(left: char, right: char, advance_offset: f32) -> Self {
        Self {
            left,
            right,
            advance_offset,
        }
    }

    /// Returns the packed lexicographical sort key `(left << 32) | right`.
    #[inline]
    pub const fn key(self) -> u64 {
        pack_kerning_key(self.left, self.right)
    }
}

/// Sorted, deduplicated kerning pair table queried via binary search.
///
/// Invariants maintained by all constructors and mutators:
/// - `pairs` is strictly sorted in ascending order of `(left, right)`.
/// - No two entries share the same `(left, right)` key.
/// - On duplicate keys during construction or [`KerningTable::merge`], the
///   later / incoming entry wins.
///
/// [`KerningTable::default_scale`] lets callers store normalized or em-scaled
/// offsets and adjust them globally without mutating every pair.
#[derive(Clone, Debug, PartialEq)]
pub struct KerningTable {
    pairs: Vec<KerningPair>,
    default_scale: f32,
}

impl Default for KerningTable {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl KerningTable {
    /// Creates an empty kerning table with `default_scale = 1.0`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            pairs: Vec::new(),
            default_scale: 1.0,
        }
    }

    /// Creates an empty kerning table with pre-allocated capacity.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pairs: Vec::with_capacity(capacity),
            default_scale: 1.0,
        }
    }

    /// Builds a sorted, deduplicated table from an iterator of [`KerningPair`].
    ///
    /// When duplicate `(left, right)` pairs appear, the last one wins.
    pub fn from_pairs(pairs: impl IntoIterator<Item = KerningPair>) -> Self {
        let mut table = Self {
            pairs: pairs.into_iter().collect(),
            default_scale: 1.0,
        };
        table.sort_and_dedup();
        table
    }

    /// Builds a table from raw `(left, right, advance_offset)` tuples.
    pub fn from_raw_pairs(raw: &[(char, char, f32)]) -> Self {
        let mut table = Self::with_capacity(raw.len());
        for &(left, right, offset) in raw {
            table.pairs.push(KerningPair::new(left, right, offset));
        }
        table.sort_and_dedup();
        table
    }

    /// Builds a table from a `Vec` that is expected to already be sorted and
    /// deduplicated. Validates the invariant in `O(n)` and falls back to
    /// sorting/deduplicating only if violated (no `unsafe` required).
    pub fn from_presorted(pairs: Vec<KerningPair>) -> Self {
        let mut table = Self {
            pairs,
            default_scale: 1.0,
        };
        if !table.is_sorted_and_unique() {
            table.sort_and_dedup();
        }
        table
    }

    /// Returns a practical preset of Latin and Polish diacritic kerning pairs
    /// scaled proportionally to `em_px` (e.g. `font.font_size`).
    ///
    /// Offsets are calibrated as fractions of `em_px` so the table works across
    /// any pixel size (12 px, 16 px, 24 px, ...).
    pub fn common_latin_and_polish_preset(em_px: f32) -> Self {
        let em = if em_px.is_finite() && em_px > 0.0 {
            em_px
        } else {
            13.0
        };
        const REL: &[(char, char, f32)] = &[
            // Uppercase - uppercase
            ('A', 'T', -0.065),
            ('A', 'V', -0.080),
            ('A', 'W', -0.065),
            ('A', 'Y', -0.085),
            ('F', 'A', -0.070),
            ('F', 'Ą', -0.070),
            ('L', 'O', -0.025),
            ('L', 'Ó', -0.025),
            ('L', 'T', -0.070),
            ('L', 'V', -0.075),
            ('L', 'W', -0.060),
            ('L', 'Y', -0.080),
            ('P', 'A', -0.075),
            ('P', 'Ą', -0.075),
            ('T', 'A', -0.065),
            ('T', 'Ą', -0.065),
            ('T', 'O', -0.030),
            ('T', 'Ó', -0.030),
            ('V', 'A', -0.080),
            ('V', 'Ą', -0.080),
            ('V', 'O', -0.035),
            ('V', 'Ó', -0.035),
            ('W', 'A', -0.065),
            ('W', 'Ą', -0.065),
            ('W', 'O', -0.030),
            ('W', 'Ó', -0.030),
            ('Y', 'A', -0.085),
            ('Y', 'Ą', -0.085),
            ('Y', 'O', -0.040),
            ('Y', 'Ó', -0.040),
            ('Ą', 'T', -0.065),
            ('Ą', 'V', -0.080),
            ('Ą', 'W', -0.065),
            ('Ą', 'Y', -0.085),
            ('Ł', 'A', -0.025),
            ('Ł', 'O', -0.035),
            ('Ł', 'Ó', -0.035),
            ('Ł', 'T', -0.055),
            ('Ł', 'V', -0.060),
            ('Ł', 'W', -0.050),
            ('Ł', 'Y', -0.065),
            // Uppercase - lowercase (including Polish diacritics)
            ('F', 'a', -0.040),
            ('F', 'ą', -0.040),
            ('F', 'e', -0.030),
            ('F', 'ę', -0.030),
            ('F', 'o', -0.035),
            ('F', 'ó', -0.035),
            ('K', 'o', -0.025),
            ('K', 'ó', -0.025),
            ('P', 'a', -0.030),
            ('P', 'ą', -0.030),
            ('P', 'o', -0.025),
            ('P', 'ó', -0.025),
            ('T', 'a', -0.055),
            ('T', 'ą', -0.055),
            ('T', 'c', -0.045),
            ('T', 'ć', -0.045),
            ('T', 'e', -0.050),
            ('T', 'ę', -0.050),
            ('T', 'o', -0.055),
            ('T', 'ó', -0.055),
            ('T', 's', -0.040),
            ('T', 'ś', -0.040),
            ('T', 'y', -0.045),
            ('T', 'z', -0.045),
            ('T', 'ź', -0.035),
            ('T', 'ż', -0.035),
            ('V', 'a', -0.060),
            ('V', 'ą', -0.060),
            ('V', 'e', -0.050),
            ('V', 'ę', -0.050),
            ('V', 'o', -0.055),
            ('V', 'ó', -0.055),
            ('V', 'y', -0.030),
            ('W', 'a', -0.050),
            ('W', 'ą', -0.050),
            ('W', 'e', -0.040),
            ('W', 'ę', -0.040),
            ('W', 'o', -0.045),
            ('W', 'ó', -0.045),
            ('W', 'y', -0.025),
            ('Y', 'a', -0.065),
            ('Y', 'ą', -0.065),
            ('Y', 'e', -0.055),
            ('Y', 'ę', -0.055),
            ('Y', 'o', -0.060),
            ('Y', 'ó', -0.060),
            ('Ł', 'a', -0.030),
            ('Ł', 'ą', -0.030),
            ('Ł', 'o', -0.035),
            ('Ł', 'ó', -0.035),
            ('Ł', 'y', -0.040),
            // Lowercase - lowercase & punctuation
            ('f', ')', 0.025),
            ('f', ',', -0.045),
            ('f', '.', -0.045),
            ('k', 'o', -0.020),
            ('k', 'ó', -0.020),
            ('r', ',', -0.045),
            ('r', '.', -0.045),
            ('v', ',', -0.045),
            ('v', '.', -0.045),
            ('w', ',', -0.035),
            ('w', '.', -0.035),
            ('y', ',', -0.045),
            ('y', '.', -0.045),
            ('ł', 'o', -0.020),
            ('ł', 'ó', -0.020),
        ];

        let mut table = Self::with_capacity(REL.len());
        for &(left, right, rel) in REL {
            table.pairs.push(KerningPair::new(left, right, rel * em));
        }
        table.sort_and_dedup();
        table
    }

    /// Returns `true` if `pairs` is strictly ascending with unique keys.
    pub fn is_sorted_and_unique(&self) -> bool {
        let mut prev_key: Option<u64> = None;
        for pair in &self.pairs {
            let key = pair.key();
            if let Some(prev) = prev_key {
                if key <= prev {
                    return false;
                }
            }
            prev_key = Some(key);
        }
        true
    }

    /// Sorts `pairs` by `(left, right)` and deduplicates, keeping the last
    /// inserted entry for any duplicate pair key.
    pub fn sort_and_dedup(&mut self) {
        if self.pairs.len() <= 1 {
            return;
        }
        // Stable sort preserves insertion order among identical keys so the
        // last entry sits at the end of each equal-key run.
        self.pairs.sort_by_key(|p| p.key());
        let mut write = 0_usize;
        for read in 1..self.pairs.len() {
            if self.pairs[read].key() == self.pairs[write].key() {
                self.pairs[write] = self.pairs[read];
            } else {
                write += 1;
                self.pairs[write] = self.pairs[read];
            }
        }
        self.pairs.truncate(write + 1);
    }

    /// Removes entries whose absolute offset is `<= epsilon`.
    pub fn prune_zeros(&mut self, epsilon: f32) {
        let eps = if epsilon.is_finite() && epsilon >= 0.0 {
            epsilon
        } else {
            0.0
        };
        self.pairs.retain(|p| p.advance_offset.abs() > eps);
    }

    /// Inserts or updates a kerning pair while keeping the table sorted.
    pub fn insert(&mut self, left: char, right: char, advance_offset: f32) {
        let target = pack_kerning_key(left, right);
        match self.pairs.binary_search_by_key(&target, |p| p.key()) {
            Ok(idx) => {
                self.pairs[idx].advance_offset = advance_offset;
            }
            Err(idx) => {
                self.pairs
                    .insert(idx, KerningPair::new(left, right, advance_offset));
            }
        }
    }

    /// Removes a kerning pair and returns its previous raw offset, if present.
    pub fn remove(&mut self, left: char, right: char) -> Option<f32> {
        let target = pack_kerning_key(left, right);
        match self.pairs.binary_search_by_key(&target, |p| p.key()) {
            Ok(idx) => Some(self.pairs.remove(idx).advance_offset),
            Err(_) => None,
        }
    }

    /// Looks up the unscaled raw offset for `(left, right)`, or `None`.
    #[inline]
    pub fn lookup_raw(&self, left: char, right: char) -> Option<f32> {
        let target = pack_kerning_key(left, right);
        self.pairs
            .binary_search_by_key(&target, |p| p.key())
            .ok()
            .map(|idx| self.pairs[idx].advance_offset)
    }

    /// Looks up the offset for `(left, right)` multiplied by `default_scale`.
    #[inline]
    pub fn lookup(&self, left: char, right: char) -> Option<f32> {
        self.lookup_raw(left, right)
            .map(|v| clean_zero(v * self.default_scale))
    }

    /// Returns the unscaled kerning offset for `(left, right)`, or `0.0`.
    #[inline]
    pub fn get_raw(&self, left: char, right: char) -> f32 {
        self.lookup_raw(left, right).unwrap_or(0.0)
    }

    /// Returns the kerning offset for `(left, right)` multiplied by
    /// [`KerningTable::default_scale`], or `0.0` if absent.
    #[inline]
    pub fn get(&self, left: char, right: char) -> f32 {
        self.lookup(left, right).unwrap_or(0.0)
    }

    /// Returns the kerning offset multiplied by `default_scale * extra_scale`.
    #[inline]
    pub fn get_scaled(&self, left: char, right: char, extra_scale: f32) -> f32 {
        if !extra_scale.is_finite() || extra_scale == 0.0 {
            return 0.0;
        }
        match self.lookup_raw(left, right) {
            Some(v) => clean_zero(v * self.default_scale * extra_scale),
            None => 0.0,
        }
    }

    /// Returns all pairs whose leading character is `left` as a contiguous
    /// sorted slice in `O(log n)` time.
    pub fn pairs_for_left(&self, left: char) -> &[KerningPair] {
        let start = self.pairs.partition_point(|p| p.left < left);
        let end = start + self.pairs[start..].partition_point(|p| p.left == left);
        &self.pairs[start..end]
    }

    /// Merges another kerning table into `self` in `O(n + m)` time.
    ///
    /// Pairs in `other` are pre-scaled by `other.default_scale / self.default_scale`
    /// when scales differ, and override matching pairs from `self`.
    pub fn merge(&mut self, other: &KerningTable) {
        if other.pairs.is_empty() {
            return;
        }
        let ratio = if self.default_scale.is_finite() && self.default_scale != 0.0 {
            other.default_scale / self.default_scale
        } else {
            1.0
        };
        let mut merged = Vec::with_capacity(self.pairs.len() + other.pairs.len());
        let mut i = 0_usize;
        let mut j = 0_usize;
        while i < self.pairs.len() && j < other.pairs.len() {
            let a = self.pairs[i];
            let b = other.pairs[j];
            match a.key().cmp(&b.key()) {
                Ordering::Less => {
                    merged.push(a);
                    i += 1;
                }
                Ordering::Greater => {
                    merged.push(KerningPair::new(b.left, b.right, b.advance_offset * ratio));
                    j += 1;
                }
                Ordering::Equal => {
                    merged.push(KerningPair::new(b.left, b.right, b.advance_offset * ratio));
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < self.pairs.len() {
            merged.push(self.pairs[i]);
            i += 1;
        }
        while j < other.pairs.len() {
            let b = other.pairs[j];
            merged.push(KerningPair::new(b.left, b.right, b.advance_offset * ratio));
            j += 1;
        }
        self.pairs = merged;
    }

    /// Multiplies every stored offset in-place by `factor`.
    pub fn scale_all(&mut self, factor: f32) {
        if !factor.is_finite() {
            return;
        }
        for pair in &mut self.pairs {
            pair.advance_offset = clean_zero(pair.advance_offset * factor);
        }
    }

    /// Clears all pairs while preserving allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.pairs.clear();
    }

    /// Returns the number of kerning pairs in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Returns `true` if the table contains no kerning pairs.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Returns the sorted slice of all kerning pairs.
    #[inline]
    pub fn pairs(&self) -> &[KerningPair] {
        &self.pairs
    }

    /// Returns the table-wide scale multiplier (default `1.0`).
    #[inline]
    pub fn default_scale(&self) -> f32 {
        self.default_scale
    }

    /// Updates the table-wide scale multiplier. Non-finite values are ignored.
    #[inline]
    pub fn set_default_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.default_scale = scale;
        }
    }
}

// ---------------------------------------------------------------------------
// LigatureKind, LigatureFlags, LigatureRule & LigatureTable
// ---------------------------------------------------------------------------

/// Classification of a ligature substitution rule.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LigatureKind {
    /// Standard typographic ligatures (`fi`, `fl`, `ffi`, `ffl`).
    #[default]
    Standard,
    /// Programming / monospace operator ligatures (`->`, `=>`, `!=`).
    Programming,
    /// Optional discretionary ligatures (e.g. `ct`, `st`).
    Discretionary,
}

impl LigatureKind {
    /// Returns the single flag bit corresponding to this ligature category.
    #[inline]
    pub const fn flag_bit(self) -> LigatureFlags {
        match self {
            Self::Standard => LigatureFlags::STANDARD,
            Self::Programming => LigatureFlags::PROGRAMMING,
            Self::Discretionary => LigatureFlags::DISCRETIONARY,
        }
    }
}

define_flags! {
    /// Bitmask controlling which categories of ligatures are enabled during shaping.
    pub struct LigatureFlags(u32) {
        /// Disable all ligature substitutions.
        const NONE = 0;
        /// Standard typographic ligatures (`fi`, `fl`, `ffi`, `ffl`).
        const STANDARD = 1 << 0;
        /// Programming operator ligatures (`->`, `=>`, `!=`).
        const PROGRAMMING = 1 << 1;
        /// Discretionary ligatures.
        const DISCRETIONARY = 1 << 2;
        /// Enable standard and programming ligatures.
        const STANDARD_AND_PROGRAMMING = (1 << 0) | (1 << 1);
        /// Enable every ligature category.
        const ALL = (1 << 0) | (1 << 1) | (1 << 2);
    }
}

/// A single allocation-free ligature substitution rule.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LigatureRule {
    input: [char; MAX_LIGATURE_LEN],
    input_len: u8,
    replacement: char,
    kind: LigatureKind,
    advance_scale: f32,
}

impl LigatureRule {
    /// Creates a new rule substituting `sequence` with `replacement`.
    ///
    /// Returns `None` if `sequence` has fewer than 2 characters or more than
    /// [`MAX_LIGATURE_LEN`] characters.
    pub fn new(sequence: &str, replacement: char, kind: LigatureKind) -> Option<Self> {
        let mut input = ['\0'; MAX_LIGATURE_LEN];
        let mut len = 0_usize;
        for ch in sequence.chars() {
            if len >= MAX_LIGATURE_LEN {
                return None;
            }
            input[len] = ch;
            len += 1;
        }
        if len < 2 {
            return None;
        }
        Some(Self {
            input,
            input_len: len as u8,
            replacement,
            kind,
            advance_scale: 1.0,
        })
    }

    /// Shorthand for creating a [`LigatureKind::Standard`] rule.
    #[inline]
    pub fn standard(sequence: &str, replacement: char) -> Option<Self> {
        Self::new(sequence, replacement, LigatureKind::Standard)
    }

    /// Shorthand for creating a [`LigatureKind::Programming`] rule.
    #[inline]
    pub fn programming(sequence: &str, replacement: char) -> Option<Self> {
        Self::new(sequence, replacement, LigatureKind::Programming)
    }

    /// Shorthand for creating a [`LigatureKind::Discretionary`] rule.
    #[inline]
    pub fn discretionary(sequence: &str, replacement: char) -> Option<Self> {
        Self::new(sequence, replacement, LigatureKind::Discretionary)
    }

    /// Sets an advance multiplier applied when this ligature is emitted.
    #[inline]
    pub fn with_advance_scale(mut self, scale: f32) -> Self {
        if scale.is_finite() && scale > 0.0 {
            self.advance_scale = scale;
        }
        self
    }

    /// Returns the input character slice matched by this rule.
    #[inline]
    pub fn input_chars(&self) -> &[char] {
        &self.input[..self.input_len as usize]
    }

    /// Returns the number of characters matched by this rule.
    #[inline]
    pub const fn input_len(&self) -> usize {
        self.input_len as usize
    }

    /// Returns the first character of the rule input.
    #[inline]
    pub const fn first_char(&self) -> char {
        self.input[0]
    }

    /// Returns the replacement codepoint emitted when the rule matches.
    #[inline]
    pub const fn replacement(&self) -> char {
        self.replacement
    }

    /// Returns the ligature category.
    #[inline]
    pub const fn kind(&self) -> LigatureKind {
        self.kind
    }

    /// Returns the advance multiplier for this rule (default `1.0`).
    #[inline]
    pub const fn advance_scale(&self) -> f32 {
        self.advance_scale
    }

    /// Returns `true` if `chars` starts with this rule's input sequence.
    #[inline]
    pub fn matches_chars(&self, chars: &[char]) -> bool {
        let len = self.input_len as usize;
        chars.len() >= len && chars[..len] == self.input[..len]
    }

    /// Returns the matched UTF-8 byte length if `text` starts with this rule's
    /// input sequence, or `None` otherwise (zero allocations).
    #[inline]
    pub fn matches_str_byte_len(&self, text: &str) -> Option<usize> {
        let len = self.input_len as usize;
        let mut iter = text.chars();
        let mut byte_len = 0_usize;
        for &expected in &self.input[..len] {
            let ch = iter.next()?;
            if ch != expected {
                return None;
            }
            byte_len += ch.len_utf8();
        }
        Some(byte_len)
    }

    /// Returns `true` if `text` starts with this rule's input sequence.
    #[inline]
    pub fn matches_str(&self, text: &str) -> bool {
        self.matches_str_byte_len(text).is_some()
    }
}

/// Successful ligature match result returned by [`LigatureTable`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LigatureMatch {
    /// Index of the matched rule inside [`LigatureTable::rules`].
    pub rule_index: usize,
    /// Replacement glyph codepoint.
    pub replacement: char,
    /// UTF-8 byte length consumed from the input string.
    pub byte_len: usize,
    /// Number of input Unicode scalar values consumed.
    pub char_len: usize,
    /// Category of the matched ligature.
    pub kind: LigatureKind,
    /// Advance multiplier configured on the rule.
    pub advance_scale: f32,
}

/// Sorted ligature substitution table with longest-match-first priority.
///
/// Rules are ordered by:
/// 1. `first_char` ascending (for `O(log n)` candidate lookup via binary search).
/// 2. `input_len` descending (so `ffi` is tested before `fi`, `ffl` before `fl`).
/// 3. Remaining input characters ascending (deterministic tie-breaking).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LigatureTable {
    rules: Vec<LigatureRule>,
}

impl LigatureTable {
    /// Creates an empty ligature table.
    #[inline]
    pub const fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Builds a table containing the default standard typographic ligatures
    /// (`fi`, `fl`, `ffi`, `ffl`) and common programming ligatures
    /// (`->`, `=>`, `!=`).
    pub fn with_defaults() -> Self {
        let mut table = Self::new();
        table.add_standard_defaults();
        table.add_programming_defaults();
        table
    }

    /// Builds a table containing only `fi`, `fl`, `ffi`, and `ffl`.
    pub fn standard_only() -> Self {
        let mut table = Self::new();
        table.add_standard_defaults();
        table
    }

    /// Builds a table containing only `->`, `=>`, and `!=`.
    pub fn programming_only() -> Self {
        let mut table = Self::new();
        table.add_programming_defaults();
        table
    }

    /// Builds a sorted ligature table from an iterator of rules.
    pub fn from_rules(rules: impl IntoIterator<Item = LigatureRule>) -> Self {
        let mut table = Self {
            rules: rules.into_iter().collect(),
        };
        table.sort_and_dedup();
        table
    }

    fn add_standard_defaults(&mut self) {
        for (seq, repl) in [
            ("ffi", LIGATURE_FFI),
            ("ffl", LIGATURE_FFL),
            ("fi", LIGATURE_FI),
            ("fl", LIGATURE_FL),
        ] {
            if let Some(rule) = LigatureRule::standard(seq, repl) {
                self.insert(rule);
            }
        }
    }

    fn add_programming_defaults(&mut self) {
        for (seq, repl) in [
            ("->", LIGATURE_ARROW),
            ("=>", LIGATURE_FAT_ARROW),
            ("!=", LIGATURE_NOT_EQUAL),
        ] {
            if let Some(rule) = LigatureRule::programming(seq, repl) {
                self.insert(rule);
            }
        }
    }

    fn rule_cmp(a: &LigatureRule, b: &LigatureRule) -> Ordering {
        match a.first_char().cmp(&b.first_char()) {
            Ordering::Equal => {}
            ord => return ord,
        }
        // Longer sequences sort earlier so longest match always wins.
        match b.input_len().cmp(&a.input_len()) {
            Ordering::Equal => {}
            ord => return ord,
        }
        a.input_chars().cmp(b.input_chars())
    }

    fn sort_and_dedup(&mut self) {
        if self.rules.len() <= 1 {
            return;
        }
        self.rules.sort_by(Self::rule_cmp);
        let mut write = 0_usize;
        for read in 1..self.rules.len() {
            if self.rules[read].input_chars() == self.rules[write].input_chars() {
                self.rules[write] = self.rules[read];
            } else {
                write += 1;
                self.rules[write] = self.rules[read];
            }
        }
        self.rules.truncate(write + 1);
    }

    /// Inserts or replaces a ligature rule while maintaining sort order.
    pub fn insert(&mut self, rule: LigatureRule) {
        match self.rules.binary_search_by(|r| Self::rule_cmp(r, &rule)) {
            Ok(idx) => {
                self.rules[idx] = rule;
            }
            Err(idx) => {
                self.rules.insert(idx, rule);
            }
        }
    }

    /// Removes the rule matching the exact input `sequence`, if present.
    pub fn remove(&mut self, sequence: &str) -> Option<LigatureRule> {
        let probe = LigatureRule::standard(sequence, '\0')?;
        let idx = self
            .rules
            .iter()
            .position(|r| r.input_chars() == probe.input_chars())?;
        Some(self.rules.remove(idx))
    }

    /// Returns the contiguous slice of candidate rules starting with `first`,
    /// ordered longest-first, along with its base index in `self.rules`.
    fn candidates_range(&self, first: char) -> (usize, &[LigatureRule]) {
        let start = self.rules.partition_point(|r| r.first_char() < first);
        let end = start + self.rules[start..].partition_point(|r| r.first_char() == first);
        (start, &self.rules[start..end])
    }

    /// Returns candidate rules beginning with `first` ordered longest-first.
    #[inline]
    pub fn candidates_for(&self, first: char) -> &[LigatureRule] {
        self.candidates_range(first).1
    }

    /// Attempts to match the longest enabled ligature rule at the start of
    /// `text` without allocating.
    #[inline]
    pub fn match_prefix(&self, text: &str, enabled_flags: LigatureFlags) -> Option<LigatureMatch> {
        self.match_prefix_filtered(text, enabled_flags, |_| true)
    }

    /// Attempts to match the longest enabled ligature rule at the start of
    /// `text` whose replacement glyph satisfies `accept_replacement`.
    ///
    /// Pass `|ch| chain.has_glyph(ch)` so ligatures only trigger when the active
    /// font atlas or fallback chain actually contains the replacement glyph.
    pub fn match_prefix_filtered<F>(
        &self,
        text: &str,
        enabled_flags: LigatureFlags,
        mut accept_replacement: F,
    ) -> Option<LigatureMatch>
    where
        F: FnMut(char) -> bool,
    {
        if enabled_flags.is_empty() || self.rules.is_empty() {
            return None;
        }
        let first = text.chars().next()?;
        let (base_idx, candidates) = self.candidates_range(first);
        for (offset, rule) in candidates.iter().enumerate() {
            if !enabled_flags.contains(rule.kind.flag_bit()) {
                continue;
            }
            if !accept_replacement(rule.replacement) {
                continue;
            }
            if let Some(byte_len) = rule.matches_str_byte_len(text) {
                return Some(LigatureMatch {
                    rule_index: base_idx + offset,
                    replacement: rule.replacement,
                    byte_len,
                    char_len: rule.input_len(),
                    kind: rule.kind,
                    advance_scale: rule.advance_scale,
                });
            }
        }
        None
    }

    /// Attempts to match the longest enabled ligature rule at the start of a
    /// character slice.
    pub fn match_char_slice(
        &self,
        chars: &[char],
        enabled_flags: LigatureFlags,
    ) -> Option<LigatureMatch> {
        if enabled_flags.is_empty() || self.rules.is_empty() {
            return None;
        }
        let &first = chars.first()?;
        let (base_idx, candidates) = self.candidates_range(first);
        for (offset, rule) in candidates.iter().enumerate() {
            if !enabled_flags.contains(rule.kind.flag_bit()) {
                continue;
            }
            if rule.matches_chars(chars) {
                let mut byte_len = 0_usize;
                for &ch in rule.input_chars() {
                    byte_len += ch.len_utf8();
                }
                return Some(LigatureMatch {
                    rule_index: base_idx + offset,
                    replacement: rule.replacement,
                    byte_len,
                    char_len: rule.input_len(),
                    kind: rule.kind,
                    advance_scale: rule.advance_scale,
                });
            }
        }
        None
    }

    /// Applies enabled ligatures across `text` and returns a new `String`.
    ///
    /// Intended for tests and non-hot paths; use [`shape_line_zero_alloc`] for
    /// zero-allocation per-frame shaping.
    pub fn apply_to_string(&self, text: &str, enabled_flags: LigatureFlags) -> String {
        let mut out = String::with_capacity(text.len());
        let mut idx = 0_usize;
        while idx < text.len() {
            let tail = &text[idx..];
            if let Some(m) = self.match_prefix(tail, enabled_flags) {
                out.push(m.replacement);
                idx += m.byte_len;
            } else if let Some(ch) = tail.chars().next() {
                out.push(ch);
                idx += ch.len_utf8();
            } else {
                break;
            }
        }
        out
    }

    /// Removes all rules from the table while preserving capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.rules.clear();
    }

    /// Returns the number of rules in the table.
    #[inline]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if the table has no rules.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Returns the sorted slice of all ligature rules.
    #[inline]
    pub fn rules(&self) -> &[LigatureRule] {
        &self.rules
    }
}

// ---------------------------------------------------------------------------
// TabStop, TabAlignment & TabStopList
// ---------------------------------------------------------------------------

/// Alignment behavior for an explicit tab stop.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TabAlignment {
    /// Text after the tab begins at the stop position.
    #[default]
    Left,
    /// Text segment following the tab is centered on the stop position.
    Center,
    /// Text segment following the tab ends at the stop position.
    Right,
}

/// A single tab stop measured relative to the line origin `origin.x`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TabStop {
    /// Distance in pixels from `origin.x` (should be `>= 0.0`).
    pub position: f32,
    /// Horizontal alignment applied to text anchored at this stop.
    pub alignment: TabAlignment,
}

impl TabStop {
    /// Creates a left-aligned tab stop at `position`.
    #[inline]
    pub const fn left(position: f32) -> Self {
        Self {
            position,
            alignment: TabAlignment::Left,
        }
    }

    /// Creates a center-aligned tab stop at `position`.
    #[inline]
    pub const fn center(position: f32) -> Self {
        Self {
            position,
            alignment: TabAlignment::Center,
        }
    }

    /// Creates a right-aligned tab stop at `position`.
    #[inline]
    pub const fn right(position: f32) -> Self {
        Self {
            position,
            alignment: TabAlignment::Right,
        }
    }

    /// Creates a tab stop with an explicit alignment.
    #[inline]
    pub const fn new(position: f32, alignment: TabAlignment) -> Self {
        Self {
            position,
            alignment,
        }
    }
}

/// Sorted list of explicit tab stops plus an optional repeating interval
/// fallback past the last explicit stop.
#[derive(Clone, Debug, PartialEq)]
pub struct TabStopList {
    stops: Vec<TabStop>,
    default_interval: f32,
}

impl Default for TabStopList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl TabStopList {
    /// Creates an empty tab-stop list with automatic space-based interval
    /// fallback (`4 * space_advance`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            stops: Vec::new(),
            default_interval: 0.0,
        }
    }

    /// Creates a tab-stop list with a uniform repeating interval in pixels.
    #[inline]
    pub fn with_interval(interval: f32) -> Self {
        Self {
            stops: Vec::new(),
            default_interval: if interval.is_finite() && interval > 0.0 {
                interval
            } else {
                0.0
            },
        }
    }

    /// Builds a sorted, left-aligned tab-stop list from pixel positions.
    pub fn from_positions(positions: impl IntoIterator<Item = f32>) -> Self {
        Self::from_positions_with_interval(positions, 0.0)
    }

    /// Builds a sorted, left-aligned tab-stop list with a repeating fallback
    /// interval for positions past the final explicit stop.
    pub fn from_positions_with_interval(
        positions: impl IntoIterator<Item = f32>,
        default_interval: f32,
    ) -> Self {
        let stops = positions.into_iter().map(TabStop::left);
        Self::from_stops(stops, default_interval)
    }

    /// Builds a sorted tab-stop list from explicit [`TabStop`] records.
    pub fn from_stops(stops: impl IntoIterator<Item = TabStop>, default_interval: f32) -> Self {
        let mut list = Self::with_interval(default_interval);
        for stop in stops {
            if stop.position.is_finite() && stop.position >= 0.0 {
                list.add_stop_aligned(stop.position, stop.alignment);
            }
        }
        list
    }

    /// Adds or replaces a left-aligned tab stop at `position`.
    #[inline]
    pub fn add_stop(&mut self, position: f32) {
        self.add_stop_aligned(position, TabAlignment::Left);
    }

    /// Adds or replaces an aligned tab stop at `position`.
    ///
    /// Non-finite or negative positions are ignored. Existing stops within
    /// [`TAB_STOP_EPSILON`] are updated in place.
    pub fn add_stop_aligned(&mut self, position: f32, alignment: TabAlignment) {
        if !position.is_finite() || position < 0.0 {
            return;
        }
        let pos = clean_zero(position);
        let idx = self
            .stops
            .partition_point(|s| s.position < pos - TAB_STOP_EPSILON);
        if idx < self.stops.len() && (self.stops[idx].position - pos).abs() <= TAB_STOP_EPSILON {
            self.stops[idx] = TabStop::new(pos, alignment);
        } else {
            self.stops.insert(idx, TabStop::new(pos, alignment));
        }
    }

    /// Removes the first stop within `tolerance` pixels of `position`.
    pub fn remove_stop(&mut self, position: f32, tolerance: f32) -> bool {
        if !position.is_finite() {
            return false;
        }
        let tol = if tolerance.is_finite() && tolerance >= 0.0 {
            tolerance
        } else {
            TAB_STOP_EPSILON
        };
        if let Some(idx) = self
            .stops
            .iter()
            .position(|s| (s.position - position).abs() <= tol)
        {
            self.stops.remove(idx);
            true
        } else {
            false
        }
    }

    /// Removes all explicit tab stops while keeping `default_interval`.
    #[inline]
    pub fn clear(&mut self) {
        self.stops.clear();
    }

    /// Returns the explicit repeating interval in pixels (`0.0` means automatic).
    #[inline]
    pub fn default_interval(&self) -> f32 {
        self.default_interval
    }

    /// Sets the repeating interval used past the final explicit stop.
    #[inline]
    pub fn set_default_interval(&mut self, interval: f32) {
        self.default_interval = if interval.is_finite() && interval > 0.0 {
            interval
        } else {
            0.0
        };
    }

    /// Returns the sorted slice of explicit tab stops.
    #[inline]
    pub fn stops(&self) -> &[TabStop] {
        &self.stops
    }

    /// Returns the number of explicit tab stops.
    #[inline]
    pub fn len(&self) -> usize {
        self.stops.len()
    }

    /// Returns `true` if there are no explicit tab stops.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Computes the effective repeating step past explicit stops.
    #[inline]
    fn effective_step(&self, fallback_space_advance: f32, default_tab_spaces: f32) -> f32 {
        if self.default_interval > 0.0 && self.default_interval.is_finite() {
            return self.default_interval;
        }
        let spaces = if default_tab_spaces.is_finite() && default_tab_spaces > 0.0 {
            default_tab_spaces
        } else {
            DEFAULT_TAB_WIDTH_SPACES
        };
        let space_adv = if fallback_space_advance.is_finite() && fallback_space_advance > 0.0 {
            fallback_space_advance
        } else {
            7.0
        };
        space_adv * spaces
    }

    /// Returns the next [`TabStop`] strictly after `current_pen_x` relative to
    /// `origin_x`.
    pub fn next_stop(
        &self,
        current_pen_x: f32,
        origin_x: f32,
        fallback_space_advance: f32,
        default_tab_spaces: f32,
    ) -> TabStop {
        let rel = if current_pen_x.is_finite() && origin_x.is_finite() {
            current_pen_x - origin_x
        } else {
            0.0
        };
        let idx = self
            .stops
            .partition_point(|s| s.position <= rel + TAB_STOP_EPSILON);
        if idx < self.stops.len() {
            return self.stops[idx];
        }
        let step = self.effective_step(fallback_space_advance, default_tab_spaces);
        let base_rel = if rel < 0.0 { 0.0 } else { rel };
        let next_multiple = ((base_rel + TAB_STOP_EPSILON) / step).floor() + 1.0;
        let next_pos = clean_zero(next_multiple * step);
        TabStop::left(next_pos)
    }

    /// Returns the absolute X coordinate of the next tab stop.
    #[inline]
    pub fn next_stop_x(
        &self,
        current_pen_x: f32,
        origin_x: f32,
        fallback_space_advance: f32,
    ) -> f32 {
        let stop = self.next_stop(
            current_pen_x,
            origin_x,
            fallback_space_advance,
            DEFAULT_TAB_WIDTH_SPACES,
        );
        origin_x + stop.position
    }

    /// Returns the non-negative advance distance from `current_pen_x` to the
    /// next tab stop.
    #[inline]
    pub fn advance_for_tab(
        &self,
        current_pen_x: f32,
        origin_x: f32,
        fallback_space_advance: f32,
    ) -> f32 {
        let stop = self.next_stop(
            current_pen_x,
            origin_x,
            fallback_space_advance,
            DEFAULT_TAB_WIDTH_SPACES,
        );
        let adv = (origin_x + stop.position) - current_pen_x;
        if adv.is_finite() && adv > 0.0 {
            adv
        } else {
            0.0
        }
    }

    /// Returns the absolute X coordinate of the previous tab stop strictly
    /// before `current_pen_x`, clamped to `origin_x`.
    pub fn previous_stop_x(
        &self,
        current_pen_x: f32,
        origin_x: f32,
        fallback_space_advance: f32,
    ) -> f32 {
        let rel = current_pen_x - origin_x;
        if !rel.is_finite() || rel <= TAB_STOP_EPSILON {
            return origin_x;
        }
        let idx = self
            .stops
            .partition_point(|s| s.position < rel - TAB_STOP_EPSILON);
        if idx > 0 {
            return origin_x + self.stops[idx - 1].position;
        }
        let step = self.effective_step(fallback_space_advance, DEFAULT_TAB_WIDTH_SPACES);
        let prev_multiple = ((rel - TAB_STOP_EPSILON) / step).floor();
        if prev_multiple <= 0.0 {
            origin_x
        } else {
            origin_x + prev_multiple * step
        }
    }

    /// Computes the horizontal pen start position for a text segment of width
    /// `segment_width` anchored to `stop`.
    ///
    /// Never moves backwards past `current_pen_x`.
    pub fn compute_aligned_pen_x(
        stop: TabStop,
        segment_width: f32,
        current_pen_x: f32,
        origin_x: f32,
    ) -> f32 {
        let anchor = origin_x + stop.position;
        let width = if segment_width.is_finite() && segment_width > 0.0 {
            segment_width
        } else {
            0.0
        };
        let desired = match stop.alignment {
            TabAlignment::Left => anchor,
            TabAlignment::Center => anchor - width * 0.5,
            TabAlignment::Right => anchor - width,
        };
        desired.max(current_pen_x)
    }
}

// ---------------------------------------------------------------------------
// SnapMode & TextMetricsOptions
// ---------------------------------------------------------------------------

/// Horizontal pen snapping policy applied per glyph during shaping.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SnapMode {
    /// Preserve exact floating-point subpixel positions.
    #[default]
    None,
    /// Round to the nearest physical pixel.
    Round,
    /// Floor toward `-inf` in physical pixels.
    Floor,
    /// Ceil toward `+inf` in physical pixels.
    Ceil,
    /// Snap to the nearest half physical pixel (`0.5 px`).
    HalfPixel,
    /// Snap to the nearest quarter physical pixel (`0.25 px`).
    QuarterPixel,
}

/// Snaps a logical horizontal pen position according to `mode` and HiDPI
/// `pixel_scale`.
///
/// Non-finite `pen_x` values are returned unchanged. Non-finite or non-positive
/// `pixel_scale` values fall back to `1.0`. Signed `-0.0` is normalized to
/// `0.0`.
#[inline]
pub fn snap_pen_x(pen_x: f32, mode: SnapMode, pixel_scale: f32) -> f32 {
    if !pen_x.is_finite() {
        return pen_x;
    }
    let scale = if pixel_scale.is_finite() && pixel_scale > 0.0 {
        pixel_scale
    } else {
        1.0
    };
    let snapped = match mode {
        SnapMode::None => pen_x,
        SnapMode::Round => (pen_x * scale).round() / scale,
        SnapMode::Floor => (pen_x * scale).floor() / scale,
        SnapMode::Ceil => (pen_x * scale).ceil() / scale,
        SnapMode::HalfPixel => {
            let s = scale * 2.0;
            (pen_x * s).round() / s
        }
        SnapMode::QuarterPixel => {
            let s = scale * 4.0;
            (pen_x * s).round() / s
        }
    };
    clean_zero(snapped)
}

/// Options controlling text shaping, metrics, kerning, ligatures, tab stops,
/// snapping, and truncation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TextMetricsOptions<'a> {
    /// Target font size in logical pixels (`<= 0.0` uses the primary font's
    /// native `font_size`).
    pub font_size: f32,
    /// Additional tracking inserted between adjacent glyphs/clusters (px).
    pub letter_spacing: f32,
    /// Extra horizontal space added to each word space character (px).
    pub word_spacing: f32,
    /// Multiplier applied to the primary font's line height (default `1.0`).
    pub line_height_scale: f32,
    /// Enable binary-searched pair kerning when a [`KerningTable`] is supplied.
    pub kerning_enabled: bool,
    /// Strength multiplier applied to kerning adjustments (default `1.0`).
    pub kerning_scale: f32,
    /// Categories of ligatures permitted during shaping.
    pub ligatures: LigatureFlags,
    /// If `true` (default), ligature substitutions fire only when the font
    /// chain contains the replacement glyph.
    pub require_ligature_glyph: bool,
    /// Horizontal pen snapping policy.
    pub snap_mode: SnapMode,
    /// Physical pixels per logical pixel (HiDPI scale factor for snapping).
    pub pixel_scale: f32,
    /// Optional explicit tab-stop table.
    pub tab_stops: Option<&'a TabStopList>,
    /// Automatic tab stop spacing in multiples of space advance when no
    /// explicit stop or interval applies.
    pub default_tab_spaces: f32,
    /// Replacement codepoint used when a glyph is absent from every font in
    /// the chain (default `U+FFFD`).
    pub fallback_char: char,
    /// Stop shaping at Dear ImGui `##` / `###` ID suffixes when `true`.
    pub strip_hidden_suffix: bool,
    /// Ignore `\r` characters in CRLF line endings when `true`.
    pub strip_cr: bool,
    /// Fall back to ASCII `' '` metrics when `\u{00A0}` (Polish NBSP) is
    /// missing from all fonts in the chain.
    pub preserve_nbsp_width: bool,
    /// Emit zero-width formatting/control glyphs into the output slice.
    pub emit_zero_width_controls: bool,
    /// Optional maximum logical line width; stops shaping before exceeding it.
    pub max_width: Option<f32>,
}

impl<'a> Default for TextMetricsOptions<'a> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> TextMetricsOptions<'a> {
    /// Returns default options matching unmodified `FontAtlas` metrics.
    #[inline]
    pub const fn new() -> Self {
        Self {
            font_size: 0.0,
            letter_spacing: 0.0,
            word_spacing: 0.0,
            line_height_scale: 1.0,
            kerning_enabled: true,
            kerning_scale: 1.0,
            ligatures: LigatureFlags::NONE,
            require_ligature_glyph: true,
            snap_mode: SnapMode::None,
            pixel_scale: 1.0,
            tab_stops: None,
            default_tab_spaces: DEFAULT_TAB_WIDTH_SPACES,
            fallback_char: DEFAULT_REPLACEMENT_CHAR,
            strip_hidden_suffix: false,
            strip_cr: true,
            preserve_nbsp_width: true,
            emit_zero_width_controls: false,
            max_width: None,
        }
    }

    #[inline]
    pub const fn with_font_size(mut self, font_size: f32) -> Self {
        self.font_size = font_size;
        self
    }

    #[inline]
    pub const fn with_letter_spacing(mut self, letter_spacing: f32) -> Self {
        self.letter_spacing = letter_spacing;
        self
    }

    #[inline]
    pub const fn with_word_spacing(mut self, word_spacing: f32) -> Self {
        self.word_spacing = word_spacing;
        self
    }

    #[inline]
    pub const fn with_line_height_scale(mut self, scale: f32) -> Self {
        self.line_height_scale = scale;
        self
    }

    #[inline]
    pub const fn with_kerning(mut self, enabled: bool) -> Self {
        self.kerning_enabled = enabled;
        self
    }

    #[inline]
    pub const fn with_kerning_scale(mut self, scale: f32) -> Self {
        self.kerning_scale = scale;
        self
    }

    #[inline]
    pub const fn with_ligatures(mut self, flags: LigatureFlags) -> Self {
        self.ligatures = flags;
        self
    }

    #[inline]
    pub const fn with_standard_ligatures(mut self) -> Self {
        self.ligatures = LigatureFlags::STANDARD;
        self
    }

    #[inline]
    pub const fn with_programming_ligatures(mut self) -> Self {
        self.ligatures = LigatureFlags::PROGRAMMING;
        self
    }

    #[inline]
    pub const fn with_all_ligatures(mut self) -> Self {
        self.ligatures = LigatureFlags::STANDARD_AND_PROGRAMMING;
        self
    }

    #[inline]
    pub const fn with_require_ligature_glyph(mut self, required: bool) -> Self {
        self.require_ligature_glyph = required;
        self
    }

    #[inline]
    pub const fn with_snap_mode(mut self, mode: SnapMode) -> Self {
        self.snap_mode = mode;
        self
    }

    #[inline]
    pub const fn with_pixel_scale(mut self, pixel_scale: f32) -> Self {
        self.pixel_scale = pixel_scale;
        self
    }

    #[inline]
    pub const fn with_tab_stops(mut self, tab_stops: &'a TabStopList) -> Self {
        self.tab_stops = Some(tab_stops);
        self
    }

    #[inline]
    pub const fn with_default_tab_spaces(mut self, spaces: f32) -> Self {
        self.default_tab_spaces = spaces;
        self
    }

    #[inline]
    pub const fn with_fallback_char(mut self, ch: char) -> Self {
        self.fallback_char = ch;
        self
    }

    #[inline]
    pub const fn with_strip_hidden_suffix(mut self, strip: bool) -> Self {
        self.strip_hidden_suffix = strip;
        self
    }

    #[inline]
    pub const fn with_strip_cr(mut self, strip: bool) -> Self {
        self.strip_cr = strip;
        self
    }

    #[inline]
    pub const fn with_preserve_nbsp_width(mut self, preserve: bool) -> Self {
        self.preserve_nbsp_width = preserve;
        self
    }

    #[inline]
    pub const fn with_emit_zero_width_controls(mut self, emit: bool) -> Self {
        self.emit_zero_width_controls = emit;
        self
    }

    #[inline]
    pub const fn with_max_width(mut self, max_width: f32) -> Self {
        self.max_width = Some(max_width);
        self
    }

    /// Computes the effective target pixel size for a primary font.
    #[inline]
    pub fn effective_font_size(&self, primary_font_size: f32) -> f32 {
        if self.font_size.is_finite() && self.font_size > 0.0 {
            self.font_size
        } else if primary_font_size.is_finite() && primary_font_size > 0.0 {
            primary_font_size
        } else {
            13.0
        }
    }

    /// Computes the scale ratio mapping primary font pixels to target pixels.
    #[inline]
    pub fn effective_scale(&self, primary_font_size: f32) -> f32 {
        compute_scale(primary_font_size, self.font_size)
    }

    /// Computes the scaled line height for `primary`.
    #[inline]
    pub fn effective_line_height(&self, primary: &FontAtlas) -> f32 {
        let base = self.effective_font_size(primary.font_size);
        let mult = if self.line_height_scale.is_finite() && self.line_height_scale > 0.0 {
            self.line_height_scale
        } else {
            1.0
        };
        base * mult
    }

    /// Computes the scaled advance of a single space character in `primary`.
    #[inline]
    pub fn scaled_space_advance(&self, primary: &FontAtlas) -> f32 {
        raw_space_advance(primary) * self.effective_scale(primary.font_size)
    }
}

// ---------------------------------------------------------------------------
// GlyphFallbackChain & ResolvedGlyph
// ---------------------------------------------------------------------------

/// Identifies which font in a [`GlyphFallbackChain`] satisfied a lookup.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GlyphLookupSource {
    /// Satisfied by the primary font atlas.
    #[default]
    Primary,
    /// Satisfied by the fallback font at the given 0-based index.
    Fallback(usize),
    /// Absent from every font in the chain; fallback advance was synthesized.
    Missing,
}

/// Result of resolving a character through a [`GlyphFallbackChain`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedGlyph<'a> {
    /// Matched glyph metrics & UVs, or `None` when [`Self::source`] is `Missing`.
    pub glyph: Option<&'a FontGlyph>,
    /// Which font in the chain produced this glyph.
    pub source: GlyphLookupSource,
    /// Actual codepoint resolved (may differ for NBSP -> `' '` or `fallback_char`).
    pub resolved_char: char,
    /// Scale ratio bringing the owning font's pixel metrics to the target size.
    pub metrics_scale: f32,
    /// Downward Y offset aligning the owning font's baseline with the primary
    /// font's baseline (`0.0` for the primary font).
    pub y_offset: f32,
    /// Unscaled horizontal advance of the resolved glyph or fallback advance.
    pub raw_advance_x: f32,
    /// Texture handle of the owning font atlas.
    pub tex_id: u64,
}

impl<'a> ResolvedGlyph<'a> {
    /// Returns the horizontal advance scaled to the target font size.
    #[inline]
    pub fn scaled_advance(&self) -> f32 {
        clean_zero(self.raw_advance_x * self.metrics_scale)
    }

    /// Returns `true` if no font in the chain contained this glyph (or a
    /// replacement glyph).
    #[inline]
    pub const fn is_missing(&self) -> bool {
        matches!(self.source, GlyphLookupSource::Missing)
    }

    /// Returns `true` if the glyph came from a fallback font rather than the
    /// primary atlas.
    #[inline]
    pub const fn is_fallback(&self) -> bool {
        matches!(self.source, GlyphLookupSource::Fallback(_))
    }

    /// Returns `true` if the resolved glyph carries visible ink bounds.
    #[inline]
    pub fn has_ink(&self) -> bool {
        self.glyph.is_some_and(glyph_has_ink)
    }

    /// Computes the screen-space ink quad for this glyph placed at `(pen_x, line_top_y)`.
    #[inline]
    pub fn scaled_quad(&self, pen_x: f32, line_top_y: f32) -> Option<Rect> {
        let g = self.glyph?;
        if !glyph_has_ink(g) {
            return None;
        }
        let s = self.metrics_scale;
        let top = line_top_y + self.y_offset;
        Some(Rect::from_coords(
            pen_x + g.x0 * s,
            top + g.y0 * s,
            pen_x + g.x1 * s,
            top + g.y1 * s,
        ))
    }
}

/// Non-owning, zero-allocation font fallback chain.
///
/// Up to [`MAX_INLINE_FALLBACKS`] fallback fonts can be pushed inline via
/// [`GlyphFallbackChain::push`]. Larger chains can be borrowed directly with
/// [`GlyphFallbackChain::from_slice`] with no heap allocation.
#[derive(Copy, Clone, Debug)]
pub struct GlyphFallbackChain<'a> {
    primary: &'a FontAtlas,
    inline: [Option<&'a FontAtlas>; MAX_INLINE_FALLBACKS],
    inline_len: usize,
    extra: &'a [&'a FontAtlas],
}

impl<'a> GlyphFallbackChain<'a> {
    /// Creates a chain containing only the primary font atlas.
    #[inline]
    pub const fn new(primary: &'a FontAtlas) -> Self {
        Self {
            primary,
            inline: [None; MAX_INLINE_FALLBACKS],
            inline_len: 0,
            extra: &[],
        }
    }

    /// Creates a chain borrowing an arbitrarily long slice of fallback fonts.
    #[inline]
    pub const fn from_slice(primary: &'a FontAtlas, fallbacks: &'a [&'a FontAtlas]) -> Self {
        Self {
            primary,
            inline: [None; MAX_INLINE_FALLBACKS],
            inline_len: 0,
            extra: fallbacks,
        }
    }

    /// Appends a fallback font inline. Returns `false` if the inline capacity
    /// ([`MAX_INLINE_FALLBACKS`]) is already full.
    pub fn push(&mut self, fallback: &'a FontAtlas) -> bool {
        if self.inline_len >= MAX_INLINE_FALLBACKS {
            return false;
        }
        self.inline[self.inline_len] = Some(fallback);
        self.inline_len += 1;
        true
    }

    /// Fluent helper appending a fallback font inline if space remains.
    #[inline]
    pub fn with_fallback(mut self, fallback: &'a FontAtlas) -> Self {
        let _ = self.push(fallback);
        self
    }

    /// Returns the primary font atlas.
    #[inline]
    pub const fn primary(&self) -> &'a FontAtlas {
        self.primary
    }

    /// Returns the total number of fallback fonts (excluding the primary).
    #[inline]
    pub const fn fallback_count(&self) -> usize {
        self.inline_len + self.extra.len()
    }

    /// Returns the total number of fonts in the chain (primary + fallbacks).
    #[inline]
    pub const fn font_count(&self) -> usize {
        1 + self.fallback_count()
    }

    /// Returns the fallback font at `index`, if present.
    #[inline]
    pub fn fallback_at(&self, index: usize) -> Option<&'a FontAtlas> {
        if index < self.inline_len {
            self.inline[index]
        } else {
            self.extra.get(index - self.inline_len).copied()
        }
    }

    /// Returns the font atlas identified by `source`, or `None` for `Missing`.
    #[inline]
    pub fn font_for_source(&self, source: GlyphLookupSource) -> Option<&'a FontAtlas> {
        match source {
            GlyphLookupSource::Primary => Some(self.primary),
            GlyphLookupSource::Fallback(idx) => self.fallback_at(idx),
            GlyphLookupSource::Missing => None,
        }
    }

    /// Returns `true` if any font in the chain contains an exact glyph for `ch`.
    pub fn has_glyph(&self, ch: char) -> bool {
        if self.primary.glyph(ch).is_some() {
            return true;
        }
        let total = self.fallback_count();
        for idx in 0..total {
            if let Some(font) = self.fallback_at(idx) {
                if font.glyph(ch).is_some() {
                    return true;
                }
            }
        }
        false
    }

    /// Finds the exact font and glyph for `ch` without applying NBSP or
    /// replacement-character fallbacks.
    fn find_exact(&self, ch: char) -> Option<(&'a FontAtlas, &'a FontGlyph, GlyphLookupSource)> {
        if let Some(g) = self.primary.glyph(ch) {
            return Some((self.primary, g, GlyphLookupSource::Primary));
        }
        let total = self.fallback_count();
        for idx in 0..total {
            if let Some(font) = self.fallback_at(idx) {
                if let Some(g) = font.glyph(ch) {
                    return Some((font, g, GlyphLookupSource::Fallback(idx)));
                }
            }
        }
        None
    }

    /// Resolves `ch` using the chain at `target_font_size` with optional NBSP
    /// width preservation and replacement-character lookup.
    pub fn resolve_ex(
        &self,
        ch: char,
        target_font_size: f32,
        preserve_nbsp_width: bool,
        fallback_char: char,
    ) -> ResolvedGlyph<'a> {
        let eff_size = if target_font_size.is_finite() && target_font_size > 0.0 {
            target_font_size
        } else if self.primary.font_size.is_finite() && self.primary.font_size > 0.0 {
            self.primary.font_size
        } else {
            13.0
        };
        let primary_scale = compute_scale(self.primary.font_size, eff_size);
        let primary_ascent_scaled = self.primary.ascent * primary_scale;

        let build = |font: &'a FontAtlas,
                     glyph: &'a FontGlyph,
                     source: GlyphLookupSource,
                     resolved_char: char| {
            let scale = compute_scale(font.font_size, eff_size);
            let y_offset = match source {
                GlyphLookupSource::Primary => 0.0,
                GlyphLookupSource::Fallback(_) => {
                    clean_zero(primary_ascent_scaled - font.ascent * scale)
                }
                GlyphLookupSource::Missing => 0.0,
            };
            ResolvedGlyph {
                glyph: Some(glyph),
                source,
                resolved_char,
                metrics_scale: scale,
                y_offset,
                raw_advance_x: glyph.advance_x,
                tex_id: font.tex_id,
            }
        };

        // 1. Exact lookup across primary then fallbacks.
        if let Some((font, glyph, source)) = self.find_exact(ch) {
            return build(font, glyph, source, ch);
        }

        // 2. Preserve Polish NBSP width by borrowing ASCII space.
        if preserve_nbsp_width && ch == NBSP_CHAR {
            if let Some((font, glyph, source)) = self.find_exact(' ') {
                return build(font, glyph, source, ' ');
            }
            return ResolvedGlyph {
                glyph: None,
                source: GlyphLookupSource::Missing,
                resolved_char: ' ',
                metrics_scale: primary_scale,
                y_offset: 0.0,
                raw_advance_x: raw_space_advance(self.primary),
                tex_id: self.primary.tex_id,
            };
        }

        // 3. Explicit replacement glyph across primary then fallbacks.
        if fallback_char != '\0' && fallback_char != ch {
            if let Some((font, glyph, source)) = self.find_exact(fallback_char) {
                return build(font, glyph, source, fallback_char);
            }
        }

        // 4. Completely missing: synthesize advance from primary font.
        let missing_adv =
            if self.primary.fallback_advance_x.is_finite() && self.primary.fallback_advance_x > 0.0
            {
                self.primary.fallback_advance_x
            } else {
                raw_space_advance(self.primary)
            };
        ResolvedGlyph {
            glyph: None,
            source: GlyphLookupSource::Missing,
            resolved_char: ch,
            metrics_scale: primary_scale,
            y_offset: 0.0,
            raw_advance_x: missing_adv,
            tex_id: self.primary.tex_id,
        }
    }

    /// Resolves `ch` at the primary font's native size with default options.
    #[inline]
    pub fn resolve(&self, ch: char) -> ResolvedGlyph<'a> {
        self.resolve_ex(ch, self.primary.font_size, true, DEFAULT_REPLACEMENT_CHAR)
    }

    /// Resolves `ch` using the sizing and fallback fields of `options`.
    #[inline]
    pub fn resolve_with_options(&self, ch: char, options: &TextMetricsOptions<'_>) -> ResolvedGlyph<'a> {
        let target = options.effective_font_size(self.primary.font_size);
        self.resolve_ex(
            ch,
            target,
            options.preserve_nbsp_width,
            options.fallback_char,
        )
    }
}

// ---------------------------------------------------------------------------
// ShapedGlyph, ShapedGlyphFlags & ShapeLineResult
// ---------------------------------------------------------------------------

define_flags! {
    /// Per-glyph metadata flags emitted by [`shape_line_zero_alloc`].
    pub struct ShapedGlyphFlags(u32) {
        /// Standard single-codepoint glyph from the primary font.
        const NONE = 0;
        /// Produced by substituting a multi-character ligature rule.
        const LIGATURE = 1 << 0;
        /// Represents a tab stop expansion.
        const TAB = 1 << 1;
        /// Represents a breakable or non-breaking horizontal space.
        const SPACE = 1 << 2;
        /// Originated from a non-breaking space (`U+00A0`).
        const NBSP = 1 << 3;
        /// Resolved from a fallback font atlas rather than the primary font.
        const FALLBACK_FONT = 1 << 4;
        /// Absent from every font in the fallback chain.
        const MISSING_GLYPH = 1 << 5;
        /// Zero-width formatting or control character.
        const ZERO_WIDTH = 1 << 6;
        /// Unicode combining mark attached to the preceding base glyph.
        const COMBINING_MARK = 1 << 7;
        /// A non-zero kerning offset was applied immediately before this glyph.
        const KERNED = 1 << 8;
        /// Quad has non-empty visible ink (`x1 > x0 && y1 > y0`).
        const HAS_INK = 1 << 9;
    }
}

/// A single positioned glyph produced by [`shape_line_zero_alloc`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ShapedGlyph {
    /// Resolved glyph codepoint (e.g. `U+FB01` for an `"fi"` ligature).
    pub codepoint: char,
    /// Font source within the [`GlyphFallbackChain`].
    pub source: GlyphLookupSource,
    /// Atlas texture handle owning this glyph's UVs.
    pub tex_id: u64,
    /// Byte span `(start, end)` inside the input `&str`.
    pub byte_range: (usize, usize),
    /// Snapped horizontal pen start position of this glyph.
    pub pen_x: f32,
    /// Aligned baseline Y coordinate for this glyph.
    pub baseline_y: f32,
    /// Horizontal advance added after this glyph (incl. tracking/word/tab spacing).
    pub advance_x: f32,
    /// Kerning offset applied *before* this glyph relative to the previous glyph.
    pub kern_x: f32,
    /// Tight screen-space ink quad (`Rect::ZERO` when [`Self::has_ink`] is `false`).
    pub quad: Rect,
    /// Top-left texture coordinate.
    pub uv_min: Vec2,
    /// Bottom-right texture coordinate.
    pub uv_max: Vec2,
    /// Scale factor applied to the owning font's native pixel metrics.
    pub metrics_scale: f32,
    /// Metadata flags describing how this glyph was shaped.
    pub flags: ShapedGlyphFlags,
}

impl ShapedGlyph {
    /// Returns `true` if this glyph has a non-empty ink quad.
    #[inline]
    pub const fn has_ink(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::HAS_INK)
    }

    /// Returns `true` if this glyph came from a ligature substitution.
    #[inline]
    pub const fn is_ligature(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::LIGATURE)
    }

    /// Returns `true` if this glyph was satisfied by a fallback font.
    #[inline]
    pub const fn is_fallback(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::FALLBACK_FONT)
    }

    /// Returns `true` if no font contained this glyph.
    #[inline]
    pub const fn is_missing(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::MISSING_GLYPH)
    }

    /// Returns `true` if this glyph represents a tab expansion.
    #[inline]
    pub const fn is_tab(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::TAB)
    }

    /// Returns `true` if this glyph is a non-breaking space (`U+00A0`).
    #[inline]
    pub const fn is_nbsp(&self) -> bool {
        self.flags.contains(ShapedGlyphFlags::NBSP)
    }

    /// Returns the number of UTF-8 bytes covered in the source string.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_range.1.saturating_sub(self.byte_range.0)
    }

    /// Returns the right edge of this glyph's logical advance cell.
    #[inline]
    pub fn cell_max_x(&self) -> f32 {
        self.pen_x + self.advance_x
    }
}

/// Summary metrics and diagnostics returned by [`shape_line_zero_alloc`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ShapeLineResult {
    /// Number of [`ShapedGlyph`] entries written into `out`.
    pub glyph_count: usize,
    /// Number of additional glyphs that did not fit into `out`.
    pub overflow_count: usize,
    /// Number of UTF-8 bytes consumed from the input slice (excludes any
    /// trailing hidden `##` suffix only when stopped at it).
    pub bytes_consumed: usize,
    /// Total logical advance width (`final_pen_x - origin.x`).
    pub advance_width: f32,
    /// Final horizontal pen position after the last shaped glyph.
    pub final_pen_x: f32,
    /// Primary font's scaled ascent (typically positive).
    pub ascent: f32,
    /// Primary font's scaled descent (typically negative).
    pub descent: f32,
    /// Effective scaled line height.
    pub line_height: f32,
    /// Tight union of visible ink quads across all shaped glyphs (including
    /// overflow glyphs so measurement remains accurate with empty `out`).
    pub visual_bounds: Rect,
    /// `true` if at least one shaped glyph had visible ink.
    pub has_ink: bool,
    /// `true` if shaping truncated due to either `out` capacity or `max_width`.
    pub truncated: bool,
    /// `true` if `out` was too small to hold all shaped glyphs.
    pub truncated_by_buffer: bool,
    /// `true` if shaping stopped because the next glyph exceeded `max_width`.
    pub truncated_by_width: bool,
    /// Number of ligature substitutions performed.
    pub ligature_count: usize,
    /// Number of glyph pairs that received a non-zero kerning adjustment.
    pub kerning_pair_count: usize,
    /// Number of glyphs served by a fallback font.
    pub fallback_glyph_count: usize,
    /// Number of glyphs missing from every font in the chain.
    pub missing_glyph_count: usize,
    /// Number of tab characters expanded.
    pub tab_count: usize,
}

impl ShapeLineResult {
    /// Total number of glyphs produced (written + overflowed).
    #[inline]
    pub const fn total_glyph_count(&self) -> usize {
        self.glyph_count + self.overflow_count
    }

    /// Returns the tight visual bounds if any glyph had visible ink.
    #[inline]
    pub const fn visual_bounds_opt(&self) -> Option<Rect> {
        if self.has_ink {
            Some(self.visual_bounds)
        } else {
            None
        }
    }
}

/// Extends an accumulator bounding box with `quad`.
#[inline]
fn union_bounds(bounds: &mut Rect, has_ink: &mut bool, quad: Rect) {
    if !*has_ink {
        *bounds = quad;
        *has_ink = true;
    } else {
        bounds.min.x = bounds.min.x.min(quad.min.x);
        bounds.min.y = bounds.min.y.min(quad.min.y);
        bounds.max.x = bounds.max.x.max(quad.max.x);
        bounds.max.y = bounds.max.y.max(quad.max.y);
    }
}

// ---------------------------------------------------------------------------
// Core shaping entry points
// ---------------------------------------------------------------------------

/// Shapes a single line of UTF-8 text into a caller-owned slice with **zero
/// heap allocations**.
///
/// Shaping stops at the first `'\n'` (or at `##` / `###` when
/// `options.strip_hidden_suffix` is enabled). Carriage returns `'\r'` are
/// skipped when `options.strip_cr` is `true`.
///
/// If `out` is too small for all shaped glyphs, remaining glyphs are still
/// measured so [`ShapeLineResult::advance_width`], [`ShapeLineResult::visual_bounds`],
/// and [`ShapeLineResult::overflow_count`] remain exact for two-pass sizing.
/// Passing an empty slice `&mut []` is equivalent to [`measure_line_zero_alloc`].
pub fn shape_line_zero_alloc<'a>(
    text: &str,
    origin: Vec2,
    chain: &GlyphFallbackChain<'a>,
    kerning: Option<&KerningTable>,
    ligatures: Option<&LigatureTable>,
    options: &TextMetricsOptions<'_>,
    out: &mut [ShapedGlyph],
) -> ShapeLineResult {
    let primary = chain.primary();
    let target_size = options.effective_font_size(primary.font_size);
    let primary_scale = compute_scale(primary.font_size, target_size);
    let ascent = clean_zero(primary.ascent * primary_scale);
    let descent = clean_zero(primary.descent * primary_scale);
    let line_height = options.effective_line_height(primary);
    let baseline_y = origin.y + ascent;
    let letter_spacing = if options.letter_spacing.is_finite() {
        options.letter_spacing
    } else {
        0.0
    };
    let word_spacing = if options.word_spacing.is_finite() {
        options.word_spacing
    } else {
        0.0
    };
    let kerning_scale = if options.kerning_enabled && options.kerning_scale.is_finite() {
        primary_scale * options.kerning_scale
    } else {
        0.0
    };
    let scaled_space_adv = raw_space_advance(primary) * primary_scale;

    let line_slice = if options.strip_hidden_suffix {
        find_rendered_text_end(text)
    } else {
        text
    };
    let max_width = options.max_width.filter(|w| w.is_finite());

    let mut result = ShapeLineResult {
        ascent,
        descent,
        line_height,
        final_pen_x: origin.x,
        ..ShapeLineResult::default()
    };

    let mut pen_x = origin.x;
    let mut prev_char: Option<char> = None;
    let mut has_emitted_cluster = false;
    let mut cursor = 0_usize;

    while cursor < line_slice.len() {
        let tail = &line_slice[cursor..];
        let Some(first_ch) = tail.chars().next() else {
            break;
        };

        // Line terminator ends single-line shaping without consuming `\n`.
        if first_ch == '\n' {
            break;
        }

        // Skip carriage return in CRLF lines.
        if first_ch == '\r' && options.strip_cr {
            cursor += 1;
            continue;
        }

        // Tab expansion against TabStopList or automatic space multiples.
        if first_ch == '\t' {
            let tab_adv = match options.tab_stops {
                Some(stops) => {
                    let stop = stops.next_stop(
                        pen_x,
                        origin.x,
                        scaled_space_adv,
                        options.default_tab_spaces,
                    );
                    ((origin.x + stop.position) - pen_x).max(0.0)
                }
                None => {
                    let spaces = if options.default_tab_spaces.is_finite()
                        && options.default_tab_spaces > 0.0
                    {
                        options.default_tab_spaces
                    } else {
                        DEFAULT_TAB_WIDTH_SPACES
                    };
                    let step = (scaled_space_adv * spaces).max(1.0);
                    let rel = (pen_x - origin.x).max(0.0);
                    let next_multiple = ((rel + TAB_STOP_EPSILON) / step).floor() + 1.0;
                    ((origin.x + next_multiple * step) - pen_x).max(0.0)
                }
            };

            if let Some(limit) = max_width {
                if has_emitted_cluster && (pen_x + tab_adv - origin.x) > limit + TAB_STOP_EPSILON
                {
                    result.truncated = true;
                    result.truncated_by_width = true;
                    break;
                }
            }

            let snapped_x = snap_pen_x(pen_x, options.snap_mode, options.pixel_scale);
            let glyph = ShapedGlyph {
                codepoint: '\t',
                source: GlyphLookupSource::Primary,
                tex_id: primary.tex_id,
                byte_range: (cursor, cursor + 1),
                pen_x: snapped_x,
                baseline_y,
                advance_x: tab_adv,
                kern_x: 0.0,
                quad: Rect::ZERO,
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ZERO,
                metrics_scale: primary_scale,
                flags: ShapedGlyphFlags::TAB,
            };
            push_glyph(&mut result, out, glyph);
            result.tab_count += 1;

            pen_x += tab_adv;
            cursor += 1;
            prev_char = None; // Tab breaks kerning pairs.
            has_emitted_cluster = true;
            continue;
        }

        // Zero-width formatting/control characters.
        if is_zero_width_format(first_ch) {
            let byte_len = first_ch.len_utf8();
            if options.emit_zero_width_controls {
                let snapped_x = snap_pen_x(pen_x, options.snap_mode, options.pixel_scale);
                let glyph = ShapedGlyph {
                    codepoint: first_ch,
                    source: GlyphLookupSource::Primary,
                    tex_id: primary.tex_id,
                    byte_range: (cursor, cursor + byte_len),
                    pen_x: snapped_x,
                    baseline_y,
                    advance_x: 0.0,
                    kern_x: 0.0,
                    quad: Rect::ZERO,
                    uv_min: Vec2::ZERO,
                    uv_max: Vec2::ZERO,
                    metrics_scale: primary_scale,
                    flags: ShapedGlyphFlags::ZERO_WIDTH,
                };
                push_glyph(&mut result, out, glyph);
            }
            cursor += byte_len;
            continue;
        }

        // Try longest-match ligature substitution before single-char resolution.
        let lig_match = if let Some(table) = ligatures {
            if !options.ligatures.is_empty() {
                if options.require_ligature_glyph {
                    table.match_prefix_filtered(tail, options.ligatures, |r| chain.has_glyph(r))
                } else {
                    table.match_prefix(tail, options.ligatures)
                }
            } else {
                None
            }
        } else {
            None
        };

        let (orig_ch, byte_len, is_ligature, lig_adv_scale) = match lig_match {
            Some(m) => (m.replacement, m.byte_len, true, m.advance_scale),
            None => (first_ch, first_ch.len_utf8(), false, 1.0),
        };

        let is_combining = !is_ligature && is_combining_mark(orig_ch);
        let resolved = chain.resolve_with_options(orig_ch, options);

        // Kerning adjustment relative to the previous base glyph/ligature.
        let kern_x = if is_combining {
            0.0
        } else if let (Some(prev), Some(table)) = (prev_char, kerning) {
            if kerning_scale != 0.0 {
                table.get_scaled(prev, resolved.resolved_char, kerning_scale)
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Compute horizontal advance for this cluster.
        let mut advance_x = if is_combining {
            0.0
        } else {
            resolved.scaled_advance() * lig_adv_scale
        };
        if !is_combining && is_word_space(orig_ch) {
            advance_x += word_spacing;
        }
        // Apply tracking after the previous character only when another base
        // character follows, avoiding trailing ghost tracking on line end?
        // Actually apply tracking *before* this glyph (matching CSS/ImGui
        // inter-character spacing) so advance_width has no trailing gap!
        let tracking_before = if has_emitted_cluster && !is_combining {
            letter_spacing
        } else {
            0.0
        };

        let glyph_pen_raw = pen_x + tracking_before + kern_x;

        if let Some(limit) = max_width {
            let projected_end = glyph_pen_raw + advance_x;
            if (projected_end - origin.x) > limit + TAB_STOP_EPSILON {
                result.truncated = true;
                result.truncated_by_width = true;
                break;
            }
        }

        let snapped_x = snap_pen_x(glyph_pen_raw, options.snap_mode, options.pixel_scale);
        let mut flags = ShapedGlyphFlags::NONE;
        if is_ligature {
            flags |= ShapedGlyphFlags::LIGATURE;
            result.ligature_count += 1;
        }
        if is_combining {
            flags |= ShapedGlyphFlags::COMBINING_MARK;
        }
        if is_word_space(orig_ch) {
            flags |= ShapedGlyphFlags::SPACE;
        }
        if orig_ch == NBSP_CHAR {
            flags |= ShapedGlyphFlags::NBSP;
        }
        if resolved.is_fallback() {
            flags |= ShapedGlyphFlags::FALLBACK_FONT;
            result.fallback_glyph_count += 1;
        }
        if resolved.is_missing() {
            flags |= ShapedGlyphFlags::MISSING_GLYPH;
            result.missing_glyph_count += 1;
        }
        if kern_x != 0.0 {
            flags |= ShapedGlyphFlags::KERNED;
            result.kerning_pair_count += 1;
        }

        let (quad, uv_min, uv_max) = match resolved.glyph {
            Some(g) if glyph_has_ink(g) && (!is_combining || resolved.resolved_char == orig_ch) => {
                flags |= ShapedGlyphFlags::HAS_INK;
                let top = origin.y + resolved.y_offset;
                let s = resolved.metrics_scale;
                let q = Rect::from_coords(
                    snapped_x + g.x0 * s,
                    top + g.y0 * s,
                    snapped_x + g.x1 * s,
                    top + g.y1 * s,
                );
                union_bounds(&mut result.visual_bounds, &mut result.has_ink, q);
                (q, Vec2::new(g.u0, g.v0), Vec2::new(g.u1, g.v1))
            }
            _ => (Rect::ZERO, Vec2::ZERO, Vec2::ZERO),
        };

        let glyph = ShapedGlyph {
            codepoint: resolved.resolved_char,
            source: resolved.source,
            tex_id: resolved.tex_id,
            byte_range: (cursor, cursor + byte_len),
            pen_x: snapped_x,
            baseline_y: baseline_y + resolved.y_offset,
            advance_x,
            kern_x,
            quad,
            uv_min,
            uv_max,
            metrics_scale: resolved.metrics_scale,
            flags,
        };
        push_glyph(&mut result, out, glyph);

        if !is_combining {
            pen_x = glyph_pen_raw + advance_x;
            prev_char = Some(resolved.resolved_char);
            has_emitted_cluster = true;
        }
        cursor += byte_len;
    }

    result.bytes_consumed = cursor;
    result.final_pen_x = clean_zero(pen_x);
    result.advance_width = clean_zero(pen_x - origin.x);
    result
}

/// Writes `glyph` into `out` if space remains, or records an overflow entry.
#[inline]
fn push_glyph(result: &mut ShapeLineResult, out: &mut [ShapedGlyph], glyph: ShapedGlyph) {
    if result.glyph_count < out.len() {
        out[result.glyph_count] = glyph;
        result.glyph_count += 1;
    } else {
        result.overflow_count += 1;
        result.truncated = true;
        result.truncated_by_buffer = true;
    }
}

/// Measures a single line without storing emitted [`ShapedGlyph`] records.
///
/// Useful for two-pass sizing (`let count = measure_line_zero_alloc(...).total_glyph_count();`)
/// or pure layout measurement with zero heap allocations.
#[inline]
pub fn measure_line_zero_alloc<'a>(
    text: &str,
    origin: Vec2,
    chain: &GlyphFallbackChain<'a>,
    kerning: Option<&KerningTable>,
    ligatures: Option<&LigatureTable>,
    options: &TextMetricsOptions<'_>,
) -> ShapeLineResult {
    let mut result = shape_line_zero_alloc(text, origin, chain, kerning, ligatures, options, &mut []);
    // Measuring without a buffer is not a caller-facing truncation error unless
    // width clamping also triggered.
    result.truncated_by_buffer = false;
    result.truncated = result.truncated_by_width;
    result
}

// ---------------------------------------------------------------------------
// Visual bounds, overhang & caret hit-testing helpers
// ---------------------------------------------------------------------------

/// Computes the tight union of visible ink quads across `glyphs`.
///
/// Returns `None` if `glyphs` is empty or contains only whitespace, tabs,
/// zero-width controls, or missing glyphs without ink.
pub fn calc_visual_bounds(glyphs: &[ShapedGlyph]) -> Option<Rect> {
    let mut bounds = Rect::ZERO;
    let mut has_ink = false;
    for glyph in glyphs {
        if glyph.has_ink() {
            union_bounds(&mut bounds, &mut has_ink, glyph.quad);
        }
    }
    if has_ink { Some(bounds) } else { None }
}

/// Returns [`calc_visual_bounds`] or [`Rect::ZERO`] when no glyph has ink.
#[inline]
pub fn calc_visual_bounds_or_empty(glyphs: &[ShapedGlyph]) -> Rect {
    calc_visual_bounds(glyphs).unwrap_or(Rect::ZERO)
}

/// Computes `(left_overhang, right_overhang)` in pixels describing how far
/// glyph ink extends outside `[origin_x, origin_x + advance_width]`.
///
/// Both returned values are guaranteed `>= 0.0`. Essential for padding clip
/// rectangles around overhanging italic glyphs, serifs, `V`/`W`/`Ą`/`Ł`, etc.
pub fn calc_ink_overhang(glyphs: &[ShapedGlyph], origin_x: f32, advance_width: f32) -> (f32, f32) {
    let Some(bounds) = calc_visual_bounds(glyphs) else {
        return (0.0, 0.0);
    };
    let left = (origin_x - bounds.min.x).max(0.0);
    let right = (bounds.max.x - (origin_x + advance_width)).max(0.0);
    (clean_zero(left), clean_zero(right))
}

/// Finds the UTF-8 byte offset in the source line closest to horizontal
/// coordinate `x`.
///
/// Uses the midpoint of each glyph's advance cell `[pen_x, pen_x + advance_x]`
/// to decide whether a click lands before or after that cluster. Combining
/// marks are skipped so caret indices always fall on cluster boundaries.
pub fn hit_test_x(glyphs: &[ShapedGlyph], x: f32) -> usize {
    let mut last_end = 0_usize;
    for glyph in glyphs {
        if glyph.flags.contains(ShapedGlyphFlags::COMBINING_MARK)
            || glyph.flags.contains(ShapedGlyphFlags::ZERO_WIDTH)
        {
            last_end = glyph.byte_range.1;
            continue;
        }
        let mid = glyph.pen_x + glyph.advance_x * 0.5;
        if x < mid {
            return glyph.byte_range.0;
        }
        last_end = glyph.byte_range.1;
    }
    last_end
}

/// Returns the horizontal caret coordinate corresponding to `byte_offset` in a
/// previously shaped line.
///
/// If `byte_offset` falls inside a multi-byte ligature cluster, returns the
/// left edge of that cluster (or right edge when at the end of the cluster).
pub fn caret_x_for_byte_offset(glyphs: &[ShapedGlyph], origin_x: f32, byte_offset: usize) -> f32 {
    let mut last_x = origin_x;
    for glyph in glyphs {
        if glyph.flags.contains(ShapedGlyphFlags::COMBINING_MARK)
            || glyph.flags.contains(ShapedGlyphFlags::ZERO_WIDTH)
        {
            continue;
        }
        if byte_offset <= glyph.byte_range.0 {
            return glyph.pen_x;
        }
        if byte_offset < glyph.byte_range.1 {
            return glyph.pen_x;
        }
        last_x = glyph.pen_x + glyph.advance_x;
    }
    last_x
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper creating a deterministic proportional test font atlas with ASCII
    /// and Polish diacritics.
    fn make_test_atlas(font_size: f32, ascent: f32, tex_id: u64) -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = tex_id;
        atlas.font_size = font_size;
        atlas.ascent = ascent;
        atlas.descent = ascent - font_size;
        atlas.fallback_advance_x = font_size * 0.55;

        let mut add = |ch: char, adv: f32, x0: f32, y0: f32, x1: f32, y1: f32| {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: adv,
                    x0,
                    y0,
                    x1,
                    y1,
                    u0: 0.1,
                    v0: 0.2,
                    u1: 0.3,
                    v1: 0.4,
                },
            );
        };

        // Space (no ink)
        add(' ', 5.0, 0.0, 0.0, 0.0, 0.0);

        // Basic ASCII letters & symbols
        for ch in 'a'..='z' {
            let adv = match ch {
                'i' | 'l' | 'j' => 4.0,
                'f' | 'r' | 't' => 5.0,
                'm' | 'w' => 9.0,
                _ => 7.0,
            };
            add(ch, adv, 0.5, 3.0, adv - 0.5, ascent);
        }
        for ch in 'A'..='Z' {
            let adv = match ch {
                'I' => 5.0,
                'M' | 'W' => 11.0,
                _ => 8.5,
            };
            add(ch, adv, 0.25, 1.0, adv - 0.25, ascent);
        }
        for ch in ['.', ',', '-', '>', '=', '!', '(', ')', ':'] {
            add(ch, 5.0, 0.5, 2.0, 4.5, ascent);
        }

        // Polish diacritics (both lowercase and uppercase)
        for ch in [
            'ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż', 'Ą', 'Ć', 'Ę', 'Ł', 'Ń', 'Ó', 'Ś', 'Ź',
            'Ż',
        ] {
            let upper = ch.is_uppercase();
            let adv = if upper { 8.5 } else { 7.0 };
            let y0 = if upper { 0.0 } else { 1.5 };
            let y1 = if matches!(ch, 'ą' | 'ę' | 'Ą' | 'Ę') {
                ascent + 2.5
            } else {
                ascent
            };
            // Deliberately add slight left/right overhang for 'Ł' / 'Ą' tests.
            let x0 = if ch == 'Ł' { -1.0 } else { 0.25 };
            let x1 = if ch == 'Ł' { adv + 0.75 } else { adv - 0.25 };
            add(ch, adv, x0, y0, x1, y1);
        }

        // Standard & programming ligatures
        add(LIGATURE_FI, 8.0, 0.0, 1.0, 7.5, ascent);
        add(LIGATURE_FL, 8.0, 0.0, 1.0, 7.5, ascent);
        add(LIGATURE_FFI, 12.0, 0.0, 1.0, 11.5, ascent);
        add(LIGATURE_FFL, 12.0, 0.0, 1.0, 11.5, ascent);
        add(LIGATURE_ARROW, 10.0, 0.0, 3.0, 9.5, ascent - 1.0);
        add(LIGATURE_FAT_ARROW, 11.0, 0.0, 3.0, 10.5, ascent - 1.0);
        add(LIGATURE_NOT_EQUAL, 9.0, 0.0, 2.0, 8.5, ascent - 1.0);
        add(DEFAULT_REPLACEMENT_CHAR, 8.0, 0.5, 1.0, 7.5, ascent);

        atlas
    }

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    // -----------------------------------------------------------------------
    // KerningTable tests
    // -----------------------------------------------------------------------

    #[test]
    fn kerning_table_sorts_deduplicates_and_binary_searches() {
        let table = KerningTable::from_raw_pairs(&[
            ('V', 'A', -2.0),
            ('A', 'V', -1.5),
            ('T', 'o', -1.0),
            ('A', 'V', -3.25), // duplicate: last write wins
            ('A', 'T', -1.2),
            ('Ł', 'ó', -0.9),
        ]);

        assert!(table.is_sorted_and_unique());
        assert_eq!(table.len(), 5);
        assert!(approx_eq(table.get('A', 'V'), -3.25));
        assert!(approx_eq(table.get('A', 'T'), -1.2));
        assert!(approx_eq(table.get('V', 'A'), -2.0));
        assert!(approx_eq(table.get('T', 'o'), -1.0));
        assert!(approx_eq(table.get('Ł', 'ó'), -0.9));
        assert_eq!(table.lookup('X', 'Y'), None);
        assert_eq!(table.get('X', 'Y'), 0.0);

        let a_pairs = table.pairs_for_left('A');
        assert_eq!(a_pairs.len(), 2);
        assert_eq!(a_pairs[0].right, 'T');
        assert_eq!(a_pairs[1].right, 'V');
    }

    #[test]
    fn kerning_table_insert_remove_scale_prune_and_merge() {
        let mut a = KerningTable::new();
        a.insert('T', 'a', -1.0);
        a.insert('A', 'V', -2.0);
        a.insert('M', 'N', 0.0);
        assert!(a.is_sorted_and_unique());

        // Overwrite existing entry in-place
        a.insert('A', 'V', -2.5);
        assert_eq!(a.len(), 3);
        assert!(approx_eq(a.get('A', 'V'), -2.5));

        a.prune_zeros(1e-6);
        assert_eq!(a.len(), 2);

        assert!(approx_eq(a.remove('T', 'a').unwrap(), -1.0));
        assert_eq!(a.remove('T', 'a'), None);

        let mut b = KerningTable::from_raw_pairs(&[('A', 'V', -4.0), ('W', 'ó', -1.5)]);
        b.set_default_scale(0.5);
        // Effective values in b are (-2.0) and (-0.75)
        a.merge(&b);
        assert!(a.is_sorted_and_unique());
        assert_eq!(a.len(), 2);
        assert!(approx_eq(a.get('A', 'V'), -2.0));
        assert!(approx_eq(a.get('W', 'ó'), -0.75));
        assert!(approx_eq(a.get_scaled('W', 'ó', 2.0), -1.5));

        a.scale_all(2.0);
        assert!(approx_eq(a.get('A', 'V'), -4.0));
        assert!(approx_eq(a.get('W', 'ó'), -1.5));
    }

    #[test]
    fn kerning_table_presorted_repairs_unsorted_input() {
        let unsorted = vec![
            KerningPair::new('Z', 'A', -1.0),
            KerningPair::new('A', 'V', -2.0),
            KerningPair::new('A', 'V', -2.75),
        ];
        let table = KerningTable::from_presorted(unsorted);
        assert!(table.is_sorted_and_unique());
        assert_eq!(table.len(), 2);
        assert!(approx_eq(table.get('A', 'V'), -2.75));
    }

    #[test]
    fn kerning_polish_preset_contains_diacritic_pairs() {
        let table = KerningTable::common_latin_and_polish_preset(20.0);
        assert!(table.is_sorted_and_unique());
        assert!(table.get('A', 'V') < 0.0);
        assert!(table.get('T', 'ą') < 0.0);
        assert!(table.get('V', 'ó') < 0.0);
        assert!(table.get('Ł', 'Ó') < 0.0);
        assert!(table.get('Ł', 'y') < 0.0);
        assert!(table.get('P', 'ą') < 0.0);
        assert!(table.get('F', 'ę') < 0.0);
        assert!(table.get('Y', 'ó') < 0.0);
        assert!(table.get('T', 'ź') < 0.0);
        assert!(table.get('T', 'ż') < 0.0);
        // Mirror check: Polish diacritic pair matches base Latin pair proportionally.
        assert!(approx_eq(table.get('T', 'o'), table.get('T', 'ó')));
        assert!(approx_eq(table.get('V', 'a'), table.get('V', 'ą')));
    }

    // -----------------------------------------------------------------------
    // LigatureRule & LigatureTable tests
    // -----------------------------------------------------------------------

    #[test]
    fn ligature_table_defaults_longest_match_and_flags() {
        let table = LigatureTable::with_defaults();
        assert_eq!(table.len(), 7);

        // Longest match: ffi beats fi, ffl beats fl.
        let m_ffi = table
            .match_prefix("office", LigatureFlags::STANDARD)
            .is_none();
        assert!(m_ffi);

        let ffi = table
            .match_prefix("ffi_test", LigatureFlags::STANDARD)
            .expect("ffi should match");
        assert_eq!(ffi.replacement, LIGATURE_FFI);
        assert_eq!(ffi.byte_len, 3);
        assert_eq!(ffi.char_len, 3);

        let ffl = table
            .match_prefix("ffle", LigatureFlags::STANDARD)
            .expect("ffl should match");
        assert_eq!(ffl.replacement, LIGATURE_FFL);
        assert_eq!(ffl.byte_len, 3);

        let fi = table
            .match_prefix("file", LigatureFlags::STANDARD)
            .expect("fi should match");
        assert_eq!(fi.replacement, LIGATURE_FI);
        assert_eq!(fi.byte_len, 2);

        let fl = table
            .match_prefix("flag", LigatureFlags::STANDARD)
            .expect("fl should match");
        assert_eq!(fl.replacement, LIGATURE_FL);

        // Programming ligatures are gated by PROGRAMMING flag.
        assert!(table.match_prefix("-> next", LigatureFlags::STANDARD).is_none());
        let arrow = table
            .match_prefix("-> next", LigatureFlags::PROGRAMMING)
            .expect("-> should match");
        assert_eq!(arrow.replacement, LIGATURE_ARROW);

        let fat = table
            .match_prefix("=> val", LigatureFlags::PROGRAMMING)
            .expect("=> should match");
        assert_eq!(fat.replacement, LIGATURE_FAT_ARROW);

        let neq = table
            .match_prefix("!= 0", LigatureFlags::PROGRAMMING)
            .expect("!= should match");
        assert_eq!(neq.replacement, LIGATURE_NOT_EQUAL);

        let out = table.apply_to_string(
            "office waffle -> a => b != c",
            LigatureFlags::STANDARD_AND_PROGRAMMING,
        );
        assert_eq!(
            out,
            format!(
                "o{LIGATURE_FFI}ce wa{LIGATURE_FFL}e {LIGATURE_ARROW} a {LIGATURE_FAT_ARROW} b {LIGATURE_NOT_EQUAL} c"
            )
        );
    }

    #[test]
    fn ligature_rule_validation_and_utf8_char_slice_match() {
        assert!(LigatureRule::standard("", LIGATURE_FI).is_none());
        assert!(LigatureRule::standard("f", LIGATURE_FI).is_none());
        assert!(LigatureRule::standard("123456789", LIGATURE_FI).is_none());

        let rule = LigatureRule::standard("12345678", LIGATURE_FI)
            .expect("max length 8 should be accepted")
            .with_advance_scale(1.1);
        assert_eq!(rule.input_len(), 8);
        assert!(approx_eq(rule.advance_scale(), 1.1));

        let mut table = LigatureTable::standard_only();
        assert_eq!(table.remove("fi").unwrap().replacement(), LIGATURE_FI);
        assert!(table.match_prefix("fi", LigatureFlags::STANDARD).is_none());

        let chars = ['f', 'f', 'l', 'x'];
        let m = table
            .match_char_slice(&chars, LigatureFlags::STANDARD)
            .expect("ffl char slice should match");
        assert_eq!(m.replacement, LIGATURE_FFL);
        assert_eq!(m.char_len, 3);
    }

    // -----------------------------------------------------------------------
    // TabStopList tests
    // -----------------------------------------------------------------------

    #[test]
    fn tab_stops_advance_interval_previous_and_alignment() {
        let list = TabStopList::from_positions_with_interval([40.0, 95.0, 160.0], 50.0);
        assert_eq!(list.len(), 3);

        // Inside explicit stops
        assert!(approx_eq(list.next_stop_x(10.0, 10.0, 5.0), 50.0));
        // Sitting exactly on a stop advances to the next stop.
        assert!(approx_eq(list.next_stop_x(50.0, 10.0, 5.0), 105.0));
        assert!(approx_eq(list.advance_for_tab(50.0, 10.0, 5.0), 55.0));
        assert!(approx_eq(list.next_stop_x(105.0, 10.0, 5.0), 170.0));

        // Beyond explicit stops falls back to repeating 50 px intervals from origin.
        assert!(approx_eq(list.next_stop_x(170.0, 10.0, 5.0), 210.0));
        assert!(approx_eq(list.next_stop_x(210.0, 10.0, 5.0), 260.0));

        // Previous stop
        assert!(approx_eq(list.previous_stop_x(105.0, 10.0, 5.0), 50.0));
        assert!(approx_eq(list.previous_stop_x(50.0, 10.0, 5.0), 10.0));

        // Alignment math
        let center = TabStop::center(100.0);
        assert!(approx_eq(
            TabStopList::compute_aligned_pen_x(center, 30.0, 10.0, 0.0),
            85.0
        ));
        let right = TabStop::right(100.0);
        assert!(approx_eq(
            TabStopList::compute_aligned_pen_x(right, 30.0, 10.0, 0.0),
            70.0
        ));
        // Never move backwards past current pen position.
        assert!(approx_eq(
            TabStopList::compute_aligned_pen_x(right, 30.0, 90.0, 0.0),
            90.0
        ));
    }

    // -----------------------------------------------------------------------
    // snap_pen_x tests
    // -----------------------------------------------------------------------

    #[test]
    fn snap_pen_x_modes_and_hidpi_scaling() {
        assert!(approx_eq(snap_pen_x(10.37, SnapMode::None, 1.0), 10.37));
        assert!(approx_eq(snap_pen_x(10.37, SnapMode::Round, 1.0), 10.0));
        assert!(approx_eq(snap_pen_x(10.6, SnapMode::Round, 1.0), 11.0));
        assert!(approx_eq(snap_pen_x(10.9, SnapMode::Floor, 1.0), 10.0));
        assert!(approx_eq(snap_pen_x(10.1, SnapMode::Ceil, 1.0), 11.0));
        assert!(approx_eq(snap_pen_x(10.26, SnapMode::HalfPixel, 1.0), 10.5));
        assert!(approx_eq(snap_pen_x(10.13, SnapMode::QuarterPixel, 1.0), 10.25));

        // HiDPI 2x: Round snaps to 0.5 logical pixel increments.
        assert!(approx_eq(snap_pen_x(10.3, SnapMode::Round, 2.0), 10.5));
        assert!(approx_eq(snap_pen_x(10.74, SnapMode::Floor, 2.0), 10.5));
        assert!(approx_eq(snap_pen_x(10.01, SnapMode::Ceil, 2.0), 10.5));

        // Normalize -0.0 -> +0.0 and preserve NaN
        let z = snap_pen_x(-0.01, SnapMode::Round, 1.0);
        assert!(z == 0.0 && z.is_sign_positive());
        assert!(snap_pen_x(f32::NAN, SnapMode::Round, 1.0).is_nan());
    }

    // -----------------------------------------------------------------------
    // GlyphFallbackChain tests
    // -----------------------------------------------------------------------

    #[test]
    fn fallback_chain_resolves_and_aligns_baselines() {
        let primary = make_test_atlas(13.0, 10.0, 1);
        let mut fallback = FontAtlas::new();
        fallback.tex_id = 42;
        fallback.font_size = 26.0;
        fallback.ascent = 20.0;
        fallback.descent = -6.0;
        fallback.glyphs.insert(
            'Ж',
            FontGlyph {
                codepoint: 'Ж',
                advance_x: 18.0,
                x0: 1.0,
                y0: 4.0,
                x1: 17.0,
                y1: 20.0,
                u0: 0.0,
                v0: 0.0,
                u1: 1.0,
                v1: 1.0,
            },
        );

        let chain = GlyphFallbackChain::new(&primary).with_fallback(&fallback);
        assert_eq!(chain.font_count(), 2);
        assert!(chain.has_glyph('ą'));
        assert!(chain.has_glyph('Ж'));
        assert!(!chain.has_glyph('漢'));

        let r_fb = chain.resolve_ex('Ж', 13.0, true, DEFAULT_REPLACEMENT_CHAR);
        assert_eq!(r_fb.source, GlyphLookupSource::Fallback(0));
        assert_eq!(r_fb.tex_id, 42);
        assert!(approx_eq(r_fb.metrics_scale, 0.5));
        assert!(approx_eq(r_fb.scaled_advance(), 9.0));
        assert!(approx_eq(r_fb.y_offset, 0.0)); // 10.0 - 20.0 * 0.5

        // Different ascent ratio tests non-zero baseline alignment offset.
        let mut tall = FontAtlas::new();
        tall.tex_id = 99;
        tall.font_size = 13.0;
        tall.ascent = 12.0;
        tall.glyphs.insert(
            '漢',
            FontGlyph {
                codepoint: '漢',
                advance_x: 13.0,
                x0: 0.0,
                y0: 2.0,
                x1: 12.0,
                y1: 12.0,
                ..FontGlyph::default()
            },
        );
        let fallbacks = [&fallback, &tall];
        let chain2 = GlyphFallbackChain::from_slice(&primary, &fallbacks);
        let r_tall = chain2.resolve_ex('漢', 13.0, true, DEFAULT_REPLACEMENT_CHAR);
        assert_eq!(r_tall.source, GlyphLookupSource::Fallback(1));
        assert!(approx_eq(r_tall.y_offset, -2.0)); // primary 10.0 - tall 12.0

        // Polish NBSP borrows ASCII space advance cleanly.
        let nbsp = chain.resolve(NBSP_CHAR);
        assert_eq!(nbsp.resolved_char, ' ');
        assert!(!nbsp.is_missing());
        assert!(approx_eq(nbsp.scaled_advance(), 5.0));

        // Completely missing codepoint when replacement char is absent.
        let mut bare = FontAtlas::new();
        bare.font_size = 13.0;
        bare.fallback_advance_x = 7.5;
        let bare_chain = GlyphFallbackChain::new(&bare);
        let missing = bare_chain.resolve('漢');
        assert!(missing.is_missing());
        assert!(approx_eq(missing.scaled_advance(), 7.5));
    }

    // -----------------------------------------------------------------------
    // shape_line_zero_alloc & visual bounds tests (incl. Polish diacritics)
    // -----------------------------------------------------------------------

    #[test]
    fn shape_line_zero_alloc_polish_diacritics_nbsp_and_kerning() {
        let primary = make_test_atlas(16.0, 12.0, 7);
        let kern = KerningTable::common_latin_and_polish_preset(primary.font_size);
        let lig = LigatureTable::with_defaults();
        let chain = GlyphFallbackChain::new(&primary);
        let opts = TextMetricsOptions::new()
            .with_kerning(true)
            .with_standard_ligatures()
            .with_snap_mode(SnapMode::Round);

        // Polish pangram snippet containing ą ć ę ł ń ó ś ź ż, NBSP glue, and `fl`/`fi`
        let text = "Zażółć\u{00A0}gęślą\u{00A0}jaźń Łódfi";
        let mut buf = [ShapedGlyph::default(); 64];
        let res = shape_line_zero_alloc(
            text,
            Vec2::new(10.0, 20.0),
            &chain,
            Some(&kern),
            Some(&lig),
            &opts,
            &mut buf,
        );

        assert!(!res.truncated);
        assert_eq!(res.bytes_consumed, text.len());
        assert_eq!(res.ligature_count, 1); // "fi" at end
        assert!(res.kerning_pair_count >= 1); // ('Ł', 'ó') is in the preset
        assert_eq!(res.missing_glyph_count, 0);
        assert!(res.has_ink);

        // Verify NBSP flags preserved and mapped to space advance.
        let nbsp_glyphs: Vec<&ShapedGlyph> = buf[..res.glyph_count]
            .iter()
            .filter(|g| g.is_nbsp())
            .collect();
        assert_eq!(nbsp_glyphs.len(), 2);
        for g in nbsp_glyphs {
            assert!(approx_eq(g.advance_x, 5.0));
            assert!(!g.has_ink());
        }

        // Verify ligature byte range covers both ASCII bytes of "fi".
        let last = buf[res.glyph_count - 1];
        assert!(last.is_ligature());
        assert_eq!(last.codepoint, LIGATURE_FI);
        assert_eq!(&text[last.byte_range.0..last.byte_range.1], "fi");

        // Verify byte ranges reconstruct the entire UTF-8 string monotonically.
        let mut expected_start = 0_usize;
        for g in &buf[..res.glyph_count] {
            assert_eq!(g.byte_range.0, expected_start);
            assert!(g.byte_range.1 > g.byte_range.0);
            expected_start = g.byte_range.1;
        }
        assert_eq!(expected_start, text.len());

        // Verify visual bounds match standalone calc_visual_bounds.
        let tight = calc_visual_bounds(&buf[..res.glyph_count]).expect("should have ink");
        assert_eq!(tight, res.visual_bounds);
        // 'ą' / 'ę' descend below baseline (ascent = 12, y1 = 14.5 -> line top 20 => 34.5)
        assert!(approx_eq(tight.max.y, 34.5));
        // Uppercase 'Z' / 'Ł' start at y0 = 0.0 (line top 20.0)
        assert!(approx_eq(tight.min.y, 20.0));
    }

    #[test]
    fn shape_line_zero_alloc_polish_decomposed_combining_marks() {
        let primary = make_test_atlas(16.0, 12.0, 1);
        let kern = KerningTable::from_raw_pairs(&[('T', 'a', -2.0)]);
        let chain = GlyphFallbackChain::new(&primary);
        let opts = TextMetricsOptions::new().with_kerning(true);

        // "T" + "a" + combining ogonek (U+0328) + "a"
        let text = "Ta\u{0328}a";
        let mut buf = [ShapedGlyph::default(); 8];
        let res = shape_line_zero_alloc(
            text,
            Vec2::ZERO,
            &chain,
            Some(&kern),
            None,
            &opts,
            &mut buf,
        );

        assert_eq!(res.glyph_count, 4);
        assert!(buf[2].flags.contains(ShapedGlyphFlags::COMBINING_MARK));
        assert_eq!(buf[2].advance_x, 0.0);
        assert!(!buf[2].has_ink());
        // Kerning applied between 'T' and 'a': T(8.5) + kern(-2.0) + a(7.0) + a(7.0) = 20.5
        assert!(approx_eq(res.advance_width, 20.5));
    }

    #[test]
    fn shape_line_zero_alloc_overflow_max_width_and_hidden_suffix() {
        let primary = make_test_atlas(16.0, 12.0, 1);
        let chain = GlyphFallbackChain::new(&primary);
        let opts = TextMetricsOptions::new()
            .with_strip_hidden_suffix(true)
            .with_all_ligatures();

        let text = "a->b##hidden_id";
        // Buffer intentionally too small (2 glyphs) to verify two-pass counting.
        let mut small = [ShapedGlyph::default(); 2];
        let res = shape_line_zero_alloc(
            text,
            Vec2::ZERO,
            &chain,
            None,
            Some(&LigatureTable::with_defaults()),
            &opts,
            &mut small,
        );
        assert!(res.truncated_by_buffer);
        assert!(!res.truncated_by_width);
        assert_eq!(res.glyph_count, 2);
        assert_eq!(res.overflow_count, 1);
        assert_eq!(res.total_glyph_count(), 3); // 'a', '→', 'b'
        assert_eq!(res.bytes_consumed, 4); // "a->b"
        assert!(approx_eq(res.advance_width, 7.0 + 10.0 + 7.0));

        // Pure measurement helper reports identical metrics without buffer truncation.
        let measured = measure_line_zero_alloc(
            text,
            Vec2::ZERO,
            &chain,
            None,
            Some(&LigatureTable::with_defaults()),
            &opts,
        );
        assert!(!measured.truncated);
        assert_eq!(measured.total_glyph_count(), 3);
        assert!(approx_eq(measured.advance_width, res.advance_width));

        // max_width truncation stops cleanly before overflowing.
        let clamped_opts = TextMetricsOptions::new().with_max_width(15.0);
        let mut out = [ShapedGlyph::default(); 16];
        let clamped = shape_line_zero_alloc(
            "abcdef",
            Vec2::ZERO,
            &chain,
            None,
            None,
            &clamped_opts,
            &mut out,
        );
        assert!(clamped.truncated_by_width);
        assert_eq!(clamped.glyph_count, 2); // 7 + 7 = 14 <= 15; 3rd would be 21
        assert!(approx_eq(clamped.advance_width, 14.0));
    }

    #[test]
    fn shape_line_zero_alloc_ligature_fallback_guard() {
        let mut bare = make_test_atlas(16.0, 12.0, 1);
        bare.glyphs.remove(&LIGATURE_FI);
        let chain = GlyphFallbackChain::new(&bare);
        let lig = LigatureTable::with_defaults();

        // With require_ligature_glyph = true (default), "fi" stays two glyphs.
        let safe_opts = TextMetricsOptions::new()
            .with_standard_ligatures()
            .with_require_ligature_glyph(true);
        let mut out = [ShapedGlyph::default(); 8];
        let res_safe = shape_line_zero_alloc("fi", Vec2::ZERO, &chain, None, Some(&lig), &safe_opts, &mut out);
        assert_eq!(res_safe.glyph_count, 2);
        assert_eq!(res_safe.ligature_count, 0);

        // With require_ligature_glyph = false, the rule still fires and falls back
        // to DEFAULT_REPLACEMENT_CHAR when present (or Missing when absent).
        let force_opts = safe_opts.with_require_ligature_glyph(false);
        let res_force = shape_line_zero_alloc("fi", Vec2::ZERO, &chain, None, Some(&lig), &force_opts, &mut out);
        assert_eq!(res_force.glyph_count, 1);
        assert_eq!(res_force.ligature_count, 1);
        assert_eq!(out[0].codepoint, DEFAULT_REPLACEMENT_CHAR);

        // Removing the replacement char marks the forced ligature Missing.
        bare.glyphs.remove(&DEFAULT_REPLACEMENT_CHAR);
        let bare_chain = GlyphFallbackChain::new(&bare);
        let res_miss = shape_line_zero_alloc("fi", Vec2::ZERO, &bare_chain, None, Some(&lig), &force_opts, &mut out);
        assert_eq!(res_miss.glyph_count, 1);
        assert_eq!(res_miss.ligature_count, 1);
        assert!(out[0].is_missing());
    }

    #[test]
    fn shape_line_zero_alloc_tabs_newlines_and_overhang() {
        let primary = make_test_atlas(16.0, 12.0, 1);
        let stops = TabStopList::from_positions([48.0, 96.0]);
        let chain = GlyphFallbackChain::new(&primary);
        let opts = TextMetricsOptions::new().with_tab_stops(&stops);

        let mut out = [ShapedGlyph::default(); 16];
        let res = shape_line_zero_alloc(
            "Ł\tŁ\nignored",
            Vec2::new(10.0, 0.0),
            &chain,
            None,
            None,
            &opts,
            &mut out,
        );
        assert_eq!(res.bytes_consumed, 5); // "Ł" (2) + "\t" (1) + "Ł" (2)
        assert_eq!(res.tab_count, 1);
        assert_eq!(res.glyph_count, 3);
        // 'Ł' starts at 10.0 with advance 8.5 -> tab reaches 10.0 + 48.0 = 58.0 -> second 'Ł' advance 8.5 => 66.5
        assert!(approx_eq(out[2].pen_x, 58.0));
        assert!(approx_eq(res.final_pen_x, 66.5));

        // 'Ł' has x0 = -1.0 and x1 = 9.25 (advance 8.5) -> left overhang 1.0, right overhang 0.75.
        let (left_oh, right_oh) = calc_ink_overhang(&out[..res.glyph_count], 10.0, res.advance_width);
        assert!(approx_eq(left_oh, 1.0));
        assert!(approx_eq(right_oh, 0.75));
    }

    #[test]
    fn hit_test_and_caret_positions_for_polish_and_ligatures() {
        let primary = make_test_atlas(16.0, 12.0, 1);
        let chain = GlyphFallbackChain::new(&primary);
        let lig = LigatureTable::with_defaults();
        let opts = TextMetricsOptions::new().with_standard_ligatures();

        let text = "Łfi";
        let mut out = [ShapedGlyph::default(); 8];
        let res = shape_line_zero_alloc(text, Vec2::new(10.0, 0.0), &chain, None, Some(&lig), &opts, &mut out);
        let glyphs = &out[..res.glyph_count];
        assert_eq!(glyphs.len(), 2); // 'Ł' (0..2, adv 8.5), 'ﬁ' (2..4, adv 8.0)

        assert_eq!(hit_test_x(glyphs, 5.0), 0);
        assert_eq!(hit_test_x(glyphs, 14.0), 0); // < midpoint 14.25
        assert_eq!(hit_test_x(glyphs, 15.0), 2); // >= midpoint 14.25, < 18.5+4.0
        assert_eq!(hit_test_x(glyphs, 23.0), 4); // past end of "fi"

        assert!(approx_eq(caret_x_for_byte_offset(glyphs, 10.0, 0), 10.0));
        assert!(approx_eq(caret_x_for_byte_offset(glyphs, 10.0, 2), 18.5));
        // Inside ligature "fi" snaps to cluster start.
        assert!(approx_eq(caret_x_for_byte_offset(glyphs, 10.0, 3), 18.5));
        assert!(approx_eq(caret_x_for_byte_offset(glyphs, 10.0, 4), 26.5));
    }

    #[test]
    fn visual_bounds_returns_none_for_whitespace_only() {
        let primary = make_test_atlas(16.0, 12.0, 1);
        let chain = GlyphFallbackChain::new(&primary);
        let opts = TextMetricsOptions::new();

        let mut out = [ShapedGlyph::default(); 8];
        let res = shape_line_zero_alloc(" \u{00A0}\t", Vec2::ZERO, &chain, None, None, &opts, &mut out);
        assert!(!res.has_ink);
        assert_eq!(calc_visual_bounds(&out[..res.glyph_count]), None);
        assert_eq!(calc_visual_bounds_or_empty(&out[..res.glyph_count]), Rect::ZERO);
        assert_eq!(calc_ink_overhang(&out[..res.glyph_count], 0.0, res.advance_width), (0.0, 0.0));
    }
}

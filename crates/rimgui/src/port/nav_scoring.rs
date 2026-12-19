// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Directional keyboard and gamepad navigation scoring.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's `NavScoreItem` scoring pipeline
//! from `imgui.cpp`:
//! - Signed 1D interval distance ([`nav_score_item_dist_interval`]).
//! - Cardinal quadrant classification without squaring overflow.
//! - Manhattan box and center distance scoring with orthogonal axial tie-breaking
//!   and optional weighted axial penalty ([`NavScoringConfig`]).
//! - Per-axis viewport clamping ([`nav_clamp_rect_to_visible_area_for_move_dir`]).
//! - Result slot assignment ([`nav_apply_item_to_result`]).
//! - `LOOP_X` / `LOOP_Y` / `WRAP_X` / `WRAP_Y` wrap-around recovery
//!   ([`nav_move_request_wrap_around`]).
//!
//! Coordinate convention matches Dear ImGui (`+X` right, `+Y` down).
//! Zero heap allocations, zero external dependencies, zero `unsafe`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{Direction, Id, ItemFlags, Rect, Vec2, WindowIdx};

/// Invalid selection user-data sentinel matching Dear ImGui's
/// `ImGuiSelectionUserData_Invalid`.
pub const SELECTION_USER_DATA_INVALID: i64 = -1;

/// Initial distance value assigned to empty [`NavMoveResult`] slots.
pub const NAV_DIST_INIT: f32 = f32::MAX;

/// Default axial penalty weight (`0.0` = pure Dear ImGui box Manhattan distance
/// `|d_main| + |d_orth|` with lexicographic `(dist_box, dist_center, dist_axial)`
/// tie-breaking).
pub const DEFAULT_AXIAL_PENALTY: f32 = 0.0;

/// Recommended weighted axial penalty factor for layouts where staying on the
/// same row/column should strongly outrank slightly closer off-axis items.
pub const RECOMMENDED_AXIAL_PENALTY: f32 = 2.0;

// ---------------------------------------------------------------------------
// Flags & enums (ImGuiNavMoveFlags_, ImGuiNavLayer_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Navigation move request flags matching Dear ImGui's `ImGuiNavMoveFlags_`.
    pub struct NavMoveFlags(u32) {
        const NONE = 0;
        /// On failed request, restart from opposite side on the same axis.
        const LOOP_X = 1 << 0;
        /// On failed request, restart from opposite side on the same axis.
        const LOOP_Y = 1 << 1;
        /// On failed request, wrap to the opposite side shifted by one row.
        const WRAP_X = 1 << 2;
        /// On failed request, wrap to the opposite side shifted by one column.
        const WRAP_Y = 1 << 3;
        /// Combined mask for all loop/wrap flags.
        const WRAP_MASK = Self::LOOP_X.0
            | Self::LOOP_Y.0
            | Self::WRAP_X.0
            | Self::WRAP_Y.0;
        /// Allow scoring the currently focused navigation ID.
        const ALLOW_CURRENT_NAV_ID = 1 << 4;
        /// Also score local items overlapping the visible clip rect into
        /// [`NavScoringState::nav_move_result_local_visible`].
        const ALSO_SCORE_VISIBLE_SET = 1 << 5;
        /// Scroll target to the top/bottom edge on vertical movement.
        const SCROLL_TO_EDGE_Y = 1 << 6;
        /// Internal: request was forwarded across windows or layers.
        const FORWARDED = 1 << 7;
        /// Debug: leave scoring state active without applying result.
        const DEBUG_NO_RESULT = 1 << 8;
        /// Request originated from the focus API rather than user input.
        const FOCUS_API = 1 << 9;
        /// Request originated from Tab / Shift+Tab focus cycling.
        const IS_TABBING = 1 << 10;
        /// Request originated from PageUp / PageDown movement.
        const IS_PAGE_MOVE = 1 << 11;
        /// Activate the target item once reached.
        const ACTIVATE = 1 << 12;
        /// Do not alter selection state when moving.
        const NO_SELECT = 1 << 13;
        /// Do not force the navigation cursor visible after moving.
        const NO_SET_NAV_CURSOR_VISIBLE = 1 << 14;
        /// Do not clear `ActiveId` when fulfilling the move request.
        const NO_CLEAR_ACTIVE_ID = 1 << 15;
    }
}

impl NavMoveFlags {
    /// Returns the wrapping mode applicable to movement in `dir`.
    ///
    /// When both `LOOP_*` and `WRAP_*` are set for an axis, `WRAP_*` takes
    /// precedence (matching Dear ImGui's wrap-before-loop progression).
    #[inline]
    pub const fn wrap_mode_for_dir(self, dir: Direction) -> NavWrapMode {
        match dir {
            Direction::Left | Direction::Right => {
                if self.contains(Self::WRAP_X) {
                    NavWrapMode::Wrap
                } else if self.contains(Self::LOOP_X) {
                    NavWrapMode::Loop
                } else {
                    NavWrapMode::None
                }
            }
            Direction::Up | Direction::Down => {
                if self.contains(Self::WRAP_Y) {
                    NavWrapMode::Wrap
                } else if self.contains(Self::LOOP_Y) {
                    NavWrapMode::Loop
                } else {
                    NavWrapMode::None
                }
            }
            Direction::None => NavWrapMode::None,
        }
    }

    /// Returns `true` if `LOOP_*` is enabled for `dir`.
    #[inline]
    pub const fn has_loop_for_dir(self, dir: Direction) -> bool {
        match dir {
            Direction::Left | Direction::Right => self.contains(Self::LOOP_X),
            Direction::Up | Direction::Down => self.contains(Self::LOOP_Y),
            Direction::None => false,
        }
    }

    /// Returns `true` if `WRAP_*` is enabled for `dir`.
    #[inline]
    pub const fn has_wrap_for_dir(self, dir: Direction) -> bool {
        match dir {
            Direction::Left | Direction::Right => self.contains(Self::WRAP_X),
            Direction::Up | Direction::Down => self.contains(Self::WRAP_Y),
            Direction::None => false,
        }
    }

    /// Returns `true` if any `LOOP_*` or `WRAP_*` flag is set.
    #[inline]
    pub const fn is_any_wrap(self) -> bool {
        self.intersects(Self::WRAP_MASK)
    }
}

/// Wrapping mode derived from [`NavMoveFlags`] for a given move direction.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavWrapMode {
    #[default]
    None = 0,
    /// Restart from the opposite edge along the same row or column.
    Loop = 1,
    /// Restart from the opposite edge shifted by one row or column step.
    Wrap = 2,
}

/// Window navigation layer matching Dear ImGui's `ImGuiNavLayer_`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavLayer {
    /// Main window scroll/content area (`ImGuiNavLayer_Main`).
    #[default]
    Main = 0,
    /// Menu bar layer (`ImGuiNavLayer_Menu`).
    Menu = 1,
}

impl NavLayer {
    pub const COUNT: usize = 2;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Which result slot won at the end of a navigation move request.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NavMoveResultKind {
    #[default]
    None = 0,
    Local = 1,
    LocalVisible = 2,
    Other = 3,
}

// ---------------------------------------------------------------------------
// Configuration & scoring data structs
// ---------------------------------------------------------------------------

/// Controls scoring details such as axial penalty weight and quadrant strictness.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScoringConfig {
    /// Extra penalty multiplier added to orthogonal edge distance when computing
    /// `dist_box`:
    /// `dist_box = |d_main_box| + d_orth_box * (1.0 + axial_penalty)`.
    ///
    /// Negative or non-finite values are treated as `0.0`.
    pub axial_penalty: f32,
    /// When `true`, touching or overlapping boxes (`dbx == 0.0 && dby == 0.0`)
    /// fall back to center-to-center delta `(dcx, dcy)` for quadrant tests.
    pub allow_overlap_fallback: bool,
    /// When `true`, candidates must fall inside the strict cardinal quadrant
    /// matching `move_dir` (Dear ImGui default). When `false`, any candidate in
    /// the forward half-space is eligible and scored by Manhattan + axial penalty.
    pub strict_quadrant: bool,
}

impl Default for NavScoringConfig {
    #[inline]
    fn default() -> Self {
        Self::pure_imgui()
    }
}

impl NavScoringConfig {
    /// Exact Dear ImGui `NavScoreItem` configuration (`axial_penalty = 0.0`,
    /// strict cardinal quadrant, center-delta fallback for touching boxes).
    #[inline]
    pub const fn pure_imgui() -> Self {
        Self {
            axial_penalty: DEFAULT_AXIAL_PENALTY,
            allow_overlap_fallback: true,
            strict_quadrant: true,
        }
    }

    /// Returns a configuration using a non-negative `axial_penalty` multiplier
    /// on orthogonal box gaps.
    #[inline]
    pub const fn with_axial_penalty(mut self, penalty: f32) -> Self {
        self.axial_penalty = penalty;
        self
    }

    /// Returns a configuration with `strict_quadrant` overridden.
    #[inline]
    pub const fn with_strict_quadrant(mut self, strict: bool) -> Self {
        self.strict_quadrant = strict;
        self
    }

    /// Returns a configuration with `allow_overlap_fallback` overridden.
    #[inline]
    pub const fn with_overlap_fallback(mut self, allow: bool) -> Self {
        self.allow_overlap_fallback = allow;
        self
    }

    /// Returns the sanitized non-negative axial penalty weight.
    #[inline]
    fn effective_axial_penalty(&self) -> f32 {
        if self.axial_penalty.is_finite() && self.axial_penalty > 0.0 {
            self.axial_penalty
        } else {
            0.0
        }
    }
}

/// Input descriptor for a candidate widget evaluated by [`nav_score_item`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavItemCandidate {
    pub window_idx: WindowIdx,
    pub id: Id,
    pub focus_scope_id: Id,
    pub item_flags: ItemFlags,
    pub layer: NavLayer,
    /// Bounding rectangle in scoring coordinate space.
    pub rect: Rect,
    /// Window-relative bounding rectangle copied into [`NavMoveResult::rect_rel`].
    pub rect_rel: Rect,
    pub selection_user_data: i64,
}

impl NavItemCandidate {
    /// Creates a main-layer candidate whose `rect_rel` equals `rect`.
    #[inline]
    pub const fn new(window_idx: WindowIdx, id: Id, rect: Rect) -> Self {
        Self {
            window_idx,
            id,
            focus_scope_id: Id::INVALID,
            item_flags: ItemFlags::NONE,
            layer: NavLayer::Main,
            rect,
            rect_rel: rect,
            selection_user_data: SELECTION_USER_DATA_INVALID,
        }
    }

    #[inline]
    pub const fn with_layer(mut self, layer: NavLayer) -> Self {
        self.layer = layer;
        self
    }

    #[inline]
    pub const fn with_item_flags(mut self, flags: ItemFlags) -> Self {
        self.item_flags = flags;
        self
    }

    #[inline]
    pub const fn with_focus_scope(mut self, scope_id: Id) -> Self {
        self.focus_scope_id = scope_id;
        self
    }

    #[inline]
    pub const fn with_rect_rel(mut self, rect_rel: Rect) -> Self {
        self.rect_rel = rect_rel;
        self
    }

    #[inline]
    pub const fn with_selection_user_data(mut self, data: i64) -> Self {
        self.selection_user_data = data;
        self
    }
}

/// Computed directional scoring metrics for one candidate against a reference rect.
///
/// Lower values win under Dear ImGui's lexicographic order:
/// `dist_box` -> `dist_center` -> `dist_axial`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScoreMetrics {
    /// Manhattan box distance including optional axial penalty:
    /// `|d_main_box| + d_orth_box + axial_penalty`.
    pub dist_box: f32,
    /// Pure unpenalized box Manhattan distance (`|dbx| + |dby|`).
    pub dist_box_raw: f32,
    /// Center-to-center Manhattan distance (`|dcx| + |dcy|`).
    pub dist_center: f32,
    /// Orthogonal tie-breaker: `d_orth_box` when strictly non-zero, otherwise
    /// the orthogonal center offset `d_orth_center`.
    pub dist_axial: f32,
    /// Extra penalty term added to `dist_box_raw` to form `dist_box`.
    pub axial_penalty: f32,
    /// Signed distance along the movement axis (positive = ahead of reference).
    pub d_main_box: f32,
    /// Non-negative distance perpendicular to the movement axis.
    pub d_orth_box: f32,
    /// `true` when the candidate overlaps the reference along the orthogonal axis.
    pub overlap_ortho: bool,
    /// Cardinal quadrant derived from the delta vector.
    pub quadrant: Direction,
}

impl NavScoreMetrics {
    /// Returns `true` if `self` strictly beats an existing [`NavMoveResult`]
    /// using Dear ImGui's `(dist_box, dist_center, dist_axial)` order.
    #[inline]
    pub fn is_better_than_result(&self, other: &NavMoveResult) -> bool {
        is_score_better(
            self.dist_box,
            self.dist_center,
            self.dist_axial,
            other.dist_box,
            other.dist_center,
            other.dist_axial,
        )
    }

    /// Returns `true` if `self` strictly beats `other`.
    #[inline]
    pub fn is_better_than(&self, other: &Self) -> bool {
        is_score_better(
            self.dist_box,
            self.dist_center,
            self.dist_axial,
            other.dist_box,
            other.dist_center,
            other.dist_axial,
        )
    }
}

/// Best candidate slot matching Dear ImGui's `ImGuiNavItemData`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavMoveResult {
    pub window_idx: WindowIdx,
    pub id: Id,
    pub focus_scope_id: Id,
    pub rect_rel: Rect,
    pub item_flags: ItemFlags,
    pub dist_box: f32,
    pub dist_center: f32,
    pub dist_axial: f32,
    pub selection_user_data: i64,
}

impl Default for NavMoveResult {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NavMoveResult {
    /// Constructs an empty result slot with all distances set to [`NAV_DIST_INIT`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            window_idx: WindowIdx::INVALID,
            id: Id::INVALID,
            focus_scope_id: Id::INVALID,
            rect_rel: Rect::ZERO,
            item_flags: ItemFlags::NONE,
            dist_box: NAV_DIST_INIT,
            dist_center: NAV_DIST_INIT,
            dist_axial: NAV_DIST_INIT,
            selection_user_data: SELECTION_USER_DATA_INVALID,
        }
    }

    /// Clears this slot back to its empty initial state (`ImGuiNavItemData::Clear`).
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` if a valid candidate has been stored in this slot.
    #[inline]
    pub const fn has_result(&self) -> bool {
        self.id.is_valid()
    }

    /// Converts the stored window-relative rect into absolute coordinates.
    #[inline]
    pub fn rect_abs(&self, window_pos: Vec2) -> Rect {
        self.rect_rel.translate(window_pos)
    }
}

/// Standalone directional navigation scoring state mirroring the `NavMove*`
/// fields of Dear ImGui's `ImGuiContext`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScoringState {
    pub nav_id: Id,
    pub nav_window_idx: WindowIdx,
    pub nav_layer: NavLayer,
    pub nav_move_dir: Direction,
    pub nav_move_dir_for_debug: Direction,
    pub nav_move_clip_dir: Direction,
    pub nav_move_flags: NavMoveFlags,
    /// Clipped reference rect (used for visible-set & cross-window scoring).
    pub nav_scoring_rect: Rect,
    /// Unclipped reference rect (used when scoring local items in `nav_window_idx`).
    pub nav_scoring_no_clip_rect: Rect,
    /// Visible clip rect (typically window inner clip rect) used for
    /// `ALSO_SCORE_VISIBLE_SET` and [`nav_clamp_rect_to_visible_area_for_move_dir`].
    pub visible_clip_rect: Rect,
    /// Bounds used by [`nav_move_request_wrap_around`] when wrapping fails.
    pub window_bounds: Rect,
    pub nav_move_scoring_items: bool,
    pub nav_move_result_local: NavMoveResult,
    pub nav_move_result_local_visible: NavMoveResult,
    pub nav_move_result_other: NavMoveResult,
    pub nav_just_moved_to_id: Id,
    pub nav_just_moved_to_focus_scope_id: Id,
    pub config: NavScoringConfig,
    /// Number of candidate items evaluated in the current request.
    pub scored_count: u32,
    /// Number of times a candidate improved a result slot in the current request.
    pub accepted_count: u32,
    /// Guard preventing repeated wrap-around passes for a single request.
    pub wrap_attempted: bool,
}

impl Default for NavScoringState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NavScoringState {
    /// Creates an idle scoring state using [`NavScoringConfig::pure_imgui`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            nav_id: Id::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            nav_layer: NavLayer::Main,
            nav_move_dir: Direction::None,
            nav_move_dir_for_debug: Direction::None,
            nav_move_clip_dir: Direction::None,
            nav_move_flags: NavMoveFlags::NONE,
            nav_scoring_rect: Rect::ZERO,
            nav_scoring_no_clip_rect: Rect::ZERO,
            visible_clip_rect: Rect::FULLSCREEN,
            window_bounds: Rect::ZERO,
            nav_move_scoring_items: false,
            nav_move_result_local: NavMoveResult::new(),
            nav_move_result_local_visible: NavMoveResult::new(),
            nav_move_result_other: NavMoveResult::new(),
            nav_just_moved_to_id: Id::INVALID,
            nav_just_moved_to_focus_scope_id: Id::INVALID,
            config: NavScoringConfig::pure_imgui(),
            scored_count: 0,
            accepted_count: 0,
            wrap_attempted: false,
        }
    }

    /// Clears all three result slots and diagnostic counters.
    #[inline]
    pub fn clear_results(&mut self) {
        self.nav_move_result_local.clear();
        self.nav_move_result_local_visible.clear();
        self.nav_move_result_other.clear();
        self.scored_count = 0;
        self.accepted_count = 0;
    }

    /// Begins a new directional navigation scoring pass.
    #[inline]
    pub fn begin_move_request(
        &mut self,
        nav_window_idx: WindowIdx,
        nav_id: Id,
        nav_layer: NavLayer,
        scoring_rect: Rect,
        dir: Direction,
        flags: NavMoveFlags,
    ) {
        self.begin_move_request_with_clip(
            nav_window_idx,
            nav_id,
            nav_layer,
            scoring_rect,
            self.visible_clip_rect,
            self.window_bounds,
            dir,
            flags,
        );
    }

    /// Begins a new directional navigation scoring pass with explicit visible
    /// clip rect and wrap bounds.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn begin_move_request_with_clip(
        &mut self,
        nav_window_idx: WindowIdx,
        nav_id: Id,
        nav_layer: NavLayer,
        scoring_rect: Rect,
        visible_clip_rect: Rect,
        window_bounds: Rect,
        dir: Direction,
        flags: NavMoveFlags,
    ) {
        self.nav_window_idx = nav_window_idx;
        self.nav_id = nav_id;
        self.nav_layer = nav_layer;
        self.nav_move_dir = dir;
        self.nav_move_dir_for_debug = dir;
        self.nav_move_clip_dir = dir;
        self.nav_move_flags = flags;
        self.visible_clip_rect = visible_clip_rect;
        self.window_bounds = window_bounds;
        self.nav_scoring_no_clip_rect = scoring_rect;
        self.nav_scoring_rect =
            nav_clamp_rect_to_visible_area_for_move_dir(dir, scoring_rect, visible_clip_rect);
        self.nav_move_scoring_items = dir != Direction::None;
        self.wrap_attempted = false;
        self.clear_results();
    }

    /// Returns `true` if any of the three result slots holds a valid candidate.
    #[inline]
    pub const fn has_any_result(&self) -> bool {
        self.nav_move_result_local.has_result()
            || self.nav_move_result_local_visible.has_result()
            || self.nav_move_result_other.has_result()
    }

    /// Selects the winning result slot according to Dear ImGui's precedence:
    /// `local_visible` (when `ALSO_SCORE_VISIBLE_SET`) -> `local` -> `other`.
    #[inline]
    pub fn pick_best_result(&self) -> (NavMoveResultKind, Option<&NavMoveResult>) {
        if self
            .nav_move_flags
            .contains(NavMoveFlags::ALSO_SCORE_VISIBLE_SET)
            && self.nav_move_result_local_visible.has_result()
        {
            (
                NavMoveResultKind::LocalVisible,
                Some(&self.nav_move_result_local_visible),
            )
        } else if self.nav_move_result_local.has_result() {
            (NavMoveResultKind::Local, Some(&self.nav_move_result_local))
        } else if self.nav_move_result_other.has_result() {
            (NavMoveResultKind::Other, Some(&self.nav_move_result_other))
        } else {
            (NavMoveResultKind::None, None)
        }
    }

    /// Finalizes the move request, updating `nav_id`, `nav_window_idx`, and
    /// `nav_just_moved_to_*` unless `DEBUG_NO_RESULT` is set.
    pub fn end_move_request(&mut self) -> NavMoveResultKind {
        self.nav_move_scoring_items = false;
        let (kind, best) = self.pick_best_result();
        if self.nav_move_flags.contains(NavMoveFlags::DEBUG_NO_RESULT) {
            return kind;
        }
        let target = best.map(|res| (res.window_idx, res.id, res.focus_scope_id));
        if let Some((new_win, new_id, new_scope)) = target {
            self.nav_window_idx = new_win;
            self.nav_id = new_id;
            self.nav_just_moved_to_id = new_id;
            self.nav_just_moved_to_focus_scope_id = new_scope;
        }
        self.nav_move_dir = Direction::None;
        self.nav_move_clip_dir = Direction::None;
        kind
    }

    /// Cancels any active move request and clears all transient scoring fields.
    #[inline]
    pub fn reset_move_request(&mut self) {
        self.nav_move_dir = Direction::None;
        self.nav_move_clip_dir = Direction::None;
        self.nav_move_flags = NavMoveFlags::NONE;
        self.nav_move_scoring_items = false;
        self.wrap_attempted = false;
        self.clear_results();
    }
}

// ---------------------------------------------------------------------------
// Core geometry & comparison helpers
// ---------------------------------------------------------------------------

#[inline]
fn is_score_better(
    a_box: f32,
    a_center: f32,
    a_axial: f32,
    b_box: f32,
    b_center: f32,
    b_axial: f32,
) -> bool {
    if a_box < b_box {
        true
    } else if a_box == b_box {
        if a_center < b_center {
            true
        } else if a_center == b_center {
            a_axial < b_axial
        } else {
            false
        }
    } else {
        false
    }
}

/// Signed distance between 1D intervals `[a0, a1]` and `[b0, b1]`, matching
/// Dear ImGui's `NavScoreItemDistInterval`.
///
/// - Returns `a1 - b0` (`< 0.0`) when `[a0, a1]` lies strictly before `[b0, b1]`.
/// - Returns `a0 - b1` (`> 0.0`) when `[a0, a1]` lies strictly after `[b0, b1]`.
/// - Returns `0.0` when the intervals touch or overlap.
#[inline]
pub fn nav_score_item_dist_interval(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    if a1 < b0 {
        a1 - b0
    } else if b1 < a0 {
        a0 - b1
    } else {
        0.0
    }
}

/// Classifies a signed 2D delta `(dx, dy)` into a cardinal quadrant (`+Y` down).
///
/// Uses `dx.abs() > dy.abs()` instead of squaring so large coordinates never
/// overflow `f32`. Exact 45-degree diagonals (`|dx| == |dy| > 0`) map
/// deterministically to `Up` / `Down`, and `(0.0, 0.0)` maps to [`Direction::None`].
#[inline]
pub fn nav_get_dir_quadrant_from_delta(dx: f32, dy: f32) -> Direction {
    let ax = dx.abs();
    let ay = dy.abs();
    if ax == 0.0 && ay == 0.0 {
        Direction::None
    } else if ax > ay {
        if dx > 0.0 {
            Direction::Right
        } else {
            Direction::Left
        }
    } else if dy > 0.0 {
        Direction::Down
    } else {
        Direction::Up
    }
}

/// Returns the opposite cardinal [`Direction`].
#[inline]
pub const fn nav_move_dir_opposite(dir: Direction) -> Direction {
    match dir {
        Direction::Left => Direction::Right,
        Direction::Right => Direction::Left,
        Direction::Up => Direction::Down,
        Direction::Down => Direction::Up,
        Direction::None => Direction::None,
    }
}

/// Returns the unit vector for `dir` (`+Y` down).
#[inline]
pub const fn nav_move_dir_unit_vec(dir: Direction) -> Vec2 {
    match dir {
        Direction::Left => Vec2::new(-1.0, 0.0),
        Direction::Right => Vec2::new(1.0, 0.0),
        Direction::Up => Vec2::new(0.0, -1.0),
        Direction::Down => Vec2::new(0.0, 1.0),
        Direction::None => Vec2::ZERO,
    }
}

/// Clamps `rect` to `clip_rect` only along the axis **perpendicular** to
/// `move_dir`, matching Dear ImGui's `NavClampRectToVisibleAreaForMoveDir`.
///
/// - For `Left` / `Right`: clamps `min.y` and `max.y` into `[clip_rect.min.y, clip_rect.max.y]`.
/// - For `Up` / `Down`: clamps `min.x` and `max.x` into `[clip_rect.min.x, clip_rect.max.x]`.
/// - For `None` or an inverted `clip_rect`: returns `rect` unchanged.
#[inline]
pub fn nav_clamp_rect_to_visible_area_for_move_dir(
    move_dir: Direction,
    mut rect: Rect,
    clip_rect: Rect,
) -> Rect {
    if clip_rect.is_inverted() {
        return rect;
    }
    match move_dir {
        Direction::Left | Direction::Right => {
            rect.min.y = rect.min.y.clamp(clip_rect.min.y, clip_rect.max.y);
            rect.max.y = rect.max.y.clamp(clip_rect.min.y, clip_rect.max.y);
        }
        Direction::Up | Direction::Down => {
            rect.min.x = rect.min.x.clamp(clip_rect.min.x, clip_rect.max.x);
            rect.max.x = rect.max.x.clamp(clip_rect.min.x, clip_rect.max.x);
        }
        Direction::None => {}
    }
    rect
}

/// Copies `cand` and its computed `metrics` into `result`, matching Dear ImGui's
/// `NavApplyItemToResult`.
#[inline]
pub fn nav_apply_item_to_result(
    result: &mut NavMoveResult,
    cand: &NavItemCandidate,
    metrics: &NavScoreMetrics,
) {
    result.window_idx = cand.window_idx;
    result.id = cand.id;
    result.focus_scope_id = cand.focus_scope_id;
    result.rect_rel = cand.rect_rel;
    result.item_flags = cand.item_flags;
    result.dist_box = metrics.dist_box;
    result.dist_center = metrics.dist_center;
    result.dist_axial = metrics.dist_axial;
    result.selection_user_data = cand.selection_user_data;
}

// ---------------------------------------------------------------------------
// Core scoring functions (ImGui::NavScoreItem)
// ---------------------------------------------------------------------------

/// Computes directional navigation metrics for candidate `cand` relative to
/// reference rect `curr` in direction `move_dir`.
///
/// Returns `None` if `move_dir` is `None`, either rect is inverted or non-finite,
/// or `cand` fails the quadrant / forward half-space check.
pub fn nav_compute_score(
    curr: Rect,
    cand: Rect,
    move_dir: Direction,
    config: &NavScoringConfig,
) -> Option<NavScoreMetrics> {
    if move_dir == Direction::None || curr.is_inverted() || cand.is_inverted() {
        return None;
    }

    let dbx = nav_score_item_dist_interval(cand.min.x, cand.max.x, curr.min.x, curr.max.x);
    let dby = nav_score_item_dist_interval(cand.min.y, cand.max.y, curr.min.y, curr.max.y);
    let curr_c = curr.center();
    let cand_c = cand.center();
    let dcx = cand_c.x - curr_c.x;
    let dcy = cand_c.y - curr_c.y;

    if !dbx.is_finite() || !dby.is_finite() || !dcx.is_finite() || !dcy.is_finite() {
        return None;
    }

    let (d_main_box, d_orth_box, d_main_center, d_orth_center) = match move_dir {
        Direction::Left => (-dbx, dby.abs(), -dcx, dcy.abs()),
        Direction::Right => (dbx, dby.abs(), dcx, dcy.abs()),
        Direction::Up => (-dby, dbx.abs(), -dcy, dcx.abs()),
        Direction::Down => (dby, dbx.abs(), dcy, dcx.abs()),
        Direction::None => return None,
    };

    let quadrant = if dbx != 0.0 || dby != 0.0 {
        nav_get_dir_quadrant_from_delta(dbx, dby)
    } else if config.allow_overlap_fallback {
        nav_get_dir_quadrant_from_delta(dcx, dcy)
    } else {
        return None;
    };

    if config.strict_quadrant {
        if quadrant != move_dir {
            return None;
        }
    } else {
        // Forward half-space: strictly ahead by box edge, or touching/overlapping
        // with center strictly ahead (respecting allow_overlap_fallback).
        let strictly_ahead = d_main_box > 0.0;
        let overlap_ahead = config.allow_overlap_fallback
            && d_main_box == 0.0
            && d_main_center > 0.0;
        if !strictly_ahead && !overlap_ahead {
            return None;
        }
    }

    let overlap_ortho = d_orth_box == 0.0;
    let dist_box_raw = d_main_box.abs() + d_orth_box;
    let axial_penalty = d_orth_box * config.effective_axial_penalty();
    let dist_box = dist_box_raw + axial_penalty;
    let dist_center = d_main_center.abs() + d_orth_center;
    let dist_axial = if d_orth_box > 0.0 {
        d_orth_box
    } else {
        d_orth_center
    };

    if !dist_box.is_finite()
        || !dist_box_raw.is_finite()
        || !dist_center.is_finite()
        || !dist_axial.is_finite()
    {
        return None;
    }

    Some(NavScoreMetrics {
        dist_box,
        dist_box_raw,
        dist_center,
        dist_axial,
        axial_penalty,
        d_main_box,
        d_orth_box,
        overlap_ortho,
        quadrant,
    })
}

/// Evaluates candidate `cand` into `state`, matching Dear ImGui's
/// `ImGui::NavScoreItem`.
///
/// Returns `true` if `cand` improved at least one result slot
/// (`nav_move_result_local`, `nav_move_result_local_visible`, or
/// `nav_move_result_other`).
pub fn nav_score_item(state: &mut NavScoringState, cand: &NavItemCandidate) -> bool {
    if !state.nav_move_scoring_items || state.nav_move_dir == Direction::None {
        return false;
    }
    if cand.layer != state.nav_layer {
        return false;
    }
    if !cand.id.is_valid() || cand.item_flags.contains(ItemFlags::NO_NAV) {
        return false;
    }
    if cand.id == state.nav_id
        && !state
            .nav_move_flags
            .contains(NavMoveFlags::ALLOW_CURRENT_NAV_ID)
    {
        return false;
    }
    if cand.rect.is_inverted() {
        return false;
    }

    state.scored_count = state.scored_count.saturating_add(1);

    let is_local = cand.window_idx == state.nav_window_idx;
    let dir = if state.nav_move_clip_dir != Direction::None {
        state.nav_move_clip_dir
    } else {
        state.nav_move_dir
    };

    if is_local {
        let local_ref = if !state.nav_scoring_no_clip_rect.is_inverted()
            && state.nav_scoring_no_clip_rect != Rect::ZERO
        {
            state.nav_scoring_no_clip_rect
        } else {
            state.nav_scoring_rect
        };

        let mut improved = false;
        if let Some(metrics) = nav_compute_score(local_ref, cand.rect, dir, &state.config) {
            if metrics.is_better_than_result(&state.nav_move_result_local) {
                nav_apply_item_to_result(&mut state.nav_move_result_local, cand, &metrics);
                improved = true;
            }
        }

        if state
            .nav_move_flags
            .contains(NavMoveFlags::ALSO_SCORE_VISIBLE_SET)
            && !state.visible_clip_rect.is_inverted()
            && cand.rect.overlaps(state.visible_clip_rect)
        {
            let vis_ref = nav_clamp_rect_to_visible_area_for_move_dir(
                dir,
                state.nav_scoring_rect,
                state.visible_clip_rect,
            );
            if let Some(vis_metrics) = nav_compute_score(vis_ref, cand.rect, dir, &state.config) {
                if vis_metrics.is_better_than_result(&state.nav_move_result_local_visible) {
                    nav_apply_item_to_result(
                        &mut state.nav_move_result_local_visible,
                        cand,
                        &vis_metrics,
                    );
                    improved = true;
                }
            }
        }

        if improved {
            state.accepted_count = state.accepted_count.saturating_add(1);
        }
        improved
    } else {
        let other_ref = nav_clamp_rect_to_visible_area_for_move_dir(
            dir,
            state.nav_scoring_rect,
            state.visible_clip_rect,
        );
        let Some(metrics) = nav_compute_score(other_ref, cand.rect, dir, &state.config) else {
            return false;
        };
        if metrics.is_better_than_result(&state.nav_move_result_other) {
            nav_apply_item_to_result(&mut state.nav_move_result_other, cand, &metrics);
            state.accepted_count = state.accepted_count.saturating_add(1);
            true
        } else {
            false
        }
    }
}

/// Scores an iterator of candidates into `state` and returns how many improved
/// a result slot. Zero heap allocations.
pub fn nav_score_item_batch<'a>(
    state: &mut NavScoringState,
    candidates: impl IntoIterator<Item = &'a NavItemCandidate>,
) -> usize {
    let mut improvements = 0usize;
    for cand in candidates {
        if nav_score_item(state, cand) {
            improvements += 1;
        }
    }
    improvements
}

// ---------------------------------------------------------------------------
// Wrap-around helpers (ImGui::NavMoveRequestTryWrapping)
// ---------------------------------------------------------------------------

/// Pure helper computing the wrapped scoring rect on the opposite side of
/// `wrap_bounds` for `LOOP_*` or `WRAP_*` navigation requests.
///
/// - For `NavWrapMode::Loop`: collapses the reference rect onto the opposite
///   edge of `wrap_bounds` along the movement axis, keeping the orthogonal span.
/// - For `NavWrapMode::Wrap`: collapses onto the opposite edge AND shifts the
///   orthogonal span by `step_size` (`y` for `WRAP_X`, `x` for `WRAP_Y`),
///   wrapping cleanly around `wrap_bounds` if the shift leaves the bounds.
///   A zero `step_size` component falls back to the reference rect's own extent.
///
/// Returns `None` if wrapping is disabled for `dir`, or if `wrap_bounds` or
/// `scoring_rect` is inverted / empty along the movement axis.
pub fn nav_compute_wrap_rect(
    scoring_rect: Rect,
    wrap_bounds: Rect,
    dir: Direction,
    flags: NavMoveFlags,
    step_size: Vec2,
) -> Option<Rect> {
    if wrap_bounds.is_inverted() || scoring_rect.is_inverted() {
        return None;
    }
    let mode = flags.wrap_mode_for_dir(dir);
    if mode == NavWrapMode::None {
        return None;
    }

    match dir {
        Direction::Left | Direction::Right if wrap_bounds.width() > 0.0 => {
            let x = if dir == Direction::Left {
                wrap_bounds.max.x
            } else {
                wrap_bounds.min.x
            };
            let mut y0 = scoring_rect.min.y;
            let mut y1 = scoring_rect.max.y;
            if mode == NavWrapMode::Wrap {
                let h = (y1 - y0).max(0.0);
                let step = if step_size.y.is_finite() && step_size.y.abs() > 0.0 {
                    step_size.y.abs()
                } else {
                    h
                };
                if dir == Direction::Right {
                    y0 += step;
                    y1 += step;
                    if (y0 + y1) * 0.5 > wrap_bounds.max.y && wrap_bounds.height() > 0.0 {
                        y0 = wrap_bounds.min.y;
                        y1 = y0 + h;
                    }
                } else {
                    y0 -= step;
                    y1 -= step;
                    if (y0 + y1) * 0.5 < wrap_bounds.min.y && wrap_bounds.height() > 0.0 {
                        y1 = wrap_bounds.max.y;
                        y0 = y1 - h;
                    }
                }
            }
            Some(Rect::from_coords(x, y0, x, y1))
        }
        Direction::Up | Direction::Down if wrap_bounds.height() > 0.0 => {
            let y = if dir == Direction::Up {
                wrap_bounds.max.y
            } else {
                wrap_bounds.min.y
            };
            let mut x0 = scoring_rect.min.x;
            let mut x1 = scoring_rect.max.x;
            if mode == NavWrapMode::Wrap {
                let w = (x1 - x0).max(0.0);
                let step = if step_size.x.is_finite() && step_size.x.abs() > 0.0 {
                    step_size.x.abs()
                } else {
                    w
                };
                if dir == Direction::Down {
                    x0 += step;
                    x1 += step;
                    if (x0 + x1) * 0.5 > wrap_bounds.max.x && wrap_bounds.width() > 0.0 {
                        x0 = wrap_bounds.min.x;
                        x1 = x0 + w;
                    }
                } else {
                    x0 -= step;
                    x1 -= step;
                    if (x0 + x1) * 0.5 < wrap_bounds.min.x && wrap_bounds.width() > 0.0 {
                        x1 = wrap_bounds.max.x;
                        x0 = x1 - w;
                    }
                }
            }
            Some(Rect::from_coords(x0, y, x1, y))
        }
        _ => None,
    }
}

/// Attempts to wrap a failed navigation move request around `wrap_bounds`,
/// matching Dear ImGui's `NavMoveRequestTryWrapping`.
///
/// When successful, updates `state.nav_scoring_rect`,
/// `state.nav_scoring_no_clip_rect`, marks `state.wrap_attempted = true`,
/// clears empty result slots/counters, and returns `Some(new_scoring_rect)` so
/// the caller can re-run [`nav_score_item`] over the candidate list.
///
/// Returns `None` if a result was already found, wrapping was already
/// attempted for this request, or wrapping is disabled for the move direction.
pub fn nav_move_request_wrap_around(
    state: &mut NavScoringState,
    wrap_bounds: Rect,
    step_size: Vec2,
) -> Option<Rect> {
    if state.wrap_attempted || state.has_any_result() || state.nav_move_dir == Direction::None {
        return None;
    }

    let base_rect = if !state.nav_scoring_no_clip_rect.is_inverted()
        && state.nav_scoring_no_clip_rect != Rect::ZERO
    {
        state.nav_scoring_no_clip_rect
    } else {
        state.nav_scoring_rect
    };

    let wrapped = nav_compute_wrap_rect(
        base_rect,
        wrap_bounds,
        state.nav_move_dir,
        state.nav_move_flags,
        step_size,
    )?;

    state.window_bounds = wrap_bounds;
    state.nav_scoring_no_clip_rect = wrapped;
    state.nav_scoring_rect = wrapped;
    state.nav_move_scoring_items = true;
    state.wrap_attempted = true;
    state.clear_results();
    Some(wrapped)
}

/// Convenience helper that runs a full scoring pass over `candidates` and, if
/// no result is found and wrapping flags are active, automatically wraps around
/// `wrap_bounds` and retries once.
pub fn nav_score_with_wrap(
    state: &mut NavScoringState,
    candidates: &[NavItemCandidate],
    wrap_bounds: Rect,
    step_size: Vec2,
) -> NavMoveResultKind {
    nav_score_item_batch(state, candidates);
    if !state.has_any_result() && nav_move_request_wrap_around(state, wrap_bounds, step_size).is_some()
    {
        nav_score_item_batch(state, candidates);
    }
    state.end_move_request()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_3x3() -> ([NavItemCandidate; 9], Rect) {
        let w = 100.0;
        let h = 30.0;
        let sx = 10.0;
        let sy = 8.0;
        let mut items = [NavItemCandidate::new(WindowIdx(0), Id(1), Rect::ZERO); 9];
        for r in 0..3 {
            for c in 0..3 {
                let x = c as f32 * (w + sx);
                let y = r as f32 * (h + sy);
                let idx = r * 3 + c;
                items[idx] = NavItemCandidate::new(
                    WindowIdx(0),
                    Id((idx + 1) as u32),
                    Rect::from_coords(x, y, x + w, y + h),
                );
            }
        }
        let bounds = Rect::from_coords(0.0, 0.0, 3.0 * w + 2.0 * sx, 3.0 * h + 2.0 * sy);
        (items, bounds)
    }

    #[test]
    fn dist_interval_signed_and_overlapping() {
        assert_eq!(nav_score_item_dist_interval(0.0, 10.0, 25.0, 40.0), -15.0);
        assert_eq!(nav_score_item_dist_interval(30.0, 45.0, 10.0, 20.0), 10.0);
        assert_eq!(nav_score_item_dist_interval(10.0, 20.0, 20.0, 30.0), 0.0);
        assert_eq!(nav_score_item_dist_interval(10.0, 25.0, 15.0, 30.0), 0.0);
        assert_eq!(nav_score_item_dist_interval(5.0, 50.0, 20.0, 30.0), 0.0);
    }

    #[test]
    fn quadrant_classification_and_overflow_safety() {
        assert_eq!(nav_get_dir_quadrant_from_delta(0.0, 0.0), Direction::None);
        assert_eq!(nav_get_dir_quadrant_from_delta(12.0, 3.0), Direction::Right);
        assert_eq!(nav_get_dir_quadrant_from_delta(-12.0, 3.0), Direction::Left);
        assert_eq!(nav_get_dir_quadrant_from_delta(3.0, 12.0), Direction::Down);
        assert_eq!(nav_get_dir_quadrant_from_delta(3.0, -12.0), Direction::Up);
        assert_eq!(nav_get_dir_quadrant_from_delta(10.0, 10.0), Direction::Down);
        assert_eq!(nav_get_dir_quadrant_from_delta(-10.0, -10.0), Direction::Up);
        assert_eq!(
            nav_get_dir_quadrant_from_delta(f32::MAX * 0.5, f32::MAX * 0.25),
            Direction::Right
        );
    }

    #[test]
    fn clamp_rect_only_clamps_perpendicular_axis() {
        let clip = Rect::from_coords(100.0, 200.0, 500.0, 400.0);
        let r = Rect::from_coords(10.0, 50.0, 60.0, 500.0);

        // Left/Right clamps Y only, leaving X untouched.
        assert_eq!(
            nav_clamp_rect_to_visible_area_for_move_dir(Direction::Right, r, clip),
            Rect::from_coords(10.0, 200.0, 60.0, 400.0)
        );
        // Up/Down clamps X only, leaving Y untouched.
        assert_eq!(
            nav_clamp_rect_to_visible_area_for_move_dir(Direction::Down, r, clip),
            Rect::from_coords(100.0, 50.0, 100.0, 500.0)
        );
        // None leaves rect unchanged.
        assert_eq!(
            nav_clamp_rect_to_visible_area_for_move_dir(Direction::None, r, clip),
            r
        );
        // Inverted clip leaves rect unchanged.
        let inverted = Rect::from_coords(500.0, 400.0, 100.0, 200.0);
        assert_eq!(
            nav_clamp_rect_to_visible_area_for_move_dir(Direction::Right, r, inverted),
            r
        );
    }

    #[test]
    fn grid_3x3_cardinal_scoring_from_center() {
        let (items, _) = grid_3x3();
        let center = items[4];
        let cases = [
            (Direction::Left, Id(4)),
            (Direction::Right, Id(6)),
            (Direction::Up, Id(2)),
            (Direction::Down, Id(8)),
        ];

        for (dir, expected) in cases {
            let mut state = NavScoringState::new();
            state.begin_move_request(
                WindowIdx(0),
                center.id,
                NavLayer::Main,
                center.rect,
                dir,
                NavMoveFlags::NONE,
            );
            nav_score_item_batch(&mut state, &items);
            let kind = state.end_move_request();
            assert_eq!(kind, NavMoveResultKind::Local);
            assert_eq!(state.nav_id, expected);
            assert_eq!(state.nav_just_moved_to_id, expected);
            assert_eq!(state.scored_count, 8); // excludes self
        }
    }

    #[test]
    fn axial_penalty_prefers_on_axis_item_over_closer_off_axis() {
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let on_axis = Rect::from_coords(150.0, 0.0, 250.0, 30.0); // d_main=50, d_orth=0
        let off_axis_gap = Rect::from_coords(110.0, 50.0, 210.0, 80.0); // d_main=10, d_orth=20

        // Half-space scoring without axial penalty: pure Manhattan picks off_axis_gap (30 < 50).
        let pure_hs = NavScoringConfig::pure_imgui().with_strict_quadrant(false);
        let m_on = nav_compute_score(curr, on_axis, Direction::Right, &pure_hs).unwrap();
        let m_off = nav_compute_score(curr, off_axis_gap, Direction::Right, &pure_hs).unwrap();
        assert_eq!(m_on.dist_box_raw, 50.0);
        assert_eq!(m_off.dist_box_raw, 30.0);
        assert!(m_off.is_better_than(&m_on));

        // With axial penalty = 2.0: off_axis_gap gets penalty 40 -> dist_box = 70 > 50, so on_axis wins!
        let penalized = pure_hs.with_axial_penalty(RECOMMENDED_AXIAL_PENALTY);
        let p_on = nav_compute_score(curr, on_axis, Direction::Right, &penalized).unwrap();
        let p_off = nav_compute_score(curr, off_axis_gap, Direction::Right, &penalized).unwrap();
        assert_eq!(p_on.dist_box, 50.0);
        assert_eq!(p_on.axial_penalty, 0.0);
        assert_eq!(p_off.axial_penalty, 40.0);
        assert_eq!(p_off.dist_box, 70.0);
        assert!(p_on.is_better_than(&p_off));
    }

    #[test]
    fn tie_breaking_box_center_axial() {
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let cfg = NavScoringConfig::pure_imgui();

        // Same dist_box (10), different dist_center.
        let aligned = Rect::from_coords(110.0, 0.0, 210.0, 30.0);
        let shifted = Rect::from_coords(110.0, 5.0, 210.0, 35.0);
        let sa = nav_compute_score(curr, aligned, Direction::Right, &cfg).unwrap();
        let ss = nav_compute_score(curr, shifted, Direction::Right, &cfg).unwrap();
        assert_eq!(sa.dist_box, ss.dist_box);
        assert!(sa.dist_center < ss.dist_center);
        assert!(sa.is_better_than(&ss));

        // Same dist_box (10) and dist_center (80), different dist_axial (0 vs 10).
        let on_axis = Rect::from_coords(110.0, 0.0, 150.0, 30.0);
        let off_axis = Rect::from_coords(110.0, 10.0, 130.0, 40.0);
        let s_on = nav_compute_score(curr, on_axis, Direction::Right, &cfg).unwrap();
        let s_off = nav_compute_score(curr, off_axis, Direction::Right, &cfg).unwrap();
        assert_eq!(s_on.dist_box, 10.0);
        assert_eq!(s_off.dist_box, 10.0);
        assert_eq!(s_on.dist_center, 80.0);
        assert_eq!(s_off.dist_center, 80.0);
        assert!(s_on.dist_axial < s_off.dist_axial);
        assert!(s_on.is_better_than(&s_off));
    }

    #[test]
    fn loop_x_and_loop_y_wrap_same_row_and_column() {
        let (items, bounds) = grid_3x3();

        // LOOP_X moving Right from (0, 2) [id=3] -> (0, 0) [id=1].
        let mut state = NavScoringState::new();
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[2].id,
            NavLayer::Main,
            items[2].rect,
            bounds,
            bounds,
            Direction::Right,
            NavMoveFlags::LOOP_X,
        );
        let kind = nav_score_with_wrap(&mut state, &items, bounds, Vec2::ZERO);
        assert_eq!(kind, NavMoveResultKind::Local);
        assert!(state.wrap_attempted);
        assert_eq!(state.nav_id, Id(1));

        // LOOP_Y moving Up from (0, 1) [id=2] -> (2, 1) [id=8].
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[1].id,
            NavLayer::Main,
            items[1].rect,
            bounds,
            bounds,
            Direction::Up,
            NavMoveFlags::LOOP_Y,
        );
        let kind = nav_score_with_wrap(&mut state, &items, bounds, Vec2::ZERO);
        assert_eq!(kind, NavMoveResultKind::Local);
        assert_eq!(state.nav_id, Id(8));
    }

    #[test]
    fn wrap_x_and_wrap_y_advance_rows_and_columns() {
        let (items, bounds) = grid_3x3();
        let step = Vec2::new(110.0, 38.0);

        // WRAP_X moving Right from end of row 0 [id=3] -> start of row 1 [id=4].
        let mut state = NavScoringState::new();
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[2].id,
            NavLayer::Main,
            items[2].rect,
            bounds,
            bounds,
            Direction::Right,
            NavMoveFlags::WRAP_X,
        );
        assert_eq!(
            nav_score_with_wrap(&mut state, &items, bounds, step),
            NavMoveResultKind::Local
        );
        assert_eq!(state.nav_id, Id(4));

        // WRAP_X moving Right from bottom-right [id=9] -> top-left [id=1].
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[8].id,
            NavLayer::Main,
            items[8].rect,
            bounds,
            bounds,
            Direction::Right,
            NavMoveFlags::WRAP_X,
        );
        assert_eq!(
            nav_score_with_wrap(&mut state, &items, bounds, step),
            NavMoveResultKind::Local
        );
        assert_eq!(state.nav_id, Id(1));

        // WRAP_Y moving Down from bottom of col 0 [id=7] -> top of col 1 [id=2].
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[6].id,
            NavLayer::Main,
            items[6].rect,
            bounds,
            bounds,
            Direction::Down,
            NavMoveFlags::WRAP_Y,
        );
        assert_eq!(
            nav_score_with_wrap(&mut state, &items, bounds, step),
            NavMoveResultKind::Local
        );
        assert_eq!(state.nav_id, Id(2));
    }

    #[test]
    fn filtering_layers_flags_visible_set_and_other_window() {
        let mut state = NavScoringState::new();
        let clip = Rect::from_coords(0.0, 60.0, 300.0, 160.0);
        state.begin_move_request_with_clip(
            WindowIdx(1),
            Id(10),
            NavLayer::Main,
            Rect::from_coords(0.0, 0.0, 100.0, 30.0),
            clip,
            clip,
            Direction::Down,
            NavMoveFlags::ALSO_SCORE_VISIBLE_SET,
        );

        let menu = NavItemCandidate::new(
            WindowIdx(1),
            Id(11),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        )
        .with_layer(NavLayer::Menu);
        assert!(!nav_score_item(&mut state, &menu));

        let no_nav = NavItemCandidate::new(
            WindowIdx(1),
            Id(12),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        )
        .with_item_flags(ItemFlags::NO_NAV);
        assert!(!nav_score_item(&mut state, &no_nav));

        let visible = NavItemCandidate::new(
            WindowIdx(1),
            Id(13),
            Rect::from_coords(0.0, 70.0, 100.0, 100.0),
        )
        .with_focus_scope(Id(99))
        .with_selection_user_data(42);
        assert!(nav_score_item(&mut state, &visible));

        let offscreen = NavItemCandidate::new(
            WindowIdx(1),
            Id(14),
            Rect::from_coords(0.0, 35.0, 100.0, 55.0),
        );
        assert!(nav_score_item(&mut state, &offscreen));

        let other = NavItemCandidate::new(
            WindowIdx(2),
            Id(20),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        );
        assert!(nav_score_item(&mut state, &other));

        assert_eq!(state.nav_move_result_local.id, Id(14));
        assert_eq!(state.nav_move_result_local_visible.id, Id(13));
        assert_eq!(state.nav_move_result_local_visible.selection_user_data, 42);
        assert_eq!(state.nav_move_result_other.id, Id(20));

        let (kind, best) = state.pick_best_result();
        assert_eq!(kind, NavMoveResultKind::LocalVisible);
        assert_eq!(best.map(|r| r.id), Some(Id(13)));
        assert_eq!(state.end_move_request(), NavMoveResultKind::LocalVisible);
        assert_eq!(state.nav_just_moved_to_focus_scope_id, Id(99));
    }

    #[test]
    fn wrap_refuses_second_attempt_and_skips_when_result_exists() {
        let (items, bounds) = grid_3x3();
        let mut state = NavScoringState::new();
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[2].id,
            NavLayer::Main,
            items[2].rect,
            bounds,
            bounds,
            Direction::Right,
            NavMoveFlags::LOOP_X,
        );
        assert!(nav_move_request_wrap_around(&mut state, bounds, Vec2::ZERO).is_some());
        assert!(nav_move_request_wrap_around(&mut state, bounds, Vec2::ZERO).is_none());

        // When a valid candidate is already found, wrap returns None.
        state.begin_move_request_with_clip(
            WindowIdx(0),
            items[0].id,
            NavLayer::Main,
            items[0].rect,
            bounds,
            bounds,
            Direction::Right,
            NavMoveFlags::LOOP_X,
        );
        nav_score_item_batch(&mut state, &items);
        assert!(state.has_any_result());
        assert!(nav_move_request_wrap_around(&mut state, bounds, Vec2::ZERO).is_none());
    }

    #[test]
    fn touching_edges_and_nan_guards() {
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let touching = Rect::from_coords(100.0, 0.0, 200.0, 30.0);
        let inverted = Rect::from_coords(20.0, 0.0, 10.0, 10.0);
        let nan_rect = Rect::from_coords(f32::NAN, 0.0, 10.0, 10.0);

        let no_fb = NavScoringConfig::pure_imgui().with_overlap_fallback(false);
        assert!(nav_compute_score(curr, touching, Direction::Right, &no_fb).is_none());

        let with_fb = NavScoringConfig::pure_imgui();
        let s = nav_compute_score(curr, touching, Direction::Right, &with_fb).unwrap();
        assert_eq!(s.dist_box, 0.0);
        assert_eq!(s.dist_center, 100.0);
        assert!(s.overlap_ortho);

        assert!(nav_compute_score(curr, inverted, Direction::Right, &with_fb).is_none());
        assert!(nav_compute_score(inverted, curr, Direction::Right, &with_fb).is_none());
        assert!(nav_compute_score(curr, nan_rect, Direction::Right, &with_fb).is_none());
        assert!(nav_compute_score(curr, curr, Direction::Right, &with_fb).is_none());
        assert!(nav_compute_score(curr, touching, Direction::None, &with_fb).is_none());
    }

    #[test]
    fn wrap_mode_precedence_and_helpers() {
        let both = NavMoveFlags::LOOP_X | NavMoveFlags::WRAP_X;
        assert_eq!(both.wrap_mode_for_dir(Direction::Left), NavWrapMode::Wrap);
        assert_eq!(both.wrap_mode_for_dir(Direction::Right), NavWrapMode::Wrap);
        assert_eq!(both.wrap_mode_for_dir(Direction::Up), NavWrapMode::None);
        assert!(both.has_loop_for_dir(Direction::Left));
        assert!(both.has_wrap_for_dir(Direction::Right));
        assert!(both.is_any_wrap());
        assert_eq!(nav_move_dir_opposite(Direction::Left), Direction::Right);
        assert_eq!(nav_move_dir_unit_vec(Direction::Down), Vec2::new(0.0, 1.0));
    }

    #[test]
    fn allow_current_nav_id_and_debug_no_result() {
        let mut state = NavScoringState::new();
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let shifted_self = NavItemCandidate::new(
            WindowIdx(0),
            Id(7),
            Rect::from_coords(120.0, 0.0, 220.0, 30.0),
        );

        // Without ALLOW_CURRENT_NAV_ID, matching ID is skipped.
        state.begin_move_request(
            WindowIdx(0),
            Id(7),
            NavLayer::Main,
            curr,
            Direction::Right,
            NavMoveFlags::NONE,
        );
        assert!(!nav_score_item(&mut state, &shifted_self));

        // With ALLOW_CURRENT_NAV_ID + DEBUG_NO_RESULT, slot is filled but nav_id stays intact.
        state.begin_move_request(
            WindowIdx(0),
            Id(7),
            NavLayer::Main,
            curr,
            Direction::Right,
            NavMoveFlags::ALLOW_CURRENT_NAV_ID | NavMoveFlags::DEBUG_NO_RESULT,
        );
        let other = NavItemCandidate::new(
            WindowIdx(0),
            Id(8),
            Rect::from_coords(110.0, 0.0, 210.0, 30.0),
        );
        assert!(nav_score_item(&mut state, &shifted_self));
        assert!(nav_score_item(&mut state, &other));
        assert_eq!(state.end_move_request(), NavMoveResultKind::Local);
        assert_eq!(state.nav_move_result_local.id, Id(8));
        assert_eq!(state.nav_id, Id(7));
        assert_eq!(state.nav_just_moved_to_id, Id::INVALID);
    }

    #[test]
    fn rect_rel_rect_abs_and_reset() {
        let mut state = NavScoringState::new();
        let win_pos = Vec2::new(100.0, 50.0);
        let rel = Rect::from_coords(10.0, 20.0, 60.0, 40.0);
        let abs = rel.translate(win_pos);
        let cand = NavItemCandidate::new(WindowIdx(0), Id(5), abs).with_rect_rel(rel);

        state.begin_move_request(
            WindowIdx(0),
            Id(1),
            NavLayer::Main,
            Rect::from_coords(0.0, 70.0, 50.0, 90.0),
            Direction::Right,
            NavMoveFlags::NONE,
        );
        assert!(nav_score_item(&mut state, &cand));
        assert_eq!(state.nav_move_result_local.rect_abs(win_pos), abs);
        assert_eq!(state.accepted_count, 1);

        state.reset_move_request();
        assert!(!state.nav_move_scoring_items);
        assert!(!state.has_any_result());
        assert_eq!(state.scored_count, 0);
        assert_eq!(state.accepted_count, 0);
    }

    #[test]
    fn wrap_bounds_invalid_and_sanitized_axial_penalty() {
        let bounds_inv = Rect::from_coords(100.0, 0.0, 0.0, 100.0);
        let r = Rect::from_coords(10.0, 10.0, 50.0, 40.0);
        assert_eq!(
            nav_compute_wrap_rect(r, bounds_inv, Direction::Right, NavMoveFlags::LOOP_X, Vec2::ZERO),
            None
        );

        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let cand = Rect::from_coords(110.0, 50.0, 210.0, 80.0);
        let neg_cfg = NavScoringConfig::pure_imgui()
            .with_strict_quadrant(false)
            .with_axial_penalty(-5.0);
        let nan_cfg = NavScoringConfig::pure_imgui()
            .with_strict_quadrant(false)
            .with_axial_penalty(f32::NAN);
        let m_neg = nav_compute_score(curr, cand, Direction::Right, &neg_cfg).unwrap();
        let m_nan = nav_compute_score(curr, cand, Direction::Right, &nan_cfg).unwrap();
        assert_eq!(m_neg.axial_penalty, 0.0);
        assert_eq!(m_nan.axial_penalty, 0.0);
        assert_eq!(m_neg.dist_box, 30.0);
        assert_eq!(m_nan.dist_box, 30.0);
    }
}

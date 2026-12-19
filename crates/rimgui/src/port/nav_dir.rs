// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! 2D directional keyboard / gamepad navigation scoring math.
//!
//! Pure safe Rust port of Dear ImGui's `NavScoreItem` scoring heuristic,
//! cardinal quadrant classification, interval distance helper, and wrapping
//! / viewport-clamping utilities. Zero heap allocations and zero external
//! dependencies.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{Direction, Id, ItemFlags, Rect, Vec2, WindowIdx};

/// Invalid selection user-data sentinel matching Dear ImGui's
/// `ImGuiSelectionUserData_Invalid`.
pub const SELECTION_USER_DATA_INVALID: i64 = -1;

// ---------------------------------------------------------------------------
// Flags & enums (ImGuiNavMoveFlags_, ImGuiNavLayer_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Navigation move request flags matching Dear ImGui's `ImGuiNavMoveFlags_`.
    pub struct NavMoveFlags(u32) {
        const NONE = 0;
        const LOOP_X = 1 << 0;
        const LOOP_Y = 1 << 1;
        const WRAP_X = 1 << 2;
        const WRAP_Y = 1 << 3;
        const WRAP_MASK = Self::LOOP_X.0
            | Self::LOOP_Y.0
            | Self::WRAP_X.0
            | Self::WRAP_Y.0;
        const ALLOW_CURRENT_NAV_ID = 1 << 4;
        const ALSO_SCORE_VISIBLE_SET = 1 << 5;
        const SCROLL_TO_EDGE_Y = 1 << 6;
        const FORWARDED = 1 << 7;
        const DEBUG_NO_RESULT = 1 << 8;
        const FOCUS_API = 1 << 9;
        const IS_TABBING = 1 << 10;
        const IS_PAGE_MOVE = 1 << 11;
        const ACTIVATE = 1 << 12;
        const NO_SELECT = 1 << 13;
        const NO_SET_NAV_CURSOR_VISIBLE = 1 << 14;
        const NO_CLEAR_ACTIVE_ID = 1 << 15;
    }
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

// ---------------------------------------------------------------------------
// Data structs (ImGuiNavItemData & scoring state)
// ---------------------------------------------------------------------------

/// Best navigation candidate recorded by [`nav_score_item`], matching Dear
/// ImGui's `ImGuiNavItemData` without raw window pointers.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavItemData {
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

impl Default for NavItemData {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NavItemData {
    /// Creates an empty candidate with all distances initialized to `f32::MAX`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            window_idx: WindowIdx::INVALID,
            id: Id::INVALID,
            focus_scope_id: Id::INVALID,
            rect_rel: Rect::ZERO,
            item_flags: ItemFlags::NONE,
            dist_box: f32::MAX,
            dist_center: f32::MAX,
            dist_axial: f32::MAX,
            selection_user_data: SELECTION_USER_DATA_INVALID,
        }
    }

    /// Resets the candidate slot, matching `ImGuiNavItemData::Clear`.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` if a valid candidate item has been recorded.
    #[inline]
    pub const fn has_result(&self) -> bool {
        self.id.is_valid()
    }

    /// Overwrites this slot with `cand` and its computed `score`.
    #[inline]
    pub fn apply_candidate(&mut self, cand: &NavScoreInput, score: NavScore) {
        self.window_idx = cand.window_idx;
        self.id = cand.id;
        self.focus_scope_id = cand.focus_scope_id;
        self.rect_rel = cand.rect_rel;
        self.item_flags = cand.item_flags;
        self.dist_box = score.dist_box;
        self.dist_center = score.dist_center;
        self.dist_axial = score.dist_axial;
        self.selection_user_data = cand.selection_user_data;
    }
}

/// Candidate item descriptor passed to [`nav_score_item`] and
/// [`nav_score_item_ex`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScoreInput {
    pub window_idx: WindowIdx,
    pub id: Id,
    pub focus_scope_id: Id,
    pub item_flags: ItemFlags,
    pub layer: NavLayer,
    /// Candidate bounding box in the scoring coordinate space.
    pub rect: Rect,
    /// Window-relative bounding box stored into [`NavItemData::rect_rel`].
    pub rect_rel: Rect,
    pub selection_user_data: i64,
}

impl NavScoreInput {
    /// Constructs a main-layer candidate whose `rect_rel` matches `rect`.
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
}

/// Computed 2D directional score for a single candidate relative to the
/// reference scoring rect. Lower distances win.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScore {
    /// L1 distance between nearest box edges (`|dbx| + |dby|`).
    pub dist_box: f32,
    /// L1 distance between rectangle centers (`|dcx| + |dcy|`).
    pub dist_center: f32,
    /// Orthogonal deviation used as the final tie-breaker: the orthogonal
    /// edge gap when non-zero, otherwise the orthogonal center offset.
    pub dist_axial: f32,
    /// `true` when the candidate overlaps the reference rect along the axis
    /// perpendicular to movement (same row for Left/Right, same column for
    /// Up/Down).
    pub overlap_ortho: bool,
    /// Classified cardinal quadrant matching the move direction.
    pub quadrant: Direction,
}

impl NavScore {
    /// Returns `true` if `self` strictly beats `other` using Dear ImGui's
    /// lexicographic priority: `dist_box` -> `dist_center` -> `dist_axial`.
    #[inline]
    pub fn is_better_than(&self, other: &NavItemData) -> bool {
        if self.dist_box < other.dist_box {
            true
        } else if self.dist_box == other.dist_box {
            if self.dist_center < other.dist_center {
                true
            } else if self.dist_center == other.dist_center {
                self.dist_axial < other.dist_axial
            } else {
                false
            }
        } else {
            false
        }
    }

    /// Returns `true` if `self` strictly beats another [`NavScore`].
    #[inline]
    pub fn is_better_than_score(&self, other: &Self) -> bool {
        if self.dist_box < other.dist_box {
            true
        } else if self.dist_box == other.dist_box {
            if self.dist_center < other.dist_center {
                true
            } else if self.dist_center == other.dist_center {
                self.dist_axial < other.dist_axial
            } else {
                false
            }
        } else {
            false
        }
    }
}

/// Standalone directional scoring state mirroring the navigation move fields
/// of Dear ImGui's `ImGuiContext`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NavScoreContext {
    pub nav_id: Id,
    pub nav_window_idx: WindowIdx,
    pub nav_layer: NavLayer,
    pub nav_move_dir: Direction,
    pub nav_move_clip_dir: Direction,
    pub nav_move_flags: NavMoveFlags,
    /// Clipped reference rect (typically clamped to the visible viewport).
    pub nav_scoring_rect: Rect,
    /// Unclipped reference rect used when scoring local items.
    pub nav_scoring_no_clip_rect: Rect,
    /// Visible clip rect used for `ALSO_SCORE_VISIBLE_SET`.
    pub clip_rect: Rect,
    pub nav_move_scoring_items: bool,
    pub nav_move_result_local: NavItemData,
    pub nav_move_result_local_visible: NavItemData,
    pub nav_move_result_other: NavItemData,
}

impl Default for NavScoreContext {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NavScoreContext {
    #[inline]
    pub const fn new() -> Self {
        Self {
            nav_id: Id::INVALID,
            nav_window_idx: WindowIdx::INVALID,
            nav_layer: NavLayer::Main,
            nav_move_dir: Direction::None,
            nav_move_clip_dir: Direction::None,
            nav_move_flags: NavMoveFlags::NONE,
            nav_scoring_rect: Rect::ZERO,
            nav_scoring_no_clip_rect: Rect::ZERO,
            clip_rect: Rect::FULLSCREEN,
            nav_move_scoring_items: false,
            nav_move_result_local: NavItemData::new(),
            nav_move_result_local_visible: NavItemData::new(),
            nav_move_result_other: NavItemData::new(),
        }
    }

    /// Clears all three result slots before starting a new scoring pass.
    #[inline]
    pub fn clear_results(&mut self) {
        self.nav_move_result_local.clear();
        self.nav_move_result_local_visible.clear();
        self.nav_move_result_other.clear();
    }

    /// Initializes a directional scoring pass from `nav_window_idx`, `nav_id`,
    /// `scoring_rect`, and `dir`.
    #[inline]
    pub fn begin_move(
        &mut self,
        nav_window_idx: WindowIdx,
        nav_id: Id,
        scoring_rect: Rect,
        dir: Direction,
        flags: NavMoveFlags,
    ) {
        self.nav_window_idx = nav_window_idx;
        self.nav_id = nav_id;
        self.nav_move_dir = dir;
        self.nav_move_clip_dir = dir;
        self.nav_move_flags = flags;
        self.nav_scoring_rect = scoring_rect;
        self.nav_scoring_no_clip_rect = scoring_rect;
        self.nav_move_scoring_items = dir != Direction::None;
        self.clear_results();
    }

    /// Returns the best local result, preferring the visible set when
    /// `ALSO_SCORE_VISIBLE_SET` is active and found a visible candidate.
    #[inline]
    pub fn best_local_result(&self) -> Option<&NavItemData> {
        if self
            .nav_move_flags
            .contains(NavMoveFlags::ALSO_SCORE_VISIBLE_SET)
            && self.nav_move_result_local_visible.has_result()
        {
            Some(&self.nav_move_result_local_visible)
        } else if self.nav_move_result_local.has_result() {
            Some(&self.nav_move_result_local)
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Core geometry & direction helpers
// ---------------------------------------------------------------------------

/// Signed distance between 1D intervals `[a0, a1]` and `[b0, b1]`, matching
/// Dear ImGui's `NavScoreItemDistInterval`.
///
/// - Returns `a1 - b0` (`< 0.0`) when `a` lies strictly before `b`.
/// - Returns `a0 - b1` (`> 0.0`) when `a` lies strictly after `b`.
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

/// Non-negative gap between 1D intervals `[a0, a1]` and `[b0, b1]` (`0.0` when
/// touching or overlapping).
#[inline]
pub fn nav_score_item_dist_interval_abs(a0: f32, a1: f32, b0: f32, b1: f32) -> f32 {
    nav_score_item_dist_interval(a0, a1, b0, b1).abs()
}

/// Classifies a signed 2D delta `(dx, dy)` into one of the four cardinal
/// quadrants (with `+Y` pointing down).
///
/// Matches Dear ImGui's `dx * dx > dy * dy` split without risking `f32`
/// squaring overflow: exact 45-degree diagonals (`|dx| == |dy| > 0`) map to
/// `Up` / `Down`, and `(0.0, 0.0)` maps to [`Direction::None`].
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

/// Returns the unit vector for a cardinal [`Direction`] (`+Y` down).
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

/// Returns `true` if `dir` is `Left` or `Right`.
#[inline]
pub const fn nav_move_dir_is_horizontal(dir: Direction) -> bool {
    matches!(dir, Direction::Left | Direction::Right)
}

/// Returns `true` if `dir` is `Up` or `Down`.
#[inline]
pub const fn nav_move_dir_is_vertical(dir: Direction) -> bool {
    matches!(dir, Direction::Up | Direction::Down)
}

/// Clamps a scoring rect inside `clip_rect` while preserving a valid
/// (non-inverted) degenerate edge rect when completely outside `clip_rect`.
#[inline]
pub fn nav_clamp_rect_for_move_dir(rect: Rect, clip_rect: Rect, _dir: Direction) -> Rect {
    if clip_rect.is_inverted() {
        return rect;
    }
    rect.clip_with_full(clip_rect)
}

/// Computes the wrapped scoring rect on the opposite side of `bounds` when the
/// matching `LOOP_*` / `WRAP_*` flag is enabled.
///
/// Returns `None` if wrapping is not enabled for `dir`, or if `bounds` is
/// inverted or empty along the movement axis.
#[inline]
pub fn nav_wrap_scoring_rect(
    scoring_rect: Rect,
    bounds: Rect,
    dir: Direction,
    flags: NavMoveFlags,
) -> Option<Rect> {
    if bounds.is_inverted() {
        return None;
    }
    let wrap_x = flags.intersects(NavMoveFlags::LOOP_X | NavMoveFlags::WRAP_X);
    let wrap_y = flags.intersects(NavMoveFlags::LOOP_Y | NavMoveFlags::WRAP_Y);
    match dir {
        Direction::Left if wrap_x && bounds.width() > 0.0 => {
            Some(scoring_rect.translate(Vec2::new(bounds.width(), 0.0)))
        }
        Direction::Right if wrap_x && bounds.width() > 0.0 => {
            Some(scoring_rect.translate(Vec2::new(-bounds.width(), 0.0)))
        }
        Direction::Up if wrap_y && bounds.height() > 0.0 => {
            Some(scoring_rect.translate(Vec2::new(0.0, bounds.height())))
        }
        Direction::Down if wrap_y && bounds.height() > 0.0 => {
            Some(scoring_rect.translate(Vec2::new(0.0, -bounds.height())))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Core scoring functions (ImGui::NavScoreItem)
// ---------------------------------------------------------------------------

/// Scores candidate rectangle `cand` relative to reference rectangle `curr`
/// for movement in `move_dir`, enabling center-delta fallback for touching or
/// overlapping boxes.
///
/// Returns `Some(NavScore)` when `cand` falls inside the cardinal quadrant of
/// `move_dir`, or `None` otherwise.
#[inline]
pub fn nav_score_item_rect(curr: Rect, cand: Rect, move_dir: Direction) -> Option<NavScore> {
    nav_score_item_rect_ex(curr, cand, move_dir, true)
}

/// Extended variant of [`nav_score_item_rect`].
///
/// When `allow_overlap_fallback` is `true`, candidates that touch or overlap
/// `curr` on both axes (`dbx == 0.0 && dby == 0.0`) fall back to the center
/// delta `(dcx, dcy)` for quadrant classification (matching Dear ImGui's
/// handling of zero-gap tables and overlapping widgets). When `false`, those
/// candidates return `None`.
pub fn nav_score_item_rect_ex(
    curr: Rect,
    cand: Rect,
    move_dir: Direction,
    allow_overlap_fallback: bool,
) -> Option<NavScore> {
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

    let quadrant = if dbx != 0.0 || dby != 0.0 {
        nav_get_dir_quadrant_from_delta(dbx, dby)
    } else if allow_overlap_fallback {
        nav_get_dir_quadrant_from_delta(dcx, dcy)
    } else {
        return None;
    };

    if quadrant != move_dir {
        return None;
    }

    let (d_main_box, d_orth_box, d_main_center, d_orth_center) = match move_dir {
        Direction::Left => (-dbx, dby.abs(), -dcx, dcy.abs()),
        Direction::Right => (dbx, dby.abs(), dcx, dcy.abs()),
        Direction::Up => (-dby, dbx.abs(), -dcy, dcx.abs()),
        Direction::Down => (dby, dbx.abs(), dcy, dcx.abs()),
        Direction::None => return None,
    };

    let overlap_ortho = d_orth_box == 0.0;
    let dist_box = d_main_box.abs() + d_orth_box;
    let dist_center = d_main_center.abs() + d_orth_center;
    let dist_axial = if d_orth_box > 0.0 {
        d_orth_box
    } else {
        d_orth_center
    };

    if !dist_box.is_finite() || !dist_center.is_finite() || !dist_axial.is_finite() {
        return None;
    }

    Some(NavScore {
        dist_box,
        dist_center,
        dist_axial,
        overlap_ortho,
        quadrant,
    })
}

/// Scores `cand` into `ctx`, matching Dear ImGui's `ImGui::NavScoreItem`.
///
/// Returns `true` if `cand` improved at least one result slot
/// (`nav_move_result_local`, `nav_move_result_local_visible`, or
/// `nav_move_result_other`).
#[inline]
pub fn nav_score_item(ctx: &mut NavScoreContext, cand: &NavScoreInput) -> bool {
    nav_score_item_ex(ctx, cand, true)
}

/// Extended variant of [`nav_score_item`] exposing `allow_overlap_fallback`.
pub fn nav_score_item_ex(
    ctx: &mut NavScoreContext,
    cand: &NavScoreInput,
    allow_overlap_fallback: bool,
) -> bool {
    if !ctx.nav_move_scoring_items || ctx.nav_move_dir == Direction::None {
        return false;
    }
    if cand.layer != ctx.nav_layer {
        return false;
    }
    if !cand.id.is_valid() || cand.item_flags.contains(ItemFlags::NO_NAV) {
        return false;
    }
    if cand.id == ctx.nav_id && !ctx.nav_move_flags.contains(NavMoveFlags::ALLOW_CURRENT_NAV_ID) {
        return false;
    }
    if cand.rect.is_inverted() {
        return false;
    }

    let is_local = cand.window_idx == ctx.nav_window_idx;
    let dir = if ctx.nav_move_clip_dir != Direction::None {
        ctx.nav_move_clip_dir
    } else {
        ctx.nav_move_dir
    };

    if is_local {
        let ref_rect = if !ctx.nav_scoring_no_clip_rect.is_inverted()
            && ctx.nav_scoring_no_clip_rect != Rect::ZERO
        {
            ctx.nav_scoring_no_clip_rect
        } else {
            ctx.nav_scoring_rect
        };

        let mut improved = false;
        if let Some(score) = nav_score_item_rect_ex(ref_rect, cand.rect, dir, allow_overlap_fallback)
            && score.is_better_than(&ctx.nav_move_result_local)
        {
            ctx.nav_move_result_local.apply_candidate(cand, score);
            improved = true;
        }

        if ctx
            .nav_move_flags
            .contains(NavMoveFlags::ALSO_SCORE_VISIBLE_SET)
            && !ctx.clip_rect.is_inverted()
            && cand.rect.overlaps(ctx.clip_rect)
            && let Some(vis_score) = nav_score_item_rect_ex(
                ctx.nav_scoring_rect,
                cand.rect,
                dir,
                allow_overlap_fallback,
            )
            && vis_score.is_better_than(&ctx.nav_move_result_local_visible)
        {
            ctx.nav_move_result_local_visible
                .apply_candidate(cand, vis_score);
            improved = true;
        }

        improved
    } else {
        let Some(score) =
            nav_score_item_rect_ex(ctx.nav_scoring_rect, cand.rect, dir, allow_overlap_fallback)
        else {
            return false;
        };
        if score.is_better_than(&ctx.nav_move_result_other) {
            ctx.nav_move_result_other.apply_candidate(cand, score);
            true
        } else {
            false
        }
    }
}

/// Evaluates an iterator of candidates against `curr` in `move_dir` and
/// returns the winning `(Id, NavScore)`, skipping `skip_id`, invalid IDs, and
/// `ItemFlags::NO_NAV` items. Zero heap allocations.
pub fn nav_score_candidates<'a>(
    curr: Rect,
    move_dir: Direction,
    candidates: impl IntoIterator<Item = &'a NavScoreInput>,
    skip_id: Id,
) -> Option<(Id, NavScore)> {
    let mut best: Option<(Id, NavScore)> = None;
    for cand in candidates {
        if !cand.id.is_valid()
            || cand.id == skip_id
            || cand.item_flags.contains(ItemFlags::NO_NAV)
        {
            continue;
        }
        let Some(score) = nav_score_item_rect(curr, cand.rect, move_dir) else {
            continue;
        };
        match best {
            Some((_, prev)) if !score.is_better_than_score(&prev) => {}
            _ => best = Some((cand.id, score)),
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_item(row: usize, col: usize, id: u32) -> NavScoreInput {
        let w = 100.0;
        let h = 30.0;
        let sx = 8.0;
        let sy = 4.0;
        let x = col as f32 * (w + sx);
        let y = row as f32 * (h + sy);
        NavScoreInput::new(WindowIdx(0), Id(id), Rect::from_coords(x, y, x + w, y + h))
    }

    #[test]
    fn dist_interval_signs_and_overlap() {
        // Strictly before -> negative gap.
        assert_eq!(nav_score_item_dist_interval(0.0, 10.0, 25.0, 40.0), -15.0);
        assert_eq!(
            nav_score_item_dist_interval_abs(0.0, 10.0, 25.0, 40.0),
            15.0
        );
        // Strictly after -> positive gap.
        assert_eq!(nav_score_item_dist_interval(30.0, 50.0, 10.0, 20.0), 10.0);
        // Touching or overlapping -> 0.0.
        assert_eq!(nav_score_item_dist_interval(10.0, 20.0, 20.0, 30.0), 0.0);
        assert_eq!(nav_score_item_dist_interval(10.0, 25.0, 20.0, 30.0), 0.0);
        assert_eq!(nav_score_item_dist_interval(0.0, 100.0, 20.0, 30.0), 0.0);
    }

    #[test]
    fn quadrant_classification_and_diagonals() {
        assert_eq!(nav_get_dir_quadrant_from_delta(0.0, 0.0), Direction::None);
        assert_eq!(nav_get_dir_quadrant_from_delta(10.0, 2.0), Direction::Right);
        assert_eq!(nav_get_dir_quadrant_from_delta(-10.0, 2.0), Direction::Left);
        assert_eq!(nav_get_dir_quadrant_from_delta(2.0, 10.0), Direction::Down);
        assert_eq!(nav_get_dir_quadrant_from_delta(2.0, -10.0), Direction::Up);
        // Exact 45-degree diagonals map deterministically to Up / Down.
        assert_eq!(nav_get_dir_quadrant_from_delta(10.0, 10.0), Direction::Down);
        assert_eq!(nav_get_dir_quadrant_from_delta(-10.0, -10.0), Direction::Up);
        // Huge coordinates must not overflow (no squaring).
        assert_eq!(
            nav_get_dir_quadrant_from_delta(f32::MAX * 0.5, f32::MAX * 0.25),
            Direction::Right
        );
    }

    #[test]
    fn grid_3x3_cardinal_moves() {
        let mut items = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                items.push(grid_item(r, c, (r * 3 + c + 1) as u32));
            }
        }
        // Center item is (1, 1), id = 5.
        let curr = items[4].rect;
        let skip = items[4].id;

        assert_eq!(
            nav_score_candidates(curr, Direction::Left, &items, skip).map(|(id, _)| id),
            Some(Id(4))
        );
        assert_eq!(
            nav_score_candidates(curr, Direction::Right, &items, skip).map(|(id, _)| id),
            Some(Id(6))
        );
        assert_eq!(
            nav_score_candidates(curr, Direction::Up, &items, skip).map(|(id, _)| id),
            Some(Id(2))
        );
        assert_eq!(
            nav_score_candidates(curr, Direction::Down, &items, skip).map(|(id, _)| id),
            Some(Id(8))
        );
    }

    #[test]
    fn rejects_wrong_quadrant_even_when_target_missing() {
        let curr = grid_item(1, 1, 5);
        // Only (2, 0) exists: dx = -8, dy = +4 -> Left quadrant, not Down.
        let bottom_left = grid_item(2, 0, 7);
        assert!(nav_score_item_rect(curr.rect, bottom_left.rect, Direction::Down).is_none());
        assert!(nav_score_item_rect(curr.rect, bottom_left.rect, Direction::Left).is_some());
    }

    #[test]
    fn touching_edges_and_overlap_fallback() {
        // Zero-gap table cells.
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0);
        let right = Rect::from_coords(100.0, 0.0, 200.0, 30.0);
        let below = Rect::from_coords(0.0, 30.0, 100.0, 60.0);

        // Fallback disabled rejects touching/overlapping rects.
        assert!(nav_score_item_rect_ex(curr, right, Direction::Right, false).is_none());

        // Fallback enabled uses center delta.
        let sr = nav_score_item_rect(curr, right, Direction::Right).unwrap();
        assert_eq!(sr.dist_box, 0.0);
        assert_eq!(sr.dist_center, 100.0);
        assert_eq!(sr.dist_axial, 0.0);
        assert!(sr.overlap_ortho);

        let sd = nav_score_item_rect(curr, below, Direction::Down).unwrap();
        assert_eq!(sd.dist_box, 0.0);
        assert_eq!(sd.dist_center, 30.0);
        assert_eq!(sd.dist_axial, 0.0);
        assert!(sd.overlap_ortho);

        // Identical rect has zero center delta and is rejected.
        assert!(nav_score_item_rect(curr, curr, Direction::Right).is_none());
    }

    #[test]
    fn tie_breaking_box_then_center_then_axial() {
        let curr = Rect::from_coords(0.0, 0.0, 100.0, 30.0); // center (50, 15)

        // Same dist_box (10), different dist_center (110 vs 114).
        let aligned = Rect::from_coords(110.0, 0.0, 210.0, 30.0);
        let shifted = Rect::from_coords(110.0, 4.0, 210.0, 34.0);
        let s_aligned = nav_score_item_rect(curr, aligned, Direction::Right).unwrap();
        let s_shifted = nav_score_item_rect(curr, shifted, Direction::Right).unwrap();
        assert_eq!(s_aligned.dist_box, s_shifted.dist_box);
        assert!(s_aligned.dist_center < s_shifted.dist_center);
        assert!(s_aligned.is_better_than_score(&s_shifted));

        // Same dist_box (10) AND same dist_center (80), different dist_axial (0 vs 10).
        let on_axis = Rect::from_coords(110.0, 0.0, 150.0, 30.0); // center (130, 15)
        let off_axis = Rect::from_coords(110.0, 10.0, 130.0, 40.0); // center (120, 25)
        let s_on = nav_score_item_rect(curr, on_axis, Direction::Right).unwrap();
        let s_off = nav_score_item_rect(curr, off_axis, Direction::Right).unwrap();
        assert_eq!(s_on.dist_box, 10.0);
        assert_eq!(s_off.dist_box, 10.0);
        assert_eq!(s_on.dist_center, 80.0);
        assert_eq!(s_off.dist_center, 80.0);
        assert!(s_on.dist_axial < s_off.dist_axial);
        assert!(s_on.is_better_than_score(&s_off));
    }

    #[test]
    fn wide_parent_to_centered_child() {
        let slider = Rect::from_coords(0.0, 0.0, 300.0, 30.0); // center (150, 15)
        let left_btn = Rect::from_coords(10.0, 40.0, 60.0, 70.0); // center (35, 55)
        let mid_btn = Rect::from_coords(130.0, 40.0, 170.0, 70.0); // center (150, 55)

        let sl = nav_score_item_rect(slider, left_btn, Direction::Down).unwrap();
        let sm = nav_score_item_rect(slider, mid_btn, Direction::Down).unwrap();
        assert_eq!(sl.dist_box, 10.0);
        assert_eq!(sm.dist_box, 10.0);
        assert!(sm.is_better_than_score(&sl));
    }

    #[test]
    fn context_routing_layer_and_visible_set() {
        let mut ctx = NavScoreContext::new();
        ctx.clip_rect = Rect::from_coords(0.0, 0.0, 400.0, 100.0);
        ctx.begin_move(
            WindowIdx(1),
            Id(10),
            Rect::from_coords(0.0, 0.0, 100.0, 30.0),
            Direction::Down,
            NavMoveFlags::ALSO_SCORE_VISIBLE_SET,
        );

        // Wrong layer ignored.
        let mut menu_item = NavScoreInput::new(
            WindowIdx(1),
            Id(11),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        );
        menu_item.layer = NavLayer::Menu;
        assert!(!nav_score_item(&mut ctx, &menu_item));

        // NO_NAV item ignored.
        let mut no_nav = NavScoreInput::new(
            WindowIdx(1),
            Id(12),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        );
        no_nav.item_flags = ItemFlags::NO_NAV;
        assert!(!nav_score_item(&mut ctx, &no_nav));

        // Self skipped without ALLOW_CURRENT_NAV_ID.
        let self_item = NavScoreInput::new(
            WindowIdx(1),
            Id(10),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        );
        assert!(!nav_score_item(&mut ctx, &self_item));

        // Visible local item populates both local and local_visible.
        ctx.clip_rect = Rect::from_coords(0.0, 60.0, 400.0, 160.0);
        let visible = NavScoreInput::new(
            WindowIdx(1),
            Id(13),
            Rect::from_coords(0.0, 65.0, 100.0, 95.0),
        );
        assert!(nav_score_item(&mut ctx, &visible));
        assert_eq!(ctx.nav_move_result_local.id, Id(13));
        assert_eq!(ctx.nav_move_result_local_visible.id, Id(13));

        // Closer off-screen item beats local, while local_visible stays at Id(13).
        let offscreen = NavScoreInput::new(
            WindowIdx(1),
            Id(14),
            Rect::from_coords(0.0, 35.0, 100.0, 55.0),
        );
        assert!(nav_score_item(&mut ctx, &offscreen));
        assert_eq!(ctx.nav_move_result_local.id, Id(14));
        assert_eq!(ctx.nav_move_result_local_visible.id, Id(13));

        // Other window routes into nav_move_result_other.
        let other = NavScoreInput::new(
            WindowIdx(2),
            Id(20),
            Rect::from_coords(0.0, 40.0, 100.0, 70.0),
        );
        assert!(nav_score_item(&mut ctx, &other));
        assert_eq!(ctx.nav_move_result_other.id, Id(20));
        assert_eq!(ctx.best_local_result().map(|r| r.id), Some(Id(13)));
    }

    #[test]
    fn guards_nan_and_inverted_rects() {
        let valid = Rect::from_coords(0.0, 0.0, 10.0, 10.0);
        let inverted = Rect::from_coords(20.0, 0.0, 10.0, 10.0);
        let nan_rect = Rect::from_coords(f32::NAN, 0.0, 10.0, 10.0);

        assert!(nav_score_item_rect(valid, inverted, Direction::Right).is_none());
        assert!(nav_score_item_rect(inverted, valid, Direction::Right).is_none());
        assert!(nav_score_item_rect(valid, nan_rect, Direction::Right).is_none());
        assert!(nav_score_item_rect(valid, valid, Direction::None).is_none());
    }

    #[test]
    fn wrap_and_clamp_helpers() {
        let bounds = Rect::from_coords(0.0, 0.0, 300.0, 200.0);
        let r = Rect::from_coords(10.0, 10.0, 50.0, 40.0);

        assert_eq!(
            nav_wrap_scoring_rect(r, bounds, Direction::Left, NavMoveFlags::NONE),
            None
        );
        assert_eq!(
            nav_wrap_scoring_rect(r, bounds, Direction::Left, NavMoveFlags::LOOP_X),
            Some(Rect::from_coords(310.0, 10.0, 350.0, 40.0))
        );
        assert_eq!(
            nav_wrap_scoring_rect(r, bounds, Direction::Down, NavMoveFlags::WRAP_Y),
            Some(Rect::from_coords(10.0, -190.0, 50.0, -160.0))
        );

        let tall = Rect::from_coords(20.0, -50.0, 80.0, 250.0);
        let clamped = nav_clamp_rect_for_move_dir(tall, bounds, Direction::Right);
        assert_eq!(clamped, Rect::from_coords(20.0, 0.0, 80.0, 200.0));

        assert_eq!(nav_move_dir_opposite(Direction::Left), Direction::Right);
        assert_eq!(nav_move_dir_opposite(Direction::Up), Direction::Down);
        assert!(nav_move_dir_is_horizontal(Direction::Left));
        assert!(nav_move_dir_is_vertical(Direction::Down));
        assert_eq!(nav_move_dir_unit_vec(Direction::Up), Vec2::new(0.0, -1.0));
    }
}

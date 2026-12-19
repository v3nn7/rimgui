// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended Dear ImGui table sorting toolkit: tri-state direction cycling,
//! Shift-click multi-column rank promotion/demotion, stable multi-key and
//! natural alphanumeric comparators, and sort-rank badge drawing on
//! [`DrawList`].
//!
//! Modeled 1:1 after Dear ImGui's `imgui_tables.cpp` sorting model
//! (`ImGuiTableSortSpecs`, `ImGuiTableColumnSortSpecs`,
//! `TableGetColumnNextSortDirection`, `TableSetColumnSortDirection`,
//! `TableFixFlags`, and header sort indicator rendering).
//!
//! All comparison helpers and hot-path badge formatting routines are pure Rust
//! with zero heap allocations and zero `unsafe`.

use core::cmp::Ordering;

use crate::draw::{DrawList, FontAtlas};
use crate::tables::{
    SortDirection, Table, TableColumn, TableColumnFlags, TableColumnSortSpec, TableFlags,
    TableSortSpecs,
};
use crate::types::{DrawFlags, IM_COL32_A_MASK, Id, Rect, Vec2, im_col32};

/// Default soft cap on simultaneous multi-sort keys when constructing a
/// bounded [`MultiSortState`].
pub const DEFAULT_MAX_SORT_SPECS: usize = 8;

/// Default half-size (radius) in pixels for header sort triangles.
pub const DEFAULT_SORT_ARROW_RADIUS: f32 = 3.5;

/// Default radius in pixels for circular sort-rank badges.
pub const DEFAULT_SORT_BADGE_RADIUS: f32 = 6.0;

/// Default horizontal gap in pixels between a sort arrow and its rank badge.
pub const DEFAULT_SORT_BADGE_GAP: f32 = 3.0;

/// Default horizontal text padding inside pill/square rank badges.
pub const DEFAULT_SORT_BADGE_PADDING_X: f32 = 4.0;

/// Default border thickness in pixels for sort-rank badges.
pub const DEFAULT_SORT_BADGE_BORDER_THICKNESS: f32 = 1.0;

/// Default corner rounding for [`SortBadgeShape::RoundedRect`] badges.
pub const DEFAULT_SORT_BADGE_ROUNDING: f32 = 3.0;

// ---------------------------------------------------------------------------
// Sort direction cycling configuration & helpers
// ---------------------------------------------------------------------------

/// Per-column and table-level flags that govern how clicking cycles through
/// [`SortDirection`] values.
///
/// Mirrors Dear ImGui's `SortDirectionsAvailList` / `SortDirectionsAvailCount`
/// construction in `TableGetColumnNextSortDirection` and
/// `TableSetupColumn`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SortCycleConfig {
    /// Whether `SortDirection::None` participates as a third state in the
    /// click cycle (`TableFlags::SORT_TRISTATE`).
    pub tristate: bool,
    /// Whether the first click prefers `Descending` instead of `Ascending`
    /// (`TableColumnFlags::PREFER_SORT_DESCENDING`).
    pub prefer_descending: bool,
    /// Disallow `SortDirection::Ascending`
    /// (`TableColumnFlags::NO_SORT_ASCENDING`).
    pub no_sort_ascending: bool,
    /// Disallow `SortDirection::Descending`
    /// (`TableColumnFlags::NO_SORT_DESCENDING`).
    pub no_sort_descending: bool,
    /// Disable sorting entirely for this column (`TableColumnFlags::NO_SORT`
    /// or missing `TableFlags::SORTABLE`).
    pub no_sort: bool,
}

impl SortCycleConfig {
    /// Standard bi-state ascending-first cycle (`None -> Asc -> Desc -> Asc`).
    #[inline]
    pub const fn bistate() -> Self {
        Self {
            tristate: false,
            prefer_descending: false,
            no_sort_ascending: false,
            no_sort_descending: false,
            no_sort: false,
        }
    }

    /// Standard tri-state ascending-first cycle
    /// (`None -> Asc -> Desc -> None`).
    #[inline]
    pub const fn tristate() -> Self {
        Self {
            tristate: true,
            prefer_descending: false,
            no_sort_ascending: false,
            no_sort_descending: false,
            no_sort: false,
        }
    }

    /// Standard descending-first cycle (`tristate` selectable).
    #[inline]
    pub const fn prefer_descending(tristate: bool) -> Self {
        Self {
            tristate,
            prefer_descending: true,
            no_sort_ascending: false,
            no_sort_descending: false,
            no_sort: false,
        }
    }

    /// Builds a cycle configuration directly from `rimgui` table and column
    /// flags, matching Dear ImGui's flag precedence rules.
    #[inline]
    pub const fn from_flags(table_flags: TableFlags, col_flags: TableColumnFlags) -> Self {
        let sortable = table_flags.contains(TableFlags::SORTABLE);
        let no_sort = !sortable || col_flags.contains(TableColumnFlags::NO_SORT);
        let tristate = table_flags.contains(TableFlags::SORT_TRISTATE);
        let prefer_descending = col_flags.contains(TableColumnFlags::PREFER_SORT_DESCENDING)
            && !col_flags.contains(TableColumnFlags::PREFER_SORT_ASCENDING);
        let no_sort_ascending = col_flags.contains(TableColumnFlags::NO_SORT_ASCENDING);
        let no_sort_descending = col_flags.contains(TableColumnFlags::NO_SORT_DESCENDING);
        Self {
            tristate,
            prefer_descending,
            no_sort_ascending,
            no_sort_descending,
            no_sort,
        }
    }

    /// Returns `true` when `SortDirection::Ascending` is permitted.
    #[inline]
    pub const fn allows_ascending(self) -> bool {
        !self.no_sort && !self.no_sort_ascending
    }

    /// Returns `true` when `SortDirection::Descending` is permitted.
    #[inline]
    pub const fn allows_descending(self) -> bool {
        !self.no_sort && !self.no_sort_descending
    }

    /// Returns `true` when at least one non-`None` sort direction is allowed.
    #[inline]
    pub const fn can_sort(self) -> bool {
        self.allows_ascending() || self.allows_descending()
    }

    /// Builds the ordered cycle list matching Dear ImGui's
    /// `SortDirectionsAvailList` with zero heap allocations.
    ///
    /// The returned tuple is `(list, count)` where only `list[..count]` is
    /// valid.
    #[inline]
    pub const fn avail_directions(self) -> ([SortDirection; 3], usize) {
        if !self.can_sort() {
            return ([SortDirection::None; 3], 0);
        }

        let mut list = [SortDirection::None; 3];
        let mut count = 0_usize;

        let asc = self.allows_ascending();
        let desc = self.allows_descending();

        if self.prefer_descending {
            if desc {
                list[count] = SortDirection::Descending;
                count += 1;
            }
            if asc {
                list[count] = SortDirection::Ascending;
                count += 1;
            }
        } else {
            if asc {
                list[count] = SortDirection::Ascending;
                count += 1;
            }
            if desc {
                list[count] = SortDirection::Descending;
                count += 1;
            }
        }

        if self.tristate {
            list[count] = SortDirection::None;
            count += 1;
        }

        (list, count)
    }

    /// Returns the preferred initial direction when activating an unsorted
    /// column, or `SortDirection::None` if sorting is disabled.
    #[inline]
    pub const fn preferred_direction(self) -> SortDirection {
        let (list, count) = self.avail_directions();
        if count == 0 {
            SortDirection::None
        } else {
            list[0]
        }
    }

    /// Sanitizes an arbitrary requested direction against this configuration.
    ///
    /// If `dir` is disallowed, falls back to [`Self::preferred_direction`]; if
    /// sorting is disabled, always returns `SortDirection::None`.
    #[inline]
    pub const fn sanitize_direction(self, dir: SortDirection) -> SortDirection {
        if !self.can_sort() {
            return SortDirection::None;
        }
        match dir {
            SortDirection::None => SortDirection::None,
            SortDirection::Ascending => {
                if self.allows_ascending() {
                    SortDirection::Ascending
                } else {
                    self.preferred_direction()
                }
            }
            SortDirection::Descending => {
                if self.allows_descending() {
                    SortDirection::Descending
                } else {
                    self.preferred_direction()
                }
            }
        }
    }
}

/// Computes the next [`SortDirection`] in the cycle defined by `config`.
///
/// Exact 1:1 port of Dear ImGui's `TableGetColumnNextSortDirection`:
/// - Unsorted (`None`) transitions to the preferred allowed direction.
/// - Preferred transitions to alternate (if allowed), else `None` if tri-state,
///   else remains preferred.
/// - Alternate transitions to `None` if tri-state, else back to preferred.
#[inline]
pub const fn next_sort_direction(current: SortDirection, config: SortCycleConfig) -> SortDirection {
    let (avail, count) = config.avail_directions();
    if count == 0 {
        return SortDirection::None;
    }

    if matches!(current, SortDirection::None) {
        return avail[0];
    }

    let mut idx = 0_usize;
    while idx < count {
        if avail[idx] as u8 == current as u8 {
            let next_idx = if idx + 1 < count { idx + 1 } else { 0 };
            return avail[next_idx];
        }
        idx += 1;
    }

    avail[0]
}

/// Convenience helper for bi-state direction cycling without flag structs.
#[inline]
pub const fn next_sort_direction_bistate(
    current: SortDirection,
    prefer_descending: bool,
) -> SortDirection {
    next_sort_direction(
        current,
        SortCycleConfig {
            tristate: false,
            prefer_descending,
            no_sort_ascending: false,
            no_sort_descending: false,
            no_sort: false,
        },
    )
}

/// Convenience helper for tri-state direction cycling without flag structs.
#[inline]
pub const fn next_sort_direction_tristate(
    current: SortDirection,
    prefer_descending: bool,
) -> SortDirection {
    next_sort_direction(
        current,
        SortCycleConfig {
            tristate: true,
            prefer_descending,
            no_sort_ascending: false,
            no_sort_descending: false,
            no_sort: false,
        },
    )
}

/// Computes the next sort direction directly for a [`TableColumn`] using the
/// parent table's `TableFlags`.
#[inline]
pub const fn next_sort_direction_for_column(
    col: &TableColumn,
    table_flags: TableFlags,
) -> SortDirection {
    next_sort_direction(
        col.sort_direction,
        SortCycleConfig::from_flags(table_flags, col.flags),
    )
}

/// Flips `Ascending <-> Descending` while leaving `None` unchanged.
#[inline]
pub const fn invert_sort_direction(dir: SortDirection) -> SortDirection {
    match dir {
        SortDirection::None => SortDirection::None,
        SortDirection::Ascending => SortDirection::Descending,
        SortDirection::Descending => SortDirection::Ascending,
    }
}

/// Returns a compact ASCII glyph symbol for `dir` (`""`, `"^"`, `"v"`).
#[inline]
pub const fn sort_direction_symbol(dir: SortDirection) -> &'static str {
    match dir {
        SortDirection::None => "",
        SortDirection::Ascending => "^",
        SortDirection::Descending => "v",
    }
}

/// Returns a human-readable name for `dir`.
#[inline]
pub const fn sort_direction_name(dir: SortDirection) -> &'static str {
    match dir {
        SortDirection::None => "None",
        SortDirection::Ascending => "Ascending",
        SortDirection::Descending => "Descending",
    }
}

/// Applies `dir` to a raw ascending [`Ordering`].
///
/// `Ascending` preserves `ord`, `Descending` reverses it, and `None` yields
/// [`Ordering::Equal`].
#[inline]
pub const fn apply_sort_direction(dir: SortDirection, ord: Ordering) -> Ordering {
    match dir {
        SortDirection::None => Ordering::Equal,
        SortDirection::Ascending => ord,
        SortDirection::Descending => ord.reverse(),
    }
}

// ---------------------------------------------------------------------------
// SortSpecEntry (extended ImGuiTableColumnSortSpecs)
// ---------------------------------------------------------------------------

/// A single active column sort specification entry, mirroring Dear ImGui's
/// `ImGuiTableColumnSortSpecs` / [`TableColumnSortSpec`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SortSpecEntry {
    /// Optional user identifier of the column (`Id::INVALID` if unspecified).
    pub column_user_id: Id,
    /// Zero-based declared column index (`-1` if invalid/unresolved).
    pub column_index: i16,
    /// Zero-based sort priority rank (`0` is primary, `-1` if unsorted).
    pub sort_order: i16,
    /// Sort direction for this column.
    pub sort_direction: SortDirection,
}

impl SortSpecEntry {
    /// Creates a new sort specification entry.
    #[inline]
    pub const fn new(
        column_index: i16,
        column_user_id: Id,
        sort_order: i16,
        sort_direction: SortDirection,
    ) -> Self {
        Self {
            column_user_id,
            column_index,
            sort_order,
            sort_direction,
        }
    }

    /// Creates a primary sort spec entry keyed only by column index.
    #[inline]
    pub const fn from_column_index(column_index: i16, sort_direction: SortDirection) -> Self {
        Self {
            column_user_id: Id::INVALID,
            column_index,
            sort_order: if matches!(sort_direction, SortDirection::None) {
                -1
            } else {
                0
            },
            sort_direction,
        }
    }

    /// Converts a core [`TableColumnSortSpec`] into a [`SortSpecEntry`].
    #[inline]
    pub const fn from_spec(spec: TableColumnSortSpec) -> Self {
        Self {
            column_user_id: spec.column_user_id,
            column_index: spec.column_index,
            sort_order: spec.sort_order,
            sort_direction: spec.sort_direction,
        }
    }

    /// Converts this entry into a core [`TableColumnSortSpec`].
    #[inline]
    pub const fn to_spec(self) -> TableColumnSortSpec {
        TableColumnSortSpec {
            column_user_id: self.column_user_id,
            column_index: self.column_index,
            sort_order: self.sort_order,
            sort_direction: self.sort_direction,
        }
    }

    /// Extracts an active [`SortSpecEntry`] from a [`TableColumn`], or returns
    /// `None` if the column is unsorted.
    #[inline]
    pub const fn from_table_column(column_index: i16, col: &TableColumn) -> Option<Self> {
        if matches!(col.sort_direction, SortDirection::None) || col.sort_order < 0 {
            return None;
        }
        Some(Self {
            column_user_id: col.user_id,
            column_index,
            sort_order: col.sort_order,
            sort_direction: col.sort_direction,
        })
    }

    /// Returns `true` when this entry represents an active sort key.
    #[inline]
    pub const fn is_active(self) -> bool {
        !matches!(self.sort_direction, SortDirection::None)
            && self.column_index >= 0
            && self.sort_order >= 0
    }

    /// Returns `true` when sorting ascending.
    #[inline]
    pub const fn is_ascending(self) -> bool {
        matches!(self.sort_direction, SortDirection::Ascending)
    }

    /// Returns `true` when sorting descending.
    #[inline]
    pub const fn is_descending(self) -> bool {
        matches!(self.sort_direction, SortDirection::Descending)
    }

    /// Returns `true` when this entry is the active primary sort key
    /// (`sort_order == 0`).
    #[inline]
    pub const fn is_primary(self) -> bool {
        self.is_active() && self.sort_order == 0
    }

    /// Returns the 1-based rank number suitable for display in a badge, or
    /// `None` if inactive.
    #[inline]
    pub const fn display_rank(self) -> Option<usize> {
        if self.is_active() {
            Some(self.sort_order as usize + 1)
        } else {
            None
        }
    }

    /// Returns `true` if this entry refers to `(column_index, user_id)`.
    ///
    /// When both `self.column_user_id` and `user_id` are valid, matches by
    /// `user_id`; otherwise falls back to comparing `column_index`.
    #[inline]
    pub const fn matches_column(self, column_index: i16, user_id: Id) -> bool {
        if self.column_user_id.is_valid() && user_id.is_valid() {
            self.column_user_id.raw() == user_id.raw()
        } else {
            self.column_index == column_index
        }
    }

    /// Returns a copy with an updated direction.
    #[inline]
    pub const fn with_direction(self, sort_direction: SortDirection) -> Self {
        Self {
            sort_direction,
            ..self
        }
    }

    /// Returns a copy with an updated rank (`sort_order`).
    #[inline]
    pub const fn with_order(self, sort_order: i16) -> Self {
        Self { sort_order, ..self }
    }

    /// Returns a copy with `Ascending <-> Descending` inverted.
    #[inline]
    pub const fn reversed(self) -> Self {
        Self {
            sort_direction: invert_sort_direction(self.sort_direction),
            ..self
        }
    }

    /// Applies this entry's direction to an ascending [`Ordering`].
    #[inline]
    pub const fn apply_ordering(self, ord: Ordering) -> Ordering {
        apply_sort_direction(self.sort_direction, ord)
    }
}

impl From<TableColumnSortSpec> for SortSpecEntry {
    #[inline]
    fn from(spec: TableColumnSortSpec) -> Self {
        Self::from_spec(spec)
    }
}

impl From<SortSpecEntry> for TableColumnSortSpec {
    #[inline]
    fn from(entry: SortSpecEntry) -> Self {
        entry.to_spec()
    }
}

// ---------------------------------------------------------------------------
// Click modifiers, rank actions, and change reporting
// ---------------------------------------------------------------------------

/// Keyboard modifier snapshot for header click-to-sort handling.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SortClickModifiers {
    /// Shift held: append/cycle/modify within the multi-sort stack.
    pub shift: bool,
    /// Ctrl held: when combined with Shift on an already-sorted column,
    /// promote that column to primary rank (`sort_order == 0`).
    pub ctrl: bool,
    /// Alt held: remove the clicked column from the sort stack.
    pub alt: bool,
}

impl SortClickModifiers {
    pub const NONE: Self = Self {
        shift: false,
        ctrl: false,
        alt: false,
    };
    pub const SHIFT: Self = Self {
        shift: true,
        ctrl: false,
        alt: false,
    };
    pub const CTRL: Self = Self {
        shift: false,
        ctrl: true,
        alt: false,
    };
    pub const ALT: Self = Self {
        shift: false,
        ctrl: false,
        alt: true,
    };
    pub const SHIFT_CTRL: Self = Self {
        shift: true,
        ctrl: true,
        alt: false,
    };

    #[inline]
    pub const fn new(shift: bool, ctrl: bool, alt: bool) -> Self {
        Self { shift, ctrl, alt }
    }

    #[inline]
    pub const fn is_multi(self) -> bool {
        self.shift
    }

    #[inline]
    pub const fn is_promote(self) -> bool {
        self.shift && self.ctrl
    }

    #[inline]
    pub const fn is_remove(self) -> bool {
        self.alt
    }
}

/// Explicit rank manipulation operation on a sorted column.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SortRankAction {
    /// Move the column to primary priority (`rank = 0`).
    Promote,
    /// Move the column to lowest priority (`rank = len - 1`).
    Demote,
    /// Decrease rank by 1 (higher priority) if not already primary.
    MoveUp,
    /// Increase rank by 1 (lower priority) if not already last.
    MoveDown,
    /// Move directly to `rank` (clamped to `0..len`).
    MoveTo(usize),
}

/// Categorizes the semantic effect of a click or mutation on
/// [`MultiSortState`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SortChangeKind {
    #[default]
    NoChange,
    SetPrimary,
    AddedSecondary,
    UpdatedDirection,
    Removed,
    Promoted,
    Demoted,
    Reordered,
    Cleared,
    Replaced,
}

/// Detailed result returned by click and mutation methods on
/// [`MultiSortState`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SortClickResult {
    pub changed: bool,
    pub kind: SortChangeKind,
    pub column_index: i16,
    pub new_direction: SortDirection,
    pub new_rank: Option<usize>,
    pub previous_rank: Option<usize>,
}

impl SortClickResult {
    #[inline]
    const fn no_change(
        column_index: i16,
        direction: SortDirection,
        rank: Option<usize>,
    ) -> Self {
        Self {
            changed: false,
            kind: SortChangeKind::NoChange,
            column_index,
            new_direction: direction,
            new_rank: rank,
            previous_rank: rank,
        }
    }
}

// ---------------------------------------------------------------------------
// MultiSortState
// ---------------------------------------------------------------------------

/// Reusable multi-column sort specification state with Dear ImGui tri-state
/// cycling, Shift-click multi-sort, and explicit rank promotion/demotion.
///
/// Entries are always kept normalized in ascending priority order
/// (`entries[i].sort_order == i as i16`), with no duplicate columns and no
/// `SortDirection::None` entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiSortState {
    entries: Vec<SortSpecEntry>,
    dirty: bool,
    max_specs: Option<usize>,
    generation: u64,
    default_tristate: bool,
    allow_multi: bool,
    shift_click_toggles_direction: bool,
}

impl Default for MultiSortState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MultiSortState {
    /// Creates an empty multi-column sort state with multi-sort enabled and
    /// unlimited sort keys.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            dirty: false,
            max_specs: None,
            generation: 0,
            default_tristate: false,
            allow_multi: true,
            shift_click_toggles_direction: false,
        }
    }

    /// Creates a single-column sort state (`allow_multi = false`).
    #[inline]
    pub const fn single_column() -> Self {
        Self {
            entries: Vec::new(),
            dirty: false,
            max_specs: Some(1),
            generation: 0,
            default_tristate: false,
            allow_multi: false,
            shift_click_toggles_direction: false,
        }
    }

    /// Creates a configured sort state.
    #[inline]
    pub const fn with_options(
        allow_multi: bool,
        default_tristate: bool,
        max_specs: Option<usize>,
    ) -> Self {
        Self {
            entries: Vec::new(),
            dirty: false,
            max_specs,
            generation: 0,
            default_tristate,
            allow_multi,
            shift_click_toggles_direction: false,
        }
    }

    /// Creates a sort state configured from [`TableFlags`].
    #[inline]
    pub const fn from_table_flags(flags: TableFlags) -> Self {
        let allow_multi = flags.contains(TableFlags::SORT_MULTI);
        let default_tristate = flags.contains(TableFlags::SORT_TRISTATE);
        Self {
            entries: Vec::new(),
            dirty: false,
            max_specs: if allow_multi { None } else { Some(1) },
            generation: 0,
            default_tristate,
            allow_multi,
            shift_click_toggles_direction: false,
        }
    }

    /// Builder method setting the maximum number of simultaneous sort specs.
    #[inline]
    pub fn with_max_specs(mut self, max_specs: Option<usize>) -> Self {
        self.set_max_specs(max_specs);
        self
    }

    /// Sets the maximum number of active sort keys.
    ///
    /// If the current stack exceeds the new limit, the lowest-priority entries
    /// are dropped and the state is marked dirty.
    pub fn set_max_specs(&mut self, max_specs: Option<usize>) {
        self.max_specs = max_specs;
        if let Some(limit) = max_specs {
            if self.entries.len() > limit {
                self.entries.truncate(limit);
                self.mark_changed();
            }
        }
    }

    /// Returns the configured maximum number of sort keys, if bounded.
    #[inline]
    pub const fn max_specs(&self) -> Option<usize> {
        self.max_specs
    }

    /// Enables or disables multi-column sorting.
    ///
    /// Disabling multi-sort collapses any active multi-sort down to the
    /// primary key.
    pub fn set_allow_multi(&mut self, allow: bool) {
        self.allow_multi = allow;
        if !allow && self.entries.len() > 1 {
            self.entries.truncate(1);
            self.mark_changed();
        }
    }

    /// Returns whether multi-column sorting is enabled.
    #[inline]
    pub const fn allow_multi(&self) -> bool {
        self.allow_multi
    }

    /// Sets whether default cycle helpers include `SortDirection::None`.
    #[inline]
    pub fn set_default_tristate(&mut self, tristate: bool) {
        self.default_tristate = tristate;
    }

    /// Returns whether default cycle helpers include `SortDirection::None`.
    #[inline]
    pub const fn default_tristate(&self) -> bool {
        self.default_tristate
    }

    /// Controls whether Shift+Ctrl promotion also cycles direction on an
    /// already-sorted non-primary column.
    #[inline]
    pub fn set_shift_click_toggles_direction(&mut self, toggle: bool) {
        self.shift_click_toggles_direction = toggle;
    }

    /// Returns whether Shift+Ctrl promotion also toggles direction.
    #[inline]
    pub const fn shift_click_toggles_direction(&self) -> bool {
        self.shift_click_toggles_direction
    }

    /// Returns the active sort specifications in priority order.
    #[inline]
    pub fn entries(&self) -> &[SortSpecEntry] {
        &self.entries
    }

    /// Returns the number of active sort keys.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no columns are sorted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` when two or more sort keys are active.
    #[inline]
    pub fn is_multi(&self) -> bool {
        self.entries.len() > 1
    }

    /// Returns the primary (highest-priority) sort entry, if any.
    #[inline]
    pub fn primary(&self) -> Option<&SortSpecEntry> {
        self.entries.first()
    }

    /// Returns `true` if specs changed since the last [`Self::clear_dirty`] or
    /// [`Self::take_dirty`].
    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Marks the sort specifications as dirty without incrementing generation.
    #[inline]
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Clears the dirty flag after application code has re-sorted its data.
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    /// Returns the current dirty flag and clears it.
    #[inline]
    pub fn take_dirty(&mut self) -> bool {
        let was_dirty = self.dirty;
        self.dirty = false;
        was_dirty
    }

    /// Monotonically increasing counter incremented on every effective change.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Finds an active entry by declared column index.
    #[inline]
    pub fn find_by_column(&self, column_index: i16) -> Option<(usize, &SortSpecEntry)> {
        self.entries
            .iter()
            .enumerate()
            .find(|(_, e)| e.column_index == column_index)
    }

    /// Finds an active entry by valid column user ID.
    #[inline]
    pub fn find_by_user_id(&self, user_id: Id) -> Option<(usize, &SortSpecEntry)> {
        if !user_id.is_valid() {
            return None;
        }
        self.entries
            .iter()
            .enumerate()
            .find(|(_, e)| e.column_user_id == user_id)
    }

    /// Finds an active entry matching either valid `user_id` or `column_index`.
    #[inline]
    pub fn find(&self, column_index: i16, user_id: Id) -> Option<(usize, &SortSpecEntry)> {
        self.entries
            .iter()
            .enumerate()
            .find(|(_, e)| e.matches_column(column_index, user_id))
    }

    /// Returns the active [`SortDirection`] for `column_index`.
    #[inline]
    pub fn direction_for(&self, column_index: i16) -> SortDirection {
        self.find_by_column(column_index)
            .map_or(SortDirection::None, |(_, e)| e.sort_direction)
    }

    /// Returns the zero-based priority rank for `column_index`, if sorted.
    #[inline]
    pub fn rank_for(&self, column_index: i16) -> Option<usize> {
        self.find_by_column(column_index).map(|(rank, _)| rank)
    }

    /// Returns the 1-based badge rank for `column_index`, if sorted.
    #[inline]
    pub fn display_rank_for(&self, column_index: i16) -> Option<usize> {
        self.rank_for(column_index).map(|r| r + 1)
    }

    /// Returns `true` if `column_index` is currently sorted.
    #[inline]
    pub fn is_sorted(&self, column_index: i16) -> bool {
        self.find_by_column(column_index).is_some()
    }

    /// Returns `true` if `column_index` is currently the primary sort key.
    #[inline]
    pub fn is_primary(&self, column_index: i16) -> bool {
        self.entries
            .first()
            .is_some_and(|e| e.column_index == column_index)
    }

    /// Clears all active sort keys. Returns `true` if anything was removed.
    pub fn clear(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        self.entries.clear();
        self.mark_changed();
        true
    }

    /// Replaces the entire sort stack with a single column.
    ///
    /// Passing `SortDirection::None` clears the stack.
    pub fn set_single(
        &mut self,
        column_index: i16,
        user_id: Id,
        direction: SortDirection,
    ) -> SortClickResult {
        if column_index < 0 || matches!(direction, SortDirection::None) {
            let prev_rank = self.find(column_index, user_id).map(|(r, _)| r);
            let cleared = self.clear();
            return SortClickResult {
                changed: cleared,
                kind: if cleared {
                    SortChangeKind::Cleared
                } else {
                    SortChangeKind::NoChange
                },
                column_index,
                new_direction: SortDirection::None,
                new_rank: None,
                previous_rank: prev_rank,
            };
        }

        if self.max_specs == Some(0) {
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }

        let prev_rank = self.find(column_index, user_id).map(|(r, _)| r);
        let new_entry = SortSpecEntry::new(column_index, user_id, 0, direction);

        if self.entries.len() == 1 && self.entries[0] == new_entry {
            return SortClickResult::no_change(column_index, direction, Some(0));
        }

        let kind = if self.entries.len() == 1 && prev_rank == Some(0) {
            SortChangeKind::UpdatedDirection
        } else {
            SortChangeKind::SetPrimary
        };

        self.entries.clear();
        self.entries.push(new_entry);
        self.mark_changed();

        SortClickResult {
            changed: true,
            kind,
            column_index,
            new_direction: direction,
            new_rank: Some(0),
            previous_rank: prev_rank,
        }
    }

    /// Sets or updates `column_index` without clearing other sort keys.
    ///
    /// - If `direction == None`, removes the column if present.
    /// - If the column is already active, updates its direction in place.
    /// - Otherwise appends it as the lowest-priority sort key (evicting the
    ///   previous tail if `max_specs` is reached).
    pub fn set_column(
        &mut self,
        column_index: i16,
        user_id: Id,
        direction: SortDirection,
    ) -> SortClickResult {
        if !self.allow_multi {
            return self.set_single(column_index, user_id, direction);
        }

        let existing = self.find(column_index, user_id).map(|(r, e)| (r, *e));
        if column_index < 0 || matches!(direction, SortDirection::None) {
            if let Some((prev_rank, _)) = existing {
                self.entries.remove(prev_rank);
                self.renumber();
                self.mark_changed();
                return SortClickResult {
                    changed: true,
                    kind: SortChangeKind::Removed,
                    column_index,
                    new_direction: SortDirection::None,
                    new_rank: None,
                    previous_rank: Some(prev_rank),
                };
            }
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }

        if let Some((rank, prev)) = existing {
            if prev.sort_direction == direction
                && prev.column_index == column_index
                && prev.column_user_id == user_id
            {
                return SortClickResult::no_change(column_index, direction, Some(rank));
            }
            self.entries[rank].column_index = column_index;
            self.entries[rank].column_user_id = user_id;
            self.entries[rank].sort_direction = direction;
            self.mark_changed();
            return SortClickResult {
                changed: true,
                kind: SortChangeKind::UpdatedDirection,
                column_index,
                new_direction: direction,
                new_rank: Some(rank),
                previous_rank: Some(rank),
            };
        }

        if let Some(limit) = self.max_specs {
            if limit == 0 {
                return SortClickResult::no_change(column_index, SortDirection::None, None);
            }
            while self.entries.len() >= limit {
                self.entries.pop();
            }
        }

        let new_rank = self.entries.len();
        self.entries
            .push(SortSpecEntry::new(column_index, user_id, new_rank as i16, direction));
        self.mark_changed();

        SortClickResult {
            changed: true,
            kind: if new_rank == 0 {
                SortChangeKind::SetPrimary
            } else {
                SortChangeKind::AddedSecondary
            },
            column_index,
            new_direction: direction,
            new_rank: Some(new_rank),
            previous_rank: None,
        }
    }

    /// Applies a default sort column only if the state is currently empty.
    ///
    /// Matches Dear ImGui's `TableColumnFlags_DefaultSort` initialization.
    pub fn set_default_sort(
        &mut self,
        column_index: i16,
        user_id: Id,
        direction: SortDirection,
    ) -> bool {
        if !self.entries.is_empty()
            || column_index < 0
            || matches!(direction, SortDirection::None)
            || self.max_specs == Some(0)
        {
            return false;
        }
        self.entries
            .push(SortSpecEntry::new(column_index, user_id, 0, direction));
        self.mark_changed();
        true
    }

    /// Removes the entry with `column_index` and compacts remaining ranks.
    pub fn remove_column(&mut self, column_index: i16) -> bool {
        if let Some((rank, _)) = self.find_by_column(column_index) {
            self.entries.remove(rank);
            self.renumber();
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Removes the entry with valid `user_id` and compacts remaining ranks.
    pub fn remove_by_user_id(&mut self, user_id: Id) -> bool {
        if let Some((rank, _)) = self.find_by_user_id(user_id) {
            self.entries.remove(rank);
            self.renumber();
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Flips `Ascending <-> Descending` for `column_index`.
    pub fn flip_direction(&mut self, column_index: i16) -> bool {
        if let Some((rank, _)) = self.find_by_column(column_index) {
            self.entries[rank].sort_direction =
                invert_sort_direction(self.entries[rank].sort_direction);
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Flips the sort direction of every active sort key.
    pub fn flip_all_directions(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        for entry in &mut self.entries {
            entry.sort_direction = invert_sort_direction(entry.sort_direction);
        }
        self.mark_changed();
        true
    }

    /// Handles a column header click with Dear ImGui multi-sort and tri-state
    /// semantics.
    ///
    /// - Disabled column (`!config.can_sort()`): no change.
    /// - `Alt`-click: removes the column from the sort stack if active.
    /// - `Shift+Ctrl`-click (when `allow_multi`): promotes an already-sorted
    ///   column to rank 0 (optionally cycling its direction if
    ///   `shift_click_toggles_direction` is set); if already primary, cycles
    ///   direction; if unsorted, inserts at rank 0.
    /// - `Shift`-click (when `allow_multi`): appends unsorted column as
    ///   secondary key, or cycles an existing key in place (removing it if
    ///   tri-state wraps back to `None`).
    /// - Plain click: replaces the sort stack with this column, cycling its
    ///   current direction via `config`.
    pub fn handle_header_click(
        &mut self,
        column_index: i16,
        user_id: Id,
        config: SortCycleConfig,
        mods: SortClickModifiers,
    ) -> SortClickResult {
        if column_index < 0 || !config.can_sort() {
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }

        let existing = self.find(column_index, user_id).map(|(r, e)| (r, *e));
        let current_dir = existing.map_or(SortDirection::None, |(_, e)| e.sort_direction);
        let current_rank = existing.map(|(r, _)| r);

        if mods.is_remove() {
            if let Some(prev_rank) = current_rank {
                self.entries.remove(prev_rank);
                self.renumber();
                self.mark_changed();
                return SortClickResult {
                    changed: true,
                    kind: SortChangeKind::Removed,
                    column_index,
                    new_direction: SortDirection::None,
                    new_rank: None,
                    previous_rank: Some(prev_rank),
                };
            }
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }

        if mods.is_multi() && self.allow_multi {
            if mods.is_promote() {
                return self.shift_promote_internal(column_index, user_id, config);
            }
            let next_dir = next_sort_direction(current_dir, config);
            return self.set_column(column_index, user_id, next_dir);
        }

        let next_dir = next_sort_direction(current_dir, config);
        self.set_single(column_index, user_id, next_dir)
    }

    /// Convenience wrapper invoking [`Self::handle_header_click`] with
    /// [`SortCycleConfig::from_flags`].
    #[inline]
    pub fn handle_header_click_with_flags(
        &mut self,
        column_index: i16,
        user_id: Id,
        table_flags: TableFlags,
        col_flags: TableColumnFlags,
        mods: SortClickModifiers,
    ) -> SortClickResult {
        let config = SortCycleConfig::from_flags(table_flags, col_flags);
        self.handle_header_click(column_index, user_id, config, mods)
    }

    /// Shift-click helper that promotes a column toward primary rank:
    /// - If unsorted: inserts at rank 0 with `config.preferred_direction()`.
    /// - If active at `rank > 0`: promotes to rank 0 (keeping direction unless
    ///   `shift_click_toggles_direction` is enabled).
    /// - If already primary (`rank == 0`): cycles its direction.
    pub fn shift_promote_or_cycle(
        &mut self,
        column_index: i16,
        user_id: Id,
        config: SortCycleConfig,
    ) -> SortClickResult {
        if column_index < 0 || !config.can_sort() {
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }
        if !self.allow_multi {
            let cur = self.direction_for(column_index);
            return self.set_single(column_index, user_id, next_sort_direction(cur, config));
        }
        self.shift_promote_internal(column_index, user_id, config)
    }

    /// Shift-click helper that demotes a column toward lowest priority:
    /// - If unsorted: appends at the tail with `config.preferred_direction()`.
    /// - If active and not already last: demotes to the tail keeping direction.
    /// - If already last: cycles its direction (removing on tri-state `None`).
    pub fn shift_demote_or_cycle(
        &mut self,
        column_index: i16,
        user_id: Id,
        config: SortCycleConfig,
    ) -> SortClickResult {
        if column_index < 0 || !config.can_sort() {
            return SortClickResult::no_change(column_index, SortDirection::None, None);
        }
        if !self.allow_multi {
            let cur = self.direction_for(column_index);
            return self.set_single(column_index, user_id, next_sort_direction(cur, config));
        }

        let existing = self.find(column_index, user_id).map(|(r, e)| (r, *e));
        match existing {
            None => {
                let dir = config.preferred_direction();
                self.set_column(column_index, user_id, dir)
            }
            Some((rank, entry)) if rank + 1 < self.entries.len() => {
                let mut moved = self.entries.remove(rank);
                moved.column_index = column_index;
                moved.column_user_id = user_id;
                let new_rank = self.entries.len();
                self.entries.push(moved);
                self.renumber();
                self.mark_changed();
                SortClickResult {
                    changed: true,
                    kind: SortChangeKind::Demoted,
                    column_index,
                    new_direction: entry.sort_direction,
                    new_rank: Some(new_rank),
                    previous_rank: Some(rank),
                }
            }
            Some((_, entry)) => {
                let next_dir = next_sort_direction(entry.sort_direction, config);
                self.set_column(column_index, user_id, next_dir)
            }
        }
    }

    fn shift_promote_internal(
        &mut self,
        column_index: i16,
        user_id: Id,
        config: SortCycleConfig,
    ) -> SortClickResult {
        let existing = self.find(column_index, user_id).map(|(r, e)| (r, *e));
        match existing {
            None => {
                if self.max_specs == Some(0) {
                    return SortClickResult::no_change(column_index, SortDirection::None, None);
                }
                if let Some(limit) = self.max_specs {
                    while self.entries.len() >= limit {
                        self.entries.pop();
                    }
                }
                let dir = config.preferred_direction();
                let entry = SortSpecEntry::new(column_index, user_id, 0, dir);
                self.entries.insert(0, entry);
                self.renumber();
                self.mark_changed();
                SortClickResult {
                    changed: true,
                    kind: SortChangeKind::SetPrimary,
                    column_index,
                    new_direction: dir,
                    new_rank: Some(0),
                    previous_rank: None,
                }
            }
            Some((0, entry)) => {
                let next_dir = next_sort_direction(entry.sort_direction, config);
                self.set_column(column_index, user_id, next_dir)
            }
            Some((rank, entry)) => {
                let mut moved = self.entries.remove(rank);
                moved.column_index = column_index;
                moved.column_user_id = user_id;
                let new_dir = if self.shift_click_toggles_direction {
                    let toggled = next_sort_direction(entry.sort_direction, config);
                    if matches!(toggled, SortDirection::None) {
                        self.renumber();
                        self.mark_changed();
                        return SortClickResult {
                            changed: true,
                            kind: SortChangeKind::Removed,
                            column_index,
                            new_direction: SortDirection::None,
                            new_rank: None,
                            previous_rank: Some(rank),
                        };
                    }
                    toggled
                } else {
                    entry.sort_direction
                };
                moved.sort_direction = new_dir;
                self.entries.insert(0, moved);
                self.renumber();
                self.mark_changed();
                SortClickResult {
                    changed: true,
                    kind: SortChangeKind::Promoted,
                    column_index,
                    new_direction: new_dir,
                    new_rank: Some(0),
                    previous_rank: Some(rank),
                }
            }
        }
    }

    /// Applies a [`SortRankAction`] to an already-sorted column.
    pub fn apply_rank_action(&mut self, column_index: i16, action: SortRankAction) -> bool {
        match action {
            SortRankAction::Promote => self.promote_column(column_index),
            SortRankAction::Demote => self.demote_column(column_index),
            SortRankAction::MoveUp => self.move_rank_up(column_index),
            SortRankAction::MoveDown => self.move_rank_down(column_index),
            SortRankAction::MoveTo(rank) => self.move_to_rank(column_index, rank),
        }
    }

    /// Promotes `column_index` to primary rank (`0`).
    #[inline]
    pub fn promote_column(&mut self, column_index: i16) -> bool {
        self.move_to_rank(column_index, 0)
    }

    /// Demotes `column_index` to lowest priority (`len - 1`).
    #[inline]
    pub fn demote_column(&mut self, column_index: i16) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        self.move_to_rank(column_index, self.entries.len() - 1)
    }

    /// Raises `column_index` priority by one rank (`rank -> rank - 1`).
    pub fn move_rank_up(&mut self, column_index: i16) -> bool {
        let Some((rank, _)) = self.find_by_column(column_index) else {
            return false;
        };
        if rank == 0 {
            return false;
        }
        self.entries.swap(rank, rank - 1);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Lowers `column_index` priority by one rank (`rank -> rank + 1`).
    pub fn move_rank_down(&mut self, column_index: i16) -> bool {
        let Some((rank, _)) = self.find_by_column(column_index) else {
            return false;
        };
        if rank + 1 >= self.entries.len() {
            return false;
        }
        self.entries.swap(rank, rank + 1);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Moves `column_index` to `target_rank` (clamped to `0..len`).
    pub fn move_to_rank(&mut self, column_index: i16, target_rank: usize) -> bool {
        let Some((rank, _)) = self.find_by_column(column_index) else {
            return false;
        };
        let clamped = target_rank.min(self.entries.len() - 1);
        if rank == clamped {
            return false;
        }
        let moved = self.entries.remove(rank);
        self.entries.insert(clamped, moved);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Swaps the entries at two zero-based priority ranks.
    pub fn swap_ranks(&mut self, rank_a: usize, rank_b: usize) -> bool {
        if rank_a >= self.entries.len() || rank_b >= self.entries.len() || rank_a == rank_b {
            return false;
        }
        self.entries.swap(rank_a, rank_b);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Rotates priorities left: rank 0 moves to lowest priority.
    pub fn rotate_ranks_left(&mut self) -> bool {
        if self.entries.len() < 2 {
            return false;
        }
        self.entries.rotate_left(1);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Rotates priorities right: lowest priority becomes rank 0.
    pub fn rotate_ranks_right(&mut self) -> bool {
        if self.entries.len() < 2 {
            return false;
        }
        self.entries.rotate_right(1);
        self.renumber();
        self.mark_changed();
        true
    }

    /// Replaces the stack with `entries` and normalizes ranks, duplicates,
    /// inactive items, and `max_specs`.
    pub fn replace_entries(&mut self, entries: &[SortSpecEntry]) -> bool {
        let mut next: Vec<SortSpecEntry> = entries.to_vec();
        normalize_entries(&mut next, self.allow_multi, self.max_specs);
        if self.entries == next {
            return false;
        }
        self.entries = next;
        self.mark_changed();
        true
    }

    /// Normalizes internal entries in place (drops invalid/inactive entries,
    /// deduplicates keeping highest priority, sorts by `(sort_order,
    /// column_index)`, applies `allow_multi` / `max_specs`, and renumbers
    /// `0..len`).
    pub fn normalize(&mut self) -> bool {
        let prev = self.entries.clone();
        normalize_entries(&mut self.entries, self.allow_multi, self.max_specs);
        if self.entries != prev {
            self.mark_changed();
            true
        } else {
            false
        }
    }

    /// Updates column indices after columns are inserted, removed, or
    /// reordered. Entries mapped to `None` or out of bounds are dropped.
    pub fn remap_column_indices(&mut self, old_to_new: &[Option<i16>]) -> bool {
        let mut changed = false;
        let mut kept = Vec::with_capacity(self.entries.len());

        for mut entry in self.entries.drain(..) {
            let idx = entry.column_index;
            let mapped = if idx >= 0 {
                old_to_new.get(idx as usize).copied().flatten()
            } else {
                None
            };
            match mapped {
                Some(new_idx) if new_idx >= 0 => {
                    if new_idx != entry.column_index {
                        changed = true;
                        entry.column_index = new_idx;
                    }
                    kept.push(entry);
                }
                _ => {
                    changed = true;
                }
            }
        }

        self.entries = kept;
        if changed {
            self.renumber();
            self.mark_changed();
        }
        changed
    }

    /// Resolves `column_index` from valid `column_user_id` values against a
    /// slice of [`TableColumn`] descriptors. Unmatched entries with valid user
    /// IDs are removed.
    pub fn resolve_indices_from_user_ids(&mut self, columns: &[TableColumn]) -> bool {
        let mut changed = false;
        let mut kept = Vec::with_capacity(self.entries.len());

        for mut entry in self.entries.drain(..) {
            if entry.column_user_id.is_valid() {
                if let Some((idx, _)) = columns
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.user_id == entry.column_user_id)
                {
                    let new_idx = idx as i16;
                    if entry.column_index != new_idx {
                        entry.column_index = new_idx;
                        changed = true;
                    }
                    kept.push(entry);
                } else {
                    changed = true;
                }
            } else if entry.column_index >= 0 && (entry.column_index as usize) < columns.len() {
                let col_uid = columns[entry.column_index as usize].user_id;
                if col_uid.is_valid() {
                    entry.column_user_id = col_uid;
                    changed = true;
                }
                kept.push(entry);
            } else {
                changed = true;
            }
        }

        self.entries = kept;
        if changed {
            self.renumber();
            self.mark_changed();
        }
        changed
    }

    /// Converts this state into a fresh [`TableSortSpecs`].
    pub fn to_table_sort_specs(&self) -> TableSortSpecs {
        TableSortSpecs {
            specs: self.entries.iter().copied().map(SortSpecEntry::to_spec).collect(),
            specs_dirty: self.dirty,
        }
    }

    /// Writes this state into an existing [`TableSortSpecs`] buffer, reusing
    /// its allocation.
    pub fn write_to_table_sort_specs(&self, out: &mut TableSortSpecs) {
        out.specs.clear();
        out.specs
            .extend(self.entries.iter().copied().map(SortSpecEntry::to_spec));
        out.specs_dirty = self.dirty;
    }

    /// Loads sort specifications from a [`TableSortSpecs`].
    ///
    /// Returns `true` if the normalized entry list changed.
    pub fn load_from_table_sort_specs(&mut self, specs: &TableSortSpecs) -> bool {
        let mut next: Vec<SortSpecEntry> = specs
            .specs
            .iter()
            .copied()
            .map(SortSpecEntry::from_spec)
            .collect();
        normalize_entries(&mut next, self.allow_multi, self.max_specs);
        if self.entries == next {
            return false;
        }
        self.entries = next;
        self.dirty = true;
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Applies this state to a live `rimgui` [`Table`], synchronizing every
    /// column's `sort_direction`, `sort_order`, `IS_SORTED` flag, and the
    /// table's `sort_specs` cache.
    pub fn apply_to_table(&self, table: &mut Table) {
        for col in &mut table.columns {
            col.sort_direction = SortDirection::None;
            col.sort_order = -1;
            col.flags.remove(TableColumnFlags::IS_SORTED);
        }

        table.sort_specs.specs.clear();
        let mut order = 0_i16;
        for entry in &self.entries {
            if !entry.is_active() {
                continue;
            }
            let idx = entry.column_index as usize;
            if let Some(col) = table.columns.get_mut(idx) {
                col.sort_direction = entry.sort_direction;
                col.sort_order = order;
                col.flags.insert(TableColumnFlags::IS_SORTED);
                let user_id = if entry.column_user_id.is_valid() {
                    entry.column_user_id
                } else {
                    col.user_id
                };
                table.sort_specs.specs.push(TableColumnSortSpec {
                    column_user_id: user_id,
                    column_index: entry.column_index,
                    sort_order: order,
                    sort_direction: entry.sort_direction,
                });
                order += 1;
            }
        }

        table.is_sort_specs_multi = order > 1;
        table.sort_specs.specs_dirty = self.dirty;
        table.sort_specs_dirty = self.dirty;
    }

    /// Imports active sort specs from a live `rimgui` [`Table`].
    pub fn load_from_table(&mut self, table: &Table) -> bool {
        let mut next: Vec<SortSpecEntry> = table
            .columns
            .iter()
            .enumerate()
            .filter_map(|(i, col)| SortSpecEntry::from_table_column(i as i16, col))
            .collect();
        normalize_entries(&mut next, self.allow_multi, self.max_specs);
        if self.entries == next {
            return false;
        }
        self.entries = next;
        self.dirty = true;
        self.generation = self.generation.wrapping_add(1);
        true
    }

    /// Formats a compact human-readable summary such as `"#1 col0^, #2 col2v"`.
    pub fn format_summary(&self) -> String {
        if self.entries.is_empty() {
            return String::from("(unsorted)");
        }
        let mut out = String::new();
        for (i, entry) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push('#');
            push_usize(&mut out, i + 1);
            out.push_str(" col");
            push_i16(&mut out, entry.column_index);
            out.push_str(sort_direction_symbol(entry.sort_direction));
        }
        out
    }

    #[inline]
    fn renumber(&mut self) {
        for (i, entry) in self.entries.iter_mut().enumerate() {
            entry.sort_order = i as i16;
        }
    }

    #[inline]
    fn mark_changed(&mut self) {
        self.dirty = true;
        self.generation = self.generation.wrapping_add(1);
    }
}

fn normalize_entries(
    entries: &mut Vec<SortSpecEntry>,
    allow_multi: bool,
    max_specs: Option<usize>,
) {
    entries.retain(|e| !matches!(e.sort_direction, SortDirection::None) && e.column_index >= 0);
    entries.sort_by_key(|e| (e.sort_order.max(0), e.column_index));

    let mut deduped: Vec<SortSpecEntry> = Vec::with_capacity(entries.len());
    for entry in entries.drain(..) {
        let already = deduped
            .iter()
            .any(|existing| existing.matches_column(entry.column_index, entry.column_user_id));
        if !already {
            deduped.push(entry);
        }
    }

    if !allow_multi && deduped.len() > 1 {
        deduped.truncate(1);
    }
    if let Some(limit) = max_specs {
        if deduped.len() > limit {
            deduped.truncate(limit);
        }
    }

    for (i, entry) in deduped.iter_mut().enumerate() {
        entry.sort_order = i as i16;
    }
    *entries = deduped;
}

fn push_usize(out: &mut String, mut value: usize) {
    let mut digits = [0u8; 20];
    let mut len = 0_usize;
    if value == 0 {
        out.push('0');
        return;
    }
    while value > 0 {
        digits[len] = b'0' + (value % 10) as u8;
        value /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

fn push_i16(out: &mut String, value: i16) {
    if value < 0 {
        out.push('-');
        push_usize(out, (-(value as i32)) as usize);
    } else {
        push_usize(out, value as usize);
    }
}

// ---------------------------------------------------------------------------
// Comparator helpers (int / float / str / case-insensitive / natural)
// ---------------------------------------------------------------------------

/// Generic ascending comparator for any `Ord` integer/key type.
#[inline]
pub fn cmp_int<T: Ord>(a: T, b: T) -> Ordering {
    a.cmp(&b)
}

/// Ascending comparator for `i64`.
#[inline]
pub fn cmp_i64(a: i64, b: i64) -> Ordering {
    a.cmp(&b)
}

/// Ascending comparator for `u64`.
#[inline]
pub fn cmp_u64(a: u64, b: u64) -> Ordering {
    a.cmp(&b)
}

/// Ascending comparator for `usize`.
#[inline]
pub fn cmp_usize(a: usize, b: usize) -> Ordering {
    a.cmp(&b)
}

/// Ascending comparator for `bool` (`false < true`).
#[inline]
pub fn cmp_bool(a: bool, b: bool) -> Ordering {
    a.cmp(&b)
}

/// Compares optional values placing `None` either last or first.
#[inline]
pub fn cmp_option<T, F>(a: Option<&T>, b: Option<&T>, nulls_last: bool, cmp: F) -> Ordering
where
    F: FnOnce(&T, &T) -> Ordering,
{
    match (a, b) {
        (Some(x), Some(y)) => cmp(x, y),
        (None, None) => Ordering::Equal,
        (None, Some(_)) => {
            if nulls_last {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }
        (Some(_), None) => {
            if nulls_last {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
    }
}

/// Total-order comparator for `f32` treating `-0.0 == +0.0` and placing `NaN`
/// last.
#[inline]
pub fn cmp_f32(a: f32, b: f32) -> Ordering {
    cmp_f32_nan_last(a, b)
}

/// Total-order comparator for `f32` placing `NaN` values at the end.
#[inline]
pub fn cmp_f32_nan_last(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Total-order comparator for `f32` placing `NaN` values at the start.
#[inline]
pub fn cmp_f32_nan_first(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Total-order comparator for `f64` treating `-0.0 == +0.0` and placing `NaN`
/// last.
#[inline]
pub fn cmp_f64(a: f64, b: f64) -> Ordering {
    cmp_f64_nan_last(a, b)
}

/// Total-order comparator for `f64` placing `NaN` values at the end.
#[inline]
pub fn cmp_f64_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Total-order comparator for `f64` placing `NaN` values at the start.
#[inline]
pub fn cmp_f64_nan_first(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else if a < b {
                Ordering::Less
            } else if a > b {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    }
}

/// Case-sensitive byte/UTF-8 lexicographic comparator.
#[inline]
pub fn cmp_str(a: &str, b: &str) -> Ordering {
    a.cmp(b)
}

/// Allocation-free ASCII case-insensitive string comparator.
#[inline]
pub fn cmp_str_ascii_ci(a: &str, b: &str) -> Ordering {
    let mut ia = a.bytes();
    let mut ib = b.bytes();
    loop {
        match (ia.next(), ib.next()) {
            (Some(ba), Some(bb)) => {
                let la = ba.to_ascii_lowercase();
                let lb = bb.to_ascii_lowercase();
                if la != lb {
                    return la.cmp(&lb);
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

/// ASCII case-insensitive comparator with case-sensitive tie-breaking.
#[inline]
pub fn cmp_str_ascii_ci_then_exact(a: &str, b: &str) -> Ordering {
    cmp_str_ascii_ci(a, b).then_with(|| a.cmp(b))
}

/// Allocation-free Unicode case-insensitive string comparator.
///
/// Uses an ASCII byte fast path when both slices are pure ASCII and falls back
/// to `char::to_lowercase()` iterators for non-ASCII input.
pub fn cmp_str_ci(a: &str, b: &str) -> Ordering {
    if a.is_ascii() && b.is_ascii() {
        return cmp_str_ascii_ci(a, b);
    }

    let mut ia = a.chars().flat_map(char::to_lowercase);
    let mut ib = b.chars().flat_map(char::to_lowercase);
    loop {
        match (ia.next(), ib.next()) {
            (Some(ca), Some(cb)) => {
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

/// Unicode case-insensitive comparator with case-sensitive tie-breaking.
#[inline]
pub fn cmp_str_ci_then_exact(a: &str, b: &str) -> Ordering {
    cmp_str_ci(a, b).then_with(|| a.cmp(b))
}

/// Natural alphanumeric string comparator (`"item2" < "item10"`).
///
/// Digit runs of arbitrary length are compared numerically without integer
/// overflow. When two strings are numerically identical, leading-zero run
/// lengths break the tie deterministically so the relation is a strict total
/// order (e.g., `"item2" < "item02" < "item10"`).
#[inline]
pub fn cmp_natural(a: &str, b: &str) -> Ordering {
    cmp_natural_ex(a, b, false)
}

/// Case-insensitive natural alphanumeric string comparator
/// (`"Item2" < "item10"`).
#[inline]
pub fn cmp_natural_ci(a: &str, b: &str) -> Ordering {
    cmp_natural_ex(a, b, true)
}

/// Natural alphanumeric comparator with configurable case folding.
///
/// Guaranteed to be:
/// - allocation-free,
/// - overflow-free for arbitrarily long numeric substrings, and
/// - a strict total order on `(a, b)` when `case_insensitive == false`
///   (and on case-folded strings when `case_insensitive == true`).
pub fn cmp_natural_ex(a: &str, b: &str, case_insensitive: bool) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut ia = 0_usize;
    let mut ib = 0_usize;
    let mut first_digit_len_tie = Ordering::Equal;

    while ia < ab.len() && ib < bb.len() {
        let a_is_digit = ab[ia].is_ascii_digit();
        let b_is_digit = bb[ib].is_ascii_digit();

        if a_is_digit && b_is_digit {
            let a_start = ia;
            while ia < ab.len() && ab[ia].is_ascii_digit() {
                ia += 1;
            }
            let b_start = ib;
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }

            let a_run = &ab[a_start..ia];
            let b_run = &bb[b_start..ib];
            let a_sig = strip_leading_zeros(a_run);
            let b_sig = strip_leading_zeros(b_run);

            let sig_len_ord = a_sig.len().cmp(&b_sig.len());
            if sig_len_ord != Ordering::Equal {
                return sig_len_ord;
            }
            let sig_ord = a_sig.cmp(b_sig);
            if sig_ord != Ordering::Equal {
                return sig_ord;
            }
            if first_digit_len_tie == Ordering::Equal {
                first_digit_len_tie = a_run.len().cmp(&b_run.len());
            }
            continue;
        }

        // Fast path for ASCII non-digits.
        if ab[ia] < 0x80 && bb[ib] < 0x80 {
            let ca = if case_insensitive {
                ab[ia].to_ascii_lowercase()
            } else {
                ab[ia]
            };
            let cb = if case_insensitive {
                bb[ib].to_ascii_lowercase()
            } else {
                bb[ib]
            };
            if ca != cb {
                return ca.cmp(&cb);
            }
            ia += 1;
            ib += 1;
            continue;
        }

        // UTF-8 character path.
        let ca = a[ia..].chars().next().unwrap_or('\0');
        let cb = b[ib..].chars().next().unwrap_or('\0');
        let ord = if case_insensitive {
            cmp_char_ci(ca, cb)
        } else {
            ca.cmp(&cb)
        };
        if ord != Ordering::Equal {
            return ord;
        }
        ia += ca.len_utf8();
        ib += cb.len_utf8();
    }

    (ab.len() - ia)
        .cmp(&(bb.len() - ib))
        .then(first_digit_len_tie)
}

#[inline]
fn strip_leading_zeros(digits: &[u8]) -> &[u8] {
    let mut i = 0_usize;
    while i < digits.len() && digits[i] == b'0' {
        i += 1;
    }
    &digits[i..]
}

#[inline]
fn cmp_char_ci(a: char, b: char) -> Ordering {
    let mut ia = a.to_lowercase();
    let mut ib = b.to_lowercase();
    loop {
        match (ia.next(), ib.next()) {
            (Some(ca), Some(cb)) => {
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

// ---------------------------------------------------------------------------
// Stable multi-key sorting helpers
// ---------------------------------------------------------------------------

/// Evaluates a multi-key comparison across `specs` in priority order.
///
/// For each active entry in `specs`, invokes `cmp_col(entry.column_index, a, b)`
/// and applies `entry.sort_direction`. Stops at the first non-`Equal` result.
#[inline]
pub fn cmp_specs_with<T, F>(a: &T, b: &T, specs: &[SortSpecEntry], mut cmp_col: F) -> Ordering
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    for entry in specs {
        if !entry.is_active() {
            continue;
        }
        let ord = entry.apply_ordering(cmp_col(entry.column_index, a, b));
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Evaluates a multi-key comparison directly against a core [`TableSortSpecs`].
#[inline]
pub fn cmp_table_specs_with<T, F>(
    a: &T,
    b: &T,
    specs: &TableSortSpecs,
    mut cmp_col: F,
) -> Ordering
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    for spec in &specs.specs {
        if matches!(spec.sort_direction, SortDirection::None) || spec.column_index < 0 {
            continue;
        }
        let ord = apply_sort_direction(spec.sort_direction, cmp_col(spec.column_index, a, b));
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Stably sorts `items` in place according to `specs`.
///
/// Because it delegates to Rust's stable [`slice::sort_by`], rows that compare
/// equal across all active sort keys preserve their original relative order.
pub fn sort_slice_by_specs<T, F>(items: &mut [T], specs: &[SortSpecEntry], mut cmp_col: F)
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    if specs.is_empty() || items.len() < 2 {
        return;
    }
    items.sort_by(|a, b| cmp_specs_with(a, b, specs, &mut cmp_col));
}

/// Stably sorts `items` in place according to `state.entries()`.
#[inline]
pub fn sort_slice_by_state<T, F>(items: &mut [T], state: &MultiSortState, cmp_col: F)
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    sort_slice_by_specs(items, state.entries(), cmp_col);
}

/// Stably sorts `items` in place according to a core [`TableSortSpecs`].
pub fn sort_slice_by_table_specs<T, F>(items: &mut [T], specs: &TableSortSpecs, mut cmp_col: F)
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    if specs.specs.is_empty() || items.len() < 2 {
        return;
    }
    items.sort_by(|a, b| cmp_table_specs_with(a, b, specs, &mut cmp_col));
}

/// Stably sorts an index permutation slice without moving rows in `items`.
///
/// Ties are additionally broken by original row index comparison inside
/// `slice::sort_by`, matching stable table-view indirection.
pub fn sort_indices_by_specs<T, F>(
    items: &[T],
    indices: &mut [usize],
    specs: &[SortSpecEntry],
    mut cmp_col: F,
) where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    if specs.is_empty() || indices.len() < 2 {
        return;
    }
    indices.sort_by(|&ia, &ib| cmp_specs_with(&items[ia], &items[ib], specs, &mut cmp_col));
}

/// Stably sorts an index permutation slice according to `state.entries()`.
#[inline]
pub fn sort_indices_by_state<T, F>(
    items: &[T],
    indices: &mut [usize],
    state: &MultiSortState,
    cmp_col: F,
) where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    sort_indices_by_specs(items, indices, state.entries(), cmp_col);
}

/// Returns `true` when `items` is already ordered according to `specs`.
pub fn is_sorted_by_specs<T, F>(items: &[T], specs: &[SortSpecEntry], mut cmp_col: F) -> bool
where
    F: FnMut(i16, &T, &T) -> Ordering,
{
    if specs.is_empty() || items.len() < 2 {
        return true;
    }
    for pair in items.windows(2) {
        if cmp_specs_with(&pair[0], &pair[1], specs, &mut cmp_col) == Ordering::Greater {
            return false;
        }
    }
    true
}

/// Compares a single field with a caller-supplied ascending comparator,
/// honoring `direction`.
#[inline]
pub fn cmp_field_with<T, K, E, C>(a: &T, b: &T, extract: E, cmp: C) -> Ordering
where
    E: Fn(&T) -> K,
    C: FnOnce(K, K) -> Ordering,
{
    cmp(extract(a), extract(b))
}

/// Helper comparing two rows by a borrowed string field with natural order.
#[inline]
pub fn cmp_field_natural<'a, T>(a: &'a T, b: &'a T, extract: impl Fn(&'a T) -> &'a str) -> Ordering {
    cmp_natural(extract(a), extract(b))
}

/// Helper comparing two rows by a borrowed string field with case-insensitive
/// natural order.
#[inline]
pub fn cmp_field_natural_ci<'a, T>(
    a: &'a T,
    b: &'a T,
    extract: impl Fn(&'a T) -> &'a str,
) -> Ordering {
    cmp_natural_ci(extract(a), extract(b))
}

/// Helper comparing two rows by a borrowed string field case-insensitively.
#[inline]
pub fn cmp_field_str_ci<'a, T>(a: &'a T, b: &'a T, extract: impl Fn(&'a T) -> &'a str) -> Ordering {
    cmp_str_ci(extract(a), extract(b))
}

/// Helper comparing two rows by an `f32` field (NaNs last).
#[inline]
pub fn cmp_field_f32<T>(a: &T, b: &T, extract: impl Fn(&T) -> f32) -> Ordering {
    cmp_f32(extract(a), extract(b))
}

/// Helper comparing two rows by an `f64` field (NaNs last).
#[inline]
pub fn cmp_field_f64<T>(a: &T, b: &T, extract: impl Fn(&T) -> f64) -> Ordering {
    cmp_f64(extract(a), extract(b))
}

/// Helper comparing two rows by an `Ord` integer field.
#[inline]
pub fn cmp_field_int<T, K: Ord>(a: &T, b: &T, extract: impl Fn(&T) -> K) -> Ordering {
    cmp_int(extract(a), extract(b))
}

// ---------------------------------------------------------------------------
// Sort-rank badge styling, layout & DrawList rendering
// ---------------------------------------------------------------------------

/// Visual silhouette of a multi-sort priority badge.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SortBadgeShape {
    /// Circular badge (default).
    #[default]
    Circle,
    /// Rounded rectangle pill badge.
    RoundedRect,
    /// Sharp rectangle badge.
    Square,
}

/// Placement of the sort-rank badge relative to the sort arrow triangle.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SortBadgePlacement {
    /// Badge placed to the right of the arrow (arrow on the left).
    #[default]
    RightOfArrow,
    /// Badge placed to the left of the arrow (arrow on the right).
    LeftOfArrow,
    /// Compact badge tucked into the cell's top-right corner while the arrow
    /// sits vertically centered beside the right edge.
    TopRightCorner,
}

/// Styling parameters for sort arrows and multi-sort rank badges.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SortBadgeStyle {
    /// Half-size (radius) of the directional sort arrow triangle.
    pub arrow_radius: f32,
    /// Packed RGBA8 color of the directional sort arrow triangle.
    pub arrow_color: u32,
    /// Radius for circular badges (and base half-height for pill/square badges).
    pub badge_radius: f32,
    /// Background fill color for primary rank (`rank == 0`).
    pub primary_bg_color: u32,
    /// Background fill color for secondary/tertiary ranks (`rank >= 1`).
    pub secondary_bg_color: u32,
    /// Optional border color drawn around the badge (`0` disables border).
    pub badge_border_color: u32,
    /// Border stroke thickness in pixels.
    pub badge_border_thickness: f32,
    /// Text / vector-digit color inside the badge.
    pub badge_text_color: u32,
    /// Horizontal gap between arrow and badge.
    pub gap: f32,
    /// Right/top margin inside the header cell rect.
    pub cell_margin_x: f32,
    /// Top margin used by [`SortBadgePlacement::TopRightCorner`].
    pub cell_margin_y: f32,
    /// Horizontal text padding inside `RoundedRect` / `Square` badges.
    pub padding_x: f32,
    /// Corner rounding used by [`SortBadgeShape::RoundedRect`].
    pub rounding: f32,
    /// Badge shape.
    pub shape: SortBadgeShape,
    /// Badge position relative to the arrow.
    pub placement: SortBadgePlacement,
    /// If `true`, draws rank badge `"1"` even when only one column is sorted.
    pub show_rank_when_single: bool,
    /// If `true`, draws crisp vector digits (`1`–`9`) when no populated
    /// [`FontAtlas`] is passed.
    pub draw_vector_digits_fallback: bool,
    /// Stroke thickness used for vector fallback digits.
    pub vector_digit_thickness: f32,
}

impl Default for SortBadgeStyle {
    fn default() -> Self {
        Self {
            arrow_radius: DEFAULT_SORT_ARROW_RADIUS,
            arrow_color: im_col32(235, 240, 248, 255),
            badge_radius: DEFAULT_SORT_BADGE_RADIUS,
            primary_bg_color: im_col32(66, 150, 250, 235),
            secondary_bg_color: im_col32(82, 92, 110, 220),
            badge_border_color: im_col32(255, 255, 255, 48),
            badge_border_thickness: DEFAULT_SORT_BADGE_BORDER_THICKNESS,
            badge_text_color: im_col32(255, 255, 255, 255),
            gap: DEFAULT_SORT_BADGE_GAP,
            cell_margin_x: 4.0,
            cell_margin_y: 2.0,
            padding_x: DEFAULT_SORT_BADGE_PADDING_X,
            rounding: DEFAULT_SORT_BADGE_ROUNDING,
            shape: SortBadgeShape::Circle,
            placement: SortBadgePlacement::RightOfArrow,
            show_rank_when_single: false,
            draw_vector_digits_fallback: true,
            vector_digit_thickness: 1.25,
        }
    }
}

impl SortBadgeStyle {
    /// Subtle flat style matching dark Dear ImGui tables.
    pub fn subtle() -> Self {
        Self {
            primary_bg_color: im_col32(74, 112, 160, 200),
            secondary_bg_color: im_col32(64, 68, 76, 190),
            badge_border_color: 0,
            ..Self::default()
        }
    }

    /// High-contrast style for accessibility and dense multi-sort headers.
    pub fn high_contrast() -> Self {
        Self {
            arrow_color: im_col32(255, 255, 255, 255),
            primary_bg_color: im_col32(245, 166, 35, 255),
            secondary_bg_color: im_col32(90, 175, 255, 255),
            badge_border_color: im_col32(16, 20, 28, 255),
            badge_border_thickness: 1.5,
            badge_text_color: im_col32(12, 14, 18, 255),
            show_rank_when_single: true,
            ..Self::default()
        }
    }

    /// Returns the background fill color for a zero-based rank.
    #[inline]
    pub const fn bg_color_for_rank(&self, rank_zero_based: usize) -> u32 {
        if rank_zero_based == 0 {
            self.primary_bg_color
        } else {
            self.secondary_bg_color
        }
    }
}

/// Computed screen-space geometry for a header sort arrow and optional rank
/// badge.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SortIndicatorLayout {
    /// Bounding rectangle enclosing arrow + badge (when visible).
    pub total_rect: Rect,
    /// Center of the directional sort arrow triangle.
    pub arrow_center: Vec2,
    /// Half-size (radius) of the directional sort arrow triangle.
    pub arrow_radius: f32,
    /// Bounding rectangle of the rank badge, when shown.
    pub badge_rect: Option<Rect>,
    /// Active sort direction.
    pub direction: SortDirection,
    /// 1-based rank number when the badge is shown.
    pub rank_display: Option<usize>,
    /// Whether the rank badge is shown.
    pub show_badge: bool,
}

/// Formats a zero-based sort rank as its 1-based ASCII label (`0 -> "1"`) into
/// a stack buffer with zero heap allocation.
#[inline]
pub fn format_rank_label(rank_zero_based: usize, buf: &mut [u8; 24]) -> &str {
    let mut val = rank_zero_based.saturating_add(1);
    let mut idx = buf.len();
    while val > 0 && idx > 0 {
        idx -= 1;
        buf[idx] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    if idx == buf.len() {
        idx -= 1;
        buf[idx] = b'1';
    }
    core::str::from_utf8(&buf[idx..]).unwrap_or("1")
}

/// Computes the pixel dimensions of a rank badge for `rank_zero_based`.
pub fn calc_sort_badge_size(
    rank_zero_based: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> Vec2 {
    let diameter = (style.badge_radius * 2.0).max(6.0);
    let mut buf = [0u8; 24];
    let label = format_rank_label(rank_zero_based, &mut buf);

    let text_w = match atlas {
        Some(a) if !a.glyphs.is_empty() => a.calc_text_size(label).x,
        _ => label.len() as f32 * (diameter * 0.52),
    };

    match style.shape {
        SortBadgeShape::Circle => {
            let side = diameter.max(text_w + style.padding_x);
            Vec2::new(side, side)
        }
        SortBadgeShape::RoundedRect | SortBadgeShape::Square => {
            let w = diameter.max(text_w + style.padding_x * 2.0);
            Vec2::new(w, diameter)
        }
    }
}

/// Computes total bounding size required for a sort indicator (arrow + optional
/// rank badge).
pub fn calc_sort_indicator_size(
    direction: SortDirection,
    show_badge: bool,
    rank_zero_based: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> Vec2 {
    if matches!(direction, SortDirection::None) {
        return Vec2::ZERO;
    }
    let arrow_d = style.arrow_radius.max(2.0) * 2.0;
    if !show_badge {
        return Vec2::new(arrow_d, arrow_d);
    }
    let badge_sz = calc_sort_badge_size(rank_zero_based, style, atlas);
    match style.placement {
        SortBadgePlacement::RightOfArrow | SortBadgePlacement::LeftOfArrow => {
            Vec2::new(arrow_d + style.gap + badge_sz.x, arrow_d.max(badge_sz.y))
        }
        SortBadgePlacement::TopRightCorner => {
            Vec2::new(arrow_d + style.gap * 0.5 + badge_sz.x, arrow_d.max(badge_sz.y))
        }
    }
}

/// Computes the exact screen-space layout of a sort arrow and optional rank
/// badge inside `cell_rect`.
///
/// Returns `None` when `direction == SortDirection::None` or `cell_rect` is
/// empty.
pub fn layout_sort_indicator(
    cell_rect: Rect,
    direction: SortDirection,
    sort_order: i16,
    active_sort_count: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> Option<SortIndicatorLayout> {
    if matches!(direction, SortDirection::None) || cell_rect.is_empty() {
        return None;
    }

    let arrow_r = style.arrow_radius.max(2.0);
    let rank_zero = sort_order.max(0) as usize;
    let show_badge =
        sort_order >= 0 && (active_sort_count > 1 || style.show_rank_when_single);
    let right_edge = cell_rect.max.x - style.cell_margin_x;
    let center_y = cell_rect.center().y;

    if !show_badge {
        let arrow_cx = right_edge - arrow_r;
        let total = Rect::from_coords(
            arrow_cx - arrow_r,
            center_y - arrow_r,
            arrow_cx + arrow_r,
            center_y + arrow_r,
        );
        return Some(SortIndicatorLayout {
            total_rect: total,
            arrow_center: Vec2::new(arrow_cx, center_y),
            arrow_radius: arrow_r,
            badge_rect: None,
            direction,
            rank_display: None,
            show_badge: false,
        });
    }

    let badge_sz = calc_sort_badge_size(rank_zero, style, atlas);
    let (arrow_cx, arrow_cy, badge_rect) = match style.placement {
        SortBadgePlacement::RightOfArrow => {
            let bx2 = right_edge;
            let bx1 = bx2 - badge_sz.x;
            let by1 = center_y - badge_sz.y * 0.5;
            let br = Rect::from_coords(bx1, by1, bx2, by1 + badge_sz.y);
            let acx = bx1 - style.gap - arrow_r;
            (acx, center_y, br)
        }
        SortBadgePlacement::LeftOfArrow => {
            let acx = right_edge - arrow_r;
            let bx2 = acx - arrow_r - style.gap;
            let bx1 = bx2 - badge_sz.x;
            let by1 = center_y - badge_sz.y * 0.5;
            let br = Rect::from_coords(bx1, by1, bx2, by1 + badge_sz.y);
            (acx, center_y, br)
        }
        SortBadgePlacement::TopRightCorner => {
            let bx2 = (cell_rect.max.x - style.cell_margin_y).max(cell_rect.min.x + badge_sz.x);
            let bx1 = bx2 - badge_sz.x;
            let by1 = cell_rect.min.y + style.cell_margin_y;
            let br = Rect::from_coords(bx1, by1, bx2, by1 + badge_sz.y);
            let acx = bx1 - style.gap * 0.5 - arrow_r;
            (acx, center_y, br)
        }
    };

    let arrow_rect = Rect::from_coords(
        arrow_cx - arrow_r,
        arrow_cy - arrow_r,
        arrow_cx + arrow_r,
        arrow_cy + arrow_r,
    );
    let mut total_rect = arrow_rect;
    total_rect.add_rect(badge_rect);

    Some(SortIndicatorLayout {
        total_rect,
        arrow_center: Vec2::new(arrow_cx, arrow_cy),
        arrow_radius: arrow_r,
        badge_rect: Some(badge_rect),
        direction,
        rank_display: Some(rank_zero + 1),
        show_badge: true,
    })
}

/// Draws a filled sort arrow triangle on `draw_list`.
///
/// Winding order is clockwise in screen coordinates (`+Y` down), matching
/// `rimgui::tables::table_header`:
/// - `Ascending` points **up**.
/// - `Descending` points **down**.
pub fn draw_sort_arrow(
    draw_list: &mut DrawList,
    center: Vec2,
    radius: f32,
    direction: SortDirection,
    col: u32,
) {
    if (col & IM_COL32_A_MASK) == 0 || radius < 1.0 {
        return;
    }
    match direction {
        SortDirection::Ascending => {
            draw_list.add_triangle_filled(
                Vec2::new(center.x, center.y - radius),
                Vec2::new(center.x + radius, center.y + radius),
                Vec2::new(center.x - radius, center.y + radius),
                col,
            );
        }
        SortDirection::Descending => {
            draw_list.add_triangle_filled(
                Vec2::new(center.x - radius, center.y - radius),
                Vec2::new(center.x + radius, center.y - radius),
                Vec2::new(center.x, center.y + radius),
                col,
            );
        }
        SortDirection::None => {}
    }
}

/// Draws a multi-sort priority rank badge inside `rect` on `draw_list`.
///
/// When `atlas` contains loaded font glyphs, the 1-based rank label is drawn
/// with [`DrawList::add_text_with_atlas`]. Otherwise, if
/// `style.draw_vector_digits_fallback` is enabled, compact vector stroke digits
/// are rendered directly on `draw_list`.
pub fn draw_sort_rank_badge(
    draw_list: &mut DrawList,
    rect: Rect,
    rank_zero_based: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) {
    if rect.is_empty() {
        return;
    }

    let bg_col = style.bg_color_for_rank(rank_zero_based);
    let border_col = style.badge_border_color;
    let draw_border =
        (border_col & IM_COL32_A_MASK) != 0 && style.badge_border_thickness > 0.0;
    let center = rect.center();

    match style.shape {
        SortBadgeShape::Circle => {
            let r = (rect.width().min(rect.height()) * 0.5).max(0.5);
            draw_list.add_circle_filled_ex(center, r, bg_col, 16);
            if draw_border {
                draw_list.add_circle_ex(center, r, border_col, 16, style.badge_border_thickness);
            }
        }
        SortBadgeShape::RoundedRect => {
            let rounding = style
                .rounding
                .min(rect.width().min(rect.height()) * 0.5)
                .max(0.0);
            draw_list.add_rect_filled_ex(
                rect.min,
                rect.max,
                bg_col,
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            if draw_border {
                draw_list.add_rect_ex(
                    rect.min,
                    rect.max,
                    border_col,
                    rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    style.badge_border_thickness,
                );
            }
        }
        SortBadgeShape::Square => {
            draw_list.add_rect_filled(rect.min, rect.max, bg_col);
            if draw_border {
                draw_list.add_rect_ex(
                    rect.min,
                    rect.max,
                    border_col,
                    0.0,
                    DrawFlags::NONE,
                    style.badge_border_thickness,
                );
            }
        }
    }

    if (style.badge_text_color & IM_COL32_A_MASK) == 0 {
        return;
    }

    let mut buf = [0u8; 24];
    let label = format_rank_label(rank_zero_based, &mut buf);

    if let Some(a) = atlas {
        if !a.glyphs.is_empty() {
            let text_sz = a.calc_text_size(label);
            let pos = Vec2::new(
                center.x - text_sz.x * 0.5,
                center.y - text_sz.y * 0.5,
            );
            draw_list.add_text_with_atlas(a, pos, style.badge_text_color, label);
            return;
        }
    }

    if style.draw_vector_digits_fallback {
        draw_vector_number(
            draw_list,
            rect,
            label,
            style.badge_text_color,
            style.vector_digit_thickness.max(0.75),
        );
    }
}

/// Computes layout and draws both the directional sort arrow and (when
/// applicable) the priority rank badge inside `cell_rect`.
pub fn draw_sort_rank_badge_ex(
    draw_list: &mut DrawList,
    cell_rect: Rect,
    direction: SortDirection,
    sort_order: i16,
    active_sort_count: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> Option<SortIndicatorLayout> {
    let layout = layout_sort_indicator(
        cell_rect,
        direction,
        sort_order,
        active_sort_count,
        style,
        atlas,
    )?;

    draw_sort_arrow(
        draw_list,
        layout.arrow_center,
        layout.arrow_radius,
        layout.direction,
        style.arrow_color,
    );

    if let Some(badge_rect) = layout.badge_rect {
        draw_sort_rank_badge(
            draw_list,
            badge_rect,
            sort_order.max(0) as usize,
            style,
            atlas,
        );
    }

    Some(layout)
}

/// Draws the sort arrow and rank badge for a [`SortSpecEntry`].
#[inline]
pub fn draw_column_sort_indicator(
    draw_list: &mut DrawList,
    cell_rect: Rect,
    entry: SortSpecEntry,
    active_sort_count: usize,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> Option<SortIndicatorLayout> {
    if !entry.is_active() {
        return None;
    }
    draw_sort_rank_badge_ex(
        draw_list,
        cell_rect,
        entry.sort_direction,
        entry.sort_order,
        active_sort_count,
        style,
        atlas,
    )
}

/// Draws sort arrows and rank badges for every active entry in `state` whose
/// column index falls inside `header_rects`.
///
/// Returns the number of indicators drawn.
pub fn draw_table_sort_indicators(
    draw_list: &mut DrawList,
    header_rects: &[Rect],
    state: &MultiSortState,
    style: &SortBadgeStyle,
    atlas: Option<&FontAtlas>,
) -> usize {
    let total = state.len();
    let mut drawn = 0_usize;
    for entry in state.entries() {
        if !entry.is_active() {
            continue;
        }
        let col_idx = entry.column_index as usize;
        if let Some(&rect) = header_rects.get(col_idx) {
            if draw_column_sort_indicator(draw_list, rect, *entry, total, style, atlas).is_some() {
                drawn += 1;
            }
        }
    }
    drawn
}

/// Renders a short ASCII digit string centered inside `rect` using crisp
/// 7-segment vector strokes so rank badges remain readable without a TTF font
/// atlas.
fn draw_vector_number(
    draw_list: &mut DrawList,
    rect: Rect,
    label: &str,
    col: u32,
    thickness: f32,
) {
    let n = label.len();
    if n == 0 {
        return;
    }
    let inner_w = (rect.width() * 0.56).max(2.0);
    let inner_h = (rect.height() * 0.56).max(3.0);
    let gap = if n > 1 { 1.5 } else { 0.0 };
    let digit_w = ((inner_w - gap * (n - 1) as f32) / n as f32).max(1.5);
    let total_w = digit_w * n as f32 + gap * (n - 1) as f32;
    let start_x = rect.center().x - total_w * 0.5;
    let start_y = rect.center().y - inner_h * 0.5;

    for (i, b) in label.bytes().enumerate() {
        let digit = if b.is_ascii_digit() { b - b'0' } else { continue };
        let x1 = start_x + i as f32 * (digit_w + gap);
        let box_rect = Rect::from_coords(x1, start_y, x1 + digit_w, start_y + inner_h);
        draw_vector_digit(draw_list, box_rect, digit, col, thickness);
    }
}

/// Draws a single 7-segment vector digit (`0..=9`) inside `rect`.
fn draw_vector_digit(draw_list: &mut DrawList, rect: Rect, digit: u8, col: u32, thickness: f32) {
    // Bit layout: top(0), top-right(1), bot-right(2), bot(3), bot-left(4),
    // top-left(5), mid(6).
    const SEGMENTS: [u8; 10] = [
        0b011_1111, // 0
        0b000_0110, // 1
        0b101_1011, // 2
        0b100_1111, // 3
        0b110_0110, // 4
        0b110_1101, // 5
        0b111_1101, // 6
        0b000_0111, // 7
        0b111_1111, // 8
        0b110_1111, // 9
    ];

    if digit > 9 {
        return;
    }
    let mask = SEGMENTS[digit as usize];
    let x1 = rect.min.x;
    let x2 = rect.max.x;
    let y1 = rect.min.y;
    let ym = (rect.min.y + rect.max.y) * 0.5;
    let y2 = rect.max.y;

    if (mask & (1 << 0)) != 0 {
        draw_list.add_line(Vec2::new(x1, y1), Vec2::new(x2, y1), col, thickness);
    }
    if (mask & (1 << 1)) != 0 {
        draw_list.add_line(Vec2::new(x2, y1), Vec2::new(x2, ym), col, thickness);
    }
    if (mask & (1 << 2)) != 0 {
        draw_list.add_line(Vec2::new(x2, ym), Vec2::new(x2, y2), col, thickness);
    }
    if (mask & (1 << 3)) != 0 {
        draw_list.add_line(Vec2::new(x1, y2), Vec2::new(x2, y2), col, thickness);
    }
    if (mask & (1 << 4)) != 0 {
        draw_list.add_line(Vec2::new(x1, ym), Vec2::new(x1, y2), col, thickness);
    }
    if (mask & (1 << 5)) != 0 {
        draw_list.add_line(Vec2::new(x1, y1), Vec2::new(x1, ym), col, thickness);
    }
    if (mask & (1 << 6)) != 0 {
        draw_list.add_line(Vec2::new(x1, ym), Vec2::new(x2, ym), col, thickness);
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::tables::TableColumn;
    use crate::types::IM_COL32_WHITE;

    #[derive(Clone, Debug, PartialEq)]
    struct Row {
        id: i32,
        name: &'static str,
        score: f32,
        group: &'static str,
    }

    fn sample_rows() -> Vec<Row> {
        vec![
            Row {
                id: 1,
                name: "item10",
                score: 50.0,
                group: "beta",
            },
            Row {
                id: 2,
                name: "item2",
                score: 80.0,
                group: "Alpha",
            },
            Row {
                id: 3,
                name: "item1",
                score: 80.0,
                group: "alpha",
            },
            Row {
                id: 4,
                name: "item20",
                score: 30.0,
                group: "Beta",
            },
            Row {
                id: 5,
                name: "Item3",
                score: 80.0,
                group: "alpha",
            },
        ]
    }

    fn cmp_row(col: i16, a: &Row, b: &Row) -> Ordering {
        match col {
            0 => cmp_int(a.id, b.id),
            1 => cmp_natural_ci(a.name, b.name),
            2 => cmp_f32(a.score, b.score),
            3 => cmp_str_ci(a.group, b.group),
            _ => Ordering::Equal,
        }
    }

    fn assert_draw_list_valid(list: &DrawList) {
        for cmd in &list.cmd_buffer {
            let end = cmd.idx_offset as usize + cmd.elem_count as usize;
            assert!(end <= list.idx_buffer.len(), "cmd idx range out of bounds");
            for &idx in &list.idx_buffer[cmd.idx_offset as usize..end] {
                assert!(
                    (cmd.vtx_offset + idx) < list.vtx_buffer.len() as u32,
                    "vertex index out of bounds"
                );
            }
        }
    }

    fn make_mock_atlas() -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = 7;
        for ch in '0'..='9' {
            atlas.glyphs.insert(
                ch,
                FontGlyph {
                    codepoint: ch,
                    advance_x: 6.0,
                    x0: 0.0,
                    y0: 0.0,
                    x1: 5.0,
                    y1: 9.0,
                    u0: 0.0,
                    v0: 0.0,
                    u1: 0.5,
                    v1: 0.5,
                },
            );
        }
        atlas
    }

    // --- Direction cycling tests ---

    #[test]
    fn bistate_cycling_asc_and_desc_preferred() {
        assert_eq!(
            next_sort_direction_bistate(SortDirection::None, false),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction_bistate(SortDirection::Ascending, false),
            SortDirection::Descending
        );
        assert_eq!(
            next_sort_direction_bistate(SortDirection::Descending, false),
            SortDirection::Ascending
        );

        assert_eq!(
            next_sort_direction_bistate(SortDirection::None, true),
            SortDirection::Descending
        );
        assert_eq!(
            next_sort_direction_bistate(SortDirection::Descending, true),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction_bistate(SortDirection::Ascending, true),
            SortDirection::Descending
        );
    }

    #[test]
    fn tristate_cycling_asc_and_desc_preferred() {
        assert_eq!(
            next_sort_direction_tristate(SortDirection::None, false),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction_tristate(SortDirection::Ascending, false),
            SortDirection::Descending
        );
        assert_eq!(
            next_sort_direction_tristate(SortDirection::Descending, false),
            SortDirection::None
        );

        assert_eq!(
            next_sort_direction_tristate(SortDirection::None, true),
            SortDirection::Descending
        );
        assert_eq!(
            next_sort_direction_tristate(SortDirection::Descending, true),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction_tristate(SortDirection::Ascending, true),
            SortDirection::None
        );
    }

    #[test]
    fn cycle_config_restricted_directions_and_no_sort() {
        let asc_only_bi = SortCycleConfig {
            no_sort_descending: true,
            ..SortCycleConfig::bistate()
        };
        assert_eq!(
            next_sort_direction(SortDirection::None, asc_only_bi),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction(SortDirection::Ascending, asc_only_bi),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction(SortDirection::Descending, asc_only_bi),
            SortDirection::Ascending
        );

        let asc_only_tri = SortCycleConfig {
            no_sort_descending: true,
            ..SortCycleConfig::tristate()
        };
        assert_eq!(
            next_sort_direction(SortDirection::None, asc_only_tri),
            SortDirection::Ascending
        );
        assert_eq!(
            next_sort_direction(SortDirection::Ascending, asc_only_tri),
            SortDirection::None
        );

        let desc_only_tri = SortCycleConfig {
            no_sort_ascending: true,
            prefer_descending: true,
            ..SortCycleConfig::tristate()
        };
        assert_eq!(
            next_sort_direction(SortDirection::None, desc_only_tri),
            SortDirection::Descending
        );
        assert_eq!(
            next_sort_direction(SortDirection::Descending, desc_only_tri),
            SortDirection::None
        );

        let disabled = SortCycleConfig {
            no_sort: true,
            ..SortCycleConfig::tristate()
        };
        assert!(!disabled.can_sort());
        assert_eq!(
            next_sort_direction(SortDirection::Ascending, disabled),
            SortDirection::None
        );
        assert_eq!(disabled.sanitize_direction(SortDirection::Descending), SortDirection::None);
    }

    #[test]
    fn cycle_config_from_table_and_column_flags() {
        let cfg = SortCycleConfig::from_flags(
            TableFlags::SORTABLE | TableFlags::SORT_TRISTATE,
            TableColumnFlags::PREFER_SORT_DESCENDING,
        );
        assert!(cfg.can_sort());
        assert!(cfg.tristate);
        assert!(cfg.prefer_descending);
        assert_eq!(cfg.preferred_direction(), SortDirection::Descending);

        let not_sortable = SortCycleConfig::from_flags(TableFlags::NONE, TableColumnFlags::NONE);
        assert!(!not_sortable.can_sort());

        let no_sort_col =
            SortCycleConfig::from_flags(TableFlags::SORTABLE, TableColumnFlags::NO_SORT);
        assert!(!no_sort_col.can_sort());

        let mut col = TableColumn::default();
        col.flags = TableColumnFlags::PREFER_SORT_DESCENDING;
        col.sort_direction = SortDirection::None;
        assert_eq!(
            next_sort_direction_for_column(&col, TableFlags::SORTABLE),
            SortDirection::Descending
        );
        col.sort_direction = SortDirection::Descending;
        assert_eq!(
            next_sort_direction_for_column(&col, TableFlags::SORTABLE | TableFlags::SORT_TRISTATE),
            SortDirection::Ascending
        );
    }

    #[test]
    fn direction_helpers_invert_symbol_and_ordering() {
        assert_eq!(invert_sort_direction(SortDirection::None), SortDirection::None);
        assert_eq!(
            invert_sort_direction(SortDirection::Ascending),
            SortDirection::Descending
        );
        assert_eq!(
            invert_sort_direction(SortDirection::Descending),
            SortDirection::Ascending
        );
        assert_eq!(sort_direction_symbol(SortDirection::None), "");
        assert_eq!(sort_direction_symbol(SortDirection::Ascending), "^");
        assert_eq!(sort_direction_symbol(SortDirection::Descending), "v");
        assert_eq!(sort_direction_name(SortDirection::Ascending), "Ascending");
        assert_eq!(sort_direction_name(SortDirection::Descending), "Descending");
        assert_eq!(sort_direction_name(SortDirection::None), "None");
        assert_eq!(
            apply_sort_direction(SortDirection::None, Ordering::Less),
            Ordering::Equal
        );
        assert_eq!(
            apply_sort_direction(SortDirection::Ascending, Ordering::Less),
            Ordering::Less
        );
        assert_eq!(
            apply_sort_direction(SortDirection::Descending, Ordering::Less),
            Ordering::Greater
        );
    }

    // --- SortSpecEntry tests ---

    #[test]
    fn sort_spec_entry_conversions_and_predicates() {
        let entry = SortSpecEntry::new(2, Id(0x1234), 0, SortDirection::Descending);
        assert!(entry.is_active());
        assert!(entry.is_descending());
        assert!(!entry.is_ascending());
        assert!(entry.is_primary());
        assert_eq!(entry.display_rank(), Some(1));
        assert!(entry.matches_column(99, Id(0x1234)));
        assert!(!entry.matches_column(2, Id(0x9999)));
        assert!(entry.matches_column(2, Id::INVALID));

        let spec: TableColumnSortSpec = entry.into();
        let roundtrip = SortSpecEntry::from(spec);
        assert_eq!(entry, roundtrip);

        let rev = entry.reversed();
        assert_eq!(rev.sort_direction, SortDirection::Ascending);
        assert_eq!(rev.apply_ordering(Ordering::Less), Ordering::Less);
        assert_eq!(entry.apply_ordering(Ordering::Less), Ordering::Greater);

        let inactive = SortSpecEntry::from_column_index(1, SortDirection::None);
        assert!(!inactive.is_active());
        assert_eq!(inactive.display_rank(), None);
        assert!(!inactive.is_primary());
    }

    #[test]
    fn sort_spec_entry_from_table_column() {
        let mut col = TableColumn::default();
        col.user_id = Id(42);
        col.sort_direction = SortDirection::None;
        col.sort_order = -1;
        assert_eq!(SortSpecEntry::from_table_column(3, &col), None);

        col.sort_direction = SortDirection::Ascending;
        col.sort_order = 1;
        let entry = SortSpecEntry::from_table_column(3, &col).unwrap();
        assert_eq!(entry.column_index, 3);
        assert_eq!(entry.column_user_id, Id(42));
        assert_eq!(entry.sort_order, 1);
        assert_eq!(entry.display_rank(), Some(2));
    }

    // --- MultiSortState tests ---

    #[test]
    fn multi_sort_state_plain_and_shift_click_workflow() {
        let mut state = MultiSortState::from_table_flags(
            TableFlags::SORTABLE | TableFlags::SORT_MULTI | TableFlags::SORT_TRISTATE,
        );
        let tri = SortCycleConfig::tristate();

        let r0 = state.handle_header_click(0, Id(10), tri, SortClickModifiers::NONE);
        assert!(r0.changed);
        assert_eq!(r0.kind, SortChangeKind::SetPrimary);
        assert_eq!(state.direction_for(0), SortDirection::Ascending);
        assert_eq!(state.generation(), 1);
        assert!(state.take_dirty());
        assert!(!state.is_dirty());

        // Shift-click column 1 adds secondary key.
        let r1 = state.handle_header_click(1, Id(11), tri, SortClickModifiers::SHIFT);
        assert!(r1.changed);
        assert_eq!(r1.kind, SortChangeKind::AddedSecondary);
        assert_eq!(state.len(), 2);
        assert!(state.is_multi());
        assert_eq!(state.display_rank_for(0), Some(1));
        assert_eq!(state.display_rank_for(1), Some(2));

        // Shift-click column 1 cycles Asc -> Desc -> None (removed).
        let r2 = state.handle_header_click(1, Id(11), tri, SortClickModifiers::SHIFT);
        assert_eq!(r2.kind, SortChangeKind::UpdatedDirection);
        assert_eq!(state.direction_for(1), SortDirection::Descending);
        let r3 = state.handle_header_click(1, Id(11), tri, SortClickModifiers::SHIFT);
        assert_eq!(r3.kind, SortChangeKind::Removed);
        assert_eq!(state.len(), 1);

        // Add column 2 and 3, then plain-click column 2 replaces stack.
        state.handle_header_click(2, Id(12), tri, SortClickModifiers::SHIFT);
        state.handle_header_click(3, Id(13), tri, SortClickModifiers::SHIFT);
        assert_eq!(state.len(), 3);
        let r4 = state.handle_header_click(2, Id(12), tri, SortClickModifiers::NONE);
        assert_eq!(r4.kind, SortChangeKind::SetPrimary);
        assert_eq!(state.len(), 1);
        assert_eq!(state.direction_for(2), SortDirection::Descending);
    }

    #[test]
    fn shift_ctrl_promote_and_demote_helpers() {
        let mut state = MultiSortState::new();
        let bi = SortCycleConfig::bistate();
        let tri = SortCycleConfig::tristate();

        state.handle_header_click(0, Id(1), bi, SortClickModifiers::NONE);
        state.handle_header_click(1, Id(2), bi, SortClickModifiers::SHIFT);
        state.handle_header_click(2, Id(3), bi, SortClickModifiers::SHIFT);
        assert_eq!(state.format_summary(), "#1 col0^, #2 col1^, #3 col2^");

        // Shift+Ctrl click promotes col 2 to rank 0 preserving direction.
        let promoted = state.handle_header_click(2, Id(3), bi, SortClickModifiers::SHIFT_CTRL);
        assert_eq!(promoted.kind, SortChangeKind::Promoted);
        assert_eq!(promoted.previous_rank, Some(2));
        assert_eq!(promoted.new_rank, Some(0));
        assert_eq!(state.format_summary(), "#1 col2^, #2 col0^, #3 col1^");

        // Demote col 2 back to lowest priority.
        let demoted = state.shift_demote_or_cycle(2, Id(3), tri);
        assert_eq!(demoted.kind, SortChangeKind::Demoted);
        assert_eq!(demoted.new_rank, Some(2));
        assert_eq!(state.format_summary(), "#1 col0^, #2 col1^, #3 col2^");

        // Calling shift_demote_or_cycle on the already-last column cycles it.
        let cycled = state.shift_demote_or_cycle(2, Id(3), tri);
        assert_eq!(cycled.kind, SortChangeKind::UpdatedDirection);
        assert_eq!(state.direction_for(2), SortDirection::Descending);

        // Alt-click removes column 1 and compacts ranks.
        let removed = state.handle_header_click(1, Id(2), tri, SortClickModifiers::ALT);
        assert_eq!(removed.kind, SortChangeKind::Removed);
        assert_eq!(state.format_summary(), "#1 col0^, #2 col2v");
    }

    #[test]
    fn shift_promote_toggle_direction_option() {
        let mut state = MultiSortState::new();
        state.set_shift_click_toggles_direction(true);
        let bi = SortCycleConfig::bistate();
        state.set_column(0, Id(1), SortDirection::Ascending);
        state.set_column(1, Id(2), SortDirection::Ascending);

        let res = state.shift_promote_or_cycle(1, Id(2), bi);
        assert_eq!(res.kind, SortChangeKind::Promoted);
        assert_eq!(res.new_direction, SortDirection::Descending);
        assert_eq!(state.primary().unwrap().column_index, 1);
    }

    #[test]
    fn explicit_rank_actions_and_rotations() {
        let mut state = MultiSortState::new();
        state.set_column(0, Id::INVALID, SortDirection::Ascending);
        state.set_column(1, Id::INVALID, SortDirection::Descending);
        state.set_column(2, Id::INVALID, SortDirection::Ascending);

        assert!(state.apply_rank_action(2, SortRankAction::MoveUp));
        assert_eq!(state.format_summary(), "#1 col0^, #2 col2^, #3 col1v");

        assert!(state.apply_rank_action(2, SortRankAction::MoveDown));
        assert_eq!(state.format_summary(), "#1 col0^, #2 col1v, #3 col2^");

        assert!(state.promote_column(2));
        assert_eq!(state.format_summary(), "#1 col2^, #2 col0^, #3 col1v");

        assert!(state.demote_column(2));
        assert_eq!(state.format_summary(), "#1 col0^, #2 col1v, #3 col2^");

        assert!(state.swap_ranks(0, 2));
        assert_eq!(state.format_summary(), "#1 col2^, #2 col1v, #3 col0^");

        assert!(state.rotate_ranks_left());
        assert_eq!(state.format_summary(), "#1 col1v, #2 col0^, #3 col2^");

        assert!(state.rotate_ranks_right());
        assert_eq!(state.format_summary(), "#1 col2^, #2 col1v, #3 col0^");

        assert!(!state.move_rank_up(2));
        assert!(!state.move_rank_down(0));
        assert!(!state.swap_ranks(1, 1));
        assert!(!state.swap_ranks(0, 99));
    }

    #[test]
    fn max_specs_eviction_and_default_sort() {
        let mut state = MultiSortState::new().with_max_specs(Some(2));
        assert!(state.set_default_sort(0, Id(10), SortDirection::Ascending));
        assert!(!state.set_default_sort(1, Id(11), SortDirection::Descending));

        state.set_column(1, Id(11), SortDirection::Descending);
        assert_eq!(state.len(), 2);

        state.set_column(2, Id(12), SortDirection::Ascending);
        assert_eq!(state.len(), 2);
        assert_eq!(state.entries()[0].column_index, 0);
        assert_eq!(state.entries()[1].column_index, 2);

        state.set_max_specs(Some(1));
        assert_eq!(state.len(), 1);
        assert_eq!(state.entries()[0].column_index, 0);
    }

    #[test]
    fn normalize_remap_and_resolve_user_ids() {
        let mut state = MultiSortState::new();
        let raw = vec![
            SortSpecEntry::new(2, Id(20), 5, SortDirection::Descending),
            SortSpecEntry::new(0, Id(10), 1, SortDirection::Ascending),
            SortSpecEntry::new(0, Id(10), 9, SortDirection::Descending), // duplicate
            SortSpecEntry::new(3, Id(30), 2, SortDirection::None),       // inactive
            SortSpecEntry::new(-1, Id(40), 0, SortDirection::Ascending), // invalid index
        ];
        assert!(state.replace_entries(&raw));
        assert_eq!(state.format_summary(), "#1 col0^, #2 col2v");

        // Column 0 moves to 1, col 1 dropped, col 2 moves to 0.
        assert!(state.remap_column_indices(&[Some(1), None, Some(0)]));
        assert_eq!(state.format_summary(), "#1 col1^, #2 col0v");

        // Resolve indices from TableColumn user IDs.
        let mut cols = [
            TableColumn::default(),
            TableColumn::default(),
            TableColumn::default(),
        ];
        cols[0].user_id = Id(999);
        cols[1].user_id = Id(20);
        cols[2].user_id = Id(10);
        assert!(state.resolve_indices_from_user_ids(&cols));
        assert_eq!(state.format_summary(), "#1 col2^, #2 col1v");
    }

    #[test]
    fn table_sort_specs_and_table_sync_roundtrip() {
        let mut state = MultiSortState::new();
        state.set_column(1, Id(101), SortDirection::Descending);
        state.set_column(0, Id(100), SortDirection::Ascending);

        let mut specs = TableSortSpecs::default();
        state.write_to_table_sort_specs(&mut specs);
        assert_eq!(specs.specs.len(), 2);
        assert!(specs.specs_dirty);
        assert_eq!(specs.specs[0].column_index, 1);
        assert_eq!(specs.specs[1].column_index, 0);

        let mut loaded = MultiSortState::new();
        assert!(loaded.load_from_table_sort_specs(&specs));
        assert_eq!(loaded.entries(), state.entries());

        let mut cols = vec![TableColumn::default(), TableColumn::default()];
        cols[0].user_id = Id(100);
        cols[1].user_id = Id(101);
        let mut table = Table {
            id: Id(1),
            idx: 0,
            flags: TableFlags::SORTABLE | TableFlags::SORT_MULTI,
            columns: cols,
            columns_count: 2,
            decl_columns_count: 2,
            is_layout_locked: false,
            freeze_cols_request: 0,
            freeze_rows_request: 0,
            outer_rect: Rect::ZERO,
            inner_rect: Rect::ZERO,
            work_rect: Rect::ZERO,
            inner_clip_rect: Rect::ZERO,
            cell_padding: Vec2::new(4.0, 2.0),
            current_row: -1,
            current_column: -1,
            row_pos_y1: 0.0,
            row_pos_y2: 0.0,
            row_min_height: 0.0,
            row_flags: crate::tables::TableRowFlags::NONE,
            header_row_height: 0.0,
            is_inside_row: false,
            cell_clip_pushed: false,
            row_bg_color: [0, 0],
            sort_specs: TableSortSpecs::default(),
            sort_specs_dirty: false,
            is_sort_specs_multi: false,
            is_resized_once: false,
            held_resize_column: None,
            backup_cursor_pos: Vec2::ZERO,
            backup_cursor_max_pos: Vec2::ZERO,
            backup_work_rect: Rect::ZERO,
            backup_clip_rect: Rect::ZERO,
            backup_indent: 0.0,
            draw_list_splitter: crate::draw::DrawListSplitter::new(),
            header_label_buf: String::new(),
            last_table_height: 0.0,
            last_frame_active: 0,
        };

        state.apply_to_table(&mut table);
        assert!(table.is_sort_specs_multi);
        assert!(table.sort_specs_dirty);
        assert!(table.columns[0].flags.contains(TableColumnFlags::IS_SORTED));
        assert!(table.columns[1].flags.contains(TableColumnFlags::IS_SORTED));
        assert_eq!(table.columns[1].sort_order, 0);
        assert_eq!(table.columns[0].sort_order, 1);

        let mut from_table = MultiSortState::new();
        assert!(from_table.load_from_table(&table));
        assert_eq!(from_table.entries(), state.entries());
    }

    // --- Comparator tests ---

    #[test]
    fn numeric_and_option_comparators() {
        assert_eq!(cmp_int(-5, 3), Ordering::Less);
        assert_eq!(cmp_i64(10, 10), Ordering::Equal);
        assert_eq!(cmp_u64(u64::MAX, 0), Ordering::Greater);
        assert_eq!(cmp_usize(2, 10), Ordering::Less);
        assert_eq!(cmp_bool(false, true), Ordering::Less);

        assert_eq!(cmp_option(None::<&i32>, Some(&1), true, |a, b| cmp_int(*a, *b)), Ordering::Greater);
        assert_eq!(cmp_option(None::<&i32>, Some(&1), false, |a, b| cmp_int(*a, *b)), Ordering::Less);
        assert_eq!(cmp_option(Some(&2), Some(&5), true, |a, b| cmp_int(*a, *b)), Ordering::Less);
        assert_eq!(cmp_option(None::<&i32>, None::<&i32>, true, |a, b| cmp_int(*a, *b)), Ordering::Equal);

        assert_eq!(cmp_f32(-0.0, 0.0), Ordering::Equal);
        assert_eq!(cmp_f32(1.0, f32::NAN), Ordering::Less);
        assert_eq!(cmp_f32(f32::NAN, f32::NAN), Ordering::Equal);
        assert_eq!(cmp_f32_nan_first(f32::NAN, -100.0), Ordering::Less);
        assert_eq!(cmp_f64(f64::NEG_INFINITY, f64::INFINITY), Ordering::Less);
        assert_eq!(cmp_f64_nan_last(f64::NAN, f64::INFINITY), Ordering::Greater);
        assert_eq!(cmp_f64_nan_first(f64::NAN, f64::NEG_INFINITY), Ordering::Less);
    }

    #[test]
    fn string_and_case_insensitive_comparators() {
        assert_eq!(cmp_str("Alpha", "alpha"), Ordering::Less);
        assert_eq!(cmp_str_ascii_ci("Alpha", "alpha"), Ordering::Equal);
        assert_eq!(cmp_str_ascii_ci_then_exact("Alpha", "alpha"), Ordering::Less);
        assert_eq!(cmp_str_ci("Äpfel", "äpfel"), Ordering::Equal);
        assert_eq!(cmp_str_ci("zebra", "Alpha"), Ordering::Greater);
        assert_eq!(cmp_str_ci_then_exact("Beta", "beta"), Ordering::Less);
    }

    #[test]
    fn natural_alphanumeric_compare_basics_and_overflow() {
        assert_eq!(cmp_natural("item2", "item10"), Ordering::Less);
        assert_eq!(cmp_natural("item10", "item2"), Ordering::Greater);
        assert_eq!(cmp_natural("item2", "item02"), Ordering::Less);
        assert_eq!(cmp_natural("item02", "item10"), Ordering::Less);
        assert_eq!(cmp_natural("v1.2.10", "v1.2.3"), Ordering::Greater);
        assert_eq!(cmp_natural("", ""), Ordering::Equal);
        assert_eq!(cmp_natural("", "0"), Ordering::Less);
        assert_eq!(cmp_natural("a", "a1"), Ordering::Less);

        // Overflow-proof huge integer comparison.
        let huge_a = "file_99999999999999999999999999999999999999";
        let huge_b = "file_100000000000000000000000000000000000000";
        assert_eq!(cmp_natural(huge_a, huge_b), Ordering::Less);
        assert_eq!(cmp_natural("file_00000000000000000000000002", "file_10"), Ordering::Less);

        // Case-insensitive natural sort.
        assert_eq!(cmp_natural_ci("Item2", "item10"), Ordering::Less);
        assert_eq!(cmp_natural_ci("item2", "ITEM2"), Ordering::Equal);
        assert_eq!(cmp_natural_ci("a2", "B1"), Ordering::Less);
    }

    #[test]
    fn natural_compare_strict_weak_order_transitivity() {
        let items = [
            "", "0", "00", "1", "01", "001", "2", "10", "a", "a0", "a1", "a01", "a1a", "a1b",
            "a01a", "a01b", "a2", "a10", "item1", "item02", "item2", "item10", "item10a",
            "item10b",
        ];

        for &x in &items {
            assert_eq!(cmp_natural(x, x), Ordering::Equal);
            for &y in &items {
                assert_eq!(cmp_natural(x, y), cmp_natural(y, x).reverse());
                for &z in &items {
                    let xy = cmp_natural(x, y);
                    let yz = cmp_natural(y, z);
                    if xy != Ordering::Greater && yz != Ordering::Greater {
                        assert_ne!(
                            cmp_natural(x, z),
                            Ordering::Greater,
                            "transitivity failed for {x:?} <= {y:?} <= {z:?}"
                        );
                    }
                }
            }
        }
    }

    // --- Stable multi-key sorting tests ---

    #[test]
    fn stable_multi_key_sort_slice_and_indices() {
        let mut rows = sample_rows();
        let mut state = MultiSortState::new();
        // Primary: score DESC, Secondary: name natural CI ASC.
        state.set_column(2, Id::INVALID, SortDirection::Descending);
        state.set_column(1, Id::INVALID, SortDirection::Ascending);

        sort_slice_by_state(&mut rows, &state, cmp_row);
        assert!(is_sorted_by_specs(&rows, state.entries(), cmp_row));
        let ids: Vec<i32> = rows.iter().map(|r| r.id).collect();
        // Score 80: item1 (3), item2 (2), Item3 (5); score 50: item10 (1); score 30: item20 (4)
        assert_eq!(ids, vec![3, 2, 5, 1, 4]);

        // Index permutation sort leaves source slice intact.
        let orig = sample_rows();
        let mut indices: Vec<usize> = (0..orig.len()).collect();
        sort_indices_by_state(&orig, &mut indices, &state, cmp_row);
        let perm_ids: Vec<i32> = indices.iter().map(|&i| orig[i].id).collect();
        assert_eq!(perm_ids, vec![3, 2, 5, 1, 4]);

        // Stability check when all keys tie.
        let tied = vec![
            Row { id: 10, name: "a", score: 1.0, group: "x" },
            Row { id: 20, name: "a", score: 1.0, group: "x" },
            Row { id: 30, name: "a", score: 1.0, group: "x" },
        ];
        let mut tied_copy = tied.clone();
        let specs = [SortSpecEntry::from_column_index(2, SortDirection::Descending)];
        sort_slice_by_specs(&mut tied_copy, &specs, cmp_row);
        assert_eq!(tied_copy, tied);

        // TableSortSpecs wrapper.
        let mut by_table = sample_rows();
        let table_specs = state.to_table_sort_specs();
        sort_slice_by_table_specs(&mut by_table, &table_specs, cmp_row);
        assert_eq!(by_table, rows);
    }

    #[test]
    fn field_comparator_helpers_work() {
        let rows = sample_rows();
        assert_eq!(cmp_field_int(&rows[0], &rows[1], |r| r.id), Ordering::Less);
        assert_eq!(
            cmp_field_natural(&rows[1], &rows[0], |r| r.name),
            Ordering::Less
        );
        assert_eq!(
            cmp_field_natural_ci(&rows[4], &rows[0], |r| r.name),
            Ordering::Less
        );
        assert_eq!(
            cmp_field_str_ci(&rows[1], &rows[2], |r| r.group),
            Ordering::Equal
        );
        assert_eq!(cmp_field_f32(&rows[3], &rows[0], |r| r.score), Ordering::Less);
        assert_eq!(
            cmp_field_f64(&rows[3], &rows[0], |r| r.score as f64),
            Ordering::Less
        );
        assert_eq!(
            cmp_field_with(&rows[0], &rows[1], |r| r.id, cmp_int),
            Ordering::Less
        );
    }

    // --- Layout & DrawList badge rendering tests ---

    #[test]
    fn format_rank_label_handles_single_and_multi_digit() {
        let mut buf = [0u8; 24];
        assert_eq!(format_rank_label(0, &mut buf), "1");
        assert_eq!(format_rank_label(8, &mut buf), "9");
        assert_eq!(format_rank_label(9, &mut buf), "10");
        assert_eq!(format_rank_label(122, &mut buf), "123");
    }

    #[test]
    fn indicator_layout_single_vs_multi_and_placements() {
        let cell = Rect::from_coords(10.0, 20.0, 130.0, 44.0);
        let style = SortBadgeStyle::default();

        // Single sort with default style hides rank badge.
        let single =
            layout_sort_indicator(cell, SortDirection::Ascending, 0, 1, &style, None).unwrap();
        assert!(!single.show_badge);
        assert!(single.badge_rect.is_none());

        // Single sort with show_rank_when_single shows rank badge 1.
        let mut show_single = style;
        show_single.show_rank_when_single = true;
        let single_b =
            layout_sort_indicator(cell, SortDirection::Ascending, 0, 1, &show_single, None)
                .unwrap();
        assert!(single_b.show_badge);
        assert_eq!(single_b.rank_display, Some(1));

        // RightOfArrow placement puts arrow left of badge.
        let right =
            layout_sort_indicator(cell, SortDirection::Descending, 1, 2, &style, None).unwrap();
        let right_badge = right.badge_rect.unwrap();
        assert!(right.arrow_center.x < right_badge.min.x);
        assert!(cell.contains_rect(right_badge));

        // LeftOfArrow placement puts badge left of arrow.
        let mut left_style = style;
        left_style.placement = SortBadgePlacement::LeftOfArrow;
        let left =
            layout_sort_indicator(cell, SortDirection::Ascending, 0, 3, &left_style, None).unwrap();
        let left_badge = left.badge_rect.unwrap();
        assert!(left_badge.max.x < left.arrow_center.x);

        // TopRightCorner placement anchors badge near cell top-right.
        let mut corner_style = style;
        corner_style.placement = SortBadgePlacement::TopRightCorner;
        let corner =
            layout_sort_indicator(cell, SortDirection::Ascending, 0, 2, &corner_style, None)
                .unwrap();
        let corner_badge = corner.badge_rect.unwrap();
        assert!(corner_badge.min.y < cell.center().y);

        // Unsorted returns None.
        assert!(layout_sort_indicator(cell, SortDirection::None, -1, 0, &style, None).is_none());

        // Indicator size scales up when badge is shown.
        let sz_no_badge =
            calc_sort_indicator_size(SortDirection::Ascending, false, 0, &style, None);
        let sz_with_badge =
            calc_sort_indicator_size(SortDirection::Ascending, true, 0, &style, None);
        assert!(sz_with_badge.x > sz_no_badge.x);
    }

    #[test]
    fn draw_sort_arrow_winding_and_zero_alpha_noop() {
        let mut dl = DrawList::new();
        draw_sort_arrow(&mut dl, Vec2::new(50.0, 50.0), 4.0, SortDirection::None, IM_COL32_WHITE);
        assert_eq!(dl.vtx_buffer.len(), 0);

        draw_sort_arrow(&mut dl, Vec2::new(50.0, 50.0), 4.0, SortDirection::Ascending, 0);
        assert_eq!(dl.vtx_buffer.len(), 0);

        draw_sort_arrow(
            &mut dl,
            Vec2::new(50.0, 50.0),
            4.0,
            SortDirection::Ascending,
            IM_COL32_WHITE,
        );
        assert!(dl.vtx_buffer.len() >= 3);
        assert_draw_list_valid(&dl);

        let before = dl.vtx_buffer.len();
        draw_sort_arrow(
            &mut dl,
            Vec2::new(70.0, 50.0),
            4.0,
            SortDirection::Descending,
            IM_COL32_WHITE,
        );
        assert!(dl.vtx_buffer.len() > before);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn draw_sort_rank_badge_shapes_and_atlas_vs_vector_fallback() {
        let rect = Rect::from_coords(100.0, 20.0, 116.0, 36.0);
        let atlas = make_mock_atlas();

        for shape in [
            SortBadgeShape::Circle,
            SortBadgeShape::RoundedRect,
            SortBadgeShape::Square,
        ] {
            let style = SortBadgeStyle {
                shape,
                ..SortBadgeStyle::high_contrast()
            };

            // Vector-digit fallback (no atlas).
            let mut dl_vec = DrawList::new();
            draw_sort_rank_badge(&mut dl_vec, rect, 0, &style, None);
            assert!(dl_vec.vtx_buffer.len() > 0);
            assert_draw_list_valid(&dl_vec);

            // Glyph rendering (with populated mock atlas).
            let mut dl_atlas = DrawList::new();
            draw_sort_rank_badge(&mut dl_atlas, rect, 11, &style, Some(&atlas));
            assert!(dl_atlas.vtx_buffer.len() > 0);
            assert_draw_list_valid(&dl_atlas);
        }
    }

    #[test]
    fn draw_table_sort_indicators_emits_only_active_columns() {
        let headers = [
            Rect::from_coords(0.0, 0.0, 100.0, 24.0),
            Rect::from_coords(100.0, 0.0, 220.0, 24.0),
            Rect::from_coords(220.0, 0.0, 320.0, 24.0),
        ];
        let mut state = MultiSortState::new();
        state.set_column(0, Id(1), SortDirection::Ascending);
        state.set_column(2, Id(3), SortDirection::Descending);

        let mut dl = DrawList::new();
        let style = SortBadgeStyle::subtle();
        let count = draw_table_sort_indicators(&mut dl, &headers, &state, &style, None);
        assert_eq!(count, 2);
        assert!(dl.vtx_buffer.len() > 0);
        assert_draw_list_valid(&dl);
    }

    #[test]
    fn draw_all_vector_digits_zero_through_nine_valid() {
        let mut dl = DrawList::new();
        for d in 0..=9 {
            let r = Rect::from_coords(d as f32 * 10.0, 0.0, d as f32 * 10.0 + 6.0, 8.0);
            draw_vector_digit(&mut dl, r, d, IM_COL32_WHITE, 1.0);
        }
        assert!(dl.vtx_buffer.len() > 0);
        assert_draw_list_valid(&dl);
    }
}

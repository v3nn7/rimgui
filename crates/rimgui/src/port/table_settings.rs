// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `[Table][0xID,cols]` persistence parser and serializer.
//!
//! Matches Dear ImGui's `ImGuiTableColumnSettings`, `ImGuiTableSettings`, and
//! `TableSettingsHandler_*` `.ini` format:
//!
//! ```ini
//! [Table][0x4A98C47E,4]
//! RefScale=13
//! Column 0  UserID=0x11111111 Width=120 Sort=0v
//! Column 1  Order=2 Weight=1.5000
//! Column 2  Order=1 Visible=0
//! Column 3  Width=80
//! ```

use crate::tables::{SortDirection, Table, TableColumnFlags, TableColumnSortSpec, TableFlags};
use crate::types::{Id, StackFmt};

/// Maximum column count accepted in `[Table][0xID,cols]` entries
/// (matching Dear ImGui's `IMGUI_TABLE_MAX_COLUMNS`).
pub const TABLE_SETTINGS_MAX_COLUMNS: usize = 512;

/// Settings handler type name used in `.ini` section headers (`[Table][...]`).
pub const TABLE_SETTINGS_TYPE_NAME: &str = "Table";

/// Mask of `TableFlags` bits that participate in persisted settings.
pub const TABLE_SETTINGS_SAVE_FLAGS_MASK: TableFlags = TableFlags::from_bits_retain(
    TableFlags::RESIZABLE.bits()
        | TableFlags::REORDERABLE.bits()
        | TableFlags::HIDEABLE.bits()
        | TableFlags::SORTABLE.bits(),
);

// ---------------------------------------------------------------------------
// TableColumnSettings (ImGuiTableColumnSettings)
// ---------------------------------------------------------------------------

/// Persisted settings for a single table column (`ImGuiTableColumnSettings`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TableColumnSettings {
    /// Fixed width in pixels (`is_stretch == Some(false)`) or stretch weight
    /// (`is_stretch == Some(true)`). Zero means unset.
    pub width_or_weight: f32,
    /// Optional column user identifier (`UserID=0x%08X`).
    pub user_id: Id,
    /// Declared column index (`-1` if unused/invalid).
    pub index: i16,
    /// Saved visual display order (`-1` if unspecified).
    pub display_order: i16,
    /// Sort priority order (`-1` if not sorted).
    pub sort_order: i16,
    /// Sort direction (`Ascending` serialized as `'v'`, `Descending` as `'^'`).
    pub sort_direction: SortDirection,
    /// Saved column visibility (`Visible=0`/`Visible=1`). `None` means unset (`-1` in ImGui).
    pub is_enabled: Option<bool>,
    /// `Some(true)` for stretch `Weight=`, `Some(false)` for fixed `Width=`, `None` if unset.
    pub is_stretch: Option<bool>,
}

impl Default for TableColumnSettings {
    #[inline]
    fn default() -> Self {
        Self::new(-1)
    }
}

impl TableColumnSettings {
    /// Creates an empty column settings entry for `index` (`-1` if unused).
    #[inline]
    pub const fn new(index: i16) -> Self {
        Self {
            width_or_weight: 0.0,
            user_id: Id::INVALID,
            index,
            display_order: -1,
            sort_order: -1,
            sort_direction: SortDirection::None,
            is_enabled: None,
            is_stretch: None,
        }
    }

    /// Returns `true` when this column has a valid positive finite width or weight.
    #[inline]
    pub fn has_width_or_weight(&self) -> bool {
        self.is_stretch.is_some() && self.width_or_weight.is_finite() && self.width_or_weight > 0.0
    }

    /// Returns `true` when no persisted field is set for this column.
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.user_id.is_valid()
            && !self.has_width_or_weight()
            && self.display_order < 0
            && self.is_enabled.is_none()
            && (self.sort_order < 0 || self.sort_direction == SortDirection::None)
    }

    /// Returns `true` when any field permitted by `save_flags` should be written
    /// for `column_index`.
    #[inline]
    pub fn has_data_for_flags(&self, column_index: usize, save_flags: TableFlags) -> bool {
        if self.user_id.is_valid() {
            return true;
        }
        if save_flags.contains(TableFlags::REORDERABLE)
            && self.display_order >= 0
            && self.display_order != column_index as i16
        {
            return true;
        }
        if save_flags.contains(TableFlags::RESIZABLE) && self.has_width_or_weight() {
            return true;
        }
        if save_flags.contains(TableFlags::HIDEABLE) && self.is_enabled.is_some() {
            return true;
        }
        if save_flags.contains(TableFlags::SORTABLE)
            && self.sort_order >= 0
            && self.sort_direction != SortDirection::None
        {
            return true;
        }
        false
    }

    /// Returns `display_order` if specified (`>= 0`), otherwise `fallback_index`.
    #[inline]
    pub fn effective_display_order(&self, fallback_index: usize) -> i16 {
        if self.display_order >= 0 {
            self.display_order
        } else {
            fallback_index as i16
        }
    }

    /// Writes a `Column <n> ...` line with all populated fields enabled.
    #[inline]
    pub fn write_ini_line(
        &self,
        column_index: usize,
        out: &mut impl core::fmt::Write,
    ) -> core::fmt::Result {
        self.write_ini_line_ex(column_index, TABLE_SETTINGS_SAVE_FLAGS_MASK, out)
    }

    /// Writes a `Column <n> ...` line filtered by `save_flags`, matching Dear ImGui's
    /// `TableSettingsHandler_WriteAll` field order (`UserID`, `Order`, `Weight`/`Width`,
    /// `Visible`, `Sort`).
    ///
    /// Writes nothing if no field is eligible for output under `save_flags`.
    pub fn write_ini_line_ex(
        &self,
        column_index: usize,
        save_flags: TableFlags,
        out: &mut impl core::fmt::Write,
    ) -> core::fmt::Result {
        if !self.has_data_for_flags(column_index, save_flags) {
            return Ok(());
        }

        write!(out, "Column {:<2}", column_index)?;

        if self.user_id.is_valid() {
            write!(out, " UserID=0x{:08X}", self.user_id.raw())?;
        }
        if save_flags.contains(TableFlags::REORDERABLE)
            && self.display_order >= 0
            && self.display_order != column_index as i16
        {
            write!(out, " Order={}", self.display_order)?;
        }
        if save_flags.contains(TableFlags::RESIZABLE) && self.has_width_or_weight() {
            if self.is_stretch == Some(true) {
                write!(out, " Weight={:.4}", self.width_or_weight)?;
            } else {
                write!(out, " Width={}", self.width_or_weight.round() as i32)?;
            }
        }
        if save_flags.contains(TableFlags::HIDEABLE)
            && let Some(enabled) = self.is_enabled
        {
            write!(out, " Visible={}", u8::from(enabled))?;
        }
        if save_flags.contains(TableFlags::SORTABLE) && self.sort_order >= 0 {
            let dir_char = match self.sort_direction {
                SortDirection::Ascending => Some('v'),
                SortDirection::Descending => Some('^'),
                SortDirection::None => None,
            };
            if let Some(ch) = dir_char {
                write!(out, " Sort={}{}", self.sort_order, ch)?;
            }
        }

        out.write_char('\n')
    }
}

// ---------------------------------------------------------------------------
// TableSettings (ImGuiTableSettings)
// ---------------------------------------------------------------------------

/// Persisted settings for a single table (`ImGuiTableSettings`).
#[derive(Clone, Debug, PartialEq)]
pub struct TableSettings {
    /// Table ID (`[Table][0x%08X,%d]`).
    pub id: Id,
    /// Subset of `TableFlags` saved for this table.
    pub save_flags: TableFlags,
    /// Reference font scale when widths were saved (`RefScale=`). Zero if unset.
    pub ref_scale: f32,
    /// Declared column count from the table header.
    pub columns_count: usize,
    /// Maximum capacity of column slots in this settings record.
    pub columns_count_max: usize,
    /// Per-column settings (length equals `columns_count`).
    pub columns: Vec<TableColumnSettings>,
    /// Signals that these settings should be re-applied to the live table.
    pub want_apply: bool,
}

impl TableSettings {
    /// Creates an empty settings record for `id` with `columns_count` columns
    /// (clamped to [`TABLE_SETTINGS_MAX_COLUMNS`]).
    pub fn new(id: Id, columns_count: usize) -> Self {
        let count = columns_count.min(TABLE_SETTINGS_MAX_COLUMNS);
        let mut columns = Vec::with_capacity(count);
        for i in 0..count {
            columns.push(TableColumnSettings::new(i as i16));
        }
        Self {
            id,
            save_flags: TableFlags::NONE,
            ref_scale: 0.0,
            columns_count: count,
            columns_count_max: count,
            columns,
            want_apply: false,
        }
    }

    /// Computes the persistable `save_flags` bitmask for a table's flags.
    ///
    /// Returns [`TableFlags::NONE`] if `NO_SAVED_SETTINGS` is set.
    #[inline]
    pub const fn compute_save_flags(table_flags: TableFlags) -> TableFlags {
        if table_flags.contains(TableFlags::NO_SAVED_SETTINGS) {
            TableFlags::NONE
        } else {
            TableFlags::from_bits_retain(table_flags.bits() & TABLE_SETTINGS_SAVE_FLAGS_MASK.bits())
        }
    }

    /// Resets this record for `(id, columns_count)`, reusing the `columns` allocation.
    pub fn reset(&mut self, id: Id, columns_count: usize) {
        let count = columns_count.min(TABLE_SETTINGS_MAX_COLUMNS);
        self.id = id;
        self.save_flags = TableFlags::NONE;
        self.ref_scale = 0.0;
        self.columns_count = count;
        self.columns_count_max = self.columns_count_max.max(count);
        self.columns.clear();
        self.columns.reserve(count);
        for i in 0..count {
            self.columns.push(TableColumnSettings::new(i as i16));
        }
        self.want_apply = false;
    }

    /// Returns column settings at `index`, if in range.
    #[inline]
    pub fn column(&self, index: usize) -> Option<&TableColumnSettings> {
        self.columns.get(index)
    }

    /// Returns mutable column settings at `index`, if in range.
    #[inline]
    pub fn column_mut(&mut self, index: usize) -> Option<&mut TableColumnSettings> {
        self.columns.get_mut(index)
    }

    /// Finds the first column matching a valid `user_id`.
    pub fn find_column_by_user_id(&self, user_id: Id) -> Option<(usize, &TableColumnSettings)> {
        if !user_id.is_valid() {
            return None;
        }
        self.columns
            .iter()
            .enumerate()
            .find(|(_, col)| col.user_id == user_id)
    }

    /// Returns `true` when `ref_scale` is valid and positive.
    #[inline]
    pub fn has_ref_scale(&self) -> bool {
        self.ref_scale.is_finite() && self.ref_scale > 0.0
    }

    /// Returns `true` when this settings record contains any non-default data
    /// eligible for serialization under `save_flags`.
    pub fn has_any_data_for_flags(&self, save_flags: TableFlags) -> bool {
        if save_flags.is_empty() || save_flags.contains(TableFlags::NO_SAVED_SETTINGS) {
            return false;
        }
        if self.has_ref_scale() {
            return true;
        }
        self.columns
            .iter()
            .enumerate()
            .any(|(i, col)| col.has_data_for_flags(i, save_flags))
    }

    /// Returns `true` when this settings record contains any non-default field.
    #[inline]
    pub fn has_any_data(&self) -> bool {
        self.has_ref_scale() || self.columns.iter().any(|c| !c.is_empty())
    }

    /// Returns the effective flags used by [`Self::write_ini`].
    #[inline]
    fn effective_save_flags(&self) -> TableFlags {
        if self.save_flags.contains(TableFlags::NO_SAVED_SETTINGS) {
            TableFlags::NONE
        } else if self.save_flags.is_empty() {
            TABLE_SETTINGS_SAVE_FLAGS_MASK
        } else {
            TableFlags::from_bits_retain(
                self.save_flags.bits() & TABLE_SETTINGS_SAVE_FLAGS_MASK.bits(),
            )
        }
    }

    /// Writes the `[Table][0x%08X,%d]\n` header line.
    #[inline]
    pub fn write_header(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        writeln!(out, "[{}][0x{:08X},{}]", TABLE_SETTINGS_TYPE_NAME, self.id.raw(), self.columns_count)
    }

    /// Serializes this table settings section in Dear ImGui `.ini` format.
    ///
    /// Uses `self.save_flags` when non-empty; if `save_flags` is `NONE`, writes
    /// all populated fields. Skips output if `NO_SAVED_SETTINGS` is set or no
    /// data is present.
    #[inline]
    pub fn write_ini(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        self.write_ini_ex(self.effective_save_flags(), out)
    }

    /// Serializes this table settings section filtered strictly by `save_flags`.
    pub fn write_ini_ex(
        &self,
        save_flags: TableFlags,
        out: &mut impl core::fmt::Write,
    ) -> core::fmt::Result {
        if !self.id.is_valid()
            || self.columns_count == 0
            || !self.has_any_data_for_flags(save_flags)
        {
            return Ok(());
        }

        self.write_header(out)?;
        if self.has_ref_scale() {
            writeln!(out, "RefScale={}", self.ref_scale)?;
        }
        for (i, col) in self.columns.iter().enumerate() {
            col.write_ini_line_ex(i, save_flags, out)?;
        }
        out.write_char('\n')
    }

    /// Serializes this table settings section into a heap-allocated `String`.
    pub fn to_ini_string(&self) -> String {
        let mut out = String::new();
        let _ = self.write_ini(&mut out);
        out
    }

    /// Serializes this table settings section into a fixed-capacity stack buffer
    /// without heap allocation.
    pub fn format_stack<const N: usize>(&self) -> StackFmt<N> {
        let mut buf = StackFmt::<N>::new();
        let _ = self.write_ini(&mut buf);
        buf
    }

    /// Parses one body line belonging to this `[Table][0xID,cols]` section
    /// (matching Dear ImGui's `TableSettingsHandler_ReadLine`).
    ///
    /// Returns `true` if the line was recognized (`RefScale=` or valid `Column N ...`).
    /// Unknown `Key=Value` tokens inside a column line are ignored for forward compatibility.
    pub fn read_line(&mut self, line: &str) -> bool {
        let line = line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            return false;
        }

        if let Some(rest) = line.strip_prefix("RefScale=") {
            if let Some(scale) = parse_non_neg_f32(rest.trim()) {
                self.ref_scale = scale;
                return true;
            }
            return false;
        }

        let Some(after_col) = line.strip_prefix("Column") else {
            return false;
        };
        let Some(first_char) = after_col.bytes().next() else {
            return false;
        };
        if !first_char.is_ascii_whitespace() {
            return false;
        }

        let mut tokens = after_col.split_ascii_whitespace();
        let Some(idx_tok) = tokens.next() else {
            return false;
        };
        let Some(col_idx) = parse_non_neg_usize(idx_tok) else {
            return false;
        };
        if col_idx >= self.columns.len() {
            return false;
        }

        let mut flags_added = TableFlags::NONE;
        let col = &mut self.columns[col_idx];
        col.index = col_idx as i16;

        for tok in tokens {
            if let Some(val) = tok.strip_prefix("UserID=") {
                if let Some(raw_id) = parse_hex_u32(val) {
                    col.user_id = Id(raw_id);
                }
            } else if let Some(val) = tok.strip_prefix("Order=") {
                if let Some(order) = parse_non_neg_i16(val)
                    && (order as usize) < TABLE_SETTINGS_MAX_COLUMNS
                {
                    col.display_order = order;
                    flags_added.insert(TableFlags::REORDERABLE);
                }
            } else if let Some(val) = tok.strip_prefix("Width=") {
                if let Some(width) = parse_non_neg_f32(val) {
                    col.width_or_weight = width;
                    col.is_stretch = Some(false);
                    flags_added.insert(TableFlags::RESIZABLE);
                }
            } else if let Some(val) = tok.strip_prefix("Weight=") {
                if let Some(weight) = parse_non_neg_f32(val) {
                    col.width_or_weight = weight;
                    col.is_stretch = Some(true);
                    flags_added.insert(TableFlags::RESIZABLE);
                }
            } else if let Some(val) = tok.strip_prefix("Visible=") {
                if let Some(visible) = parse_bool_01(val) {
                    col.is_enabled = Some(visible);
                    flags_added.insert(TableFlags::HIDEABLE);
                }
            } else if let Some(val) = tok.strip_prefix("Sort=")
                && let Some((order, dir)) = parse_sort_spec(val)
            {
                col.sort_order = order;
                col.sort_direction = dir;
                flags_added.insert(TableFlags::SORTABLE);
            }
        }

        self.save_flags |= flags_added;
        true
    }

    /// Computes a sanitized, duplicate-free permutation of display orders in
    /// `0..self.columns_count`, writing results into `out` (zero heap allocation
    /// after `out` has sufficient capacity).
    ///
    /// Mirrors Dear ImGui's `TableLoadSettings` display-order validation pass:
    /// valid, non-colliding `display_order` values are placed first; any remaining
    /// columns fill the lowest unused display slots in ascending order.
    pub fn normalized_display_orders(&self, out: &mut Vec<i16>) {
        let count = self.columns_count.min(self.columns.len());
        out.clear();
        out.resize(count, -1);

        if count == 0 {
            return;
        }

        if count <= 64 {
            let mut used_mask = 0u64;
            for (i, col) in self.columns.iter().take(count).enumerate() {
                let order = col.display_order;
                if order >= 0 && (order as usize) < count {
                    let bit = 1u64 << (order as u32);
                    if (used_mask & bit) == 0 {
                        out[i] = order;
                        used_mask |= bit;
                    }
                }
            }
            let mut next_slot = 0usize;
            for slot in out.iter_mut() {
                if *slot < 0 {
                    while next_slot < count && (used_mask & (1u64 << next_slot)) != 0 {
                        next_slot += 1;
                    }
                    *slot = next_slot as i16;
                    used_mask |= 1u64 << next_slot;
                    next_slot += 1;
                }
            }
        } else {
            // Zero-allocation fallback for tables with > 64 columns.
            for (i, col) in self.columns.iter().take(count).enumerate() {
                let order = col.display_order;
                if order >= 0 && (order as usize) < count && !out.contains(&order) {
                    out[i] = order;
                }
            }
            let mut next_slot = 0i16;
            for i in 0..count {
                if out[i] < 0 {
                    while (next_slot as usize) < count && out.contains(&next_slot) {
                        next_slot += 1;
                    }
                    out[i] = next_slot;
                    next_slot += 1;
                }
            }
        }
    }

    /// Captures persistable state from a live `Table` into a new `TableSettings`.
    pub fn from_table(table: &Table, current_ref_scale: f32) -> Self {
        let mut settings = Self::new(table.id, table.columns_count);
        settings.capture_from_table(table, current_ref_scale);
        settings
    }

    /// Captures persistable state from a live `Table` in place, reusing `self.columns`
    /// capacity (matches Dear ImGui's `TableSaveSettings`).
    pub fn capture_from_table(&mut self, table: &Table, current_ref_scale: f32) {
        let save_flags = Self::compute_save_flags(table.flags);
        let count = table.columns_count.min(table.columns.len()).min(TABLE_SETTINGS_MAX_COLUMNS);

        self.id = table.id;
        self.save_flags = save_flags;
        self.ref_scale = if current_ref_scale.is_finite() && current_ref_scale > 0.0 {
            current_ref_scale
        } else {
            0.0
        };
        self.columns_count = count;
        self.columns_count_max = self.columns_count_max.max(count);
        self.want_apply = false;

        self.columns.clear();
        self.columns.reserve(count);

        for (i, col) in table.columns.iter().take(count).enumerate() {
            let mut dst = TableColumnSettings::new(i as i16);
            dst.user_id = col.user_id;

            if save_flags.contains(TableFlags::RESIZABLE) {
                if col.manually_resized && col.width_request.is_finite() && col.width_request > 0.0 {
                    dst.width_or_weight = col.width_request;
                    dst.is_stretch = Some(false);
                } else if col.flags.contains(TableColumnFlags::WIDTH_FIXED)
                    && col.init_stretch_weight_or_width.is_finite()
                    && col.init_stretch_weight_or_width > 0.0
                {
                    dst.width_or_weight = col.init_stretch_weight_or_width;
                    dst.is_stretch = Some(false);
                } else if !col.flags.contains(TableColumnFlags::WIDTH_FIXED)
                    && col.init_stretch_weight_or_width.is_finite()
                    && col.init_stretch_weight_or_width > 0.0
                {
                    dst.width_or_weight = col.init_stretch_weight_or_width;
                    dst.is_stretch = Some(true);
                }
            }

            if save_flags.contains(TableFlags::HIDEABLE) {
                dst.is_enabled = Some(col.is_enabled);
            }

            if save_flags.contains(TableFlags::SORTABLE)
                && col.sort_direction != SortDirection::None
                && col.sort_order >= 0
            {
                dst.sort_order = col.sort_order;
                dst.sort_direction = col.sort_direction;
            }

            self.columns.push(dst);
        }
    }

    /// Applies saved settings to a live `Table` (matching Dear ImGui's `TableLoadSettings`).
    ///
    /// Columns are matched by `user_id` when the saved column specifies a valid `UserID`,
    /// otherwise by positional index when `self.columns_count == table.columns_count`.
    /// Widths are scaled by `current_ref_scale / self.ref_scale` when both are positive.
    pub fn apply_to_table(&self, table: &mut Table, current_ref_scale: f32) {
        if table.flags.contains(TableFlags::NO_SAVED_SETTINGS) {
            return;
        }

        let ref_scale_ratio = if self.has_ref_scale()
            && current_ref_scale.is_finite()
            && current_ref_scale > 0.0
        {
            current_ref_scale / self.ref_scale
        } else {
            1.0
        };

        let table_flags = table.flags;
        let same_count = self.columns_count == table.columns_count;
        let apply_width = table_flags.contains(TableFlags::RESIZABLE);
        let apply_visible = table_flags.contains(TableFlags::HIDEABLE);
        let apply_sort = table_flags.contains(TableFlags::SORTABLE);

        let has_saved_sort = apply_sort
            && self
                .columns
                .iter()
                .any(|c| c.sort_order >= 0 && c.sort_direction != SortDirection::None);

        if has_saved_sort {
            for col in &mut table.columns {
                col.sort_direction = SortDirection::None;
                col.sort_order = -1;
                col.flags.remove(TableColumnFlags::IS_SORTED);
            }
        }

        for (saved_idx, saved_col) in self.columns.iter().enumerate() {
            let target_idx = if saved_col.user_id.is_valid() {
                table
                    .columns
                    .iter()
                    .position(|c| c.user_id == saved_col.user_id)
            } else if same_count {
                Some(saved_idx)
            } else {
                None
            };

            let Some(col_idx) = target_idx else {
                continue;
            };
            let Some(col) = table.columns.get_mut(col_idx) else {
                continue;
            };

            if apply_width && saved_col.has_width_or_weight() {
                if saved_col.is_stretch == Some(true) {
                    col.init_stretch_weight_or_width = saved_col.width_or_weight;
                    col.manually_resized = false;
                } else {
                    col.width_request = (saved_col.width_or_weight * ref_scale_ratio).max(1.0);
                    col.manually_resized = true;
                    table.is_resized_once = true;
                }
            }

            if apply_visible
                && let Some(enabled) = saved_col.is_enabled
            {
                let effective = enabled || col.flags.contains(TableColumnFlags::NO_HIDE);
                col.is_enabled = effective;
                col.flags.set(TableColumnFlags::IS_ENABLED, effective);
            }

            if has_saved_sort
                && saved_col.sort_order >= 0
                && saved_col.sort_direction != SortDirection::None
            {
                col.sort_order = saved_col.sort_order;
                col.sort_direction = saved_col.sort_direction;
                col.flags.insert(TableColumnFlags::IS_SORTED);
            }
        }

        if has_saved_sort {
            table.sort_specs.specs.clear();
            for (col_idx, col) in table.columns.iter().enumerate() {
                if col.sort_direction != SortDirection::None && col.sort_order >= 0 {
                    table.sort_specs.specs.push(TableColumnSortSpec {
                        column_user_id: col.user_id,
                        column_index: col_idx as i16,
                        sort_order: col.sort_order,
                        sort_direction: col.sort_direction,
                    });
                }
            }
            table
                .sort_specs
                .specs
                .sort_by_key(|s| (s.sort_order, s.column_index));
            for (order, spec) in table.sort_specs.specs.iter_mut().enumerate() {
                spec.sort_order = order as i16;
                let col = &mut table.columns[spec.column_index as usize];
                col.sort_order = order as i16;
                col.flags.insert(TableColumnFlags::IS_SORTED);
            }
            table.sort_specs.specs_dirty = true;
            table.sort_specs_dirty = true;
        }
    }
}

// ---------------------------------------------------------------------------
// TableSettingsStore (ImGuiContext::SettingsTables)
// ---------------------------------------------------------------------------

/// Collection of persisted [`TableSettings`] records, mirroring Dear ImGui's
/// `SettingsTables` pool and `TableSettingsHandler_*` lifecycle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TableSettingsStore {
    entries: Vec<TableSettings>,
}

impl TableSettingsStore {
    /// Creates an empty store.
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Number of stored table settings records.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no table settings records are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Removes all stored table settings records, keeping allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Read-only slice of all stored table settings records.
    #[inline]
    pub fn entries(&self) -> &[TableSettings] {
        &self.entries
    }

    /// Mutable slice of all stored table settings records.
    #[inline]
    pub fn entries_mut(&mut self) -> &mut [TableSettings] {
        &mut self.entries
    }

    /// Finds settings for table `id` (`TableSettingsFindByID`).
    pub fn find_by_id(&self, id: Id) -> Option<&TableSettings> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Finds mutable settings for table `id` (`TableSettingsFindByID`).
    pub fn find_by_id_mut(&mut self, id: Id) -> Option<&mut TableSettings> {
        self.entries.iter_mut().find(|e| e.id == id)
    }

    /// Finds an existing record for `id` or creates a new one with `columns_count`.
    ///
    /// If an existing record has a different `columns_count`, it is reset to the
    /// new column count.
    pub fn find_or_create(&mut self, id: Id, columns_count: usize) -> &mut TableSettings {
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            if self.entries[pos].columns_count != columns_count.min(TABLE_SETTINGS_MAX_COLUMNS) {
                self.entries[pos].reset(id, columns_count);
            }
            return &mut self.entries[pos];
        }
        self.entries.push(TableSettings::new(id, columns_count));
        self.entries.last_mut().expect("just pushed entry")
    }

    /// Removes the settings record for `id`, returning `true` if one was removed.
    pub fn remove_by_id(&mut self, id: Id) -> bool {
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            self.entries.remove(pos);
            true
        } else {
            false
        }
    }

    /// Parses all `[Table][0xID,cols]` sections from `ini` and merges them into
    /// this store, returning the number of valid table sections encountered.
    ///
    /// Unrelated INI sections (such as `[Window][...]`), comments (`;`/`#`), and
    /// blank lines are skipped cleanly.
    pub fn parse_ini(&mut self, ini: &str) -> usize {
        let mut active_idx: Option<usize> = None;
        let mut sections_parsed = 0usize;

        for raw_line in ini.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            if line.starts_with('[') {
                if let Some((id, cols)) = parse_table_settings_section_header(line) {
                    let pos = if let Some(existing) = self.entries.iter().position(|e| e.id == id) {
                        self.entries[existing].reset(id, cols);
                        existing
                    } else {
                        let idx = self.entries.len();
                        self.entries.push(TableSettings::new(id, cols));
                        idx
                    };
                    active_idx = Some(pos);
                    sections_parsed += 1;
                } else {
                    active_idx = None;
                }
                continue;
            }

            if let Some(idx) = active_idx {
                self.entries[idx].read_line(line);
            }
        }

        sections_parsed
    }

    /// Serializes all stored table settings sections in Dear ImGui `.ini` format
    /// (`TableSettingsHandler_WriteAll`).
    pub fn write_ini(&self, out: &mut impl core::fmt::Write) -> core::fmt::Result {
        write_table_settings_ini(&self.entries, out)
    }

    /// Serializes all stored table settings sections into a `String`.
    pub fn to_ini_string(&self) -> String {
        format_table_settings_ini(&self.entries)
    }
}

// ---------------------------------------------------------------------------
// Free header / INI parsing & serialization helpers
// ---------------------------------------------------------------------------

/// Parses a Dear ImGui table settings entry name of the form `"0x%08X,%d"`
/// (case-insensitive `0x`/`0X`, 1..=8 hex digits, optional whitespace around comma).
///
/// Rejects `id == 0`, `columns_count == 0`, and `columns_count > TABLE_SETTINGS_MAX_COLUMNS`,
/// matching Dear ImGui's `TableSettingsHandler_ReadOpen`.
pub fn parse_table_settings_header(name: &str) -> Option<(Id, usize)> {
    let name = name.trim();
    let (id_str, cols_str) = name.split_once(',')?;
    let raw_id = parse_hex_u32(id_str.trim())?;
    let cols = parse_non_neg_usize(cols_str.trim())?;
    if raw_id == 0 || cols == 0 || cols > TABLE_SETTINGS_MAX_COLUMNS {
        return None;
    }
    Some((Id(raw_id), cols))
}

/// Parses a full `.ini` section header line of the form `"[Table][0x%08X,%d]"`.
pub fn parse_table_settings_section_header(line: &str) -> Option<(Id, usize)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("[Table][")?;
    let inner = rest.strip_suffix(']')?;
    parse_table_settings_header(inner)
}

/// Parses all `[Table][0xID,cols]` sections from `ini` into a `Vec<TableSettings>`.
pub fn parse_table_settings_ini(ini: &str) -> Vec<TableSettings> {
    let mut store = TableSettingsStore::new();
    store.parse_ini(ini);
    store.entries
}

/// Writes a slice of [`TableSettings`] records in Dear ImGui `.ini` format.
pub fn write_table_settings_ini(
    settings: &[TableSettings],
    out: &mut impl core::fmt::Write,
) -> core::fmt::Result {
    for entry in settings {
        entry.write_ini(out)?;
    }
    Ok(())
}

/// Formats a slice of [`TableSettings`] records into a `String`.
pub fn format_table_settings_ini(settings: &[TableSettings]) -> String {
    let mut out = String::new();
    let _ = write_table_settings_ini(settings, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Strict, zero-allocation token parsers
// ---------------------------------------------------------------------------

#[inline]
fn parse_hex_u32(s: &str) -> Option<u32> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    if hex.is_empty() || hex.len() > 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

#[inline]
fn parse_non_neg_usize(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<usize>().ok()
}

#[inline]
fn parse_non_neg_i16(s: &str) -> Option<i16> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<i16>().ok()
}

#[inline]
fn parse_non_neg_f32(s: &str) -> Option<f32> {
    let value: f32 = s.parse().ok()?;
    if value.is_finite() && value >= 0.0 {
        Some(value)
    } else {
        None
    }
}

#[inline]
fn parse_bool_01(s: &str) -> Option<bool> {
    match s {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

#[inline]
fn parse_sort_spec(s: &str) -> Option<(i16, SortDirection)> {
    let (&dir_byte, prefix) = s.as_bytes().split_last()?;
    let direction = match dir_byte {
        b'v' => SortDirection::Ascending,
        b'^' => SortDirection::Descending,
        _ => return None,
    };
    let prefix_str = core::str::from_utf8(prefix).ok()?;
    let order = parse_non_neg_i16(prefix_str)?;
    if (order as usize) >= TABLE_SETTINGS_MAX_COLUMNS {
        return None;
    }
    Some((order, direction))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::tables::{begin_table_ex, end_table, table_setup_column_ex};
    use crate::types::Vec2;

    fn with_test_table(
        str_id: &str,
        flags: TableFlags,
        cols: &[(&str, TableColumnFlags, f32, Id)],
        f: impl FnOnce(&mut Table),
    ) {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        ctx.new_frame();
        assert!(ctx.begin("TestWindow"));
        assert!(begin_table_ex(&mut ctx, str_id, cols.len(), flags, Vec2::ZERO, 0.0));
        for &(label, col_flags, init_w, user_id) in cols {
            table_setup_column_ex(&mut ctx, label, col_flags, init_w, user_id);
        }
        let tidx = ctx.current_table_idx.expect("active table");
        f(&mut ctx.tables[tidx]);
        end_table(&mut ctx);
        ctx.end();
        let _ = ctx.render();
    }

    #[test]
    fn header_parsing_valid_and_invalid() {
        assert_eq!(parse_table_settings_header("0x4A98C47E,4"), Some((Id(0x4A98_C47E), 4)));
        assert_eq!(parse_table_settings_header("0x1a2b, 12"), Some((Id(0x1A2B), 12)));
        assert_eq!(parse_table_settings_header(" 0X00000001 , 512 "), Some((Id(1), 512)));

        assert_eq!(parse_table_settings_header("0x00000000,4"), None);
        assert_eq!(parse_table_settings_header("0x1234,0"), None);
        assert_eq!(parse_table_settings_header("0x1234,513"), None);
        assert_eq!(parse_table_settings_header("0x1234,-1"), None);
        assert_eq!(parse_table_settings_header("1234,4"), None);
        assert_eq!(parse_table_settings_header("0x123456789,4"), None);
        assert_eq!(parse_table_settings_header("0x,+2"), None);
        assert_eq!(parse_table_settings_header("garbage"), None);

        assert_eq!(
            parse_table_settings_section_header("[Table][0xDEADBEEF,3]"),
            Some((Id(0xDEAD_BEEF), 3))
        );
        assert_eq!(parse_table_settings_section_header("[Window][Debug##Default]"), None);
        assert_eq!(parse_table_settings_section_header("[Table][0xDEADBEEF,3"), None);
    }

    #[test]
    fn ini_roundtrip_all_fields() {
        let input = "\
; leading comment\r\n\
[Window][Main]\r\n\
Pos=10,20\r\n\
\r\n\
[Table][0x4A98C47E,4]\r\n\
RefScale=13\r\n\
Column 0  UserID=0x11111111 Width=120 Sort=0v\r\n\
Column 1  Order=2 Weight=1.5000\r\n\
Column 2  Order=1 Visible=0\r\n\
Column 3  Visible=1 Width=80 Sort=1^\r\n\
\r\n\
[Window][Other]\r\n\
Size=400,300\r\n";

        let parsed = parse_table_settings_ini(input);
        assert_eq!(parsed.len(), 1);
        let s = &parsed[0];
        assert_eq!(s.id, Id(0x4A98_C47E));
        assert_eq!(s.columns_count, 4);
        assert_eq!(s.ref_scale, 13.0);
        assert_eq!(
            s.save_flags,
            TableFlags::RESIZABLE
                | TableFlags::REORDERABLE
                | TableFlags::HIDEABLE
                | TableFlags::SORTABLE
        );

        assert_eq!(s.columns[0].user_id, Id(0x1111_1111));
        assert_eq!(s.columns[0].width_or_weight, 120.0);
        assert_eq!(s.columns[0].is_stretch, Some(false));
        assert_eq!(s.columns[0].sort_order, 0);
        assert_eq!(s.columns[0].sort_direction, SortDirection::Ascending);

        assert_eq!(s.columns[1].display_order, 2);
        assert_eq!(s.columns[1].width_or_weight, 1.5);
        assert_eq!(s.columns[1].is_stretch, Some(true));

        assert_eq!(s.columns[2].display_order, 1);
        assert_eq!(s.columns[2].is_enabled, Some(false));

        assert_eq!(s.columns[3].is_enabled, Some(true));
        assert_eq!(s.columns[3].width_or_weight, 80.0);
        assert_eq!(s.columns[3].is_stretch, Some(false));
        assert_eq!(s.columns[3].sort_order, 1);
        assert_eq!(s.columns[3].sort_direction, SortDirection::Descending);

        let serialized = s.to_ini_string();
        assert_eq!(
            serialized,
            "\
[Table][0x4A98C47E,4]\n\
RefScale=13\n\
Column 0  UserID=0x11111111 Width=120 Sort=0v\n\
Column 1  Order=2 Weight=1.5000\n\
Column 2  Order=1 Visible=0\n\
Column 3  Width=80 Visible=1 Sort=1^\n\
\n"
        );

        let reparsed = parse_table_settings_ini(&serialized);
        assert_eq!(reparsed, parsed);

        let stack = s.format_stack::<512>();
        assert_eq!(stack.as_str(), serialized);
    }

    #[test]
    fn order_omitted_when_identity() {
        let mut s = TableSettings::new(Id(0x42), 3);
        s.columns[0].display_order = 0;
        s.columns[1].display_order = 1;
        s.columns[2].display_order = 2;
        s.columns[0].width_or_weight = 100.0;
        s.columns[0].is_stretch = Some(false);

        let out = s.to_ini_string();
        assert!(!out.contains("Order="));
        assert_eq!(out, "[Table][0x00000042,3]\nColumn 0  Width=100\n\n");
    }

    #[test]
    fn save_flags_filtering_and_no_saved_settings() {
        let mut s = TableSettings::new(Id(0xABCD), 2);
        s.columns[0].width_or_weight = 150.0;
        s.columns[0].is_stretch = Some(false);
        s.columns[0].display_order = 1;
        s.columns[0].is_enabled = Some(false);
        s.columns[0].sort_order = 0;
        s.columns[0].sort_direction = SortDirection::Descending;

        let mut out = String::new();
        s.write_ini_ex(TableFlags::RESIZABLE | TableFlags::SORTABLE, &mut out)
            .unwrap();
        assert_eq!(out, "[Table][0x0000ABCD,2]\nColumn 0  Width=150 Sort=0^\n\n");

        out.clear();
        s.write_ini_ex(TableFlags::NO_SAVED_SETTINGS, &mut out)
            .unwrap();
        assert!(out.is_empty());

        s.save_flags = TableFlags::NO_SAVED_SETTINGS;
        assert!(s.to_ini_string().is_empty());
    }

    #[test]
    fn malformed_tokens_and_lines_are_ignored_safely() {
        let mut s = TableSettings::new(Id(0x99), 2);
        assert!(!s.read_line(""));
        assert!(!s.read_line("; comment"));
        assert!(!s.read_line("# comment"));
        assert!(!s.read_line("RefScale=-5"));
        assert!(!s.read_line("RefScale=NaN"));
        assert!(!s.read_line("RefScale=inf"));
        assert!(!s.read_line("Columns 0 Width=100"));
        assert!(!s.read_line("Column 99 Width=100"));
        assert!(!s.read_line("Column -1 Width=100"));
        assert!(!s.read_line("Column abc Width=100"));

        assert!(s.read_line(
            "Column 0  UserID=xyz Order=-2 Width=-10 Weight=NaN Visible=2 Sort=0x Future=42"
        ));
        assert!(s.columns[0].is_empty());
        assert_eq!(s.save_flags, TableFlags::NONE);

        assert!(s.read_line("Column 1\tWidth=64 Unknown=1"));
        assert_eq!(s.columns[1].width_or_weight, 64.0);
        assert_eq!(s.columns[1].is_stretch, Some(false));
        assert_eq!(s.save_flags, TableFlags::RESIZABLE);
    }

    #[test]
    fn normalized_display_orders_handles_collisions_and_large_tables() {
        let mut s = TableSettings::new(Id(0x10), 4);
        s.columns[0].display_order = 2;
        s.columns[1].display_order = 2; // duplicate -> reassigned
        s.columns[2].display_order = 9; // out of range -> reassigned
        s.columns[3].display_order = 0;

        let mut order = Vec::new();
        s.normalized_display_orders(&mut order);
        assert_eq!(order, vec![2, 1, 3, 0]);

        // Exercise > 64 column fallback path.
        let mut big = TableSettings::new(Id(0x11), 70);
        big.columns[0].display_order = 69;
        big.columns[69].display_order = 0;
        big.columns[10].display_order = 69; // duplicate
        big.normalized_display_orders(&mut order);
        assert_eq!(order.len(), 70);
        assert_eq!(order[0], 69);
        assert_eq!(order[69], 0);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..70_i16).collect::<Vec<_>>());
    }

    #[test]
    fn capture_and_apply_live_table_with_ref_scale_and_no_hide() {
        let flags = TableFlags::RESIZABLE
            | TableFlags::REORDERABLE
            | TableFlags::HIDEABLE
            | TableFlags::SORTABLE;
        let cols = [
            ("Name", TableColumnFlags::NO_HIDE, 0.0, Id(0xAA)),
            ("Size", TableColumnFlags::WIDTH_FIXED, 100.0, Id(0xBB)),
            ("Score", TableColumnFlags::WIDTH_STRETCH, 2.0, Id(0xCC)),
        ];

        let mut captured = TableSettings::new(Id::INVALID, 0);
        with_test_table("persist_tbl", flags, &cols, |table| {
            table.columns[1].manually_resized = true;
            table.columns[1].width_request = 140.0;
            table.columns[0].is_enabled = true;
            table.columns[2].is_enabled = false;
            table.columns[2].sort_direction = SortDirection::Descending;
            table.columns[2].sort_order = 0;
            table.columns[0].sort_direction = SortDirection::Ascending;
            table.columns[0].sort_order = 1;

            captured.capture_from_table(table, 10.0);
        });

        let ini = captured.to_ini_string();
        let reparsed = parse_table_settings_ini(&ini);
        assert_eq!(reparsed.len(), 1);
        let loaded = &reparsed[0];
        assert_eq!(loaded.ref_scale, 10.0);
        assert_eq!(loaded.columns[1].width_or_weight, 140.0);
        assert_eq!(loaded.columns[1].is_stretch, Some(false));
        assert_eq!(loaded.columns[2].width_or_weight, 2.0);
        assert_eq!(loaded.columns[2].is_stretch, Some(true));

        // Force hidden flag on NO_HIDE column in settings to verify NO_HIDE protection.
        let mut modified = loaded.clone();
        modified.columns[0].is_enabled = Some(false);

        with_test_table("persist_tbl", flags, &cols, |table| {
            modified.apply_to_table(table, 20.0);

            assert!(table.columns[0].is_enabled); // NO_HIDE preserved
            assert!(!table.columns[2].is_enabled);
            assert!(table.columns[1].manually_resized);
            assert!((table.columns[1].width_request - 280.0).abs() < 1e-4); // 2x RefScale
            assert!((table.columns[2].init_stretch_weight_or_width - 2.0).abs() < 1e-4);
            assert!(table.is_resized_once);

            assert_eq!(table.sort_specs.specs.len(), 2);
            assert_eq!(table.sort_specs.specs[0].column_index, 2);
            assert_eq!(table.sort_specs.specs[0].sort_direction, SortDirection::Descending);
            assert_eq!(table.sort_specs.specs[1].column_index, 0);
            assert_eq!(table.sort_specs.specs[1].sort_direction, SortDirection::Ascending);
            assert!(table.sort_specs.specs_dirty);
        });
    }

    #[test]
    fn apply_remaps_by_user_id_and_skips_no_saved_settings() {
        let mut saved = TableSettings::new(Id(0x55), 2);
        saved.columns[0].user_id = Id(0xCC);
        saved.columns[0].width_or_weight = 90.0;
        saved.columns[0].is_stretch = Some(false);
        saved.columns[1].user_id = Id(0x9999); // removed column -> ignored
        saved.columns[1].width_or_weight = 50.0;
        saved.columns[1].is_stretch = Some(false);
        saved.save_flags = TableFlags::RESIZABLE;

        let cols = [
            ("A", TableColumnFlags::NONE, 0.0, Id(0xAA)),
            ("B", TableColumnFlags::NONE, 0.0, Id(0xBB)),
            ("C", TableColumnFlags::NONE, 0.0, Id(0xCC)),
        ];

        with_test_table("remap_tbl", TableFlags::RESIZABLE, &cols, |table| {
            saved.apply_to_table(table, 0.0);
            assert!(!table.columns[0].manually_resized);
            assert!(!table.columns[1].manually_resized);
            assert!(table.columns[2].manually_resized);
            assert_eq!(table.columns[2].width_request, 90.0);
        });

        with_test_table(
            "nosave_tbl",
            TableFlags::RESIZABLE | TableFlags::NO_SAVED_SETTINGS,
            &cols,
            |table| {
                saved.apply_to_table(table, 0.0);
                assert!(!table.columns[2].manually_resized);
            },
        );
    }

    #[test]
    fn store_parse_merge_find_remove_roundtrip() {
        let mut store = TableSettingsStore::new();
        let ini = "\
[Table][0x00000001,2]\n\
Column 0  Width=100\n\
Column 1  Weight=2.0000\n\
\n\
[Table][0x00000002,3]\n\
Column 0  Order=1\n\
Column 1  Order=0\n\
Column 2  Sort=0v\n";

        assert_eq!(store.parse_ini(ini), 2);
        assert_eq!(store.len(), 2);
        assert!(store.find_by_id(Id(1)).is_some());
        assert!(store.find_by_id(Id(2)).is_some());
        assert!(store.find_by_id(Id(3)).is_none());

        let out = store.to_ini_string();
        let mut store2 = TableSettingsStore::new();
        assert_eq!(store2.parse_ini(&out), 2);
        assert_eq!(store2, store);

        assert!(store.remove_by_id(Id(1)));
        assert!(!store.remove_by_id(Id(1)));
        assert_eq!(store.len(), 1);

        let entry = store.find_or_create(Id(2), 4);
        assert_eq!(entry.columns_count, 4);
        assert_eq!(entry.columns.len(), 4);
        assert!(entry.columns[0].is_empty());
    }
}

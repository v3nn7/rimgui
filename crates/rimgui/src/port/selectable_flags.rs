// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::define_flags;
use crate::types::{ButtonFlags, ItemFlags};

// ---------------------------------------------------------------------------
// SelectableFlags (ImGuiSelectableFlags_ / ImGuiSelectableFlagsPrivate_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Flags for `selectable()` matching Dear ImGui's `ImGuiSelectableFlags_`
    /// and internal `ImGuiSelectableFlagsPrivate_`.
    pub struct SelectableFlags(u32) {
        /// Default behavior with no extra options (`ImGuiSelectableFlags_None`).
        const NONE = 0;
        /// Clicking this doesn't close parent popup window (overrides
        /// `ItemFlags::AUTO_CLOSE_POPUPS`) (`ImGuiSelectableFlags_NoAutoClosePopups`).
        const NO_AUTO_CLOSE_POPUPS = 1 << 0;
        /// Frame will span all columns of its container table; text still fits
        /// in the current column (`ImGuiSelectableFlags_SpanAllColumns`).
        const SPAN_ALL_COLUMNS = 1 << 1;
        /// Generate press events on double clicks too
        /// (`ImGuiSelectableFlags_AllowDoubleClick`).
        const ALLOW_DOUBLE_CLICK = 1 << 2;
        /// Cannot be selected; display grayed-out text
        /// (`ImGuiSelectableFlags_Disabled`).
        const DISABLED = 1 << 3;
        /// Hit testing to allow subsequent widgets to overlap this one
        /// (`ImGuiSelectableFlags_AllowOverlap`).
        const ALLOW_OVERLAP = 1 << 4;
        /// Make the selectable area appear as if hovered even when it is not
        /// (`ImGuiSelectableFlags_Highlight`).
        const HIGHLIGHT = 1 << 5;

        /// Obsolete alias for [`Self::NO_AUTO_CLOSE_POPUPS`] renamed in Dear
        /// ImGui 1.91.0 (`ImGuiSelectableFlags_DontClosePopups`).
        const DONT_CLOSE_POPUPS = Self::NO_AUTO_CLOSE_POPUPS.0;

        // Private / internal flags (ImGuiSelectableFlagsPrivate_)
        /// Do not hold active ID while pressed
        /// (`ImGuiSelectableFlags_NoHoldingActiveID`).
        const NO_HOLDING_ACTIVE_ID = 1 << 20;
        /// Auto-select when moved into via keyboard/gamepad navigation
        /// (`ImGuiSelectableFlags_SelectOnNav`).
        const SELECT_ON_NAV = 1 << 21;
        /// Override button behavior to react on click instead of click+release
        /// (`ImGuiSelectableFlags_SelectOnClick`).
        const SELECT_ON_CLICK = 1 << 22;
        /// Override button behavior to react on release instead of click+release
        /// (`ImGuiSelectableFlags_SelectOnRelease`).
        const SELECT_ON_RELEASE = 1 << 23;
        /// Span all available width even if a smaller size was declared
        /// (`ImGuiSelectableFlags_SpanAvailWidth`).
        const SPAN_AVAIL_WIDTH = 1 << 24;
        /// Set nav/focus ID on mouse hover (used by menu items)
        /// (`ImGuiSelectableFlags_SetNavIdOnHover`).
        const SET_NAV_ID_ON_HOVER = 1 << 25;
        /// Disable padding each side with `ItemSpacing * 0.5`
        /// (`ImGuiSelectableFlags_NoPadWithHalfSpacing`).
        const NO_PAD_WITH_HALF_SPACING = 1 << 26;
        /// Do not set key owner when pressed
        /// (`ImGuiSelectableFlags_NoSetKeyOwner`).
        const NO_SET_KEY_OWNER = 1 << 27;

        /// Mask of all public `ImGuiSelectableFlags_` bits.
        const PUBLIC_MASK = Self::NO_AUTO_CLOSE_POPUPS.0
            | Self::SPAN_ALL_COLUMNS.0
            | Self::ALLOW_DOUBLE_CLICK.0
            | Self::DISABLED.0
            | Self::ALLOW_OVERLAP.0
            | Self::HIGHLIGHT.0;

        /// Mask of all internal `ImGuiSelectableFlagsPrivate_` bits.
        const PRIVATE_MASK = Self::NO_HOLDING_ACTIVE_ID.0
            | Self::SELECT_ON_NAV.0
            | Self::SELECT_ON_CLICK.0
            | Self::SELECT_ON_RELEASE.0
            | Self::SPAN_AVAIL_WIDTH.0
            | Self::SET_NAV_ID_ON_HOVER.0
            | Self::NO_PAD_WITH_HALF_SPACING.0
            | Self::NO_SET_KEY_OWNER.0;
    }
}

impl SelectableFlags {
    /// Returns `true` if clicking this selectable must not auto-close parent popups.
    #[inline]
    pub const fn no_auto_close_popups(self) -> bool {
        self.contains(Self::NO_AUTO_CLOSE_POPUPS)
    }

    /// Returns `true` if the selectable frame should span all table columns.
    #[inline]
    pub const fn spans_all_columns(self) -> bool {
        self.contains(Self::SPAN_ALL_COLUMNS)
    }

    /// Returns `true` if double clicks should also generate press events.
    #[inline]
    pub const fn allows_double_click(self) -> bool {
        self.contains(Self::ALLOW_DOUBLE_CLICK)
    }

    /// Returns `true` if the selectable is disabled and non-interactive.
    #[inline]
    pub const fn is_disabled(self) -> bool {
        self.contains(Self::DISABLED)
    }

    /// Returns `true` if subsequent widgets are allowed to overlap this selectable.
    #[inline]
    pub const fn allows_overlap(self) -> bool {
        self.contains(Self::ALLOW_OVERLAP)
    }

    /// Returns `true` if the selectable should render with hovered highlighting.
    #[inline]
    pub const fn is_highlighted(self) -> bool {
        self.contains(Self::HIGHLIGHT)
    }

    /// Returns `true` if clicking this selectable should close enclosing popups,
    /// matching Dear ImGui's interaction between `ItemFlags::AUTO_CLOSE_POPUPS`
    /// and `SelectableFlags::NO_AUTO_CLOSE_POPUPS`.
    #[inline]
    pub const fn should_auto_close_popup(self, item_flags: ItemFlags) -> bool {
        item_flags.contains(ItemFlags::AUTO_CLOSE_POPUPS) && !self.no_auto_close_popups()
    }

    /// Converts the relevant selectable behavior flags into the corresponding
    /// [`ButtonFlags`] mask used by `button_behavior`, matching Dear ImGui's
    /// `ImGui::Selectable()` translation 1:1.
    #[inline]
    pub const fn to_button_flags(self) -> ButtonFlags {
        let mut out = ButtonFlags::NONE.0;
        if self.contains(Self::NO_HOLDING_ACTIVE_ID) {
            out |= ButtonFlags::NO_HOLDING_ACTIVE_ID.0;
        }
        if self.contains(Self::SELECT_ON_CLICK) {
            out |= ButtonFlags::PRESSED_ON_CLICK.0;
        }
        if self.contains(Self::SELECT_ON_RELEASE) {
            out |= ButtonFlags::PRESSED_ON_RELEASE.0;
        }
        if self.contains(Self::ALLOW_DOUBLE_CLICK) {
            out |= ButtonFlags::PRESSED_ON_CLICK_RELEASE.0
                | ButtonFlags::PRESSED_ON_DOUBLE_CLICK.0;
        }
        if self.contains(Self::ALLOW_OVERLAP) {
            out |= ButtonFlags::ALLOW_OVERLAP.0;
        }
        if self.contains(Self::NO_SET_KEY_OWNER) {
            out |= ButtonFlags::NO_SET_KEY_OWNER.0;
        }
        ButtonFlags::from_bits_retain(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_none_are_empty() {
        assert_eq!(SelectableFlags::default(), SelectableFlags::NONE);
        assert!(SelectableFlags::NONE.is_empty());
        assert_eq!(SelectableFlags::NONE.bits(), 0);
    }

    #[test]
    fn public_flag_values_match_dear_imgui() {
        assert_eq!(SelectableFlags::NO_AUTO_CLOSE_POPUPS.bits(), 1 << 0);
        assert_eq!(SelectableFlags::SPAN_ALL_COLUMNS.bits(), 1 << 1);
        assert_eq!(SelectableFlags::ALLOW_DOUBLE_CLICK.bits(), 1 << 2);
        assert_eq!(SelectableFlags::DISABLED.bits(), 1 << 3);
        assert_eq!(SelectableFlags::ALLOW_OVERLAP.bits(), 1 << 4);
        assert_eq!(SelectableFlags::HIGHLIGHT.bits(), 1 << 5);
    }

    #[test]
    fn dont_close_popups_aliases_no_auto_close_popups() {
        assert_eq!(
            SelectableFlags::DONT_CLOSE_POPUPS,
            SelectableFlags::NO_AUTO_CLOSE_POPUPS
        );
        let combined = SelectableFlags::DONT_CLOSE_POPUPS | SelectableFlags::SPAN_ALL_COLUMNS;
        assert!(combined.contains(SelectableFlags::NO_AUTO_CLOSE_POPUPS));
        assert!(combined.no_auto_close_popups());
    }

    #[test]
    fn private_flag_values_match_dear_imgui() {
        assert_eq!(SelectableFlags::NO_HOLDING_ACTIVE_ID.bits(), 1 << 20);
        assert_eq!(SelectableFlags::SELECT_ON_NAV.bits(), 1 << 21);
        assert_eq!(SelectableFlags::SELECT_ON_CLICK.bits(), 1 << 22);
        assert_eq!(SelectableFlags::SELECT_ON_RELEASE.bits(), 1 << 23);
        assert_eq!(SelectableFlags::SPAN_AVAIL_WIDTH.bits(), 1 << 24);
        assert_eq!(SelectableFlags::SET_NAV_ID_ON_HOVER.bits(), 1 << 25);
        assert_eq!(SelectableFlags::NO_PAD_WITH_HALF_SPACING.bits(), 1 << 26);
        assert_eq!(SelectableFlags::NO_SET_KEY_OWNER.bits(), 1 << 27);
    }

    #[test]
    fn masks_are_disjoint_and_cover_all_flags() {
        let public = [
            SelectableFlags::NO_AUTO_CLOSE_POPUPS,
            SelectableFlags::SPAN_ALL_COLUMNS,
            SelectableFlags::ALLOW_DOUBLE_CLICK,
            SelectableFlags::DISABLED,
            SelectableFlags::ALLOW_OVERLAP,
            SelectableFlags::HIGHLIGHT,
        ];
        let private = [
            SelectableFlags::NO_HOLDING_ACTIVE_ID,
            SelectableFlags::SELECT_ON_NAV,
            SelectableFlags::SELECT_ON_CLICK,
            SelectableFlags::SELECT_ON_RELEASE,
            SelectableFlags::SPAN_AVAIL_WIDTH,
            SelectableFlags::SET_NAV_ID_ON_HOVER,
            SelectableFlags::NO_PAD_WITH_HALF_SPACING,
            SelectableFlags::NO_SET_KEY_OWNER,
        ];

        assert!(!SelectableFlags::PUBLIC_MASK.intersects(SelectableFlags::PRIVATE_MASK));

        let mut acc_pub = SelectableFlags::NONE;
        for f in public {
            assert_eq!(f.bits().count_ones(), 1);
            assert!(!acc_pub.intersects(f));
            acc_pub |= f;
        }
        assert_eq!(acc_pub, SelectableFlags::PUBLIC_MASK);

        let mut acc_priv = SelectableFlags::NONE;
        for f in private {
            assert_eq!(f.bits().count_ones(), 1);
            assert!(!acc_priv.intersects(f));
            acc_priv |= f;
        }
        assert_eq!(acc_priv, SelectableFlags::PRIVATE_MASK);
    }

    #[test]
    fn bitwise_operations_and_mutators() {
        let mut flags = SelectableFlags::NONE;
        flags.insert(SelectableFlags::HIGHLIGHT);
        assert!(flags.is_highlighted());
        assert!(!flags.is_disabled());

        flags |= SelectableFlags::DISABLED | SelectableFlags::SPAN_ALL_COLUMNS;
        assert!(flags.is_disabled());
        assert!(flags.spans_all_columns());
        assert!(flags.contains(SelectableFlags::HIGHLIGHT | SelectableFlags::DISABLED));

        flags.remove(SelectableFlags::HIGHLIGHT);
        assert!(!flags.is_highlighted());

        flags.set(SelectableFlags::ALLOW_DOUBLE_CLICK, true);
        assert!(flags.allows_double_click());
        flags.set(SelectableFlags::ALLOW_DOUBLE_CLICK, false);
        assert!(!flags.allows_double_click());

        let toggled = flags ^ SelectableFlags::ALLOW_OVERLAP;
        assert!(toggled.allows_overlap());
        assert_eq!(
            toggled & SelectableFlags::ALLOW_OVERLAP,
            SelectableFlags::ALLOW_OVERLAP
        );

        let mut masked = toggled;
        masked &= !SelectableFlags::DISABLED;
        assert!(!masked.is_disabled());
        assert!(masked.spans_all_columns());
        assert!(masked.allows_overlap());

        masked ^= SelectableFlags::SPAN_ALL_COLUMNS;
        assert!(!masked.spans_all_columns());

        assert_eq!(
            SelectableFlags::from_bits_retain(masked.bits()),
            masked
        );
    }

    #[test]
    fn should_auto_close_popup_respects_item_and_selectable_flags() {
        let auto = ItemFlags::AUTO_CLOSE_POPUPS;
        assert!(SelectableFlags::NONE.should_auto_close_popup(auto));
        assert!(SelectableFlags::HIGHLIGHT.should_auto_close_popup(auto));
        assert!(!SelectableFlags::NO_AUTO_CLOSE_POPUPS.should_auto_close_popup(auto));
        assert!(!SelectableFlags::DONT_CLOSE_POPUPS.should_auto_close_popup(auto));
        assert!(!SelectableFlags::NONE.should_auto_close_popup(ItemFlags::NONE));
        assert!(!SelectableFlags::NO_AUTO_CLOSE_POPUPS.should_auto_close_popup(ItemFlags::NONE));
    }

    #[test]
    fn to_button_flags_maps_exact_behavior_bits() {
        assert_eq!(SelectableFlags::NONE.to_button_flags(), ButtonFlags::NONE);

        // Non-button visual/layout/popup flags produce no ButtonFlags.
        let non_button = SelectableFlags::NO_AUTO_CLOSE_POPUPS
            | SelectableFlags::SPAN_ALL_COLUMNS
            | SelectableFlags::DISABLED
            | SelectableFlags::HIGHLIGHT
            | SelectableFlags::SPAN_AVAIL_WIDTH
            | SelectableFlags::SELECT_ON_NAV
            | SelectableFlags::SET_NAV_ID_ON_HOVER
            | SelectableFlags::NO_PAD_WITH_HALF_SPACING;
        assert_eq!(non_button.to_button_flags(), ButtonFlags::NONE);

        assert_eq!(
            SelectableFlags::NO_HOLDING_ACTIVE_ID.to_button_flags(),
            ButtonFlags::NO_HOLDING_ACTIVE_ID
        );
        assert_eq!(
            SelectableFlags::SELECT_ON_CLICK.to_button_flags(),
            ButtonFlags::PRESSED_ON_CLICK
        );
        assert_eq!(
            SelectableFlags::SELECT_ON_RELEASE.to_button_flags(),
            ButtonFlags::PRESSED_ON_RELEASE
        );
        assert_eq!(
            SelectableFlags::ALLOW_DOUBLE_CLICK.to_button_flags(),
            ButtonFlags::PRESSED_ON_CLICK_RELEASE | ButtonFlags::PRESSED_ON_DOUBLE_CLICK
        );
        assert_eq!(
            SelectableFlags::ALLOW_OVERLAP.to_button_flags(),
            ButtonFlags::ALLOW_OVERLAP
        );
        assert_eq!(
            SelectableFlags::NO_SET_KEY_OWNER.to_button_flags(),
            ButtonFlags::NO_SET_KEY_OWNER
        );

        let all_mapped = SelectableFlags::NO_HOLDING_ACTIVE_ID
            | SelectableFlags::SELECT_ON_CLICK
            | SelectableFlags::SELECT_ON_RELEASE
            | SelectableFlags::ALLOW_DOUBLE_CLICK
            | SelectableFlags::ALLOW_OVERLAP
            | SelectableFlags::NO_SET_KEY_OWNER;
        assert_eq!(
            all_mapped.to_button_flags(),
            ButtonFlags::NO_HOLDING_ACTIVE_ID
                | ButtonFlags::PRESSED_ON_CLICK
                | ButtonFlags::PRESSED_ON_RELEASE
                | ButtonFlags::PRESSED_ON_CLICK_RELEASE
                | ButtonFlags::PRESSED_ON_DOUBLE_CLICK
                | ButtonFlags::ALLOW_OVERLAP
                | ButtonFlags::NO_SET_KEY_OWNER
        );
    }
}

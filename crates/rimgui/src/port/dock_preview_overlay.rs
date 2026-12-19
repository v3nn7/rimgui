// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui Docking drop-zone compass and animated preview overlay.
//!
//! Pure safe Rust 1:1 port of Dear ImGui's docking drop target overlay:
//!
//! - [`DockDropZone`]: central tab merge, 4 inner node split targets, and 4
//!   outer root/viewport edge split targets.
//! - [`DockDropMask`] and [`DockNodeDropCaps`]: bitmask and capability model
//!   mirroring Dear ImGui's `ImGuiDockNodeFlags_` filtering rules.
//! - [`DockCompassLayout`]: sizing, spacing, split ratios, DPI scaling, compact
//!   node adaptation, and optional edge-band hit-test tuning.
//! - [`DockPreviewTheme`]: color palette matching Dear ImGui docking preview
//!   styling with dark, light, classic, and high-contrast presets.
//! - [`DockPreviewAnimator`]: deterministic, frame-rate-independent smoothing
//!   for preview rectangle morphing, overlay fade in/out, per-button hover
//!   highlights, and subtle pulse modulation.
//! - [`compute_compass_buttons`]: zero-allocation inner cross and outer edge
//!   target layout solver.
//! - [`hit_test_dock_drop_zone`]: deterministic priority hit testing across
//!   outer buttons, inner buttons, and optional edge-band fallbacks.
//! - [`compute_dock_preview_rect`] and [`compute_dock_split_result`]: exact
//!   split/merge destination rectangle and divider computation.
//! - [`draw_dock_preview_overlay`]: zero-allocation [`DrawList`] renderer with
//!   preview fill/border, split divider line, cross backdrop, rounded target
//!   buttons, miniature split-icon glyphs, and directional chevrons.
//! - [`DockOverlayController`]: ergonomic per-frame drag-overlay state machine
//!   tying layout, theme, buttons, hit testing, animation, and rendering
//!   together without globals, `unsafe`, `static mut`, or `Rc<RefCell<_>>`.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::draw::DrawList;
use crate::types::{
    Color, Direction, DrawFlags, IM_COL32_A_MASK, Rect, Vec2, im_col32, im_col32_a, im_col32_b,
    im_col32_g, im_col32_r,
};

// ---------------------------------------------------------------------------
// Module constants
// ---------------------------------------------------------------------------

/// Default width/height of an inner compass drop button at 1.0x DPI scale.
pub const DEFAULT_COMPASS_BUTTON_SIZE: f32 = 40.0;

/// Default gap between adjacent buttons in the inner 5-button cross.
pub const DEFAULT_COMPASS_BUTTON_GAP: f32 = 6.0;

/// Default width/height of an outer edge drop button at 1.0x DPI scale.
pub const DEFAULT_OUTER_BUTTON_SIZE: f32 = 40.0;

/// Default inset margin between an outer button and the host viewport edge.
pub const DEFAULT_OUTER_EDGE_MARGIN: f32 = 10.0;

/// Default split ratio for inner Left/Right/Top/Bottom splits.
pub const DEFAULT_INNER_SPLIT_RATIO: f32 = 0.5;

/// Default split ratio for outer Left/Right/Top/Bottom edge splits.
///
/// Dear ImGui typically docks outer viewport panels to a narrower strip than
/// 50% so the central workspace remains dominant.
pub const DEFAULT_OUTER_SPLIT_RATIO: f32 = 0.25;

/// Minimum allowed split ratio used when sanitizing layout ratios.
pub const DEFAULT_MIN_SPLIT_RATIO: f32 = 0.05;

/// Maximum allowed split ratio used when sanitizing layout ratios.
pub const DEFAULT_MAX_SPLIT_RATIO: f32 = 0.95;

/// Minimum button visual scale when adapting to constrained dock nodes.
pub const DEFAULT_MIN_COMPACT_SCALE: f32 = 0.55;

/// Maximum frame delta accepted by [`DockPreviewAnimator::update`] (seconds).
pub const MAX_ANIMATOR_DT: f32 = 0.25;

/// Number of variants in [`DockDropZone`].
pub const DOCK_DROP_ZONE_COUNT: usize = 10;

/// Number of inner compass buttons (Center + Left + Right + Top + Bottom).
pub const INNER_COMPASS_BUTTON_COUNT: usize = 5;

/// Number of outer edge compass buttons (OuterLeft/Right/Top/Bottom).
pub const OUTER_COMPASS_BUTTON_COUNT: usize = 4;

// ---------------------------------------------------------------------------
// DockDropZone
// ---------------------------------------------------------------------------

/// Docking drop target zone matching Dear ImGui's dock compass buttons.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockDropZone {
    /// No active drop target.
    #[default]
    None = 0,
    /// Tab-merge into the hovered node's center tab bar.
    Center = 1,
    /// Split the hovered node horizontally, docking on the left half.
    Left = 2,
    /// Split the hovered node horizontally, docking on the right half.
    Right = 3,
    /// Split the hovered node vertically, docking on the top half.
    Top = 4,
    /// Split the hovered node vertically, docking on the bottom half.
    Bottom = 5,
    /// Split the outer host/dockspace rect along its left edge.
    OuterLeft = 6,
    /// Split the outer host/dockspace rect along its right edge.
    OuterRight = 7,
    /// Split the outer host/dockspace rect along its top edge.
    OuterTop = 8,
    /// Split the outer host/dockspace rect along its bottom edge.
    OuterBottom = 9,
}

impl DockDropZone {
    /// All 10 variants in discriminant order.
    pub const ALL: [Self; DOCK_DROP_ZONE_COUNT] = [
        Self::None,
        Self::Center,
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
        Self::OuterLeft,
        Self::OuterRight,
        Self::OuterTop,
        Self::OuterBottom,
    ];

    /// The 5 inner compass button zones in canonical layout order.
    pub const INNER_ALL: [Self; INNER_COMPASS_BUTTON_COUNT] = [
        Self::Center,
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
    ];

    /// The 4 inner directional split zones (excluding [`Self::Center`]).
    pub const INNER_SPLITS: [Self; 4] = [Self::Left, Self::Right, Self::Top, Self::Bottom];

    /// The 4 outer host-edge split zones in canonical layout order.
    pub const OUTER_ALL: [Self; OUTER_COMPASS_BUTTON_COUNT] = [
        Self::OuterLeft,
        Self::OuterRight,
        Self::OuterTop,
        Self::OuterBottom,
    ];

    /// All 8 directional split zones (inner + outer).
    pub const ALL_SPLITS: [Self; 8] = [
        Self::Left,
        Self::Right,
        Self::Top,
        Self::Bottom,
        Self::OuterLeft,
        Self::OuterRight,
        Self::OuterTop,
        Self::OuterBottom,
    ];

    /// Returns the dense array index `0..10` for this zone.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Converts a dense index back into a [`DockDropZone`].
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::None),
            1 => Some(Self::Center),
            2 => Some(Self::Left),
            3 => Some(Self::Right),
            4 => Some(Self::Top),
            5 => Some(Self::Bottom),
            6 => Some(Self::OuterLeft),
            7 => Some(Self::OuterRight),
            8 => Some(Self::OuterTop),
            9 => Some(Self::OuterBottom),
            _ => Option::None,
        }
    }

    /// Returns `true` when this zone is [`Self::None`].
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    /// Returns `true` when this zone represents an actionable drop target.
    #[inline]
    pub const fn is_some(self) -> bool {
        !self.is_none()
    }

    /// Returns `true` when this zone is [`Self::Center`].
    #[inline]
    pub const fn is_center(self) -> bool {
        matches!(self, Self::Center)
    }

    /// Returns `true` for inner node targets (Center, Left, Right, Top, Bottom).
    #[inline]
    pub const fn is_inner(self) -> bool {
        matches!(
            self,
            Self::Center | Self::Left | Self::Right | Self::Top | Self::Bottom
        )
    }

    /// Returns `true` for outer host-edge split targets.
    #[inline]
    pub const fn is_outer(self) -> bool {
        matches!(
            self,
            Self::OuterLeft | Self::OuterRight | Self::OuterTop | Self::OuterBottom
        )
    }

    /// Returns `true` for any split target (inner or outer directional zone).
    #[inline]
    pub const fn is_split(self) -> bool {
        self.is_some() && !self.is_center()
    }

    /// Returns `true` for horizontal left/right split zones.
    #[inline]
    pub const fn is_horizontal(self) -> bool {
        matches!(
            self,
            Self::Left | Self::Right | Self::OuterLeft | Self::OuterRight
        )
    }

    /// Returns `true` for vertical top/bottom split zones.
    #[inline]
    pub const fn is_vertical(self) -> bool {
        matches!(
            self,
            Self::Top | Self::Bottom | Self::OuterTop | Self::OuterBottom
        )
    }

    /// Returns `true` if the dropped window occupies the first child slot
    /// (left for horizontal splits, top for vertical splits).
    #[inline]
    pub const fn is_first_child(self) -> bool {
        matches!(
            self,
            Self::Left | Self::Top | Self::OuterLeft | Self::OuterTop
        )
    }

    /// Maps this zone to Dear ImGui's [`Direction`].
    #[inline]
    pub const fn to_direction(self) -> Direction {
        match self {
            Self::None | Self::Center => Direction::None,
            Self::Left | Self::OuterLeft => Direction::Left,
            Self::Right | Self::OuterRight => Direction::Right,
            Self::Top | Self::OuterTop => Direction::Up,
            Self::Bottom | Self::OuterBottom => Direction::Down,
        }
    }

    /// Constructs a directional zone from a [`Direction`] and outer flag.
    #[inline]
    pub const fn from_direction(dir: Direction, outer: bool) -> Self {
        match (dir, outer) {
            (Direction::None, _) => Self::None,
            (Direction::Left, false) => Self::Left,
            (Direction::Right, false) => Self::Right,
            (Direction::Up, false) => Self::Top,
            (Direction::Down, false) => Self::Bottom,
            (Direction::Left, true) => Self::OuterLeft,
            (Direction::Right, true) => Self::OuterRight,
            (Direction::Up, true) => Self::OuterTop,
            (Direction::Down, true) => Self::OuterBottom,
        }
    }

    /// Returns the opposite directional zone (preserving inner/outer scope).
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Center => Self::Center,
            Self::Left => Self::Right,
            Self::Right => Self::Left,
            Self::Top => Self::Bottom,
            Self::Bottom => Self::Top,
            Self::OuterLeft => Self::OuterRight,
            Self::OuterRight => Self::OuterLeft,
            Self::OuterTop => Self::OuterBottom,
            Self::OuterBottom => Self::OuterTop,
        }
    }

    /// Converts an inner directional zone to its outer counterpart.
    #[inline]
    pub const fn to_outer(self) -> Self {
        match self {
            Self::Left => Self::OuterLeft,
            Self::Right => Self::OuterRight,
            Self::Top => Self::OuterTop,
            Self::Bottom => Self::OuterBottom,
            other => other,
        }
    }

    /// Converts an outer directional zone to its inner counterpart.
    #[inline]
    pub const fn to_inner(self) -> Self {
        match self {
            Self::OuterLeft => Self::Left,
            Self::OuterRight => Self::Right,
            Self::OuterTop => Self::Top,
            Self::OuterBottom => Self::Bottom,
            other => other,
        }
    }

    /// Returns `(is_horizontal, is_first_child)` for split zones, or `None`
    /// for [`Self::None`] and [`Self::Center`].
    #[inline]
    pub const fn split_axis_sign(self) -> Option<(bool, bool)> {
        match self {
            Self::Left | Self::OuterLeft => Some((true, true)),
            Self::Right | Self::OuterRight => Some((true, false)),
            Self::Top | Self::OuterTop => Some((false, true)),
            Self::Bottom | Self::OuterBottom => Some((false, false)),
            Self::None | Self::Center => Option::None,
        }
    }

    /// Returns the outward unit direction vector for this target zone.
    #[inline]
    pub const fn unit_normal(self) -> Vec2 {
        match self {
            Self::None | Self::Center => Vec2::ZERO,
            Self::Left | Self::OuterLeft => Vec2::new(-1.0, 0.0),
            Self::Right | Self::OuterRight => Vec2::new(1.0, 0.0),
            Self::Top | Self::OuterTop => Vec2::new(0.0, -1.0),
            Self::Bottom | Self::OuterBottom => Vec2::new(0.0, 1.0),
        }
    }

    /// Returns the glyph icon kind corresponding to this drop zone.
    #[inline]
    pub const fn icon_kind(self) -> DockButtonIcon {
        match self {
            Self::None => DockButtonIcon::None,
            Self::Center => DockButtonIcon::Center,
            Self::Left => DockButtonIcon::SplitLeft,
            Self::Right => DockButtonIcon::SplitRight,
            Self::Top => DockButtonIcon::SplitTop,
            Self::Bottom => DockButtonIcon::SplitBottom,
            Self::OuterLeft => DockButtonIcon::OuterLeft,
            Self::OuterRight => DockButtonIcon::OuterRight,
            Self::OuterTop => DockButtonIcon::OuterTop,
            Self::OuterBottom => DockButtonIcon::OuterBottom,
        }
    }

    /// Human-readable static name suitable for logs and diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::Center => "Center",
            Self::Left => "Left",
            Self::Right => "Right",
            Self::Top => "Top",
            Self::Bottom => "Bottom",
            Self::OuterLeft => "OuterLeft",
            Self::OuterRight => "OuterRight",
            Self::OuterTop => "OuterTop",
            Self::OuterBottom => "OuterBottom",
        }
    }

    /// Single-bit representation in [`DockDropMask`].
    #[inline]
    pub const fn mask(self) -> DockDropMask {
        match self {
            Self::None => DockDropMask::NONE,
            Self::Center => DockDropMask::CENTER,
            Self::Left => DockDropMask::LEFT,
            Self::Right => DockDropMask::RIGHT,
            Self::Top => DockDropMask::TOP,
            Self::Bottom => DockDropMask::BOTTOM,
            Self::OuterLeft => DockDropMask::OUTER_LEFT,
            Self::OuterRight => DockDropMask::OUTER_RIGHT,
            Self::OuterTop => DockDropMask::OUTER_TOP,
            Self::OuterBottom => DockDropMask::OUTER_BOTTOM,
        }
    }
}

// ---------------------------------------------------------------------------
// DockDropMask
// ---------------------------------------------------------------------------

/// Bitmask selecting which [`DockDropZone`] targets are enabled/visible.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DockDropMask(pub u16);

impl DockDropMask {
    pub const NONE: Self = Self(0);
    pub const CENTER: Self = Self(1 << 0);
    pub const LEFT: Self = Self(1 << 1);
    pub const RIGHT: Self = Self(1 << 2);
    pub const TOP: Self = Self(1 << 3);
    pub const BOTTOM: Self = Self(1 << 4);
    pub const OUTER_LEFT: Self = Self(1 << 5);
    pub const OUTER_RIGHT: Self = Self(1 << 6);
    pub const OUTER_TOP: Self = Self(1 << 7);
    pub const OUTER_BOTTOM: Self = Self(1 << 8);

    pub const INNER_SPLITS: Self =
        Self(Self::LEFT.0 | Self::RIGHT.0 | Self::TOP.0 | Self::BOTTOM.0);
    pub const INNER_ALL: Self = Self(Self::CENTER.0 | Self::INNER_SPLITS.0);
    pub const OUTER_ALL: Self =
        Self(Self::OUTER_LEFT.0 | Self::OUTER_RIGHT.0 | Self::OUTER_TOP.0 | Self::OUTER_BOTTOM.0);
    pub const ALL: Self = Self(Self::INNER_ALL.0 | Self::OUTER_ALL.0);

    /// Returns `true` when `zone` is enabled in this mask.
    #[inline]
    pub const fn contains_zone(self, zone: DockDropZone) -> bool {
        let bit = zone.mask().0;
        bit != 0 && (self.0 & bit) == bit
    }

    /// Returns `true` when all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` when no drop zones are enabled.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the number of enabled drop zones.
    #[inline]
    pub const fn count(self) -> u32 {
        (self.0 & Self::ALL.0).count_ones()
    }

    /// Returns a mask with `zone` enabled.
    #[inline]
    pub const fn with_zone(self, zone: DockDropZone) -> Self {
        Self(self.0 | zone.mask().0)
    }

    /// Returns a mask with `zone` disabled.
    #[inline]
    pub const fn without_zone(self, zone: DockDropZone) -> Self {
        Self(self.0 & !zone.mask().0)
    }

    /// Computes the enabled drop mask from node capabilities.
    #[inline]
    pub const fn from_capabilities(caps: DockNodeDropCaps) -> Self {
        caps.effective_mask()
    }

    /// Returns `true` if any inner zone bit is set.
    #[inline]
    pub const fn has_any_inner(self) -> bool {
        (self.0 & Self::INNER_ALL.0) != 0
    }

    /// Returns `true` if any outer zone bit is set.
    #[inline]
    pub const fn has_any_outer(self) -> bool {
        (self.0 & Self::OUTER_ALL.0) != 0
    }
}

impl BitOr for DockDropMask {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for DockDropMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for DockDropMask {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for DockDropMask {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl BitXor for DockDropMask {
    type Output = Self;
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl BitXorAssign for DockDropMask {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Not for DockDropMask {
    type Output = Self;
    #[inline]
    fn not(self) -> Self {
        Self(!self.0 & Self::ALL.0)
    }
}

// ---------------------------------------------------------------------------
// DockNodeDropCaps
// ---------------------------------------------------------------------------

/// Drop-eligibility descriptor for a dock node and drag payload.
///
/// Mirrors Dear ImGui's runtime checks across `ImGuiDockNodeFlags_`,
/// `ImGuiDockNodeFlagsPrivate_`, and window class docking constraints.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DockNodeDropCaps {
    /// Allow tab-merge into the center target.
    pub allow_center: bool,
    /// Allow inner Left/Right/Top/Bottom split targets.
    pub allow_split_inner: bool,
    /// Allow individual inner split directions (Left, Right, Top, Bottom).
    pub allow_inner_left: bool,
    pub allow_inner_right: bool,
    pub allow_inner_top: bool,
    pub allow_inner_bottom: bool,
    /// Allow outer host/viewport edge split targets.
    pub allow_outer: bool,
    /// Allow individual outer split directions.
    pub allow_outer_left: bool,
    pub allow_outer_right: bool,
    pub allow_outer_top: bool,
    pub allow_outer_bottom: bool,
    /// Target node is marked `CENTRAL_NODE`.
    pub is_central_node: bool,
    /// Target node is a root `DOCK_SPACE`.
    pub is_root_dockspace: bool,
    /// Target node currently contains no docked windows.
    pub is_empty_node: bool,
    /// Mirrors `NO_DOCKING_OVER_ME`.
    pub no_docking_over_me: bool,
    /// Mirrors `NO_DOCKING_OVER_EMPTY`.
    pub no_docking_over_empty: bool,
    /// Mirrors `NO_DOCKING_OVER_CENTRAL_NODE`.
    pub no_docking_over_central: bool,
    /// Mirrors `NO_DOCKING_SPLIT`.
    pub no_docking_split: bool,
    /// Mirrors dragging a window with `NO_DOCKING_OVER_OTHER`.
    pub payload_no_docking_over_other: bool,
    /// Mirrors dragging a window with `NO_DOCKING_SPLIT_OTHER`.
    pub payload_no_docking_split_other: bool,
    /// Whether an outer host/viewport rect is available for outer buttons.
    pub has_outer_host: bool,
    /// Suppress inner targets and show only outer edge targets.
    pub prefer_outer_only: bool,
}

impl Default for DockNodeDropCaps {
    #[inline]
    fn default() -> Self {
        Self::standard()
    }
}

impl DockNodeDropCaps {
    /// Standard dock node allowing center merge, all 4 inner splits, and all 4 outer splits.
    #[inline]
    pub const fn standard() -> Self {
        Self {
            allow_center: true,
            allow_split_inner: true,
            allow_inner_left: true,
            allow_inner_right: true,
            allow_inner_top: true,
            allow_inner_bottom: true,
            allow_outer: true,
            allow_outer_left: true,
            allow_outer_right: true,
            allow_outer_top: true,
            allow_outer_bottom: true,
            is_central_node: false,
            is_root_dockspace: false,
            is_empty_node: false,
            no_docking_over_me: false,
            no_docking_over_empty: false,
            no_docking_over_central: false,
            no_docking_split: false,
            payload_no_docking_over_other: false,
            payload_no_docking_split_other: false,
            has_outer_host: true,
            prefer_outer_only: false,
        }
    }

    /// Capabilities for a node that forbids center docking into its central slot.
    #[inline]
    pub const fn central_node(no_docking_over_central: bool) -> Self {
        let mut c = Self::standard();
        c.is_central_node = true;
        c.no_docking_over_central = no_docking_over_central;
        c
    }

    /// Capabilities for a node with splitting disabled (tab-merge only).
    #[inline]
    pub const fn no_split() -> Self {
        let mut c = Self::standard();
        c.no_docking_split = true;
        c.allow_outer = false;
        c
    }

    /// Capabilities for a node that allows splitting around it, but not center docking.
    #[inline]
    pub const fn no_center() -> Self {
        let mut c = Self::standard();
        c.allow_center = false;
        c
    }

    /// Capabilities with every drop target disabled.
    #[inline]
    pub const fn disabled() -> Self {
        let mut c = Self::standard();
        c.allow_center = false;
        c.allow_split_inner = false;
        c.allow_outer = false;
        c
    }

    /// Returns a copy with outer targets restricted to the host availability flag.
    #[inline]
    pub const fn with_outer_host(mut self, has_outer_host: bool) -> Self {
        self.has_outer_host = has_outer_host;
        self
    }

    /// Computes the effective enabled [`DockDropMask`] after applying all flags.
    pub const fn effective_mask(&self) -> DockDropMask {
        let mut mask = DockDropMask::NONE;

        let blocked_over = self.no_docking_over_me
            || self.payload_no_docking_over_other
            || (self.is_empty_node && self.no_docking_over_empty)
            || (self.is_central_node && self.no_docking_over_central);

        let blocked_split = self.no_docking_split || self.payload_no_docking_split_other;

        if !self.prefer_outer_only {
            if self.allow_center && !blocked_over {
                mask.0 |= DockDropMask::CENTER.0;
            }
            if self.allow_split_inner && !blocked_split {
                if self.allow_inner_left {
                    mask.0 |= DockDropMask::LEFT.0;
                }
                if self.allow_inner_right {
                    mask.0 |= DockDropMask::RIGHT.0;
                }
                if self.allow_inner_top {
                    mask.0 |= DockDropMask::TOP.0;
                }
                if self.allow_inner_bottom {
                    mask.0 |= DockDropMask::BOTTOM.0;
                }
            }
        }

        if self.has_outer_host && self.allow_outer && !self.payload_no_docking_split_other {
            if self.allow_outer_left {
                mask.0 |= DockDropMask::OUTER_LEFT.0;
            }
            if self.allow_outer_right {
                mask.0 |= DockDropMask::OUTER_RIGHT.0;
            }
            if self.allow_outer_top {
                mask.0 |= DockDropMask::OUTER_TOP.0;
            }
            if self.allow_outer_bottom {
                mask.0 |= DockDropMask::OUTER_BOTTOM.0;
            }
        }

        mask
    }

    /// Returns only the enabled outer edge drop bits.
    #[inline]
    pub const fn effective_outer_mask(&self) -> DockDropMask {
        DockDropMask(self.effective_mask().0 & DockDropMask::OUTER_ALL.0)
    }

    /// Returns only the enabled inner compass drop bits.
    #[inline]
    pub const fn effective_inner_mask(&self) -> DockDropMask {
        DockDropMask(self.effective_mask().0 & DockDropMask::INNER_ALL.0)
    }
}

// ---------------------------------------------------------------------------
// DockButtonIcon
// ---------------------------------------------------------------------------

/// Miniature docking glyph rendered inside each compass button.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DockButtonIcon {
    #[default]
    None = 0,
    Center = 1,
    SplitLeft = 2,
    SplitRight = 3,
    SplitTop = 4,
    SplitBottom = 5,
    OuterLeft = 6,
    OuterRight = 7,
    OuterTop = 8,
    OuterBottom = 9,
}

// ---------------------------------------------------------------------------
// DockCompassButton & DockCompassButtons
// ---------------------------------------------------------------------------

/// Computed geometry and interaction state for a single compass drop button.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockCompassButton {
    /// Target drop zone represented by this button.
    pub zone: DockDropZone,
    /// Outer button bounds in screen coordinates.
    pub rect: Rect,
    /// Inset bounds used for drawing the miniature split/edge icon glyph.
    pub inner_rect: Rect,
    /// Precomputed center point of [`Self::rect`].
    pub center: Vec2,
    /// Whether this button is currently eligible for docking.
    pub enabled: bool,
    /// Whether the pointer is currently hovering this button.
    pub hovered: bool,
    /// Whether this button is the currently selected/active drop target.
    pub active: bool,
    /// Icon glyph kind drawn inside the button.
    pub icon_kind: DockButtonIcon,
}

impl Default for DockCompassButton {
    #[inline]
    fn default() -> Self {
        Self {
            zone: DockDropZone::None,
            rect: Rect::ZERO,
            inner_rect: Rect::ZERO,
            center: Vec2::ZERO,
            enabled: false,
            hovered: false,
            active: false,
            icon_kind: DockButtonIcon::None,
        }
    }
}

impl DockCompassButton {
    /// Constructs a new button with `inner_rect` inset from `rect`.
    #[inline]
    pub fn new(zone: DockDropZone, rect: Rect, icon_pad: f32, enabled: bool) -> Self {
        let inner_rect = inset_rect_clamped(rect, icon_pad);
        Self {
            zone,
            rect,
            inner_rect,
            center: rect.center(),
            enabled,
            hovered: false,
            active: false,
            icon_kind: zone.icon_kind(),
        }
    }

    /// Returns the hit-test rectangle expanded by `pad` pixels on each side.
    #[inline]
    pub fn hit_rect(&self, pad: f32) -> Rect {
        if pad > 0.0 && pad.is_finite() {
            self.rect.expand(pad)
        } else {
            self.rect
        }
    }

    /// Half-open containment test matching `ImRect::Contains`.
    #[inline]
    pub fn contains(&self, p: Vec2) -> bool {
        self.rect.contains(p)
    }

    /// Half-open containment test expanded by uniform `pad`.
    #[inline]
    pub fn contains_with_pad(&self, p: Vec2, pad: f32) -> bool {
        self.hit_rect(pad).contains(p)
    }

    /// Squared Euclidean distance from `p` to this button's center.
    #[inline]
    pub fn distance_sq_to_center(&self, p: Vec2) -> f32 {
        (p - self.center).length_sqr()
    }
}

/// Zero-allocation collection of inner (5) and outer (4) compass buttons.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockCompassButtons {
    /// Inner buttons in order: Center, Left, Right, Top, Bottom.
    pub inner: [DockCompassButton; INNER_COMPASS_BUTTON_COUNT],
    /// Outer buttons in order: OuterLeft, OuterRight, OuterTop, OuterBottom.
    pub outer: [DockCompassButton; OUTER_COMPASS_BUTTON_COUNT],
    /// Whether outer edge buttons were computed against a valid host rect.
    pub outer_present: bool,
    /// Whether the inner cross fits comfortably at full scale.
    pub is_compact: bool,
    /// Effective scale factor applied to the inner cross buttons (`0.0..=1.0+`).
    pub inner_scale: f32,
    /// Target dock node rect used to lay out the inner cross.
    pub node_rect: Rect,
    /// Host/dockspace rect used to lay out outer edge buttons.
    pub host_rect: Rect,
    /// Center point of the 5-button inner cross.
    pub anchor_center: Vec2,
    /// Bounding box enclosing the visible inner cross buttons.
    pub cross_bounds: Rect,
    /// Combined enabled mask matching all enabled buttons in this layout.
    pub enabled_mask: DockDropMask,
}

impl Default for DockCompassButtons {
    fn default() -> Self {
        Self {
            inner: [
                DockCompassButton::new(DockDropZone::Center, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::Left, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::Right, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::Top, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::Bottom, Rect::ZERO, 0.0, false),
            ],
            outer: [
                DockCompassButton::new(DockDropZone::OuterLeft, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::OuterRight, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::OuterTop, Rect::ZERO, 0.0, false),
                DockCompassButton::new(DockDropZone::OuterBottom, Rect::ZERO, 0.0, false),
            ],
            outer_present: false,
            is_compact: false,
            inner_scale: 1.0,
            node_rect: Rect::ZERO,
            host_rect: Rect::ZERO,
            anchor_center: Vec2::ZERO,
            cross_bounds: Rect::ZERO,
            enabled_mask: DockDropMask::NONE,
        }
    }
}

impl DockCompassButtons {
    /// Looks up a button by its [`DockDropZone`].
    #[inline]
    pub fn get(&self, zone: DockDropZone) -> Option<&DockCompassButton> {
        match zone {
            DockDropZone::None => Option::None,
            DockDropZone::Center => Some(&self.inner[0]),
            DockDropZone::Left => Some(&self.inner[1]),
            DockDropZone::Right => Some(&self.inner[2]),
            DockDropZone::Top => Some(&self.inner[3]),
            DockDropZone::Bottom => Some(&self.inner[4]),
            DockDropZone::OuterLeft => Some(&self.outer[0]),
            DockDropZone::OuterRight => Some(&self.outer[1]),
            DockDropZone::OuterTop => Some(&self.outer[2]),
            DockDropZone::OuterBottom => Some(&self.outer[3]),
        }
    }

    /// Looks up a button mutably by its [`DockDropZone`].
    #[inline]
    pub fn get_mut(&mut self, zone: DockDropZone) -> Option<&mut DockCompassButton> {
        match zone {
            DockDropZone::None => Option::None,
            DockDropZone::Center => Some(&mut self.inner[0]),
            DockDropZone::Left => Some(&mut self.inner[1]),
            DockDropZone::Right => Some(&mut self.inner[2]),
            DockDropZone::Top => Some(&mut self.inner[3]),
            DockDropZone::Bottom => Some(&mut self.inner[4]),
            DockDropZone::OuterLeft => Some(&mut self.outer[0]),
            DockDropZone::OuterRight => Some(&mut self.outer[1]),
            DockDropZone::OuterTop => Some(&mut self.outer[2]),
            DockDropZone::OuterBottom => Some(&mut self.outer[3]),
        }
    }

    /// Iterates over the 5 inner compass buttons.
    #[inline]
    pub fn iter_inner(&self) -> core::slice::Iter<'_, DockCompassButton> {
        self.inner.iter()
    }

    /// Iterates over the 4 outer edge compass buttons.
    #[inline]
    pub fn iter_outer(&self) -> core::slice::Iter<'_, DockCompassButton> {
        self.outer.iter()
    }

    /// Iterates over all 9 buttons (inner first, then outer).
    #[inline]
    pub fn iter(&self) -> core::iter::Chain<
        core::slice::Iter<'_, DockCompassButton>,
        core::slice::Iter<'_, DockCompassButton>,
    > {
        self.inner.iter().chain(self.outer.iter())
    }

    /// Returns how many buttons are currently enabled.
    #[inline]
    pub fn enabled_count(&self) -> usize {
        self.inner.iter().filter(|b| b.enabled).count()
            + if self.outer_present {
                self.outer.iter().filter(|b| b.enabled).count()
            } else {
                0
            }
    }

    /// Returns `true` if any inner button is enabled.
    #[inline]
    pub fn has_any_inner_enabled(&self) -> bool {
        self.inner.iter().any(|b| b.enabled)
    }

    /// Returns `true` if outer buttons are present and at least one is enabled.
    #[inline]
    pub fn has_any_outer_enabled(&self) -> bool {
        self.outer_present && self.outer.iter().any(|b| b.enabled)
    }

    /// Marks the button matching `zone` as hovered (clearing all others).
    pub fn set_hovered(&mut self, zone: DockDropZone) {
        for btn in &mut self.inner {
            btn.hovered = btn.enabled && btn.zone == zone;
        }
        for btn in &mut self.outer {
            btn.hovered = self.outer_present && btn.enabled && btn.zone == zone;
        }
    }

    /// Marks the button matching `zone` as active (clearing all others).
    pub fn set_active(&mut self, zone: DockDropZone) {
        for btn in &mut self.inner {
            btn.active = btn.enabled && btn.zone == zone;
        }
        for btn in &mut self.outer {
            btn.active = self.outer_present && btn.enabled && btn.zone == zone;
        }
    }
}

// ---------------------------------------------------------------------------
// DockCompassLayout
// ---------------------------------------------------------------------------

/// Layout, sizing, split-ratio, hit-test, and styling options for the docking
/// compass and preview overlay.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockCompassLayout {
    /// Logical size of each button in the inner 5-button compass cross.
    pub button_size: Vec2,
    /// Logical spacing between adjacent inner compass buttons.
    pub button_gap: f32,
    /// Logical size of each outer edge dock button.
    pub outer_button_size: Vec2,
    /// Inset margin from the outer host rect edge to each outer button.
    pub outer_edge_margin: f32,
    /// Minimum node extent before inner buttons begin scaling down.
    pub min_node_size_for_cross: Vec2,
    /// Minimum node extent below which inner split buttons are suppressed.
    pub min_node_size_for_splits: Vec2,
    /// Lower bound on the automatic compact scale factor.
    pub min_compact_scale: f32,
    /// Rounding radius of compass buttons.
    pub button_rounding: f32,
    /// Rounding radius of the destination preview rectangle.
    pub preview_rounding: f32,
    /// Rounding radius of the subtle backdrop behind the inner cross.
    pub cross_backdrop_rounding: f32,
    /// Padding around the inner cross bounding box for its backdrop panel.
    pub cross_backdrop_padding: f32,
    /// Inset from each button's outer edge to its miniature icon glyph.
    pub button_icon_padding: f32,
    /// Extra hit-test padding added around each button rectangle.
    pub button_hit_pad: f32,
    /// Enable edge-band fallback hit testing when pointer misses buttons.
    pub edge_hover_fallback: bool,
    /// Fraction of node/host dimension used for edge-band fallback.
    pub edge_hover_fraction: f32,
    /// Minimum edge-band thickness in pixels (before DPI scaling).
    pub edge_hover_min_px: f32,
    /// Maximum edge-band thickness in pixels (before DPI scaling).
    pub edge_hover_max_px: f32,
    /// Thickness of outer edge-band fallback strips (before DPI scaling).
    pub outer_edge_band_px: f32,
    /// Split ratio for inner Left/Right/Top/Bottom docking (`0.05..=0.95`).
    pub split_ratio: f32,
    /// Split ratio for outer Left/Right/Top/Bottom docking (`0.05..=0.95`).
    pub outer_split_ratio: f32,
    /// Lower clamp bound for split ratios.
    pub min_split_ratio: f32,
    /// Upper clamp bound for split ratios.
    pub max_split_ratio: f32,
    /// Minimum preview rectangle width/height when container size allows.
    pub min_preview_extent: f32,
    /// Inset margin applied to split preview rectangles.
    pub preview_inset: f32,
    /// Inset margin applied to center tab-merge preview rectangles.
    pub center_preview_inset: f32,
    /// Draw the rounded backdrop behind the inner 5-button cross.
    pub show_cross_backdrop: bool,
    /// Draw miniature split/merge icons inside each button.
    pub show_glyph_icons: bool,
    /// Draw accent edge bars on outer viewport dock buttons.
    pub show_outer_dock_markers: bool,
    /// Draw a crisp border around the animated preview rectangle.
    pub show_drop_border: bool,
    /// Draw a divider line along the split seam between target and remainder.
    pub show_split_divider_line: bool,
    /// Stroke thickness of the preview border.
    pub border_thickness: f32,
    /// Stroke thickness of compass button borders.
    pub button_border_thickness: f32,
    /// Stroke thickness of the split seam divider line.
    pub divider_thickness: f32,
    /// Normalized anchor bias shifting the inner cross inside `node_rect` (`-0.5..=0.5`).
    pub anchor_bias: Vec2,
    /// Clamp the computed inner cross inside `node_rect` when possible.
    pub clamp_cross_to_node: bool,
    /// Display DPI scale factor applied to logical pixel dimensions.
    pub dpi_scale: f32,
}

impl Default for DockCompassLayout {
    fn default() -> Self {
        Self {
            button_size: Vec2::splat(DEFAULT_COMPASS_BUTTON_SIZE),
            button_gap: DEFAULT_COMPASS_BUTTON_GAP,
            outer_button_size: Vec2::splat(DEFAULT_OUTER_BUTTON_SIZE),
            outer_edge_margin: DEFAULT_OUTER_EDGE_MARGIN,
            min_node_size_for_cross: Vec2::new(140.0, 140.0),
            min_node_size_for_splits: Vec2::new(64.0, 64.0),
            min_compact_scale: DEFAULT_MIN_COMPACT_SCALE,
            button_rounding: 4.0,
            preview_rounding: 2.0,
            cross_backdrop_rounding: 6.0,
            cross_backdrop_padding: 6.0,
            button_icon_padding: 7.0,
            button_hit_pad: 2.0,
            edge_hover_fallback: false,
            edge_hover_fraction: 0.18,
            edge_hover_min_px: 16.0,
            edge_hover_max_px: 64.0,
            outer_edge_band_px: 48.0,
            split_ratio: DEFAULT_INNER_SPLIT_RATIO,
            outer_split_ratio: DEFAULT_OUTER_SPLIT_RATIO,
            min_split_ratio: DEFAULT_MIN_SPLIT_RATIO,
            max_split_ratio: DEFAULT_MAX_SPLIT_RATIO,
            min_preview_extent: 16.0,
            preview_inset: 2.0,
            center_preview_inset: 0.0,
            show_cross_backdrop: true,
            show_glyph_icons: true,
            show_outer_dock_markers: true,
            show_drop_border: true,
            show_split_divider_line: true,
            border_thickness: 2.0,
            button_border_thickness: 1.5,
            divider_thickness: 2.0,
            anchor_bias: Vec2::ZERO,
            clamp_cross_to_node: true,
            dpi_scale: 1.0,
        }
    }
}

impl DockCompassLayout {
    /// Returns the default layout configured with a custom DPI scale factor.
    #[inline]
    pub fn scaled(dpi_scale: f32) -> Self {
        let mut layout = Self::default();
        layout.dpi_scale = sanitize_positive(dpi_scale, 1.0);
        layout
    }

    /// Returns a compact preset suited to smaller inspector/tool panes.
    #[inline]
    pub fn compact() -> Self {
        Self {
            button_size: Vec2::splat(30.0),
            button_gap: 4.0,
            outer_button_size: Vec2::splat(32.0),
            outer_edge_margin: 8.0,
            min_node_size_for_cross: Vec2::new(104.0, 104.0),
            min_node_size_for_splits: Vec2::new(48.0, 48.0),
            button_icon_padding: 5.0,
            cross_backdrop_padding: 4.0,
            ..Self::default()
        }
    }

    /// Returns a copy with clamped inner and outer split ratios.
    #[inline]
    pub fn with_split_ratios(mut self, inner: f32, outer: f32) -> Self {
        self.split_ratio = self.clamp_split_ratio(inner);
        self.outer_split_ratio = self.clamp_split_ratio(outer);
        self
    }

    /// Returns a copy enabling or disabling edge-band fallback hit testing.
    #[inline]
    pub fn with_edge_fallback(mut self, enabled: bool) -> Self {
        self.edge_hover_fallback = enabled;
        self
    }

    /// Returns a sanitized copy with finite, non-negative dimensions and
    /// properly ordered split ratio bounds.
    pub fn sanitized(&self) -> Self {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let min_r = sanitize_unit(self.min_split_ratio, DEFAULT_MIN_SPLIT_RATIO).clamp(0.01, 0.49);
        let max_r = sanitize_unit(self.max_split_ratio, DEFAULT_MAX_SPLIT_RATIO).clamp(0.51, 0.99);
        let inner_r = sanitize_unit(self.split_ratio, DEFAULT_INNER_SPLIT_RATIO).clamp(min_r, max_r);
        let outer_r =
            sanitize_unit(self.outer_split_ratio, DEFAULT_OUTER_SPLIT_RATIO).clamp(min_r, max_r);

        Self {
            button_size: Vec2::new(
                sanitize_positive(self.button_size.x, DEFAULT_COMPASS_BUTTON_SIZE),
                sanitize_positive(self.button_size.y, DEFAULT_COMPASS_BUTTON_SIZE),
            ),
            button_gap: sanitize_non_negative(self.button_gap, DEFAULT_COMPASS_BUTTON_GAP),
            outer_button_size: Vec2::new(
                sanitize_positive(self.outer_button_size.x, DEFAULT_OUTER_BUTTON_SIZE),
                sanitize_positive(self.outer_button_size.y, DEFAULT_OUTER_BUTTON_SIZE),
            ),
            outer_edge_margin: sanitize_non_negative(
                self.outer_edge_margin,
                DEFAULT_OUTER_EDGE_MARGIN,
            ),
            min_node_size_for_cross: Vec2::new(
                sanitize_non_negative(self.min_node_size_for_cross.x, 140.0),
                sanitize_non_negative(self.min_node_size_for_cross.y, 140.0),
            ),
            min_node_size_for_splits: Vec2::new(
                sanitize_non_negative(self.min_node_size_for_splits.x, 64.0),
                sanitize_non_negative(self.min_node_size_for_splits.y, 64.0),
            ),
            min_compact_scale: sanitize_unit(self.min_compact_scale, DEFAULT_MIN_COMPACT_SCALE)
                .clamp(0.25, 1.0),
            button_rounding: sanitize_non_negative(self.button_rounding, 4.0),
            preview_rounding: sanitize_non_negative(self.preview_rounding, 2.0),
            cross_backdrop_rounding: sanitize_non_negative(self.cross_backdrop_rounding, 6.0),
            cross_backdrop_padding: sanitize_non_negative(self.cross_backdrop_padding, 6.0),
            button_icon_padding: sanitize_non_negative(self.button_icon_padding, 7.0),
            button_hit_pad: sanitize_non_negative(self.button_hit_pad, 2.0),
            edge_hover_fallback: self.edge_hover_fallback,
            edge_hover_fraction: sanitize_unit(self.edge_hover_fraction, 0.18).clamp(0.01, 0.45),
            edge_hover_min_px: sanitize_non_negative(self.edge_hover_min_px, 16.0),
            edge_hover_max_px: sanitize_non_negative(self.edge_hover_max_px, 64.0)
                .max(sanitize_non_negative(self.edge_hover_min_px, 16.0)),
            outer_edge_band_px: sanitize_non_negative(self.outer_edge_band_px, 48.0),
            split_ratio: inner_r,
            outer_split_ratio: outer_r,
            min_split_ratio: min_r,
            max_split_ratio: max_r,
            min_preview_extent: sanitize_non_negative(self.min_preview_extent, 16.0),
            preview_inset: sanitize_non_negative(self.preview_inset, 2.0),
            center_preview_inset: sanitize_non_negative(self.center_preview_inset, 0.0),
            show_cross_backdrop: self.show_cross_backdrop,
            show_glyph_icons: self.show_glyph_icons,
            show_outer_dock_markers: self.show_outer_dock_markers,
            show_drop_border: self.show_drop_border,
            show_split_divider_line: self.show_split_divider_line,
            border_thickness: sanitize_positive(self.border_thickness, 2.0),
            button_border_thickness: sanitize_positive(self.button_border_thickness, 1.5),
            divider_thickness: sanitize_positive(self.divider_thickness, 2.0),
            anchor_bias: Vec2::new(
                if self.anchor_bias.x.is_finite() {
                    self.anchor_bias.x.clamp(-0.5, 0.5)
                } else {
                    0.0
                },
                if self.anchor_bias.y.is_finite() {
                    self.anchor_bias.y.clamp(-0.5, 0.5)
                } else {
                    0.0
                },
            ),
            clamp_cross_to_node: self.clamp_cross_to_node,
            dpi_scale: dpi,
        }
    }

    /// Clamps a candidate split ratio to `[min_split_ratio, max_split_ratio]`.
    #[inline]
    pub fn clamp_split_ratio(&self, ratio: f32) -> f32 {
        let min_r = sanitize_unit(self.min_split_ratio, DEFAULT_MIN_SPLIT_RATIO).clamp(0.01, 0.49);
        let max_r = sanitize_unit(self.max_split_ratio, DEFAULT_MAX_SPLIT_RATIO).clamp(0.51, 0.99);
        if ratio.is_finite() {
            ratio.clamp(min_r, max_r)
        } else {
            0.5
        }
    }

    /// Computes the automatic compact scale factor for the inner cross inside `node_rect`.
    pub fn compute_inner_scale(&self, node_rect: Rect) -> f32 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let btn_w = sanitize_positive(self.button_size.x, DEFAULT_COMPASS_BUTTON_SIZE) * dpi;
        let btn_h = sanitize_positive(self.button_size.y, DEFAULT_COMPASS_BUTTON_SIZE) * dpi;
        let gap = sanitize_non_negative(self.button_gap, DEFAULT_COMPASS_BUTTON_GAP) * dpi;
        let pad = sanitize_non_negative(self.cross_backdrop_padding, 6.0) * dpi;

        // Full 3x3 cross span including backdrop padding.
        let need_w = (btn_w * 3.0 + gap * 2.0 + pad * 2.0).max(1.0);
        let need_h = (btn_h * 3.0 + gap * 2.0 + pad * 2.0).max(1.0);

        let w = node_rect.width().max(0.0);
        let h = node_rect.height().max(0.0);

        let sx = (w / need_w).min(1.0);
        let sy = (h / need_h).min(1.0);
        let min_s = sanitize_unit(self.min_compact_scale, DEFAULT_MIN_COMPACT_SCALE).clamp(0.25, 1.0);

        sx.min(sy).clamp(min_s, 1.0)
    }

    /// Computes the anchor center of the inner cross inside `node_rect`.
    #[inline]
    pub fn compute_cross_center(&self, node_rect: Rect) -> Vec2 {
        let bx = if self.anchor_bias.x.is_finite() {
            self.anchor_bias.x.clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let by = if self.anchor_bias.y.is_finite() {
            self.anchor_bias.y.clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let c = node_rect.center();
        Vec2::new(c.x + node_rect.width() * bx, c.y + node_rect.height() * by)
    }

    /// Computes the fallback edge-band thickness along one axis of `rect`.
    #[inline]
    pub fn compute_edge_band(&self, rect: Rect, horizontal_axis: bool) -> f32 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let extent = if horizontal_axis {
            rect.width()
        } else {
            rect.height()
        }
        .max(0.0);
        let frac = sanitize_unit(self.edge_hover_fraction, 0.18).clamp(0.01, 0.45);
        let min_px = sanitize_non_negative(self.edge_hover_min_px, 16.0) * dpi;
        let max_px = sanitize_non_negative(self.edge_hover_max_px, 64.0).max(min_px / dpi) * dpi;
        let raw = (extent * frac).clamp(min_px, max_px);
        raw.min(extent * 0.45)
    }

    /// Returns the effective DPI-scaled button size for the inner cross.
    #[inline]
    pub fn effective_button_size(&self, node_rect: Rect) -> Vec2 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let scale = self.compute_inner_scale(node_rect);
        Vec2::new(
            sanitize_positive(self.button_size.x, DEFAULT_COMPASS_BUTTON_SIZE) * dpi * scale,
            sanitize_positive(self.button_size.y, DEFAULT_COMPASS_BUTTON_SIZE) * dpi * scale,
        )
    }

    /// Returns the effective DPI-scaled gap for the inner cross.
    #[inline]
    pub fn effective_gap(&self, node_rect: Rect) -> f32 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let scale = self.compute_inner_scale(node_rect);
        sanitize_non_negative(self.button_gap, DEFAULT_COMPASS_BUTTON_GAP) * dpi * scale
    }

    /// Returns the effective DPI-scaled outer edge button size.
    #[inline]
    pub fn effective_outer_button_size(&self, host_rect: Rect) -> Vec2 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let base_w = sanitize_positive(self.outer_button_size.x, DEFAULT_OUTER_BUTTON_SIZE) * dpi;
        let base_h = sanitize_positive(self.outer_button_size.y, DEFAULT_OUTER_BUTTON_SIZE) * dpi;
        let max_w = (host_rect.width() * 0.25).max(16.0);
        let max_h = (host_rect.height() * 0.25).max(16.0);
        Vec2::new(base_w.min(max_w), base_h.min(max_h))
    }

    /// Returns the effective DPI-scaled outer edge margin.
    #[inline]
    pub fn effective_outer_margin(&self, host_rect: Rect) -> f32 {
        let dpi = sanitize_positive(self.dpi_scale, 1.0);
        let raw = sanitize_non_negative(self.outer_edge_margin, DEFAULT_OUTER_EDGE_MARGIN) * dpi;
        let limit = (host_rect.width().min(host_rect.height()) * 0.08).max(0.0);
        raw.min(limit)
    }
}

// ---------------------------------------------------------------------------
// DockPreviewTheme
// ---------------------------------------------------------------------------

/// Visual palette for the docking compass and preview overlay.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DockPreviewTheme {
    /// Translucent fill color for the destination preview rectangle.
    pub preview_fill: Color,
    /// Crisp border color around the destination preview rectangle.
    pub preview_border: Color,
    /// Split seam divider line rendered between target and remainder regions.
    pub split_divider: Color,
    /// Backdrop plate drawn behind the 5-button inner cross.
    pub cross_backdrop: Color,
    /// Border drawn around the inner cross backdrop plate.
    pub cross_backdrop_border: Color,
    /// Drop shadow color beneath compass buttons and cross backdrop.
    pub shadow: Color,
    /// Normal background fill for an idle enabled compass button.
    pub button_bg: Color,
    /// Background fill for a hovered compass button.
    pub button_bg_hovered: Color,
    /// Background fill for the active/selected compass button.
    pub button_bg_active: Color,
    /// Background fill for a disabled compass button (when shown).
    pub button_bg_disabled: Color,
    /// Border color for an idle enabled compass button.
    pub button_border: Color,
    /// Border color for a hovered/active compass button.
    pub button_border_hovered: Color,
    /// Miniature icon base frame color inside a button.
    pub icon_frame: Color,
    /// Miniature icon filled drop-region color inside an idle button.
    pub icon_fill: Color,
    /// Miniature icon filled drop-region color inside a hovered/active button.
    pub icon_fill_hovered: Color,
    /// Outer viewport dock button accent strip color.
    pub outer_accent: Color,
    /// Outer viewport edge rail highlight drawn while hovering an outer zone.
    pub outer_rail: Color,
}

impl Default for DockPreviewTheme {
    #[inline]
    fn default() -> Self {
        Self::dark()
    }
}

impl DockPreviewTheme {
    /// Default Dear ImGui dark theme docking colors (`ImGui::StyleColorsDark`).
    #[inline]
    pub const fn dark() -> Self {
        Self {
            preview_fill: Color::from_rgba(66, 150, 250, 110),
            preview_border: Color::from_rgba(92, 174, 255, 235),
            split_divider: Color::from_rgba(140, 204, 255, 240),
            cross_backdrop: Color::from_rgba(20, 22, 26, 205),
            cross_backdrop_border: Color::from_rgba(74, 86, 104, 190),
            shadow: Color::from_rgba(0, 0, 0, 110),
            button_bg: Color::from_rgba(38, 44, 54, 235),
            button_bg_hovered: Color::from_rgba(66, 150, 250, 235),
            button_bg_active: Color::from_rgba(88, 170, 255, 250),
            button_bg_disabled: Color::from_rgba(30, 32, 36, 140),
            button_border: Color::from_rgba(110, 128, 150, 210),
            button_border_hovered: Color::from_rgba(215, 236, 255, 255),
            icon_frame: Color::from_rgba(170, 186, 206, 200),
            icon_fill: Color::from_rgba(110, 178, 255, 220),
            icon_fill_hovered: Color::from_rgba(245, 250, 255, 255),
            outer_accent: Color::from_rgba(102, 184, 255, 255),
            outer_rail: Color::from_rgba(66, 150, 250, 90),
        }
    }

    /// Dear ImGui light theme docking colors (`ImGui::StyleColorsLight`).
    #[inline]
    pub const fn light() -> Self {
        Self {
            preview_fill: Color::from_rgba(66, 150, 250, 88),
            preview_border: Color::from_rgba(36, 116, 220, 235),
            split_divider: Color::from_rgba(28, 98, 198, 240),
            cross_backdrop: Color::from_rgba(244, 246, 250, 225),
            cross_backdrop_border: Color::from_rgba(165, 178, 196, 220),
            shadow: Color::from_rgba(0, 0, 0, 60),
            button_bg: Color::from_rgba(232, 236, 244, 245),
            button_bg_hovered: Color::from_rgba(66, 150, 250, 235),
            button_bg_active: Color::from_rgba(38, 126, 238, 250),
            button_bg_disabled: Color::from_rgba(220, 222, 228, 150),
            button_border: Color::from_rgba(128, 144, 166, 220),
            button_border_hovered: Color::from_rgba(18, 78, 160, 255),
            icon_frame: Color::from_rgba(72, 86, 108, 210),
            icon_fill: Color::from_rgba(46, 130, 235, 230),
            icon_fill_hovered: Color::from_rgba(255, 255, 255, 255),
            outer_accent: Color::from_rgba(32, 114, 224, 255),
            outer_rail: Color::from_rgba(66, 150, 250, 75),
        }
    }

    /// Dear ImGui classic indigo-violet theme (`ImGui::StyleColorsClassic`).
    #[inline]
    pub const fn classic() -> Self {
        Self {
            preview_fill: Color::from_rgba(102, 102, 230, 115),
            preview_border: Color::from_rgba(148, 148, 255, 235),
            split_divider: Color::from_rgba(190, 190, 255, 240),
            cross_backdrop: Color::from_rgba(18, 18, 30, 215),
            cross_backdrop_border: Color::from_rgba(108, 108, 164, 200),
            shadow: Color::from_rgba(0, 0, 0, 120),
            button_bg: Color::from_rgba(44, 44, 72, 240),
            button_bg_hovered: Color::from_rgba(112, 112, 232, 240),
            button_bg_active: Color::from_rgba(136, 136, 255, 255),
            button_bg_disabled: Color::from_rgba(32, 32, 46, 140),
            button_border: Color::from_rgba(136, 136, 192, 210),
            button_border_hovered: Color::from_rgba(230, 230, 255, 255),
            icon_frame: Color::from_rgba(188, 188, 224, 205),
            icon_fill: Color::from_rgba(140, 140, 255, 225),
            icon_fill_hovered: Color::from_rgba(255, 255, 255, 255),
            outer_accent: Color::from_rgba(156, 156, 255, 255),
            outer_rail: Color::from_rgba(112, 112, 232, 95),
        }
    }

    /// High-contrast accessibility preset.
    #[inline]
    pub const fn high_contrast() -> Self {
        Self {
            preview_fill: Color::from_rgba(255, 210, 0, 110),
            preview_border: Color::from_rgba(255, 230, 64, 255),
            split_divider: Color::from_rgba(255, 255, 255, 255),
            cross_backdrop: Color::from_rgba(0, 0, 0, 240),
            cross_backdrop_border: Color::from_rgba(255, 255, 255, 255),
            shadow: Color::from_rgba(0, 0, 0, 180),
            button_bg: Color::from_rgba(16, 16, 16, 255),
            button_bg_hovered: Color::from_rgba(255, 210, 0, 255),
            button_bg_active: Color::from_rgba(255, 240, 120, 255),
            button_bg_disabled: Color::from_rgba(48, 48, 48, 180),
            button_border: Color::from_rgba(255, 255, 255, 255),
            button_border_hovered: Color::from_rgba(0, 0, 0, 255),
            icon_frame: Color::from_rgba(255, 255, 255, 255),
            icon_fill: Color::from_rgba(255, 210, 0, 255),
            icon_fill_hovered: Color::from_rgba(0, 0, 0, 255),
            outer_accent: Color::from_rgba(255, 210, 0, 255),
            outer_rail: Color::from_rgba(255, 210, 0, 120),
        }
    }

    /// Returns a copy with the primary preview/highlight accent retinted to `accent`.
    #[inline]
    pub const fn with_accent(mut self, accent: Color) -> Self {
        let r = im_col32_r(accent.0);
        let g = im_col32_g(accent.0);
        let b = im_col32_b(accent.0);
        self.preview_fill = Color::from_rgba(r, g, b, im_col32_a(self.preview_fill.0));
        self.preview_border = Color::from_rgba(r, g, b, im_col32_a(self.preview_border.0));
        self.button_bg_hovered = Color::from_rgba(r, g, b, im_col32_a(self.button_bg_hovered.0));
        self.icon_fill = Color::from_rgba(r, g, b, im_col32_a(self.icon_fill.0));
        self.outer_accent = Color::from_rgba(r, g, b, im_col32_a(self.outer_accent.0));
        self.outer_rail = Color::from_rgba(r, g, b, im_col32_a(self.outer_rail.0));
        self
    }
}

// ---------------------------------------------------------------------------
// DockPreviewAnimator
// ---------------------------------------------------------------------------

/// Frame-rate-independent animator for the docking preview rectangle, global
/// overlay fade, and per-button hover transitions.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockPreviewAnimator {
    current_rect: Rect,
    target_rect: Rect,
    start_rect: Rect,
    current_zone: DockDropZone,
    previous_zone: DockDropZone,
    current_alpha: f32,
    target_alpha: f32,
    compass_alpha: f32,
    target_compass_alpha: f32,
    zone_alphas: [f32; DOCK_DROP_ZONE_COUNT],
    /// Exponential smoothing speed for preview rect morphing (`1/s`).
    pub rect_lerp_speed: f32,
    /// Exponential fade-in speed for the preview overlay (`1/s`).
    pub alpha_fade_in_speed: f32,
    /// Exponential fade-out speed for the preview overlay (`1/s`).
    pub alpha_fade_out_speed: f32,
    /// Exponential smoothing speed for compass fade in/out (`1/s`).
    pub compass_fade_speed: f32,
    /// Exponential smoothing speed for individual button hover tints (`1/s`).
    pub button_fade_speed: f32,
    /// Continuous pulse oscillation speed in radians/second.
    pub pulse_speed: f32,
    /// Relative alpha modulation amplitude (`0.0..=0.5`).
    pub pulse_amplitude: f32,
    /// Position tolerance below which the preview rect snaps to target (px).
    pub snap_epsilon_px: f32,
    /// Opacity tolerance below which alphas snap to target.
    pub snap_epsilon_alpha: f32,
    /// When `true`, all transitions snap immediately without motion.
    pub reduced_motion: bool,
    pulse_phase: f32,
    elapsed_zone_time: f32,
    active: bool,
    initialized: bool,
    frame_count: u64,
    transition_count: u64,
}

impl Default for DockPreviewAnimator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DockPreviewAnimator {
    /// Creates a new idle animator with responsive Dear ImGui-style defaults.
    #[inline]
    pub const fn new() -> Self {
        Self {
            current_rect: Rect::ZERO,
            target_rect: Rect::ZERO,
            start_rect: Rect::ZERO,
            current_zone: DockDropZone::None,
            previous_zone: DockDropZone::None,
            current_alpha: 0.0,
            target_alpha: 0.0,
            compass_alpha: 0.0,
            target_compass_alpha: 0.0,
            zone_alphas: [0.0; DOCK_DROP_ZONE_COUNT],
            rect_lerp_speed: 18.0,
            alpha_fade_in_speed: 16.0,
            alpha_fade_out_speed: 14.0,
            compass_fade_speed: 14.0,
            button_fade_speed: 20.0,
            pulse_speed: 4.0,
            pulse_amplitude: 0.08,
            snap_epsilon_px: 0.25,
            snap_epsilon_alpha: 0.002,
            reduced_motion: false,
            pulse_phase: 0.0,
            elapsed_zone_time: 0.0,
            active: false,
            initialized: false,
            frame_count: 0,
            transition_count: 0,
        }
    }

    /// Builder helper to toggle reduced-motion snapping.
    #[inline]
    pub const fn with_reduced_motion(mut self, reduced_motion: bool) -> Self {
        self.reduced_motion = reduced_motion;
        self
    }

    /// Builder helper to configure smoothing speeds.
    #[inline]
    pub fn with_speeds(
        mut self,
        rect_lerp_speed: f32,
        alpha_fade_in_speed: f32,
        alpha_fade_out_speed: f32,
        button_fade_speed: f32,
    ) -> Self {
        self.rect_lerp_speed = sanitize_positive(rect_lerp_speed, 18.0);
        self.alpha_fade_in_speed = sanitize_positive(alpha_fade_in_speed, 16.0);
        self.alpha_fade_out_speed = sanitize_positive(alpha_fade_out_speed, 14.0);
        self.button_fade_speed = sanitize_positive(button_fade_speed, 20.0);
        self
    }

    /// Resets all animation state back to fully hidden and uninitialized.
    pub fn reset(&mut self) {
        self.current_rect = Rect::ZERO;
        self.target_rect = Rect::ZERO;
        self.start_rect = Rect::ZERO;
        self.current_zone = DockDropZone::None;
        self.previous_zone = DockDropZone::None;
        self.current_alpha = 0.0;
        self.target_alpha = 0.0;
        self.compass_alpha = 0.0;
        self.target_compass_alpha = 0.0;
        self.zone_alphas = [0.0; DOCK_DROP_ZONE_COUNT];
        self.pulse_phase = 0.0;
        self.elapsed_zone_time = 0.0;
        self.active = false;
        self.initialized = false;
    }

    /// Marks the beginning of a window drag gesture, optionally seeding the rect.
    pub fn begin_drag(&mut self, seed_rect: Option<Rect>) {
        self.active = true;
        self.target_compass_alpha = 1.0;
        if let Some(r) = seed_rect {
            if let Some(clean) = sanitize_rect(r) {
                self.current_rect = clean;
                self.target_rect = clean;
                self.start_rect = clean;
                self.initialized = true;
            }
        }
    }

    /// Marks the end of a window drag gesture, fading out preview and compass.
    pub fn end_drag(&mut self) {
        self.active = false;
        self.target_alpha = 0.0;
        self.target_compass_alpha = 0.0;
        if self.current_zone != DockDropZone::None {
            self.previous_zone = self.current_zone;
            self.current_zone = DockDropZone::None;
            self.elapsed_zone_time = 0.0;
            self.transition_count = self.transition_count.saturating_add(1);
        }
    }

    /// Sets the target drop zone, preview rectangle, and compass visibility.
    pub fn set_target(
        &mut self,
        zone: DockDropZone,
        preview_rect: Option<Rect>,
        compass_visible: bool,
    ) {
        self.target_compass_alpha = if compass_visible { 1.0 } else { 0.0 };
        self.active = compass_visible || zone.is_some();

        let valid_preview = preview_rect.and_then(sanitize_rect);
        let zone_changed = zone != self.current_zone;

        if zone_changed {
            self.previous_zone = self.current_zone;
            self.current_zone = zone;
            self.elapsed_zone_time = 0.0;
            self.transition_count = self.transition_count.saturating_add(1);
        }

        if let Some(target) = valid_preview {
            if zone.is_some() {
                if !self.initialized || (self.current_alpha <= self.snap_epsilon_alpha) {
                    // First appearance or re-appearing after full fade out: pop in place.
                    self.current_rect = target;
                    self.start_rect = target;
                    self.initialized = true;
                } else if zone_changed || self.target_rect != target {
                    self.start_rect = self.current_rect;
                }
                self.target_rect = target;
                self.target_alpha = 1.0;
            } else {
                self.target_alpha = 0.0;
            }
        } else {
            self.target_alpha = 0.0;
        }
    }

    /// Advances all smoothed values by `dt` seconds.
    ///
    /// Negative, zero, or non-finite `dt` values safely act as a no-op (after
    /// checking reduced motion). Values larger than [`MAX_ANIMATOR_DT`] are
    /// clamped to prevent huge jumps after stalls or tab switches.
    pub fn update(&mut self, dt: f32) {
        self.frame_count = self.frame_count.saturating_add(1);

        if self.reduced_motion {
            self.snap_to_target();
            return;
        }

        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(MAX_ANIMATOR_DT)
        } else {
            return;
        };

        self.elapsed_zone_time += safe_dt;
        if self.current_alpha > self.snap_epsilon_alpha || self.target_alpha > 0.0 {
            let speed = sanitize_non_negative(self.pulse_speed, 4.0);
            self.pulse_phase = (self.pulse_phase + safe_dt * speed) % core::f32::consts::TAU;
        }

        let alpha_speed = if self.target_alpha >= self.current_alpha {
            sanitize_positive(self.alpha_fade_in_speed, 16.0)
        } else {
            sanitize_positive(self.alpha_fade_out_speed, 14.0)
        };
        let t_alpha = exp_smooth_factor(alpha_speed, safe_dt);
        self.current_alpha = lerp_f32(self.current_alpha, self.target_alpha, t_alpha).clamp(0.0, 1.0);
        if (self.current_alpha - self.target_alpha).abs() <= self.snap_epsilon_alpha {
            self.current_alpha = self.target_alpha;
        }

        let t_compass =
            exp_smooth_factor(sanitize_positive(self.compass_fade_speed, 14.0), safe_dt);
        self.compass_alpha =
            lerp_f32(self.compass_alpha, self.target_compass_alpha, t_compass).clamp(0.0, 1.0);
        if (self.compass_alpha - self.target_compass_alpha).abs() <= self.snap_epsilon_alpha {
            self.compass_alpha = self.target_compass_alpha;
        }

        if self.initialized {
            let t_rect = exp_smooth_factor(sanitize_positive(self.rect_lerp_speed, 18.0), safe_dt);
            let morphed = lerp_rect(self.current_rect, self.target_rect, t_rect);
            if rect_max_delta(morphed, self.target_rect) <= self.snap_epsilon_px {
                self.current_rect = self.target_rect;
            } else {
                self.current_rect = morphed;
            }
        }

        let t_btn = exp_smooth_factor(sanitize_positive(self.button_fade_speed, 20.0), safe_dt);
        let active_idx = self.current_zone.index();
        for (idx, a) in self.zone_alphas.iter_mut().enumerate() {
            let goal = if idx != 0 && idx == active_idx && self.target_compass_alpha > 0.0 {
                1.0
            } else {
                0.0
            };
            *a = lerp_f32(*a, goal, t_btn).clamp(0.0, 1.0);
            if (*a - goal).abs() <= self.snap_epsilon_alpha {
                *a = goal;
            }
        }
    }

    /// Convenience method calling [`Self::set_target`] followed by [`Self::update`].
    #[inline]
    pub fn step(
        &mut self,
        dt: f32,
        zone: DockDropZone,
        preview_rect: Option<Rect>,
        compass_visible: bool,
    ) {
        self.set_target(zone, preview_rect, compass_visible);
        self.update(dt);
    }

    /// Immediately snaps all animated values to their current targets.
    pub fn snap_to_target(&mut self) {
        if self.initialized {
            self.current_rect = self.target_rect;
        }
        self.current_alpha = self.target_alpha.clamp(0.0, 1.0);
        self.compass_alpha = self.target_compass_alpha.clamp(0.0, 1.0);
        let active_idx = self.current_zone.index();
        for (idx, a) in self.zone_alphas.iter_mut().enumerate() {
            *a = if idx != 0 && idx == active_idx && self.target_compass_alpha > 0.0 {
                1.0
            } else {
                0.0
            };
        }
    }

    /// Returns the currently displayed interpolated preview rectangle.
    #[inline]
    pub const fn preview_rect(&self) -> Rect {
        self.current_rect
    }

    /// Returns the uninterpolated destination preview rectangle.
    #[inline]
    pub const fn target_rect(&self) -> Rect {
        self.target_rect
    }

    /// Returns the starting rect of the most recent morph transition.
    #[inline]
    pub const fn start_rect(&self) -> Rect {
        self.start_rect
    }

    /// Returns the current base opacity of the preview rectangle (`0.0..=1.0`).
    #[inline]
    pub const fn preview_alpha(&self) -> f32 {
        self.current_alpha
    }

    /// Returns the current opacity of the compass button overlay (`0.0..=1.0`).
    #[inline]
    pub const fn compass_alpha(&self) -> f32 {
        self.compass_alpha
    }

    /// Returns the hover transition weight (`0.0..=1.0`) for `zone`.
    #[inline]
    pub const fn zone_alpha(&self, zone: DockDropZone) -> f32 {
        self.zone_alphas[zone.index()]
    }

    /// Returns the current target zone.
    #[inline]
    pub const fn current_zone(&self) -> DockDropZone {
        self.current_zone
    }

    /// Returns the previous zone before the latest transition.
    #[inline]
    pub const fn previous_zone(&self) -> DockDropZone {
        self.previous_zone
    }

    /// Returns `(previous_zone, current_zone)`.
    #[inline]
    pub const fn last_transition(&self) -> (DockDropZone, DockDropZone) {
        (self.previous_zone, self.current_zone)
    }

    /// Returns the elapsed seconds since entering the current zone.
    #[inline]
    pub const fn elapsed_zone_time(&self) -> f32 {
        self.elapsed_zone_time
    }

    /// Returns the total number of [`Self::update`] invocations.
    #[inline]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Returns the total number of zone transitions recorded.
    #[inline]
    pub const fn transition_count(&self) -> u64 {
        self.transition_count
    }

    /// Returns `true` if a drag overlay is logically active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Returns `true` when either the preview or compass still has visible alpha.
    #[inline]
    pub fn is_visible(&self) -> bool {
        self.current_alpha > self.snap_epsilon_alpha || self.compass_alpha > self.snap_epsilon_alpha
    }

    /// Returns `true` when the preview rect, alphas, and button highlights have
    /// all reached their targets.
    pub fn is_settled(&self) -> bool {
        let rect_ok = !self.initialized
            || rect_max_delta(self.current_rect, self.target_rect) <= self.snap_epsilon_px;
        let preview_ok = (self.current_alpha - self.target_alpha).abs() <= self.snap_epsilon_alpha;
        let compass_ok =
            (self.compass_alpha - self.target_compass_alpha).abs() <= self.snap_epsilon_alpha;
        let active_idx = self.current_zone.index();
        let btns_ok = self.zone_alphas.iter().enumerate().all(|(idx, &a)| {
            let goal = if idx != 0 && idx == active_idx && self.target_compass_alpha > 0.0 {
                1.0
            } else {
                0.0
            };
            (a - goal).abs() <= self.snap_epsilon_alpha
        });
        rect_ok && preview_ok && compass_ok && btns_ok
    }

    /// Returns `true` when any animated value is still converging.
    #[inline]
    pub fn is_animating(&self) -> bool {
        !self.is_settled()
    }

    /// Returns the pulse multiplier (`1.0 - amp ..= 1.0 + amp`).
    #[inline]
    pub fn pulse_factor(&self) -> f32 {
        if self.reduced_motion {
            return 1.0;
        }
        let amp = sanitize_non_negative(self.pulse_amplitude, 0.0).min(0.5);
        1.0 + self.pulse_phase.sin() * amp
    }

    /// Returns `preview_alpha * pulse_factor()` clamped to `0.0..=1.0`.
    #[inline]
    pub fn effective_preview_alpha(&self) -> f32 {
        (self.current_alpha * self.pulse_factor()).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// DockSplitPreview
// ---------------------------------------------------------------------------

/// Detailed split/merge preview geometry suitable for both rendering and commit.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DockSplitPreview {
    /// Drop zone that produced this preview.
    pub zone: DockDropZone,
    /// Destination rectangle occupied by the dropped window.
    pub target_rect: Rect,
    /// Remainder rectangle occupied by the existing node (equal to `Rect::ZERO` for `Center`).
    pub remaining_rect: Rect,
    /// Starting endpoint of the split divider seam (equal to `Vec2::ZERO` for `Center`).
    pub divider_start: Vec2,
    /// Ending endpoint of the split divider seam (equal to `Vec2::ZERO` for `Center`).
    pub divider_end: Vec2,
    /// Effective split ratio applied (`1.0` for `Center`).
    pub ratio_used: f32,
    /// `true` when split was computed against the outer host rect.
    pub is_outer: bool,
}

impl DockSplitPreview {
    /// Returns `true` if this preview represents a split (has a visible seam).
    #[inline]
    pub const fn has_divider(&self) -> bool {
        self.zone.is_split()
    }
}

// ---------------------------------------------------------------------------
// Core geometry functions
// ---------------------------------------------------------------------------

/// Computes all 5 inner cross buttons and 4 outer edge dock buttons.
///
/// Mirrors Dear ImGui's docking compass layout:
/// - Inner cross: `Center` at the node anchor, `Left`/`Right`/`Top`/`Bottom`
///   positioned at `button_size + button_gap` offsets around `Center`.
/// - Outer buttons: anchored along `host_rect`'s 4 edges inset by
///   `outer_edge_margin` and centered along the perpendicular axis.
/// - Compact adaptation: when `node_rect` is smaller than the full 3x3 cross,
///   inner buttons shrink smoothly down to `layout.min_compact_scale`.
/// - Zero heap allocations.
pub fn compute_compass_buttons(
    node_rect: Rect,
    host_rect: Option<Rect>,
    layout: &DockCompassLayout,
    caps: &DockNodeDropCaps,
) -> DockCompassButtons {
    let mut out = DockCompassButtons::default();
    let cfg = layout.sanitized();

    let Some(clean_node) = sanitize_rect(node_rect) else {
        return out;
    };

    out.node_rect = clean_node;
    let effective_host = host_rect.and_then(sanitize_rect);
    out.host_rect = effective_host.unwrap_or(clean_node);

    let dpi = cfg.dpi_scale;
    let mask = caps.effective_mask();

    let inner_scale = cfg.compute_inner_scale(clean_node);
    let btn_size = Vec2::new(
        cfg.button_size.x * dpi * inner_scale,
        cfg.button_size.y * dpi * inner_scale,
    );
    let gap = cfg.button_gap * dpi * inner_scale;
    let icon_pad = (cfg.button_icon_padding * dpi * inner_scale)
        .min((btn_size.x.min(btn_size.y) * 0.35).max(1.0));

    let min_cross_w = cfg.min_node_size_for_cross.x * dpi;
    let min_cross_h = cfg.min_node_size_for_cross.y * dpi;
    out.is_compact = clean_node.width() < min_cross_w || clean_node.height() < min_cross_h;
    out.inner_scale = inner_scale;

    let step_x = btn_size.x + gap;
    let step_y = btn_size.y + gap;
    let half_w = btn_size.x * 0.5;
    let half_h = btn_size.y * 0.5;

    let mut anchor = cfg.compute_cross_center(clean_node);
    if cfg.clamp_cross_to_node {
        let span_half_x = step_x + half_w;
        let span_half_y = step_y + half_h;
        if clean_node.width() >= span_half_x * 2.0 {
            anchor.x = anchor
                .x
                .clamp(clean_node.min.x + span_half_x, clean_node.max.x - span_half_x);
        } else {
            anchor.x = clean_node.center().x;
        }
        if clean_node.height() >= span_half_y * 2.0 {
            anchor.y = anchor
                .y
                .clamp(clean_node.min.y + span_half_y, clean_node.max.y - span_half_y);
        } else {
            anchor.y = clean_node.center().y;
        }
    }
    out.anchor_center = anchor;

    let splits_fit = clean_node.width() >= cfg.min_node_size_for_splits.x * dpi
        && clean_node.height() >= cfg.min_node_size_for_splits.y * dpi;

    let offsets: [(DockDropZone, Vec2, bool); INNER_COMPASS_BUTTON_COUNT] = [
        (DockDropZone::Center, Vec2::ZERO, mask.contains_zone(DockDropZone::Center)),
        (
            DockDropZone::Left,
            Vec2::new(-step_x, 0.0),
            splits_fit && mask.contains_zone(DockDropZone::Left),
        ),
        (
            DockDropZone::Right,
            Vec2::new(step_x, 0.0),
            splits_fit && mask.contains_zone(DockDropZone::Right),
        ),
        (
            DockDropZone::Top,
            Vec2::new(0.0, -step_y),
            splits_fit && mask.contains_zone(DockDropZone::Top),
        ),
        (
            DockDropZone::Bottom,
            Vec2::new(0.0, step_y),
            splits_fit && mask.contains_zone(DockDropZone::Bottom),
        ),
    ];

    let mut bounds_init = false;
    let mut cross_bounds = Rect::ZERO;
    let mut enabled_mask = DockDropMask::NONE;

    for (i, (zone, offset, enabled)) in offsets.into_iter().enumerate() {
        let c = anchor + offset;
        let rect = Rect::from_coords(c.x - half_w, c.y - half_h, c.x + half_w, c.y + half_h);
        out.inner[i] = DockCompassButton::new(zone, rect, icon_pad, enabled);
        if enabled {
            enabled_mask |= zone.mask();
            if !bounds_init {
                cross_bounds = rect;
                bounds_init = true;
            } else {
                cross_bounds.add_rect(rect);
            }
        }
    }

    if !bounds_init {
        cross_bounds = Rect::from_coords(
            anchor.x - half_w,
            anchor.y - half_h,
            anchor.x + half_w,
            anchor.y + half_h,
        );
    }
    out.cross_bounds = cross_bounds;

    if let Some(host) = effective_host {
        if caps.has_outer_host && caps.allow_outer {
            let ob_size = cfg.effective_outer_button_size(host);
            let margin = cfg.effective_outer_margin(host);
            let o_pad = (cfg.button_icon_padding * dpi)
                .min((ob_size.x.min(ob_size.y) * 0.35).max(1.0));
            let host_center = host.center();

            let outer_specs: [(DockDropZone, Rect, bool); OUTER_COMPASS_BUTTON_COUNT] = [
                (
                    DockDropZone::OuterLeft,
                    Rect::from_pos_size(
                        Vec2::new(host.min.x + margin, host_center.y - ob_size.y * 0.5),
                        ob_size,
                    ),
                    mask.contains_zone(DockDropZone::OuterLeft),
                ),
                (
                    DockDropZone::OuterRight,
                    Rect::from_pos_size(
                        Vec2::new(host.max.x - margin - ob_size.x, host_center.y - ob_size.y * 0.5),
                        ob_size,
                    ),
                    mask.contains_zone(DockDropZone::OuterRight),
                ),
                (
                    DockDropZone::OuterTop,
                    Rect::from_pos_size(
                        Vec2::new(host_center.x - ob_size.x * 0.5, host.min.y + margin),
                        ob_size,
                    ),
                    mask.contains_zone(DockDropZone::OuterTop),
                ),
                (
                    DockDropZone::OuterBottom,
                    Rect::from_pos_size(
                        Vec2::new(host_center.x - ob_size.x * 0.5, host.max.y - margin - ob_size.y),
                        ob_size,
                    ),
                    mask.contains_zone(DockDropZone::OuterBottom),
                ),
            ];

            let mut any_outer = false;
            for (i, (zone, rect, enabled)) in outer_specs.into_iter().enumerate() {
                out.outer[i] = DockCompassButton::new(zone, rect, o_pad, enabled);
                if enabled {
                    any_outer = true;
                    enabled_mask |= zone.mask();
                }
            }
            out.outer_present = any_outer;
        }
    }

    out.enabled_mask = enabled_mask;
    out
}

/// Hit tests `mouse_pos` against the docking compass buttons (and optional
/// edge-band fallback regions).
///
/// Priority order (matching Dear ImGui docking UX):
/// 1. Enabled outer edge compass buttons (if present).
/// 2. Enabled inner compass buttons (`Center` first, then `Left`, `Right`, `Top`, `Bottom`).
/// 3. If `layout.edge_hover_fallback` is enabled:
///    - Outer edge strips on `buttons.host_rect` (if corresponding outer zone enabled).
///    - Inner edge strips on `buttons.node_rect` (nearest normalized edge wins).
///    - Center interior of `buttons.node_rect` (if `Center` is enabled).
/// 4. Returns [`DockDropZone::None`] otherwise (including for NaN/Inf coords).
pub fn hit_test_dock_drop_zone(
    mouse_pos: Vec2,
    buttons: &DockCompassButtons,
    layout: &DockCompassLayout,
) -> DockDropZone {
    if !is_valid_finite_pos(mouse_pos) {
        return DockDropZone::None;
    }

    let cfg = layout.sanitized();
    let direct = hit_test_dock_drop_zone_buttons_only(mouse_pos, buttons, cfg.button_hit_pad * cfg.dpi_scale);
    if direct.is_some() {
        return direct;
    }

    if !cfg.edge_hover_fallback {
        return DockDropZone::None;
    }

    // Fallback 1: outer host edge bands.
    if buttons.outer_present && buttons.host_rect.contains(mouse_pos) {
        let band = (cfg.outer_edge_band_px * cfg.dpi_scale)
            .min(buttons.host_rect.width().min(buttons.host_rect.height()) * 0.25);
        if band > 0.0 {
            let dl = mouse_pos.x - buttons.host_rect.min.x;
            let dr = buttons.host_rect.max.x - mouse_pos.x;
            let dt = mouse_pos.y - buttons.host_rect.min.y;
            let db = buttons.host_rect.max.y - mouse_pos.y;

            let mut best_zone = DockDropZone::None;
            let mut best_dist = band;

            let candidates = [
                (DockDropZone::OuterLeft, dl),
                (DockDropZone::OuterRight, dr),
                (DockDropZone::OuterTop, dt),
                (DockDropZone::OuterBottom, db),
            ];
            for (zone, dist) in candidates {
                if dist < best_dist && buttons.enabled_mask.contains_zone(zone) {
                    best_dist = dist;
                    best_zone = zone;
                }
            }
            if best_zone.is_some() {
                return best_zone;
            }
        }
    }

    // Fallback 2: inner node edge bands, then interior center.
    if buttons.node_rect.contains(mouse_pos) {
        let bx = cfg.compute_edge_band(buttons.node_rect, true);
        let by = cfg.compute_edge_band(buttons.node_rect, false);

        let dl = mouse_pos.x - buttons.node_rect.min.x;
        let dr = buttons.node_rect.max.x - mouse_pos.x;
        let dt = mouse_pos.y - buttons.node_rect.min.y;
        let db = buttons.node_rect.max.y - mouse_pos.y;

        let mut best_zone = DockDropZone::None;
        let mut best_norm = 1.0_f32;

        if bx > 0.0 {
            if dl < bx && buttons.enabled_mask.contains_zone(DockDropZone::Left) {
                let n = dl / bx;
                if n < best_norm {
                    best_norm = n;
                    best_zone = DockDropZone::Left;
                }
            }
            if dr < bx && buttons.enabled_mask.contains_zone(DockDropZone::Right) {
                let n = dr / bx;
                if n < best_norm {
                    best_norm = n;
                    best_zone = DockDropZone::Right;
                }
            }
        }
        if by > 0.0 {
            if dt < by && buttons.enabled_mask.contains_zone(DockDropZone::Top) {
                let n = dt / by;
                if n < best_norm {
                    best_norm = n;
                    best_zone = DockDropZone::Top;
                }
            }
            if db < by && buttons.enabled_mask.contains_zone(DockDropZone::Bottom) {
                let n = db / by;
                if n < best_norm {
                    best_norm = n;
                    best_zone = DockDropZone::Bottom;
                }
            }
        }

        if best_zone.is_some() {
            return best_zone;
        }
        if buttons.enabled_mask.contains_zone(DockDropZone::Center) {
            return DockDropZone::Center;
        }
    }

    DockDropZone::None
}

/// Strictly tests `mouse_pos` against enabled outer and inner button rectangles.
///
/// When multiple padded button rects overlap, the closest button center wins
/// (preserving outer > inner priority on exact ties).
pub fn hit_test_dock_drop_zone_buttons_only(
    mouse_pos: Vec2,
    buttons: &DockCompassButtons,
    hit_pad_px: f32,
) -> DockDropZone {
    if !is_valid_finite_pos(mouse_pos) {
        return DockDropZone::None;
    }
    let pad = sanitize_non_negative(hit_pad_px, 0.0);

    // Outer buttons take strict priority over inner buttons.
    if buttons.outer_present {
        let mut best_outer = DockDropZone::None;
        let mut best_dist = f32::INFINITY;
        for btn in &buttons.outer {
            if btn.enabled && btn.contains_with_pad(mouse_pos, pad) {
                let d2 = btn.distance_sq_to_center(mouse_pos);
                if d2 < best_dist {
                    best_dist = d2;
                    best_outer = btn.zone;
                }
            }
        }
        if best_outer.is_some() {
            return best_outer;
        }
    }

    // Inner buttons: closest center wins if padding causes overlap.
    let mut best_inner = DockDropZone::None;
    let mut best_dist = f32::INFINITY;
    for btn in &buttons.inner {
        if btn.enabled && btn.contains_with_pad(mouse_pos, pad) {
            let d2 = btn.distance_sq_to_center(mouse_pos);
            if d2 < best_dist {
                best_dist = d2;
                best_inner = btn.zone;
            }
        }
    }
    best_inner
}

/// Returns `(zone, distance_to_button_center)` for the hovered button, or
/// `(DockDropZone::None, f32::INFINITY)` when no button matches.
pub fn hit_test_dock_drop_zone_with_distance(
    mouse_pos: Vec2,
    buttons: &DockCompassButtons,
    layout: &DockCompassLayout,
) -> (DockDropZone, f32) {
    let zone = hit_test_dock_drop_zone(mouse_pos, buttons, layout);
    if zone.is_none() {
        return (DockDropZone::None, f32::INFINITY);
    }
    let dist = buttons
        .get(zone)
        .map(|b| (mouse_pos - b.center).length())
        .unwrap_or(0.0);
    (zone, dist)
}

/// Computes the destination preview rectangle for docking into `zone`.
///
/// Returns `None` for [`DockDropZone::None`] or degenerate/non-finite rects.
#[inline]
pub fn compute_dock_preview_rect(
    zone: DockDropZone,
    node_rect: Rect,
    host_rect: Option<Rect>,
    layout: &DockCompassLayout,
) -> Option<Rect> {
    compute_dock_split_result(zone, node_rect, host_rect, layout).map(|s| s.target_rect)
}

/// Computes full split/merge preview geometry (destination rect, remainder
/// rect, divider line endpoints, ratio used, and inner/outer scope).
///
/// Returns `None` for [`DockDropZone::None`] or degenerate/non-finite rects.
pub fn compute_dock_split_result(
    zone: DockDropZone,
    node_rect: Rect,
    host_rect: Option<Rect>,
    layout: &DockCompassLayout,
) -> Option<DockSplitPreview> {
    if zone.is_none() {
        return Option::None;
    }

    let cfg = layout.sanitized();
    let dpi = cfg.dpi_scale;
    let is_outer = zone.is_outer();

    let base_rect = if is_outer {
        host_rect.and_then(sanitize_rect).or_else(|| sanitize_rect(node_rect))?
    } else {
        sanitize_rect(node_rect)?
    };

    if zone.is_center() {
        let inset = (cfg.center_preview_inset * dpi)
            .min(base_rect.width().min(base_rect.height()) * 0.49);
        let target_rect = inset_rect_clamped(base_rect, inset);
        return Some(DockSplitPreview {
            zone,
            target_rect,
            remaining_rect: Rect::ZERO,
            divider_start: Vec2::ZERO,
            divider_end: Vec2::ZERO,
            ratio_used: 1.0,
            is_outer: false,
        });
    }

    let ratio = if is_outer {
        cfg.outer_split_ratio
    } else {
        cfg.split_ratio
    };
    let min_ext = cfg.min_preview_extent * dpi;
    let inset = cfg.preview_inset * dpi;

    let (target_raw, rem_raw, divider_start, divider_end, ratio_used) = if zone.is_horizontal() {
        let w = base_rect.width();
        let mut split_w = w * ratio;
        if w >= min_ext * 2.0 {
            split_w = split_w.clamp(min_ext, w - min_ext);
        } else {
            split_w = split_w.clamp(0.0, w);
        }
        let eff_ratio = if w > 0.0 { split_w / w } else { ratio };
        if zone.is_first_child() {
            let seam_x = base_rect.min.x + split_w;
            (
                Rect::from_coords(base_rect.min.x, base_rect.min.y, seam_x, base_rect.max.y),
                Rect::from_coords(seam_x, base_rect.min.y, base_rect.max.x, base_rect.max.y),
                Vec2::new(seam_x, base_rect.min.y),
                Vec2::new(seam_x, base_rect.max.y),
                eff_ratio,
            )
        } else {
            let seam_x = base_rect.max.x - split_w;
            (
                Rect::from_coords(seam_x, base_rect.min.y, base_rect.max.x, base_rect.max.y),
                Rect::from_coords(base_rect.min.x, base_rect.min.y, seam_x, base_rect.max.y),
                Vec2::new(seam_x, base_rect.min.y),
                Vec2::new(seam_x, base_rect.max.y),
                eff_ratio,
            )
        }
    } else {
        let h = base_rect.height();
        let mut split_h = h * ratio;
        if h >= min_ext * 2.0 {
            split_h = split_h.clamp(min_ext, h - min_ext);
        } else {
            split_h = split_h.clamp(0.0, h);
        }
        let eff_ratio = if h > 0.0 { split_h / h } else { ratio };
        if zone.is_first_child() {
            let seam_y = base_rect.min.y + split_h;
            (
                Rect::from_coords(base_rect.min.x, base_rect.min.y, base_rect.max.x, seam_y),
                Rect::from_coords(base_rect.min.x, seam_y, base_rect.max.x, base_rect.max.y),
                Vec2::new(base_rect.min.x, seam_y),
                Vec2::new(base_rect.max.x, seam_y),
                eff_ratio,
            )
        } else {
            let seam_y = base_rect.max.y - split_h;
            (
                Rect::from_coords(base_rect.min.x, seam_y, base_rect.max.x, base_rect.max.y),
                Rect::from_coords(base_rect.min.x, base_rect.min.y, base_rect.max.x, seam_y),
                Vec2::new(base_rect.min.x, seam_y),
                Vec2::new(base_rect.max.x, seam_y),
                eff_ratio,
            )
        }
    };

    let target_rect = inset_rect_clamped(target_raw, inset);
    let remaining_rect = inset_rect_clamped(rem_raw, inset);

    Some(DockSplitPreview {
        zone,
        target_rect,
        remaining_rect,
        divider_start,
        divider_end,
        ratio_used,
        is_outer,
    })
}

// ---------------------------------------------------------------------------
// Draw parameters & report
// ---------------------------------------------------------------------------

/// Input bundle for [`draw_dock_preview_overlay`].
pub struct DockOverlayDrawParams<'a> {
    /// Computed inner and outer compass buttons.
    pub buttons: &'a DockCompassButtons,
    /// Layout & rendering toggles.
    pub layout: &'a DockCompassLayout,
    /// Color palette.
    pub theme: &'a DockPreviewTheme,
    /// Optional animator driving smooth preview rect/alpha/hover fades.
    pub animator: Option<&'a DockPreviewAnimator>,
    /// Currently hovered/active drop zone.
    pub active_zone: DockDropZone,
    /// Explicit preview rect override when `animator` is `None`.
    pub preview_rect: Option<Rect>,
    /// Global opacity multiplier (`0.0..=1.0`).
    pub global_alpha: f32,
    /// Draw disabled inner buttons dimmed instead of hiding them completely.
    pub show_disabled_buttons: bool,
    /// Whether to draw the inner compass cross buttons.
    pub draw_inner_compass: bool,
    /// Whether to draw outer edge compass buttons.
    pub draw_outer_compass: bool,
}

impl<'a> DockOverlayDrawParams<'a> {
    /// Convenience constructor for a static (non-animated) overlay draw.
    #[inline]
    pub const fn new(
        buttons: &'a DockCompassButtons,
        layout: &'a DockCompassLayout,
        theme: &'a DockPreviewTheme,
        active_zone: DockDropZone,
        preview_rect: Option<Rect>,
    ) -> Self {
        Self {
            buttons,
            layout,
            theme,
            animator: Option::None,
            active_zone,
            preview_rect,
            global_alpha: 1.0,
            show_disabled_buttons: false,
            draw_inner_compass: true,
            draw_outer_compass: true,
        }
    }

    /// Convenience constructor driven by a [`DockPreviewAnimator`].
    #[inline]
    pub const fn animated(
        buttons: &'a DockCompassButtons,
        layout: &'a DockCompassLayout,
        theme: &'a DockPreviewTheme,
        animator: &'a DockPreviewAnimator,
    ) -> Self {
        Self {
            buttons,
            layout,
            theme,
            animator: Some(animator),
            active_zone: animator.current_zone(),
            preview_rect: Option::None,
            global_alpha: 1.0,
            show_disabled_buttons: false,
            draw_inner_compass: true,
            draw_outer_compass: true,
        }
    }
}

/// Summary telemetry returned by [`draw_dock_preview_overlay`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DockOverlayDrawReport {
    /// `true` if the animated/static preview highlight rectangle was emitted.
    pub preview_drawn: bool,
    /// `true` if the split divider seam line was emitted.
    pub divider_drawn: bool,
    /// `true` if the inner cross backdrop panel was emitted.
    pub backdrop_drawn: bool,
    /// Number of inner compass buttons emitted.
    pub inner_buttons_drawn: usize,
    /// Number of outer edge compass buttons emitted.
    pub outer_buttons_drawn: usize,
    /// Effective active drop zone drawn.
    pub active_zone: DockDropZone,
    /// Preview rectangle actually submitted to [`DrawList`], if any.
    pub preview_rect: Option<Rect>,
    /// Number of vertices appended to `draw_list`.
    pub vertices_emitted: usize,
    /// Number of indices appended to `draw_list`.
    pub indices_emitted: usize,
    /// Number of draw commands added to `draw_list`.
    pub commands_emitted: usize,
}

// ---------------------------------------------------------------------------
// DrawList rendering
// ---------------------------------------------------------------------------

/// Renders the docking drop preview rectangle, split divider seam, inner
/// compass cross, and outer edge drop buttons onto `draw_list`.
///
/// Performs zero heap allocations during rendering (all primitives flow directly
/// into `draw_list`'s pre-owned buffers).
pub fn draw_dock_preview_overlay(
    draw_list: &mut DrawList,
    params: &DockOverlayDrawParams<'_>,
) -> DockOverlayDrawReport {
    let vtx_before = draw_list.vtx_buffer.len();
    let idx_before = draw_list.idx_buffer.len();
    let cmd_before = draw_list.cmd_buffer.len();

    let cfg = params.layout.sanitized();
    let dpi = cfg.dpi_scale;
    let theme = params.theme;
    let global_alpha = sanitize_unit(params.global_alpha, 1.0);

    let active_zone = params
        .animator
        .map_or(params.active_zone, DockPreviewAnimator::current_zone);

    let mut report = DockOverlayDrawReport {
        active_zone,
        ..DockOverlayDrawReport::default()
    };

    if global_alpha <= 0.001 {
        return report;
    }

    let preview_alpha = params
        .animator
        .map_or_else(
            || if active_zone.is_some() { 1.0 } else { 0.0 },
            DockPreviewAnimator::effective_preview_alpha,
        )
        * global_alpha;

    let compass_alpha = params
        .animator
        .map_or(1.0, DockPreviewAnimator::compass_alpha)
        * global_alpha;

    let resolved_preview = params
        .animator
        .and_then(|a| {
            if a.preview_alpha() > 0.001 {
                sanitize_rect(a.preview_rect())
            } else {
                Option::None
            }
        })
        .or_else(|| params.preview_rect.and_then(sanitize_rect))
        .or_else(|| {
            if active_zone.is_some() {
                compute_dock_preview_rect(
                    active_zone,
                    params.buttons.node_rect,
                    if params.buttons.outer_present {
                        Some(params.buttons.host_rect)
                    } else {
                        Option::None
                    },
                    &cfg,
                )
            } else {
                Option::None
            }
        });

    // 1. Optional outer edge rail highlight when hovering an outer zone.
    if active_zone.is_outer() && preview_alpha > 0.001 && params.buttons.outer_present {
        draw_outer_edge_rail(
            draw_list,
            params.buttons.host_rect,
            active_zone,
            mul_alpha(theme.outer_rail, preview_alpha),
            (4.0 * dpi).max(2.0),
        );
    }

    // 2. Destination preview fill, border, and optional split seam divider.
    if let Some(prev_rect) = resolved_preview {
        if preview_alpha > 0.001 {
            let fill_col = mul_alpha(theme.preview_fill, preview_alpha);
            let rounding =
                (cfg.preview_rounding * dpi).min(prev_rect.width().min(prev_rect.height()) * 0.25);
            draw_list.add_rect_filled_ex(
                prev_rect.min,
                prev_rect.max,
                fill_col,
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );

            if cfg.show_drop_border {
                let border_col = mul_alpha(theme.preview_border, preview_alpha);
                draw_list.add_rect_ex(
                    prev_rect.min,
                    prev_rect.max,
                    border_col,
                    rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    cfg.border_thickness * dpi,
                );
            }

            if cfg.show_split_divider_line && active_zone.is_split() {
                if let Some(split) = compute_dock_split_result(
                    active_zone,
                    params.buttons.node_rect,
                    if params.buttons.outer_present {
                        Some(params.buttons.host_rect)
                    } else {
                        Option::None
                    },
                    &cfg,
                ) {
                    let div_col = mul_alpha(theme.split_divider, preview_alpha);
                    draw_list.add_line(
                        split.divider_start,
                        split.divider_end,
                        div_col,
                        cfg.divider_thickness * dpi,
                    );
                    report.divider_drawn = true;
                }
            }

            report.preview_drawn = true;
            report.preview_rect = Some(prev_rect);
        }
    }

    // 3. Inner compass cross backdrop & buttons.
    if params.draw_inner_compass && compass_alpha > 0.001 {
        let any_inner_visible = params
            .buttons
            .inner
            .iter()
            .any(|b| b.enabled || params.show_disabled_buttons);

        if any_inner_visible && cfg.show_cross_backdrop {
            let pad = cfg.cross_backdrop_padding * dpi * params.buttons.inner_scale;
            let backdrop_rect = params.buttons.cross_bounds.expand(pad);
            let rounding = cfg.cross_backdrop_rounding * dpi * params.buttons.inner_scale;
            let shadow_off = Vec2::splat(2.0 * dpi);

            draw_list.add_rect_filled_ex(
                backdrop_rect.min + shadow_off,
                backdrop_rect.max + shadow_off,
                mul_alpha(theme.shadow, compass_alpha),
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            draw_list.add_rect_filled_ex(
                backdrop_rect.min,
                backdrop_rect.max,
                mul_alpha(theme.cross_backdrop, compass_alpha),
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            draw_list.add_rect_ex(
                backdrop_rect.min,
                backdrop_rect.max,
                mul_alpha(theme.cross_backdrop_border, compass_alpha),
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
                (1.0 * dpi).max(1.0),
            );
            report.backdrop_drawn = true;
        }

        for btn in &params.buttons.inner {
            if !btn.enabled && !params.show_disabled_buttons {
                continue;
            }
            let hover_t = button_hover_weight(btn, active_zone, params.animator);
            draw_compass_button(
                draw_list,
                btn,
                &cfg,
                theme,
                compass_alpha,
                hover_t,
                params.buttons.inner_scale,
            );
            report.inner_buttons_drawn += 1;
        }
    }

    // 4. Outer edge dock buttons.
    if params.draw_outer_compass && params.buttons.outer_present && compass_alpha > 0.001 {
        for btn in &params.buttons.outer {
            if !btn.enabled && !params.show_disabled_buttons {
                continue;
            }
            let hover_t = button_hover_weight(btn, active_zone, params.animator);
            draw_compass_button(draw_list, btn, &cfg, theme, compass_alpha, hover_t, 1.0);
            report.outer_buttons_drawn += 1;
        }
    }

    report.vertices_emitted = draw_list.vtx_buffer.len().saturating_sub(vtx_before);
    report.indices_emitted = draw_list.idx_buffer.len().saturating_sub(idx_before);
    report.commands_emitted = draw_list.cmd_buffer.len().saturating_sub(cmd_before);
    report
}

fn draw_outer_edge_rail(
    draw_list: &mut DrawList,
    host_rect: Rect,
    zone: DockDropZone,
    color: u32,
    thickness: f32,
) {
    let rail = match zone {
        DockDropZone::OuterLeft => Rect::from_coords(
            host_rect.min.x,
            host_rect.min.y,
            (host_rect.min.x + thickness).min(host_rect.max.x),
            host_rect.max.y,
        ),
        DockDropZone::OuterRight => Rect::from_coords(
            (host_rect.max.x - thickness).max(host_rect.min.x),
            host_rect.min.y,
            host_rect.max.x,
            host_rect.max.y,
        ),
        DockDropZone::OuterTop => Rect::from_coords(
            host_rect.min.x,
            host_rect.min.y,
            host_rect.max.x,
            (host_rect.min.y + thickness).min(host_rect.max.y),
        ),
        DockDropZone::OuterBottom => Rect::from_coords(
            host_rect.min.x,
            (host_rect.max.y - thickness).max(host_rect.min.y),
            host_rect.max.x,
            host_rect.max.y,
        ),
        _ => return,
    };
    draw_list.add_rect_filled(rail.min, rail.max, color);
}

#[inline]
fn button_hover_weight(
    btn: &DockCompassButton,
    active_zone: DockDropZone,
    animator: Option<&DockPreviewAnimator>,
) -> f32 {
    if !btn.enabled {
        return 0.0;
    }
    if let Some(anim) = animator {
        anim.zone_alpha(btn.zone)
    } else if btn.active || btn.hovered || btn.zone == active_zone {
        1.0
    } else {
        0.0
    }
}

fn draw_compass_button(
    draw_list: &mut DrawList,
    btn: &DockCompassButton,
    cfg: &DockCompassLayout,
    theme: &DockPreviewTheme,
    alpha: f32,
    hover_t: f32,
    scale: f32,
) {
    let dpi = cfg.dpi_scale;
    let rounding = (cfg.button_rounding * dpi * scale)
        .min(btn.rect.width().min(btn.rect.height()) * 0.35);

    let (bg_base, border_base) = if !btn.enabled {
        (theme.button_bg_disabled, theme.button_border)
    } else if btn.active {
        (
            lerp_color(theme.button_bg_hovered, theme.button_bg_active, 0.65),
            theme.button_border_hovered,
        )
    } else {
        (
            lerp_color(theme.button_bg, theme.button_bg_hovered, hover_t),
            lerp_color(theme.button_border, theme.button_border_hovered, hover_t),
        )
    };

    // Subtle elevation shadow for enabled buttons.
    if btn.enabled {
        let shadow_off = Vec2::splat(1.5 * dpi * scale);
        draw_list.add_rect_filled_ex(
            btn.rect.min + shadow_off,
            btn.rect.max + shadow_off,
            mul_alpha(theme.shadow, alpha * 0.65),
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
    }

    draw_list.add_rect_filled_ex(
        btn.rect.min,
        btn.rect.max,
        mul_alpha(bg_base, alpha),
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    draw_list.add_rect_ex(
        btn.rect.min,
        btn.rect.max,
        mul_alpha(border_base, alpha),
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        cfg.button_border_thickness * dpi * scale.max(0.75),
    );

    // Outer button edge indicator stripe.
    if cfg.show_outer_dock_markers && btn.enabled && btn.zone.is_outer() {
        draw_outer_button_accent(
            draw_list,
            btn.rect,
            btn.zone,
            mul_alpha(
                lerp_color(theme.outer_accent, theme.icon_fill_hovered, hover_t * 0.6),
                alpha,
            ),
            (3.0 * dpi).max(2.0),
        );
    }

    if cfg.show_glyph_icons && !btn.inner_rect.is_empty() {
        let icon_alpha = if btn.enabled { alpha } else { alpha * 0.4 };
        let frame_col = mul_alpha(
            lerp_color(theme.icon_frame, theme.icon_fill_hovered, hover_t * 0.5),
            icon_alpha,
        );
        let fill_col = mul_alpha(
            lerp_color(theme.icon_fill, theme.icon_fill_hovered, hover_t),
            icon_alpha,
        );
        draw_dock_button_icon(draw_list, btn.inner_rect, btn.icon_kind, frame_col, fill_col, dpi * scale);
    }
}

fn draw_outer_button_accent(
    draw_list: &mut DrawList,
    rect: Rect,
    zone: DockDropZone,
    color: u32,
    stripe: f32,
) {
    let bar = match zone {
        DockDropZone::OuterLeft => Rect::from_coords(
            rect.min.x,
            rect.min.y,
            (rect.min.x + stripe).min(rect.max.x),
            rect.max.y,
        ),
        DockDropZone::OuterRight => Rect::from_coords(
            (rect.max.x - stripe).max(rect.min.x),
            rect.min.y,
            rect.max.x,
            rect.max.y,
        ),
        DockDropZone::OuterTop => Rect::from_coords(
            rect.min.x,
            rect.min.y,
            rect.max.x,
            (rect.min.y + stripe).min(rect.max.y),
        ),
        DockDropZone::OuterBottom => Rect::from_coords(
            rect.min.x,
            (rect.max.y - stripe).max(rect.min.y),
            rect.max.x,
            rect.max.y,
        ),
        _ => return,
    };
    draw_list.add_rect_filled(bar.min, bar.max, color);
}

fn draw_dock_button_icon(
    draw_list: &mut DrawList,
    r: Rect,
    icon: DockButtonIcon,
    frame_col: u32,
    fill_col: u32,
    scale: f32,
) {
    let w = r.width();
    let h = r.height();
    if w < 4.0 || h < 4.0 {
        return;
    }

    let stroke = (1.25 * scale).max(1.0);
    // Miniature window frame outline.
    draw_list.add_rect_ex(r.min, r.max, frame_col, 1.5 * scale, DrawFlags::ROUND_CORNERS_ALL, stroke);

    let cx = (r.min.x + r.max.x) * 0.5;
    let cy = (r.min.y + r.max.y) * 0.5;
    let pad = (1.5 * scale).min(w.min(h) * 0.16);
    let arrow_half = (w.min(h) * 0.16).max(2.0);

    match icon {
        DockButtonIcon::None => {}
        DockButtonIcon::Center => {
            let inner = inset_rect_clamped(r, pad + w.min(h) * 0.12);
            draw_list.add_rect_filled(inner.min, inner.max, fill_col);
        }
        DockButtonIcon::SplitLeft => {
            let fill = Rect::from_coords(r.min.x + pad, r.min.y + pad, cx, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_chevron(draw_list, Vec2::new(r.max.x - w * 0.25, cy), Direction::Left, arrow_half, fill_col);
        }
        DockButtonIcon::SplitRight => {
            let fill = Rect::from_coords(cx, r.min.y + pad, r.max.x - pad, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_chevron(draw_list, Vec2::new(r.min.x + w * 0.25, cy), Direction::Right, arrow_half, fill_col);
        }
        DockButtonIcon::SplitTop => {
            let fill = Rect::from_coords(r.min.x + pad, r.min.y + pad, r.max.x - pad, cy);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_chevron(draw_list, Vec2::new(cx, r.max.y - h * 0.25), Direction::Up, arrow_half, fill_col);
        }
        DockButtonIcon::SplitBottom => {
            let fill = Rect::from_coords(r.min.x + pad, cy, r.max.x - pad, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_chevron(draw_list, Vec2::new(cx, r.min.y + h * 0.25), Direction::Down, arrow_half, fill_col);
        }
        DockButtonIcon::OuterLeft => {
            let split_x = r.min.x + w * 0.34;
            let fill = Rect::from_coords(r.min.x + pad, r.min.y + pad, split_x, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_list.add_line(Vec2::new(split_x, r.min.y), Vec2::new(split_x, r.max.y), frame_col, stroke);
            draw_chevron(draw_list, Vec2::new(r.min.x + w * 0.68, cy), Direction::Left, arrow_half, fill_col);
        }
        DockButtonIcon::OuterRight => {
            let split_x = r.max.x - w * 0.34;
            let fill = Rect::from_coords(split_x, r.min.y + pad, r.max.x - pad, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_list.add_line(Vec2::new(split_x, r.min.y), Vec2::new(split_x, r.max.y), frame_col, stroke);
            draw_chevron(draw_list, Vec2::new(r.max.x - w * 0.68, cy), Direction::Right, arrow_half, fill_col);
        }
        DockButtonIcon::OuterTop => {
            let split_y = r.min.y + h * 0.34;
            let fill = Rect::from_coords(r.min.x + pad, r.min.y + pad, r.max.x - pad, split_y);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_list.add_line(Vec2::new(r.min.x, split_y), Vec2::new(r.max.x, split_y), frame_col, stroke);
            draw_chevron(draw_list, Vec2::new(cx, r.min.y + h * 0.68), Direction::Up, arrow_half, fill_col);
        }
        DockButtonIcon::OuterBottom => {
            let split_y = r.max.y - h * 0.34;
            let fill = Rect::from_coords(r.min.x + pad, split_y, r.max.x - pad, r.max.y - pad);
            draw_list.add_rect_filled(fill.min, fill.max, fill_col);
            draw_list.add_line(Vec2::new(r.min.x, split_y), Vec2::new(r.max.x, split_y), frame_col, stroke);
            draw_chevron(draw_list, Vec2::new(cx, r.max.y - h * 0.68), Direction::Down, arrow_half, fill_col);
        }
    }
}

fn draw_chevron(draw_list: &mut DrawList, center: Vec2, dir: Direction, half: f32, col: u32) {
    let (p1, p2, p3) = match dir {
        Direction::Left => (
            Vec2::new(center.x - half, center.y),
            Vec2::new(center.x + half * 0.7, center.y - half),
            Vec2::new(center.x + half * 0.7, center.y + half),
        ),
        Direction::Right => (
            Vec2::new(center.x + half, center.y),
            Vec2::new(center.x - half * 0.7, center.y + half),
            Vec2::new(center.x - half * 0.7, center.y - half),
        ),
        Direction::Up => (
            Vec2::new(center.x, center.y - half),
            Vec2::new(center.x + half, center.y + half * 0.7),
            Vec2::new(center.x - half, center.y + half * 0.7),
        ),
        Direction::Down => (
            Vec2::new(center.x, center.y + half),
            Vec2::new(center.x - half, center.y - half * 0.7),
            Vec2::new(center.x + half, center.y - half * 0.7),
        ),
        Direction::None => return,
    };
    draw_list.add_triangle_filled(p1, p2, p3, col);
}

// ---------------------------------------------------------------------------
// DockOverlayController (stateful per-drag convenience wrapper)
// ---------------------------------------------------------------------------

/// High-level controller combining layout, theme, animator, and last-frame
/// button geometry into a zero-allocation drag-overlay state machine.
#[derive(Clone, Debug)]
pub struct DockOverlayController {
    pub layout: DockCompassLayout,
    pub theme: DockPreviewTheme,
    pub animator: DockPreviewAnimator,
    pub last_buttons: DockCompassButtons,
    pub show_disabled_buttons: bool,
    dragging: bool,
}

impl Default for DockOverlayController {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DockOverlayController {
    /// Creates a new controller with default dark theme and layout.
    #[inline]
    pub fn new() -> Self {
        Self {
            layout: DockCompassLayout::default(),
            theme: DockPreviewTheme::dark(),
            animator: DockPreviewAnimator::new(),
            last_buttons: DockCompassButtons::default(),
            show_disabled_buttons: false,
            dragging: false,
        }
    }

    /// Creates a controller with explicit layout and theme presets.
    #[inline]
    pub fn with_config(layout: DockCompassLayout, theme: DockPreviewTheme) -> Self {
        Self {
            layout,
            theme,
            animator: DockPreviewAnimator::new(),
            last_buttons: DockCompassButtons::default(),
            show_disabled_buttons: false,
            dragging: false,
        }
    }

    /// Returns `true` when a drag session is active.
    #[inline]
    pub const fn is_dragging(&self) -> bool {
        self.dragging
    }

    /// Begins a new window drag interaction.
    pub fn begin_drag(&mut self, initial_preview: Option<Rect>) {
        self.dragging = true;
        self.animator.begin_drag(initial_preview);
    }

    /// Ends the current drag interaction and returns the committed drop zone.
    pub fn end_drag_commit(&mut self) -> DockDropZone {
        let committed = if self.dragging {
            self.animator.current_zone()
        } else {
            DockDropZone::None
        };
        self.dragging = false;
        self.animator.end_drag();
        committed
    }

    /// Cancels the current drag interaction without docking.
    pub fn cancel_drag(&mut self) {
        self.dragging = false;
        self.animator.end_drag();
    }

    /// Updates button layout, hit-tests `mouse_pos`, and steps the animator.
    ///
    /// Returns the currently hovered [`DockDropZone`].
    pub fn update(
        &mut self,
        dt: f32,
        mouse_pos: Vec2,
        node_rect: Rect,
        host_rect: Option<Rect>,
        caps: &DockNodeDropCaps,
    ) -> DockDropZone {
        if !self.dragging {
            self.animator.update(dt);
            return DockDropZone::None;
        }

        self.last_buttons = compute_compass_buttons(node_rect, host_rect, &self.layout, caps);
        let zone = hit_test_dock_drop_zone(mouse_pos, &self.last_buttons, &self.layout);
        self.last_buttons.set_hovered(zone);
        self.last_buttons.set_active(zone);

        let preview = compute_dock_preview_rect(zone, node_rect, host_rect, &self.layout);
        let compass_visible = self.last_buttons.enabled_count() > 0;
        self.animator.step(dt, zone, preview, compass_visible);
        zone
    }

    /// Draws the current animated overlay state into `draw_list`.
    pub fn draw(&self, draw_list: &mut DrawList) -> DockOverlayDrawReport {
        let params = DockOverlayDrawParams {
            buttons: &self.last_buttons,
            layout: &self.layout,
            theme: &self.theme,
            animator: Some(&self.animator),
            active_zone: self.animator.current_zone(),
            preview_rect: Option::None,
            global_alpha: 1.0,
            show_disabled_buttons: self.show_disabled_buttons,
            draw_inner_compass: true,
            draw_outer_compass: true,
        };
        draw_dock_preview_overlay(draw_list, &params)
    }

    /// Returns `true` while dragging or while fade-out animation is still visible.
    #[inline]
    pub fn should_draw(&self) -> bool {
        self.dragging || self.animator.is_visible()
    }
}

// ---------------------------------------------------------------------------
// Math & color utility helpers
// ---------------------------------------------------------------------------

/// Multiplies a packed `IM_COL32` color's alpha channel by `factor` (`0.0..=1.0`).
#[inline]
pub fn mul_alpha(color: Color, factor: f32) -> u32 {
    let f = sanitize_unit(factor, 0.0);
    let a = ((im_col32_a(color.0) as f32) * f).round().clamp(0.0, 255.0) as u32;
    (color.0 & !IM_COL32_A_MASK) | (a << 24)
}

/// Linearly interpolates between two RGBA8 [`Color`] values.
#[inline]
pub fn lerp_color(a: Color, b: Color, t: f32) -> Color {
    let k = sanitize_unit(t, 0.0);
    let r = lerp_u8(im_col32_r(a.0), im_col32_r(b.0), k);
    let g = lerp_u8(im_col32_g(a.0), im_col32_g(b.0), k);
    let bl = lerp_u8(im_col32_b(a.0), im_col32_b(b.0), k);
    let al = lerp_u8(im_col32_a(a.0), im_col32_a(b.0), k);
    Color(im_col32(r, g, bl, al))
}

#[inline]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).round().clamp(0.0, 255.0) as u8
}

/// Linear scalar interpolation.
#[inline]
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Linear [`Vec2`] interpolation.
#[inline]
pub fn lerp_vec2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    Vec2::new(lerp_f32(a.x, b.x, t), lerp_f32(a.y, b.y, t))
}

/// Linear [`Rect`] interpolation across `min` and `max` corners.
#[inline]
pub fn lerp_rect(a: Rect, b: Rect, t: f32) -> Rect {
    Rect::new(lerp_vec2(a.min, b.min, t), lerp_vec2(a.max, b.max, t))
}

/// Computes frame-rate-independent exponential smoothing factor `1 - exp(-speed * dt)`.
#[inline]
pub fn exp_smooth_factor(speed: f32, dt: f32) -> f32 {
    if !speed.is_finite() || !dt.is_finite() || speed <= 0.0 || dt <= 0.0 {
        return 0.0;
    }
    (1.0 - (-speed * dt).exp()).clamp(0.0, 1.0)
}

/// Maximum coordinate difference across all 4 rectangle edges.
#[inline]
pub fn rect_max_delta(a: Rect, b: Rect) -> f32 {
    let d1 = (a.min.x - b.min.x).abs();
    let d2 = (a.min.y - b.min.y).abs();
    let d3 = (a.max.x - b.max.x).abs();
    let d4 = (a.max.y - b.max.y).abs();
    d1.max(d2).max(d3).max(d4)
}

/// Shrinks `r` by `inset` on every side without inverting it.
#[inline]
pub fn inset_rect_clamped(r: Rect, inset: f32) -> Rect {
    let safe_inset = sanitize_non_negative(inset, 0.0);
    let max_x = (r.width() * 0.5).max(0.0);
    let max_y = (r.height() * 0.5).max(0.0);
    let ix = safe_inset.min(max_x);
    let iy = safe_inset.min(max_y);
    Rect::from_coords(r.min.x + ix, r.min.y + iy, r.max.x - ix, r.max.y - iy)
}

/// Validates that `r` has finite coordinates and strictly positive width & height.
#[inline]
pub fn sanitize_rect(r: Rect) -> Option<Rect> {
    if !r.min.x.is_finite()
        || !r.min.y.is_finite()
        || !r.max.x.is_finite()
        || !r.max.y.is_finite()
    {
        return Option::None;
    }
    if r.max.x <= r.min.x || r.max.y <= r.min.y {
        return Option::None;
    }
    Some(r)
}

/// Returns `true` when both coordinates of `p` are finite.
#[inline]
pub fn is_valid_finite_pos(p: Vec2) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

#[inline]
fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn sanitize_unit(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_rect_approx(actual: Rect, expected: Rect, eps: f32) {
        assert!(
            rect_max_delta(actual, expected) <= eps,
            "rect mismatch: actual={actual:?} expected={expected:?} eps={eps}"
        );
    }

    fn assert_draw_list_indices_valid(list: &DrawList) {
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

    // -----------------------------------------------------------------------
    // DockDropZone tests
    // -----------------------------------------------------------------------

    #[test]
    fn drop_zone_index_roundtrip_and_names() {
        for (i, &zone) in DockDropZone::ALL.iter().enumerate() {
            assert_eq!(zone.index(), i);
            assert_eq!(DockDropZone::from_index(i), Some(zone));
            assert!(!zone.name().is_empty());
        }
        assert_eq!(DockDropZone::from_index(DOCK_DROP_ZONE_COUNT), Option::None);
        assert_eq!(DockDropZone::from_index(999), Option::None);
    }

    #[test]
    fn drop_zone_classification_invariants() {
        assert!(DockDropZone::None.is_none());
        assert!(!DockDropZone::None.is_some());
        assert!(!DockDropZone::None.is_inner());
        assert!(!DockDropZone::None.is_outer());
        assert!(!DockDropZone::None.is_split());

        assert!(DockDropZone::Center.is_some());
        assert!(DockDropZone::Center.is_center());
        assert!(DockDropZone::Center.is_inner());
        assert!(!DockDropZone::Center.is_outer());
        assert!(!DockDropZone::Center.is_split());

        for z in DockDropZone::INNER_SPLITS {
            assert!(z.is_some() && z.is_inner() && z.is_split() && !z.is_outer());
        }
        for z in DockDropZone::OUTER_ALL {
            assert!(z.is_some() && z.is_outer() && z.is_split() && !z.is_inner());
        }
    }

    #[test]
    fn drop_zone_directions_opposites_and_conversions() {
        assert_eq!(DockDropZone::Left.opposite(), DockDropZone::Right);
        assert_eq!(DockDropZone::Right.opposite(), DockDropZone::Left);
        assert_eq!(DockDropZone::Top.opposite(), DockDropZone::Bottom);
        assert_eq!(DockDropZone::Bottom.opposite(), DockDropZone::Top);
        assert_eq!(DockDropZone::OuterLeft.opposite(), DockDropZone::OuterRight);
        assert_eq!(DockDropZone::OuterTop.opposite(), DockDropZone::OuterBottom);
        assert_eq!(DockDropZone::Center.opposite(), DockDropZone::Center);
        assert_eq!(DockDropZone::None.opposite(), DockDropZone::None);

        for z in DockDropZone::INNER_SPLITS {
            let outer = z.to_outer();
            assert!(outer.is_outer());
            assert_eq!(outer.to_inner(), z);
            assert_eq!(z.to_direction(), outer.to_direction());
            assert_eq!(DockDropZone::from_direction(z.to_direction(), false), z);
            assert_eq!(DockDropZone::from_direction(z.to_direction(), true), outer);
            assert_eq!(z.opposite().opposite(), z);
        }

        assert_eq!(DockDropZone::Left.split_axis_sign(), Some((true, true)));
        assert_eq!(DockDropZone::Right.split_axis_sign(), Some((true, false)));
        assert_eq!(DockDropZone::Top.split_axis_sign(), Some((false, true)));
        assert_eq!(DockDropZone::Bottom.split_axis_sign(), Some((false, false)));
        assert_eq!(DockDropZone::Center.split_axis_sign(), Option::None);
        assert_eq!(DockDropZone::None.split_axis_sign(), Option::None);
    }

    #[test]
    fn drop_zone_unit_normals_and_icons() {
        assert_eq!(DockDropZone::None.unit_normal(), Vec2::ZERO);
        assert_eq!(DockDropZone::Center.unit_normal(), Vec2::ZERO);
        assert_eq!(DockDropZone::Left.unit_normal(), Vec2::new(-1.0, 0.0));
        assert_eq!(DockDropZone::Right.unit_normal(), Vec2::new(1.0, 0.0));
        assert_eq!(DockDropZone::Top.unit_normal(), Vec2::new(0.0, -1.0));
        assert_eq!(DockDropZone::Bottom.unit_normal(), Vec2::new(0.0, 1.0));
        assert_eq!(DockDropZone::OuterLeft.icon_kind(), DockButtonIcon::OuterLeft);
        assert_eq!(DockDropZone::OuterBottom.icon_kind(), DockButtonIcon::OuterBottom);
        assert_eq!(DockDropZone::Center.icon_kind(), DockButtonIcon::Center);
    }

    // -----------------------------------------------------------------------
    // DockDropMask & DockNodeDropCaps tests
    // -----------------------------------------------------------------------

    #[test]
    fn drop_mask_bitwise_and_queries() {
        let mut mask = DockDropMask::NONE;
        assert!(mask.is_empty());
        assert_eq!(mask.count(), 0);
        assert!(!mask.contains_zone(DockDropZone::None));

        mask |= DockDropZone::Center.mask();
        mask |= DockDropZone::Left.mask();
        assert_eq!(mask.count(), 2);
        assert!(mask.contains_zone(DockDropZone::Center));
        assert!(mask.contains_zone(DockDropZone::Left));
        assert!(!mask.contains_zone(DockDropZone::Right));
        assert!(mask.has_any_inner());
        assert!(!mask.has_any_outer());

        let with_outer = mask.with_zone(DockDropZone::OuterTop);
        assert!(with_outer.has_any_outer());
        assert_eq!(with_outer.count(), 3);
        assert_eq!(with_outer.without_zone(DockDropZone::OuterTop), mask);

        let inv = !DockDropMask::INNER_ALL;
        assert_eq!(inv, DockDropMask::OUTER_ALL);
        assert_eq!((DockDropMask::ALL & DockDropMask::OUTER_ALL), DockDropMask::OUTER_ALL);
        assert_eq!((DockDropMask::ALL ^ DockDropMask::OUTER_ALL), DockDropMask::INNER_ALL);
    }

    #[test]
    fn drop_caps_filter_flags_correctly() {
        let full = DockNodeDropCaps::standard().effective_mask();
        assert_eq!(full, DockDropMask::ALL);

        let mut central_no_over = DockNodeDropCaps::central_node(true);
        assert!(!central_no_over.effective_mask().contains_zone(DockDropZone::Center));
        assert!(central_no_over.effective_mask().contains(DockDropMask::INNER_SPLITS));
        assert!(central_no_over.effective_mask().contains(DockDropMask::OUTER_ALL));

        central_no_over.no_docking_split = true;
        assert!(!central_no_over.effective_inner_mask().has_any_inner());
        assert!(central_no_over.effective_outer_mask().contains(DockDropMask::OUTER_ALL));

        let no_split = DockNodeDropCaps::no_split().effective_mask();
        assert_eq!(no_split, DockDropMask::CENTER);

        let no_center = DockNodeDropCaps::no_center().effective_mask();
        assert!(!no_center.contains_zone(DockDropZone::Center));
        assert_eq!(no_center.count(), 8);

        let disabled = DockNodeDropCaps::disabled().effective_mask();
        assert!(disabled.is_empty());

        let mut prefer_outer = DockNodeDropCaps::standard();
        prefer_outer.prefer_outer_only = true;
        assert_eq!(prefer_outer.effective_mask(), DockDropMask::OUTER_ALL);

        let mut no_empty = DockNodeDropCaps::standard();
        no_empty.is_empty_node = true;
        no_empty.no_docking_over_empty = true;
        assert!(!no_empty.effective_mask().contains_zone(DockDropZone::Center));

        let mut payload_blocked = DockNodeDropCaps::standard();
        payload_blocked.payload_no_docking_over_other = true;
        payload_blocked.payload_no_docking_split_other = true;
        assert!(payload_blocked.effective_mask().is_empty());
    }

    // -----------------------------------------------------------------------
    // Layout & compute_compass_buttons tests
    // -----------------------------------------------------------------------

    #[test]
    fn compute_compass_buttons_standard_geometry() {
        let node = Rect::from_coords(100.0, 100.0, 700.0, 500.0);
        let host = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let layout = DockCompassLayout::default();
        let caps = DockNodeDropCaps::standard();

        let buttons = compute_compass_buttons(node, Some(host), &layout, &caps);
        assert!(buttons.outer_present);
        assert!(!buttons.is_compact);
        assert_eq!(buttons.enabled_count(), 9);
        assert_eq!(buttons.enabled_mask, DockDropMask::ALL);
        assert_eq!(buttons.anchor_center, node.center());

        let step = layout.button_size.x + layout.button_gap;
        let center_btn = buttons.get(DockDropZone::Center).unwrap();
        let left_btn = buttons.get(DockDropZone::Left).unwrap();
        let right_btn = buttons.get(DockDropZone::Right).unwrap();
        let top_btn = buttons.get(DockDropZone::Top).unwrap();
        let bottom_btn = buttons.get(DockDropZone::Bottom).unwrap();

        assert_eq!(center_btn.center, node.center());
        assert!(approx_eq(left_btn.center.x, center_btn.center.x - step, 0.01));
        assert!(approx_eq(right_btn.center.x, center_btn.center.x + step, 0.01));
        assert!(approx_eq(top_btn.center.y, center_btn.center.y - step, 0.01));
        assert!(approx_eq(bottom_btn.center.y, center_btn.center.y + step, 0.01));

        // Inner buttons must not overlap one another.
        for i in 0..buttons.inner.len() {
            for j in (i + 1)..buttons.inner.len() {
                assert!(!buttons.inner[i].rect.overlaps(buttons.inner[j].rect));
            }
        }

        // Outer buttons sit along host edges inset by outer_edge_margin.
        let ol = buttons.get(DockDropZone::OuterLeft).unwrap();
        let or = buttons.get(DockDropZone::OuterRight).unwrap();
        let ot = buttons.get(DockDropZone::OuterTop).unwrap();
        let ob = buttons.get(DockDropZone::OuterBottom).unwrap();
        assert!(approx_eq(ol.rect.min.x, host.min.x + layout.outer_edge_margin, 0.01));
        assert!(approx_eq(or.rect.max.x, host.max.x - layout.outer_edge_margin, 0.01));
        assert!(approx_eq(ot.rect.min.y, host.min.y + layout.outer_edge_margin, 0.01));
        assert!(approx_eq(ob.rect.max.y, host.max.y - layout.outer_edge_margin, 0.01));
    }

    #[test]
    fn compute_compass_buttons_compact_and_tiny_nodes() {
        let layout = DockCompassLayout::default();
        let caps = DockNodeDropCaps::standard();

        // Compact node shrinks buttons smoothly while keeping splits enabled.
        let small = Rect::from_coords(0.0, 0.0, 100.0, 100.0);
        let buttons_small = compute_compass_buttons(small, Option::None, &layout, &caps);
        assert!(buttons_small.is_compact);
        assert!(buttons_small.inner_scale < 1.0);
        assert!(buttons_small.inner_scale >= layout.min_compact_scale);
        assert!(!buttons_small.outer_present);
        assert_eq!(buttons_small.enabled_count(), 5);

        // Extremely tiny node disables split buttons, leaving only center.
        let tiny = Rect::from_coords(0.0, 0.0, 40.0, 40.0);
        let buttons_tiny = compute_compass_buttons(tiny, Option::None, &layout, &caps);
        assert!(buttons_tiny.get(DockDropZone::Center).unwrap().enabled);
        for z in DockDropZone::INNER_SPLITS {
            assert!(!buttons_tiny.get(z).unwrap().enabled);
        }
        assert_eq!(buttons_tiny.enabled_count(), 1);
    }

    #[test]
    fn compute_compass_buttons_handles_degenerate_and_nan_rects() {
        let layout = DockCompassLayout::default();
        let caps = DockNodeDropCaps::standard();

        let empty = Rect::from_coords(10.0, 10.0, 10.0, 50.0);
        let b1 = compute_compass_buttons(empty, Some(empty), &layout, &caps);
        assert_eq!(b1.enabled_count(), 0);
        assert!(!b1.outer_present);

        let inverted = Rect::from_coords(100.0, 100.0, 20.0, 20.0);
        let b2 = compute_compass_buttons(inverted, Option::None, &layout, &caps);
        assert_eq!(b2.enabled_count(), 0);

        let nan_rect = Rect::from_coords(f32::NAN, 0.0, 100.0, 100.0);
        let b3 = compute_compass_buttons(nan_rect, Option::None, &layout, &caps);
        assert_eq!(b3.enabled_count(), 0);
    }

    #[test]
    fn compute_compass_buttons_dpi_scaling_and_sanitization() {
        let node = Rect::from_coords(0.0, 0.0, 1200.0, 800.0);
        let host = Rect::from_coords(0.0, 0.0, 1920.0, 1080.0);
        let layout_1x = DockCompassLayout::scaled(1.0);
        let layout_2x = DockCompassLayout::scaled(2.0);
        let caps = DockNodeDropCaps::standard();

        let b1 = compute_compass_buttons(node, Some(host), &layout_1x, &caps);
        let b2 = compute_compass_buttons(node, Some(host), &layout_2x, &caps);

        assert!(approx_eq(
            b2.get(DockDropZone::Center).unwrap().rect.width(),
            b1.get(DockDropZone::Center).unwrap().rect.width() * 2.0,
            0.01
        ));

        // Poisoned layout values sanitize cleanly.
        let mut dirty = DockCompassLayout::default();
        dirty.dpi_scale = -3.0;
        dirty.split_ratio = f32::NAN;
        dirty.outer_split_ratio = 5.0;
        dirty.button_size = Vec2::new(-10.0, f32::INFINITY);
        dirty.anchor_bias = Vec2::new(9.0, f32::NAN);
        let clean = dirty.sanitized();
        assert_eq!(clean.dpi_scale, 1.0);
        assert!(approx_eq(clean.split_ratio, DEFAULT_INNER_SPLIT_RATIO, 0.001));
        assert!(approx_eq(clean.outer_split_ratio, clean.max_split_ratio, 0.001));
        assert!(clean.button_size.x > 0.0 && clean.button_size.y > 0.0);
        assert!(approx_eq(clean.anchor_bias.x, 0.5, 0.001));
        assert!(approx_eq(clean.anchor_bias.y, 0.0, 0.001));
    }

    // -----------------------------------------------------------------------
    // hit_test_dock_drop_zone tests
    // -----------------------------------------------------------------------

    #[test]
    fn hit_test_all_9_compass_buttons() {
        let node = Rect::from_coords(200.0, 100.0, 1000.0, 620.0);
        let host = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let layout = DockCompassLayout::default();
        let caps = DockNodeDropCaps::standard();
        let buttons = compute_compass_buttons(node, Some(host), &layout, &caps);

        for btn in buttons.iter() {
            let hit = hit_test_dock_drop_zone(btn.center, &buttons, &layout);
            assert_eq!(hit, btn.zone, "expected hit on {}", btn.zone.name());
            let (z_dist, d) = hit_test_dock_drop_zone_with_distance(btn.center, &buttons, &layout);
            assert_eq!(z_dist, btn.zone);
            assert!(approx_eq(d, 0.0, 0.001));
        }

        // Empty space misses when edge_hover_fallback is false.
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(220.0, 120.0), &buttons, &layout),
            DockDropZone::None
        );
        // NaN / Inf safely return None.
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(f32::NAN, 100.0), &buttons, &layout),
            DockDropZone::None
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(100.0, f32::INFINITY), &buttons, &layout),
            DockDropZone::None
        );
    }

    #[test]
    fn hit_test_respects_disabled_buttons_and_outer_priority() {
        let node = Rect::from_coords(0.0, 0.0, 400.0, 300.0);
        let host = Rect::from_coords(0.0, 0.0, 400.0, 300.0);
        let layout = DockCompassLayout::default();
        let caps = DockNodeDropCaps::no_center();
        let buttons = compute_compass_buttons(node, Some(host), &layout, &caps);

        assert_eq!(
            hit_test_dock_drop_zone(buttons.get(DockDropZone::Center).unwrap().center, &buttons, &layout),
            DockDropZone::None
        );

        // Force overlapping outer + inner button rect: outer must win.
        let mut overlapped = buttons;
        let inner_center = overlapped.get(DockDropZone::Left).unwrap().center;
        let o_rect = Rect::from_coords(
            inner_center.x - 10.0,
            inner_center.y - 10.0,
            inner_center.x + 10.0,
            inner_center.y + 10.0,
        );
        overlapped.outer[0] = DockCompassButton::new(DockDropZone::OuterLeft, o_rect, 4.0, true);
        overlapped.outer_present = true;
        assert_eq!(
            hit_test_dock_drop_zone(inner_center, &overlapped, &layout),
            DockDropZone::OuterLeft
        );
    }

    #[test]
    fn hit_test_edge_hover_fallback_strips() {
        let node = Rect::from_coords(100.0, 100.0, 700.0, 500.0);
        let host = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let layout = DockCompassLayout::default().with_edge_fallback(true);
        let caps = DockNodeDropCaps::standard();
        let buttons = compute_compass_buttons(node, Some(host), &layout, &caps);

        // Outer edge strips along host border.
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(8.0, 200.0), &buttons, &layout),
            DockDropZone::OuterLeft
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(1272.0, 200.0), &buttons, &layout),
            DockDropZone::OuterRight
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(640.0, 8.0), &buttons, &layout),
            DockDropZone::OuterTop
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(640.0, 712.0), &buttons, &layout),
            DockDropZone::OuterBottom
        );

        // Inner edge strips along node border.
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(112.0, 300.0), &buttons, &layout),
            DockDropZone::Left
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(688.0, 300.0), &buttons, &layout),
            DockDropZone::Right
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(400.0, 112.0), &buttons, &layout),
            DockDropZone::Top
        );
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(400.0, 488.0), &buttons, &layout),
            DockDropZone::Bottom
        );

        // Interior falls back to Center.
        assert_eq!(
            hit_test_dock_drop_zone(Vec2::new(260.0, 200.0), &buttons, &layout),
            DockDropZone::Center
        );
    }

    // -----------------------------------------------------------------------
    // compute_dock_preview_rect / split result tests
    // -----------------------------------------------------------------------

    #[test]
    fn compute_preview_rect_all_zones_exact_math() {
        let node = Rect::from_coords(100.0, 100.0, 500.0, 300.0); // 400 x 200
        let host = Rect::from_coords(0.0, 0.0, 1000.0, 800.0); // 1000 x 800
        let mut layout = DockCompassLayout::default().with_split_ratios(0.5, 0.25);
        layout.preview_inset = 0.0;
        layout.center_preview_inset = 0.0;

        assert_eq!(
            compute_dock_preview_rect(DockDropZone::None, node, Some(host), &layout),
            Option::None
        );

        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::Center, node, Some(host), &layout).unwrap(),
            node,
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::Left, node, Some(host), &layout).unwrap(),
            Rect::from_coords(100.0, 100.0, 300.0, 300.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::Right, node, Some(host), &layout).unwrap(),
            Rect::from_coords(300.0, 100.0, 500.0, 300.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::Top, node, Some(host), &layout).unwrap(),
            Rect::from_coords(100.0, 100.0, 500.0, 200.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::Bottom, node, Some(host), &layout).unwrap(),
            Rect::from_coords(100.0, 200.0, 500.0, 300.0),
            0.001,
        );

        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::OuterLeft, node, Some(host), &layout).unwrap(),
            Rect::from_coords(0.0, 0.0, 250.0, 800.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::OuterRight, node, Some(host), &layout).unwrap(),
            Rect::from_coords(750.0, 0.0, 1000.0, 800.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::OuterTop, node, Some(host), &layout).unwrap(),
            Rect::from_coords(0.0, 0.0, 1000.0, 200.0),
            0.001,
        );
        assert_rect_approx(
            compute_dock_preview_rect(DockDropZone::OuterBottom, node, Some(host), &layout).unwrap(),
            Rect::from_coords(0.0, 600.0, 1000.0, 800.0),
            0.001,
        );
    }

    #[test]
    fn split_result_divider_and_area_partition() {
        let node = Rect::from_coords(50.0, 50.0, 450.0, 350.0);
        let mut layout = DockCompassLayout::default().with_split_ratios(0.3, 0.2);
        layout.preview_inset = 0.0;

        for z in DockDropZone::INNER_SPLITS {
            let split = compute_dock_split_result(z, node, Option::None, &layout).unwrap();
            assert!(split.has_divider());
            assert!(!split.is_outer);
            assert!(approx_eq(split.ratio_used, 0.3, 0.001));
            assert!(approx_eq(
                split.target_rect.area() + split.remaining_rect.area(),
                node.area(),
                0.01
            ));
            assert!(!split.target_rect.overlaps(split.remaining_rect));
            assert_ne!(split.divider_start, split.divider_end);
        }

        // Minimum preview extent clamping.
        let mut clamped_layout = DockCompassLayout::default().with_split_ratios(0.05, 0.05);
        clamped_layout.min_preview_extent = 50.0;
        clamped_layout.preview_inset = 0.0;
        let split = compute_dock_split_result(DockDropZone::Left, node, Option::None, &clamped_layout).unwrap();
        assert!(approx_eq(split.target_rect.width(), 50.0, 0.01));

        // Outer without explicit host falls back to node rect.
        let outer_fallback =
            compute_dock_split_result(DockDropZone::OuterLeft, node, Option::None, &layout).unwrap();
        assert!(outer_fallback.is_outer);
        assert!(approx_eq(outer_fallback.target_rect.width(), node.width() * 0.2, 0.01));
    }

    // -----------------------------------------------------------------------
    // DockPreviewAnimator tests
    // -----------------------------------------------------------------------

    #[test]
    fn animator_morphs_smoothly_and_settles() {
        let mut anim = DockPreviewAnimator::new();
        assert!(!anim.is_visible());
        assert!(anim.is_settled());

        let r_left = Rect::from_coords(0.0, 0.0, 200.0, 400.0);
        let r_right = Rect::from_coords(200.0, 0.0, 400.0, 400.0);

        anim.begin_drag(Option::None);
        anim.set_target(DockDropZone::Left, Some(r_left), true);
        // First appearance snaps rect in place rather than flying from ZERO.
        assert_rect_approx(anim.preview_rect(), r_left, 0.001);

        anim.update(1.0 / 60.0);
        assert!(anim.preview_alpha() > 0.0 && anim.preview_alpha() < 1.0);
        assert!(anim.compass_alpha() > 0.0 && anim.compass_alpha() < 1.0);
        assert!(anim.zone_alpha(DockDropZone::Left) > 0.0);
        assert!(anim.is_animating());

        // Switching zones morphs from r_left toward r_right smoothly.
        anim.set_target(DockDropZone::Right, Some(r_right), true);
        assert_eq!(anim.last_transition(), (DockDropZone::Left, DockDropZone::Right));
        anim.update(1.0 / 60.0);
        assert!(anim.preview_rect().min.x > 0.0 && anim.preview_rect().min.x < 200.0);

        for _ in 0..90 {
            anim.update(1.0 / 60.0);
        }
        assert!(anim.is_settled());
        assert_rect_approx(anim.preview_rect(), r_right, 0.001);
        assert!(approx_eq(anim.preview_alpha(), 1.0, 0.001));
        assert!(approx_eq(anim.zone_alpha(DockDropZone::Right), 1.0, 0.001));
        assert!(approx_eq(anim.zone_alpha(DockDropZone::Left), 0.0, 0.001));

        anim.end_drag();
        for _ in 0..120 {
            anim.update(1.0 / 60.0);
        }
        assert!(!anim.is_visible());
        assert!(anim.is_settled());
    }

    #[test]
    fn animator_reduced_motion_and_bad_dt() {
        let mut anim = DockPreviewAnimator::new().with_reduced_motion(true);
        let r = Rect::from_coords(10.0, 20.0, 310.0, 220.0);
        anim.step(0.016, DockDropZone::Top, Some(r), true);
        assert!(anim.is_settled());
        assert_rect_approx(anim.preview_rect(), r, 0.001);
        assert_eq!(anim.preview_alpha(), 1.0);
        assert_eq!(anim.compass_alpha(), 1.0);
        assert_eq!(anim.pulse_factor(), 1.0);

        // Non-finite / negative dt safely ignored in normal mode.
        let mut anim2 = DockPreviewAnimator::new();
        anim2.step(0.016, DockDropZone::Center, Some(r), true);
        let alpha_before = anim2.preview_alpha();
        anim2.update(f32::NAN);
        anim2.update(-1.0);
        anim2.update(0.0);
        assert_eq!(anim2.preview_alpha(), alpha_before);

        // Huge dt is clamped to MAX_ANIMATOR_DT.
        anim2.update(100.0);
        assert!(anim2.preview_alpha().is_finite() && anim2.preview_alpha() <= 1.0);
    }

    // -----------------------------------------------------------------------
    // draw_dock_preview_overlay tests
    // -----------------------------------------------------------------------

    #[test]
    fn draw_overlay_emits_valid_geometry_for_all_zones() {
        let node = Rect::from_coords(100.0, 80.0, 900.0, 580.0);
        let host = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let layout = DockCompassLayout::default();
        let theme = DockPreviewTheme::dark();
        let caps = DockNodeDropCaps::standard();
        let buttons = compute_compass_buttons(node, Some(host), &layout, &caps);

        for zone in DockDropZone::ALL {
            let mut dl = DrawList::new();
            dl.reset_for_new_frame();
            let preview = compute_dock_preview_rect(zone, node, Some(host), &layout);
            let params = DockOverlayDrawParams::new(&buttons, &layout, &theme, zone, preview);
            let report = draw_dock_preview_overlay(&mut dl, &params);

            assert_draw_list_indices_valid(&dl);
            assert_eq!(report.inner_buttons_drawn, 5);
            assert_eq!(report.outer_buttons_drawn, 4);
            assert!(report.backdrop_drawn);
            assert_eq!(report.preview_drawn, zone.is_some());
            assert_eq!(report.divider_drawn, zone.is_split());
            assert!(report.vertices_emitted > 0);
            assert!(report.indices_emitted > 0);
        }
    }

    #[test]
    fn draw_overlay_zero_alpha_emits_nothing() {
        let node = Rect::from_coords(0.0, 0.0, 600.0, 400.0);
        let layout = DockCompassLayout::default();
        let theme = DockPreviewTheme::light();
        let caps = DockNodeDropCaps::standard();
        let buttons = compute_compass_buttons(node, Option::None, &layout, &caps);

        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let mut params = DockOverlayDrawParams::new(&buttons, &layout, &theme, DockDropZone::Left, Option::None);
        params.global_alpha = 0.0;
        let report = draw_dock_preview_overlay(&mut dl, &params);

        assert!(!report.preview_drawn);
        assert_eq!(report.inner_buttons_drawn, 0);
        assert_eq!(report.outer_buttons_drawn, 0);
        assert_eq!(report.vertices_emitted, 0);
        assert_eq!(report.indices_emitted, 0);
    }

    #[test]
    fn draw_overlay_show_disabled_buttons_and_themes() {
        let node = Rect::from_coords(0.0, 0.0, 500.0, 400.0);
        let layout = DockCompassLayout::compact();
        let caps = DockNodeDropCaps::no_split();
        let buttons = compute_compass_buttons(node, Option::None, &layout, &caps);

        let themes = [
            DockPreviewTheme::dark(),
            DockPreviewTheme::light(),
            DockPreviewTheme::classic(),
            DockPreviewTheme::high_contrast(),
            DockPreviewTheme::dark().with_accent(Color::from_rgb(255, 120, 40)),
        ];

        for theme in &themes {
            let mut dl = DrawList::new();
            dl.reset_for_new_frame();
            let mut params =
                DockOverlayDrawParams::new(&buttons, &layout, theme, DockDropZone::Center, Option::None);
            params.show_disabled_buttons = true;
            let report = draw_dock_preview_overlay(&mut dl, &params);
            assert_eq!(report.inner_buttons_drawn, 5);
            assert_draw_list_indices_valid(&dl);
        }
    }

    // -----------------------------------------------------------------------
    // DockOverlayController & helper tests
    // -----------------------------------------------------------------------

    #[test]
    fn controller_full_drag_commit_and_cancel_lifecycle() {
        let node = Rect::from_coords(100.0, 100.0, 900.0, 600.0);
        let host = Rect::from_coords(0.0, 0.0, 1280.0, 720.0);
        let caps = DockNodeDropCaps::standard();
        let mut ctrl = DockOverlayController::new();
        assert!(!ctrl.is_dragging());
        assert!(!ctrl.should_draw());

        ctrl.begin_drag(Option::None);
        assert!(ctrl.is_dragging());

        let buttons = compute_compass_buttons(node, Some(host), &ctrl.layout, &caps);
        let target_pos = buttons.get(DockDropZone::Right).unwrap().center;

        let zone = ctrl.update(1.0 / 60.0, target_pos, node, Some(host), &caps);
        assert_eq!(zone, DockDropZone::Right);
        assert!(ctrl.should_draw());

        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        let rep = ctrl.draw(&mut dl);
        assert!(rep.preview_drawn);
        assert_eq!(rep.active_zone, DockDropZone::Right);
        assert_draw_list_indices_valid(&dl);

        let committed = ctrl.end_drag_commit();
        assert_eq!(committed, DockDropZone::Right);
        assert!(!ctrl.is_dragging());

        // Cancel returns nothing and clears active state.
        ctrl.begin_drag(Option::None);
        ctrl.update(1.0 / 60.0, target_pos, node, Some(host), &caps);
        ctrl.cancel_drag();
        assert!(!ctrl.is_dragging());
        assert_eq!(ctrl.end_drag_commit(), DockDropZone::None);
    }

    #[test]
    fn math_and_color_helpers_edge_cases() {
        let c = Color::from_rgba(100, 150, 200, 200);
        assert_eq!(im_col32_a(mul_alpha(c, 0.5)), 100);
        assert_eq!(im_col32_a(mul_alpha(c, 0.0)), 0);
        assert_eq!(im_col32_a(mul_alpha(c, 2.0)), 200);
        assert_eq!(im_col32_a(mul_alpha(c, f32::NAN)), 0);

        let l = lerp_color(Color::from_rgba(0, 0, 0, 0), Color::from_rgba(200, 100, 50, 250), 0.5);
        assert_eq!(l, Color::from_rgba(100, 50, 25, 125));

        let r = Rect::from_coords(10.0, 10.0, 30.0, 20.0);
        let shrunk = inset_rect_clamped(r, 100.0);
        assert!(!shrunk.is_inverted());
        assert_eq!(shrunk.min, r.center());
        assert_eq!(shrunk.max, r.center());

        assert_eq!(exp_smooth_factor(10.0, 0.0), 0.0);
        assert_eq!(exp_smooth_factor(-5.0, 0.1), 0.0);
        assert!(exp_smooth_factor(10.0, 0.1) > 0.6);
        assert!(exp_smooth_factor(10.0, 0.1) < 0.7);
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 port of `ImGuiTreeNodeFlags` and `ImGui::TreeNodeBehavior`
//! flag resolution, geometry calculation, interaction, and rendering.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    ButtonFlags, Col, Cond, DrawFlags, Id, ItemStatusFlags, Key, MouseButton, Rect, Vec2,
    find_rendered_text_end, hash_data,
};
use crate::widgets::button_behavior;

// ---------------------------------------------------------------------------
// TreeNodeFlags (ImGuiTreeNodeFlags_ + ImGuiTreeNodeFlagsPrivate_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Tree node & collapsing header flags matching Dear ImGui's
    /// `ImGuiTreeNodeFlags_` (plus internal `ImGuiTreeNodeFlagsPrivate_` bits).
    pub struct TreeNodeFlags(u32) {
        const NONE = 0;
        /// Draw as selected.
        const SELECTED = 1 << 0;
        /// Draw frame with background (e.g. for `CollapsingHeader`).
        const FRAMED = 1 << 1;
        /// Hit testing to allow subsequent widgets to overlap this one.
        const ALLOW_OVERLAP = 1 << 2;
        /// Don't do a `TreePush()` / indent when open (e.g. for `CollapsingHeader`).
        const NO_TREE_PUSH_ON_OPEN = 1 << 3;
        /// Don't automatically and temporarily open node when Logging is active.
        const NO_AUTO_OPEN_ON_LOG = 1 << 4;
        /// Default node to be open on first use.
        const DEFAULT_OPEN = 1 << 5;
        /// Open on double-click instead of simple click.
        /// If combined with [`Self::OPEN_ON_ARROW`], single-clicking the arrow
        /// or double-clicking anywhere toggles open state.
        const OPEN_ON_DOUBLE_CLICK = 1 << 6;
        /// Only open when clicking on the arrow part.
        /// If combined with [`Self::OPEN_ON_DOUBLE_CLICK`], single-clicking the
        /// arrow or double-clicking anywhere toggles open state.
        const OPEN_ON_ARROW = 1 << 7;
        /// No collapsing, no arrow (convenience flag for leaf nodes).
        const LEAF = 1 << 8;
        /// Display a bullet instead of an arrow.
        const BULLET = 1 << 9;
        /// Use `Style::frame_padding` (even for unframed nodes) to vertically
        /// align text baseline to regular framed widget height.
        const FRAME_PADDING = 1 << 10;
        /// Extend hit box to the right-most edge, even if not framed.
        const SPAN_AVAIL_WIDTH = 1 << 11;
        /// Extend hit box to the left-most and right-most edges (cover indent area).
        const SPAN_FULL_WIDTH = 1 << 12;
        /// Narrow hit box + narrow hovering highlight covering only the label text.
        const SPAN_LABEL_WIDTH = 1 << 13;
        /// Frame spans all columns of a container table (label fits current column).
        const SPAN_ALL_COLUMNS = 1 << 14;
        /// Label spans all columns of a container table.
        const LABEL_SPAN_ALL_COLUMNS = 1 << 15;
        /// Nav: left arrow jumps back to parent node.
        const NAV_LEFT_JUMPS_TO_PARENT = 1 << 17;
        /// Disable drawing hierarchy lines.
        const DRAW_LINES_NONE = 1 << 18;
        /// Draw hierarchy lines down to the bottom of the open subtree.
        const DRAW_LINES_FULL = 1 << 19;
        /// Draw hierarchy lines stopping at the last child node.
        const DRAW_LINES_TO_NODES = 1 << 20;

        /// Preset used by `CollapsingHeader` (`FRAMED | NO_TREE_PUSH_ON_OPEN | NO_AUTO_OPEN_ON_LOG`).
        const COLLAPSING_HEADER = Self::FRAMED.0
            | Self::NO_TREE_PUSH_ON_OPEN.0
            | Self::NO_AUTO_OPEN_ON_LOG.0;

        // Masks
        /// Mask of open-trigger flags (`OPEN_ON_ARROW | OPEN_ON_DOUBLE_CLICK`).
        const OPEN_ON_MASK = Self::OPEN_ON_ARROW.0 | Self::OPEN_ON_DOUBLE_CLICK.0;
        /// Mask of horizontal span flags.
        const SPAN_MASK = Self::SPAN_AVAIL_WIDTH.0
            | Self::SPAN_FULL_WIDTH.0
            | Self::SPAN_LABEL_WIDTH.0;
        /// Mask of hierarchy line drawing flags.
        const DRAW_LINES_MASK = Self::DRAW_LINES_NONE.0
            | Self::DRAW_LINES_FULL.0
            | Self::DRAW_LINES_TO_NODES.0;

        // Internal / private flags (ImGuiTreeNodeFlagsPrivate_)
        /// Clip label rendering on the right to make room for a trailing button (e.g. close X).
        const CLIP_LABEL_FOR_TRAILING_BUTTON = 1 << 28;
        /// Draw an upward-pointing arrow instead of downward when expanded.
        const UPSIDE_DOWN_ARROW = 1 << 29;
    }
}

impl TreeNodeFlags {
    #[inline]
    pub const fn is_framed(self) -> bool {
        self.contains(Self::FRAMED)
    }

    #[inline]
    pub const fn is_leaf(self) -> bool {
        self.contains(Self::LEAF)
    }

    #[inline]
    pub const fn is_bullet(self) -> bool {
        self.contains(Self::BULLET)
    }

    #[inline]
    pub const fn is_selected(self) -> bool {
        self.contains(Self::SELECTED)
    }

    #[inline]
    pub const fn open_on_arrow(self) -> bool {
        self.contains(Self::OPEN_ON_ARROW)
    }

    #[inline]
    pub const fn open_on_double_click(self) -> bool {
        self.contains(Self::OPEN_ON_DOUBLE_CLICK)
    }

    #[inline]
    pub const fn span_avail_width(self) -> bool {
        self.contains(Self::SPAN_AVAIL_WIDTH)
    }

    #[inline]
    pub const fn span_full_width(self) -> bool {
        self.contains(Self::SPAN_FULL_WIDTH)
    }

    #[inline]
    pub const fn span_label_width(self) -> bool {
        self.contains(Self::SPAN_LABEL_WIDTH)
    }

    #[inline]
    pub const fn no_tree_push_on_open(self) -> bool {
        self.contains(Self::NO_TREE_PUSH_ON_OPEN)
    }
}

// ---------------------------------------------------------------------------
// Pure flag resolution & layout geometry
// ---------------------------------------------------------------------------

/// Resolved behavioral flags produced from a [`TreeNodeFlags`] bitmask,
/// mirroring the boolean decisions at the top of Dear ImGui's
/// `ImGui::TreeNodeBehavior`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TreeNodeResolution {
    pub is_leaf: bool,
    pub display_frame: bool,
    pub draw_bullet: bool,
    pub draw_arrow: bool,
    pub use_frame_padding: bool,
    pub open_on_arrow: bool,
    pub open_on_double_click: bool,
    pub no_tree_push_on_open: bool,
    pub span_avail_width: bool,
    pub span_full_width: bool,
    pub span_label_width: bool,
    pub is_selected: bool,
    pub allow_overlap: bool,
    pub clip_label_for_trailing_button: bool,
    pub upside_down_arrow: bool,
}

/// Resolves a raw [`TreeNodeFlags`] bitmask into explicit behavioral flags,
/// matching Dear ImGui's precedence rules:
///
/// - `FRAMED` forces `frame_padding` and spans available width unless
///   `SPAN_FULL_WIDTH` is also specified (overriding `SPAN_LABEL_WIDTH`).
/// - `BULLET` draws a bullet even if `LEAF` is set.
/// - `LEAF` suppresses the collapsing arrow and disables click toggling.
/// - Neither `BULLET` nor `LEAF` draws the collapsing arrow.
#[inline]
pub const fn resolve_tree_node_flags(flags: TreeNodeFlags) -> TreeNodeResolution {
    let is_leaf = flags.contains(TreeNodeFlags::LEAF);
    let display_frame = flags.contains(TreeNodeFlags::FRAMED);
    let draw_bullet = flags.contains(TreeNodeFlags::BULLET);
    let draw_arrow = !draw_bullet && !is_leaf;
    let use_frame_padding = display_frame || flags.contains(TreeNodeFlags::FRAME_PADDING);
    let open_on_arrow = !is_leaf && flags.contains(TreeNodeFlags::OPEN_ON_ARROW);
    let open_on_double_click = !is_leaf && flags.contains(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK);
    let no_tree_push_on_open = flags.contains(TreeNodeFlags::NO_TREE_PUSH_ON_OPEN);
    let span_full_width = flags.contains(TreeNodeFlags::SPAN_FULL_WIDTH);
    let span_avail_width = !span_full_width
        && (display_frame || flags.contains(TreeNodeFlags::SPAN_AVAIL_WIDTH));
    let span_label_width = !display_frame && !span_full_width && !span_avail_width;

    TreeNodeResolution {
        is_leaf,
        display_frame,
        draw_bullet,
        draw_arrow,
        use_frame_padding,
        open_on_arrow,
        open_on_double_click,
        no_tree_push_on_open,
        span_avail_width,
        span_full_width,
        span_label_width,
        is_selected: flags.contains(TreeNodeFlags::SELECTED),
        allow_overlap: flags.contains(TreeNodeFlags::ALLOW_OVERLAP),
        clip_label_for_trailing_button: flags
            .contains(TreeNodeFlags::CLIP_LABEL_FOR_TRAILING_BUTTON),
        upside_down_arrow: flags.contains(TreeNodeFlags::UPSIDE_DOWN_ARROW),
    }
}

/// Evaluates whether a mouse activation should toggle a tree node's open state,
/// matching Dear ImGui's `OPEN_ON_ARROW` / `OPEN_ON_DOUBLE_CLICK` / `LEAF` rules:
///
/// - `LEAF`: never toggles.
/// - Neither `OPEN_ON_ARROW` nor `OPEN_ON_DOUBLE_CLICK`: any click toggles.
/// - `OPEN_ON_ARROW` only: only a click over the arrow region toggles.
/// - `OPEN_ON_DOUBLE_CLICK` only: only a double-click anywhere in the hit box toggles.
/// - Both set: single-click on the arrow OR double-click anywhere toggles.
#[inline]
pub const fn should_toggle_tree_node(
    flags: TreeNodeFlags,
    is_mouse_x_over_arrow: bool,
    is_double_clicked: bool,
) -> bool {
    let res = resolve_tree_node_flags(flags);
    if res.is_leaf {
        return false;
    }
    if !res.open_on_arrow && !res.open_on_double_click {
        return true;
    }
    if res.open_on_arrow && is_mouse_x_over_arrow {
        return true;
    }
    if res.open_on_double_click && is_double_clicked {
        return true;
    }
    false
}

/// Computed rectangles and anchor positions for a tree node row.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TreeNodeLayout {
    pub frame_bb: Rect,
    pub interact_bb: Rect,
    pub text_pos: Vec2,
    pub glyph_center: Vec2,
    pub arrow_hit_x1: f32,
    pub arrow_hit_x2: f32,
    pub text_offset_x: f32,
    pub padding: Vec2,
}

/// Computes `frame_bb`, `interact_bb`, label position, glyph center, and arrow
/// hit-test interval for a tree node (`ImGui::TreeNodeBehavior` geometry).
pub fn compute_tree_node_layout(
    flags: TreeNodeFlags,
    cursor_pos: Vec2,
    work_rect: Rect,
    scroll_x: f32,
    font_size: f32,
    frame_padding: Vec2,
    label_size: Vec2,
) -> TreeNodeLayout {
    let res = resolve_tree_node_flags(flags);
    let padding = if res.use_frame_padding {
        frame_padding
    } else {
        Vec2::new(frame_padding.x, 0.0)
    };
    let frame_height = (label_size.y.max(font_size) + padding.y * 2.0).max(font_size);
    let text_offset_x = font_size
        + if res.display_frame {
            padding.x * 3.0
        } else {
            padding.x * 2.0
        };

    let min_x = if res.span_full_width {
        work_rect.min.x - scroll_x
    } else {
        cursor_pos.x
    };
    let label_end_x = (cursor_pos.x + text_offset_x + label_size.x + padding.x)
        .max(cursor_pos.x + text_offset_x);
    let max_x = if res.span_full_width || res.span_avail_width {
        work_rect.max.x.max(min_x + text_offset_x)
    } else {
        label_end_x
    };

    let frame_bb = Rect::from_coords(min_x, cursor_pos.y, max_x, cursor_pos.y + frame_height);
    let interact_bb = frame_bb;

    let text_pos = Vec2::new(cursor_pos.x + text_offset_x, cursor_pos.y + padding.y);
    let glyph_center = Vec2::new(
        cursor_pos.x + padding.x + font_size * 0.4,
        frame_bb.center().y,
    );
    let arrow_hit_x1 = cursor_pos.x - padding.x;
    let arrow_hit_x2 = text_pos.x;

    TreeNodeLayout {
        frame_bb,
        interact_bb,
        text_pos,
        glyph_center,
        arrow_hit_x1,
        arrow_hit_x2,
        text_offset_x,
        padding,
    }
}

// ---------------------------------------------------------------------------
// Next-open state & TreeNodeBehavior
// ---------------------------------------------------------------------------

/// Resolves and updates the open state for tree node `id`, honoring
/// `Context::set_next_item_open` and [`TreeNodeFlags::DEFAULT_OPEN`]
/// (`ImGui::TreeNodeUpdateNextOpen`).
///
/// Must be called **before** `Context::item_add` because `item_add` clears
/// `Context::next_item_data`.
pub fn tree_node_update_next_open(ctx: &mut Context, id: Id, flags: TreeNodeFlags) -> bool {
    if flags.contains(TreeNodeFlags::LEAF) {
        return true;
    }

    let has_open = ctx.next_item_data.has_open;
    let open_val = ctx.next_item_data.open_val;
    let open_cond = ctx.next_item_data.open_cond;

    let win = ctx.current_window_mut();
    let stored = win.state_storage.get_int(id, -1);
    let mut is_open = if stored != -1 {
        stored != 0
    } else {
        flags.contains(TreeNodeFlags::DEFAULT_OPEN)
    };

    if has_open {
        let should_apply = open_cond.is_empty()
            || open_cond.contains(Cond::ALWAYS)
            || (open_cond.contains(Cond::FIRST_USE_EVER) && stored == -1)
            || (open_cond.contains(Cond::ONCE) && stored == -1)
            || (open_cond.contains(Cond::APPEARING) && win.appearing);
        if should_apply {
            is_open = open_val;
            win.state_storage.set_int(id, i32::from(is_open));
        }
    }

    is_open
}

/// Core tree node widget behavior matching Dear ImGui's `ImGui::TreeNodeBehavior`.
///
/// Returns `true` when the node is open. Unless [`TreeNodeFlags::NO_TREE_PUSH_ON_OPEN`]
/// is set, callers must pair a `true` return value with [`crate::widgets::tree_pop`].
#[inline]
pub fn tree_node_behavior(ctx: &mut Context, id: Id, flags: TreeNodeFlags, label: &str) -> bool {
    tree_node_behavior_impl(ctx, id, flags, label, false)
}

fn tree_node_behavior_impl(
    ctx: &mut Context,
    id: Id,
    flags: TreeNodeFlags,
    label: &str,
    block_interaction: bool,
) -> bool {
    let (skip_items, cursor_pos, work_rect, scroll_x, dl_idx) = {
        let win = ctx.current_window();
        (
            win.skip_items,
            win.dc.cursor_pos,
            win.work_rect,
            win.scroll.x,
            win.draw_list_idx,
        )
    };
    if skip_items {
        return false;
    }

    let res = resolve_tree_node_flags(flags);
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let font_size = ctx.fonts.font_size;
    let frame_padding = ctx.style.frame_padding;
    let layout = compute_tree_node_layout(
        flags,
        cursor_pos,
        work_rect,
        scroll_x,
        font_size,
        frame_padding,
        label_size,
    );

    // Read next_item_data.has_open before item_add() clears it.
    let mut is_open = tree_node_update_next_open(ctx, id, flags);

    ctx.item_size(layout.interact_bb.size(), layout.padding.y);
    if !ctx.item_add(layout.interact_bb, id) {
        if is_open && !res.no_tree_push_on_open {
            push_tree_scope(ctx, id);
        }
        return is_open;
    }

    let (pressed, hovered, held) = if block_interaction {
        (false, false, false)
    } else {
        let mut button_flags = if res.open_on_double_click {
            // Fire on mouse-down so double-click toggles once immediately and
            // does not toggle a second time on mouse-release.
            ButtonFlags::PRESSED_ON_CLICK | ButtonFlags::PRESSED_ON_DOUBLE_CLICK
        } else {
            ButtonFlags::PRESSED_ON_CLICK_RELEASE
        };
        if res.allow_overlap {
            button_flags.insert(ButtonFlags::ALLOW_OVERLAP);
        }
        button_behavior(ctx, layout.interact_bb, id, button_flags)
    };

    let mut toggled = false;
    if pressed && !res.is_leaf {
        let btn_idx = MouseButton::Left.index();
        let is_double_clicked = ctx.io.mouse_double_clicked[btn_idx];
        let is_mouse_activation = ctx.io.mouse_clicked[btn_idx] || ctx.io.mouse_released[btn_idx];
        if is_mouse_activation {
            let click_x = if ctx.io.mouse_clicked[btn_idx] {
                ctx.io.mouse_pos.x
            } else {
                ctx.io.mouse_clicked_pos[btn_idx].x
            };
            let is_mouse_x_over_arrow =
                click_x >= layout.arrow_hit_x1 && click_x < layout.arrow_hit_x2;
            toggled = should_toggle_tree_node(flags, is_mouse_x_over_arrow, is_double_clicked);
        } else {
            // Keyboard Enter / Space activation from button_behavior.
            toggled = true;
        }
    }

    // Keyboard Left / Right arrow expand & collapse when focused via Tab nav.
    if !toggled
        && !res.is_leaf
        && !ctx.is_disabled()
        && !ctx.io.want_text_input
        && ctx.nav_cursor_visible
        && ctx.nav_id == id
        && ctx.current_window_idx == ctx.nav_window_idx
        && ((is_open && ctx.io.is_key_pressed(Key::LeftArrow, false))
            || (!is_open && ctx.io.is_key_pressed(Key::RightArrow, false)))
    {
        toggled = true;
    }

    if toggled {
        is_open = !is_open;
        ctx.current_window_mut()
            .state_storage
            .set_int(id, i32::from(is_open));
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::TOGGLED_OPEN);
    }
    if is_open {
        ctx.last_item_data
            .status_flags
            .insert(ItemStatusFlags::OPEN);
    }

    // Background rendering.
    let text_col = ctx.get_color_u32(Col::Text);
    if res.display_frame {
        let bg_col = ctx.get_color_u32(if held && hovered {
            Col::HeaderActive
        } else if hovered || res.is_selected {
            Col::HeaderHovered
        } else {
            Col::Header
        });
        let rounding = ctx.style.frame_rounding;
        let border = ctx.style.frame_border_size;
        let border_col = ctx.get_color_u32(Col::Border);
        let dl = &mut ctx.draw_lists[dl_idx];
        dl.add_rect_filled_ex(
            layout.frame_bb.min,
            layout.frame_bb.max,
            bg_col,
            rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        if border > 0.0 {
            dl.add_rect_ex(
                layout.frame_bb.min,
                layout.frame_bb.max,
                border_col,
                rounding,
                DrawFlags::ROUND_CORNERS_ALL,
                border,
            );
        }
    } else if hovered || res.is_selected {
        let bg_col = ctx.get_color_u32(if held && hovered {
            Col::HeaderActive
        } else if hovered {
            Col::HeaderHovered
        } else {
            Col::Header
        });
        ctx.draw_lists[dl_idx].add_rect_filled(layout.interact_bb.min, layout.interact_bb.max, bg_col);
    }

    // Leading glyph (bullet or arrow).
    let c = layout.glyph_center;
    if res.draw_bullet {
        let bullet_r = (font_size * 0.20).max(2.0);
        ctx.draw_lists[dl_idx].add_circle_filled(c, bullet_r, text_col);
    } else if res.draw_arrow {
        let r = font_size * 0.25;
        if is_open {
            if res.upside_down_arrow {
                ctx.draw_lists[dl_idx].add_triangle_filled(
                    Vec2::new(c.x - r, c.y + r * 0.6),
                    Vec2::new(c.x + r, c.y + r * 0.6),
                    Vec2::new(c.x, c.y - r),
                    text_col,
                );
            } else {
                ctx.draw_lists[dl_idx].add_triangle_filled(
                    Vec2::new(c.x - r, c.y - r * 0.6),
                    Vec2::new(c.x + r, c.y - r * 0.6),
                    Vec2::new(c.x, c.y + r),
                    text_col,
                );
            }
        } else {
            ctx.draw_lists[dl_idx].add_triangle_filled(
                Vec2::new(c.x - r * 0.6, c.y - r),
                Vec2::new(c.x + r, c.y),
                Vec2::new(c.x - r * 0.6, c.y + r),
                text_col,
            );
        }
    }

    // Label text (optionally clipped for a trailing close button).
    if res.clip_label_for_trailing_button {
        let clip_max_x = (layout.frame_bb.max.x - layout.frame_bb.height()).max(layout.text_pos.x);
        ctx.draw_lists[dl_idx].push_clip_rect(
            Vec2::new(layout.frame_bb.min.x, layout.frame_bb.min.y),
            Vec2::new(clip_max_x, layout.frame_bb.max.y),
            true,
        );
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, layout.text_pos, text_col, visible);
        ctx.draw_lists[dl_idx].pop_clip_rect();
    } else {
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, layout.text_pos, text_col, visible);
    }

    if is_open && !res.no_tree_push_on_open {
        push_tree_scope(ctx, id);
    }
    is_open
}

#[inline]
fn push_tree_scope(ctx: &mut Context, id: Id) {
    let win = ctx.current_window_mut();
    win.id_stack.push(id);
    win.dc.tree_depth += 1;
    ctx.indent(0.0);
}

// ---------------------------------------------------------------------------
// Public _ex convenience entry points
// ---------------------------------------------------------------------------

/// Tree node with full [`TreeNodeFlags`] control (`ImGui::TreeNodeEx`).
#[inline]
pub fn tree_node_ex(ctx: &mut Context, label: &str, flags: TreeNodeFlags) -> bool {
    let id = ctx.current_window().get_id_str(label);
    tree_node_behavior(ctx, id, flags, label)
}

/// Tree node identified by an explicit string ID (`ImGui::TreeNodeEx(str_id, flags, label)`).
#[inline]
pub fn tree_node_with_id_ex(
    ctx: &mut Context,
    str_id: &str,
    flags: TreeNodeFlags,
    label: &str,
) -> bool {
    let id = ctx.current_window().get_id_str(str_id);
    tree_node_behavior(ctx, id, flags, label)
}

/// Tree node identified by an explicit integer ID (`ImGui::TreeNodeEx(int_id, flags, label)`).
#[inline]
pub fn tree_node_with_int_id_ex(
    ctx: &mut Context,
    int_id: i32,
    flags: TreeNodeFlags,
    label: &str,
) -> bool {
    let id = ctx.current_window().get_id_int(int_id);
    tree_node_behavior(ctx, id, flags, label)
}

/// Collapsing header with full [`TreeNodeFlags`] control (`ImGui::CollapsingHeader`).
#[inline]
pub fn collapsing_header_with_flags(
    ctx: &mut Context,
    label: &str,
    flags: TreeNodeFlags,
) -> bool {
    let id = ctx.current_window().get_id_str(label);
    tree_node_behavior(ctx, id, flags | TreeNodeFlags::COLLAPSING_HEADER, label)
}

/// Closable collapsing header with full [`TreeNodeFlags`] control
/// (`ImGui::CollapsingHeader` with `p_open` and flags).
pub fn collapsing_header_with_flags_ex(
    ctx: &mut Context,
    label: &str,
    p_open: &mut bool,
    flags: TreeNodeFlags,
) -> bool {
    if !*p_open {
        return false;
    }

    let (skip_items, cursor_pos, work_rect, scroll_x, id, dl_idx) = {
        let win = ctx.current_window();
        (
            win.skip_items,
            win.dc.cursor_pos,
            win.work_rect,
            win.scroll.x,
            win.get_id_str(label),
            win.draw_list_idx,
        )
    };
    if skip_items {
        return false;
    }

    let full_flags =
        flags | TreeNodeFlags::COLLAPSING_HEADER | TreeNodeFlags::CLIP_LABEL_FOR_TRAILING_BUTTON;
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let font_size = ctx.fonts.font_size;
    let layout = compute_tree_node_layout(
        full_flags,
        cursor_pos,
        work_rect,
        scroll_x,
        font_size,
        ctx.style.frame_padding,
        label_size,
    );

    // Test the trailing close button before the header toggle so clicks do not fight.
    let h = layout.frame_bb.height();
    let close_id = hash_data(b"#CLOSE", id.raw());
    let close_bb = Rect::from_coords(
        layout.frame_bb.max.x - h,
        layout.frame_bb.min.y,
        layout.frame_bb.max.x,
        layout.frame_bb.max.y,
    );
    let (close_pressed, close_hovered, close_held) =
        button_behavior(ctx, close_bb, close_id, ButtonFlags::NONE);
    if close_pressed {
        *p_open = false;
        return false;
    }

    let is_open =
        tree_node_behavior_impl(ctx, id, full_flags, label, close_hovered || close_held);

    let text_col = ctx.get_color_u32(Col::Text);
    let cc = Vec2::new(layout.frame_bb.max.x - h * 0.5, layout.frame_bb.center().y);
    if close_hovered || close_held {
        let circ_col = ctx.get_color_u32(if close_held {
            Col::ButtonActive
        } else {
            Col::ButtonHovered
        });
        ctx.draw_lists[dl_idx].add_circle_filled_ex(cc, h * 0.36, circ_col, 12);
    }
    let cross_r = (font_size * 0.25).max(3.0);
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(cc.x - cross_r, cc.y - cross_r),
        Vec2::new(cc.x + cross_r, cc.y + cross_r),
        text_col,
        1.2,
    );
    ctx.draw_lists[dl_idx].add_line(
        Vec2::new(cc.x + cross_r, cc.y - cross_r),
        Vec2::new(cc.x - cross_r, cc.y + cross_r),
        text_col,
        1.2,
    );

    is_open
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widgets::tree_pop;

    fn begin_test_window(ctx: &mut Context) {
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(320.0, 240.0), Cond::ALWAYS);
        ctx.begin("TreeTest");
    }

    fn click_at(ctx: &mut Context, pos: Vec2, f: impl Fn(&mut Context)) {
        ctx.add_mouse_pos_event(pos.x, pos.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        begin_test_window(ctx);
        f(ctx);
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_button_event(MouseButton::Left, false);
        begin_test_window(ctx);
        f(ctx);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn flag_bit_values_and_presets_match_dear_imgui() {
        assert_eq!(TreeNodeFlags::NONE.bits(), 0);
        assert_eq!(TreeNodeFlags::SELECTED.bits(), 1 << 0);
        assert_eq!(TreeNodeFlags::FRAMED.bits(), 1 << 1);
        assert_eq!(TreeNodeFlags::ALLOW_OVERLAP.bits(), 1 << 2);
        assert_eq!(TreeNodeFlags::NO_TREE_PUSH_ON_OPEN.bits(), 1 << 3);
        assert_eq!(TreeNodeFlags::NO_AUTO_OPEN_ON_LOG.bits(), 1 << 4);
        assert_eq!(TreeNodeFlags::DEFAULT_OPEN.bits(), 1 << 5);
        assert_eq!(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK.bits(), 1 << 6);
        assert_eq!(TreeNodeFlags::OPEN_ON_ARROW.bits(), 1 << 7);
        assert_eq!(TreeNodeFlags::LEAF.bits(), 1 << 8);
        assert_eq!(TreeNodeFlags::BULLET.bits(), 1 << 9);
        assert_eq!(TreeNodeFlags::FRAME_PADDING.bits(), 1 << 10);
        assert_eq!(TreeNodeFlags::SPAN_AVAIL_WIDTH.bits(), 1 << 11);
        assert_eq!(TreeNodeFlags::SPAN_FULL_WIDTH.bits(), 1 << 12);
        assert_eq!(TreeNodeFlags::SPAN_LABEL_WIDTH.bits(), 1 << 13);
        assert_eq!(TreeNodeFlags::SPAN_ALL_COLUMNS.bits(), 1 << 14);
        assert_eq!(TreeNodeFlags::LABEL_SPAN_ALL_COLUMNS.bits(), 1 << 15);
        assert_eq!(TreeNodeFlags::NAV_LEFT_JUMPS_TO_PARENT.bits(), 1 << 17);
        assert_eq!(TreeNodeFlags::DRAW_LINES_NONE.bits(), 1 << 18);
        assert_eq!(TreeNodeFlags::DRAW_LINES_FULL.bits(), 1 << 19);
        assert_eq!(TreeNodeFlags::DRAW_LINES_TO_NODES.bits(), 1 << 20);
        assert_eq!(
            TreeNodeFlags::COLLAPSING_HEADER,
            TreeNodeFlags::FRAMED
                | TreeNodeFlags::NO_TREE_PUSH_ON_OPEN
                | TreeNodeFlags::NO_AUTO_OPEN_ON_LOG
        );
    }

    #[test]
    fn resolve_flags_precedence_rules() {
        let framed = resolve_tree_node_flags(TreeNodeFlags::FRAMED | TreeNodeFlags::SPAN_LABEL_WIDTH);
        assert!(framed.display_frame);
        assert!(framed.use_frame_padding);
        assert!(framed.span_avail_width);
        assert!(!framed.span_label_width);
        assert!(framed.draw_arrow);
        assert!(!framed.draw_bullet);

        let full = resolve_tree_node_flags(TreeNodeFlags::FRAMED | TreeNodeFlags::SPAN_FULL_WIDTH);
        assert!(full.span_full_width);
        assert!(!full.span_avail_width);

        let leaf_bullet = resolve_tree_node_flags(TreeNodeFlags::LEAF | TreeNodeFlags::BULLET);
        assert!(leaf_bullet.is_leaf);
        assert!(leaf_bullet.draw_bullet);
        assert!(!leaf_bullet.draw_arrow);
        assert!(!leaf_bullet.open_on_arrow);
        assert!(!leaf_bullet.open_on_double_click);

        let plain_leaf = resolve_tree_node_flags(
            TreeNodeFlags::LEAF | TreeNodeFlags::OPEN_ON_ARROW | TreeNodeFlags::OPEN_ON_DOUBLE_CLICK,
        );
        assert!(plain_leaf.is_leaf);
        assert!(!plain_leaf.draw_arrow);
        assert!(!plain_leaf.draw_bullet);
        assert!(!plain_leaf.open_on_arrow);
        assert!(!plain_leaf.open_on_double_click);
    }

    #[test]
    fn should_toggle_matrix_matches_imgui_semantics() {
        // Default: any click toggles.
        assert!(should_toggle_tree_node(TreeNodeFlags::NONE, false, false));
        assert!(should_toggle_tree_node(TreeNodeFlags::NONE, true, false));

        // OPEN_ON_ARROW only: arrow click toggles, label click does not.
        assert!(should_toggle_tree_node(TreeNodeFlags::OPEN_ON_ARROW, true, false));
        assert!(!should_toggle_tree_node(TreeNodeFlags::OPEN_ON_ARROW, false, false));
        assert!(!should_toggle_tree_node(TreeNodeFlags::OPEN_ON_ARROW, false, true));

        // OPEN_ON_DOUBLE_CLICK only: double click toggles, single click does not.
        assert!(!should_toggle_tree_node(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK, false, false));
        assert!(!should_toggle_tree_node(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK, true, false));
        assert!(should_toggle_tree_node(TreeNodeFlags::OPEN_ON_DOUBLE_CLICK, false, true));

        // Both set: single click on arrow OR double click anywhere toggles.
        let both = TreeNodeFlags::OPEN_ON_ARROW | TreeNodeFlags::OPEN_ON_DOUBLE_CLICK;
        assert!(should_toggle_tree_node(both, true, false));
        assert!(!should_toggle_tree_node(both, false, false));
        assert!(should_toggle_tree_node(both, false, true));

        // LEAF never toggles regardless of flags.
        assert!(!should_toggle_tree_node(TreeNodeFlags::LEAF, true, true));
        assert!(!should_toggle_tree_node(TreeNodeFlags::LEAF | both, true, true));
    }

    #[test]
    fn layout_span_avail_and_full_width() {
        let work_rect = Rect::from_coords(10.0, 20.0, 310.0, 220.0);
        let cursor = Vec2::new(50.0, 40.0);
        let fp = Vec2::new(4.0, 3.0);
        let label_sz = Vec2::new(40.0, 14.0);

        let narrow = compute_tree_node_layout(
            TreeNodeFlags::SPAN_LABEL_WIDTH,
            cursor,
            work_rect,
            0.0,
            14.0,
            fp,
            label_sz,
        );
        let avail = compute_tree_node_layout(
            TreeNodeFlags::SPAN_AVAIL_WIDTH,
            cursor,
            work_rect,
            0.0,
            14.0,
            fp,
            label_sz,
        );
        let full = compute_tree_node_layout(
            TreeNodeFlags::SPAN_FULL_WIDTH,
            cursor,
            work_rect,
            0.0,
            14.0,
            fp,
            label_sz,
        );

        assert!(narrow.frame_bb.max.x < avail.frame_bb.max.x);
        assert_eq!(avail.frame_bb.min.x, cursor.x);
        assert_eq!(avail.frame_bb.max.x, work_rect.max.x);
        assert_eq!(full.frame_bb.min.x, work_rect.min.x);
        assert_eq!(full.frame_bb.max.x, work_rect.max.x);
        // Text remains indented even for SPAN_FULL_WIDTH.
        assert_eq!(full.text_pos.x, avail.text_pos.x);
        assert_eq!(narrow.padding.y, 0.0);

        let framed = compute_tree_node_layout(
            TreeNodeFlags::FRAMED,
            cursor,
            work_rect,
            0.0,
            14.0,
            fp,
            label_sz,
        );
        assert_eq!(framed.padding.y, fp.y);
        assert_eq!(framed.frame_bb.max.x, work_rect.max.x);
    }

    #[test]
    fn open_on_arrow_ignores_label_click_and_toggles_on_arrow() {
        let mut ctx = Context::new();
        let flags = TreeNodeFlags::OPEN_ON_ARROW | TreeNodeFlags::SPAN_AVAIL_WIDTH;

        begin_test_window(&mut ctx);
        let open0 = tree_node_ex(&mut ctx, "Node", flags);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();
        assert!(!open0);

        // Click far right on the label / available width -> must NOT open.
        click_at(&mut ctx, Vec2::new(bb.max.x - 10.0, bb.center().y), |c| {
            let open = tree_node_ex(c, "Node", flags);
            assert!(!open);
        });

        // Click on the arrow region near left edge -> must open.
        click_at(&mut ctx, Vec2::new(bb.min.x + 8.0, bb.center().y), |c| {
            if tree_node_ex(c, "Node", flags) {
                tree_pop(c);
            }
        });

        begin_test_window(&mut ctx);
        let open_after = tree_node_ex(&mut ctx, "Node", flags);
        assert!(open_after);
        assert!(ctx.last_item_data.status_flags.contains(ItemStatusFlags::OPEN));
        tree_pop(&mut ctx);
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn open_on_double_click_requires_second_click() {
        let mut ctx = Context::new();
        let flags = TreeNodeFlags::OPEN_ON_DOUBLE_CLICK | TreeNodeFlags::NO_TREE_PUSH_ON_OPEN;

        begin_test_window(&mut ctx);
        assert!(!tree_node_ex(&mut ctx, "Dbl", flags));
        let bb = ctx.last_item_data.rect;
        let hit = Vec2::new(bb.max.x - 6.0, bb.center().y);
        ctx.end();
        ctx.end_frame();

        // Single click must not open.
        click_at(&mut ctx, hit, |c| {
            let _ = tree_node_ex(c, "Dbl", flags);
        });
        begin_test_window(&mut ctx);
        assert!(!tree_node_ex(&mut ctx, "Dbl", flags));
        ctx.end();
        ctx.end_frame();

        // Immediate second click inside double-click window toggles open once.
        click_at(&mut ctx, hit, |c| {
            let _ = tree_node_ex(c, "Dbl", flags);
        });
        begin_test_window(&mut ctx);
        assert!(tree_node_ex(&mut ctx, "Dbl", flags));
        ctx.end();
        ctx.end_frame();
    }

    #[test]
    fn set_next_item_open_applies_before_item_add_clears_data() {
        let mut ctx = Context::new();
        begin_test_window(&mut ctx);
        ctx.set_next_item_open(true, Cond::ONCE);
        let open = tree_node_ex(&mut ctx, "Forced", TreeNodeFlags::NO_TREE_PUSH_ON_OPEN);
        assert!(open);
        ctx.end();
        ctx.end_frame();

        // Cond::ONCE must not override stored state on subsequent frames.
        begin_test_window(&mut ctx);
        ctx.set_next_item_open(false, Cond::ONCE);
        assert!(tree_node_ex(&mut ctx, "Forced", TreeNodeFlags::NO_TREE_PUSH_ON_OPEN));
        // Cond::ALWAYS must override stored state immediately.
        ctx.set_next_item_open(false, Cond::ALWAYS);
        assert!(!tree_node_ex(&mut ctx, "Forced", TreeNodeFlags::NO_TREE_PUSH_ON_OPEN));
        ctx.end();
        ctx.end_frame();
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Idiomatic Rust closure-scoped UI wrapper around [`Context`].
//!
//! [`Ui`] provides balanced begin/end helpers for windows, child regions,
//! tree nodes, tables, menus, tabs, ID scopes, style color overrides, and
//! tooltips, along with convenient forwarding methods for common widgets.

use crate::context::Context;
use crate::tables::{
    TableFlags, begin_table_ex, end_table, table_headers_row, table_next_column, table_next_row,
    table_setup_column,
};
use crate::tabs_menus::{
    begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu, end_menu_bar, end_tab_bar,
    end_tab_item, menu_item,
};
use crate::types::{Col, Color, HoveredFlags, InputTextFlags, MouseButton, Vec2, Vec4, WindowFlags};
use crate::widgets::{
    begin_combo, begin_tooltip, bullet_text, button, checkbox, collapsing_header, color_edit3,
    color_edit4, drag_float, drag_int, end_combo, end_tooltip, input_float, input_int, input_text,
    input_text_hint, input_text_multiline, progress_bar, radio_button, selectable, separator,
    set_tooltip, slider_float, slider_int, small_button, text, text_colored, text_disabled,
    text_wrapped, tree_node, tree_pop,
};

/// Ergonomic borrowed wrapper over a [`Context`] for a single UI frame.
///
/// Use the closure-scoped helpers (such as [`Ui::window`], [`Ui::table`], and
/// [`Ui::id_scope`]) to guarantee balanced begin/end and push/pop pairs.
pub struct Ui<'ctx> {
    ctx: &'ctx mut Context,
}

impl<'ctx> Ui<'ctx> {
    /// Creates a new [`Ui`] borrowing `ctx` for the duration of the wrapper.
    #[inline]
    pub fn new(ctx: &'ctx mut Context) -> Self {
        Self { ctx }
    }

    /// Returns a shared reference to the underlying [`Context`].
    #[inline]
    pub fn context(&self) -> &Context {
        self.ctx
    }

    /// Returns a mutable reference to the underlying [`Context`].
    #[inline]
    pub fn context_mut(&mut self) -> &mut Context {
        self.ctx
    }

    // -----------------------------------------------------------------------
    // Closure-scoped containers & state guards
    // -----------------------------------------------------------------------

    /// Submits a window named `name` and runs `f` if the window is expanded.
    ///
    /// Always pairs `begin` with `end`.
    #[inline]
    pub fn window<R>(&mut self, name: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        self.window_ex(name, None, WindowFlags::NONE, f)
    }

    /// Submits a window with optional close button state and flags, running `f`
    /// if the window is expanded.
    ///
    /// Always pairs `begin_ex` with `end`.
    pub fn window_ex<R>(
        &mut self,
        name: &str,
        open: Option<&mut bool>,
        flags: WindowFlags,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> Option<R> {
        let visible = self.ctx.begin_ex(name, open, flags);
        let result = if visible {
            let mut inner = Ui { ctx: self.ctx };
            Some(f(&mut inner))
        } else {
            None
        };
        self.ctx.end();
        result
    }

    /// Submits a child region inside the current window and runs `f` if visible.
    ///
    /// Always pairs `begin_child` with `end_child`.
    pub fn child<R>(
        &mut self,
        str_id: &str,
        size_arg: Vec2,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> Option<R> {
        let visible = self.ctx.begin_child(str_id, size_arg);
        let result = if visible {
            let mut inner = Ui { ctx: self.ctx };
            Some(f(&mut inner))
        } else {
            None
        };
        self.ctx.end_child();
        result
    }

    /// Submits a tree node and runs `f` while it is open.
    ///
    /// Pairs `tree_node` with `tree_pop` when the node opens.
    pub fn tree_node<R>(&mut self, label: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        if tree_node(self.ctx, label) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            tree_pop(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Submits a table with `columns` columns and runs `f` if the table begins.
    ///
    /// Pairs `begin_table_ex` with `end_table` when `begin_table_ex` succeeds.
    pub fn table<R>(
        &mut self,
        str_id: &str,
        columns: usize,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> Option<R> {
        if begin_table_ex(self.ctx, str_id, columns, TableFlags::NONE, Vec2::ZERO, 0.0) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            end_table(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Submits a menu bar inside a window created with [`WindowFlags::MENU_BAR`]
    /// and runs `f` if active.
    ///
    /// Pairs `begin_menu_bar` with `end_menu_bar` when active.
    pub fn menu_bar<R>(&mut self, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        if begin_menu_bar(self.ctx) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            end_menu_bar(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Submits a dropdown menu inside a menu bar and runs `f` if open.
    ///
    /// Pairs `begin_menu` with `end_menu` when open.
    pub fn menu<R>(&mut self, label: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        if begin_menu(self.ctx, label) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            end_menu(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Submits a tab bar strip and runs `f` if active.
    ///
    /// Pairs `begin_tab_bar` with `end_tab_bar` when active.
    pub fn tab_bar<R>(&mut self, str_id: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        if begin_tab_bar(self.ctx, str_id) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            end_tab_bar(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Submits a tab item inside a tab bar and runs `f` if selected.
    ///
    /// Pairs `begin_tab_item` with `end_tab_item` when selected.
    pub fn tab_item<R>(&mut self, label: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        if begin_tab_item(self.ctx, label) {
            let mut inner = Ui { ctx: self.ctx };
            let result = f(&mut inner);
            end_tab_item(self.ctx);
            Some(result)
        } else {
            None
        }
    }

    /// Pushes a string ID onto the ID stack for the duration of `f`.
    ///
    /// Always pairs `push_id_str` with `pop_id`.
    pub fn id_scope<R>(&mut self, label: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> R {
        self.ctx.push_id_str(label);
        let mut inner = Ui { ctx: self.ctx };
        let result = f(&mut inner);
        self.ctx.pop_id();
        result
    }

    /// Temporarily overrides a style color for the duration of `f`.
    ///
    /// Always pairs `push_style_color` with `pop_style_color(1)`.
    pub fn style_color<R>(
        &mut self,
        col: Col,
        color: Vec4,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> R {
        self.ctx.push_style_color(col, color);
        let mut inner = Ui { ctx: self.ctx };
        let result = f(&mut inner);
        self.ctx.pop_style_color(1);
        result
    }

    /// Begins a floating tooltip window and runs `f` if visible.
    ///
    /// Always pairs `begin_tooltip` with `end_tooltip`.
    pub fn tooltip<R>(&mut self, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        let visible = begin_tooltip(self.ctx);
        let result = if visible {
            let mut inner = Ui { ctx: self.ctx };
            Some(f(&mut inner))
        } else {
            None
        };
        end_tooltip(self.ctx);
        result
    }

    /// Shows a dropdown with `preview` as its current value and runs `f` while open.
    ///
    /// Pairs `begin_combo` with `end_combo` when open.
    pub fn combo<R>(
        &mut self,
        label: &str,
        preview: &str,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> Option<R> {
        begin_combo(self.ctx, label, preview).then(|| {
            let result = f(&mut Ui { ctx: self.ctx });
            end_combo(self.ctx);
            result
        })
    }

    /// Dropdown over a list of labels. Returns `true` when `current` changes.
    pub fn combo_items<S: AsRef<str>>(
        &mut self,
        label: &str,
        current: &mut usize,
        items: &[S],
    ) -> bool {
        let preview = items.get(*current).map_or("", AsRef::as_ref);
        let mut picked = None;
        self.combo(label, preview, |ui| {
            for (i, item) in items.iter().enumerate() {
                ui.context_mut().push_id_int(i as i32);
                if ui.selectable(item.as_ref(), i == *current) {
                    picked = Some(i);
                    ui.close_current_popup();
                }
                ui.context_mut().pop_id();
            }
        });
        match picked {
            Some(i) if i != *current => {
                *current = i;
                true
            }
            _ => false,
        }
    }

    /// Requests that the popup or modal named `str_id` opens.
    ///
    /// Call it from the same ID scope as the matching [`Ui::popup`] or [`Ui::modal`].
    #[inline]
    pub fn open_popup(&mut self, str_id: &str) {
        self.ctx.open_popup(str_id);
    }

    /// Closes the popup currently being submitted.
    #[inline]
    pub fn close_current_popup(&mut self) {
        self.ctx.close_current_popup();
    }

    /// Runs `f` inside the popup named `str_id` while it is open.
    ///
    /// Pairs `begin_popup` with `end_popup` when open.
    pub fn popup<R>(&mut self, str_id: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        self.ctx.begin_popup(str_id).then(|| {
            let result = f(&mut Ui { ctx: self.ctx });
            self.ctx.end_popup();
            result
        })
    }

    /// Runs `f` inside the modal named `name` while it is open.
    ///
    /// Passing `open` adds a close button; setting it to `false` closes the modal.
    pub fn modal<R>(
        &mut self,
        name: &str,
        open: Option<&mut bool>,
        f: impl FnOnce(&mut Ui<'_>) -> R,
    ) -> Option<R> {
        self.ctx
            .begin_popup_modal(name, open, WindowFlags::NONE)
            .then(|| {
                let result = f(&mut Ui { ctx: self.ctx });
                self.ctx.end_popup();
                result
            })
    }

    /// Runs `f` inside a context menu opened by right-clicking the previous item.
    pub fn context_menu<R>(&mut self, str_id: &str, f: impl FnOnce(&mut Ui<'_>) -> R) -> Option<R> {
        self.ctx.begin_popup_context_item(Some(str_id)).then(|| {
            let result = f(&mut Ui { ctx: self.ctx });
            self.ctx.end_popup();
            result
        })
    }

    /// Lays out everything submitted by `f` as a single item.
    pub fn group<R>(&mut self, f: impl FnOnce(&mut Ui<'_>) -> R) -> R {
        self.ctx.begin_group();
        let result = f(&mut Ui { ctx: self.ctx });
        self.ctx.end_group();
        result
    }

    /// Dims widgets submitted by `f` and blocks their interaction when `disabled`.
    pub fn disabled<R>(&mut self, disabled: bool, f: impl FnOnce(&mut Ui<'_>) -> R) -> R {
        self.ctx.begin_disabled(disabled);
        let result = f(&mut Ui { ctx: self.ctx });
        self.ctx.end_disabled();
        result
    }

    /// Indents everything submitted by `f` by one style step.
    pub fn indented<R>(&mut self, f: impl FnOnce(&mut Ui<'_>) -> R) -> R {
        self.ctx.indent(0.0);
        let result = f(&mut Ui { ctx: self.ctx });
        self.ctx.unindent(0.0);
        result
    }

    // -----------------------------------------------------------------------
    // Layout
    // -----------------------------------------------------------------------

    /// Places the next item on the same line as the previous one.
    #[inline]
    pub fn same_line(&mut self) {
        self.ctx.same_line();
    }

    /// Adds a small vertical gap.
    #[inline]
    pub fn spacing(&mut self) {
        self.ctx.spacing();
    }

    /// Reserves empty space of `size`.
    #[inline]
    pub fn dummy(&mut self, size: Vec2) {
        self.ctx.dummy(size);
    }

    /// Sets the width of the next item only.
    #[inline]
    pub fn set_next_item_width(&mut self, width: f32) {
        self.ctx.set_next_item_width(width);
    }

    /// Returns the space left in the current content region.
    #[inline]
    pub fn available_size(&self) -> Vec2 {
        self.ctx.get_content_region_avail()
    }

    // -----------------------------------------------------------------------
    // Tables and menus
    // -----------------------------------------------------------------------

    /// Declares the next table column; call before the first row.
    #[inline]
    pub fn table_column(&mut self, label: &str) {
        table_setup_column(self.ctx, label);
    }

    /// Submits a header row built from the declared columns.
    #[inline]
    pub fn table_headers(&mut self) {
        table_headers_row(self.ctx);
    }

    /// Starts a new table row.
    #[inline]
    pub fn table_next_row(&mut self) {
        table_next_row(self.ctx);
    }

    /// Moves to the next table cell and returns whether it is visible.
    #[inline]
    pub fn table_next_column(&mut self) -> bool {
        table_next_column(self.ctx)
    }

    /// Displays a menu entry and returns `true` when it is activated.
    #[inline]
    pub fn menu_item(&mut self, label: &str) -> bool {
        menu_item(self.ctx, label, false)
    }

    // -----------------------------------------------------------------------
    // Previous item queries
    // -----------------------------------------------------------------------

    /// Whether the mouse is over the previous item.
    #[inline]
    pub fn is_item_hovered(&self) -> bool {
        self.ctx.is_item_hovered(HoveredFlags::NONE)
    }

    /// Whether the previous item was just clicked with the left button.
    #[inline]
    pub fn is_item_clicked(&self) -> bool {
        self.ctx.is_item_clicked(MouseButton::Left)
    }

    /// Whether the previous item is held or being edited.
    #[inline]
    pub fn is_item_active(&self) -> bool {
        self.ctx.is_item_active()
    }

    /// Whether the previous item was just released after its value changed.
    /// This is the right moment to record an undo step.
    #[inline]
    pub fn is_item_deactivated_after_edit(&self) -> bool {
        self.ctx.is_item_deactivated_after_edit()
    }

    /// Shows `tip` while the previous item is hovered.
    pub fn item_tooltip(&mut self, tip: &str) {
        if self.is_item_hovered() {
            set_tooltip(self.ctx, tip);
        }
    }

    // -----------------------------------------------------------------------
    // Widget forwarding methods
    // -----------------------------------------------------------------------

    /// Displays unformatted text.
    #[inline]
    pub fn text(&mut self, label: &str) {
        text(self.ctx, label);
    }

    /// Displays a clickable button and returns `true` when pressed.
    #[inline]
    pub fn button(&mut self, label: &str) -> bool {
        button(self.ctx, label)
    }

    /// Displays a boolean checkbox and returns `true` when toggled.
    #[inline]
    pub fn checkbox(&mut self, label: &str, v: &mut bool) -> bool {
        checkbox(self.ctx, label, v)
    }

    /// Displays a floating-point slider and returns `true` when changed.
    #[inline]
    pub fn slider_float(&mut self, label: &str, v: &mut f32, v_min: f32, v_max: f32) -> bool {
        slider_float(self.ctx, label, v, v_min, v_max)
    }

    /// Displays an integer slider and returns `true` when changed.
    #[inline]
    pub fn slider_int(&mut self, label: &str, v: &mut i32, v_min: i32, v_max: i32) -> bool {
        slider_int(self.ctx, label, v, v_min, v_max)
    }

    /// Displays a draggable floating-point input and returns `true` when changed.
    #[inline]
    pub fn drag_float(
        &mut self,
        label: &str,
        v: &mut f32,
        v_speed: f32,
        v_min: f32,
        v_max: f32,
    ) -> bool {
        drag_float(self.ctx, label, v, v_speed, v_min, v_max)
    }

    /// Displays a single-line text input box and returns `true` when modified.
    #[inline]
    pub fn input_text(&mut self, label: &str, buf: &mut String, max_len: usize) -> bool {
        input_text(self.ctx, label, buf, max_len)
    }

    /// Displays a horizontal progress bar for `fraction` in `[0.0, 1.0]`.
    #[inline]
    pub fn progress_bar(&mut self, fraction: f32) {
        progress_bar(self.ctx, fraction);
    }

    /// Displays a selectable row item and returns `true` when clicked.
    #[inline]
    pub fn selectable(&mut self, label: &str, selected: bool) -> bool {
        selectable(self.ctx, label, selected)
    }

    /// Displays a horizontal separator line.
    #[inline]
    pub fn separator(&mut self) {
        separator(self.ctx);
    }

    /// Displays a collapsing header and returns `true` while expanded.
    #[inline]
    pub fn collapsing_header(&mut self, label: &str) -> bool {
        collapsing_header(self.ctx, label)
    }

    /// Displays text in `color`.
    #[inline]
    pub fn text_colored(&mut self, color: Vec4, label: &str) {
        text_colored(self.ctx, Color::from_vec4(color).to_u32(), label);
    }

    /// Displays dimmed text.
    #[inline]
    pub fn text_disabled(&mut self, label: &str) {
        text_disabled(self.ctx, label);
    }

    /// Displays text wrapped to the width of the content region.
    #[inline]
    pub fn text_wrapped(&mut self, label: &str) {
        text_wrapped(self.ctx, label);
    }

    /// Displays text preceded by a bullet.
    #[inline]
    pub fn bullet_text(&mut self, label: &str) {
        bullet_text(self.ctx, label);
    }

    /// Displays a button without vertical padding.
    #[inline]
    pub fn small_button(&mut self, label: &str) -> bool {
        small_button(self.ctx, label)
    }

    /// Displays a radio button selecting `option`. Returns `true` when `value` changes.
    pub fn radio_button<T: PartialEq>(&mut self, label: &str, value: &mut T, option: T) -> bool {
        let selected = *value == option;
        let changed = radio_button(self.ctx, label, selected) && !selected;
        if changed {
            *value = option;
        }
        changed
    }

    /// Displays a draggable integer input and returns `true` when changed.
    #[inline]
    pub fn drag_int(
        &mut self,
        label: &str,
        v: &mut i32,
        v_speed: f32,
        v_min: i32,
        v_max: i32,
    ) -> bool {
        drag_int(self.ctx, label, v, v_speed, v_min, v_max)
    }

    /// Displays an integer input with step buttons and returns `true` when changed.
    #[inline]
    pub fn input_int(&mut self, label: &str, v: &mut i32, step: i32) -> bool {
        input_int(self.ctx, label, v, step)
    }

    /// Displays a floating-point input with step buttons and returns `true` when changed.
    #[inline]
    pub fn input_float(&mut self, label: &str, v: &mut f32, step: f32) -> bool {
        input_float(self.ctx, label, v, step)
    }

    /// Displays a text input showing `hint` while empty.
    #[inline]
    pub fn input_text_hint(
        &mut self,
        label: &str,
        hint: &str,
        buf: &mut String,
        max_len: usize,
    ) -> bool {
        input_text_hint(self.ctx, label, hint, buf, max_len)
    }

    /// Displays a multi-line text input of `size`.
    #[inline]
    pub fn input_text_multiline(
        &mut self,
        label: &str,
        buf: &mut String,
        size: Vec2,
        max_len: usize,
    ) -> bool {
        input_text_multiline(self.ctx, label, buf, size, max_len, InputTextFlags::NONE)
    }

    /// Displays an RGB color editor and returns `true` when changed.
    #[inline]
    pub fn color_edit3(&mut self, label: &str, col: &mut [f32; 3]) -> bool {
        color_edit3(self.ctx, label, col)
    }

    /// Displays an RGBA color editor and returns `true` when changed.
    #[inline]
    pub fn color_edit4(&mut self, label: &str, col: &mut [f32; 4]) -> bool {
        color_edit4(self.ctx, label, col)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx
    }

    #[test]
    fn window_and_window_ex_balance_and_return_value() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        let mut ui = Ui::new(&mut ctx);

        let res = ui.window("Main", |ui| {
            ui.text("hello");
            42
        });
        assert_eq!(res, Some(42));

        let mut open = true;
        let res_ex = ui.window_ex("Tool", Some(&mut open), WindowFlags::NO_RESIZE, |ui| {
            ui.button("Ok")
        });
        assert_eq!(res_ex, Some(false));
        assert!(open);

        ctx.end_frame();
    }

    #[test]
    fn child_and_tree_node_and_tooltip_balance() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        let mut ui = Ui::new(&mut ctx);

        let out = ui.window("Container", |ui| {
            let child_res = ui.child("scroll_area", Vec2::new(200.0, 100.0), |ui| {
                ui.text("inside child");
                7
            });
            assert_eq!(child_res, Some(7));
            assert_eq!(ui.context().child_stack_depth(), 0);

            // Closed tree node must not panic or unbalance tree_depth.
            let tree_res = ui.tree_node("Root", |ui| {
                ui.text("leaf");
            });
            assert!(tree_res.is_none());

            let tip_res = ui.tooltip(|ui| {
                ui.text("tip");
                "ok"
            });
            assert_eq!(tip_res, Some("ok"));
        });
        assert!(out.is_some());

        ctx.end_frame();
    }

    #[test]
    fn table_menu_and_tabs_balance() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        let mut ui = Ui::new(&mut ctx);

        ui.window_ex("MenuWin", None, WindowFlags::MENU_BAR, |ui| {
            let bar = ui.menu_bar(|ui| {
                let _ = ui.menu("File", |ui| {
                    let _ = ui.menu_item("Open");
                });
                1
            });
            assert_eq!(bar, Some(1));

            // 0 columns fails begin_table_ex and returns None cleanly.
            let bad_table = ui.table("empty", 0, |_ui| 99);
            assert_eq!(bad_table, None);

            let good_table = ui.table("items", 2, |ui| {
                ui.table_next_row();
                ui.table_next_column();
                ui.text("A");
                ui.table_next_column();
                ui.text("B");
                2
            });
            assert_eq!(good_table, Some(2));

            let tabs = ui.tab_bar("tabs", |ui| {
                let _ = ui.tab_item("One", |ui| {
                    ui.text("tab 1");
                });
                let _ = ui.tab_item("Two", |ui| {
                    ui.text("tab 2");
                });
                3
            });
            assert_eq!(tabs, Some(3));
        });

        // Without MENU_BAR flag, menu_bar returns None.
        ui.window("NoMenuWin", |ui| {
            assert_eq!(ui.menu_bar(|_ui| 1), None);
        });

        ctx.end_frame();
    }

    #[test]
    fn id_scope_and_style_color_restore_state() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        let mut ui = Ui::new(&mut ctx);

        let orig_text = ui.context().style.colors[Col::Text as usize];
        let custom = Vec4::new(1.0, 0.0, 0.5, 1.0);

        ui.window("Scopes", |ui| {
            let id_a = ui.id_scope("scope_a", |ui| ui.context().get_id_str("item"));
            let id_b = ui.id_scope("scope_b", |ui| ui.context().get_id_str("item"));
            assert_ne!(id_a, id_b);

            let inside = ui.style_color(Col::Text, custom, |ui| {
                ui.text("colored");
                ui.context().style.colors[Col::Text as usize]
            });
            assert_eq!(inside, custom);
            assert_eq!(ui.context().style.colors[Col::Text as usize], orig_text);
        });

        ctx.end_frame();
    }

    #[test]
    fn widget_forwarding_methods_smoke() {
        let mut ctx = make_ctx();
        ctx.new_frame();
        let mut ui = Ui::new(&mut ctx);

        ui.window("Widgets", |ui| {
            ui.text("label");
            let _ = ui.button("btn");
            let mut flag = false;
            let _ = ui.checkbox("chk", &mut flag);
            let mut f = 0.5;
            let _ = ui.slider_float("sf", &mut f, 0.0, 1.0);
            let mut i = 5;
            let _ = ui.slider_int("si", &mut i, 0, 10);
            let _ = ui.drag_float("df", &mut f, 0.1, 0.0, 1.0);
            let mut buf = String::from("abc");
            let _ = ui.input_text("it", &mut buf, 32);
            ui.progress_bar(0.75);
            let _ = ui.selectable("sel", false);
            ui.separator();
            let _ = ui.collapsing_header("hdr");
        });

        ctx.end_frame();
    }

    /// Submits a frame and returns the centers of the items pushed by `f`.
    fn frame(ctx: &mut Context, f: impl FnOnce(&mut Ui<'_>, &mut Vec<Vec2>)) -> Vec<Vec2> {
        let mut centers = Vec::new();
        ctx.new_frame();
        Ui::new(ctx).window("Win", |ui| f(ui, &mut centers));
        ctx.render();
        centers
    }

    fn center(ui: &Ui<'_>) -> Vec2 {
        ui.context().last_item_data.rect.center()
    }

    fn click(ctx: &mut Context, at: Vec2) {
        ctx.add_mouse_pos_event(at.x, at.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_mouse_button_event(MouseButton::Left, false);
    }

    #[test]
    fn combo_items_and_radio_button_report_changes_once() {
        let mut ctx = make_ctx();
        let (mut current, mut mode) = (0_usize, 'a');
        let (mut combo_changes, mut radio_changes) = (0, 0);
        let mut step = |ctx: &mut Context| {
            let r = frame(ctx, |ui, out| {
                // Duplicate labels must still be individually selectable.
                combo_changes += usize::from(ui.combo_items("Pick", &mut current, &["x", "x", "z"]));
                out.push(center(ui));
                radio_changes += usize::from(ui.radio_button("B", &mut mode, 'b'));
                out.push(center(ui));
            });
            (r, current, mode, combo_changes, radio_changes)
        };
        let (c, ..) = step(&mut ctx);
        click(&mut ctx, c[1]);
        for _ in 0..3 {
            step(&mut ctx);
        }
        assert_eq!(step(&mut ctx).2, 'b');

        click(&mut ctx, Vec2::new(c[0].x - 20.0, c[0].y));
        for _ in 0..3 {
            step(&mut ctx);
        }
        let popup = ctx
            .windows
            .iter()
            .find(|w| w.active && w.flags.contains(WindowFlags::POPUP))
            .expect("combo popup is open");
        let second_row =
            popup.work_rect.min + Vec2::new(5.0, ctx.fonts.font_size * 1.5 + ctx.style.item_spacing.y);
        click(&mut ctx, second_row);
        for _ in 0..3 {
            step(&mut ctx);
        }
        let (_, current, _, combo_changes, radio_changes) = step(&mut ctx);
        assert_eq!((current, combo_changes, radio_changes), (1, 1, 1));
        assert!(ctx.open_popup_stack.is_empty());
    }

    #[test]
    fn scoped_popups_groups_and_disabled_stay_balanced() {
        let mut ctx = make_ctx();
        for i in 0..3 {
            frame(&mut ctx, |ui, _| {
                if i == 0 {
                    ui.open_popup("menu");
                }
                assert_eq!(ui.popup("menu", |ui| ui.menu_item("Copy")), Some(false));
                assert!(ui.popup("never", |_| ()).is_none());
                assert!(ui.modal("never", None, |_| ()).is_none());
                ui.group(|ui| ui.text("a"));
                ui.same_line();
                ui.disabled(true, |ui| {
                    assert!(ui.context().is_disabled());
                    ui.button("no");
                });
                assert!(!ui.context().is_disabled());
                ui.indented(|ui| ui.text_wrapped("wrapped"));
                ui.item_tooltip("tip");
                ui.table("t", 2, |ui| {
                    ui.table_column("A");
                    ui.table_column("B");
                    ui.table_headers();
                    ui.table_next_row();
                    ui.table_next_column();
                    ui.text("cell");
                });
            });
        }
    }
}

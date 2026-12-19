// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Idiomatic Rust closure-scoped UI wrapper around [`Context`].
//!
//! [`Ui`] provides balanced begin/end helpers for windows, child regions,
//! tree nodes, tables, menus, tabs, ID scopes, style color overrides, and
//! tooltips, along with convenient forwarding methods for common widgets.

use crate::context::Context;
use crate::tables::{TableFlags, begin_table_ex, end_table};
use crate::tabs_menus::{
    begin_menu, begin_menu_bar, begin_tab_bar, begin_tab_item, end_menu, end_menu_bar, end_tab_bar,
    end_tab_item,
};
use crate::types::{Col, Vec2, Vec4, WindowFlags};
use crate::widgets::{
    begin_tooltip, button, checkbox, collapsing_header, drag_float, end_tooltip, input_text,
    progress_bar, selectable, separator, slider_float, slider_int, text, tree_node, tree_pop,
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{table_next_column, table_next_row};
    use crate::tabs_menus::menu_item;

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
                    let _ = menu_item(ui.context_mut(), "Open", false);
                });
                1
            });
            assert_eq!(bar, Some(1));

            // 0 columns fails begin_table_ex and returns None cleanly.
            let bad_table = ui.table("empty", 0, |_ui| 99);
            assert_eq!(bad_table, None);

            let good_table = ui.table("items", 2, |ui| {
                table_next_row(ui.context_mut());
                table_next_column(ui.context_mut());
                ui.text("A");
                table_next_column(ui.context_mut());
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
}

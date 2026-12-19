// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Extended C-ABI bindings for RimGui widgets, menus, tabs, combos, and tooltips.
//!
//! # Safety Contract
//! All `extern "C"` entry points accept nullable `ctx` handles created by
//! [`crate::rimgui_create_context`]. Non-null C string pointers must point to valid
//! NUL-terminated UTF-8 strings for the duration of the call. Non-null slice pointers
//! (`values`) must be valid for reads of `values_len` elements, and non-null output
//! pointers (`bool*`, `i32*`, `f32*`, `[f32; 2]*`, `[f32; 3]*`, `[f32; 4]*`) must be
//! properly aligned and writable.

use core::ffi::c_char;
use core::slice;

use rimgui::{
    Direction, Vec2, arrow_button, begin_combo, begin_item_tooltip, begin_list_box, begin_menu,
    begin_menu_bar, begin_tab_bar, begin_tab_item, begin_tooltip, bullet_text,
    collapsing_header_closable, color_button, color_edit3, color_edit4, color_picker3,
    color_picker4, drag_float2, drag_float3, end_combo, end_list_box, end_menu, end_menu_bar,
    end_tab_bar, end_tab_item, end_tooltip, input_float, input_int, menu_item, plot_histogram,
    plot_lines, progress_bar_ex, selectable_ex, set_tooltip, slider_float2, slider_float3,
    text_wrapped, tree_node_ex,
};

use crate::{RimGuiContext, RimGuiVec2, cstr_to_str};

#[inline]
fn direction_from_i32(dir: i32) -> Direction {
    match dir {
        0 => Direction::Left,
        1 => Direction::Right,
        2 => Direction::Up,
        3 => Direction::Down,
        _ => Direction::None,
    }
}

#[inline]
unsafe fn cstr_to_opt_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { cstr_to_str(ptr) })
    }
}

// ---------------------------------------------------------------------------
// Color Widgets
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_color_button(
    ctx: *mut RimGuiContext,
    desc_id: *const c_char,
    col: *const [f32; 4],
    size: RimGuiVec2,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { col.as_ref() }) {
        (Some(c), Some(rgba)) => color_button(
            &mut c.0,
            unsafe { cstr_to_str(desc_id) },
            *rgba,
            Vec2::new(size.x, size.y),
        ),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_color_edit3(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    col: *mut [f32; 3],
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { col.as_mut() }) {
        (Some(c), Some(rgb)) => color_edit3(&mut c.0, unsafe { cstr_to_str(label) }, rgb),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_color_edit4(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    col: *mut [f32; 4],
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { col.as_mut() }) {
        (Some(c), Some(rgba)) => color_edit4(&mut c.0, unsafe { cstr_to_str(label) }, rgba),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_color_picker3(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    col: *mut [f32; 3],
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { col.as_mut() }) {
        (Some(c), Some(rgb)) => color_picker3(&mut c.0, unsafe { cstr_to_str(label) }, rgb),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_color_picker4(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    col: *mut [f32; 4],
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { col.as_mut() }) {
        (Some(c), Some(rgba)) => color_picker4(&mut c.0, unsafe { cstr_to_str(label) }, rgba),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Multi-Component Drags & Sliders
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_drag_float2(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut [f32; 2],
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            drag_float2(&mut c.0, unsafe { cstr_to_str(label) }, val, v_speed, v_min, v_max)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_drag_float3(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut [f32; 3],
    v_speed: f32,
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            drag_float3(&mut c.0, unsafe { cstr_to_str(label) }, val, v_speed, v_min, v_max)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_slider_float2(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut [f32; 2],
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            slider_float2(&mut c.0, unsafe { cstr_to_str(label) }, val, v_min, v_max)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_slider_float3(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut [f32; 3],
    v_min: f32,
    v_max: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => {
            slider_float3(&mut c.0, unsafe { cstr_to_str(label) }, val, v_min, v_max)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Scalar Inputs
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_input_int(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut i32,
    step: i32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => input_int(&mut c.0, unsafe { cstr_to_str(label) }, val, step),
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_input_float(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    v: *mut f32,
    step: f32,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { v.as_mut() }) {
        (Some(c), Some(val)) => input_float(&mut c.0, unsafe { cstr_to_str(label) }, val, step),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Plots
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_plot_lines(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    values: *const f32,
    values_len: usize,
    overlay_text: *const c_char,
    scale_min: f32,
    scale_max: f32,
    graph_size: RimGuiVec2,
) {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return;
    };
    let data = if values.is_null() || values_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(values, values_len) }
    };
    plot_lines(
        &mut c.0,
        unsafe { cstr_to_str(label) },
        data,
        unsafe { cstr_to_opt_str(overlay_text) },
        scale_min,
        scale_max,
        Vec2::new(graph_size.x, graph_size.y),
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_plot_histogram(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    values: *const f32,
    values_len: usize,
    overlay_text: *const c_char,
    scale_min: f32,
    scale_max: f32,
    graph_size: RimGuiVec2,
) {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return;
    };
    let data = if values.is_null() || values_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(values, values_len) }
    };
    plot_histogram(
        &mut c.0,
        unsafe { cstr_to_str(label) },
        data,
        unsafe { cstr_to_opt_str(overlay_text) },
        scale_min,
        scale_max,
        Vec2::new(graph_size.x, graph_size.y),
    );
}

// ---------------------------------------------------------------------------
// Extended Basic Widgets
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_arrow_button(
    ctx: *mut RimGuiContext,
    str_id: *const c_char,
    dir: i32,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => arrow_button(&mut c.0, unsafe { cstr_to_str(str_id) }, direction_from_i32(dir)),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_bullet_text(ctx: *mut RimGuiContext, label: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        bullet_text(&mut c.0, unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_text_wrapped(ctx: *mut RimGuiContext, label: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        text_wrapped(&mut c.0, unsafe { cstr_to_str(label) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_progress_bar_ex(
    ctx: *mut RimGuiContext,
    fraction: f32,
    size: RimGuiVec2,
    overlay: *const c_char,
) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        progress_bar_ex(
            &mut c.0,
            fraction,
            Vec2::new(size.x, size.y),
            unsafe { cstr_to_opt_str(overlay) },
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_selectable_ex(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    selected: bool,
    size: RimGuiVec2,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => selectable_ex(
            &mut c.0,
            unsafe { cstr_to_str(label) },
            selected,
            Vec2::new(size.x, size.y),
        ),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_collapsing_header_closable(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    p_open: *mut bool,
    default_open: bool,
) -> bool {
    match (unsafe { ctx.as_mut() }, unsafe { p_open.as_mut() }) {
        (Some(c), Some(open)) => {
            collapsing_header_closable(&mut c.0, unsafe { cstr_to_str(label) }, open, default_open)
        }
        _ => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_tree_node_ex(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    default_open: bool,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => tree_node_ex(&mut c.0, unsafe { cstr_to_str(label) }, default_open),
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Combos & List Boxes
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_combo(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    preview_value: *const c_char,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_combo(
            &mut c.0,
            unsafe { cstr_to_str(label) },
            unsafe { cstr_to_str(preview_value) },
        ),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_combo(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_combo(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_list_box(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    size: RimGuiVec2,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_list_box(
            &mut c.0,
            unsafe { cstr_to_str(label) },
            Vec2::new(size.x, size.y),
        ),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_list_box(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_list_box(&mut c.0);
    }
}

// ---------------------------------------------------------------------------
// Tooltips
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_tooltip(ctx: *mut RimGuiContext) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_tooltip(&mut c.0),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_tooltip(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_tooltip(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_item_tooltip(ctx: *mut RimGuiContext) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_item_tooltip(&mut c.0),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_set_tooltip(ctx: *mut RimGuiContext, tip: *const c_char) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        set_tooltip(&mut c.0, unsafe { cstr_to_str(tip) });
    }
}

// ---------------------------------------------------------------------------
// Menus
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_menu_bar(ctx: *mut RimGuiContext) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_menu_bar(&mut c.0),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_menu_bar(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_menu_bar(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_menu(ctx: *mut RimGuiContext, label: *const c_char) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_menu(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_menu(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_menu(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_menu_item(
    ctx: *mut RimGuiContext,
    label: *const c_char,
    selected: bool,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => menu_item(&mut c.0, unsafe { cstr_to_str(label) }, selected),
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_tab_bar(
    ctx: *mut RimGuiContext,
    str_id: *const c_char,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_tab_bar(&mut c.0, unsafe { cstr_to_str(str_id) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_tab_bar(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_tab_bar(&mut c.0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_begin_tab_item(
    ctx: *mut RimGuiContext,
    label: *const c_char,
) -> bool {
    match unsafe { ctx.as_mut() } {
        Some(c) => begin_tab_item(&mut c.0, unsafe { cstr_to_str(label) }),
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rimgui_end_tab_item(ctx: *mut RimGuiContext) {
    if let Some(c) = unsafe { ctx.as_mut() } {
        end_tab_item(&mut c.0);
    }
}

#[cfg(test)]
mod tests {
    use core::ptr;

    use rimgui::WindowFlags;

    use super::*;
    use crate::{
        rimgui_begin_ex, rimgui_build_builtin_font_atlas, rimgui_create_context,
        rimgui_destroy_context, rimgui_end, rimgui_free_font_texture, rimgui_new_frame,
        rimgui_render, rimgui_set_display_size, rimgui_set_next_window_pos,
        rimgui_set_next_window_size, rimgui_text, rimgui_tree_pop,
    };

    #[test]
    fn extended_null_safety() {
        unsafe {
            assert!(!rimgui_color_button(
                ptr::null_mut(),
                c"cb".as_ptr(),
                ptr::null(),
                RimGuiVec2::default(),
            ));
            assert!(!rimgui_color_edit3(ptr::null_mut(), c"c3".as_ptr(), ptr::null_mut()));
            assert!(!rimgui_color_edit4(ptr::null_mut(), c"c4".as_ptr(), ptr::null_mut()));
            assert!(!rimgui_color_picker3(ptr::null_mut(), c"p3".as_ptr(), ptr::null_mut()));
            assert!(!rimgui_color_picker4(ptr::null_mut(), c"p4".as_ptr(), ptr::null_mut()));

            assert!(!rimgui_drag_float2(
                ptr::null_mut(),
                c"d2".as_ptr(),
                ptr::null_mut(),
                0.1,
                0.0,
                1.0,
            ));
            assert!(!rimgui_drag_float3(
                ptr::null_mut(),
                c"d3".as_ptr(),
                ptr::null_mut(),
                0.1,
                0.0,
                1.0,
            ));
            assert!(!rimgui_slider_float2(
                ptr::null_mut(),
                c"s2".as_ptr(),
                ptr::null_mut(),
                0.0,
                1.0,
            ));
            assert!(!rimgui_slider_float3(
                ptr::null_mut(),
                c"s3".as_ptr(),
                ptr::null_mut(),
                0.0,
                1.0,
            ));

            assert!(!rimgui_input_int(ptr::null_mut(), c"ii".as_ptr(), ptr::null_mut(), 1));
            assert!(!rimgui_input_float(ptr::null_mut(), c"if".as_ptr(), ptr::null_mut(), 0.1));

            rimgui_plot_lines(
                ptr::null_mut(),
                c"pl".as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                0.0,
                1.0,
                RimGuiVec2::default(),
            );
            rimgui_plot_histogram(
                ptr::null_mut(),
                c"ph".as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                0.0,
                1.0,
                RimGuiVec2::default(),
            );

            assert!(!rimgui_arrow_button(ptr::null_mut(), c"ab".as_ptr(), 0));
            rimgui_bullet_text(ptr::null_mut(), c"bt".as_ptr());
            rimgui_text_wrapped(ptr::null_mut(), c"tw".as_ptr());
            rimgui_progress_bar_ex(ptr::null_mut(), 0.5, RimGuiVec2::default(), ptr::null());
            assert!(!rimgui_selectable_ex(
                ptr::null_mut(),
                c"se".as_ptr(),
                false,
                RimGuiVec2::default(),
            ));
            assert!(!rimgui_collapsing_header_closable(
                ptr::null_mut(),
                c"ch".as_ptr(),
                ptr::null_mut(),
                true,
            ));
            assert!(!rimgui_tree_node_ex(ptr::null_mut(), c"tn".as_ptr(), true));

            assert!(!rimgui_begin_combo(ptr::null_mut(), c"co".as_ptr(), c"a".as_ptr()));
            rimgui_end_combo(ptr::null_mut());
            assert!(!rimgui_begin_list_box(
                ptr::null_mut(),
                c"lb".as_ptr(),
                RimGuiVec2::default(),
            ));
            rimgui_end_list_box(ptr::null_mut());

            assert!(!rimgui_begin_tooltip(ptr::null_mut()));
            rimgui_end_tooltip(ptr::null_mut());
            assert!(!rimgui_begin_item_tooltip(ptr::null_mut()));
            rimgui_set_tooltip(ptr::null_mut(), c"tip".as_ptr());

            assert!(!rimgui_begin_menu_bar(ptr::null_mut()));
            rimgui_end_menu_bar(ptr::null_mut());
            assert!(!rimgui_begin_menu(ptr::null_mut(), c"m".as_ptr()));
            rimgui_end_menu(ptr::null_mut());
            assert!(!rimgui_menu_item(ptr::null_mut(), c"mi".as_ptr(), false));

            assert!(!rimgui_begin_tab_bar(ptr::null_mut(), c"tb".as_ptr()));
            rimgui_end_tab_bar(ptr::null_mut());
            assert!(!rimgui_begin_tab_item(ptr::null_mut(), c"ti".as_ptr()));
            rimgui_end_tab_item(ptr::null_mut());
        }
    }

    #[test]
    fn extended_widgets_render_frame() {
        unsafe {
            let ctx = rimgui_create_context();
            assert!(!ctx.is_null());
            let tex = rimgui_build_builtin_font_atlas(ctx, 1);

            rimgui_set_display_size(ctx, 1024.0, 768.0);
            rimgui_new_frame(ctx);
            rimgui_set_next_window_pos(ctx, RimGuiVec2 { x: 16.0, y: 16.0 }, 0);
            rimgui_set_next_window_size(ctx, RimGuiVec2 { x: 640.0, y: 560.0 }, 0);

            assert!(rimgui_begin_ex(
                ctx,
                c"Extended".as_ptr(),
                ptr::null_mut(),
                WindowFlags::MENU_BAR.bits(),
            ));

            if rimgui_begin_menu_bar(ctx) {
                if rimgui_begin_menu(ctx, c"File".as_ptr()) {
                    rimgui_menu_item(ctx, c"Open".as_ptr(), false);
                    rimgui_end_menu(ctx);
                }
                rimgui_end_menu_bar(ctx);
            }

            if rimgui_begin_tab_bar(ctx, c"Tabs".as_ptr()) {
                if rimgui_begin_tab_item(ctx, c"Main".as_ptr()) {
                    let mut rgb = [0.2f32, 0.5, 0.8];
                    let mut rgba = [0.2f32, 0.5, 0.8, 1.0];
                    rimgui_color_button(ctx, c"swatch".as_ptr(), &rgba, RimGuiVec2 { x: 24.0, y: 24.0 });
                    rimgui_color_edit3(ctx, c"Edit3".as_ptr(), &mut rgb);
                    rimgui_color_edit4(ctx, c"Edit4".as_ptr(), &mut rgba);
                    rimgui_color_picker3(ctx, c"Pick3".as_ptr(), &mut rgb);
                    rimgui_color_picker4(ctx, c"Pick4".as_ptr(), &mut rgba);

                    let mut v2 = [1.0f32, 2.0];
                    let mut v3 = [1.0f32, 2.0, 3.0];
                    rimgui_drag_float2(ctx, c"Drag2".as_ptr(), &mut v2, 0.1, 0.0, 10.0);
                    rimgui_drag_float3(ctx, c"Drag3".as_ptr(), &mut v3, 0.1, 0.0, 10.0);
                    rimgui_slider_float2(ctx, c"Slider2".as_ptr(), &mut v2, 0.0, 10.0);
                    rimgui_slider_float3(ctx, c"Slider3".as_ptr(), &mut v3, 0.0, 10.0);

                    let mut iv = 42i32;
                    let mut fv = 3.25f32;
                    rimgui_input_int(ctx, c"Int".as_ptr(), &mut iv, 1);
                    rimgui_input_float(ctx, c"Float".as_ptr(), &mut fv, 0.25);

                    let samples = [0.1f32, 0.4, 0.2, 0.9, 0.6];
                    rimgui_plot_lines(
                        ctx,
                        c"Lines".as_ptr(),
                        samples.as_ptr(),
                        samples.len(),
                        c"avg".as_ptr(),
                        0.0,
                        1.0,
                        RimGuiVec2 { x: 160.0, y: 40.0 },
                    );
                    rimgui_plot_histogram(
                        ctx,
                        c"Hist".as_ptr(),
                        samples.as_ptr(),
                        samples.len(),
                        ptr::null(),
                        0.0,
                        1.0,
                        RimGuiVec2 { x: 160.0, y: 40.0 },
                    );

                    rimgui_arrow_button(ctx, c"left".as_ptr(), 0);
                    rimgui_bullet_text(ctx, c"Bullet".as_ptr());
                    rimgui_text_wrapped(ctx, c"Wrapped text sample".as_ptr());
                    rimgui_progress_bar_ex(
                        ctx,
                        0.65,
                        RimGuiVec2 { x: 120.0, y: 0.0 },
                        c"65%".as_ptr(),
                    );
                    rimgui_selectable_ex(
                        ctx,
                        c"Item".as_ptr(),
                        true,
                        RimGuiVec2 { x: 100.0, y: 0.0 },
                    );

                    let mut header_open = true;
                    rimgui_collapsing_header_closable(
                        ctx,
                        c"Closable".as_ptr(),
                        &mut header_open,
                        true,
                    );
                    if rimgui_tree_node_ex(ctx, c"Node".as_ptr(), true) {
                        rimgui_text(ctx, c"Inside node".as_ptr());
                        rimgui_tree_pop(ctx);
                    }

                    if rimgui_begin_combo(ctx, c"Combo".as_ptr(), c"Alpha".as_ptr()) {
                        rimgui_end_combo(ctx);
                    }
                    if rimgui_begin_list_box(
                        ctx,
                        c"List".as_ptr(),
                        RimGuiVec2 { x: 120.0, y: 60.0 },
                    ) {
                        rimgui_text(ctx, c"Entry".as_ptr());
                        rimgui_end_list_box(ctx);
                    }
                    if rimgui_begin_tooltip(ctx) {
                        rimgui_text(ctx, c"Tooltip".as_ptr());
                        rimgui_end_tooltip(ctx);
                    }
                    rimgui_set_tooltip(ctx, c"Quick tip".as_ptr());

                    rimgui_end_tab_item(ctx);
                }
                rimgui_end_tab_bar(ctx);
            }

            rimgui_end(ctx);

            let dd = rimgui_render(ctx);
            assert!(dd.valid);
            assert!(dd.vertices_len > 0);
            assert!(dd.indices_len > 0);
            assert!(dd.commands_len > 0);

            rimgui_free_font_texture(tex);
            rimgui_destroy_context(ctx);
        }
    }

    #[test]
    fn extended_symbols_do_not_collide_with_lib() {
        fn exported_names(src: &str) -> Vec<&str> {
            src.lines()
                .filter_map(|line| {
                    let t = line.trim();
                    let rest = t
                        .strip_prefix("pub extern \"C\" fn ")
                        .or_else(|| t.strip_prefix("pub unsafe extern \"C\" fn "))?;
                    Some(rest.split('(').next()?.trim())
                })
                .collect()
        }

        let core_syms = exported_names(include_str!("lib.rs"));
        let ext_syms = exported_names(include_str!("extended.rs"));
        assert!(!ext_syms.is_empty());
        for sym in &ext_syms {
            assert!(
                !core_syms.contains(sym),
                "Duplicate C-ABI symbol `{sym}` already exists in lib.rs"
            );
        }
    }
}

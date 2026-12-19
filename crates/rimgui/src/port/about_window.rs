// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! About window matching Dear ImGui's `ImGui::ShowAboutWindow`.
//!
//! Displays the RimGui version, MPL-2.0 and Dear ImGui MIT license notices,
//! live window/table/font/draw-list statistics, and a copyable configuration
//! and build information dump. Zero global statics, zero `unsafe`, and zero
//! heap allocations per frame after warmup.

use core::fmt::Write as _;

use crate::context::Context;
use crate::types::{Col, Cond, InputTextFlags, StackFmt, Vec2, WindowFlags};
use crate::widgets::{
    bullet_text, button, checkbox, collapsing_header_ex, input_text_multiline, separator, text,
    text_colored, text_disabled, text_unformatted, text_wrapped,
};

/// Default title used for the About window.
pub const ABOUT_WINDOW_TITLE: &str = "About RimGui";

/// Compile-time crate version matching `Cargo.toml` (`ImGui::GetVersion`).
pub const RIMGUI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// SPDX license identifier for RimGui source code.
pub const RIMGUI_LICENSE: &str = "MPL-2.0";

/// Attribution notice for the Dear ImGui upstream design and algorithms.
pub const DEAR_IMGUI_NOTICE: &str =
    "Derived from Dear ImGui (MIT License, Copyright (c) 2014-2026 Omar Cornut).";

/// Pre-reserved capacity for [`AboutWindowState::config_buf`] so formatting
/// config/build info performs zero heap allocations per frame after warmup.
const CONFIG_BUF_CAPACITY: usize = 2048;

/// Stack buffer capacity used by [`show_about_window`] and
/// [`copy_config_to_clipboard`] for zero-allocation formatting.
const STACK_CONFIG_CAPACITY: usize = 2048;

/// Returns the RimGui version string (`ImGui::GetVersion`).
#[inline]
pub const fn about_window_version() -> &'static str {
    RIMGUI_VERSION
}

/// Persistent interactive state for [`show_about_window_ex`].
///
/// Replaces the C++ `static bool show_config_info` local inside
/// `ImGui::ShowAboutWindow` and caches a reusable UTF-8 buffer for the
/// read-only copyable config view.
#[derive(Clone, Debug)]
pub struct AboutWindowState {
    pub show_config_info: bool,
    pub copied_this_frame: bool,
    pub config_buf: String,
}

impl Default for AboutWindowState {
    fn default() -> Self {
        Self::new()
    }
}

impl AboutWindowState {
    /// Creates a new collapsed state with a pre-reserved config buffer.
    #[inline]
    pub fn new() -> Self {
        Self {
            show_config_info: false,
            copied_this_frame: false,
            config_buf: String::with_capacity(CONFIG_BUF_CAPACITY),
        }
    }
}

/// Snapshot of live [`Context`] statistics displayed in the About window.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AboutWindowStats {
    pub frame_count: i32,
    pub windows_total: usize,
    pub windows_active: usize,
    pub tables_total: usize,
    pub tables_active: usize,
    pub tab_bars_total: usize,
    pub font_glyphs: usize,
    pub font_tex_width: u32,
    pub font_tex_height: u32,
    pub draw_lists: usize,
    pub draw_vertices: usize,
    pub draw_indices: usize,
    pub draw_commands: usize,
    pub bg_vertices: usize,
    pub bg_indices: usize,
    pub fg_vertices: usize,
    pub fg_indices: usize,
}

/// Collects live window, table, font-atlas, and draw-list statistics from
/// `ctx` without allocating.
pub fn collect_about_stats(ctx: &Context) -> AboutWindowStats {
    let mut windows_active = 0usize;
    for w in &ctx.windows {
        if w.active && !w.hidden {
            windows_active += 1;
        }
    }

    let mut tables_active = 0usize;
    for t in &ctx.tables {
        if t.last_frame_active == ctx.frame_count {
            tables_active += 1;
        }
    }

    let mut draw_vertices = 0usize;
    let mut draw_indices = 0usize;
    let mut draw_commands = 0usize;
    for dl in &ctx.draw_lists {
        draw_vertices += dl.vtx_buffer.len();
        draw_indices += dl.idx_buffer.len();
        draw_commands += dl.cmd_buffer.len();
    }

    AboutWindowStats {
        frame_count: ctx.frame_count,
        windows_total: ctx.windows.len(),
        windows_active,
        tables_total: ctx.tables.len(),
        tables_active,
        tab_bars_total: ctx.tab_bars.len(),
        font_glyphs: ctx.fonts.glyphs.len(),
        font_tex_width: ctx.fonts.tex_width,
        font_tex_height: ctx.fonts.tex_height,
        draw_lists: ctx.draw_lists.len(),
        draw_vertices,
        draw_indices,
        draw_commands,
        bg_vertices: ctx.background_draw_list.vtx_buffer.len(),
        bg_indices: ctx.background_draw_list.idx_buffer.len(),
        fg_vertices: ctx.foreground_draw_list.vtx_buffer.len(),
        fg_indices: ctx.foreground_draw_list.idx_buffer.len(),
    }
}

/// Writes structured configuration, build, license, and live-stats text into
/// any [`core::fmt::Write`] sink without allocating.
pub fn format_config_info<W: core::fmt::Write>(ctx: &Context, out: &mut W) -> core::fmt::Result {
    let stats = collect_about_stats(ctx);
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let endian = if cfg!(target_endian = "little") {
        "little"
    } else {
        "big"
    };
    let fps = if ctx.io.delta_time > 0.0 {
        1.0 / ctx.io.delta_time
    } else {
        0.0
    };

    writeln!(out, "RimGui {} ({})", RIMGUI_VERSION, RIMGUI_LICENSE)?;
    writeln!(out, "{}", DEAR_IMGUI_NOTICE)?;
    writeln!(out, "--------------------------------")?;
    writeln!(
        out,
        "OS: {} | Arch: {} | Endian: {} | Ptr: {}-bit | Profile: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        endian,
        core::mem::size_of::<usize>() * 8,
        build_profile
    )?;
    writeln!(
        out,
        "Sizes: Vec2={} Vec4={} Context={}",
        core::mem::size_of::<Vec2>(),
        core::mem::size_of::<crate::types::Vec4>(),
        core::mem::size_of::<Context>()
    )?;
    writeln!(out, "--------------------------------")?;
    writeln!(
        out,
        "Frame: {} | Time: {:.2}s | Delta: {:.4}s ({:.1} FPS)",
        stats.frame_count, ctx.time, ctx.io.delta_time, fps
    )?;
    writeln!(
        out,
        "io.display_size: {:.1}x{:.1}",
        ctx.io.display_size.x, ctx.io.display_size.y
    )?;
    writeln!(
        out,
        "io.display_framebuffer_scale: {:.2}x{:.2}",
        ctx.io.display_framebuffer_scale.x, ctx.io.display_framebuffer_scale.y
    )?;
    writeln!(
        out,
        "io.app_focused: {} | want_capture_mouse: {} | want_capture_keyboard: {} | want_text_input: {}",
        u8::from(ctx.io.app_focused),
        u8::from(ctx.io.want_capture_mouse),
        u8::from(ctx.io.want_capture_keyboard),
        u8::from(ctx.io.want_text_input)
    )?;
    writeln!(out, "--------------------------------")?;
    writeln!(
        out,
        "Windows: {} active / {} total (focus_order: {})",
        stats.windows_active,
        stats.windows_total,
        ctx.windows_focus_order.len()
    )?;
    writeln!(
        out,
        "Tables: {} active / {} total | TabBars: {}",
        stats.tables_active, stats.tables_total, stats.tab_bars_total
    )?;
    writeln!(
        out,
        "FontAtlas: tex={} (id=0x{:X}), {}x{}, size={:.1}px, glyphs={}",
        u8::from(ctx.fonts.tex_id != 0),
        ctx.fonts.tex_id,
        stats.font_tex_width,
        stats.font_tex_height,
        ctx.fonts.font_size,
        stats.font_glyphs
    )?;
    writeln!(
        out,
        "DrawLists: {} | {} vtx, {} idx, {} cmds",
        stats.draw_lists, stats.draw_vertices, stats.draw_indices, stats.draw_commands
    )?;
    writeln!(
        out,
        "BackgroundDL: {} vtx, {} idx | ForegroundDL: {} vtx, {} idx",
        stats.bg_vertices, stats.bg_indices, stats.fg_vertices, stats.fg_indices
    )?;
    writeln!(out, "--------------------------------")?;
    writeln!(
        out,
        "style.alpha: {:.2} | window_padding: ({:.1},{:.1}) | frame_padding: ({:.1},{:.1}) | item_spacing: ({:.1},{:.1})",
        ctx.style.alpha,
        ctx.style.window_padding.x,
        ctx.style.window_padding.y,
        ctx.style.frame_padding.x,
        ctx.style.frame_padding.y,
        ctx.style.item_spacing.x,
        ctx.style.item_spacing.y
    )?;
    write!(
        out,
        "style.anti_aliased_lines: {} | style.anti_aliased_fill: {}",
        u8::from(ctx.style.anti_aliased_lines),
        u8::from(ctx.style.anti_aliased_fill)
    )
}

/// Formats the config/build information block wrapped in Markdown code fences
/// (matching Dear ImGui's `"Copy to clipboard"` output) and copies it into
/// `ctx`'s reusable clipboard buffer.
pub fn copy_config_to_clipboard(ctx: &mut Context) {
    let mut buf = StackFmt::<STACK_CONFIG_CAPACITY>::new();
    let _ = writeln!(&mut buf, "```");
    let _ = format_config_info(ctx, &mut buf);
    let _ = write!(&mut buf, "\n```");
    ctx.set_clipboard_text(buf.as_str());
}

fn render_about_header_and_stats(ctx: &mut Context) {
    let mut buf = StackFmt::<192>::new();
    let _ = write!(&mut buf, "RimGui {} ({})", RIMGUI_VERSION, RIMGUI_LICENSE);
    let accent = ctx.get_color_u32(Col::CheckMark);
    text_colored(ctx, accent, buf.as_str());

    separator(ctx);
    text_wrapped(ctx, "Pure safe Rust Edition 2024 immediate-mode GUI library.");
    text_wrapped(
        ctx,
        "Licensed under the Mozilla Public License 2.0 (MPL-2.0). Copyright (c) 2026 v3nn7.",
    );
    text_wrapped(ctx, DEAR_IMGUI_NOTICE);
    text_disabled(
        ctx,
        "Zero global statics, zero Rc<RefCell<_>>, zero raw pointers, zero external deps in core.",
    );

    separator(ctx);
    let stats = collect_about_stats(ctx);
    buf.clear();
    let _ = write!(
        &mut buf,
        "Windows: {} active / {} total",
        stats.windows_active, stats.windows_total
    );
    bullet_text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Tables: {} active / {} total | TabBars: {}",
        stats.tables_active, stats.tables_total, stats.tab_bars_total
    );
    bullet_text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Font atlas: {}x{} ({} glyphs, {:.1}px)",
        stats.font_tex_width, stats.font_tex_height, stats.font_glyphs, ctx.fonts.font_size
    );
    bullet_text(ctx, buf.as_str());

    buf.clear();
    let _ = write!(
        &mut buf,
        "Draw lists: {} ({} vtx, {} idx, {} cmds)",
        stats.draw_lists, stats.draw_vertices, stats.draw_indices, stats.draw_commands
    );
    bullet_text(ctx, buf.as_str());
}

/// Renders the About RimGui window matching Dear ImGui's
/// `ImGui::ShowAboutWindow(bool* p_open)`.
///
/// Uses per-window storage inside `ctx` for the collapsible config section so
/// no caller-owned state struct or global static is required. Performs zero
/// heap allocations per frame.
pub fn show_about_window(ctx: &mut Context, open: &mut bool) {
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(60.0, 60.0), Cond::FIRST_USE_EVER);
    let expanded = ctx.begin_ex(
        ABOUT_WINDOW_TITLE,
        Some(open),
        WindowFlags::ALWAYS_AUTO_RESIZE,
    );
    if !expanded {
        ctx.end();
        return;
    }

    render_about_header_and_stats(ctx);

    separator(ctx);
    if collapsing_header_ex(ctx, "Config/Build Information", false) {
        if button(ctx, "Copy to clipboard") {
            copy_config_to_clipboard(ctx);
        }
        ctx.same_line();
        text_disabled(ctx, "(Fenced Markdown)");

        let mut cfg_buf = StackFmt::<STACK_CONFIG_CAPACITY>::new();
        let _ = format_config_info(ctx, &mut cfg_buf);
        let child_h = ctx.fonts.font_size * 14.0;
        if ctx.begin_child_ex(
            "cfg_infos",
            Vec2::new(420.0, child_h),
            true,
            WindowFlags::HORIZONTAL_SCROLLBAR,
        ) {
            text_unformatted(ctx, cfg_buf.as_str());
        }
        ctx.end_child();
    }

    ctx.end();
}

/// Extended About RimGui window with persistent [`AboutWindowState`], matching
/// Dear ImGui's `show_config_info` checkbox and providing a selectable,
/// read-only multiline view alongside the `"Copy to clipboard"` button.
///
/// Reuses `state.config_buf` across frames so steady-state rendering performs
/// zero heap allocations after warmup.
pub fn show_about_window_ex(ctx: &mut Context, open: &mut bool, state: &mut AboutWindowState) {
    state.copied_this_frame = false;
    if !*open {
        return;
    }

    ctx.set_next_window_pos(Vec2::new(60.0, 60.0), Cond::FIRST_USE_EVER);
    let expanded = ctx.begin_ex(
        ABOUT_WINDOW_TITLE,
        Some(open),
        WindowFlags::ALWAYS_AUTO_RESIZE,
    );
    if !expanded {
        ctx.end();
        return;
    }

    render_about_header_and_stats(ctx);

    separator(ctx);
    checkbox(ctx, "Show Config/Build Information", &mut state.show_config_info);
    if state.show_config_info {
        if button(ctx, "Copy to clipboard") {
            copy_config_to_clipboard(ctx);
            state.copied_this_frame = true;
        }
        ctx.same_line();
        if state.copied_this_frame {
            let ok_col = ctx.get_color_u32(Col::CheckMark);
            text_colored(ctx, ok_col, "Copied!");
        } else {
            text_disabled(ctx, "(Select with Ctrl+A, copy with Ctrl+C)");
        }

        state.config_buf.clear();
        let _ = format_config_info(ctx, &mut state.config_buf);

        let box_h = ctx.fonts.font_size * 14.0;
        input_text_multiline(
            ctx,
            "##about_config_info",
            &mut state.config_buf,
            Vec2::new(420.0, box_h),
            0,
            InputTextFlags::READ_ONLY,
        );
        text(ctx, "By RimGui contributors and derived from Dear ImGui.");
    }

    ctx.end();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::tables::{begin_table, end_table};
    use crate::types::hash_str;

    #[test]
    fn about_window_hidden_when_open_is_false() {
        let mut ctx = Context::new();
        let mut open = false;
        let mut state = AboutWindowState::new();

        ctx.new_frame();
        show_about_window(&mut ctx, &mut open);
        show_about_window_ex(&mut ctx, &mut open, &mut state);
        let dd = ctx.render();

        assert!(dd.valid);
        assert!(dd.vertices.is_empty());
        assert!(ctx.windows.is_empty());
        assert!(state.config_buf.is_empty());
    }

    #[test]
    fn about_window_renders_and_exposes_version() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        let mut open = true;

        ctx.new_frame();
        show_about_window(&mut ctx, &mut open);
        let dd = ctx.render();

        assert!(dd.valid);
        assert!(open);
        assert_eq!(about_window_version(), env!("CARGO_PKG_VERSION"));
        assert!(!dd.vertices.is_empty());
        assert!(!dd.indices.is_empty());
        assert!(ctx.current_window_stack.is_empty());

        let win_id = hash_str(ABOUT_WINDOW_TITLE.as_bytes(), 0);
        let win_idx = ctx
            .windows_by_id
            .get(&win_id)
            .copied()
            .expect("About RimGui window should exist");
        assert!(ctx.windows[win_idx.as_usize()].active);
    }

    #[test]
    fn about_window_ex_collapsed_balances_begin_end() {
        let mut ctx = Context::new();
        let mut open = true;
        let mut state = AboutWindowState::new();

        ctx.new_frame();
        ctx.set_next_window_collapsed(true, Cond::ALWAYS);
        show_about_window_ex(&mut ctx, &mut open, &mut state);
        assert!(ctx.current_window_stack.is_empty());
        let dd = ctx.render();
        assert!(dd.valid);
        assert!(state.config_buf.is_empty());
    }

    #[test]
    fn collect_about_stats_tracks_windows_tables_fonts_and_draw_lists() {
        let mut ctx = Context::new();
        ctx.fonts.tex_width = 128;
        ctx.fonts.tex_height = 64;
        ctx.fonts.glyphs.insert(
            'A',
            FontGlyph {
                codepoint: 'A',
                advance_x: 7.0,
                ..FontGlyph::default()
            },
        );

        ctx.new_frame();
        ctx.begin("Stats Host");
        text(&mut ctx, "Hello");
        if begin_table(&mut ctx, "stats_tbl", 2) {
            end_table(&mut ctx);
        }
        ctx.end();

        ctx.background_draw_list
            .add_line(Vec2::ZERO, Vec2::new(10.0, 10.0), 0xFFFF_FFFF, 1.0);
        ctx.foreground_draw_list
            .add_rect(Vec2::ZERO, Vec2::new(20.0, 20.0), 0xFFFF_FFFF);

        let stats = collect_about_stats(&ctx);
        assert_eq!(stats.frame_count, ctx.frame_count);
        assert_eq!(stats.windows_total, 1);
        assert_eq!(stats.windows_active, 1);
        assert_eq!(stats.tables_total, 1);
        assert_eq!(stats.tables_active, 1);
        assert_eq!(stats.font_glyphs, 1);
        assert_eq!(stats.font_tex_width, 128);
        assert_eq!(stats.font_tex_height, 64);
        assert_eq!(stats.draw_lists, ctx.draw_lists.len());
        assert!(stats.bg_vertices > 0);
        assert!(stats.bg_indices > 0);
        assert!(stats.fg_vertices > 0);
        assert!(stats.fg_indices > 0);

        let dd = ctx.render();
        assert!(dd.valid);
    }

    #[test]
    fn format_config_info_fits_stack_buffer_and_contains_notices() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1280.0, 720.0);
        ctx.io.display_framebuffer_scale = Vec2::new(2.0, 2.0);
        let mut buf = StackFmt::<STACK_CONFIG_CAPACITY>::new();

        let res = format_config_info(&ctx, &mut buf);
        assert!(res.is_ok(), "config info should fit in STACK_CONFIG_CAPACITY");

        let s = buf.as_str();
        assert!(s.contains(RIMGUI_VERSION));
        assert!(s.contains("MPL-2.0"));
        assert!(s.contains("MIT License"));
        assert!(s.contains("Omar Cornut"));
        assert!(s.contains("1280.0x720.0"));
        assert!(s.contains("2.00x2.00"));
        assert!(s.contains("Windows:"));
        assert!(s.contains("Tables:"));
        assert!(s.contains("FontAtlas:"));
        assert!(s.contains("DrawLists:"));
    }

    #[test]
    fn copy_config_to_clipboard_wraps_markdown_fences() {
        let mut ctx = Context::new();
        copy_config_to_clipboard(&mut ctx);

        assert!(ctx.clipboard_dirty);
        let clip = ctx.get_clipboard_text();
        assert!(clip.starts_with("```\n"));
        assert!(clip.ends_with("\n```"));
        assert!(clip.contains(RIMGUI_VERSION));
        assert!(clip.contains("MPL-2.0"));
        assert!(clip.contains("Omar Cornut"));
    }

    #[test]
    fn about_window_ex_reuses_config_buf_without_growing_capacity() {
        let mut ctx = Context::new();
        let mut open = true;
        let mut state = AboutWindowState::new();
        state.show_config_info = true;

        ctx.new_frame();
        show_about_window_ex(&mut ctx, &mut open, &mut state);
        let _ = ctx.render();

        let cap_after_warmup = state.config_buf.capacity();
        assert!(!state.config_buf.is_empty());
        assert!(state.config_buf.contains(RIMGUI_VERSION));
        assert!(state.config_buf.contains("MPL-2.0"));

        for _ in 0..5 {
            ctx.new_frame();
            show_about_window_ex(&mut ctx, &mut open, &mut state);
            let _ = ctx.render();
            assert_eq!(state.config_buf.capacity(), cap_after_warmup);
        }
    }
}

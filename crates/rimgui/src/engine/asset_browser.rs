// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Game-engine Asset Browser panel with search filtering, kind filter chips,
//! thumbnail grid view, and detailed list view.

use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::DrawList;
use crate::types::{
    ButtonFlags, Col, Color, DrawFlags, IM_COL32_WHITE, Rect, StackFmt, Vec2, WindowFlags,
    im_col32, im_col32_b, im_col32_g, im_col32_r,
};
use crate::widgets::{
    begin_item_tooltip, button, button_behavior, end_tooltip, input_text_hint, separator,
    slider_float, text_disabled, text_unformatted,
};

/// Minimum allowed thumbnail dimension in grid mode (logical pixels).
pub const THUMB_SIZE_MIN: f32 = 48.0;
/// Maximum allowed thumbnail dimension in grid mode (logical pixels).
pub const THUMB_SIZE_MAX: f32 = 160.0;
/// Default thumbnail dimension in grid mode (logical pixels).
pub const THUMB_SIZE_DEFAULT: f32 = 76.0;

const FILTER_MAX_LEN: usize = 128;

/// Category of an engine asset displayed in the Asset Browser.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AssetKind {
    Scene,
    Mesh,
    Texture,
    Material,
    Shader,
    Audio,
}

impl AssetKind {
    /// All supported asset categories in toolbar display order.
    pub const ALL: [AssetKind; 6] = [
        Self::Scene,
        Self::Mesh,
        Self::Texture,
        Self::Material,
        Self::Shader,
        Self::Audio,
    ];

    /// Human-readable category label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scene => "Scene",
            Self::Mesh => "Mesh",
            Self::Texture => "Texture",
            Self::Material => "Material",
            Self::Shader => "Shader",
            Self::Audio => "Audio",
        }
    }

    /// Compact 3-letter badge tag for thumbnails and list rows.
    #[inline]
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Scene => "SCN",
            Self::Mesh => "MSH",
            Self::Texture => "TEX",
            Self::Material => "MAT",
            Self::Shader => "SHD",
            Self::Audio => "AUD",
        }
    }

    /// Distinctive RGBA8 accent color for the category.
    #[inline]
    pub const fn accent_color(self) -> u32 {
        match self {
            Self::Scene => im_col32(94, 178, 255, 255),
            Self::Mesh => im_col32(114, 214, 152, 255),
            Self::Texture => im_col32(246, 176, 86, 255),
            Self::Material => im_col32(214, 130, 240, 255),
            Self::Shader => im_col32(244, 112, 128, 255),
            Self::Audio => im_col32(92, 216, 216, 255),
        }
    }

    /// Typical file extension associated with this asset category.
    #[inline]
    pub const fn default_ext(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Mesh => "mesh",
            Self::Texture => "png",
            Self::Material => "mat",
            Self::Shader => "wgsl",
            Self::Audio => "wav",
        }
    }
}

/// Metadata for a single entry in the Asset Browser.
#[derive(Clone, Debug, PartialEq)]
pub struct AssetEntry {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub kind: AssetKind,
    pub size_kb: u32,
    pub tex_id: u64,
    /// Top-left texture coordinate of the thumbnail within `tex_id`.
    pub uv0: Vec2,
    /// Bottom-right texture coordinate of the thumbnail within `tex_id`.
    pub uv1: Vec2,
}

impl AssetEntry {
    pub fn new(
        id: u32,
        name: impl Into<String>,
        path: impl Into<String>,
        kind: AssetKind,
        size_kb: u32,
        tex_id: u64,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            path: path.into(),
            kind,
            size_kb,
            tex_id,
            uv0: Vec2::ZERO,
            uv1: Vec2::ONE,
        }
    }

    /// Uses only part of a texture, such as one atlas tile, as the thumbnail.
    pub fn set_thumbnail(&mut self, tex_id: u64, uv0: Vec2, uv1: Vec2) {
        self.tex_id = tex_id;
        self.uv0 = uv0;
        self.uv1 = uv1;
    }
}

/// Persistent UI state for the Asset Browser panel.
#[derive(Clone, Debug)]
pub struct AssetBrowserState {
    pub entries: Vec<AssetEntry>,
    pub filter: String,
    pub kind_filter: Option<AssetKind>,
    pub selected_id: Option<u32>,
    pub grid_mode: bool,
    pub thumb_size: f32,
}

impl Default for AssetBrowserState {
    fn default() -> Self {
        Self::new_sample()
    }
}

impl AssetBrowserState {
    /// Creates an empty Asset Browser state with default view settings.
    pub fn new_empty() -> Self {
        Self {
            entries: Vec::new(),
            filter: String::new(),
            kind_filter: None,
            selected_id: None,
            grid_mode: true,
            thumb_size: THUMB_SIZE_DEFAULT,
        }
    }

    /// Creates a sample Asset Browser populated with entries covering every [`AssetKind`].
    pub fn new_sample() -> Self {
        let entries = vec![
            AssetEntry::new(
                1,
                "main_level",
                "assets/scenes/main_level.scene",
                AssetKind::Scene,
                148,
                0,
            ),
            AssetEntry::new(
                2,
                "arena_lighting",
                "assets/scenes/arena_lighting.scene",
                AssetKind::Scene,
                96,
                0,
            ),
            AssetEntry::new(
                3,
                "hero_mech",
                "assets/meshes/hero_mech.mesh",
                AssetKind::Mesh,
                2_420,
                0,
            ),
            AssetEntry::new(
                4,
                "crate_prop",
                "assets/meshes/crate_prop.mesh",
                AssetKind::Mesh,
                184,
                0,
            ),
            AssetEntry::new(
                5,
                "terrain_chunk",
                "assets/meshes/terrain_chunk.mesh",
                AssetKind::Mesh,
                1_640,
                0,
            ),
            AssetEntry::new(
                6,
                "brick_albedo",
                "assets/textures/brick_albedo.png",
                AssetKind::Texture,
                1_024,
                0,
            ),
            AssetEntry::new(
                7,
                "metal_normal",
                "assets/textures/metal_normal.png",
                AssetKind::Texture,
                2_048,
                0,
            ),
            AssetEntry::new(
                8,
                "skybox_hdr",
                "assets/textures/skybox_hdr.png",
                AssetKind::Texture,
                4_096,
                0,
            ),
            AssetEntry::new(
                9,
                "brushed_steel",
                "assets/materials/brushed_steel.mat",
                AssetKind::Material,
                12,
                0,
            ),
            AssetEntry::new(
                10,
                "emissive_panel",
                "assets/materials/emissive_panel.mat",
                AssetKind::Material,
                8,
                0,
            ),
            AssetEntry::new(
                11,
                "pbr_standard",
                "assets/shaders/pbr_standard.wgsl",
                AssetKind::Shader,
                24,
                0,
            ),
            AssetEntry::new(
                12,
                "bloom_composite",
                "assets/shaders/bloom_composite.wgsl",
                AssetKind::Shader,
                11,
                0,
            ),
            AssetEntry::new(
                13,
                "footstep_concrete",
                "assets/audio/footstep_concrete.wav",
                AssetKind::Audio,
                312,
                0,
            ),
            AssetEntry::new(
                14,
                "ambient_wind",
                "assets/audio/ambient_wind.wav",
                AssetKind::Audio,
                3_580,
                0,
            ),
        ];

        Self {
            entries,
            filter: String::new(),
            kind_filter: None,
            selected_id: None,
            grid_mode: true,
            thumb_size: THUMB_SIZE_DEFAULT,
        }
    }

    /// Toggles between thumbnail grid mode and detailed list mode.
    #[inline]
    pub fn toggle_view(&mut self) {
        self.grid_mode = !self.grid_mode;
    }

    /// Updates the active category filter (`None` shows all categories).
    #[inline]
    pub fn set_kind_filter(&mut self, kind: Option<AssetKind>) {
        self.kind_filter = kind;
    }

    /// Clears both text search and category filters.
    #[inline]
    pub fn clear_filters(&mut self) {
        self.filter.clear();
        self.kind_filter = None;
    }

    /// Clamps `thumb_size` to `[THUMB_SIZE_MIN, THUMB_SIZE_MAX]`.
    #[inline]
    pub fn clamp_thumb_size(&mut self) {
        self.thumb_size = self.thumb_size.clamp(THUMB_SIZE_MIN, THUMB_SIZE_MAX);
    }

    /// Returns the currently selected entry, if present in `entries`.
    pub fn selected_entry(&self) -> Option<&AssetEntry> {
        let id = self.selected_id?;
        self.entries.iter().find(|e| e.id == id)
    }

    /// Returns `true` when `entry` passes both the category filter and the
    /// case-insensitive text query (matched against `name` and `path`).
    pub fn matches_entry(&self, entry: &AssetEntry) -> bool {
        if let Some(kind) = self.kind_filter
            && entry.kind != kind
        {
            return false;
        }
        let needle = self.filter.trim();
        if needle.is_empty() {
            return true;
        }
        contains_ascii_case_insensitive(&entry.name, needle)
            || contains_ascii_case_insensitive(&entry.path, needle)
    }

    /// Returns the indices into `self.entries` matching the active filters.
    pub fn filtered_indices(&self) -> Vec<usize> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| self.matches_entry(entry).then_some(idx))
            .collect()
    }
}

/// Renders the Asset Browser panel inside the current window.
///
/// Returns `Some(asset_id)` on the frame an asset card or row is clicked,
/// after updating `state.selected_id`.
pub fn draw_asset_browser(ctx: &mut Context, state: &mut AssetBrowserState) -> Option<u32> {
    state.clamp_thumb_size();

    draw_toolbar(ctx, state);
    draw_kind_filter_chips(ctx, state);
    separator(ctx);

    let footer_h = ctx.fonts.font_size + ctx.style.item_spacing.y + 4.0;
    let filtered = state.filtered_indices();
    let total_count = state.entries.len();
    let mut newly_selected = None;

    let _child_open =
        ctx.begin_child_ex("##asset_list", Vec2::new(0.0, -footer_h), true, WindowFlags::NONE);
    if filtered.is_empty() {
        text_disabled(ctx, "No matching assets");
    } else if state.grid_mode {
        newly_selected = draw_grid_view(ctx, state, &filtered);
    } else {
        newly_selected = draw_list_view(ctx, state, &filtered);
    }
    ctx.end_child();

    if let Some(id) = newly_selected {
        state.selected_id = Some(id);
    }

    draw_footer(ctx, state, filtered.len(), total_count);
    newly_selected
}

fn draw_toolbar(ctx: &mut Context, state: &mut AssetBrowserState) {
    let spacing = ctx.style.item_spacing.x;
    let avail_w = ctx.get_content_region_avail().x;
    let view_label = if state.grid_mode { "List" } else { "Grid" };
    let view_btn_w = ctx.fonts.calc_text_size(view_label).x + ctx.style.frame_padding.x * 2.0;
    let clear_w = if state.filter.is_empty() {
        0.0
    } else {
        ctx.fonts.calc_text_size("X").x + ctx.style.frame_padding.x * 2.0 + spacing
    };
    let slider_w = if state.grid_mode && avail_w > 280.0 {
        92.0
    } else {
        0.0
    };
    let slider_reserve = if slider_w > 0.0 {
        slider_w + spacing
    } else {
        0.0
    };
    let search_w = (avail_w - view_btn_w - clear_w - slider_reserve - spacing).max(80.0);

    ctx.set_next_item_width(search_w);
    input_text_hint(
        ctx,
        "##asset_filter",
        "Search assets...",
        &mut state.filter,
        FILTER_MAX_LEN,
    );

    if !state.filter.is_empty() {
        ctx.same_line_ex(0.0, spacing);
        if button(ctx, "X##clear_asset_filter") {
            state.filter.clear();
        }
    }

    ctx.same_line_ex(0.0, spacing);
    if button(ctx, view_label) {
        state.toggle_view();
    }

    if slider_w > 0.0 {
        ctx.same_line_ex(0.0, spacing);
        ctx.set_next_item_width(slider_w);
        slider_float(
            ctx,
            "##thumb_size",
            &mut state.thumb_size,
            THUMB_SIZE_MIN,
            THUMB_SIZE_MAX,
        );
        state.clamp_thumb_size();
    }
}

fn draw_kind_filter_chips(ctx: &mut Context, state: &mut AssetBrowserState) {
    let spacing = ctx.style.item_spacing.x;
    let all_active = state.kind_filter.is_none();
    if draw_chip(ctx, "All", all_active, im_col32(96, 128, 176, 255)) {
        state.set_kind_filter(None);
    }

    for kind in AssetKind::ALL {
        ctx.same_line_ex(0.0, spacing);
        let active = state.kind_filter == Some(kind);
        if draw_chip(ctx, kind.label(), active, kind.accent_color()) {
            state.set_kind_filter(if active { None } else { Some(kind) });
        }
    }
}

fn draw_chip(ctx: &mut Context, label: &str, active: bool, accent: u32) -> bool {
    if active {
        let fill = with_alpha(accent, 190);
        let hover = with_alpha(accent, 230);
        ctx.push_style_color(Col::Button, Color::from_u32(fill).to_vec4());
        ctx.push_style_color(Col::ButtonHovered, Color::from_u32(hover).to_vec4());
        ctx.push_style_color(Col::ButtonActive, Color::from_u32(accent).to_vec4());
    }
    let pressed = button(ctx, label);
    if active {
        ctx.pop_style_color(3);
    }
    pressed
}

fn draw_grid_view(
    ctx: &mut Context,
    state: &AssetBrowserState,
    filtered: &[usize],
) -> Option<u32> {
    let spacing = ctx.style.item_spacing.x;
    let avail_w = ctx.get_content_region_avail().x;
    let thumb = state.thumb_size;
    let pad = 6.0;
    let label_h = ctx.fonts.font_size + 4.0;
    let card_w = thumb + pad * 2.0;
    let card_h = thumb + pad * 2.0 + label_h;
    let cols = ((avail_w + spacing) / (card_w + spacing)).floor().max(1.0) as usize;
    let rounding = ctx.style.frame_rounding.max(4.0);

    let mut clicked_id = None;
    for (pos_idx, &entry_idx) in filtered.iter().enumerate() {
        let entry = &state.entries[entry_idx];
        let selected = state.selected_id == Some(entry.id);
        let col_idx = pos_idx % cols;

        ctx.push_id_int(entry.id as i32);
        let win = ctx.current_window();
        let id = win.get_id_str("##card");
        let pos = win.dc.cursor_pos;
        let card_bb = Rect::from_pos_size(pos, Vec2::new(card_w, card_h));
        ctx.item_size(card_bb.size(), -1.0);

        if ctx.item_add(card_bb, id) {
            let (pressed, hovered, held) = button_behavior(ctx, card_bb, id, ButtonFlags::NONE);
            if pressed {
                clicked_id = Some(entry.id);
            }

            let bg_col = if selected {
                ctx.get_color_u32(Col::Header)
            } else if held && hovered {
                ctx.get_color_u32(Col::HeaderActive)
            } else if hovered {
                ctx.get_color_u32(Col::FrameBgHovered)
            } else {
                ctx.get_color_u32(Col::FrameBg)
            };
            let accent = entry.kind.accent_color();
            let border_col = if selected {
                accent
            } else if hovered {
                with_alpha(accent, 180)
            } else {
                ctx.get_color_u32(Col::Border)
            };
            let text_col = ctx.get_color_u32(Col::Text);
            let thumb_bb = Rect::from_pos_size(
                Vec2::new(card_bb.min.x + pad, card_bb.min.y + pad),
                Vec2::new(thumb, thumb),
            );

            let dl_idx = ctx.current_window().draw_list_idx;
            {
                let dl = &mut ctx.draw_lists[dl_idx];
                dl.add_rect_filled_ex(
                    card_bb.min,
                    card_bb.max,
                    bg_col,
                    rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
                draw_thumbnail(dl, thumb_bb, entry);
                dl.add_rect_ex(
                    card_bb.min,
                    card_bb.max,
                    border_col,
                    rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                    if selected { 2.0 } else { 1.0 },
                );
            }

            // Small corner kind badge inside the thumbnail top-right.
            let tag = entry.kind.short_tag();
            let tag_sz = ctx.fonts.calc_text_size(tag);
            let badge_pad = Vec2::new(3.0, 1.0);
            let badge_max = Vec2::new(thumb_bb.max.x - 3.0, thumb_bb.min.y + 3.0 + tag_sz.y + badge_pad.y * 2.0);
            let badge_min = Vec2::new(badge_max.x - tag_sz.x - badge_pad.x * 2.0, thumb_bb.min.y + 3.0);
            ctx.draw_lists[dl_idx].add_rect_filled_ex(
                badge_min,
                badge_max,
                with_alpha(accent, 215),
                3.0,
                DrawFlags::ROUND_CORNERS_ALL,
            );
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                (badge_min + badge_pad).floor(),
                im_col32(16, 18, 22, 255),
                tag,
            );

            // Clipped asset name below thumbnail.
            let label_sz = ctx.fonts.calc_text_size(&entry.name);
            let text_min = Vec2::new(card_bb.min.x + pad, thumb_bb.max.y + 3.0);
            let text_max = Vec2::new(card_bb.max.x - pad, card_bb.max.y - 2.0);
            let avail_text_w = (text_max.x - text_min.x).max(1.0);
            let text_x = if label_sz.x < avail_text_w {
                text_min.x + (avail_text_w - label_sz.x) * 0.5
            } else {
                text_min.x
            };
            ctx.draw_lists[dl_idx].push_clip_rect(text_min, text_max, true);
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(text_x, text_min.y).floor(),
                text_col,
                &entry.name,
            );
            ctx.draw_lists[dl_idx].pop_clip_rect();

            if begin_item_tooltip(ctx) {
                draw_asset_tooltip(ctx, entry);
                end_tooltip(ctx);
            }
        }
        ctx.pop_id();

        if col_idx + 1 < cols && pos_idx + 1 < filtered.len() {
            ctx.same_line_ex(0.0, spacing);
        }
    }
    clicked_id
}

fn draw_list_view(
    ctx: &mut Context,
    state: &AssetBrowserState,
    filtered: &[usize],
) -> Option<u32> {
    let avail_w = ctx.get_content_region_avail().x.max(120.0);
    let col_name_x = 0.0;
    let col_type_x = (avail_w * 0.34).max(110.0);
    let col_path_x = (avail_w * 0.48).max(170.0);
    let col_size_x = (avail_w - 64.0).max(col_path_x + 40.0);
    let show_path = avail_w >= 280.0;

    // Header labels.
    text_disabled(ctx, "Name");
    ctx.same_line_ex(col_type_x, 0.0);
    text_disabled(ctx, "Type");
    if show_path {
        ctx.same_line_ex(col_path_x, 0.0);
        text_disabled(ctx, "Path");
    }
    ctx.same_line_ex(col_size_x, 0.0);
    text_disabled(ctx, "Size");
    separator(ctx);

    let row_h = ctx.get_frame_height().max(22.0);
    let text_off_y = ((row_h - ctx.fonts.font_size) * 0.5).floor();
    let mut clicked_id = None;

    for &entry_idx in filtered {
        let entry = &state.entries[entry_idx];
        let selected = state.selected_id == Some(entry.id);

        ctx.push_id_int(entry.id as i32);
        let win = ctx.current_window();
        let id = win.get_id_str("##row");
        let pos = win.dc.cursor_pos;
        let row_w = ctx.get_content_region_avail().x.max(120.0);
        let row_bb = Rect::from_pos_size(pos, Vec2::new(row_w, row_h));
        ctx.item_size(row_bb.size(), -1.0);

        if ctx.item_add(row_bb, id) {
            let (pressed, hovered, held) = button_behavior(ctx, row_bb, id, ButtonFlags::NONE);
            if pressed {
                clicked_id = Some(entry.id);
            }

            let accent = entry.kind.accent_color();
            let text_col = ctx.get_color_u32(Col::Text);
            let muted_col = ctx.get_color_u32(Col::TextDisabled);
            let dl_idx = ctx.current_window().draw_list_idx;

            if selected || hovered {
                let bg = ctx.get_color_u32(if held && hovered {
                    Col::HeaderActive
                } else if hovered {
                    Col::HeaderHovered
                } else {
                    Col::Header
                });
                ctx.draw_lists[dl_idx].add_rect_filled(row_bb.min, row_bb.max, bg);
            }

            // Left accent stripe.
            ctx.draw_lists[dl_idx].add_rect_filled(
                row_bb.min,
                Vec2::new(row_bb.min.x + 3.0, row_bb.max.y),
                accent,
            );

            // Mini texture swatch or kind tag badge.
            let icon_sz = (row_h - 6.0).max(12.0);
            let swatch_bb = Rect::from_pos_size(
                Vec2::new(row_bb.min.x + 8.0, row_bb.min.y + 3.0),
                Vec2::new(icon_sz, icon_sz),
            );
            if entry.tex_id != 0 {
                let dl = &mut ctx.draw_lists[dl_idx];
                dl.push_texture_id(entry.tex_id);
                dl.prim_reserve(6, 4);
                dl.prim_rect_uv(
                    swatch_bb.min,
                    swatch_bb.max,
                    entry.uv0,
                    entry.uv1,
                    IM_COL32_WHITE,
                );
                dl.pop_texture_id();
            } else {
                ctx.draw_lists[dl_idx].add_rect_filled_ex(
                    swatch_bb.min,
                    swatch_bb.max,
                    with_alpha(accent, 210),
                    2.0,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
            }

            // Name column (clipped before Type column).
            let name_x = swatch_bb.max.x + 6.0 + col_name_x;
            let name_max_x = (row_bb.min.x + col_type_x - 6.0).max(name_x + 1.0);
            ctx.draw_lists[dl_idx].push_clip_rect(
                Vec2::new(name_x, row_bb.min.y),
                Vec2::new(name_max_x, row_bb.max.y),
                true,
            );
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(name_x, row_bb.min.y + text_off_y).floor(),
                text_col,
                &entry.name,
            );
            ctx.draw_lists[dl_idx].pop_clip_rect();

            // Type column.
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(row_bb.min.x + col_type_x, row_bb.min.y + text_off_y).floor(),
                accent,
                entry.kind.label(),
            );

            // Path column (clipped before Size column).
            if show_path {
                let path_min_x = row_bb.min.x + col_path_x;
                let path_max_x = (row_bb.min.x + col_size_x - 8.0).max(path_min_x + 1.0);
                ctx.draw_lists[dl_idx].push_clip_rect(
                    Vec2::new(path_min_x, row_bb.min.y),
                    Vec2::new(path_max_x, row_bb.max.y),
                    true,
                );
                ctx.draw_lists[dl_idx].add_text_with_atlas(
                    &ctx.fonts,
                    Vec2::new(path_min_x, row_bb.min.y + text_off_y).floor(),
                    muted_col,
                    &entry.path,
                );
                ctx.draw_lists[dl_idx].pop_clip_rect();
            }

            // Right-aligned formatted file size.
            let mut size_buf = StackFmt::<32>::new();
            format_size_kb(&mut size_buf, entry.size_kb);
            let size_str = size_buf.as_str();
            let size_w = ctx.fonts.calc_text_size(size_str).x;
            ctx.draw_lists[dl_idx].add_text_with_atlas(
                &ctx.fonts,
                Vec2::new(row_bb.max.x - size_w - 6.0, row_bb.min.y + text_off_y).floor(),
                muted_col,
                size_str,
            );

            if begin_item_tooltip(ctx) {
                draw_asset_tooltip(ctx, entry);
                end_tooltip(ctx);
            }
        }
        ctx.pop_id();
    }

    clicked_id
}

fn draw_thumbnail(dl: &mut DrawList, bb: Rect, entry: &AssetEntry) {
    let accent = entry.kind.accent_color();
    if entry.tex_id != 0 {
        dl.push_texture_id(entry.tex_id);
        dl.prim_reserve(6, 4);
        dl.prim_rect_uv(bb.min, bb.max, entry.uv0, entry.uv1, IM_COL32_WHITE);
        dl.pop_texture_id();
        dl.add_rect_ex(
            bb.min,
            bb.max,
            with_alpha(accent, 140),
            2.0,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
        return;
    }

    // Dark tinted backdrop with subtle category border.
    let bg = im_col32(
        (im_col32_r(accent) / 7).saturating_add(20),
        (im_col32_g(accent) / 7).saturating_add(22),
        (im_col32_b(accent) / 7).saturating_add(26),
        255,
    );
    dl.add_rect_filled_ex(bb.min, bb.max, bg, 4.0, DrawFlags::ROUND_CORNERS_ALL);

    let c = bb.center();
    let r = (bb.width().min(bb.height()) * 0.28).max(8.0);
    match entry.kind {
        AssetKind::Scene => {
            // Stylized isometric cube outline.
            let top = Vec2::new(c.x, c.y - r);
            let left = Vec2::new(c.x - r * 0.9, c.y - r * 0.35);
            let right = Vec2::new(c.x + r * 0.9, c.y - r * 0.35);
            let bot = Vec2::new(c.x, c.y + r);
            let bl = Vec2::new(c.x - r * 0.9, c.y + r * 0.4);
            let br = Vec2::new(c.x + r * 0.9, c.y + r * 0.4);
            let mid = Vec2::new(c.x, c.y + r * 0.15);
            dl.add_line(top, right, accent, 1.5);
            dl.add_line(right, br, accent, 1.5);
            dl.add_line(br, bot, accent, 1.5);
            dl.add_line(bot, bl, accent, 1.5);
            dl.add_line(bl, left, accent, 1.5);
            dl.add_line(left, top, accent, 1.5);
            dl.add_line(left, mid, accent, 1.2);
            dl.add_line(right, mid, accent, 1.2);
            dl.add_line(mid, bot, accent, 1.2);
        }
        AssetKind::Mesh => {
            // Filled facet diamond suggesting triangulated geometry.
            let top = Vec2::new(c.x, c.y - r);
            let right = Vec2::new(c.x + r * 0.95, c.y);
            let bot = Vec2::new(c.x, c.y + r);
            let left = Vec2::new(c.x - r * 0.95, c.y);
            dl.add_triangle_filled(top, right, c, with_alpha(accent, 220));
            dl.add_triangle_filled(top, c, left, with_alpha(accent, 145));
            dl.add_triangle_filled(left, c, bot, with_alpha(accent, 190));
            dl.add_triangle_filled(c, right, bot, with_alpha(accent, 110));
        }
        AssetKind::Texture => {
            // 2x2 checkerboard swatch inside square frame.
            let sq = r * 1.6;
            let origin = Vec2::new(c.x - sq * 0.5, c.y - sq * 0.5);
            let half = sq * 0.5;
            let light = with_alpha(accent, 220);
            let dark = with_alpha(accent, 95);
            dl.add_rect_filled(origin, Vec2::new(origin.x + half, origin.y + half), light);
            dl.add_rect_filled(
                Vec2::new(origin.x + half, origin.y),
                Vec2::new(origin.x + sq, origin.y + half),
                dark,
            );
            dl.add_rect_filled(
                Vec2::new(origin.x, origin.y + half),
                Vec2::new(origin.x + half, origin.y + sq),
                dark,
            );
            dl.add_rect_filled(
                Vec2::new(origin.x + half, origin.y + half),
                Vec2::new(origin.x + sq, origin.y + sq),
                light,
            );
            dl.add_rect(origin, Vec2::new(origin.x + sq, origin.y + sq), accent);
        }
        AssetKind::Material => {
            // Shaded material sphere preview.
            dl.add_circle_filled(c, r * 0.95, with_alpha(accent, 150));
            dl.add_circle_filled(
                Vec2::new(c.x - r * 0.25, c.y - r * 0.25),
                r * 0.35,
                im_col32(255, 255, 255, 130),
            );
            dl.add_circle_ex(c, r * 0.95, accent, 0, 1.5);
        }
        AssetKind::Shader => {
            // Stylized `< / >` code glyph bars.
            let h = r * 0.65;
            dl.add_line(Vec2::new(c.x - r * 0.45, c.y - h), Vec2::new(c.x - r * 0.9, c.y), accent, 1.8);
            dl.add_line(Vec2::new(c.x - r * 0.9, c.y), Vec2::new(c.x - r * 0.45, c.y + h), accent, 1.8);
            dl.add_line(Vec2::new(c.x + r * 0.45, c.y - h), Vec2::new(c.x + r * 0.9, c.y), accent, 1.8);
            dl.add_line(Vec2::new(c.x + r * 0.9, c.y), Vec2::new(c.x + r * 0.45, c.y + h), accent, 1.8);
            dl.add_line(Vec2::new(c.x - r * 0.18, c.y + h), Vec2::new(c.x + r * 0.18, c.y - h), with_alpha(accent, 210), 1.8);
        }
        AssetKind::Audio => {
            // Five symmetric waveform bars.
            const HEIGHTS: [f32; 5] = [0.4, 0.95, 0.65, 1.0, 0.35];
            let bar_w = (r * 0.24).max(2.0);
            let gap = (r * 0.16).max(2.0);
            let total_w = bar_w * 5.0 + gap * 4.0;
            let start_x = c.x - total_w * 0.5;
            for (i, &scale) in HEIGHTS.iter().enumerate() {
                let x = start_x + i as f32 * (bar_w + gap);
                let half_h = r * 0.85 * scale;
                dl.add_rect_filled_ex(
                    Vec2::new(x, c.y - half_h),
                    Vec2::new(x + bar_w, c.y + half_h),
                    accent,
                    1.0,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
            }
        }
    }
}

fn draw_asset_tooltip(ctx: &mut Context, entry: &AssetEntry) {
    text_unformatted(ctx, &entry.name);
    text_disabled(ctx, &entry.path);
    let mut info = StackFmt::<64>::new();
    let _ = write!(&mut info, "{}  |  ", entry.kind.label());
    format_size_kb(&mut info, entry.size_kb);
    text_unformatted(ctx, info.as_str());
}

fn draw_footer(
    ctx: &mut Context,
    state: &AssetBrowserState,
    shown: usize,
    total: usize,
) {
    let mut buf = StackFmt::<128>::new();
    let _ = write!(&mut buf, "{shown} / {total} assets");
    if let Some(sel) = state.selected_entry() {
        let _ = write!(&mut buf, "  |  {} (", sel.name);
        format_size_kb(&mut buf, sel.size_kb);
        let _ = write!(&mut buf, ")");
    }
    text_disabled(ctx, buf.as_str());
}

fn format_size_kb<const N: usize>(buf: &mut StackFmt<N>, size_kb: u32) {
    if size_kb >= 1_024 {
        let mb = size_kb as f32 / 1_024.0;
        let _ = write!(buf, "{mb:.1} MB");
    } else {
        let _ = write!(buf, "{size_kb} KB");
    }
}

#[inline]
const fn with_alpha(col: u32, alpha: u8) -> u32 {
    im_col32(im_col32_r(col), im_col32_g(col), im_col32_b(col), alpha)
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    h.windows(n.len())
        .any(|win| win.iter().zip(n.iter()).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    #[test]
    fn new_sample_covers_all_asset_kinds() {
        let state = AssetBrowserState::new_sample();
        assert!(!state.entries.is_empty());
        assert!(state.grid_mode);
        assert!(state.thumb_size >= THUMB_SIZE_MIN && state.thumb_size <= THUMB_SIZE_MAX);

        for kind in AssetKind::ALL {
            assert!(
                state.entries.iter().any(|e| e.kind == kind),
                "missing sample entry for {kind:?}"
            );
        }

        // Verify unique IDs and non-empty metadata.
        for (i, entry) in state.entries.iter().enumerate() {
            assert!(!entry.name.is_empty());
            assert!(!entry.path.is_empty());
            assert!(!state.entries[i + 1..].iter().any(|other| other.id == entry.id));
        }
    }

    #[test]
    fn filter_matches_name_and_path_case_insensitively() {
        let mut state = AssetBrowserState::new_sample();
        assert_eq!(state.filtered_indices().len(), state.entries.len());

        // Match by name (mixed case).
        state.filter = "BRICK".to_string();
        let idxs = state.filtered_indices();
        assert_eq!(idxs.len(), 1);
        assert_eq!(state.entries[idxs[0]].name, "brick_albedo");

        // Match by path directory segment.
        state.filter = "ASSETS/SHADERS/".to_string();
        let shader_idxs = state.filtered_indices();
        assert_eq!(shader_idxs.len(), 2);
        assert!(shader_idxs
            .iter()
            .all(|&i| state.entries[i].kind == AssetKind::Shader));

        // Whitespace-only query shows all entries.
        state.filter = "   ".to_string();
        assert_eq!(state.filtered_indices().len(), state.entries.len());

        // Non-matching query returns empty.
        state.filter = "definitely_no_such_asset".to_string();
        assert!(state.filtered_indices().is_empty());
    }

    #[test]
    fn kind_filter_narrows_and_combines_with_text_filter() {
        let mut state = AssetBrowserState::new_sample();
        state.set_kind_filter(Some(AssetKind::Mesh));
        let mesh_idxs = state.filtered_indices();
        assert!(!mesh_idxs.is_empty());
        assert!(mesh_idxs
            .iter()
            .all(|&i| state.entries[i].kind == AssetKind::Mesh));

        // Combine kind filter and text filter.
        state.filter = "hero".to_string();
        let combined = state.filtered_indices();
        assert_eq!(combined.len(), 1);
        assert_eq!(state.entries[combined[0]].name, "hero_mech");

        // Conflicting filters yield no results.
        state.set_kind_filter(Some(AssetKind::Audio));
        assert!(state.filtered_indices().is_empty());

        state.clear_filters();
        assert!(state.filter.is_empty());
        assert_eq!(state.kind_filter, None);
        assert_eq!(state.filtered_indices().len(), state.entries.len());
    }

    #[test]
    fn view_toggle_and_thumb_size_clamp() {
        let mut state = AssetBrowserState::new_sample();
        assert!(state.grid_mode);

        state.toggle_view();
        assert!(!state.grid_mode);

        state.toggle_view();
        assert!(state.grid_mode);

        state.thumb_size = 10.0;
        state.clamp_thumb_size();
        assert_eq!(state.thumb_size, THUMB_SIZE_MIN);

        state.thumb_size = 500.0;
        state.clamp_thumb_size();
        assert_eq!(state.thumb_size, THUMB_SIZE_MAX);
    }

    #[test]
    fn draw_asset_browser_renders_grid_and_list_modes() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut state = AssetBrowserState::new_sample();
        // Give one texture a non-zero GPU texture handle to exercise textured quad path.
        if let Some(tex) = state.entries.iter_mut().find(|e| e.kind == AssetKind::Texture) {
            tex.tex_id = 42;
        }

        for grid in [true, false] {
            state.grid_mode = grid;
            ctx.new_frame();
            ctx.set_next_window_pos(Vec2::new(10.0, 10.0), Cond::ALWAYS);
            ctx.set_next_window_size(Vec2::new(640.0, 420.0), Cond::ALWAYS);
            ctx.begin("Asset Browser");
            let selected = draw_asset_browser(&mut ctx, &mut state);
            ctx.end();
            let dd = ctx.render();
            assert!(dd.valid);
            assert!(!dd.vertices.is_empty());
            assert!(!dd.indices.is_empty());
            assert_eq!(selected, None);
        }
    }

    #[test]
    fn draw_asset_browser_click_selects_row_in_list_mode() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut state = AssetBrowserState::new_sample();
        state.grid_mode = false;
        let expected_id = state.entries[0].id;

        let run_frame = |c: &mut Context, s: &mut AssetBrowserState| -> Option<u32> {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(640.0, 420.0), Cond::ALWAYS);
            c.begin_ex(
                "Assets",
                None,
                WindowFlags::NO_TITLE_BAR | WindowFlags::NO_RESIZE | WindowFlags::NO_SCROLLBAR,
            );
            let clicked = draw_asset_browser(c, s);
            c.end();
            c.render();
            clicked
        };

        // Frame 1: warm up layout and child window rects.
        assert_eq!(run_frame(&mut ctx, &mut state), None);

        let child = ctx
            .windows
            .iter()
            .find(|w| w.name == "##asset_list")
            .expect("asset list child window exists");
        let row_h = ctx.get_frame_height().max(22.0);
        let header_h = ctx.fonts.font_size + ctx.style.item_spacing.y + 3.0 + ctx.style.item_spacing.y;
        let click_x = child.work_rect.min.x + 40.0;
        let click_y = child.work_rect.min.y + header_h + row_h * 0.5;

        // Frame 2: mouse press down over row 0.
        ctx.add_mouse_pos_event(click_x, click_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        let _ = run_frame(&mut ctx, &mut state);

        // Frame 3: mouse release triggers selection and returns newly selected asset ID.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let clicked = run_frame(&mut ctx, &mut state);
        assert_eq!(clicked, Some(expected_id));
        assert_eq!(state.selected_id, Some(expected_id));
        assert_eq!(state.selected_entry().map(|e| e.id), Some(expected_id));
    }

    #[test]
    fn thumbnail_draws_only_its_atlas_tile() {
        let mut entry = AssetEntry::new(1, "cube", "cube.glb", AssetKind::Mesh, 1, 0);
        let (uv0, uv1) = (Vec2::new(0.25, 0.5), Vec2::new(0.5, 0.75));
        entry.set_thumbnail(9, uv0, uv1);
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        draw_thumbnail(&mut dl, Rect::from_coords(0.0, 0.0, 32.0, 32.0), &entry);
        let has = |uv: Vec2| dl.vtx_buffer.iter().any(|v| v.uv == [uv.x, uv.y]);
        assert!(has(uv0) && has(uv1));
        assert!(!has(Vec2::ONE));
    }
}

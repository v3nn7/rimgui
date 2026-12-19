// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

#ifndef RIMGUI_H
#define RIMGUI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RimGuiContext RimGuiContext;

typedef struct RimGuiVec2 {
    float x;
    float y;
} RimGuiVec2;

typedef struct RimGuiVec4 {
    float x;
    float y;
    float z;
    float w;
} RimGuiVec4;

typedef struct RimGuiVertex {
    float pos[2];
    float uv[2];
    uint32_t col;
} RimGuiVertex;

typedef struct RimGuiDrawCmd {
    float clip_rect[4];
    uint64_t texture_id;
    uint32_t vtx_offset;
    uint32_t idx_offset;
    uint32_t elem_count;
} RimGuiDrawCmd;

typedef struct RimGuiDrawData {
    bool valid;
    const RimGuiVertex *vertices;
    size_t vertices_len;
    const uint32_t *indices;
    size_t indices_len;
    const RimGuiDrawCmd *commands;
    size_t commands_len;
    float display_pos[2];
    float display_size[2];
    float framebuffer_scale[2];
} RimGuiDrawData;

typedef struct RimGuiFontTexture {
    uint32_t width;
    uint32_t height;
    uint8_t *rgba8;
    size_t len;
} RimGuiFontTexture;

/* Context & Font Atlas */
RimGuiContext *rimgui_create_context(void);
void rimgui_destroy_context(RimGuiContext *ctx);
RimGuiFontTexture rimgui_build_builtin_font_atlas(RimGuiContext *ctx, uint64_t tex_id);
void rimgui_free_font_texture(RimGuiFontTexture tex);

/* Frame Lifecycle */
void rimgui_new_frame(RimGuiContext *ctx);
void rimgui_end_frame(RimGuiContext *ctx);
RimGuiDrawData rimgui_render(RimGuiContext *ctx);
RimGuiDrawData rimgui_get_draw_data(const RimGuiContext *ctx);

/* Input / IO */
void rimgui_set_display_size(RimGuiContext *ctx, float width, float height);
void rimgui_set_delta_time(RimGuiContext *ctx, float dt);
void rimgui_add_mouse_pos_event(RimGuiContext *ctx, float x, float y);
void rimgui_add_mouse_button_event(RimGuiContext *ctx, uint8_t button, bool down);
void rimgui_add_mouse_wheel_event(RimGuiContext *ctx, float wheel_x, float wheel_y);
void rimgui_add_key_event(RimGuiContext *ctx, uint16_t key, bool down);
void rimgui_add_input_character(RimGuiContext *ctx, uint32_t codepoint);
bool rimgui_want_capture_mouse(const RimGuiContext *ctx);
bool rimgui_want_capture_keyboard(const RimGuiContext *ctx);
bool rimgui_want_text_input(const RimGuiContext *ctx);

/* Windows */
void rimgui_set_next_window_pos(RimGuiContext *ctx, RimGuiVec2 pos, uint32_t cond);
void rimgui_set_next_window_size(RimGuiContext *ctx, RimGuiVec2 size, uint32_t cond);
void rimgui_set_next_window_collapsed(RimGuiContext *ctx, bool collapsed, uint32_t cond);
bool rimgui_begin(RimGuiContext *ctx, const char *name);
bool rimgui_begin_ex(RimGuiContext *ctx, const char *name, bool *open, uint32_t flags);
void rimgui_end(RimGuiContext *ctx);

/* Layout & ID Stack */
void rimgui_same_line(RimGuiContext *ctx);
void rimgui_new_line(RimGuiContext *ctx);
void rimgui_spacing(RimGuiContext *ctx);
void rimgui_separator(RimGuiContext *ctx);
void rimgui_dummy(RimGuiContext *ctx, RimGuiVec2 size);
void rimgui_indent(RimGuiContext *ctx, float indent_w);
void rimgui_unindent(RimGuiContext *ctx, float indent_w);
void rimgui_push_id_str(RimGuiContext *ctx, const char *label);
void rimgui_push_id_int(RimGuiContext *ctx, int32_t n);
void rimgui_pop_id(RimGuiContext *ctx);

/* Widgets */
void rimgui_text(RimGuiContext *ctx, const char *label);
void rimgui_text_colored(RimGuiContext *ctx, uint32_t col, const char *label);
void rimgui_text_disabled(RimGuiContext *ctx, const char *label);
bool rimgui_button(RimGuiContext *ctx, const char *label);
bool rimgui_button_ex(RimGuiContext *ctx, const char *label, RimGuiVec2 size);
bool rimgui_small_button(RimGuiContext *ctx, const char *label);
bool rimgui_checkbox(RimGuiContext *ctx, const char *label, bool *v);
bool rimgui_radio_button(RimGuiContext *ctx, const char *label, bool active);
bool rimgui_radio_button_int(RimGuiContext *ctx, const char *label, int32_t *v, int32_t v_button);
bool rimgui_slider_float(RimGuiContext *ctx, const char *label, float *v, float v_min, float v_max);
bool rimgui_slider_int(RimGuiContext *ctx, const char *label, int32_t *v, int32_t v_min, int32_t v_max);
bool rimgui_drag_float(RimGuiContext *ctx, const char *label, float *v, float v_speed, float v_min, float v_max);
bool rimgui_drag_int(RimGuiContext *ctx, const char *label, int32_t *v, float v_speed, int32_t v_min, int32_t v_max);
void rimgui_progress_bar(RimGuiContext *ctx, float fraction);
bool rimgui_selectable(RimGuiContext *ctx, const char *label, bool selected);
bool rimgui_collapsing_header(RimGuiContext *ctx, const char *label);
bool rimgui_tree_node(RimGuiContext *ctx, const char *label);
void rimgui_tree_pop(RimGuiContext *ctx);

/* Tables */
bool rimgui_begin_table(RimGuiContext *ctx, const char *str_id, size_t columns, uint32_t flags);
void rimgui_table_setup_column(RimGuiContext *ctx, const char *label, uint32_t flags, float init_width_or_weight);
void rimgui_table_headers_row(RimGuiContext *ctx);
void rimgui_table_next_row(RimGuiContext *ctx);
bool rimgui_table_next_column(RimGuiContext *ctx);
bool rimgui_table_set_column_index(RimGuiContext *ctx, int32_t column_n);
void rimgui_end_table(RimGuiContext *ctx);

/* Style */
void rimgui_push_style_color(RimGuiContext *ctx, uint32_t col_idx, RimGuiVec4 val);
void rimgui_pop_style_color(RimGuiContext *ctx, size_t count);

/* Disabled Scopes & Clipboard */
void rimgui_begin_disabled(RimGuiContext *ctx, bool disabled);
void rimgui_end_disabled(RimGuiContext *ctx);
void rimgui_set_clipboard_text(RimGuiContext *ctx, const char *text);
const char *rimgui_get_clipboard_text(const RimGuiContext *ctx, size_t *out_len);
bool rimgui_clipboard_dirty(const RimGuiContext *ctx);
void rimgui_clear_clipboard_dirty(RimGuiContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* RIMGUI_H */

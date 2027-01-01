// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui 1:1 drag-and-drop subsystem (`BeginDragDropSource`,
//! `SetDragDropPayload`, `BeginDragDropTarget`, `AcceptDragDropPayload`).
//!
//! Pure safe Rust with zero external dependencies and zero per-frame heap
//! allocations after warmup:
//! - Payloads up to [`LOCAL_PAYLOAD_BUF_SIZE`] (16 bytes) live in an inline
//!   stack array, matching Dear ImGui's `DragDropPayloadBufLocal[16]`.
//! - Larger payloads reuse an internal `Vec<u8>` buffer via `.clear()` and
//!   `.extend_from_slice()`, retaining heap capacity across drags.
//! - Payload type tags (max [`MAX_PAYLOAD_TYPE_LEN`] bytes) are stored in a
//!   fixed-capacity [`StackFmt`].

use core::fmt::Write as _;

use crate::context::Context;
use crate::define_flags;
use crate::types::{
    Col, Cond, DrawFlags, Id, ItemStatusFlags, MouseButton, Rect, StackFmt, WindowIdx, hash_data,
    hash_str,
};
use crate::widgets::{begin_tooltip, end_tooltip};

/// Maximum UTF-8 byte length of a drag-and-drop payload type identifier
/// (matches Dear ImGui's `char DataType[32 + 1]`).
pub const MAX_PAYLOAD_TYPE_LEN: usize = 32;

/// Inline byte buffer size matching Dear ImGui's `DragDropPayloadBufLocal[16]`.
/// Payloads at or below this size never allocate on the heap.
pub const LOCAL_PAYLOAD_BUF_SIZE: usize = 16;

// ---------------------------------------------------------------------------
// DragDropFlags (ImGuiDragDropFlags_)
// ---------------------------------------------------------------------------

define_flags! {
    /// Drag-and-drop behavior flags matching Dear ImGui's `ImGuiDragDropFlags_`.
    pub struct DragDropFlags(u32) {
        const NONE = 0;

        // BeginDragDropSource() flags
        /// Disable preview tooltip while dragging (`ImGuiDragDropFlags_SourceNoPreviewTooltip`).
        const SOURCE_NO_PREVIEW_TOOLTIP = 1 << 0;
        /// Do not disable hover on other widgets while dragging (`ImGuiDragDropFlags_SourceNoDisableHover`).
        const SOURCE_NO_DISABLE_HOVER = 1 << 1;
        /// Disable automatic hold-to-open for hovered tree nodes/headers (`ImGuiDragDropFlags_SourceNoHoldToOpenOthers`).
        const SOURCE_NO_HOLD_TO_OPEN_OTHERS = 1 << 2;
        /// Allow items without a unique ID to act as drag sources (`ImGuiDragDropFlags_SourceAllowNullID`).
        const SOURCE_ALLOW_NULL_ID = 1 << 3;
        /// Payload originates outside the UI, e.g. OS file drag (`ImGuiDragDropFlags_SourceExtern`).
        const SOURCE_EXTERN = 1 << 4;
        /// Automatically expire the payload if the source stops submitting (`ImGuiDragDropFlags_PayloadAutoExpire`).
        const PAYLOAD_AUTO_EXPIRE = 1 << 5;
        /// Legacy alias matching `ImGuiDragDropFlags_SourceAutoExpirePayload`.
        const SOURCE_AUTO_EXPIRE_PAYLOAD = Self::PAYLOAD_AUTO_EXPIRE.0;
        /// Hint that the payload may not cross UI contexts (`ImGuiDragDropFlags_PayloadNoCrossContext`).
        const PAYLOAD_NO_CROSS_CONTEXT = 1 << 6;
        /// Hint that the payload may not cross process boundaries (`ImGuiDragDropFlags_PayloadNoCrossProcess`).
        const PAYLOAD_NO_CROSS_PROCESS = 1 << 7;

        // AcceptDragDropPayload() flags
        /// Accept payload before mouse button release for live preview (`ImGuiDragDropFlags_AcceptBeforeDelivery`).
        const ACCEPT_BEFORE_DELIVERY = 1 << 10;
        /// Suppress drawing the default `Col::DragDropTarget` border (`ImGuiDragDropFlags_AcceptNoDrawDefaultRect`).
        const ACCEPT_NO_DRAW_DEFAULT_RECT = 1 << 11;
        /// Request hiding the source preview tooltip while hovering this target (`ImGuiDragDropFlags_AcceptNoPreviewTooltip`).
        const ACCEPT_NO_PREVIEW_TOOLTIP = 1 << 12;
        /// Convenience combination to peek payload without drawing the default rect (`ImGuiDragDropFlags_AcceptPeekOnly`).
        const ACCEPT_PEEK_ONLY = Self::ACCEPT_BEFORE_DELIVERY.0 | Self::ACCEPT_NO_DRAW_DEFAULT_RECT.0;
    }
}

// ---------------------------------------------------------------------------
// DragDropPayload (ImGuiPayload)
// ---------------------------------------------------------------------------

/// Active drag-and-drop payload matching Dear ImGui's `ImGuiPayload`.
///
/// Uses an inline [`LOCAL_PAYLOAD_BUF_SIZE`]-byte fast path plus a reusable
/// heap `Vec<u8>` overflow buffer so repeated drags perform zero allocations
/// after warmup.
#[derive(Clone, Debug)]
pub struct DragDropPayload {
    local_buf: [u8; LOCAL_PAYLOAD_BUF_SIZE],
    heap_buf: Vec<u8>,
    data_size: usize,
    pub source_id: Id,
    pub source_parent_id: Id,
    pub data_frame_count: i32,
    data_type: StackFmt<MAX_PAYLOAD_TYPE_LEN>,
    pub preview: bool,
    pub delivery: bool,
}

impl Default for DragDropPayload {
    fn default() -> Self {
        Self::new()
    }
}

impl DragDropPayload {
    /// Creates an empty payload with no heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            local_buf: [0; LOCAL_PAYLOAD_BUF_SIZE],
            heap_buf: Vec::new(),
            data_size: 0,
            source_id: Id::INVALID,
            source_parent_id: Id::INVALID,
            data_frame_count: -1,
            data_type: StackFmt::new(),
            preview: false,
            delivery: false,
        }
    }

    /// Clears payload metadata and logical length while preserving heap buffer capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.data_size = 0;
        self.heap_buf.clear();
        self.source_id = Id::INVALID;
        self.source_parent_id = Id::INVALID;
        self.data_frame_count = -1;
        self.data_type.clear();
        self.preview = false;
        self.delivery = false;
    }

    /// Returns the raw payload bytes.
    #[inline]
    pub fn data(&self) -> &[u8] {
        if self.data_size <= LOCAL_PAYLOAD_BUF_SIZE {
            &self.local_buf[..self.data_size]
        } else {
            &self.heap_buf[..self.data_size]
        }
    }

    /// Returns the payload byte length (`ImGuiPayload::DataSize`).
    #[inline]
    pub const fn data_size(&self) -> usize {
        self.data_size
    }

    /// Returns `true` when the payload contains zero bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.data_size == 0
    }

    /// Returns the payload type tag (`ImGuiPayload::DataType`).
    #[inline]
    pub fn data_type(&self) -> &str {
        self.data_type.as_str()
    }

    /// Returns `true` if the payload's type tag equals `expected` (`ImGuiPayload::IsDataType`).
    #[inline]
    pub fn is_data_type(&self, expected: &str) -> bool {
        self.data_type.as_str() == expected
    }

    /// Sets the payload type tag. Returns `false` if truncated to [`MAX_PAYLOAD_TYPE_LEN`].
    #[inline]
    pub fn set_data_type(&mut self, type_str: &str) -> bool {
        self.data_type.clear();
        self.data_type.write_str(type_str).is_ok()
    }

    /// Replaces the payload bytes, using the inline stack buffer for
    /// `bytes.len() <= LOCAL_PAYLOAD_BUF_SIZE` and reusing `heap_buf` otherwise.
    #[inline]
    pub fn set_bytes(&mut self, bytes: &[u8]) {
        self.data_size = bytes.len();
        if bytes.len() <= LOCAL_PAYLOAD_BUF_SIZE {
            self.local_buf[..bytes.len()].copy_from_slice(bytes);
            self.heap_buf.clear();
        } else {
            self.heap_buf.clear();
            self.heap_buf.extend_from_slice(bytes);
        }
    }

    /// Returns `true` when the payload is currently stored in the inline local buffer.
    #[inline]
    pub const fn is_inline(&self) -> bool {
        self.data_size <= LOCAL_PAYLOAD_BUF_SIZE
    }

    /// Returns the retained capacity of the heap overflow buffer.
    #[inline]
    pub fn heap_capacity(&self) -> usize {
        self.heap_buf.capacity()
    }

    /// Returns `true` when hovering a matching drop target (`ImGuiPayload::IsPreview`).
    #[inline]
    pub const fn is_preview(&self) -> bool {
        self.preview
    }

    /// Returns `true` on the drop delivery frame (`ImGuiPayload::IsDelivery`).
    #[inline]
    pub const fn is_delivery(&self) -> bool {
        self.delivery
    }

    /// Interprets the payload bytes as UTF-8 text when valid.
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        core::str::from_utf8(self.data()).ok()
    }

    /// Reads a little-endian `i32` when the payload is exactly 4 bytes.
    #[inline]
    pub fn read_i32_le(&self) -> Option<i32> {
        let b: [u8; 4] = self.data().try_into().ok()?;
        Some(i32::from_le_bytes(b))
    }

    /// Reads a little-endian `u32` when the payload is exactly 4 bytes.
    #[inline]
    pub fn read_u32_le(&self) -> Option<u32> {
        let b: [u8; 4] = self.data().try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }

    /// Reads a little-endian `u64` when the payload is exactly 8 bytes.
    #[inline]
    pub fn read_u64_le(&self) -> Option<u64> {
        let b: [u8; 8] = self.data().try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }

    /// Reads a little-endian `f32` when the payload is exactly 4 bytes.
    #[inline]
    pub fn read_f32_le(&self) -> Option<f32> {
        let b: [u8; 4] = self.data().try_into().ok()?;
        Some(f32::from_le_bytes(b))
    }
}

// ---------------------------------------------------------------------------
// DragDropContext (ImGuiContext drag-drop fields)
// ---------------------------------------------------------------------------

/// Standalone drag-and-drop state mirroring Dear ImGui's `DragDrop*` fields
/// on `ImGuiContext`.
///
/// Call [`DragDropContext::begin_frame`] (or [`drag_drop_new_frame`]) once per
/// frame after `ctx.new_frame()`.
#[derive(Clone, Debug)]
pub struct DragDropContext {
    pub active: bool,
    pub within_source: bool,
    pub within_target: bool,
    pub source_flags: DragDropFlags,
    pub source_frame_count: i32,
    pub mouse_button: MouseButton,
    pub payload: DragDropPayload,
    pub target_rect: Rect,
    pub target_clip_rect: Rect,
    pub target_id: Id,
    pub target_window_idx: WindowIdx,
    pub accept_flags: DragDropFlags,
    pub accept_id_curr_rect_surface: f32,
    pub accept_id_curr: Id,
    pub accept_id_prev: Id,
    pub accept_frame_count: i32,
    pub hold_just_pressed_id: Id,
    pub extern_delivered: bool,
    source_tooltip_open: bool,
}

impl Default for DragDropContext {
    fn default() -> Self {
        Self::new()
    }
}

impl DragDropContext {
    /// Creates an idle drag-and-drop context with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            active: false,
            within_source: false,
            within_target: false,
            source_flags: DragDropFlags::NONE,
            source_frame_count: -1,
            mouse_button: MouseButton::Left,
            payload: DragDropPayload::new(),
            target_rect: Rect::ZERO,
            target_clip_rect: Rect::ZERO,
            target_id: Id::INVALID,
            target_window_idx: WindowIdx::INVALID,
            accept_flags: DragDropFlags::NONE,
            accept_id_curr_rect_surface: f32::MAX,
            accept_id_curr: Id::INVALID,
            accept_id_prev: Id::INVALID,
            accept_frame_count: -1,
            hold_just_pressed_id: Id::INVALID,
            extern_delivered: false,
            source_tooltip_open: false,
        }
    }

    /// Advances per-frame drag-and-drop state and expires finished drags.
    ///
    /// Call once per frame immediately after `ctx.new_frame()`.
    pub fn begin_frame(&mut self, ctx: &Context) {
        if !self.active {
            self.accept_id_prev = Id::INVALID;
            self.accept_id_curr = Id::INVALID;
            self.accept_id_curr_rect_surface = f32::MAX;
            self.within_source = false;
            self.within_target = false;
            self.source_tooltip_open = false;
            return;
        }

        let is_extern = self.source_flags.contains(DragDropFlags::SOURCE_EXTERN);
        let auto_expire = self
            .source_flags
            .contains(DragDropFlags::PAYLOAD_AUTO_EXPIRE);

        // Expire completed external drags or auto-expiring sources that stopped submitting.
        if (is_extern && self.extern_delivered)
            || (auto_expire
                && self.source_frame_count >= 0
                && self.source_frame_count + 1 < ctx.frame_count)
        {
            self.clear_drag_drop();
            return;
        }

        // Internal drags stay active through the release frame so targets can observe delivery,
        // then clear on the following frame.
        if !is_extern {
            let btn_idx = self.mouse_button.index();
            if !ctx.io.mouse_down[btn_idx] && !ctx.io.mouse_released[btn_idx] {
                self.clear_drag_drop();
                return;
            }
        }

        self.accept_id_prev = self.accept_id_curr;
        self.accept_id_curr = Id::INVALID;
        self.accept_id_curr_rect_surface = f32::MAX;
        self.within_source = false;
        self.within_target = false;
        self.source_tooltip_open = false;
        self.hold_just_pressed_id = Id::INVALID;

        if self.accept_frame_count >= 0 && self.accept_frame_count + 1 < ctx.frame_count {
            self.accept_flags = DragDropFlags::NONE;
        }
    }

    /// Clears the active drag-and-drop operation while keeping the payload
    /// buffer's allocated capacity intact (`ImGui::ClearDragDrop`).
    #[inline]
    pub fn clear_drag_drop(&mut self) {
        self.active = false;
        self.within_source = false;
        self.within_target = false;
        self.source_flags = DragDropFlags::NONE;
        self.source_frame_count = -1;
        self.mouse_button = MouseButton::Left;
        self.source_tooltip_open = false;
        self.extern_delivered = false;
        self.payload.clear();
        self.target_rect = Rect::ZERO;
        self.target_clip_rect = Rect::ZERO;
        self.target_id = Id::INVALID;
        self.target_window_idx = WindowIdx::INVALID;
        self.accept_flags = DragDropFlags::NONE;
        self.accept_id_curr_rect_surface = f32::MAX;
        self.accept_id_curr = Id::INVALID;
        self.accept_id_prev = Id::INVALID;
        self.accept_frame_count = -1;
        self.hold_just_pressed_id = Id::INVALID;
    }

    /// Returns `true` when a drag-and-drop operation is currently active.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Returns the currently active payload, or `None` when idle (`ImGui::GetDragDropPayload`).
    #[inline]
    pub const fn get_payload(&self) -> Option<&DragDropPayload> {
        if self.active {
            Some(&self.payload)
        } else {
            None
        }
    }

    /// Returns `true` if a matching drop target accepted the payload on this or
    /// the previous frame (`ImGui::IsDragDropPayloadBeingAccepted`).
    #[inline]
    pub const fn is_payload_being_accepted(&self, frame_count: i32) -> bool {
        self.active
            && self.accept_frame_count >= 0
            && (self.accept_frame_count == frame_count || self.accept_frame_count == frame_count - 1)
    }

    /// Returns `true` when hovered tree nodes/headers are allowed to auto-open
    /// while dragging (i.e. `SOURCE_NO_HOLD_TO_OPEN_OTHERS` is not set).
    #[inline]
    pub const fn is_hold_to_open_enabled(&self) -> bool {
        self.active
            && !self
                .source_flags
                .contains(DragDropFlags::SOURCE_NO_HOLD_TO_OPEN_OTHERS)
    }

    /// Signals delivery on the current frame for an active `SOURCE_EXTERN` drag.
    #[inline]
    pub fn mark_extern_delivered(&mut self) {
        if self.active && self.source_flags.contains(DragDropFlags::SOURCE_EXTERN) {
            self.extern_delivered = true;
        }
    }

    /// Returns the retained capacity of the payload heap overflow buffer.
    #[inline]
    pub fn payload_heap_capacity(&self) -> usize {
        self.payload.heap_capacity()
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Computes a deterministic ID from a window ID and rectangle coordinates
/// (matches Dear ImGui's `ImGuiWindow::GetIDFromRectangle`).
#[inline]
fn id_from_rect(win_id: Id, rect: Rect) -> Id {
    let mut bytes = [0u8; 16];
    bytes[0..4].copy_from_slice(&rect.min.x.to_bits().to_le_bytes());
    bytes[4..8].copy_from_slice(&rect.min.y.to_bits().to_le_bytes());
    bytes[8..12].copy_from_slice(&rect.max.x.to_bits().to_le_bytes());
    bytes[12..16].copy_from_slice(&rect.max.y.to_bits().to_le_bytes());
    hash_data(&bytes, win_id.raw())
}

// ---------------------------------------------------------------------------
// Public API (matches Dear ImGui 1:1 with RimGui `_ex` pairs)
// ---------------------------------------------------------------------------

/// Advances drag-and-drop state for a new frame. Wrapper over [`DragDropContext::begin_frame`].
#[inline]
pub fn drag_drop_new_frame(dd: &mut DragDropContext, ctx: &Context) {
    dd.begin_frame(ctx);
}

/// Clears the active drag-and-drop operation (`ImGui::ClearDragDrop`).
#[inline]
pub fn clear_drag_drop(dd: &mut DragDropContext) {
    dd.clear_drag_drop();
}

/// Returns `true` if a drag-and-drop operation is active.
#[inline]
pub const fn is_drag_drop_active(dd: &DragDropContext) -> bool {
    dd.is_active()
}

/// Returns the active drag-and-drop payload, if any (`ImGui::GetDragDropPayload`).
#[inline]
pub const fn get_drag_drop_payload(dd: &DragDropContext) -> Option<&DragDropPayload> {
    dd.get_payload()
}

/// Returns `true` if the active payload is being accepted by a target on the
/// current or previous frame (`ImGui::IsDragDropPayloadBeingAccepted`).
#[inline]
pub const fn is_drag_drop_payload_being_accepted(dd: &DragDropContext, ctx: &Context) -> bool {
    dd.is_payload_being_accepted(ctx.frame_count)
}

/// Begins a drag-and-drop source with default flags (`ImGui::BeginDragDropSource`).
#[inline]
pub fn begin_drag_drop_source(dd: &mut DragDropContext, ctx: &mut Context) -> bool {
    begin_drag_drop_source_ex(dd, ctx, DragDropFlags::NONE)
}

/// Begins a drag-and-drop source for the last submitted item (`ImGui::BeginDragDropSource`).
///
/// When this returns `true`, call [`set_drag_drop_payload`] / [`set_drag_drop_payload_ex`],
/// optionally emit tooltip preview widgets, and finish with [`end_drag_drop_source`].
pub fn begin_drag_drop_source_ex(
    dd: &mut DragDropContext,
    ctx: &mut Context,
    flags: DragDropFlags,
) -> bool {
    if !ctx.current_window_idx.is_valid() {
        return false;
    }

    let is_extern = flags.contains(DragDropFlags::SOURCE_EXTERN);
    if !is_extern && ctx.is_disabled() {
        return false;
    }

    let mut source_id = ctx.last_item_data.id;
    let source_rect = ctx.last_item_data.rect;
    let (win_id, parent_id) = {
        let win = ctx.current_window();
        (win.id, win.id_stack.last().copied().unwrap_or(win.id))
    };

    let (mouse_button, source_drag_active) = if is_extern {
        if !source_id.is_valid() {
            source_id = hash_str(b"#SOURCE_EXTERN", 0);
        }
        (MouseButton::Left, true)
    } else {
        if !source_id.is_valid() {
            if !flags.contains(DragDropFlags::SOURCE_ALLOW_NULL_ID) {
                return false;
            }
            source_id = id_from_rect(win_id, source_rect);
        }

        let btn = ctx.active_id_mouse_button.unwrap_or(MouseButton::Left);
        let already_this_source = dd.active
            && !dd.source_flags.contains(DragDropFlags::SOURCE_EXTERN)
            && dd.payload.source_id == source_id;
        let mouse_down = ctx.io.mouse_down[btn.index()];
        let dragging = ctx.io.is_mouse_dragging(btn, -1.0);
        let click_pos = ctx.io.mouse_clicked_pos[btn.index()];

        let active = mouse_down
            && (already_this_source
                || (dragging
                    && (ctx.active_id == source_id
                        || (flags.contains(DragDropFlags::SOURCE_ALLOW_NULL_ID)
                            && !dd.active
                            && ctx.hovered_window_idx == ctx.current_window_idx
                            && ctx.io.is_mouse_pos_valid(click_pos)
                            && source_rect.contains(click_pos)))));
        (btn, active)
    };

    if !source_drag_active {
        return false;
    }

    if !dd.active || dd.payload.source_id != source_id {
        dd.clear_drag_drop();
        dd.active = true;
        dd.payload.source_id = source_id;
        dd.payload.source_parent_id = parent_id;
        dd.mouse_button = mouse_button;
    }

    dd.source_flags = flags;
    dd.source_frame_count = ctx.frame_count;
    dd.within_source = true;

    if !is_extern {
        ctx.keep_alive_id(source_id);
        if !flags.contains(DragDropFlags::SOURCE_NO_DISABLE_HOVER) {
            ctx.hovered_id = Id::INVALID;
            ctx.hovered_id_allow_overlap = false;
        }
    }

    let show_tooltip = !flags.contains(DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP)
        && !dd.accept_flags.contains(DragDropFlags::ACCEPT_NO_PREVIEW_TOOLTIP);
    if show_tooltip {
        let _ = begin_tooltip(ctx);
        dd.source_tooltip_open = true;
    } else {
        dd.source_tooltip_open = false;
    }

    true
}

/// Sets the payload bytes for the active drag source with default condition
/// (`Cond::ALWAYS`, matching `ImGui::SetDragDropPayload`).
///
/// Returns `true` if a drop target is currently accepting the payload.
#[inline]
pub fn set_drag_drop_payload(
    dd: &mut DragDropContext,
    ctx: &Context,
    type_str: &str,
    data: &[u8],
) -> bool {
    set_drag_drop_payload_ex(dd, ctx, type_str, data, Cond::NONE)
}

/// Sets the payload bytes for the active drag source using `cond`
/// (`ImGui::SetDragDropPayload`).
///
/// Returns `false` if called outside a matching `begin_drag_drop_source` scope
/// or if `type_str` is empty / longer than [`MAX_PAYLOAD_TYPE_LEN`] bytes.
/// Otherwise returns whether the payload is currently being accepted by a
/// drop target on this or the previous frame.
pub fn set_drag_drop_payload_ex(
    dd: &mut DragDropContext,
    ctx: &Context,
    type_str: &str,
    data: &[u8],
    cond: Cond,
) -> bool {
    if !dd.active || !dd.within_source || type_str.is_empty() || type_str.len() > MAX_PAYLOAD_TYPE_LEN
    {
        return false;
    }

    let eff_cond = if cond.is_empty() { Cond::ALWAYS } else { cond };
    let should_update = eff_cond.contains(Cond::ALWAYS)
        || (dd.payload.data_frame_count == -1
            && eff_cond.intersects(Cond::ONCE | Cond::FIRST_USE_EVER | Cond::APPEARING));

    if should_update {
        dd.payload.set_data_type(type_str);
        dd.payload.set_bytes(data);
        dd.payload.data_frame_count = ctx.frame_count;
    }

    dd.is_payload_being_accepted(ctx.frame_count)
}

/// Ends a drag-and-drop source scope (`ImGui::EndDragDropSource`).
pub fn end_drag_drop_source(dd: &mut DragDropContext, ctx: &mut Context) {
    assert!(
        dd.within_source,
        "end_drag_drop_source() called without matching begin_drag_drop_source()"
    );
    if dd.source_tooltip_open {
        end_tooltip(ctx);
        dd.source_tooltip_open = false;
    }
    dd.within_source = false;
}

/// Begins a drag-and-drop target over the last submitted item
/// (`ImGui::BeginDragDropTarget`).
///
/// Pair every `true` return with [`end_drag_drop_target`].
pub fn begin_drag_drop_target(dd: &mut DragDropContext, ctx: &Context) -> bool {
    if !dd.active || !ctx.current_window_idx.is_valid() {
        return false;
    }
    if !ctx
        .last_item_data
        .status_flags
        .contains(ItemStatusFlags::HOVERED_RECT)
    {
        return false;
    }

    let display_rect = if ctx
        .last_item_data
        .status_flags
        .contains(ItemStatusFlags::HAS_DISPLAY_RECT)
    {
        ctx.last_item_data.display_rect
    } else {
        ctx.last_item_data.rect
    };

    let id = if ctx.last_item_data.id.is_valid() {
        ctx.last_item_data.id
    } else {
        id_from_rect(ctx.current_window().id, display_rect)
    };

    begin_drag_drop_target_custom(dd, ctx, display_rect, id)
}

/// Begins a drag-and-drop target over an arbitrary rectangle and ID
/// (`ImGui::BeginDragDropTargetCustom`).
///
/// Pair every `true` return with [`end_drag_drop_target`].
pub fn begin_drag_drop_target_custom(
    dd: &mut DragDropContext,
    ctx: &Context,
    bb: Rect,
    id: Id,
) -> bool {
    if !dd.active || !ctx.current_window_idx.is_valid() || ctx.is_disabled() {
        return false;
    }
    if !ctx.io.is_mouse_pos_valid(ctx.io.mouse_pos) || !bb.contains(ctx.io.mouse_pos) {
        return false;
    }

    let hw = ctx.hovered_window_idx;
    if !hw.is_valid() || hw.as_usize() >= ctx.windows.len() {
        return false;
    }

    let cur_win = ctx.current_window();
    if ctx.windows[hw.as_usize()].root_window_idx != cur_win.root_window_idx {
        return false;
    }
    if !cur_win.clip_rect.contains(ctx.io.mouse_pos) {
        return false;
    }

    dd.target_rect = bb;
    dd.target_clip_rect = cur_win.clip_rect;
    dd.target_id = id;
    dd.target_window_idx = ctx.current_window_idx;
    dd.within_target = true;
    true
}

/// Accepts a drag-and-drop payload with default flags (`ImGui::AcceptDragDropPayload`).
#[inline]
pub fn accept_drag_drop_payload<'a>(
    dd: &'a mut DragDropContext,
    ctx: &mut Context,
    type_str: Option<&str>,
) -> Option<&'a DragDropPayload> {
    accept_drag_drop_payload_ex(dd, ctx, type_str, DragDropFlags::NONE)
}

/// Accepts a drag-and-drop payload matching `type_str` (or any type when `None`).
///
/// Uses Dear ImGui's smallest-surface-area tie-breaker across overlapping
/// targets: the winning target is confirmed on the following frame, draws the
/// default `Col::DragDropTarget` highlight rect (unless
/// [`DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT`] is set), and returns the
/// payload on delivery (or on preview frames when
/// [`DragDropFlags::ACCEPT_BEFORE_DELIVERY`] is set).
pub fn accept_drag_drop_payload_ex<'a>(
    dd: &'a mut DragDropContext,
    ctx: &mut Context,
    type_str: Option<&str>,
    flags: DragDropFlags,
) -> Option<&'a DragDropPayload> {
    if !dd.active || !dd.within_target || dd.payload.data_frame_count == -1 {
        return None;
    }

    if let Some(expected) = type_str
        && !dd.payload.is_data_type(expected)
    {
        return None;
    }

    // Resolve overlapping targets: smallest area wins; equal area prefers later target.
    let surface = dd.target_rect.area();
    if dd.accept_id_curr != dd.target_id && surface <= dd.accept_id_curr_rect_surface {
        dd.accept_id_curr = dd.target_id;
        dd.accept_id_curr_rect_surface = surface;
    }

    // Require one frame of arbitration before confirming the winning target.
    if dd.accept_id_prev != dd.target_id {
        return None;
    }

    dd.accept_frame_count = ctx.frame_count;
    dd.accept_flags = flags;

    if !flags.contains(DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT)
        && dd.target_window_idx.is_valid()
    {
        let win_idx = dd.target_window_idx.as_usize();
        if win_idx < ctx.windows.len() {
            let dl_idx = ctx.windows[win_idx].draw_list_idx;
            if dl_idx < ctx.draw_lists.len() {
                let col = ctx.get_color_u32(Col::DragDropTarget);
                let r = dd.target_rect.expand(3.5);
                let clip = dd.target_clip_rect.expand(3.5);
                let dl = &mut ctx.draw_lists[dl_idx];
                dl.push_clip_rect(clip.min, clip.max, false);
                dl.add_rect_ex(r.min, r.max, col, 0.0, DrawFlags::NONE, 2.0);
                dl.pop_clip_rect();
            }
        }
    }

    let is_extern = dd.source_flags.contains(DragDropFlags::SOURCE_EXTERN);
    let is_delivered = if is_extern {
        ctx.io.mouse_released[MouseButton::Left.index()] || dd.extern_delivered
    } else {
        ctx.io.mouse_released[dd.mouse_button.index()]
    };

    dd.payload.preview = true;
    dd.payload.delivery = is_delivered;

    if is_delivered || flags.contains(DragDropFlags::ACCEPT_BEFORE_DELIVERY) {
        Some(&dd.payload)
    } else {
        None
    }
}

/// Ends a drag-and-drop target scope (`ImGui::EndDragDropTarget`).
pub fn end_drag_drop_target(dd: &mut DragDropContext) {
    assert!(
        dd.within_target,
        "end_drag_drop_target() called without matching begin_drag_drop_target()"
    );
    dd.within_target = false;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ItemFlags, Vec2};

    fn setup_window(ctx: &mut Context) {
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(400.0, 300.0), Cond::ALWAYS);
        ctx.begin("DragDropTest");
    }

    #[test]
    fn payload_inline_and_heap_reuse_zero_realloc() {
        let mut p = DragDropPayload::new();
        assert!(p.is_inline());
        assert_eq!(p.heap_capacity(), 0);

        // Small payloads stay completely inline (zero heap allocation).
        p.set_data_type("INT");
        p.set_bytes(&42i32.to_le_bytes());
        assert!(p.is_inline());
        assert_eq!(p.heap_capacity(), 0);
        assert!(p.is_data_type("INT"));
        assert_eq!(p.read_i32_le(), Some(42));
        assert_eq!(p.data_size(), 4);

        // Exactly LOCAL_PAYLOAD_BUF_SIZE stays inline.
        let exact = [7u8; LOCAL_PAYLOAD_BUF_SIZE];
        p.set_bytes(&exact);
        assert!(p.is_inline());
        assert_eq!(p.heap_capacity(), 0);
        assert_eq!(p.data(), &exact);

        // Larger payload spills to heap once, then reuses capacity after clear().
        let large = vec![0xABu8; 64];
        p.set_bytes(&large);
        assert!(!p.is_inline());
        let cap = p.heap_capacity();
        assert!(cap >= 64);
        assert_eq!(p.data(), large.as_slice());

        p.clear();
        assert!(p.is_empty());
        assert!(p.is_inline());
        assert_eq!(p.heap_capacity(), cap);
        assert_eq!(p.data_type(), "");
        assert_eq!(p.data_frame_count, -1);

        let medium = vec![0xCDu8; 32];
        p.set_bytes(&medium);
        assert_eq!(p.heap_capacity(), cap);
        assert_eq!(p.data(), medium.as_slice());
    }

    #[test]
    fn full_drag_preview_and_delivery_lifecycle() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        let mut dd = DragDropContext::new();

        let src_id = Id(101);
        let src_bb = Rect::from_pos_size(Vec2::new(20.0, 40.0), Vec2::new(80.0, 30.0));
        let dst_id = Id(202);
        let dst_bb = Rect::from_pos_size(Vec2::new(200.0, 40.0), Vec2::new(100.0, 60.0));

        // Frame 1: press on source widget to activate it.
        ctx.add_mouse_pos_event(40.0, 50.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        ctx.set_active_id(src_id, ctx.current_window_idx);
        ctx.active_id_mouse_button = Some(MouseButton::Left);
        assert!(!begin_drag_drop_source(&mut dd, &mut ctx));
        ctx.end();
        ctx.end_frame();

        // Frame 2: drag onto target (exceeds drag threshold). First hover frame arbitrates target.
        ctx.add_mouse_pos_event(240.0, 60.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        assert!(begin_drag_drop_source_ex(
            &mut dd,
            &mut ctx,
            DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP
        ));
        assert!(!set_drag_drop_payload(&mut dd, &ctx, "ITEM", &99u32.to_le_bytes()));
        end_drag_drop_source(&mut dd, &mut ctx);
        assert!(is_drag_drop_active(&dd));

        ctx.item_add(dst_bb, dst_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        // Wrong type rejected.
        assert!(accept_drag_drop_payload(&mut dd, &mut ctx, Some("OTHER")).is_none());
        // First frame hovering target returns None while recording accept_id_curr.
        assert!(accept_drag_drop_payload(&mut dd, &mut ctx, Some("ITEM")).is_none());
        end_drag_drop_target(&mut dd);
        ctx.end();
        ctx.end_frame();

        // Frame 3: still hovering target with mouse down; ACCEPT_BEFORE_DELIVERY yields preview.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        assert!(begin_drag_drop_source_ex(
            &mut dd,
            &mut ctx,
            DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP
        ));
        // Cond::ONCE must keep earlier payload value intact.
        // Returns false here because target has not yet confirmed acceptance on this frame.
        assert!(!set_drag_drop_payload_ex(
            &mut dd,
            &ctx,
            "ITEM",
            &1234u32.to_le_bytes(),
            Cond::ONCE
        ));
        assert_eq!(get_drag_drop_payload(&dd).unwrap().read_u32_le(), Some(99));
        end_drag_drop_source(&mut dd, &mut ctx);

        ctx.item_add(dst_bb, dst_id);
        let dl_idx = ctx.current_window().draw_list_idx;
        let vtx_before = ctx.draw_lists[dl_idx].vtx_buffer.len();
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        let preview = accept_drag_drop_payload_ex(
            &mut dd,
            &mut ctx,
            Some("ITEM"),
            DragDropFlags::ACCEPT_BEFORE_DELIVERY,
        )
        .expect("preview payload should be returned");
        assert!(preview.is_preview());
        assert!(!preview.is_delivery());
        assert_eq!(preview.read_u32_le(), Some(99));
        end_drag_drop_target(&mut dd);
        assert!(is_drag_drop_payload_being_accepted(&dd, &ctx));
        // Default target highlight rect should have emitted vertices.
        assert!(ctx.draw_lists[dl_idx].vtx_buffer.len() > vtx_before);
        ctx.end();
        ctx.end_frame();

        // Frame 4: release mouse over target -> delivery fires.
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(dst_bb, dst_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        let delivered =
            accept_drag_drop_payload(&mut dd, &mut ctx, Some("ITEM")).expect("delivery expected");
        assert!(delivered.is_preview());
        assert!(delivered.is_delivery());
        assert_eq!(delivered.source_id, src_id);
        assert_eq!(delivered.read_u32_le(), Some(99));
        end_drag_drop_target(&mut dd);
        ctx.end();
        ctx.end_frame();

        // Frame 5: drag clears automatically on next frame after release.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        assert!(!is_drag_drop_active(&dd));
        assert!(get_drag_drop_payload(&dd).is_none());
    }

    #[test]
    fn overlapping_targets_pick_smallest_surface_area() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut dd = DragDropContext::new();

        let outer_id = Id(10);
        let outer_bb = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(200.0, 200.0));
        let inner_id = Id(20);
        let inner_bb = Rect::from_pos_size(Vec2::new(50.0, 70.0), Vec2::new(60.0, 40.0));

        // Warmup frame so window outer_rect_clipped exists for hover hit-testing.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.end();
        ctx.end_frame();

        // Frame 1: start external drag with mouse inside both outer and inner targets.
        ctx.add_mouse_pos_event(70.0, 85.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        assert!(begin_drag_drop_source_ex(
            &mut dd,
            &mut ctx,
            DragDropFlags::SOURCE_EXTERN | DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP
        ));
        let _ = set_drag_drop_payload(&mut dd, &ctx, "FILE", b"demo.rs");
        end_drag_drop_source(&mut dd, &mut ctx);

        ctx.item_add(outer_bb, outer_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        assert!(accept_drag_drop_payload(&mut dd, &mut ctx, Some("FILE")).is_none());
        end_drag_drop_target(&mut dd);

        ctx.item_add(inner_bb, inner_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        assert!(accept_drag_drop_payload(&mut dd, &mut ctx, Some("FILE")).is_none());
        end_drag_drop_target(&mut dd);
        assert_eq!(dd.accept_id_curr, inner_id);
        ctx.end();
        ctx.end_frame();

        // Frame 2: inner wins arbitration and receives extern delivery.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        dd.mark_extern_delivered();

        ctx.item_add(outer_bb, outer_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        assert!(accept_drag_drop_payload(&mut dd, &mut ctx, Some("FILE")).is_none());
        end_drag_drop_target(&mut dd);

        ctx.item_add(inner_bb, inner_id);
        assert!(begin_drag_drop_target(&mut dd, &ctx));
        let payload = accept_drag_drop_payload_ex(
            &mut dd,
            &mut ctx,
            Some("FILE"),
            DragDropFlags::ACCEPT_NO_DRAW_DEFAULT_RECT,
        )
        .expect("smaller inner target must win delivery");
        assert_eq!(payload.as_str(), Some("demo.rs"));
        assert!(payload.is_delivery());
        end_drag_drop_target(&mut dd);
        ctx.end();
        ctx.end_frame();

        // Frame 3: delivered external drag expires cleanly.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        assert!(!is_drag_drop_active(&dd));
    }

    #[test]
    fn source_allow_null_id_and_auto_expire_and_disabled() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut dd = DragDropContext::new();
        let text_bb = Rect::from_pos_size(Vec2::new(20.0, 30.0), Vec2::new(80.0, 20.0));

        // Warmup: the window must exist before a press on it can be owned by the UI.
        ctx.new_frame();
        setup_window(&mut ctx);
        ctx.end();
        ctx.end_frame();

        // Frame 1: click on null-ID item.
        ctx.add_mouse_pos_event(30.0, 40.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(text_bb, Id::INVALID);
        let _ = ctx.item_hoverable(text_bb, Id::INVALID, ItemFlags::NONE);
        assert!(!begin_drag_drop_source(&mut dd, &mut ctx));
        ctx.end();
        ctx.end_frame();

        // Frame 2: drag past threshold -> rejected without SOURCE_ALLOW_NULL_ID, accepted with it.
        ctx.add_mouse_pos_event(80.0, 40.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(text_bb, Id::INVALID);
        assert!(!begin_drag_drop_source(&mut dd, &mut ctx));

        ctx.begin_disabled(true);
        assert!(!begin_drag_drop_source_ex(
            &mut dd,
            &mut ctx,
            DragDropFlags::SOURCE_ALLOW_NULL_ID
        ));
        ctx.end_disabled();

        assert!(begin_drag_drop_source_ex(
            &mut dd,
            &mut ctx,
            DragDropFlags::SOURCE_ALLOW_NULL_ID
                | DragDropFlags::PAYLOAD_AUTO_EXPIRE
                | DragDropFlags::SOURCE_NO_PREVIEW_TOOLTIP
        ));
        let _ = set_drag_drop_payload(&mut dd, &ctx, "TAG", b"ok");
        end_drag_drop_source(&mut dd, &mut ctx);
        assert!(is_drag_drop_active(&dd));
        ctx.end();
        ctx.end_frame();

        // Frame 3: source not submitted, but source_frame_count + 1 == frame_count (still alive).
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        assert!(is_drag_drop_active(&dd));

        // Frame 4: auto-expire triggers because source missed a full frame.
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        assert!(!is_drag_drop_active(&dd));
    }

    #[test]
    fn tooltip_opens_and_closes_balanced_when_dragging() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(400.0, 300.0);
        let mut dd = DragDropContext::new();
        let src_id = Id(55);
        let src_bb = Rect::from_pos_size(Vec2::new(10.0, 30.0), Vec2::new(80.0, 24.0));

        ctx.add_mouse_pos_event(20.0, 40.0);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        ctx.item_add(src_bb, src_id);
        ctx.set_active_id(src_id, ctx.current_window_idx);
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_pos_event(100.0, 80.0);
        ctx.new_frame();
        drag_drop_new_frame(&mut dd, &ctx);
        setup_window(&mut ctx);
        let stack_depth = ctx.current_window_stack.len();
        ctx.item_add(src_bb, src_id);
        assert!(begin_drag_drop_source(&mut dd, &mut ctx));
        assert_eq!(ctx.current_window_stack.len(), stack_depth + 1);
        let _ = set_drag_drop_payload(&mut dd, &ctx, "TIP", b"hi");
        end_drag_drop_source(&mut dd, &mut ctx);
        assert_eq!(ctx.current_window_stack.len(), stack_depth);
        ctx.end();
        ctx.end_frame();
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Diagnostic validator, profiler, batching analyzer, overdraw estimator, and
//! diff utility for [`DrawList`] and [`DrawData`].
//!
//! This module is intentionally pure, allocation-bounded, dependency-free, and
//! safe (`no unsafe`, no global mutable state, no interior mutability). It is
//! designed for tests, frame-audit hooks, debug overlays, and backend bring-up:
//!
//! - **Validation**: [`validate_draw_list`], [`validate_draw_list_with_options`],
//!   [`validate_draw_data`], and [`validate_draw_data_with_options`] produce
//!   structured [`DrawIssue`] records categorized by [`DrawIssueKind`] and
//!   [`IssueSeverity`].
//! - **Statistics**: [`DrawListStats`] via [`compute_draw_list_stats`] and
//!   [`compute_draw_data_stats`] summarizes command counts, geometry, winding
//!   balance, bounding boxes, texture usage, and estimated byte footprints.
//! - **Batching**: [`BatchEfficiencyReport`] via [`analyze_batching`] and
//!   [`analyze_draw_data_batching`] identifies redundant commands, state-break
//!   reasons, run lengths, and actionable optimization hints.
//! - **Degenerates**: [`find_degenerate_triangles`] and
//!   [`find_degenerate_triangles_in_data`] pinpoint duplicate-index, collinear,
//!   zero-area, near-zero-area, and non-finite triangles.
//! - **Overdraw**: [`OverdrawGrid`] via [`compute_overdraw_grid`] and
//!   [`compute_overdraw_grid_for_data`] rasterizes scissor-clipped triangles
//!   into a coarse screen grid to quantify fill-rate pressure and hotspots.
//! - **Reporting**: [`dump_draw_list_summary`] and [`dump_draw_data_summary`]
//!   render deterministic multi-section text reports.
//! - **Diffing**: [`compare_draw_lists`] and [`compare_draw_data`] produce
//!   [`DrawListDiff`] reports comparing counts, state switches, and exact or
//!   epsilon-tolerant buffer contents.
//!
//! # Winding Convention
//!
//! `rimgui` uses Dear ImGui's screen-space coordinate system (`+X` right,
//! `+Y` down). In this space, primitives emitted by [`DrawList::prim_quad_uv`]
//! and [`DrawList::add_convex_poly_filled`] wind **clockwise**, which produces
//! a **positive** 2D signed double area:
//!
//! `(p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x) > 0.0`

use core::fmt::{self, Write as _};
use std::collections::{HashMap, HashSet};

use crate::draw::{DrawCmd, DrawData, DrawList, DrawListFlags, Vertex};
use crate::types::{IM_COL32_A_MASK, Rect, Vec2};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Default area epsilon (in square pixels) below which triangles are treated
/// as degenerate when auditing geometry.
pub const DEFAULT_AREA_EPSILON: f32 = 1e-4;

/// Default cap on emitted validation issues so pathological draw lists do not
/// allocate unbounded diagnostic vectors.
pub const DEFAULT_MAX_ISSUES: usize = 256;

/// Default number of commands shown in [`dump_draw_list_summary`].
pub const DEFAULT_MAX_DUMP_CMDS: usize = 32;

/// Triangle count threshold at or below which a command is classified as tiny.
pub const TINY_CMD_TRIANGLES: usize = 2;

/// Triangle count threshold at or below which a command is classified as small.
pub const SMALL_CMD_TRIANGLES: usize = 16;

// ---------------------------------------------------------------------------
// Severity, winding, issue kinds, and issue records
// ---------------------------------------------------------------------------

/// Severity level associated with a [`DrawIssue`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum IssueSeverity {
    /// Informational observation or optimization hint.
    Info,
    /// Suspicious geometry, suboptimal state, or potential rendering defect.
    Warning,
    /// Hard structural violation that can cause UB, GPU faults, or panics.
    Error,
}

impl IssueSeverity {
    /// Short uppercase label suitable for logs and tables.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warning => "WARN",
            Self::Error => "ERROR",
        }
    }
}

impl fmt::Display for IssueSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Triangle winding order in screen-space coordinates (`+X` right, `+Y` down).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum WindingOrder {
    /// Clockwise in screen space (`signed_double_area > 0`). Default in
    /// Dear ImGui and `rimgui`.
    #[default]
    Clockwise,
    /// Counter-clockwise in screen space (`signed_double_area < 0`).
    CounterClockwise,
}

impl WindingOrder {
    /// Short human-readable label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clockwise => "CW",
            Self::CounterClockwise => "CCW",
        }
    }

    /// Returns `true` when `signed_double_area` matches this winding order.
    #[inline]
    pub fn matches(self, signed_double_area: f32) -> bool {
        match self {
            Self::Clockwise => signed_double_area > 0.0,
            Self::CounterClockwise => signed_double_area < 0.0,
        }
    }
}

impl fmt::Display for WindingOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Classification of every anomaly detected by the `DrawList` validator.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DrawIssueKind {
    /// [`DrawData::valid`] is `false`.
    InvalidDrawDataFlag,
    /// `display_pos`, `display_size`, or `framebuffer_scale` has NaN/Inf.
    NonFiniteDisplayMetrics,
    /// `display_size` has zero or negative width/height.
    InvalidDisplaySize,
    /// `framebuffer_scale` has zero or negative component.
    InvalidFramebufferScale,
    /// A vertex position contains NaN or Infinity.
    NonFiniteVertexPos,
    /// A vertex UV coordinate contains NaN or Infinity.
    NonFiniteVertexUv,
    /// A vertex UV coordinate falls outside `[0.0, 1.0]`.
    UvOutOfRange,
    /// A [`DrawCmd`] has `elem_count == 0`.
    EmptyDrawCmd,
    /// A [`DrawCmd`] has an `elem_count` that is not a multiple of 3.
    UnalignedElemCount,
    /// `cmd.idx_offset + cmd.elem_count` overflows `u32` or `usize`.
    CmdIndexRangeOverflow,
    /// A command's index slice exceeds `idx_buffer.len()`.
    CmdIndexOutOfBounds,
    /// A command's `vtx_offset` exceeds `vtx_buffer.len()` (or equals it with
    /// non-zero `elem_count`).
    CmdVertexOffsetOutOfBounds,
    /// A resolved vertex index (`vtx_offset + idx`) overflows or exceeds
    /// `vtx_buffer.len()`.
    IndexOutOfBounds,
    /// Non-empty index/vertex data exists, but `cmd_buffer` is empty.
    MissingDrawCmds,
    /// Indices in `idx_buffer` are not covered by any [`DrawCmd`].
    UncoveredIndices,
    /// Two [`DrawCmd`] ranges overlap inside `idx_buffer`.
    OverlappingCmdRanges,
    /// A command's `clip_rect` contains NaN or Infinity.
    NonFiniteClipRect,
    /// A command's `clip_rect` is inverted (`min.x > max.x || min.y > max.y`).
    InvertedClipRect,
    /// A command's `clip_rect` has zero area (`min.x == max.x || min.y == max.y`).
    EmptyClipRect,
    /// A command's `clip_rect` lies completely outside the configured viewport.
    ClipRectOutsideViewport,
    /// A triangle has duplicate indices, collinear vertices, or area below the
    /// configured epsilon.
    DegenerateTriangle,
    /// A triangle's screen-space winding disagrees with the expected order.
    InconsistentWinding,
    /// A triangle's vertices all have alpha equal to zero.
    ZeroAlphaTriangle,
    /// One or more vertices in `vtx_buffer` are never referenced by any command.
    UnreferencedVertex,
    /// Adjacent commands share identical `(clip_rect, texture_id, vtx_offset)`
    /// and could be merged into a single draw call.
    MergeableDrawCmds,
    /// A command uses non-zero `vtx_offset` while
    /// [`DrawListFlags::ALLOW_VTX_OFFSET`] is not set on the draw list.
    VtxOffsetFlagMismatch,
}

impl DrawIssueKind {
    /// Default [`IssueSeverity`] for this kind of issue.
    #[inline]
    pub const fn severity(self) -> IssueSeverity {
        match self {
            Self::NonFiniteDisplayMetrics
            | Self::NonFiniteVertexPos
            | Self::NonFiniteVertexUv
            | Self::CmdIndexRangeOverflow
            | Self::CmdIndexOutOfBounds
            | Self::CmdVertexOffsetOutOfBounds
            | Self::IndexOutOfBounds
            | Self::MissingDrawCmds
            | Self::NonFiniteClipRect
            | Self::InvertedClipRect => IssueSeverity::Error,

            Self::InvalidDrawDataFlag
            | Self::InvalidDisplaySize
            | Self::InvalidFramebufferScale
            | Self::UvOutOfRange
            | Self::EmptyDrawCmd
            | Self::UnalignedElemCount
            | Self::UncoveredIndices
            | Self::OverlappingCmdRanges
            | Self::EmptyClipRect
            | Self::ClipRectOutsideViewport
            | Self::DegenerateTriangle
            | Self::InconsistentWinding
            | Self::VtxOffsetFlagMismatch => IssueSeverity::Warning,

            Self::ZeroAlphaTriangle | Self::UnreferencedVertex | Self::MergeableDrawCmds => {
                IssueSeverity::Info
            }
        }
    }

    /// Stable machine-readable code for filtering and snapshots.
    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::InvalidDrawDataFlag => "DRAW_DATA_INVALID",
            Self::NonFiniteDisplayMetrics => "DISPLAY_METRICS_NON_FINITE",
            Self::InvalidDisplaySize => "DISPLAY_SIZE_INVALID",
            Self::InvalidFramebufferScale => "FB_SCALE_INVALID",
            Self::NonFiniteVertexPos => "VTX_POS_NON_FINITE",
            Self::NonFiniteVertexUv => "VTX_UV_NON_FINITE",
            Self::UvOutOfRange => "VTX_UV_OUT_OF_RANGE",
            Self::EmptyDrawCmd => "CMD_EMPTY",
            Self::UnalignedElemCount => "CMD_ELEM_UNALIGNED",
            Self::CmdIndexRangeOverflow => "CMD_IDX_OVERFLOW",
            Self::CmdIndexOutOfBounds => "CMD_IDX_OOB",
            Self::CmdVertexOffsetOutOfBounds => "CMD_VTX_OFFSET_OOB",
            Self::IndexOutOfBounds => "IDX_OOB",
            Self::MissingDrawCmds => "CMD_MISSING",
            Self::UncoveredIndices => "IDX_UNCOVERED",
            Self::OverlappingCmdRanges => "CMD_IDX_OVERLAP",
            Self::NonFiniteClipRect => "CLIP_NON_FINITE",
            Self::InvertedClipRect => "CLIP_INVERTED",
            Self::EmptyClipRect => "CLIP_EMPTY",
            Self::ClipRectOutsideViewport => "CLIP_OUTSIDE_VIEWPORT",
            Self::DegenerateTriangle => "TRI_DEGENERATE",
            Self::InconsistentWinding => "TRI_WINDING",
            Self::ZeroAlphaTriangle => "TRI_ZERO_ALPHA",
            Self::UnreferencedVertex => "VTX_UNREFERENCED",
            Self::MergeableDrawCmds => "CMD_MERGEABLE",
            Self::VtxOffsetFlagMismatch => "VTX_OFFSET_FLAG_MISMATCH",
        }
    }
}

impl fmt::Display for DrawIssueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// A single validation diagnostic emitted against a [`DrawList`] or [`DrawData`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DrawIssue {
    pub kind: DrawIssueKind,
    pub severity: IssueSeverity,
    pub cmd_index: Option<usize>,
    pub idx_index: Option<usize>,
    pub vtx_index: Option<usize>,
    pub triangle_index: Option<usize>,
    pub message: String,
}

impl DrawIssue {
    /// Creates an issue using the default severity for `kind`.
    #[inline]
    pub fn new(kind: DrawIssueKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            severity: kind.severity(),
            cmd_index: None,
            idx_index: None,
            vtx_index: None,
            triangle_index: None,
            message: message.into(),
        }
    }

    #[inline]
    pub fn with_cmd(mut self, cmd_index: usize) -> Self {
        self.cmd_index = Some(cmd_index);
        self
    }

    #[inline]
    pub fn with_idx(mut self, idx_index: usize) -> Self {
        self.idx_index = Some(idx_index);
        self
    }

    #[inline]
    pub fn with_vtx(mut self, vtx_index: usize) -> Self {
        self.vtx_index = Some(vtx_index);
        self
    }

    #[inline]
    pub fn with_triangle(mut self, triangle_index: usize) -> Self {
        self.triangle_index = Some(triangle_index);
        self
    }

    #[inline]
    pub fn with_severity(mut self, severity: IssueSeverity) -> Self {
        self.severity = severity;
        self
    }

    /// Returns `true` if this issue has [`IssueSeverity::Error`].
    #[inline]
    pub const fn is_error(&self) -> bool {
        matches!(self.severity, IssueSeverity::Error)
    }
}

impl fmt::Display for DrawIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.severity, self.kind.code())?;
        if let Some(cmd) = self.cmd_index {
            write!(f, " cmd={cmd}")?;
        }
        if let Some(tri) = self.triangle_index {
            write!(f, " tri={tri}")?;
        }
        if let Some(idx) = self.idx_index {
            write!(f, " idx={idx}")?;
        }
        if let Some(vtx) = self.vtx_index {
            write!(f, " vtx={vtx}")?;
        }
        write!(f, ": {}", self.message)
    }
}

/// Configuration controlling which checks [`validate_draw_list_with_options`]
/// and [`validate_draw_data_with_options`] execute.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationOptions {
    /// Check triangle winding against [`Self::expected_winding`].
    pub check_winding: bool,
    /// Expected screen-space triangle winding (`+X` right, `+Y` down).
    pub expected_winding: WindingOrder,
    /// Check for duplicate-index, collinear, and tiny-area triangles.
    pub check_degenerate_triangles: bool,
    /// Area threshold in square pixels for degenerate triangle detection.
    pub area_epsilon: f32,
    /// Warn on commands with `elem_count == 0`.
    pub check_empty_cmds: bool,
    /// Warn on clip rectangles with zero width or height.
    pub check_empty_clip_rects: bool,
    /// Warn when vertex UVs fall outside `[0.0, 1.0]`.
    pub check_uv_range: bool,
    /// Report triangles whose three vertices all have alpha == 0.
    pub check_zero_alpha: bool,
    /// Report vertices not referenced by any draw command.
    pub check_unreferenced_vertices: bool,
    /// Warn on index buffer entries not covered by any command.
    pub check_uncovered_indices: bool,
    /// Warn on overlapping command index ranges.
    pub check_overlapping_ranges: bool,
    /// Report adjacent commands that share identical render state.
    pub check_mergeable_cmds: bool,
    /// Warn when non-zero `vtx_offset` is used without
    /// [`DrawListFlags::ALLOW_VTX_OFFSET`].
    pub check_vtx_offset_flag: bool,
    /// Optional viewport bounds for checking completely clipped commands.
    pub display_bounds: Option<Rect>,
    /// Maximum number of issues to collect (`0` means unlimited).
    pub max_issues: usize,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            check_winding: true,
            expected_winding: WindingOrder::Clockwise,
            check_degenerate_triangles: true,
            area_epsilon: DEFAULT_AREA_EPSILON,
            check_empty_cmds: true,
            check_empty_clip_rects: false,
            check_uv_range: false,
            check_zero_alpha: false,
            check_unreferenced_vertices: false,
            check_uncovered_indices: true,
            check_overlapping_ranges: true,
            check_mergeable_cmds: true,
            check_vtx_offset_flag: true,
            display_bounds: None,
            max_issues: DEFAULT_MAX_ISSUES,
        }
    }
}

impl ValidationOptions {
    /// Enables every structural, geometric, and efficiency audit rule.
    pub fn strict() -> Self {
        Self {
            check_empty_clip_rects: true,
            check_uv_range: true,
            check_zero_alpha: true,
            check_unreferenced_vertices: true,
            max_issues: 0,
            ..Self::default()
        }
    }

    /// Runs only fast structural/safety checks (finite values, bounds, clip
    /// inversion, and alignment), skipping per-triangle geometry audits.
    pub fn fast() -> Self {
        Self {
            check_winding: false,
            check_degenerate_triangles: false,
            check_empty_cmds: false,
            check_empty_clip_rects: false,
            check_uv_range: false,
            check_zero_alpha: false,
            check_unreferenced_vertices: false,
            check_uncovered_indices: false,
            check_overlapping_ranges: false,
            check_mergeable_cmds: false,
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Canonicalizes a `f32` into bits so `-0.0` and `+0.0` hash/compare equal.
#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

/// Hashable key for exact clip-rect comparison (normalizing `-0.0` to `+0.0`).
#[inline]
fn clip_rect_key(r: [f32; 4]) -> [u32; 4] {
    [
        canonical_f32_bits(r[0]),
        canonical_f32_bits(r[1]),
        canonical_f32_bits(r[2]),
        canonical_f32_bits(r[3]),
    ]
}

/// Hashable key for full draw-command pipeline state.
#[inline]
fn cmd_state_key(cmd: &DrawCmd) -> ([u32; 4], u64, u32) {
    (clip_rect_key(cmd.clip_rect), cmd.texture_id, cmd.vtx_offset)
}

#[inline]
fn cmd_same_state(a: &DrawCmd, b: &DrawCmd) -> bool {
    a.clip_rect == b.clip_rect && a.texture_id == b.texture_id && a.vtx_offset == b.vtx_offset
}

#[inline]
fn is_finite_vec2_arr(v: [f32; 2]) -> bool {
    v[0].is_finite() && v[1].is_finite()
}

#[inline]
fn is_finite_rect_arr(r: [f32; 4]) -> bool {
    r[0].is_finite() && r[1].is_finite() && r[2].is_finite() && r[3].is_finite()
}

/// Returns twice the signed area of triangle `(p0, p1, p2)` in screen space.
/// Positive values correspond to clockwise winding when `+Y` points down.
#[inline]
fn signed_double_area_2d(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) -> f32 {
    (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
}

/// Computes the intersection of two `[min_x, min_y, max_x, max_y]` rects,
/// returning `None` if either is non-finite/inverted or they do not overlap.
#[inline]
fn intersect_clip_rect(a: [f32; 4], b: Rect) -> Option<Rect> {
    if !is_finite_rect_arr(a) || !is_finite_rect_arr(b.to_array()) {
        return None;
    }
    let min_x = a[0].max(b.min.x);
    let min_y = a[1].max(b.min.y);
    let max_x = a[2].min(b.max.x);
    let max_y = a[3].min(b.max.y);
    if min_x >= max_x || min_y >= max_y {
        None
    } else {
        Some(Rect::from_coords(min_x, min_y, max_x, max_y))
    }
}

/// Checks whether two finite rectangles intersect with positive area.
#[inline]
fn rects_overlap_inclusive(a: [f32; 4], b: Rect) -> bool {
    if !is_finite_rect_arr(a) || !is_finite_rect_arr(b.to_array()) {
        return false;
    }
    let min_x = a[0].max(b.min.x);
    let min_y = a[1].max(b.min.y);
    let max_x = a[2].min(b.max.x);
    let max_y = a[3].min(b.max.y);
    min_x <= max_x && min_y <= max_y
}

#[inline]
fn push_issue(issues: &mut Vec<DrawIssue>, max_issues: usize, issue: DrawIssue) -> bool {
    if max_issues != 0 && issues.len() >= max_issues {
        return false;
    }
    issues.push(issue);
    true
}

#[inline]
fn resolve_cmd_idx_range(cmd: &DrawCmd, idx_len: usize) -> Result<(usize, usize), DrawIssueKind> {
    let start_u32 = cmd.idx_offset;
    let count_u32 = cmd.elem_count;
    let end_u32 = start_u32
        .checked_add(count_u32)
        .ok_or(DrawIssueKind::CmdIndexRangeOverflow)?;
    let start = usize::try_from(start_u32).map_err(|_| DrawIssueKind::CmdIndexRangeOverflow)?;
    let end = usize::try_from(end_u32).map_err(|_| DrawIssueKind::CmdIndexRangeOverflow)?;
    if end > idx_len {
        return Err(DrawIssueKind::CmdIndexOutOfBounds);
    }
    Ok((start, end))
}

#[inline]
fn resolve_vtx_index(raw: u32, vtx_offset: u32, vtx_len: usize) -> Option<usize> {
    let abs = vtx_offset.checked_add(raw)?;
    let idx = usize::try_from(abs).ok()?;
    (idx < vtx_len).then_some(idx)
}

#[inline]
fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.2} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

#[inline]
fn update_bounds(bounds: &mut Option<Rect>, p: [f32; 2]) {
    if !is_finite_vec2_arr(p) {
        return;
    }
    match bounds {
        Some(r) => {
            if p[0] < r.min.x {
                r.min.x = p[0];
            }
            if p[1] < r.min.y {
                r.min.y = p[1];
            }
            if p[0] > r.max.x {
                r.max.x = p[0];
            }
            if p[1] > r.max.y {
                r.max.y = p[1];
            }
        }
        None => {
            *bounds = Some(Rect::from_coords(p[0], p[1], p[0], p[1]));
        }
    }
}

/// Counts `(errors, warnings, infos)` in a slice of [`DrawIssue`].
pub fn summarize_issues(issues: &[DrawIssue]) -> (usize, usize, usize) {
    let mut errors = 0_usize;
    let mut warnings = 0_usize;
    let mut infos = 0_usize;
    for issue in issues {
        match issue.severity {
            IssueSeverity::Error => errors += 1,
            IssueSeverity::Warning => warnings += 1,
            IssueSeverity::Info => infos += 1,
        }
    }
    (errors, warnings, infos)
}

/// Returns `true` if any issue in `issues` has [`IssueSeverity::Error`].
#[inline]
pub fn has_errors(issues: &[DrawIssue]) -> bool {
    issues.iter().any(DrawIssue::is_error)
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Validates a [`DrawList`] using [`ValidationOptions::default()`].
pub fn validate_draw_list(draw_list: &DrawList) -> Vec<DrawIssue> {
    validate_draw_list_with_options(draw_list, &ValidationOptions::default())
}

/// Validates a [`DrawList`] with custom [`ValidationOptions`].
pub fn validate_draw_list_with_options(
    draw_list: &DrawList,
    options: &ValidationOptions,
) -> Vec<DrawIssue> {
    let mut issues = Vec::new();
    let allow_vtx_offset = draw_list.flags.contains(DrawListFlags::ALLOW_VTX_OFFSET);
    validate_buffers(
        &draw_list.vtx_buffer,
        &draw_list.idx_buffer,
        &draw_list.cmd_buffer,
        Some(allow_vtx_offset),
        options,
        &mut issues,
    );
    issues
}

/// Validates a [`DrawData`] view using [`ValidationOptions::default()`].
pub fn validate_draw_data(draw_data: &DrawData<'_>) -> Vec<DrawIssue> {
    validate_draw_data_with_options(draw_data, &ValidationOptions::default())
}

/// Validates a [`DrawData`] view with custom [`ValidationOptions`].
pub fn validate_draw_data_with_options(
    draw_data: &DrawData<'_>,
    options: &ValidationOptions,
) -> Vec<DrawIssue> {
    let mut issues = Vec::new();

    if !draw_data.valid {
        let _ = push_issue(
            &mut issues,
            options.max_issues,
            DrawIssue::new(
                DrawIssueKind::InvalidDrawDataFlag,
                "DrawData::valid is false",
            ),
        );
    }

    if !is_finite_vec2_arr(draw_data.display_pos)
        || !is_finite_vec2_arr(draw_data.display_size)
        || !is_finite_vec2_arr(draw_data.framebuffer_scale)
    {
        let _ = push_issue(
            &mut issues,
            options.max_issues,
            DrawIssue::new(
                DrawIssueKind::NonFiniteDisplayMetrics,
                format!(
                    "non-finite display metrics: pos={:?} size={:?} fb_scale={:?}",
                    draw_data.display_pos, draw_data.display_size, draw_data.framebuffer_scale
                ),
            ),
        );
    } else {
        if draw_data.display_size[0] <= 0.0 || draw_data.display_size[1] <= 0.0 {
            let _ = push_issue(
                &mut issues,
                options.max_issues,
                DrawIssue::new(
                    DrawIssueKind::InvalidDisplaySize,
                    format!(
                        "display_size must be positive, got {:?}",
                        draw_data.display_size
                    ),
                ),
            );
        }
        if draw_data.framebuffer_scale[0] <= 0.0 || draw_data.framebuffer_scale[1] <= 0.0 {
            let _ = push_issue(
                &mut issues,
                options.max_issues,
                DrawIssue::new(
                    DrawIssueKind::InvalidFramebufferScale,
                    format!(
                        "framebuffer_scale must be positive, got {:?}",
                        draw_data.framebuffer_scale
                    ),
                ),
            );
        }
    }

    // Derive viewport bounds from DrawData if the caller did not override them.
    let effective_bounds = options.display_bounds.or_else(|| {
        if is_finite_vec2_arr(draw_data.display_pos)
            && is_finite_vec2_arr(draw_data.display_size)
            && draw_data.display_size[0] > 0.0
            && draw_data.display_size[1] > 0.0
        {
            Some(Rect::from_pos_size(
                Vec2::from(draw_data.display_pos),
                Vec2::from(draw_data.display_size),
            ))
        } else {
            None
        }
    });

    if effective_bounds != options.display_bounds {
        let mut local_opts = options.clone();
        local_opts.display_bounds = effective_bounds;
        validate_buffers(
            draw_data.vertices,
            draw_data.indices,
            draw_data.commands,
            None,
            &local_opts,
            &mut issues,
        );
    } else {
        validate_buffers(
            draw_data.vertices,
            draw_data.indices,
            draw_data.commands,
            None,
            options,
            &mut issues,
        );
    }

    issues
}

fn validate_buffers(
    vertices: &[Vertex],
    indices: &[u32],
    commands: &[DrawCmd],
    allow_vtx_offset: Option<bool>,
    options: &ValidationOptions,
    issues: &mut Vec<DrawIssue>,
) {
    let max_issues = options.max_issues;

    // 1. Vertex buffer validation.
    for (vtx_idx, v) in vertices.iter().enumerate() {
        if !is_finite_vec2_arr(v.pos)
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::NonFiniteVertexPos,
                    format!("vertex {vtx_idx} has non-finite pos {:?}", v.pos),
                )
                .with_vtx(vtx_idx),
            )
        {
            return;
        }
        if !is_finite_vec2_arr(v.uv) {
            if !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::NonFiniteVertexUv,
                    format!("vertex {vtx_idx} has non-finite uv {:?}", v.uv),
                )
                .with_vtx(vtx_idx),
            ) {
                return;
            }
        } else if options.check_uv_range
            && (v.uv[0] < 0.0 || v.uv[0] > 1.0 || v.uv[1] < 0.0 || v.uv[1] > 1.0)
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::UvOutOfRange,
                    format!("vertex {vtx_idx} has uv {:?} outside [0, 1]", v.uv),
                )
                .with_vtx(vtx_idx),
            )
        {
            return;
        }
    }

    // 2. Missing commands when buffers are populated.
    if commands.is_empty() && (!indices.is_empty() || !vertices.is_empty()) {
        let _ = push_issue(
            issues,
            max_issues,
            DrawIssue::new(
                DrawIssueKind::MissingDrawCmds,
                format!(
                    "cmd_buffer is empty but buffers contain {} vertices and {} indices",
                    vertices.len(),
                    indices.len()
                ),
            ),
        );
        return;
    }

    let track_coverage = options.check_uncovered_indices || options.check_overlapping_ranges;
    let mut covered_ranges: Vec<(usize, usize, usize)> = if track_coverage {
        Vec::with_capacity(commands.len())
    } else {
        Vec::new()
    };
    let mut referenced_vtx: Vec<bool> = if options.check_unreferenced_vertices {
        vec![false; vertices.len()]
    } else {
        Vec::new()
    };

    let area_eps = options.area_epsilon.max(0.0);
    let mut prev_non_empty: Option<(usize, DrawCmd)> = None;

    // 3. Per-command validation.
    for (cmd_idx, cmd) in commands.iter().enumerate() {
        // Clip rect checks.
        let cr = cmd.clip_rect;
        if !is_finite_rect_arr(cr) {
            if !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::NonFiniteClipRect,
                    format!("command {cmd_idx} has non-finite clip_rect {cr:?}"),
                )
                .with_cmd(cmd_idx),
            ) {
                return;
            }
        } else if cr[0] > cr[2] || cr[1] > cr[3] {
            if !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::InvertedClipRect,
                    format!("command {cmd_idx} has inverted clip_rect {cr:?}"),
                )
                .with_cmd(cmd_idx),
            ) {
                return;
            }
        } else if options.check_empty_clip_rects && (cr[0] == cr[2] || cr[1] == cr[3]) {
            if !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::EmptyClipRect,
                    format!("command {cmd_idx} has zero-area clip_rect {cr:?}"),
                )
                .with_cmd(cmd_idx),
            ) {
                return;
            }
        } else if let Some(viewport) = options.display_bounds
            && cmd.elem_count > 0
            && !rects_overlap_inclusive(cr, viewport)
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::ClipRectOutsideViewport,
                    format!(
                        "command {cmd_idx} clip_rect {cr:?} is outside viewport {:?}",
                        viewport.to_array()
                    ),
                )
                .with_cmd(cmd_idx),
            )
        {
            return;
        }

        // Flag consistency for vtx_offset.
        if options.check_vtx_offset_flag
            && cmd.vtx_offset != 0
            && allow_vtx_offset == Some(false)
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::VtxOffsetFlagMismatch,
                    format!(
                        "command {cmd_idx} sets vtx_offset={} without DrawListFlags::ALLOW_VTX_OFFSET",
                        cmd.vtx_offset
                    ),
                )
                .with_cmd(cmd_idx),
            )
        {
            return;
        }

        // Empty command check.
        if cmd.elem_count == 0 {
            if options.check_empty_cmds
                && !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        DrawIssueKind::EmptyDrawCmd,
                        format!("command {cmd_idx} has elem_count == 0"),
                    )
                    .with_cmd(cmd_idx),
                )
            {
                return;
            }
            continue;
        }

        // Mergeable adjacent command hint.
        if options.check_mergeable_cmds
            && let Some((prev_idx, prev_cmd)) = prev_non_empty
            && cmd_same_state(&prev_cmd, cmd)
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::MergeableDrawCmds,
                    format!(
                        "commands {prev_idx} and {cmd_idx} share identical state (tex={}, vtx_offset={})",
                        cmd.texture_id, cmd.vtx_offset
                    ),
                )
                .with_cmd(cmd_idx),
            )
        {
            return;
        }
        prev_non_empty = Some((cmd_idx, *cmd));

        // Triangle alignment check.
        if cmd.elem_count % 3 != 0
            && !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::UnalignedElemCount,
                    format!(
                        "command {cmd_idx} has elem_count={} which is not divisible by 3",
                        cmd.elem_count
                    ),
                )
                .with_cmd(cmd_idx),
            )
        {
            return;
        }

        // Vertex offset bounds check.
        let vtx_off_usize = usize::try_from(cmd.vtx_offset).unwrap_or(usize::MAX);
        if vtx_off_usize >= vertices.len() {
            if !push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::CmdVertexOffsetOutOfBounds,
                    format!(
                        "command {cmd_idx} vtx_offset={} out of bounds for {} vertices",
                        cmd.vtx_offset,
                        vertices.len()
                    ),
                )
                .with_cmd(cmd_idx),
            ) {
                return;
            }
            continue;
        }

        // Index slice bounds check.
        let (start, end) = match resolve_cmd_idx_range(cmd, indices.len()) {
            Ok(range) => range,
            Err(kind) => {
                if !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        kind,
                        format!(
                            "command {cmd_idx} index range [{}..+{}] exceeds idx_buffer len {}",
                            cmd.idx_offset,
                            cmd.elem_count,
                            indices.len()
                        ),
                    )
                    .with_cmd(cmd_idx),
                ) {
                    return;
                }
                continue;
            }
        };

        if track_coverage {
            covered_ranges.push((start, end, cmd_idx));
        }

        // Per-triangle checks.
        let tri_count = (end - start) / 3;
        for tri in 0..tri_count {
            let base = start + tri * 3;
            let raw0 = indices[base];
            let raw1 = indices[base + 1];
            let raw2 = indices[base + 2];

            let abs0 = resolve_vtx_index(raw0, cmd.vtx_offset, vertices.len());
            let abs1 = resolve_vtx_index(raw1, cmd.vtx_offset, vertices.len());
            let abs2 = resolve_vtx_index(raw2, cmd.vtx_offset, vertices.len());

            let (i0, i1, i2) = match (abs0, abs1, abs2) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => {
                    for (slot, (raw, resolved)) in
                        [(raw0, abs0), (raw1, abs1), (raw2, abs2)].iter().enumerate()
                    {
                        if resolved.is_none()
                            && !push_issue(
                                issues,
                                max_issues,
                                DrawIssue::new(
                                    DrawIssueKind::IndexOutOfBounds,
                                    format!(
                                        "index {} (vtx_offset {} + raw {}) out of bounds for {} vertices",
                                        base + slot,
                                        cmd.vtx_offset,
                                        raw,
                                        vertices.len()
                                    ),
                                )
                                .with_cmd(cmd_idx)
                                .with_triangle(tri)
                                .with_idx(base + slot),
                            )
                        {
                            return;
                        }
                    }
                    continue;
                }
            };

            if options.check_unreferenced_vertices {
                referenced_vtx[i0] = true;
                referenced_vtx[i1] = true;
                referenced_vtx[i2] = true;
            }

            let v0 = &vertices[i0];
            let v1 = &vertices[i1];
            let v2 = &vertices[i2];

            if options.check_zero_alpha
                && (v0.col & IM_COL32_A_MASK) == 0
                && (v1.col & IM_COL32_A_MASK) == 0
                && (v2.col & IM_COL32_A_MASK) == 0
                && !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        DrawIssueKind::ZeroAlphaTriangle,
                        format!("triangle {tri} has zero alpha on all three vertices"),
                    )
                    .with_cmd(cmd_idx)
                    .with_triangle(tri)
                    .with_idx(base),
                )
            {
                return;
            }

            let need_geom = options.check_degenerate_triangles || options.check_winding;
            if !need_geom {
                continue;
            }

            if !is_finite_vec2_arr(v0.pos)
                || !is_finite_vec2_arr(v1.pos)
                || !is_finite_vec2_arr(v2.pos)
            {
                continue;
            }

            if i0 == i1 || i1 == i2 || i0 == i2 {
                if options.check_degenerate_triangles
                    && !push_issue(
                        issues,
                        max_issues,
                        DrawIssue::new(
                            DrawIssueKind::DegenerateTriangle,
                            format!(
                                "triangle {tri} has duplicate vertex indices [{i0}, {i1}, {i2}]"
                            ),
                        )
                        .with_cmd(cmd_idx)
                        .with_triangle(tri)
                        .with_idx(base),
                    )
                {
                    return;
                }
                continue;
            }

            let double_area = signed_double_area_2d(v0.pos, v1.pos, v2.pos);
            let area = double_area.abs() * 0.5;
            if !double_area.is_finite() {
                continue;
            }

            if area <= area_eps {
                if options.check_degenerate_triangles
                    && !push_issue(
                        issues,
                        max_issues,
                        DrawIssue::new(
                            DrawIssueKind::DegenerateTriangle,
                            format!(
                                "triangle {tri} area {area:.6} <= epsilon {area_eps:.6} (verts [{i0}, {i1}, {i2}])"
                            ),
                        )
                        .with_cmd(cmd_idx)
                        .with_triangle(tri)
                        .with_idx(base),
                    )
                {
                    return;
                }
                continue;
            }

            if options.check_winding
                && !options.expected_winding.matches(double_area)
                && !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        DrawIssueKind::InconsistentWinding,
                        format!(
                            "triangle {tri} winding opposes expected {} (signed_2x_area={double_area:.4})",
                            options.expected_winding
                        ),
                    )
                    .with_cmd(cmd_idx)
                    .with_triangle(tri)
                    .with_idx(base),
                )
            {
                return;
            }
        }
    }

    // 4. Coverage & overlap checks across commands.
    if track_coverage {
        covered_ranges.sort_unstable_by_key(|&(start, end, _)| (start, end));
        let mut cursor = 0_usize;
        let mut prev_end = 0_usize;
        let mut prev_cmd_idx: Option<usize> = None;

        for (start, end, cmd_idx) in covered_ranges {
            if options.check_overlapping_ranges
                && let Some(pcmd) = prev_cmd_idx
                && start < prev_end
                && !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        DrawIssueKind::OverlappingCmdRanges,
                        format!(
                            "command {cmd_idx} range [{start}..{end}) overlaps command {pcmd} (ended at {prev_end})"
                        ),
                    )
                    .with_cmd(cmd_idx)
                    .with_idx(start),
                )
            {
                return;
            }
            if options.check_uncovered_indices
                && start > cursor
                && !push_issue(
                    issues,
                    max_issues,
                    DrawIssue::new(
                        DrawIssueKind::UncoveredIndices,
                        format!("{} uncovered index entries in [{cursor}..{start})", start - cursor),
                    )
                    .with_idx(cursor),
                )
            {
                return;
            }
            if end > cursor {
                cursor = end;
            }
            if end > prev_end {
                prev_end = end;
                prev_cmd_idx = Some(cmd_idx);
            }
        }

        if options.check_uncovered_indices && cursor < indices.len() {
            let _ = push_issue(
                issues,
                max_issues,
                DrawIssue::new(
                    DrawIssueKind::UncoveredIndices,
                    format!(
                        "{} trailing uncovered index entries in [{cursor}..{})",
                        indices.len() - cursor,
                        indices.len()
                    ),
                )
                .with_idx(cursor),
            );
        }
    }

    // 5. Unreferenced vertex check.
    if options.check_unreferenced_vertices {
        let mut unref_count = 0_usize;
        let mut first_unref: Option<usize> = None;
        for (i, &used) in referenced_vtx.iter().enumerate() {
            if !used {
                unref_count += 1;
                if first_unref.is_none() {
                    first_unref = Some(i);
                }
            }
        }
        if unref_count > 0 {
            let mut issue = DrawIssue::new(
                DrawIssueKind::UnreferencedVertex,
                format!(
                    "{unref_count} of {} vertices are never referenced by any command",
                    vertices.len()
                ),
            );
            if let Some(first) = first_unref {
                issue = issue.with_vtx(first);
            }
            let _ = push_issue(issues, max_issues, issue);
        }
    }
}

// ---------------------------------------------------------------------------
// DrawList statistics
// ---------------------------------------------------------------------------

/// Aggregated geometry and command usage for a single texture ID.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TextureUsageStats {
    pub texture_id: u64,
    pub cmd_count: usize,
    pub index_count: usize,
    pub triangle_count: usize,
}

/// Comprehensive statistical snapshot of a [`DrawList`] or [`DrawData`].
#[derive(Clone, Debug, PartialEq)]
pub struct DrawListStats {
    pub cmd_count: usize,
    pub non_empty_cmd_count: usize,
    pub empty_cmd_count: usize,
    pub vertex_count: usize,
    pub index_count: usize,
    pub triangle_count: usize,
    pub degenerate_triangle_count: usize,
    pub zero_alpha_triangle_count: usize,
    pub cw_triangle_count: usize,
    pub ccw_triangle_count: usize,
    pub unique_texture_count: usize,
    pub unique_clip_rect_count: usize,
    pub texture_switches: usize,
    pub clip_rect_switches: usize,
    pub vtx_offset_switches: usize,
    pub unique_referenced_vertices: usize,
    pub unreferenced_vertex_count: usize,
    pub total_triangle_area: f32,
    pub min_triangle_area: f32,
    pub max_triangle_area: f32,
    pub avg_triangle_area: f32,
    pub bounds: Option<Rect>,
    pub uv_bounds: Option<Rect>,
    pub estimated_vertex_bytes: usize,
    pub estimated_index_bytes: usize,
    pub estimated_cmd_bytes: usize,
    pub estimated_total_bytes: usize,
    /// Per-texture usage sorted by descending triangle count, then texture ID.
    pub per_texture: Vec<TextureUsageStats>,
}

impl DrawListStats {
    /// Average index count per non-empty command (`0.0` if none).
    #[inline]
    pub fn avg_indices_per_cmd(&self) -> f32 {
        if self.non_empty_cmd_count == 0 {
            0.0
        } else {
            self.index_count as f32 / self.non_empty_cmd_count as f32
        }
    }

    /// Average triangle count per non-empty command (`0.0` if none).
    #[inline]
    pub fn avg_triangles_per_cmd(&self) -> f32 {
        if self.non_empty_cmd_count == 0 {
            0.0
        } else {
            self.triangle_count as f32 / self.non_empty_cmd_count as f32
        }
    }

    /// Index-to-unique-referenced-vertex ratio (higher indicates better vertex
    /// sharing; `0.0` if no vertices are referenced).
    #[inline]
    pub fn vertex_reuse_ratio(&self) -> f32 {
        if self.unique_referenced_vertices == 0 {
            0.0
        } else {
            self.index_count as f32 / self.unique_referenced_vertices as f32
        }
    }

    /// Estimated bytes stored per emitted triangle (`0.0` if none).
    #[inline]
    pub fn memory_per_triangle_bytes(&self) -> f32 {
        if self.triangle_count == 0 {
            0.0
        } else {
            self.estimated_total_bytes as f32 / self.triangle_count as f32
        }
    }
}

/// Computes a [`DrawListStats`] snapshot for `draw_list`.
pub fn compute_draw_list_stats(draw_list: &DrawList) -> DrawListStats {
    compute_buffers_stats(
        &draw_list.vtx_buffer,
        &draw_list.idx_buffer,
        &draw_list.cmd_buffer,
    )
}

/// Computes a [`DrawListStats`] snapshot for `draw_data`.
pub fn compute_draw_data_stats(draw_data: &DrawData<'_>) -> DrawListStats {
    compute_buffers_stats(draw_data.vertices, draw_data.indices, draw_data.commands)
}

fn compute_buffers_stats(
    vertices: &[Vertex],
    indices: &[u32],
    commands: &[DrawCmd],
) -> DrawListStats {
    let mut bounds: Option<Rect> = None;
    let mut uv_bounds: Option<Rect> = None;
    for v in vertices {
        update_bounds(&mut bounds, v.pos);
        update_bounds(&mut uv_bounds, v.uv);
    }

    let mut non_empty_cmd_count = 0_usize;
    let mut empty_cmd_count = 0_usize;
    let mut triangle_count = 0_usize;
    let mut degenerate_triangle_count = 0_usize;
    let mut zero_alpha_triangle_count = 0_usize;
    let mut cw_triangle_count = 0_usize;
    let mut ccw_triangle_count = 0_usize;
    let mut texture_switches = 0_usize;
    let mut clip_rect_switches = 0_usize;
    let mut vtx_offset_switches = 0_usize;

    let mut unique_clips: HashSet<[u32; 4]> = HashSet::new();
    let mut texture_map: HashMap<u64, TextureUsageStats> = HashMap::new();
    let mut referenced = vec![false; vertices.len()];
    let mut prev_cmd: Option<DrawCmd> = None;

    let mut total_area = 0.0_f64;
    let mut min_area = f32::INFINITY;
    let mut max_area = 0.0_f32;
    let mut finite_area_tris = 0_usize;

    for cmd in commands {
        if cmd.elem_count == 0 {
            empty_cmd_count += 1;
            continue;
        }
        non_empty_cmd_count += 1;
        unique_clips.insert(clip_rect_key(cmd.clip_rect));

        if let Some(prev) = prev_cmd {
            if prev.texture_id != cmd.texture_id {
                texture_switches += 1;
            }
            if prev.clip_rect != cmd.clip_rect {
                clip_rect_switches += 1;
            }
            if prev.vtx_offset != cmd.vtx_offset {
                vtx_offset_switches += 1;
            }
        }
        prev_cmd = Some(*cmd);

        let cmd_tris = (cmd.elem_count / 3) as usize;
        let tex_entry = texture_map
            .entry(cmd.texture_id)
            .or_insert(TextureUsageStats {
                texture_id: cmd.texture_id,
                cmd_count: 0,
                index_count: 0,
                triangle_count: 0,
            });
        tex_entry.cmd_count += 1;
        tex_entry.index_count += cmd.elem_count as usize;
        tex_entry.triangle_count += cmd_tris;

        if let Ok((start, end)) = resolve_cmd_idx_range(cmd, indices.len()) {
            let valid_tris = (end - start) / 3;
            for tri in 0..valid_tris {
                let base = start + tri * 3;
                triangle_count += 1;

                let (Some(i0), Some(i1), Some(i2)) = (
                    resolve_vtx_index(indices[base], cmd.vtx_offset, vertices.len()),
                    resolve_vtx_index(indices[base + 1], cmd.vtx_offset, vertices.len()),
                    resolve_vtx_index(indices[base + 2], cmd.vtx_offset, vertices.len()),
                ) else {
                    continue;
                };

                referenced[i0] = true;
                referenced[i1] = true;
                referenced[i2] = true;

                let v0 = &vertices[i0];
                let v1 = &vertices[i1];
                let v2 = &vertices[i2];

                if (v0.col & IM_COL32_A_MASK) == 0
                    && (v1.col & IM_COL32_A_MASK) == 0
                    && (v2.col & IM_COL32_A_MASK) == 0
                {
                    zero_alpha_triangle_count += 1;
                }

                if i0 == i1
                    || i1 == i2
                    || i0 == i2
                    || !is_finite_vec2_arr(v0.pos)
                    || !is_finite_vec2_arr(v1.pos)
                    || !is_finite_vec2_arr(v2.pos)
                {
                    degenerate_triangle_count += 1;
                    continue;
                }

                let double_area = signed_double_area_2d(v0.pos, v1.pos, v2.pos);
                let area = double_area.abs() * 0.5;
                if !area.is_finite() {
                    degenerate_triangle_count += 1;
                    continue;
                }
                if area <= DEFAULT_AREA_EPSILON {
                    degenerate_triangle_count += 1;
                } else if double_area > 0.0 {
                    cw_triangle_count += 1;
                } else {
                    ccw_triangle_count += 1;
                }

                total_area += area as f64;
                if area < min_area {
                    min_area = area;
                }
                if area > max_area {
                    max_area = area;
                }
                finite_area_tris += 1;
            }
        }
    }

    let unique_referenced_vertices = referenced.iter().filter(|&&used| used).count();
    let unreferenced_vertex_count = vertices.len().saturating_sub(unique_referenced_vertices);

    let (min_triangle_area, avg_triangle_area) = if finite_area_tris == 0 {
        (0.0, 0.0)
    } else {
        (min_area, (total_area / finite_area_tris as f64) as f32)
    };

    let mut per_texture: Vec<TextureUsageStats> = texture_map.into_values().collect();
    per_texture.sort_by(|a, b| {
        b.triangle_count
            .cmp(&a.triangle_count)
            .then_with(|| a.texture_id.cmp(&b.texture_id))
    });

    let estimated_vertex_bytes = vertices.len().saturating_mul(core::mem::size_of::<Vertex>());
    let estimated_index_bytes = indices.len().saturating_mul(core::mem::size_of::<u32>());
    let estimated_cmd_bytes = commands.len().saturating_mul(core::mem::size_of::<DrawCmd>());
    let estimated_total_bytes = estimated_vertex_bytes
        .saturating_add(estimated_index_bytes)
        .saturating_add(estimated_cmd_bytes);

    DrawListStats {
        cmd_count: commands.len(),
        non_empty_cmd_count,
        empty_cmd_count,
        vertex_count: vertices.len(),
        index_count: indices.len(),
        triangle_count,
        degenerate_triangle_count,
        zero_alpha_triangle_count,
        cw_triangle_count,
        ccw_triangle_count,
        unique_texture_count: per_texture.len(),
        unique_clip_rect_count: unique_clips.len(),
        texture_switches,
        clip_rect_switches,
        vtx_offset_switches,
        unique_referenced_vertices,
        unreferenced_vertex_count,
        total_triangle_area: total_area as f32,
        min_triangle_area,
        max_triangle_area: max_area,
        avg_triangle_area,
        bounds,
        uv_bounds,
        estimated_vertex_bytes,
        estimated_index_bytes,
        estimated_cmd_bytes,
        estimated_total_bytes,
        per_texture,
    }
}

// ---------------------------------------------------------------------------
// Batch efficiency analyzer
// ---------------------------------------------------------------------------

/// Dominant reason why consecutive non-empty draw commands failed to coalesce.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum StateBreakReason {
    ClipRect,
    Texture,
    VtxOffset,
    ClipRectAndTexture,
    Multiple,
}

impl StateBreakReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClipRect => "clip_rect",
            Self::Texture => "texture_id",
            Self::VtxOffset => "vtx_offset",
            Self::ClipRectAndTexture => "clip_rect+texture_id",
            Self::Multiple => "multiple",
        }
    }
}

impl fmt::Display for StateBreakReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Contiguous run of non-empty commands sharing identical pipeline state.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BatchRun {
    pub start_cmd: usize,
    pub cmd_count: usize,
    pub texture_id: u64,
    pub clip_rect: [f32; 4],
    pub vtx_offset: u32,
    pub elem_count: u32,
    pub triangle_count: usize,
}

/// Batching and draw-call efficiency audit for a [`DrawList`] or [`DrawData`].
#[derive(Clone, Debug, PartialEq)]
pub struct BatchEfficiencyReport {
    pub total_cmds: usize,
    pub non_empty_cmds: usize,
    pub empty_cmds: usize,
    pub total_triangles: usize,
    /// Number of adjacent non-empty command pairs with identical state.
    pub mergeable_adjacent_pairs: usize,
    /// Command count after merging adjacent identical-state commands.
    pub optimal_merged_cmds: usize,
    /// Distinct texture IDs seen across non-empty commands.
    pub theoretical_min_cmds_by_texture: usize,
    /// Distinct `(clip_rect, texture_id, vtx_offset)` states seen.
    pub theoretical_min_cmds_by_state: usize,
    pub texture_switches: usize,
    pub clip_rect_switches: usize,
    pub vtx_offset_switches: usize,
    pub tiny_cmd_count: usize,
    pub small_cmd_count: usize,
    pub large_cmd_count: usize,
    pub min_cmd_triangles: usize,
    pub max_cmd_triangles: usize,
    pub avg_triangles_per_cmd: f32,
    pub median_triangles_per_cmd: f32,
    /// Fraction of non-empty commands that could be eliminated by adjacent
    /// merging (`0.0` means already fully merged).
    pub redundant_cmd_ratio: f32,
    /// Ratio `theoretical_min_cmds_by_state / non_empty_cmds` (`1.0` means no
    /// repeated states across the entire list).
    pub state_reuse_efficiency: f32,
    /// Most frequent cause of state breaks between consecutive commands.
    pub primary_break_reason: Option<StateBreakReason>,
    /// Merged contiguous runs in emission order.
    pub runs: Vec<BatchRun>,
    /// Human-readable tuning recommendations derived from the metrics.
    pub recommendations: Vec<String>,
}

/// Analyzes batching efficiency for `draw_list`.
pub fn analyze_batching(draw_list: &DrawList) -> BatchEfficiencyReport {
    analyze_cmd_batching(&draw_list.cmd_buffer)
}

/// Analyzes batching efficiency for `draw_data`.
pub fn analyze_draw_data_batching(draw_data: &DrawData<'_>) -> BatchEfficiencyReport {
    analyze_cmd_batching(draw_data.commands)
}

fn analyze_cmd_batching(commands: &[DrawCmd]) -> BatchEfficiencyReport {
    let mut non_empty_cmds = 0_usize;
    let mut empty_cmds = 0_usize;
    let mut total_triangles = 0_usize;
    let mut mergeable_adjacent_pairs = 0_usize;
    let mut texture_switches = 0_usize;
    let mut clip_rect_switches = 0_usize;
    let mut vtx_offset_switches = 0_usize;
    let mut tiny_cmd_count = 0_usize;
    let mut small_cmd_count = 0_usize;
    let mut large_cmd_count = 0_usize;
    let mut min_cmd_triangles = usize::MAX;
    let mut max_cmd_triangles = 0_usize;

    let mut break_clip = 0_usize;
    let mut break_tex = 0_usize;
    let mut break_vtx = 0_usize;
    let mut break_clip_tex = 0_usize;
    let mut break_multi = 0_usize;

    let mut unique_textures: HashSet<u64> = HashSet::new();
    let mut unique_states: HashSet<([u32; 4], u64, u32)> = HashSet::new();
    let mut tri_counts: Vec<usize> = Vec::with_capacity(commands.len());
    let mut runs: Vec<BatchRun> = Vec::new();

    let mut prev: Option<DrawCmd> = None;

    for (idx, cmd) in commands.iter().enumerate() {
        if cmd.elem_count == 0 {
            empty_cmds += 1;
            continue;
        }
        non_empty_cmds += 1;
        let tris = (cmd.elem_count / 3) as usize;
        total_triangles += tris;
        tri_counts.push(tris);

        if tris <= TINY_CMD_TRIANGLES {
            tiny_cmd_count += 1;
        } else if tris <= SMALL_CMD_TRIANGLES {
            small_cmd_count += 1;
        } else {
            large_cmd_count += 1;
        }
        if tris < min_cmd_triangles {
            min_cmd_triangles = tris;
        }
        if tris > max_cmd_triangles {
            max_cmd_triangles = tris;
        }

        unique_textures.insert(cmd.texture_id);
        unique_states.insert(cmd_state_key(cmd));

        if let Some(p) = prev {
            let clip_diff = p.clip_rect != cmd.clip_rect;
            let tex_diff = p.texture_id != cmd.texture_id;
            let vtx_diff = p.vtx_offset != cmd.vtx_offset;

            if clip_diff {
                clip_rect_switches += 1;
            }
            if tex_diff {
                texture_switches += 1;
            }
            if vtx_diff {
                vtx_offset_switches += 1;
            }

            match (clip_diff, tex_diff, vtx_diff) {
                (false, false, false) => {
                    mergeable_adjacent_pairs += 1;
                    if let Some(run) = runs.last_mut() {
                        run.cmd_count += 1;
                        run.elem_count = run.elem_count.saturating_add(cmd.elem_count);
                        run.triangle_count += tris;
                    }
                }
                (true, false, false) => break_clip += 1,
                (false, true, false) => break_tex += 1,
                (false, false, true) => break_vtx += 1,
                (true, true, false) => break_clip_tex += 1,
                _ => break_multi += 1,
            }

            if clip_diff || tex_diff || vtx_diff {
                runs.push(BatchRun {
                    start_cmd: idx,
                    cmd_count: 1,
                    texture_id: cmd.texture_id,
                    clip_rect: cmd.clip_rect,
                    vtx_offset: cmd.vtx_offset,
                    elem_count: cmd.elem_count,
                    triangle_count: tris,
                });
            }
        } else {
            runs.push(BatchRun {
                start_cmd: idx,
                cmd_count: 1,
                texture_id: cmd.texture_id,
                clip_rect: cmd.clip_rect,
                vtx_offset: cmd.vtx_offset,
                elem_count: cmd.elem_count,
                triangle_count: tris,
            });
        }

        prev = Some(*cmd);
    }

    if non_empty_cmds == 0 {
        min_cmd_triangles = 0;
    }

    let optimal_merged_cmds = runs.len();
    let theoretical_min_cmds_by_texture = unique_textures.len();
    let theoretical_min_cmds_by_state = unique_states.len();

    let avg_triangles_per_cmd = if non_empty_cmds == 0 {
        0.0
    } else {
        total_triangles as f32 / non_empty_cmds as f32
    };

    let median_triangles_per_cmd = if tri_counts.is_empty() {
        0.0
    } else {
        tri_counts.sort_unstable();
        let mid = tri_counts.len() / 2;
        if tri_counts.len() % 2 == 1 {
            tri_counts[mid] as f32
        } else {
            (tri_counts[mid - 1] + tri_counts[mid]) as f32 * 0.5
        }
    };

    let redundant_cmd_ratio = if non_empty_cmds == 0 {
        0.0
    } else {
        mergeable_adjacent_pairs as f32 / non_empty_cmds as f32
    };

    let state_reuse_efficiency = if non_empty_cmds == 0 {
        1.0
    } else {
        theoretical_min_cmds_by_state as f32 / non_empty_cmds as f32
    };

    let break_counts = [
        (StateBreakReason::ClipRect, break_clip),
        (StateBreakReason::Texture, break_tex),
        (StateBreakReason::VtxOffset, break_vtx),
        (StateBreakReason::ClipRectAndTexture, break_clip_tex),
        (StateBreakReason::Multiple, break_multi),
    ];
    let primary_break_reason = break_counts
        .into_iter()
        .filter(|&(_, count)| count > 0)
        .max_by_key(|&(_, count)| count)
        .map(|(reason, _)| reason);

    let mut recommendations = Vec::new();
    if empty_cmds > 0 {
        recommendations.push(format!(
            "Strip {empty_cmds} empty DrawCmd(s) before backend submission."
        ));
    }
    if mergeable_adjacent_pairs > 0 {
        recommendations.push(format!(
            "Merge {mergeable_adjacent_pairs} adjacent identical-state command pair(s) ({non_empty_cmds} -> {optimal_merged_cmds} cmds)."
        ));
    }
    if non_empty_cmds > theoretical_min_cmds_by_state && optimal_merged_cmds > theoretical_min_cmds_by_state {
        recommendations.push(format!(
            "State thrashing detected: {optimal_merged_cmds} merged runs for only {theoretical_min_cmds_by_state} unique states; consider sorting/channeling by texture or clip rect."
        ));
    }
    if tiny_cmd_count > 0 && non_empty_cmds >= 4 && tiny_cmd_count * 2 >= non_empty_cmds {
        recommendations.push(format!(
            "{tiny_cmd_count} of {non_empty_cmds} commands emit <= {TINY_CMD_TRIANGLES} triangles; consider atlas packing or batching small primitives."
        ));
    }
    if texture_switches > theoretical_min_cmds_by_texture.saturating_sub(1)
        && theoretical_min_cmds_by_texture > 1
    {
        recommendations.push(format!(
            "{texture_switches} texture switches across {theoretical_min_cmds_by_texture} textures; grouping draws by texture or using an atlas will cut draw calls."
        ));
    }

    BatchEfficiencyReport {
        total_cmds: commands.len(),
        non_empty_cmds,
        empty_cmds,
        total_triangles,
        mergeable_adjacent_pairs,
        optimal_merged_cmds,
        theoretical_min_cmds_by_texture,
        theoretical_min_cmds_by_state,
        texture_switches,
        clip_rect_switches,
        vtx_offset_switches,
        tiny_cmd_count,
        small_cmd_count,
        large_cmd_count,
        min_cmd_triangles,
        max_cmd_triangles,
        avg_triangles_per_cmd,
        median_triangles_per_cmd,
        redundant_cmd_ratio,
        state_reuse_efficiency,
        primary_break_reason,
        runs,
        recommendations,
    }
}

// ---------------------------------------------------------------------------
// Degenerate triangle finder
// ---------------------------------------------------------------------------

/// Reason why a triangle was flagged by [`find_degenerate_triangles`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DegenerateReason {
    /// Two or more vertex indices in the triangle are identical.
    DuplicateIndex,
    /// Triangle vertices are strictly collinear (signed area == 0.0).
    Collinear,
    /// Triangle area is non-zero but below or equal to the caller's epsilon.
    NearZeroArea,
    /// One or more triangle vertex positions are NaN or Infinity.
    NonFiniteVertex,
}

impl DegenerateReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DuplicateIndex => "duplicate_index",
            Self::Collinear => "collinear",
            Self::NearZeroArea => "near_zero_area",
            Self::NonFiniteVertex => "non_finite_vertex",
        }
    }
}

impl fmt::Display for DegenerateReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Detailed record of a degenerate triangle inside a draw command.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DegenerateTriangle {
    pub cmd_index: usize,
    pub triangle_index: usize,
    pub idx_offset: usize,
    pub raw_indices: [u32; 3],
    pub resolved_indices: [u32; 3],
    pub area: f32,
    pub signed_double_area: f32,
    pub reason: DegenerateReason,
}

/// Finds all degenerate triangles in `draw_list` using `area_epsilon`.
///
/// Out-of-bounds indices are skipped here (use [`validate_draw_list`] to catch
/// index violations).
pub fn find_degenerate_triangles(
    draw_list: &DrawList,
    area_epsilon: f32,
) -> Vec<DegenerateTriangle> {
    find_degenerate_in_buffers(
        &draw_list.vtx_buffer,
        &draw_list.idx_buffer,
        &draw_list.cmd_buffer,
        area_epsilon,
    )
}

/// Finds all degenerate triangles in `draw_data` using `area_epsilon`.
pub fn find_degenerate_triangles_in_data(
    draw_data: &DrawData<'_>,
    area_epsilon: f32,
) -> Vec<DegenerateTriangle> {
    find_degenerate_in_buffers(
        draw_data.vertices,
        draw_data.indices,
        draw_data.commands,
        area_epsilon,
    )
}

fn find_degenerate_in_buffers(
    vertices: &[Vertex],
    indices: &[u32],
    commands: &[DrawCmd],
    area_epsilon: f32,
) -> Vec<DegenerateTriangle> {
    let eps = if area_epsilon.is_finite() {
        area_epsilon.max(0.0)
    } else {
        DEFAULT_AREA_EPSILON
    };
    let mut found = Vec::new();

    for (cmd_index, cmd) in commands.iter().enumerate() {
        if cmd.elem_count == 0 {
            continue;
        }
        let Ok((start, end)) = resolve_cmd_idx_range(cmd, indices.len()) else {
            continue;
        };
        let tri_count = (end - start) / 3;
        for triangle_index in 0..tri_count {
            let idx_offset = start + triangle_index * 3;
            let raw_indices = [
                indices[idx_offset],
                indices[idx_offset + 1],
                indices[idx_offset + 2],
            ];
            let (Some(i0), Some(i1), Some(i2)) = (
                resolve_vtx_index(raw_indices[0], cmd.vtx_offset, vertices.len()),
                resolve_vtx_index(raw_indices[1], cmd.vtx_offset, vertices.len()),
                resolve_vtx_index(raw_indices[2], cmd.vtx_offset, vertices.len()),
            ) else {
                continue;
            };
            let resolved_indices = [i0 as u32, i1 as u32, i2 as u32];

            if i0 == i1 || i1 == i2 || i0 == i2 {
                found.push(DegenerateTriangle {
                    cmd_index,
                    triangle_index,
                    idx_offset,
                    raw_indices,
                    resolved_indices,
                    area: 0.0,
                    signed_double_area: 0.0,
                    reason: DegenerateReason::DuplicateIndex,
                });
                continue;
            }

            let p0 = vertices[i0].pos;
            let p1 = vertices[i1].pos;
            let p2 = vertices[i2].pos;
            if !is_finite_vec2_arr(p0) || !is_finite_vec2_arr(p1) || !is_finite_vec2_arr(p2) {
                found.push(DegenerateTriangle {
                    cmd_index,
                    triangle_index,
                    idx_offset,
                    raw_indices,
                    resolved_indices,
                    area: f32::NAN,
                    signed_double_area: f32::NAN,
                    reason: DegenerateReason::NonFiniteVertex,
                });
                continue;
            }

            let signed_double_area = signed_double_area_2d(p0, p1, p2);
            let area = signed_double_area.abs() * 0.5;
            if !signed_double_area.is_finite() {
                found.push(DegenerateTriangle {
                    cmd_index,
                    triangle_index,
                    idx_offset,
                    raw_indices,
                    resolved_indices,
                    area,
                    signed_double_area,
                    reason: DegenerateReason::NonFiniteVertex,
                });
            } else if signed_double_area == 0.0 {
                found.push(DegenerateTriangle {
                    cmd_index,
                    triangle_index,
                    idx_offset,
                    raw_indices,
                    resolved_indices,
                    area: 0.0,
                    signed_double_area: 0.0,
                    reason: DegenerateReason::Collinear,
                });
            } else if area <= eps {
                found.push(DegenerateTriangle {
                    cmd_index,
                    triangle_index,
                    idx_offset,
                    raw_indices,
                    resolved_indices,
                    area,
                    signed_double_area,
                    reason: DegenerateReason::NearZeroArea,
                });
            }
        }
    }

    found
}

// ---------------------------------------------------------------------------
// Overdraw grid estimator
// ---------------------------------------------------------------------------

/// Coarse software-rasterized overdraw heatmap for a viewport rectangle.
///
/// Each cell stores how many scissor-clipped triangles covered its center
/// point. Row-major layout: `cells[row * cols + col]`.
#[derive(Clone, Debug, PartialEq)]
pub struct OverdrawGrid {
    pub viewport: Rect,
    pub cols: usize,
    pub rows: usize,
    pub cell_width: f32,
    pub cell_height: f32,
    pub cells: Vec<u32>,
    pub max_overdraw: u32,
    pub max_cell: Option<(usize, usize)>,
    pub covered_cells: usize,
    pub total_samples: u64,
    /// Mean overdraw across covered cells (`0.0` if nothing was rasterized).
    pub average_overdraw: f32,
    /// Mean overdraw across the entire grid (`total_samples / (cols * rows)`).
    pub fill_rate_ratio: f32,
    /// Triangles skipped because their scissor rect did not overlap the viewport.
    pub clipped_triangles: usize,
    /// Triangles skipped due to OOB indices, non-finite vertices, zero area, or
    /// zero alpha (when enabled).
    pub skipped_triangles: usize,
}

impl OverdrawGrid {
    /// Reads the overdraw count at `(col, row)`, returning `0` if out of range.
    #[inline]
    pub fn get(&self, col: usize, row: usize) -> u32 {
        if col >= self.cols || row >= self.rows {
            return 0;
        }
        self.cells[row * self.cols + col]
    }

    /// Returns a sorted `(overdraw_depth, cell_count)` histogram.
    pub fn histogram(&self) -> Vec<(u32, usize)> {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &v in &self.cells {
            *counts.entry(v).or_insert(0) += 1;
        }
        let mut pairs: Vec<(u32, usize)> = counts.into_iter().collect();
        pairs.sort_unstable_by_key(|&(depth, _)| depth);
        pairs
    }

    /// Returns all cells with overdraw `>= threshold`, sorted highest first.
    pub fn hotspot_cells(&self, threshold: u32) -> Vec<(usize, usize, u32)> {
        let mut hot = Vec::new();
        for row in 0..self.rows {
            for col in 0..self.cols {
                let count = self.cells[row * self.cols + col];
                if count >= threshold {
                    hot.push((col, row, count));
                }
            }
        }
        hot.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.1.cmp(&b.1)).then_with(|| a.0.cmp(&b.0)));
        hot
    }

    /// Renders an ASCII density heatmap (`.`, `1`-`9`, `+`) suitable for logs
    /// and snapshot tests.
    pub fn to_ascii_heatmap(&self) -> String {
        let mut out = String::with_capacity(self.rows * (self.cols + 1));
        for row in 0..self.rows {
            for col in 0..self.cols {
                let v = self.cells[row * self.cols + col];
                let ch = match v {
                    0 => '.',
                    1..=9 => (b'0' + v as u8) as char,
                    _ => '+',
                };
                out.push(ch);
            }
            if row + 1 < self.rows {
                out.push('\n');
            }
        }
        out
    }
}

/// Estimates per-cell triangle overdraw for `draw_list` over `viewport`.
pub fn compute_overdraw_grid(
    draw_list: &DrawList,
    viewport: Rect,
    cols: usize,
    rows: usize,
) -> OverdrawGrid {
    compute_overdraw_grid_ex(draw_list, viewport, cols, rows, false)
}

/// Estimates per-cell triangle overdraw for `draw_list`, optionally skipping
/// triangles whose three vertices all have alpha equal to zero.
pub fn compute_overdraw_grid_ex(
    draw_list: &DrawList,
    viewport: Rect,
    cols: usize,
    rows: usize,
    ignore_zero_alpha: bool,
) -> OverdrawGrid {
    compute_overdraw_in_buffers(
        &draw_list.vtx_buffer,
        &draw_list.idx_buffer,
        &draw_list.cmd_buffer,
        viewport,
        cols,
        rows,
        ignore_zero_alpha,
    )
}

/// Estimates per-cell triangle overdraw for `draw_data` over `viewport`.
pub fn compute_overdraw_grid_for_data(
    draw_data: &DrawData<'_>,
    viewport: Rect,
    cols: usize,
    rows: usize,
) -> OverdrawGrid {
    compute_overdraw_grid_for_data_ex(draw_data, viewport, cols, rows, false)
}

/// Estimates per-cell triangle overdraw for `draw_data`, optionally skipping
/// zero-alpha triangles.
pub fn compute_overdraw_grid_for_data_ex(
    draw_data: &DrawData<'_>,
    viewport: Rect,
    cols: usize,
    rows: usize,
    ignore_zero_alpha: bool,
) -> OverdrawGrid {
    compute_overdraw_in_buffers(
        draw_data.vertices,
        draw_data.indices,
        draw_data.commands,
        viewport,
        cols,
        rows,
        ignore_zero_alpha,
    )
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

/// Top-left edge rule in screen space (`+X` right, `+Y` down) for CW-wound
/// triangles so shared edges between adjacent triangles are counted once.
#[inline]
fn is_top_left_edge(ax: f32, ay: f32, bx: f32, by: f32) -> bool {
    let dx = bx - ax;
    let dy = by - ay;
    dy < 0.0 || (dy == 0.0 && dx > 0.0)
}

fn compute_overdraw_in_buffers(
    vertices: &[Vertex],
    indices: &[u32],
    commands: &[DrawCmd],
    viewport: Rect,
    cols: usize,
    rows: usize,
    ignore_zero_alpha: bool,
) -> OverdrawGrid {
    let vp_w = viewport.width();
    let vp_h = viewport.height();
    if cols == 0
        || rows == 0
        || !is_finite_rect_arr(viewport.to_array())
        || vp_w <= 0.0
        || vp_h <= 0.0
    {
        return OverdrawGrid {
            viewport,
            cols,
            rows,
            cell_width: 0.0,
            cell_height: 0.0,
            cells: Vec::new(),
            max_overdraw: 0,
            max_cell: None,
            covered_cells: 0,
            total_samples: 0,
            average_overdraw: 0.0,
            fill_rate_ratio: 0.0,
            clipped_triangles: 0,
            skipped_triangles: 0,
        };
    }

    let total_cells = cols.saturating_mul(rows);
    let mut cells = vec![0_u32; total_cells];
    let cell_width = vp_w / cols as f32;
    let cell_height = vp_h / rows as f32;
    let mut clipped_triangles = 0_usize;
    let mut skipped_triangles = 0_usize;

    for cmd in commands {
        if cmd.elem_count == 0 {
            continue;
        }
        let Ok((start, end)) = resolve_cmd_idx_range(cmd, indices.len()) else {
            skipped_triangles += (cmd.elem_count / 3) as usize;
            continue;
        };
        let tri_count = (end - start) / 3;
        let Some(clip) = intersect_clip_rect(cmd.clip_rect, viewport) else {
            clipped_triangles += tri_count;
            continue;
        };

        for tri in 0..tri_count {
            let base = start + tri * 3;
            let (Some(i0), Some(i1), Some(i2)) = (
                resolve_vtx_index(indices[base], cmd.vtx_offset, vertices.len()),
                resolve_vtx_index(indices[base + 1], cmd.vtx_offset, vertices.len()),
                resolve_vtx_index(indices[base + 2], cmd.vtx_offset, vertices.len()),
            ) else {
                skipped_triangles += 1;
                continue;
            };

            let v0 = &vertices[i0];
            let v1 = &vertices[i1];
            let v2 = &vertices[i2];

            if ignore_zero_alpha
                && (v0.col & IM_COL32_A_MASK) == 0
                && (v1.col & IM_COL32_A_MASK) == 0
                && (v2.col & IM_COL32_A_MASK) == 0
            {
                skipped_triangles += 1;
                continue;
            }

            if !is_finite_vec2_arr(v0.pos)
                || !is_finite_vec2_arr(v1.pos)
                || !is_finite_vec2_arr(v2.pos)
            {
                skipped_triangles += 1;
                continue;
            }

            let signed = signed_double_area_2d(v0.pos, v1.pos, v2.pos);
            if !signed.is_finite() || signed == 0.0 {
                skipped_triangles += 1;
                continue;
            }

            let tri_min_x = v0.pos[0].min(v1.pos[0]).min(v2.pos[0]).max(clip.min.x);
            let tri_min_y = v0.pos[1].min(v1.pos[1]).min(v2.pos[1]).max(clip.min.y);
            let tri_max_x = v0.pos[0].max(v1.pos[0]).max(v2.pos[0]).min(clip.max.x);
            let tri_max_y = v0.pos[1].max(v1.pos[1]).max(v2.pos[1]).min(clip.max.y);

            if tri_min_x >= tri_max_x || tri_min_y >= tri_max_y {
                clipped_triangles += 1;
                continue;
            }

            // Determine inclusive grid cell bounds covering [tri_min, tri_max].
            let min_col = (((tri_min_x - viewport.min.x) / cell_width).floor() as isize)
                .clamp(0, cols.saturating_sub(1) as isize) as usize;
            let max_col = (((tri_max_x - viewport.min.x) / cell_width).floor() as isize)
                .clamp(0, cols.saturating_sub(1) as isize) as usize;
            let min_row = (((tri_min_y - viewport.min.y) / cell_height).floor() as isize)
                .clamp(0, rows.saturating_sub(1) as isize) as usize;
            let max_row = (((tri_max_y - viewport.min.y) / cell_height).floor() as isize)
                .clamp(0, rows.saturating_sub(1) as isize) as usize;

            // Normalize orientation so inside tests are always `>= 0.0`.
            let (p0, p1, p2) = if signed > 0.0 {
                (v0.pos, v1.pos, v2.pos)
            } else {
                (v0.pos, v2.pos, v1.pos)
            };
            let e0_tl = is_top_left_edge(p0[0], p0[1], p1[0], p1[1]);
            let e1_tl = is_top_left_edge(p1[0], p1[1], p2[0], p2[1]);
            let e2_tl = is_top_left_edge(p2[0], p2[1], p0[0], p0[1]);

            for row in min_row..=max_row {
                let py = viewport.min.y + (row as f32 + 0.5) * cell_height;
                if py < clip.min.y || py > clip.max.y {
                    continue;
                }
                let row_off = row * cols;
                for col in min_col..=max_col {
                    let px = viewport.min.x + (col as f32 + 0.5) * cell_width;
                    if px < clip.min.x || px > clip.max.x {
                        continue;
                    }
                    let e0 = edge_fn(p0[0], p0[1], p1[0], p1[1], px, py);
                    let e1 = edge_fn(p1[0], p1[1], p2[0], p2[1], px, py);
                    let e2 = edge_fn(p2[0], p2[1], p0[0], p0[1], px, py);
                    let inside0 = e0 > 0.0 || (e0 >= -1e-6 && e0_tl);
                    let inside1 = e1 > 0.0 || (e1 >= -1e-6 && e1_tl);
                    let inside2 = e2 > 0.0 || (e2 >= -1e-6 && e2_tl);
                    if inside0 && inside1 && inside2 {
                        cells[row_off + col] = cells[row_off + col].saturating_add(1);
                    }
                }
            }
        }
    }

    let mut max_overdraw = 0_u32;
    let mut max_cell = None;
    let mut covered_cells = 0_usize;
    let mut total_samples = 0_u64;

    for row in 0..rows {
        let row_off = row * cols;
        for col in 0..cols {
            let v = cells[row_off + col];
            if v > 0 {
                covered_cells += 1;
                total_samples += v as u64;
                if v > max_overdraw {
                    max_overdraw = v;
                    max_cell = Some((col, row));
                }
            }
        }
    }

    let average_overdraw = if covered_cells == 0 {
        0.0
    } else {
        total_samples as f32 / covered_cells as f32
    };
    let fill_rate_ratio = if total_cells == 0 {
        0.0
    } else {
        total_samples as f32 / total_cells as f32
    };

    OverdrawGrid {
        viewport,
        cols,
        rows,
        cell_width,
        cell_height,
        cells,
        max_overdraw,
        max_cell,
        covered_cells,
        total_samples,
        average_overdraw,
        fill_rate_ratio,
        clipped_triangles,
        skipped_triangles,
    }
}

// ---------------------------------------------------------------------------
// Summary dump formatter
// ---------------------------------------------------------------------------

/// Formats a comprehensive human-readable diagnostic summary of `draw_list`.
pub fn dump_draw_list_summary(draw_list: &DrawList) -> String {
    dump_draw_list_summary_with_options(
        draw_list,
        &ValidationOptions::default(),
        DEFAULT_MAX_DUMP_CMDS,
    )
}

/// Formats a summary of `draw_list` using custom validation options and a cap
/// on the number of commands printed in the command table.
pub fn dump_draw_list_summary_with_options(
    draw_list: &DrawList,
    options: &ValidationOptions,
    max_cmds_shown: usize,
) -> String {
    let stats = compute_draw_list_stats(draw_list);
    let batch = analyze_batching(draw_list);
    let issues = validate_draw_list_with_options(draw_list, options);
    format_summary_report(
        "DrawList",
        &draw_list.cmd_buffer,
        &stats,
        &batch,
        &issues,
        max_cmds_shown,
    )
}

/// Formats a comprehensive human-readable diagnostic summary of `draw_data`.
pub fn dump_draw_data_summary(draw_data: &DrawData<'_>) -> String {
    let stats = compute_draw_data_stats(draw_data);
    let batch = analyze_draw_data_batching(draw_data);
    let issues = validate_draw_data(draw_data);
    let mut report = format_summary_report(
        "DrawData",
        draw_data.commands,
        &stats,
        &batch,
        &issues,
        DEFAULT_MAX_DUMP_CMDS,
    );
    let _ = writeln!(
        &mut report,
        "Display: valid={} pos=({:.1}, {:.1}) size=({:.1}, {:.1}) fb_scale=({:.2}, {:.2})",
        draw_data.valid,
        draw_data.display_pos[0],
        draw_data.display_pos[1],
        draw_data.display_size[0],
        draw_data.display_size[1],
        draw_data.framebuffer_scale[0],
        draw_data.framebuffer_scale[1],
    );
    report
}

fn format_summary_report(
    label: &str,
    commands: &[DrawCmd],
    stats: &DrawListStats,
    batch: &BatchEfficiencyReport,
    issues: &[DrawIssue],
    max_cmds_shown: usize,
) -> String {
    let mut out = String::with_capacity(1024);
    let (errs, warns, infos) = summarize_issues(issues);

    let _ = writeln!(&mut out, "=== {label} Summary ===");
    let _ = writeln!(
        &mut out,
        "Commands: {} total ({} non-empty, {} empty) | Vertices: {} ({} unreferenced) | Indices: {} | Triangles: {}",
        stats.cmd_count,
        stats.non_empty_cmd_count,
        stats.empty_cmd_count,
        stats.vertex_count,
        stats.unreferenced_vertex_count,
        stats.index_count,
        stats.triangle_count,
    );
    let _ = writeln!(
        &mut out,
        "Memory: {} total (vtx={}, idx={}, cmd={}) | {:.1} B/tri | vtx_reuse={:.2}x",
        format_bytes(stats.estimated_total_bytes),
        format_bytes(stats.estimated_vertex_bytes),
        format_bytes(stats.estimated_index_bytes),
        format_bytes(stats.estimated_cmd_bytes),
        stats.memory_per_triangle_bytes(),
        stats.vertex_reuse_ratio(),
    );
    let _ = writeln!(
        &mut out,
        "Geometry: CW={} CCW={} degenerate={} zero_alpha={} | area total={:.2} min={:.4} avg={:.2} max={:.2}",
        stats.cw_triangle_count,
        stats.ccw_triangle_count,
        stats.degenerate_triangle_count,
        stats.zero_alpha_triangle_count,
        stats.total_triangle_area,
        stats.min_triangle_area,
        stats.avg_triangle_area,
        stats.max_triangle_area,
    );
    if let Some(b) = stats.bounds {
        let _ = writeln!(
            &mut out,
            "Bounds: pos=({:.1}, {:.1})..({:.1}, {:.1}) size=({:.1}x{:.1})",
            b.min.x,
            b.min.y,
            b.max.x,
            b.max.y,
            b.width(),
            b.height(),
        );
    }
    if let Some(uv) = stats.uv_bounds {
        let _ = writeln!(
            &mut out,
            "UV Bounds: ({:.3}, {:.3})..({:.3}, {:.3})",
            uv.min.x, uv.min.y, uv.max.x, uv.max.y,
        );
    }

    let _ = writeln!(
        &mut out,
        "Batching: merged_runs={} (min_by_state={}, min_by_tex={}) | switches tex={} clip={} vtx_off={}",
        batch.optimal_merged_cmds,
        batch.theoretical_min_cmds_by_state,
        batch.theoretical_min_cmds_by_texture,
        batch.texture_switches,
        batch.clip_rect_switches,
        batch.vtx_offset_switches,
    );
    let _ = writeln!(
        &mut out,
        "  tris/cmd: min={} med={:.1} avg={:.1} max={} | redundant={:.1}% state_reuse={:.1}%",
        batch.min_cmd_triangles,
        batch.median_triangles_per_cmd,
        batch.avg_triangles_per_cmd,
        batch.max_cmd_triangles,
        batch.redundant_cmd_ratio * 100.0,
        batch.state_reuse_efficiency * 100.0,
    );
    if let Some(reason) = batch.primary_break_reason {
        let _ = writeln!(&mut out, "  primary_break_reason={reason}");
    }

    if !stats.per_texture.is_empty() {
        let _ = writeln!(&mut out, "Textures ({}):", stats.unique_texture_count);
        for tex in stats.per_texture.iter().take(16) {
            let _ = writeln!(
                &mut out,
                "  tex={:#x}: cmds={} tris={} idxs={}",
                tex.texture_id, tex.cmd_count, tex.triangle_count, tex.index_count,
            );
        }
        if stats.per_texture.len() > 16 {
            let _ = writeln!(&mut out, "  ... ({} more)", stats.per_texture.len() - 16);
        }
    }

    if !commands.is_empty() && max_cmds_shown > 0 {
        let _ = writeln!(&mut out, "Commands:");
        for (i, cmd) in commands.iter().take(max_cmds_shown).enumerate() {
            let _ = writeln!(
                &mut out,
                "  [{i}] elem={} ({} tris) idx={} vtx={} tex={:#x} clip=({:.1}, {:.1}, {:.1}, {:.1})",
                cmd.elem_count,
                cmd.elem_count / 3,
                cmd.idx_offset,
                cmd.vtx_offset,
                cmd.texture_id,
                cmd.clip_rect[0],
                cmd.clip_rect[1],
                cmd.clip_rect[2],
                cmd.clip_rect[3],
            );
        }
        if commands.len() > max_cmds_shown {
            let _ = writeln!(
                &mut out,
                "  ... ({} more commands omitted)",
                commands.len() - max_cmds_shown
            );
        }
    }

    let _ = writeln!(
        &mut out,
        "Validation: {} issue(s) ({errs} error, {warns} warning, {infos} info)",
        issues.len(),
    );
    for issue in issues.iter().take(16) {
        let _ = writeln!(&mut out, "  - {issue}");
    }
    if issues.len() > 16 {
        let _ = writeln!(&mut out, "  ... ({} more issues omitted)", issues.len() - 16);
    }

    for rec in &batch.recommendations {
        let _ = writeln!(&mut out, "Hint: {rec}");
    }

    out
}

// ---------------------------------------------------------------------------
// DrawList comparison & diffing
// ---------------------------------------------------------------------------

/// Structural and quantitative diff between two [`DrawList`] or [`DrawData`]
/// snapshots (`b - a`).
#[derive(Clone, Debug, PartialEq)]
pub struct DrawListDiff {
    pub cmd_delta: isize,
    pub non_empty_cmd_delta: isize,
    pub vertex_delta: isize,
    pub index_delta: isize,
    pub triangle_delta: isize,
    pub memory_bytes_delta: isize,
    pub texture_switch_delta: isize,
    pub clip_rect_switch_delta: isize,
    pub degenerate_delta: isize,
    pub commands_equal: bool,
    pub indices_equal: bool,
    pub vertices_equal: bool,
    pub exact_equal: bool,
    pub first_cmd_diff: Option<usize>,
    pub first_index_diff: Option<usize>,
    pub first_vertex_diff: Option<usize>,
    pub max_pos_diff: f32,
    pub max_uv_diff: f32,
    pub color_diff_count: usize,
    pub a_stats: DrawListStats,
    pub b_stats: DrawListStats,
}

impl DrawListDiff {
    /// Returns `true` if both draw lists matched in commands, indices, and
    /// vertices (within the comparison epsilon).
    #[inline]
    pub const fn is_empty_diff(&self) -> bool {
        self.exact_equal
    }

    /// Formats a concise multi-line diff report.
    pub fn format_report(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = writeln!(
            &mut out,
            "DrawListDiff (equal={}): cmds={:+} (non_empty={:+}) vtx={:+} idx={:+} tris={:+} mem={:+} B",
            self.exact_equal,
            self.cmd_delta,
            self.non_empty_cmd_delta,
            self.vertex_delta,
            self.index_delta,
            self.triangle_delta,
            self.memory_bytes_delta,
        );
        let _ = writeln!(
            &mut out,
            "  switches: tex={:+} clip={:+} | degenerate={:+}",
            self.texture_switch_delta, self.clip_rect_switch_delta, self.degenerate_delta,
        );
        let _ = writeln!(
            &mut out,
            "  buffers: cmds_eq={} idx_eq={} vtx_eq={} | max_pos_diff={:.6} max_uv_diff={:.6} color_diffs={}",
            self.commands_equal,
            self.indices_equal,
            self.vertices_equal,
            self.max_pos_diff,
            self.max_uv_diff,
            self.color_diff_count,
        );
        if let Some(i) = self.first_cmd_diff {
            let _ = writeln!(&mut out, "  first_cmd_diff={i}");
        }
        if let Some(i) = self.first_index_diff {
            let _ = writeln!(&mut out, "  first_index_diff={i}");
        }
        if let Some(i) = self.first_vertex_diff {
            let _ = writeln!(&mut out, "  first_vertex_diff={i}");
        }
        out
    }
}

impl fmt::Display for DrawListDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_report())
    }
}

/// Compares two [`DrawList`] instances exactly (epsilon `0.0`).
pub fn compare_draw_lists(a: &DrawList, b: &DrawList) -> DrawListDiff {
    compare_draw_lists_with_epsilon(a, b, 0.0)
}

/// Compares two [`DrawList`] instances, treating floating-point coordinate,
/// UV, and clip-rect differences `<= epsilon` as equal.
pub fn compare_draw_lists_with_epsilon(a: &DrawList, b: &DrawList, epsilon: f32) -> DrawListDiff {
    compare_buffers(
        &a.vtx_buffer,
        &a.idx_buffer,
        &a.cmd_buffer,
        &b.vtx_buffer,
        &b.idx_buffer,
        &b.cmd_buffer,
        epsilon,
    )
}

/// Compares two [`DrawData`] views exactly (epsilon `0.0`).
pub fn compare_draw_data(a: &DrawData<'_>, b: &DrawData<'_>) -> DrawListDiff {
    compare_draw_data_with_epsilon(a, b, 0.0)
}

/// Compares two [`DrawData`] views with a floating-point tolerance `epsilon`.
pub fn compare_draw_data_with_epsilon(
    a: &DrawData<'_>,
    b: &DrawData<'_>,
    epsilon: f32,
) -> DrawListDiff {
    compare_buffers(
        a.vertices, a.indices, a.commands, b.vertices, b.indices, b.commands, epsilon,
    )
}

#[inline]
fn f32_approx_eq(a: f32, b: f32, eps: f32) -> bool {
    if a == b {
        return true;
    }
    if a.is_nan() && b.is_nan() {
        return false;
    }
    (a - b).abs() <= eps
}

#[inline]
fn cmd_approx_eq(a: &DrawCmd, b: &DrawCmd, eps: f32) -> bool {
    a.texture_id == b.texture_id
        && a.vtx_offset == b.vtx_offset
        && a.idx_offset == b.idx_offset
        && a.elem_count == b.elem_count
        && f32_approx_eq(a.clip_rect[0], b.clip_rect[0], eps)
        && f32_approx_eq(a.clip_rect[1], b.clip_rect[1], eps)
        && f32_approx_eq(a.clip_rect[2], b.clip_rect[2], eps)
        && f32_approx_eq(a.clip_rect[3], b.clip_rect[3], eps)
}

fn compare_buffers(
    a_vtx: &[Vertex],
    a_idx: &[u32],
    a_cmd: &[DrawCmd],
    b_vtx: &[Vertex],
    b_idx: &[u32],
    b_cmd: &[DrawCmd],
    epsilon: f32,
) -> DrawListDiff {
    let eps = if epsilon.is_finite() {
        epsilon.max(0.0)
    } else {
        0.0
    };

    let a_stats = compute_buffers_stats(a_vtx, a_idx, a_cmd);
    let b_stats = compute_buffers_stats(b_vtx, b_idx, b_cmd);

    let mut first_cmd_diff = None;
    let common_cmds = a_cmd.len().min(b_cmd.len());
    for i in 0..common_cmds {
        if !cmd_approx_eq(&a_cmd[i], &b_cmd[i], eps) {
            first_cmd_diff = Some(i);
            break;
        }
    }
    if first_cmd_diff.is_none() && a_cmd.len() != b_cmd.len() {
        first_cmd_diff = Some(common_cmds);
    }
    let commands_equal = first_cmd_diff.is_none();

    let mut first_index_diff = None;
    let common_idxs = a_idx.len().min(b_idx.len());
    for i in 0..common_idxs {
        if a_idx[i] != b_idx[i] {
            first_index_diff = Some(i);
            break;
        }
    }
    if first_index_diff.is_none() && a_idx.len() != b_idx.len() {
        first_index_diff = Some(common_idxs);
    }
    let indices_equal = first_index_diff.is_none();

    let mut first_vertex_diff = None;
    let mut max_pos_diff = 0.0_f32;
    let mut max_uv_diff = 0.0_f32;
    let mut color_diff_count = 0_usize;
    let common_vtx = a_vtx.len().min(b_vtx.len());

    for i in 0..common_vtx {
        let va = &a_vtx[i];
        let vb = &b_vtx[i];

        let dx = (va.pos[0] - vb.pos[0]).abs();
        let dy = (va.pos[1] - vb.pos[1]).abs();
        let dpos = dx.max(dy);
        if dpos.is_nan() {
            max_pos_diff = f32::NAN;
        } else if !max_pos_diff.is_nan() && dpos > max_pos_diff {
            max_pos_diff = dpos;
        }

        let du = (va.uv[0] - vb.uv[0]).abs();
        let dv = (va.uv[1] - vb.uv[1]).abs();
        let duv = du.max(dv);
        if duv.is_nan() {
            max_uv_diff = f32::NAN;
        } else if !max_uv_diff.is_nan() && duv > max_uv_diff {
            max_uv_diff = duv;
        }

        if va.col != vb.col {
            color_diff_count += 1;
        }

        let pos_eq = f32_approx_eq(va.pos[0], vb.pos[0], eps)
            && f32_approx_eq(va.pos[1], vb.pos[1], eps);
        let uv_eq = f32_approx_eq(va.uv[0], vb.uv[0], eps)
            && f32_approx_eq(va.uv[1], vb.uv[1], eps);
        if first_vertex_diff.is_none() && (!pos_eq || !uv_eq || va.col != vb.col) {
            first_vertex_diff = Some(i);
        }
    }
    if first_vertex_diff.is_none() && a_vtx.len() != b_vtx.len() {
        first_vertex_diff = Some(common_vtx);
    }
    let vertices_equal = first_vertex_diff.is_none();

    let exact_equal = commands_equal && indices_equal && vertices_equal;

    DrawListDiff {
        cmd_delta: b_stats.cmd_count as isize - a_stats.cmd_count as isize,
        non_empty_cmd_delta: b_stats.non_empty_cmd_count as isize
            - a_stats.non_empty_cmd_count as isize,
        vertex_delta: b_stats.vertex_count as isize - a_stats.vertex_count as isize,
        index_delta: b_stats.index_count as isize - a_stats.index_count as isize,
        triangle_delta: b_stats.triangle_count as isize - a_stats.triangle_count as isize,
        memory_bytes_delta: b_stats.estimated_total_bytes as isize
            - a_stats.estimated_total_bytes as isize,
        texture_switch_delta: b_stats.texture_switches as isize - a_stats.texture_switches as isize,
        clip_rect_switch_delta: b_stats.clip_rect_switches as isize
            - a_stats.clip_rect_switches as isize,
        degenerate_delta: b_stats.degenerate_triangle_count as isize
            - a_stats.degenerate_triangle_count as isize,
        commands_equal,
        indices_equal,
        vertices_equal,
        exact_equal,
        first_cmd_diff,
        first_index_diff,
        first_vertex_diff,
        max_pos_diff,
        max_uv_diff,
        color_diff_count,
        a_stats,
        b_stats,
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IM_COL32_WHITE;

    fn make_cw_triangle_list(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], col: u32) -> DrawList {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        dl.vtx_buffer.push(Vertex {
            pos: p0,
            uv: [0.0, 0.0],
            col,
        });
        dl.vtx_buffer.push(Vertex {
            pos: p1,
            uv: [1.0, 0.0],
            col,
        });
        dl.vtx_buffer.push(Vertex {
            pos: p2,
            uv: [0.0, 1.0],
            col,
        });
        dl.idx_buffer.extend_from_slice(&[0, 1, 2]);
        dl.cmd_buffer[0].elem_count = 3;
        dl
    }

    fn make_rect_list(x0: f32, y0: f32, x1: f32, y1: f32) -> DrawList {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        dl.add_rect_filled(Vec2::new(x0, y0), Vec2::new(x1, y1), IM_COL32_WHITE);
        dl
    }

    #[test]
    fn valid_rect_draw_list_passes_default_validation() {
        let dl = make_rect_list(10.0, 20.0, 110.0, 70.0);
        let issues = validate_draw_list(&dl);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");
    }

    #[test]
    fn catches_nan_and_inf_vertex_coords() {
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl.vtx_buffer[1].pos = [f32::NAN, 0.0];
        dl.vtx_buffer[2].pos = [0.0, f32::INFINITY];
        dl.vtx_buffer[0].uv = [f32::NEG_INFINITY, 0.5];

        let issues = validate_draw_list(&dl);
        assert!(has_errors(&issues));
        let pos_errors = issues
            .iter()
            .filter(|i| i.kind == DrawIssueKind::NonFiniteVertexPos)
            .count();
        let uv_errors = issues
            .iter()
            .filter(|i| i.kind == DrawIssueKind::NonFiniteVertexUv)
            .count();
        assert_eq!(pos_errors, 2);
        assert_eq!(uv_errors, 1);
    }

    #[test]
    fn catches_uv_out_of_range_when_enabled() {
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl.vtx_buffer[1].uv = [1.5, -0.1];

        let default_issues = validate_draw_list(&dl);
        assert!(!default_issues.iter().any(|i| i.kind == DrawIssueKind::UvOutOfRange));

        let strict_issues = validate_draw_list_with_options(&dl, &ValidationOptions::strict());
        assert!(strict_issues.iter().any(|i| {
            i.kind == DrawIssueKind::UvOutOfRange && i.vtx_index == Some(1)
        }));
    }

    #[test]
    fn catches_oob_indices_and_cmd_range_violations() {
        // Out-of-bounds vertex index.
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl.idx_buffer[2] = 99;
        let issues = validate_draw_list(&dl);
        assert!(issues.iter().any(|i| {
            i.kind == DrawIssueKind::IndexOutOfBounds
                && i.cmd_index == Some(0)
                && i.idx_index == Some(2)
        }));

        // Command index range exceeds idx_buffer.len().
        let mut dl2 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl2.cmd_buffer[0].elem_count = 6;
        let issues2 = validate_draw_list(&dl2);
        assert!(issues2.iter().any(|i| i.kind == DrawIssueKind::CmdIndexOutOfBounds));

        // Integer overflow on idx_offset + elem_count.
        let mut dl3 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl3.cmd_buffer[0].idx_offset = u32::MAX - 1;
        dl3.cmd_buffer[0].elem_count = 3;
        let issues3 = validate_draw_list(&dl3);
        assert!(issues3.iter().any(|i| i.kind == DrawIssueKind::CmdIndexRangeOverflow));

        // Out-of-bounds vtx_offset.
        let mut dl4 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl4.cmd_buffer[0].vtx_offset = 10;
        let issues4 = validate_draw_list(&dl4);
        assert!(issues4.iter().any(|i| i.kind == DrawIssueKind::CmdVertexOffsetOutOfBounds));
    }

    #[test]
    fn catches_empty_cmds_and_unaligned_elem_count() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        // Reset creates one empty DrawCmd.
        let issues = validate_draw_list(&dl);
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::EmptyDrawCmd));

        // Disable empty-cmd check.
        let mut opts = ValidationOptions::default();
        opts.check_empty_cmds = false;
        assert!(validate_draw_list_with_options(&dl, &opts).is_empty());

        // Unaligned elem_count.
        let mut dl2 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl2.idx_buffer.push(0);
        dl2.cmd_buffer[0].elem_count = 4;
        let issues2 = validate_draw_list(&dl2);
        assert!(issues2.iter().any(|i| i.kind == DrawIssueKind::UnalignedElemCount));
    }

    #[test]
    fn catches_inverted_empty_non_finite_and_offscreen_clip_rects() {
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl.cmd_buffer[0].clip_rect = [100.0, 10.0, 50.0, 60.0];
        let issues = validate_draw_list(&dl);
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::InvertedClipRect));

        dl.cmd_buffer[0].clip_rect = [f32::NAN, 0.0, 100.0, 100.0];
        let issues_nan = validate_draw_list(&dl);
        assert!(issues_nan.iter().any(|i| i.kind == DrawIssueKind::NonFiniteClipRect));

        dl.cmd_buffer[0].clip_rect = [50.0, 10.0, 50.0, 60.0];
        let mut opts = ValidationOptions::default();
        opts.check_empty_clip_rects = true;
        let issues_empty = validate_draw_list_with_options(&dl, &opts);
        assert!(issues_empty.iter().any(|i| i.kind == DrawIssueKind::EmptyClipRect));

        dl.cmd_buffer[0].clip_rect = [2000.0, 2000.0, 2100.0, 2100.0];
        opts.check_empty_clip_rects = false;
        opts.display_bounds = Some(Rect::from_coords(0.0, 0.0, 1280.0, 720.0));
        let issues_off = validate_draw_list_with_options(&dl, &opts);
        assert!(issues_off.iter().any(|i| i.kind == DrawIssueKind::ClipRectOutsideViewport));
    }

    #[test]
    fn catches_bad_winding_in_both_directions() {
        // Screen-space (+Y down): (0,0)->(10,0)->(0,10) is CW (signed 2x area = +100).
        let cw = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        assert!(validate_draw_list(&cw).is_empty());

        // Flip winding to CCW (signed 2x area = -100).
        let mut ccw = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        ccw.idx_buffer.swap(1, 2);
        let issues_ccw = validate_draw_list(&ccw);
        assert!(issues_ccw.iter().any(|i| {
            i.kind == DrawIssueKind::InconsistentWinding && i.triangle_index == Some(0)
        }));

        // Expecting CCW should accept ccw and flag cw.
        let mut opts = ValidationOptions::default();
        opts.expected_winding = WindingOrder::CounterClockwise;
        assert!(validate_draw_list_with_options(&ccw, &opts).is_empty());
        assert!(
            validate_draw_list_with_options(&cw, &opts)
                .iter()
                .any(|i| i.kind == DrawIssueKind::InconsistentWinding)
        );
    }

    #[test]
    fn validates_draw_data_metadata_and_viewport() {
        let dl = make_rect_list(0.0, 0.0, 50.0, 50.0);
        let mut dd = dl.to_draw_data([800.0, 600.0]);
        assert!(validate_draw_data(&dd).is_empty());

        dd.valid = false;
        dd.display_size = [0.0, 600.0];
        dd.framebuffer_scale = [-1.0, 1.0];
        let issues = validate_draw_data(&dd);
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::InvalidDrawDataFlag));
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::InvalidDisplaySize));
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::InvalidFramebufferScale));

        dd.display_pos = [f32::NAN, 0.0];
        let issues_nf = validate_draw_data(&dd);
        assert!(issues_nf.iter().any(|i| i.kind == DrawIssueKind::NonFiniteDisplayMetrics));
    }

    #[test]
    fn catches_missing_cmds_uncovered_and_overlapping_ranges() {
        let mut dl = DrawList::new();
        dl.vtx_buffer.push(Vertex::default());
        dl.idx_buffer.extend_from_slice(&[0, 0, 0]);
        let issues = validate_draw_list(&dl);
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::MissingDrawCmds));

        let mut dl2 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        // Trailing uncovered indices.
        dl2.idx_buffer.extend_from_slice(&[0, 1, 2]);
        let issues2 = validate_draw_list(&dl2);
        assert!(issues2.iter().any(|i| i.kind == DrawIssueKind::UncoveredIndices));

        // Overlapping command ranges.
        let mut dl3 = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl3.cmd_buffer.push(DrawCmd {
            clip_rect: dl3.cmd_buffer[0].clip_rect,
            texture_id: 42,
            vtx_offset: 0,
            idx_offset: 0,
            elem_count: 3,
        });
        let issues3 = validate_draw_list(&dl3);
        assert!(issues3.iter().any(|i| i.kind == DrawIssueKind::OverlappingCmdRanges));
    }

    #[test]
    fn catches_vtx_offset_flag_mismatch_and_strict_checks() {
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], 0x00FF_FFFF);
        dl.flags = DrawListFlags::NONE;
        dl.vtx_buffer.push(Vertex {
            pos: [100.0, 100.0],
            uv: [0.0, 0.0],
            col: IM_COL32_WHITE,
        });
        dl.vtx_buffer.push(Vertex {
            pos: [110.0, 100.0],
            uv: [0.0, 0.0],
            col: IM_COL32_WHITE,
        });
        dl.vtx_buffer.push(Vertex {
            pos: [100.0, 110.0],
            uv: [0.0, 0.0],
            col: IM_COL32_WHITE,
        });
        dl.cmd_buffer[0].vtx_offset = 1;
        dl.cmd_buffer[0].elem_count = 3;

        let issues = validate_draw_list_with_options(&dl, &ValidationOptions::strict());
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::VtxOffsetFlagMismatch));
        assert!(issues.iter().any(|i| i.kind == DrawIssueKind::UnreferencedVertex));
        // Vertex 0 is unreferenced; vertices 1,2,3 have alpha 0 on 1 and 2, opaque on 3.
        dl.cmd_buffer[0].vtx_offset = 0;
        let issues2 = validate_draw_list_with_options(&dl, &ValidationOptions::strict());
        assert!(issues2.iter().any(|i| i.kind == DrawIssueKind::ZeroAlphaTriangle));
    }

    #[test]
    fn validation_respects_max_issues_cap() {
        let mut dl = make_cw_triangle_list([0.0, 0.0], [10.0, 0.0], [0.0, 10.0], IM_COL32_WHITE);
        dl.vtx_buffer[0].pos = [f32::NAN, 0.0];
        dl.vtx_buffer[1].pos = [f32::NAN, 0.0];
        dl.vtx_buffer[2].pos = [f32::NAN, 0.0];
        let mut opts = ValidationOptions::default();
        opts.max_issues = 2;
        assert_eq!(validate_draw_list_with_options(&dl, &opts).len(), 2);
    }

    #[test]
    fn find_degenerate_triangles_detects_all_reasons() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        // v0..v2: collinear
        // v3..v5: near-zero area (area = 0.005)
        // v6..v8: non-finite vertex
        // v9..v11: normal CW triangle
        dl.vtx_buffer.extend_from_slice(&[
            Vertex { pos: [0.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [5.0, 5.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [10.0, 10.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [10.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 0.001], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [f32::NAN, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 10.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [20.0, 0.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
            Vertex { pos: [0.0, 20.0], uv: [0.0, 0.0], col: IM_COL32_WHITE },
        ]);
        dl.idx_buffer.extend_from_slice(&[
            0, 0, 1,   // DuplicateIndex
            0, 1, 2,   // Collinear
            3, 4, 5,   // NearZeroArea (0.005 <= 0.01)
            6, 7, 8,   // NonFiniteVertex
            9, 10, 11, // Valid
        ]);
        dl.cmd_buffer[0].elem_count = 15;

        let degen = find_degenerate_triangles(&dl, 0.01);
        assert_eq!(degen.len(), 4);
        assert_eq!(degen[0].reason, DegenerateReason::DuplicateIndex);
        assert_eq!(degen[1].reason, DegenerateReason::Collinear);
        assert_eq!(degen[2].reason, DegenerateReason::NearZeroArea);
        assert_eq!(degen[3].reason, DegenerateReason::NonFiniteVertex);

        // DrawData entry point returns identical findings (compare NaN bit patterns explicitly).
        let degen_data = find_degenerate_triangles_in_data(&dl.to_draw_data([100.0, 100.0]), 0.01);
        assert_eq!(degen.len(), degen_data.len());
        for (a, b) in degen.iter().zip(degen_data.iter()) {
            assert_eq!(a.cmd_index, b.cmd_index);
            assert_eq!(a.triangle_index, b.triangle_index);
            assert_eq!(a.idx_offset, b.idx_offset);
            assert_eq!(a.raw_indices, b.raw_indices);
            assert_eq!(a.resolved_indices, b.resolved_indices);
            assert_eq!(a.area.to_bits(), b.area.to_bits());
            assert_eq!(
                a.signed_double_area.to_bits(),
                b.signed_double_area.to_bits()
            );
            assert_eq!(a.reason, b.reason);
        }
    }

    #[test]
    fn compute_draw_list_stats_reports_geometry_memory_and_textures() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        dl.push_texture_id(7);
        dl.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(10.0, 20.0), IM_COL32_WHITE);
        dl.push_texture_id(9);
        dl.add_rect_filled(Vec2::new(20.0, 0.0), Vec2::new(30.0, 10.0), IM_COL32_WHITE);
        dl.pop_texture_id();
        dl.pop_texture_id();

        let stats = compute_draw_list_stats(&dl);
        assert_eq!(stats.non_empty_cmd_count, 2);
        assert_eq!(stats.triangle_count, 4);
        assert_eq!(stats.cw_triangle_count, 4);
        assert_eq!(stats.ccw_triangle_count, 0);
        assert_eq!(stats.degenerate_triangle_count, 0);
        assert_eq!(stats.unique_texture_count, 2);
        assert_eq!(stats.texture_switches, 1);
        assert!((stats.total_triangle_area - 300.0).abs() < 1e-3);
        assert_eq!(stats.bounds, Some(Rect::from_coords(0.0, 0.0, 30.0, 20.0)));
        assert!(stats.estimated_total_bytes > 0);
        assert_eq!(stats.per_texture[0].texture_id, 7);
        assert_eq!(stats.per_texture[0].triangle_count, 2);
    }

    #[test]
    fn analyze_batching_detects_mergeable_runs_and_texture_thrashing() {
        let mut dl = DrawList::new();
        dl.cmd_buffer = vec![
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 0,
                elem_count: 6,
            },
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 6,
                elem_count: 0, // empty
            },
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 6,
                elem_count: 6, // mergeable with cmd 0
            },
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 2,
                vtx_offset: 0,
                idx_offset: 12,
                elem_count: 3,
            },
            DrawCmd {
                clip_rect: [0.0, 0.0, 100.0, 100.0],
                texture_id: 1,
                vtx_offset: 0,
                idx_offset: 15,
                elem_count: 3,
            },
        ];

        let report = analyze_batching(&dl);
        assert_eq!(report.total_cmds, 5);
        assert_eq!(report.non_empty_cmds, 4);
        assert_eq!(report.empty_cmds, 1);
        assert_eq!(report.total_triangles, 6);
        assert_eq!(report.mergeable_adjacent_pairs, 1);
        assert_eq!(report.optimal_merged_cmds, 3);
        assert_eq!(report.theoretical_min_cmds_by_texture, 2);
        assert_eq!(report.theoretical_min_cmds_by_state, 2);
        assert_eq!(report.texture_switches, 2);
        assert_eq!(report.primary_break_reason, Some(StateBreakReason::Texture));
        assert_eq!(report.tiny_cmd_count, 4);
        assert!(!report.recommendations.is_empty());
        assert!((report.redundant_cmd_ratio - 0.25).abs() < 1e-5);
        assert!((report.state_reuse_efficiency - 0.5).abs() < 1e-5);
    }

    #[test]
    fn compute_overdraw_grid_counts_overlap_clipping_and_alpha() {
        let mut dl = DrawList::new();
        dl.reset_for_new_frame();
        // Full 10x10 rect covering entire viewport.
        dl.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        // Second 5x5 rect in top-left quadrant -> overdraw 2 there.
        dl.push_clip_rect(Vec2::new(0.0, 0.0), Vec2::new(5.0, 5.0), true);
        dl.add_rect_filled(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0), IM_COL32_WHITE);
        dl.pop_clip_rect();
        // Manually append a fully transparent quad in bottom-right.
        let base_vtx = dl.vtx_buffer.len() as u32;
        dl.vtx_buffer.extend_from_slice(&[
            Vertex { pos: [5.0, 5.0], uv: [0.0, 0.0], col: 0x00FF_FFFF },
            Vertex { pos: [10.0, 5.0], uv: [0.0, 0.0], col: 0x00FF_FFFF },
            Vertex { pos: [10.0, 10.0], uv: [0.0, 0.0], col: 0x00FF_FFFF },
        ]);
        dl.idx_buffer.extend_from_slice(&[base_vtx, base_vtx + 1, base_vtx + 2]);
        if let Some(last) = dl.cmd_buffer.last_mut() {
            last.elem_count += 3;
        }

        let vp = Rect::from_coords(0.0, 0.0, 10.0, 10.0);
        let grid = compute_overdraw_grid(&dl, vp, 4, 4);
        assert_eq!(grid.get(0, 0), 2);
        assert_eq!(grid.get(3, 0), 1);
        assert_eq!(grid.get(3, 3), 2);
        assert_eq!(grid.max_overdraw, 2);
        assert_eq!(grid.covered_cells, 16);
        assert_eq!(grid.get(10, 10), 0);

        let hotspots = grid.hotspot_cells(2);
        assert!(!hotspots.is_empty());
        let ascii = grid.to_ascii_heatmap();
        assert_eq!(ascii.lines().count(), 4);
        assert!(ascii.contains('2'));

        // Ignoring zero-alpha triangles removes bottom-right contribution.
        let grid_opaque = compute_overdraw_grid_ex(&dl, vp, 4, 4, true);
        assert_eq!(grid_opaque.get(3, 3), 1);
        assert_eq!(grid_opaque.skipped_triangles, 1);

        // Degenerate viewport returns empty grid safely.
        let empty = compute_overdraw_grid(&dl, Rect::ZERO, 4, 4);
        assert!(empty.cells.is_empty());
        assert_eq!(empty.max_overdraw, 0);
    }

    #[test]
    fn dump_summary_contains_all_diagnostic_sections() {
        let dl = make_rect_list(0.0, 0.0, 40.0, 20.0);
        let summary = dump_draw_list_summary(&dl);
        assert!(summary.contains("=== DrawList Summary ==="));
        assert!(summary.contains("Commands:"));
        assert!(summary.contains("Memory:"));
        assert!(summary.contains("Geometry:"));
        assert!(summary.contains("Batching:"));
        assert!(summary.contains("Validation: 0 issue(s)"));

        let dd_summary = dump_draw_data_summary(&dl.to_draw_data([640.0, 480.0]));
        assert!(dd_summary.contains("=== DrawData Summary ==="));
        assert!(dd_summary.contains("Display: valid=true"));
    }

    #[test]
    fn compare_draw_lists_handles_exact_epsilon_and_diffs() {
        let a = make_rect_list(0.0, 0.0, 10.0, 10.0);
        let b = make_rect_list(0.0, 0.0, 10.0, 10.0);
        let diff_eq = compare_draw_lists(&a, &b);
        assert!(diff_eq.is_empty_diff());
        assert_eq!(diff_eq.vertex_delta, 0);
        assert_eq!(diff_eq.index_delta, 0);
        assert!(diff_eq.format_report().contains("equal=true"));

        let mut c = make_rect_list(0.0, 0.0, 10.0, 10.0);
        c.vtx_buffer[0].pos[0] += 0.001;
        let strict_diff = compare_draw_lists(&a, &c);
        assert!(!strict_diff.exact_equal);
        assert_eq!(strict_diff.first_vertex_diff, Some(0));
        assert!((strict_diff.max_pos_diff - 0.001).abs() < 1e-6);

        let tol_diff = compare_draw_lists_with_epsilon(&a, &c, 0.01);
        assert!(tol_diff.exact_equal);

        // Structural difference (extra rect).
        let mut d = make_rect_list(0.0, 0.0, 10.0, 10.0);
        d.add_rect_filled(Vec2::new(20.0, 20.0), Vec2::new(30.0, 30.0), 0xFF00_FF00);
        let struct_diff = compare_draw_lists(&a, &d);
        assert!(!struct_diff.exact_equal);
        assert_eq!(struct_diff.vertex_delta, 4);
        assert_eq!(struct_diff.index_delta, 6);
        assert_eq!(struct_diff.triangle_delta, 2);
        assert_eq!(struct_diff.first_cmd_diff, Some(0));
        assert_eq!(struct_diff.first_index_diff, Some(6));
        assert_eq!(struct_diff.first_vertex_diff, Some(4));

        // DrawData comparison wrapper.
        let dd_diff = compare_draw_data(&a.to_draw_data([100.0, 100.0]), &d.to_draw_data([100.0, 100.0]));
        assert_eq!(dd_diff.triangle_delta, 2);
    }
}

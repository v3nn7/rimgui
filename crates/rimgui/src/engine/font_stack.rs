// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation multi-font switching layered on top of [`Context::fonts`].
//!
//! Slot `0` ([`FontSlotId::DEFAULT`]) represents the context's default font
//! atlas. Switching fonts swaps [`Context::fonts`] in place via
//! [`core::mem::swap`], so every existing widget automatically measures and
//! renders with the active font without per-frame heap allocations.

use crate::context::Context;
use crate::draw::FontAtlas;

const DEFAULT_STACK_CAPACITY: usize = 16;

/// Stable handle identifying a font slot inside a [`MultiFontRegistry`].
///
/// Slot `0` ([`FontSlotId::DEFAULT`]) always refers to the context's default font.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FontSlotId(pub usize);

impl FontSlotId {
    /// The reserved slot mirroring [`Context::fonts`]'s original default font.
    pub const DEFAULT: Self = Self(0);
}

/// Metadata describing a registered font slot.
#[derive(Clone, Debug, PartialEq)]
pub struct FontDescriptor {
    pub name: String,
    pub px_size: f32,
    pub slot: FontSlotId,
}

/// Registry owning secondary [`FontAtlas`] instances and an active font stack.
///
/// # Swap Invariant
/// At all times outside a push/pop call:
/// - `ctx.fonts` holds the live atlas for `self.active_slot`.
/// - For every `i != self.active_slot.0`, `self.atlases[i]` holds the live
///   atlas for slot `i` (including slot `0` whenever another slot is active).
/// - `self.atlases[self.active_slot.0]` holds a displaced placeholder atlas and
///   is never exposed to callers.
///
/// Because [`Self::push_font`] and [`Self::pop_font`] only perform two
/// [`core::mem::swap`] calls when changing slots—and perform no swap at all
/// when pushing or popping the already-active slot—nested pushes of the same
/// slot are safe and never leak a placeholder atlas into `ctx.fonts`.
#[derive(Clone, Debug)]
pub struct MultiFontRegistry {
    atlases: Vec<FontAtlas>,
    descriptors: Vec<FontDescriptor>,
    stack: Vec<FontSlotId>,
    active_slot: FontSlotId,
}

impl Default for MultiFontRegistry {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl MultiFontRegistry {
    /// Creates a new registry with slot `0` reserved for the default context font.
    pub fn new() -> Self {
        let placeholder = FontAtlas::new();
        let default_px_size = placeholder.font_size;
        Self {
            atlases: vec![placeholder],
            descriptors: vec![FontDescriptor {
                name: String::from("default"),
                px_size: default_px_size,
                slot: FontSlotId::DEFAULT,
            }],
            stack: Vec::with_capacity(DEFAULT_STACK_CAPACITY),
            active_slot: FontSlotId::DEFAULT,
        }
    }

    /// Registers a new font atlas and returns its assigned [`FontSlotId`].
    ///
    /// The supplied `atlas` is stored as-is (preserving its glyph metrics and
    /// `tex_id` / white-pixel texture fields). `name` and `px_size` are stored
    /// in the corresponding [`FontDescriptor`].
    pub fn register_font(&mut self, name: &str, px_size: f32, atlas: FontAtlas) -> FontSlotId {
        let slot = FontSlotId(self.atlases.len());
        self.atlases.push(atlas);
        self.descriptors.push(FontDescriptor {
            name: String::from(name),
            px_size,
            slot,
        });
        slot
    }

    /// Activates `slot` on `ctx`, pushing the previously active slot onto the stack.
    ///
    /// Pushing the currently active slot is a safe no-op swap that still records
    /// a stack frame so the matching [`Self::pop_font`] restores correctly.
    /// Out-of-bounds slots leave the active font unchanged while keeping the
    /// push/pop stack balanced.
    pub fn push_font(&mut self, ctx: &mut Context, slot: FontSlotId) {
        let prev = self.active_slot;
        self.stack.push(prev);
        if slot.0 < self.atlases.len() {
            self.swap_to(ctx, slot);
        }
    }

    /// Restores the previously active font slot onto `ctx`.
    ///
    /// Calling `pop_font` on an empty stack is a safe no-op.
    pub fn pop_font(&mut self, ctx: &mut Context) {
        if let Some(prev) = self.stack.pop() {
            self.swap_to(ctx, prev);
        }
    }

    /// Returns the currently active [`FontSlotId`].
    #[inline]
    #[must_use]
    pub fn current_slot(&self) -> FontSlotId {
        self.active_slot
    }

    /// Returns the total number of registered font slots (including slot `0`).
    #[inline]
    #[must_use]
    pub fn font_count(&self) -> usize {
        self.atlases.len()
    }

    /// Looks up the first registered font slot matching `name`.
    #[must_use]
    pub fn find_by_name(&self, name: &str) -> Option<FontSlotId> {
        self.descriptors
            .iter()
            .find(|desc| desc.name == name)
            .map(|desc| desc.slot)
    }

    /// Returns the [`FontDescriptor`] for `slot`, if it exists.
    #[inline]
    #[must_use]
    pub fn descriptor(&self, slot: FontSlotId) -> Option<&FontDescriptor> {
        self.descriptors.get(slot.0)
    }

    /// Returns all registered font descriptors indexed by [`FontSlotId`].
    #[inline]
    #[must_use]
    pub fn descriptors(&self) -> &[FontDescriptor] {
        &self.descriptors
    }

    /// Returns the current nesting depth of [`Self::push_font`] calls.
    #[inline]
    #[must_use]
    pub fn stack_depth(&self) -> usize {
        self.stack.len()
    }

    /// Returns the live [`FontAtlas`] for `slot`, reading `ctx.fonts` when `slot`
    /// is currently active so the displaced placeholder is never observed.
    #[inline]
    #[must_use]
    pub fn atlas<'a>(&'a self, ctx: &'a Context, slot: FontSlotId) -> Option<&'a FontAtlas> {
        if slot.0 >= self.atlases.len() {
            return None;
        }
        if slot == self.active_slot {
            Some(&ctx.fonts)
        } else {
            Some(&self.atlases[slot.0])
        }
    }

    #[inline]
    fn swap_to(&mut self, ctx: &mut Context, next: FontSlotId) {
        let prev = self.active_slot;
        if prev == next {
            return;
        }
        core::mem::swap(&mut ctx.fonts, &mut self.atlases[prev.0]);
        core::mem::swap(&mut ctx.fonts, &mut self.atlases[next.0]);
        self.active_slot = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::FontGlyph;
    use crate::types::Vec2;
    use crate::widgets::text;

    const EPS: f32 = 1e-4;

    fn assert_near(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < EPS,
            "expected {expected}, got {actual}"
        );
    }

    fn make_atlas(tex_id: u64, font_size: f32, advance_x: f32) -> FontAtlas {
        let mut atlas = FontAtlas::new();
        atlas.tex_id = tex_id;
        atlas.tex_id_white_pixel = tex_id;
        atlas.font_size = font_size;
        atlas.ascent = font_size * 0.8;
        atlas.descent = -font_size * 0.2;
        atlas.fallback_advance_x = advance_x;
        atlas.glyphs.insert(
            'A',
            FontGlyph {
                codepoint: 'A',
                advance_x,
                x0: 0.0,
                y0: 0.0,
                x1: advance_x,
                y1: font_size,
                u0: 0.0,
                v0: 0.0,
                u1: 1.0,
                v1: 1.0,
            },
        );
        atlas
    }

    #[test]
    fn new_registry_has_default_slot() {
        let reg = MultiFontRegistry::default();
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.current_slot(), FontSlotId(0));
        assert_eq!(reg.font_count(), 1);
        assert_eq!(reg.stack_depth(), 0);
        assert_eq!(reg.find_by_name("default"), Some(FontSlotId::DEFAULT));
        assert_eq!(reg.find_by_name("missing"), None);

        let desc = reg.descriptor(FontSlotId::DEFAULT).expect("default descriptor");
        assert_eq!(desc.name, "default");
        assert_eq!(desc.slot, FontSlotId::DEFAULT);
        assert_near(desc.px_size, 13.0);
    }

    #[test]
    fn register_and_find_by_name() {
        let mut reg = MultiFontRegistry::new();
        let heading = reg.register_font("heading", 28.0, make_atlas(10, 28.0, 14.0));
        let mono = reg.register_font("mono", 16.0, make_atlas(20, 16.0, 9.0));
        let heading_dup = reg.register_font("heading", 32.0, make_atlas(30, 32.0, 16.0));

        assert_eq!(heading, FontSlotId(1));
        assert_eq!(mono, FontSlotId(2));
        assert_eq!(heading_dup, FontSlotId(3));
        assert_eq!(reg.font_count(), 4);
        assert_eq!(reg.descriptors().len(), 4);

        assert_eq!(reg.find_by_name("heading"), Some(heading));
        assert_eq!(reg.find_by_name("mono"), Some(mono));
        assert_eq!(reg.find_by_name("unknown"), None);

        let desc = reg.descriptor(mono).expect("mono descriptor");
        assert_eq!(desc.name, "mono");
        assert_near(desc.px_size, 16.0);
        assert_eq!(desc.slot, mono);
        assert!(reg.descriptor(FontSlotId(99)).is_none());
    }

    #[test]
    fn push_and_pop_swaps_context_fonts() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas(1, 13.0, 7.0);

        let mut reg = MultiFontRegistry::new();
        let heading = reg.register_font("heading", 26.0, make_atlas(2, 26.0, 15.0));

        assert_eq!(ctx.fonts.tex_id, 1);
        assert_near(ctx.calc_text_size("AA", false).x, 14.0);
        assert_near(ctx.calc_text_size("AA", false).y, 13.0);

        reg.push_font(&mut ctx, heading);
        assert_eq!(reg.current_slot(), heading);
        assert_eq!(reg.stack_depth(), 1);
        assert_eq!(ctx.fonts.tex_id, 2);
        assert_near(ctx.calc_text_size("AA", false).x, 30.0);
        assert_near(ctx.calc_text_size("AA", false).y, 26.0);
        assert_near(ctx.get_frame_height(), 26.0 + ctx.style.frame_padding.y * 2.0);
        assert_eq!(reg.atlas(&ctx, FontSlotId::DEFAULT).unwrap().tex_id, 1);
        assert_eq!(reg.atlas(&ctx, heading).unwrap().tex_id, 2);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.stack_depth(), 0);
        assert_eq!(ctx.fonts.tex_id, 1);
        assert_near(ctx.calc_text_size("AA", false).x, 14.0);
        assert_near(ctx.calc_text_size("AA", false).y, 13.0);
        assert_eq!(reg.atlas(&ctx, heading).unwrap().tex_id, 2);
    }

    #[test]
    fn nested_different_slots_restore_in_lifo_order() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas(100, 12.0, 6.0);

        let mut reg = MultiFontRegistry::new();
        let a = reg.register_font("a", 18.0, make_atlas(101, 18.0, 9.0));
        let b = reg.register_font("b", 24.0, make_atlas(102, 24.0, 12.0));

        reg.push_font(&mut ctx, a);
        assert_eq!(ctx.fonts.tex_id, 101);
        assert_eq!(reg.current_slot(), a);

        reg.push_font(&mut ctx, b);
        assert_eq!(ctx.fonts.tex_id, 102);
        assert_eq!(reg.current_slot(), b);
        assert_eq!(reg.atlas(&ctx, FontSlotId::DEFAULT).unwrap().tex_id, 100);
        assert_eq!(reg.atlas(&ctx, a).unwrap().tex_id, 101);
        assert_eq!(reg.atlas(&ctx, b).unwrap().tex_id, 102);

        // Temporarily push default font back on top of B.
        reg.push_font(&mut ctx, FontSlotId::DEFAULT);
        assert_eq!(ctx.fonts.tex_id, 100);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.stack_depth(), 3);

        reg.pop_font(&mut ctx);
        assert_eq!(ctx.fonts.tex_id, 102);
        assert_eq!(reg.current_slot(), b);

        reg.pop_font(&mut ctx);
        assert_eq!(ctx.fonts.tex_id, 101);
        assert_eq!(reg.current_slot(), a);

        reg.pop_font(&mut ctx);
        assert_eq!(ctx.fonts.tex_id, 100);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.stack_depth(), 0);
    }

    #[test]
    fn nested_same_slot_push_and_pop_are_safe() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas(1, 13.0, 7.0);

        let mut reg = MultiFontRegistry::new();
        let mono = reg.register_font("mono", 20.0, make_atlas(5, 20.0, 10.0));

        // Nested push of default slot while already on default.
        reg.push_font(&mut ctx, FontSlotId::DEFAULT);
        assert_eq!(ctx.fonts.tex_id, 1);
        assert_eq!(reg.stack_depth(), 1);
        reg.pop_font(&mut ctx);
        assert_eq!(ctx.fonts.tex_id, 1);
        assert_eq!(reg.stack_depth(), 0);

        // Triple nested push of the same non-default slot.
        reg.push_font(&mut ctx, mono);
        reg.push_font(&mut ctx, mono);
        reg.push_font(&mut ctx, mono);
        assert_eq!(reg.current_slot(), mono);
        assert_eq!(reg.stack_depth(), 3);
        assert_eq!(ctx.fonts.tex_id, 5);
        assert_near(ctx.fonts.font_size, 20.0);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), mono);
        assert_eq!(ctx.fonts.tex_id, 5);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), mono);
        assert_eq!(ctx.fonts.tex_id, 5);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.stack_depth(), 0);
        assert_eq!(ctx.fonts.tex_id, 1);
        assert_near(ctx.fonts.font_size, 13.0);
    }

    #[test]
    fn pop_on_empty_stack_is_noop() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas(7, 14.0, 8.0);
        let mut reg = MultiFontRegistry::new();

        reg.pop_font(&mut ctx);
        reg.pop_font(&mut ctx);

        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(reg.stack_depth(), 0);
        assert_eq!(ctx.fonts.tex_id, 7);
        assert_near(ctx.fonts.font_size, 14.0);
    }

    #[test]
    fn push_invalid_slot_is_safe_and_balanced() {
        let mut ctx = Context::new();
        ctx.fonts = make_atlas(1, 13.0, 7.0);

        let mut reg = MultiFontRegistry::new();
        let big = reg.register_font("big", 30.0, make_atlas(9, 30.0, 15.0));
        let invalid = FontSlotId(99);

        assert!(reg.atlas(&ctx, invalid).is_none());

        reg.push_font(&mut ctx, big);
        reg.push_font(&mut ctx, invalid);
        assert_eq!(reg.current_slot(), big);
        assert_eq!(ctx.fonts.tex_id, 9);
        assert_eq!(reg.stack_depth(), 2);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), big);
        assert_eq!(ctx.fonts.tex_id, 9);
        assert_eq!(reg.stack_depth(), 1);

        reg.pop_font(&mut ctx);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
        assert_eq!(ctx.fonts.tex_id, 1);
        assert_eq!(reg.stack_depth(), 0);
    }

    #[test]
    fn repeated_push_pop_reuses_stack_capacity() {
        let mut ctx = Context::new();
        let mut reg = MultiFontRegistry::new();
        let a = reg.register_font("a", 16.0, make_atlas(2, 16.0, 8.0));
        let b = reg.register_font("b", 22.0, make_atlas(3, 22.0, 11.0));
        let initial_cap = reg.stack.capacity();
        assert!(initial_cap >= DEFAULT_STACK_CAPACITY);

        for _ in 0..64 {
            reg.push_font(&mut ctx, a);
            reg.push_font(&mut ctx, b);
            reg.push_font(&mut ctx, b);
            reg.pop_font(&mut ctx);
            reg.pop_font(&mut ctx);
            reg.pop_font(&mut ctx);
        }

        assert_eq!(reg.stack.capacity(), initial_cap);
        assert_eq!(reg.stack_depth(), 0);
        assert_eq!(reg.current_slot(), FontSlotId::DEFAULT);
    }

    #[test]
    fn widget_text_renders_with_swapped_font() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        ctx.fonts = make_atlas(1, 13.0, 7.0);

        let mut reg = MultiFontRegistry::new();
        let heading = reg.register_font("heading", 28.0, make_atlas(2, 28.0, 14.0));

        ctx.new_frame();
        assert!(ctx.begin("FontTest"));

        text(&mut ctx, "AA");
        let default_h = ctx.last_item_data.rect.max.y - ctx.last_item_data.rect.min.y;
        assert_near(default_h, 13.0);

        reg.push_font(&mut ctx, heading);
        text(&mut ctx, "AA");
        let heading_h = ctx.last_item_data.rect.max.y - ctx.last_item_data.rect.min.y;
        assert_near(heading_h, 28.0);
        reg.pop_font(&mut ctx);

        text(&mut ctx, "AA");
        let restored_h = ctx.last_item_data.rect.max.y - ctx.last_item_data.rect.min.y;
        assert_near(restored_h, 13.0);

        ctx.end();
        ctx.end_frame();
        assert_eq!(ctx.fonts.tex_id, 1);
    }
}

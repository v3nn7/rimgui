// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Dear ImGui `InputScalar`, `InputScalarN`, `InputInt2/3/4`, `InputFloat2/3/4`,
//! and `InputDouble` widgets.
//!
//! All formatting, parsing, and active-edit buffering operate on fixed-capacity
//! stack buffers ([`ScalarBuf`]) and per-window [`Storage`] slots so hot loops
//! perform zero heap allocations after warmup, with zero `unsafe`, zero global
//! statics, and zero external dependencies.

use core::fmt::Write as _;

use crate::context::Context;
use crate::draw::FontAtlas;
use crate::internal::{ActiveIdSource, Storage};
use crate::types::{
    Col, DataType, DrawFlags, Id, InputTextFlags, ItemFlags, Key, MouseButton, MouseCursor, Rect,
    Vec2, find_rendered_text_end, hash_data,
};
use crate::widgets::{align_text_to_frame_padding, button_ex, text_unformatted};

/// Fixed byte capacity for numeric text editing and formatting buffers.
const EDIT_BUF_CAP: usize = 64;
/// Number of `u32` slots in `Window::state_storage` backing an active edit buffer.
const EDIT_BUF_WORDS: usize = EDIT_BUF_CAP / 4;

// ---------------------------------------------------------------------------
// Fixed-capacity stack buffer with Storage persistence (zero heap alloc)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ScalarBuf {
    buf: [u8; EDIT_BUF_CAP],
    len: usize,
}

impl Default for ScalarBuf {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ScalarBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0; EDIT_BUF_CAP],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> bool {
        if self.len < EDIT_BUF_CAP {
            self.buf[self.len] = b;
            self.len += 1;
            true
        } else {
            false
        }
    }

    fn insert_char(&mut self, pos: usize, ch: char) -> bool {
        let mut tmp = [0u8; 4];
        let bytes = ch.encode_utf8(&mut tmp).as_bytes();
        if self.len + bytes.len() > EDIT_BUF_CAP {
            return false;
        }
        let at = clamp_char_boundary(self.as_str(), pos);
        self.buf.copy_within(at..self.len, at + bytes.len());
        self.buf[at..at + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        true
    }

    fn drain(&mut self, start: usize, end: usize) {
        let lo = start.min(self.len);
        let hi = end.min(self.len);
        if lo >= hi {
            return;
        }
        self.buf.copy_within(hi..self.len, lo);
        self.len -= hi - lo;
    }

    fn load_from_storage(storage: &Storage, id: Id) -> Self {
        let len_key = hash_data(b"#IS_LEN", id.raw());
        let len = (storage.get_int(len_key, 0).max(0) as usize).min(EDIT_BUF_CAP);
        let mut out = Self::new();
        let words = len.div_ceil(4).min(EDIT_BUF_WORDS);
        for i in 0..words {
            let wkey = hash_data(&(i as u32).to_le_bytes(), hash_data(b"#IS_W", id.raw()).raw());
            let word = storage.get_int(wkey, 0) as u32;
            let bytes = word.to_le_bytes();
            let dst_start = i * 4;
            let count = (len - dst_start).min(4);
            out.buf[dst_start..dst_start + count].copy_from_slice(&bytes[..count]);
        }
        let mut valid_len = len;
        while valid_len > 0 && core::str::from_utf8(&out.buf[..valid_len]).is_err() {
            valid_len -= 1;
        }
        out.len = valid_len;
        out
    }

    fn store_to_storage(&self, storage: &mut Storage, id: Id) {
        let len_key = hash_data(b"#IS_LEN", id.raw());
        storage.set_int(len_key, self.len as i32);
        let words = self.len.div_ceil(4).min(EDIT_BUF_WORDS);
        let base = hash_data(b"#IS_W", id.raw()).raw();
        for i in 0..words {
            let mut bytes = [0u8; 4];
            let src_start = i * 4;
            let count = (self.len - src_start).min(4);
            bytes[..count].copy_from_slice(&self.buf[src_start..src_start + count]);
            let wkey = hash_data(&(i as u32).to_le_bytes(), base);
            storage.set_int(wkey, u32::from_le_bytes(bytes) as i32);
        }
    }
}

impl core::fmt::Write for ScalarBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let avail = EDIT_BUF_CAP - self.len;
        if bytes.len() <= avail {
            self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
            self.len += bytes.len();
            Ok(())
        } else {
            let mut take = avail;
            while take > 0 && !s.is_char_boundary(take) {
                take -= 1;
            }
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            Err(core::fmt::Error)
        }
    }
}

// ---------------------------------------------------------------------------
// Printf-subset formatter & parser helpers (zero heap allocation)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct PrintfSpec<'a> {
    prefix: &'a str,
    suffix: &'a str,
    left_align: bool,
    plus_sign: bool,
    space_sign: bool,
    alt_form: bool,
    zero_pad: bool,
    width: usize,
    precision: Option<usize>,
    conversion: char,
}

/// Parses the first conversion specifier in a printf-style format string,
/// returning prefix, suffix, flags, width, precision, and conversion char.
fn parse_printf_spec(fmt: &str) -> Option<PrintfSpec<'_>> {
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'%' {
                i += 2;
                continue;
            }
            let prefix = &fmt[..i];
            let mut j = i + 1;
            let mut left_align = false;
            let mut plus_sign = false;
            let mut space_sign = false;
            let mut alt_form = false;
            let mut zero_pad = false;
            while j < bytes.len() {
                match bytes[j] {
                    b'-' => left_align = true,
                    b'+' => plus_sign = true,
                    b' ' => space_sign = true,
                    b'#' => alt_form = true,
                    b'0' => zero_pad = true,
                    _ => break,
                }
                j += 1;
            }
            let mut width = 0usize;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add((bytes[j] - b'0') as usize);
                j += 1;
            }
            let precision = if j < bytes.len() && bytes[j] == b'.' {
                j += 1;
                let mut prec = 0usize;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    prec = prec
                        .saturating_mul(10)
                        .saturating_add((bytes[j] - b'0') as usize);
                    j += 1;
                }
                Some(prec)
            } else {
                None
            };
            // Skip optional length modifiers (h, hh, l, ll, z, t, j, L).
            while j < bytes.len()
                && matches!(bytes[j], b'h' | b'l' | b'z' | b't' | b'j' | b'L')
            {
                j += 1;
            }
            if j >= bytes.len() {
                return None;
            }
            let ch = fmt[j..].chars().next()?;
            let suffix = &fmt[j + ch.len_utf8()..];
            return Some(PrintfSpec {
                prefix,
                suffix,
                left_align,
                plus_sign,
                space_sign,
                alt_form,
                zero_pad,
                width: width.min(EDIT_BUF_CAP),
                precision: precision.map(|p| p.min(32)),
                conversion: ch,
            });
        }
        i += 1;
    }
    None
}

/// Returns `true` if `fmt` contains a `%x` or `%X` conversion specifier
/// (ignoring escaped `%%`).
fn format_uses_hex(fmt: &str) -> bool {
    parse_printf_spec(fmt).is_some_and(|s| matches!(s.conversion, 'x' | 'X'))
}

/// Writes literal format text collapsing `%%` into `%`.
fn write_unescaped_percent(out: &mut ScalarBuf, s: &str) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 1 < bytes.len() && bytes[i + 1] == b'%' {
            let _ = out.push_byte(b'%');
            i += 2;
        } else {
            let _ = out.push_byte(bytes[i]);
            i += 1;
        }
    }
}

/// Emits sign/prefix + body with printf width, left-align, and zero-padding rules.
fn write_padded_number(
    out: &mut ScalarBuf,
    sign_prefix: &str,
    body: &str,
    spec: &PrintfSpec<'_>,
    allow_zero_pad: bool,
) {
    let content_len = sign_prefix.len() + body.len();
    let pad = spec.width.saturating_sub(content_len);
    if !spec.left_align && pad > 0 {
        if allow_zero_pad && spec.zero_pad {
            let _ = out.write_str(sign_prefix);
            for _ in 0..pad {
                let _ = out.push_byte(b'0');
            }
            let _ = out.write_str(body);
            return;
        }
        for _ in 0..pad {
            let _ = out.push_byte(b' ');
        }
    }
    let _ = out.write_str(sign_prefix);
    let _ = out.write_str(body);
    if spec.left_align {
        for _ in 0..pad {
            let _ = out.push_byte(b' ');
        }
    }
}

fn format_i32(val: i32, fmt: &str, out: &mut ScalarBuf) {
    out.clear();
    let Some(spec) = parse_printf_spec(fmt) else {
        let _ = write!(out, "{val}");
        return;
    };
    write_unescaped_percent(out, spec.prefix);

    let mut body = ScalarBuf::new();
    let mut sign_prefix = "";
    let mut allow_zero_pad = spec.precision.is_none();

    match spec.conversion {
        'd' | 'i' => {
            if val < 0 {
                sign_prefix = "-";
            } else if spec.plus_sign {
                sign_prefix = "+";
            } else if spec.space_sign {
                sign_prefix = " ";
            }
            let mag = (val as i64).unsigned_abs();
            if spec.precision == Some(0) && mag == 0 {
                // C printf prints nothing for `%.0d` of 0.
            } else {
                let mut raw = ScalarBuf::new();
                let _ = write!(&mut raw, "{mag}");
                if let Some(prec) = spec.precision {
                    for _ in 0..prec.saturating_sub(raw.len()) {
                        let _ = body.push_byte(b'0');
                    }
                }
                let _ = body.write_str(raw.as_str());
            }
        }
        'u' => {
            let u = val as u32;
            if spec.precision != Some(0) || u != 0 {
                let mut raw = ScalarBuf::new();
                let _ = write!(&mut raw, "{u}");
                if let Some(prec) = spec.precision {
                    for _ in 0..prec.saturating_sub(raw.len()) {
                        let _ = body.push_byte(b'0');
                    }
                }
                let _ = body.write_str(raw.as_str());
            }
        }
        'x' | 'X' => {
            let u = val as u32;
            if spec.alt_form && u != 0 {
                sign_prefix = if spec.conversion == 'X' { "0X" } else { "0x" };
            }
            if spec.precision != Some(0) || u != 0 {
                let mut raw = ScalarBuf::new();
                if spec.conversion == 'X' {
                    let _ = write!(&mut raw, "{u:X}");
                } else {
                    let _ = write!(&mut raw, "{u:x}");
                }
                if let Some(prec) = spec.precision {
                    for _ in 0..prec.saturating_sub(raw.len()) {
                        let _ = body.push_byte(b'0');
                    }
                }
                let _ = body.write_str(raw.as_str());
            }
        }
        'o' => {
            let u = val as u32;
            if spec.precision != Some(0) || u != 0 || spec.alt_form {
                let mut raw = ScalarBuf::new();
                let _ = write!(&mut raw, "{u:o}");
                if spec.alt_form && !raw.as_str().starts_with('0') {
                    let _ = body.push_byte(b'0');
                }
                if let Some(prec) = spec.precision {
                    let cur = body.len() + raw.len();
                    for _ in 0..prec.saturating_sub(cur) {
                        let _ = body.push_byte(b'0');
                    }
                }
                let _ = body.write_str(raw.as_str());
            }
        }
        _ => {
            allow_zero_pad = false;
            let _ = write!(&mut body, "{val}");
        }
    }

    write_padded_number(out, sign_prefix, body.as_str(), &spec, allow_zero_pad);
    write_unescaped_percent(out, spec.suffix);
}

/// Formats Rust scientific output (`1.23e-4` / `1.23e5`) to match C printf
/// exponent style (`1.23e-04` / `1.23e+05`).
fn write_c_scientific(out: &mut ScalarBuf, abs_val: f64, prec: usize, upper: bool, trim_zeros: bool) {
    let mut raw = ScalarBuf::new();
    let _ = write!(&mut raw, "{:.*e}", prec, abs_val);
    let s = raw.as_str();
    let Some(e_pos) = s.find('e') else {
        let _ = out.write_str(s);
        return;
    };
    let mut mant = &s[..e_pos];
    if trim_zeros && mant.contains('.') {
        mant = mant.trim_end_matches('0').trim_end_matches('.');
    }
    let exp_str = &s[e_pos + 1..];
    let exp_val: i32 = exp_str.parse().unwrap_or(0);
    let e_ch = if upper { 'E' } else { 'e' };
    let exp_sign = if exp_val < 0 { '-' } else { '+' };
    let exp_abs = exp_val.unsigned_abs();
    let _ = write!(out, "{mant}{e_ch}{exp_sign}{exp_abs:02}");
}

fn format_f64(raw_val: f64, fmt: &str, out: &mut ScalarBuf) {
    out.clear();
    let val = if raw_val == 0.0 { 0.0 } else { raw_val };
    let Some(spec) = parse_printf_spec(fmt) else {
        let _ = write!(out, "{val:.6}");
        return;
    };
    write_unescaped_percent(out, spec.prefix);

    let mut sign_prefix = "";
    let mut body = ScalarBuf::new();
    if val.is_nan() {
        let _ = body.write_str(if matches!(spec.conversion, 'F' | 'E' | 'G') {
            "NAN"
        } else {
            "nan"
        });
        write_padded_number(out, "", body.as_str(), &spec, false);
        write_unescaped_percent(out, spec.suffix);
        return;
    }

    let is_neg = val.is_sign_negative();
    if is_neg {
        sign_prefix = "-";
    } else if spec.plus_sign {
        sign_prefix = "+";
    } else if spec.space_sign {
        sign_prefix = " ";
    }

    let abs_val = val.abs();
    if abs_val.is_infinite() {
        let _ = body.write_str(if matches!(spec.conversion, 'F' | 'E' | 'G') {
            "INF"
        } else {
            "inf"
        });
        write_padded_number(out, sign_prefix, body.as_str(), &spec, false);
        write_unescaped_percent(out, spec.suffix);
        return;
    }

    let prec = spec.precision.unwrap_or(6);
    match spec.conversion {
        'f' | 'F' => {
            let _ = write!(&mut body, "{:.*}", prec, abs_val);
            if spec.alt_form && !body.as_str().contains('.') {
                let _ = body.push_byte(b'.');
            }
        }
        'e' | 'E' => {
            let upper = spec.conversion == 'E';
            write_c_scientific(&mut body, abs_val, prec, upper, false);
        }
        'g' | 'G' => {
            let upper = spec.conversion == 'G';
            let sig = prec.max(1);
            let exp = if abs_val == 0.0 {
                0
            } else {
                abs_val.log10().floor() as i32
            };
            if exp < -4 || exp >= sig as i32 {
                write_c_scientific(&mut body, abs_val, sig - 1, upper, !spec.alt_form);
            } else {
                let frac_prec = (sig as i32 - 1 - exp).max(0) as usize;
                let _ = write!(&mut body, "{:.*}", frac_prec, abs_val);
                if !spec.alt_form && body.as_str().contains('.') {
                    let trimmed = body.as_str().trim_end_matches('0').trim_end_matches('.');
                    let trimmed_len = trimmed.len();
                    body.len = trimmed_len;
                }
            }
        }
        _ => {
            let _ = write!(&mut body, "{abs_val:.6}");
        }
    }

    write_padded_number(out, sign_prefix, body.as_str(), &spec, true);
    write_unescaped_percent(out, spec.suffix);
}

fn format_f32(val: f32, fmt: &str, out: &mut ScalarBuf) {
    let v = if val == 0.0 { 0.0 } else { val };
    format_f64(v as f64, fmt, out);
}

/// Strips matching literal prefix/suffix from a printf format string if present
/// so user input copied from a formatted widget (e.g. `"$12.50"` or `"45 deg"`)
/// parses cleanly.
fn strip_format_affixes<'a>(text: &'a str, fmt: &str) -> &'a str {
    let mut s = text.trim();
    if let Some(spec) = parse_printf_spec(fmt) {
        if !spec.prefix.is_empty()
            && !spec.prefix.contains('%')
            && let Some(rest) = s.strip_prefix(spec.prefix)
        {
            s = rest.trim_start();
        }
        if !spec.suffix.is_empty()
            && !spec.suffix.contains('%')
            && let Some(rest) = s.strip_suffix(spec.suffix)
        {
            s = rest.trim_end();
        }
    }
    s
}

/// Parses an `i32` from decimal or hexadecimal text matching Dear ImGui's
/// `DataTypeApplyFromText` semantics (clamping overflow to `[i32::MIN, i32::MAX]`).
fn parse_i32(text: &str, fmt: &str, is_hex: bool) -> Option<i32> {
    let s = strip_format_affixes(text, fmt);
    if s.is_empty() {
        return None;
    }
    if is_hex {
        let mut rest = s;
        let neg = if let Some(r) = rest.strip_prefix('-') {
            rest = r;
            true
        } else if let Some(r) = rest.strip_prefix('+') {
            rest = r;
            false
        } else {
            false
        };
        if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
            rest = r;
        }
        let digit_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_hexdigit())
            .count();
        if digit_len == 0 {
            return None;
        }
        let digits = &rest[..digit_len];
        if neg {
            let mag = u64::from_str_radix(digits, 16).unwrap_or(u64::MAX);
            let signed = -(mag.min(i32::MAX as u64 + 1) as i64);
            Some(signed.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
        } else {
            let val = u64::from_str_radix(digits, 16).unwrap_or(u32::MAX as u64);
            if val <= u32::MAX as u64 {
                // Match C `sscanf("%X")` into 32-bit storage so `FFFFFFFF` -> `-1`.
                Some(val as u32 as i32)
            } else {
                Some(i32::MAX)
            }
        }
    } else {
        let bytes = s.as_bytes();
        let mut idx = 0usize;
        if bytes[idx] == b'-' || bytes[idx] == b'+' {
            idx += 1;
        }
        let start_digits = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == start_digits {
            return None;
        }
        let token = &s[..idx];
        match token.parse::<i128>() {
            Ok(v) => Some(v.clamp(i32::MIN as i128, i32::MAX as i128) as i32),
            Err(_) => {
                if token.starts_with('-') {
                    Some(i32::MIN)
                } else {
                    Some(i32::MAX)
                }
            }
        }
    }
}

/// Extracts a leading finite floating-point token (matching C `strtod`).
fn extract_float_token(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
    }
    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return None;
    }
    let mant_end = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            return Some(&s[..j]);
        }
    }
    Some(&s[..mant_end])
}

fn parse_f64(text: &str, fmt: &str) -> Option<f64> {
    let s = strip_format_affixes(text, fmt);
    let token = extract_float_token(s)?;
    let val = token.parse::<f64>().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some(if val == 0.0 { 0.0 } else { val })
}

fn parse_f32(text: &str, fmt: &str) -> Option<f32> {
    let s = strip_format_affixes(text, fmt);
    let token = extract_float_token(s)?;
    let val = token.parse::<f32>().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some(if val == 0.0 { 0.0 } else { val })
}

// ---------------------------------------------------------------------------
// Scalar trait unifying i32, f32, and f64 with zero runtime overhead
// ---------------------------------------------------------------------------

trait InputScalarValue: Copy + PartialEq {
    const DATA_TYPE: DataType;
    fn default_format(is_hex: bool) -> &'static str;
    fn format_into(self, fmt: &str, out: &mut ScalarBuf);
    fn parse_from(text: &str, fmt: &str, is_hex: bool) -> Option<Self>;
    fn step_positive(self) -> bool;
    fn add_step(self, step: Self) -> Self;
    fn sub_step(self, step: Self) -> Self;
    fn save_backup(self, storage: &mut Storage, id: Id);
    fn load_backup(storage: &Storage, id: Id, fallback: Self) -> Self;
}

impl InputScalarValue for i32 {
    const DATA_TYPE: DataType = DataType::S32;

    #[inline]
    fn default_format(is_hex: bool) -> &'static str {
        if is_hex { "%X" } else { "%d" }
    }

    #[inline]
    fn format_into(self, fmt: &str, out: &mut ScalarBuf) {
        format_i32(self, fmt, out);
    }

    #[inline]
    fn parse_from(text: &str, fmt: &str, is_hex: bool) -> Option<Self> {
        parse_i32(text, fmt, is_hex)
    }

    #[inline]
    fn step_positive(self) -> bool {
        self > 0
    }

    #[inline]
    fn add_step(self, step: Self) -> Self {
        self.saturating_add(step)
    }

    #[inline]
    fn sub_step(self, step: Self) -> Self {
        self.saturating_sub(step)
    }

    #[inline]
    fn save_backup(self, storage: &mut Storage, id: Id) {
        storage.set_int(hash_data(b"#IS_BK0", id.raw()), self);
    }

    #[inline]
    fn load_backup(storage: &Storage, id: Id, fallback: Self) -> Self {
        storage.get_int(hash_data(b"#IS_BK0", id.raw()), fallback)
    }
}

impl InputScalarValue for f32 {
    const DATA_TYPE: DataType = DataType::F32;

    #[inline]
    fn default_format(_is_hex: bool) -> &'static str {
        "%.3f"
    }

    #[inline]
    fn format_into(self, fmt: &str, out: &mut ScalarBuf) {
        format_f32(self, fmt, out);
    }

    #[inline]
    fn parse_from(text: &str, fmt: &str, _is_hex: bool) -> Option<Self> {
        parse_f32(text, fmt)
    }

    #[inline]
    fn step_positive(self) -> bool {
        self > 0.0
    }

    #[inline]
    fn add_step(self, step: Self) -> Self {
        let next = self + step;
        if !next.is_finite() {
            self
        } else if next == 0.0 {
            0.0
        } else {
            next
        }
    }

    #[inline]
    fn sub_step(self, step: Self) -> Self {
        let next = self - step;
        if !next.is_finite() {
            self
        } else if next == 0.0 {
            0.0
        } else {
            next
        }
    }

    #[inline]
    fn save_backup(self, storage: &mut Storage, id: Id) {
        storage.set_int(hash_data(b"#IS_BK0", id.raw()), self.to_bits() as i32);
    }

    #[inline]
    fn load_backup(storage: &Storage, id: Id, fallback: Self) -> Self {
        let bits = storage.get_int(hash_data(b"#IS_BK0", id.raw()), fallback.to_bits() as i32);
        f32::from_bits(bits as u32)
    }
}

impl InputScalarValue for f64 {
    const DATA_TYPE: DataType = DataType::F64;

    #[inline]
    fn default_format(_is_hex: bool) -> &'static str {
        "%.6f"
    }

    #[inline]
    fn format_into(self, fmt: &str, out: &mut ScalarBuf) {
        format_f64(self, fmt, out);
    }

    #[inline]
    fn parse_from(text: &str, fmt: &str, _is_hex: bool) -> Option<Self> {
        parse_f64(text, fmt)
    }

    #[inline]
    fn step_positive(self) -> bool {
        self > 0.0
    }

    #[inline]
    fn add_step(self, step: Self) -> Self {
        let next = self + step;
        if !next.is_finite() {
            self
        } else if next == 0.0 {
            0.0
        } else {
            next
        }
    }

    #[inline]
    fn sub_step(self, step: Self) -> Self {
        let next = self - step;
        if !next.is_finite() {
            self
        } else if next == 0.0 {
            0.0
        } else {
            next
        }
    }

    #[inline]
    fn save_backup(self, storage: &mut Storage, id: Id) {
        let bits = self.to_bits();
        storage.set_int(hash_data(b"#IS_BK0", id.raw()), (bits & 0xFFFF_FFFF) as u32 as i32);
        storage.set_int(
            hash_data(b"#IS_BK1", id.raw()),
            ((bits >> 32) & 0xFFFF_FFFF) as u32 as i32,
        );
    }

    #[inline]
    fn load_backup(storage: &Storage, id: Id, fallback: Self) -> Self {
        let fb = fallback.to_bits();
        let lo = storage.get_int(
            hash_data(b"#IS_BK0", id.raw()),
            (fb & 0xFFFF_FFFF) as u32 as i32,
        ) as u32 as u64;
        let hi = storage.get_int(
            hash_data(b"#IS_BK1", id.raw()),
            ((fb >> 32) & 0xFFFF_FFFF) as u32 as i32,
        ) as u32 as u64;
        f64::from_bits(lo | (hi << 32))
    }
}

// ---------------------------------------------------------------------------
// Text editing helpers (UTF-8 safe, zero allocation)
// ---------------------------------------------------------------------------

fn clamp_char_boundary(s: &str, mut pos: usize) -> usize {
    if pos > s.len() {
        pos = s.len();
    }
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i == 0 {
        return 0;
    }
    i -= 1;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    if i >= s.len() {
        return s.len();
    }
    i += 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn selection_range(buf: &str, cursor: usize, anchor: usize) -> Option<(usize, usize)> {
    let a = clamp_char_boundary(buf, cursor);
    let b = clamp_char_boundary(buf, anchor);
    if a == b {
        None
    } else if a < b {
        Some((a, b))
    } else {
        Some((b, a))
    }
}

fn delete_selection(buf: &mut ScalarBuf, cursor: &mut usize, anchor: &mut usize) -> bool {
    if let Some((lo, hi)) = selection_range(buf.as_str(), *cursor, *anchor) {
        buf.drain(lo, hi);
        *cursor = lo;
        *anchor = lo;
        true
    } else {
        false
    }
}

fn hit_test_text_byte_index(atlas: &FontAtlas, text: &str, rel_x: f32) -> usize {
    if rel_x <= 0.0 || text.is_empty() {
        return 0;
    }
    let mut x = 0.0_f32;
    for (byte_idx, ch) in text.char_indices() {
        let adv = atlas
            .glyph(ch)
            .map_or(atlas.fallback_advance_x, |g| g.advance_x);
        if rel_x < x + adv * 0.5 {
            return byte_idx;
        }
        x += adv;
    }
    text.len()
}

fn filter_scalar_char(ch: char, data_type: DataType, flags: InputTextFlags) -> Option<char> {
    if ch.is_control() {
        return None;
    }
    if flags.contains(InputTextFlags::CHARS_NO_BLANK) && ch.is_whitespace() {
        return None;
    }
    if flags.contains(InputTextFlags::CHARS_HEXADECIMAL) {
        if !ch.is_ascii_hexdigit() {
            return None;
        }
    } else if flags.contains(InputTextFlags::CHARS_DECIMAL) {
        let allowed = match data_type {
            DataType::S32 | DataType::U32 | DataType::S64 | DataType::U64 => {
                ch.is_ascii_digit() || matches!(ch, '-' | '+')
            }
            DataType::F32 | DataType::F64 => {
                ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E')
            }
        };
        if !allowed {
            return None;
        }
    }
    if flags.contains(InputTextFlags::CHARS_UPPERCASE) {
        return Some(ch.to_ascii_uppercase());
    }
    Some(ch)
}

fn handle_scalar_clipboard(
    ctx: &mut Context,
    buf: &mut ScalarBuf,
    cursor: &mut usize,
    select_start: &mut usize,
    data_type: DataType,
    flags: InputTextFlags,
) -> bool {
    if !ctx.io.key_ctrl || ctx.io.key_alt {
        return false;
    }
    let is_password = flags.contains(InputTextFlags::PASSWORD);
    let is_readonly = flags.contains(InputTextFlags::READ_ONLY);

    if ctx.io.is_key_pressed(Key::C, false) && !is_password {
        if let Some((lo, hi)) = selection_range(buf.as_str(), *cursor, *select_start) {
            ctx.set_clipboard_text(&buf.as_str()[lo..hi]);
        } else {
            ctx.set_clipboard_text(buf.as_str());
        }
        return false;
    }
    if ctx.io.is_key_pressed(Key::X, false) && !is_password && !is_readonly {
        if let Some((lo, hi)) = selection_range(buf.as_str(), *cursor, *select_start) {
            ctx.set_clipboard_text(&buf.as_str()[lo..hi]);
            buf.drain(lo, hi);
            *cursor = lo;
            *select_start = lo;
            return true;
        }
        ctx.set_clipboard_text(buf.as_str());
        if !buf.is_empty() {
            buf.clear();
            *cursor = 0;
            *select_start = 0;
            return true;
        }
        return false;
    }
    if ctx.io.is_key_pressed(Key::V, false) && !is_readonly {
        let mut changed = delete_selection(buf, cursor, select_start);
        let clip = core::mem::take(&mut ctx.clipboard_text);
        for ch in clip.chars() {
            if matches!(ch, '\r' | '\n') {
                continue;
            }
            if let Some(filtered) = filter_scalar_char(ch, data_type, flags)
                && buf.insert_char(*cursor, filtered)
            {
                *cursor += filtered.len_utf8();
                *select_start = *cursor;
                changed = true;
            }
        }
        ctx.clipboard_text = clip;
        return changed;
    }
    false
}

/// Computes pixel-exact component width matching Dear ImGui's
/// `PushMultiItemsWidths` (last component absorbs rounding remainder).
#[inline]
fn multi_item_width(total_w: f32, spacing: f32, count: usize, index: usize) -> f32 {
    let avail = (total_w - spacing * (count.saturating_sub(1)) as f32).max(count as f32 * 18.0);
    let base = (avail / count as f32).floor();
    if index + 1 == count {
        (avail - base * (count - 1) as f32).max(1.0)
    } else {
        base.max(1.0)
    }
}

// ---------------------------------------------------------------------------
// Core InputScalar implementation
// ---------------------------------------------------------------------------

fn input_scalar_field<T: InputScalarValue>(
    ctx: &mut Context,
    label: &str,
    v: &mut T,
    fmt: &str,
    flags: InputTextFlags,
) -> bool {
    let win = ctx.current_window();
    if win.skip_items {
        return false;
    }
    let id = win.get_id_str(label);
    let w = ctx.calc_item_width();
    let visible = find_rendered_text_end(label);
    let label_size = ctx.fonts.calc_text_size(visible);
    let frame_padding = ctx.style.frame_padding;
    let inner_spacing = ctx.style.item_inner_spacing;
    let frame_h = ctx.get_frame_height();

    let pos = ctx.current_window().dc.cursor_pos;
    let frame_bb = Rect::from_pos_size(pos, Vec2::new(w, frame_h));
    let total_w = w + if label_size.x > 0.0 {
        inner_spacing.x + label_size.x
    } else {
        0.0
    };
    let total_bb = Rect::from_pos_size(pos, Vec2::new(total_w, frame_h));
    ctx.item_size(total_bb.size(), frame_padding.y);
    if !ctx.item_add(total_bb, id) {
        return false;
    }

    let is_hex = flags.contains(InputTextFlags::CHARS_HEXADECIMAL);
    let is_readonly = flags.contains(InputTextFlags::READ_ONLY);

    let hovered = ctx.item_hoverable(frame_bb, id, ItemFlags::NONE);
    if hovered {
        ctx.mouse_cursor = MouseCursor::TextInput;
    }

    let inner_min = frame_bb.min + frame_padding;
    let mut display_buf = ScalarBuf::new();
    let mut value_changed = false;
    let mut enter_pressed = false;
    let mut escaped = false;
    let mut deactivated_by_click = false;

    let mut active = ctx.active_id == id;

    // Mouse activation / caret placement / deactivation.
    if hovered && ctx.io.mouse_clicked[MouseButton::Left.index()] {
        if !active {
            v.format_into(fmt, &mut display_buf);
            ctx.set_active_id(id, ctx.current_window_idx);
            ctx.active_id_source = ActiveIdSource::Keyboard;
            ctx.input_text_id = id;
            let storage = &mut ctx.current_window_mut().state_storage;
            v.save_backup(storage, id);
            display_buf.store_to_storage(storage, id);
            active = true;
            if flags.contains(InputTextFlags::AUTO_SELECT_ALL)
                || ctx.io.mouse_double_clicked[MouseButton::Left.index()]
            {
                ctx.input_text_select_start = 0;
                ctx.input_text_cursor = display_buf.len();
            } else {
                let hit = hit_test_text_byte_index(
                    &ctx.fonts,
                    display_buf.as_str(),
                    ctx.io.mouse_pos.x - inner_min.x,
                );
                ctx.input_text_cursor = hit;
                if !ctx.io.key_shift {
                    ctx.input_text_select_start = hit;
                }
            }
        } else {
            let cur_buf = ScalarBuf::load_from_storage(&ctx.current_window().state_storage, id);
            if ctx.io.mouse_double_clicked[MouseButton::Left.index()] {
                ctx.input_text_select_start = 0;
                ctx.input_text_cursor = cur_buf.len();
            } else {
                let hit = hit_test_text_byte_index(
                    &ctx.fonts,
                    cur_buf.as_str(),
                    ctx.io.mouse_pos.x - inner_min.x,
                );
                ctx.input_text_cursor = hit;
                if !ctx.io.key_shift {
                    ctx.input_text_select_start = hit;
                }
            }
        }
    } else if active && ctx.io.mouse_clicked[MouseButton::Left.index()] && !hovered {
        deactivated_by_click = true;
    } else if active
        && ctx.io.mouse_down[MouseButton::Left.index()]
        && !ctx.io.mouse_double_clicked[MouseButton::Left.index()]
        && (ctx.io.mouse_delta.x != 0.0 || ctx.io.mouse_delta.y != 0.0)
    {
        let cur_buf = ScalarBuf::load_from_storage(&ctx.current_window().state_storage, id);
        ctx.input_text_cursor = hit_test_text_byte_index(
            &ctx.fonts,
            cur_buf.as_str(),
            ctx.io.mouse_pos.x - inner_min.x,
        );
    }

    // Keyboard Tab+Enter activation (matches widgets::try_keyboard_activate_input).
    let mut just_kbd_activated = false;
    if !active
        && !ctx.is_disabled()
        && !ctx.io.want_text_input
        && ctx.nav_cursor_visible
        && ctx.nav_id == id
        && ctx.current_window_idx == ctx.nav_window_idx
        && (ctx.io.is_key_pressed(Key::Enter, false)
            || ctx.io.is_key_pressed(Key::KeyPadEnter, false))
    {
        v.format_into(fmt, &mut display_buf);
        ctx.set_active_id(id, ctx.current_window_idx);
        ctx.active_id_source = ActiveIdSource::Keyboard;
        ctx.input_text_id = id;
        let storage = &mut ctx.current_window_mut().state_storage;
        v.save_backup(storage, id);
        display_buf.store_to_storage(storage, id);
        ctx.input_text_select_start = 0;
        ctx.input_text_cursor = display_buf.len();
        active = true;
        just_kbd_activated = true;
    }

    if active {
        ctx.keep_alive_id(id);
        ctx.io.want_text_input = true;
        ctx.io.want_capture_keyboard = true;

        let mut edit_buf = ScalarBuf::load_from_storage(&ctx.current_window().state_storage, id);
        let mut cursor = clamp_char_boundary(edit_buf.as_str(), ctx.input_text_cursor);
        let mut select_start = clamp_char_boundary(edit_buf.as_str(), ctx.input_text_select_start);
        let shift = ctx.io.key_shift;
        let mut buf_modified = false;

        if deactivated_by_click {
            if !is_readonly
                && let Some(parsed) = T::parse_from(edit_buf.as_str(), fmt, is_hex)
                && parsed != *v
            {
                *v = parsed;
                value_changed = true;
                ctx.mark_item_edited(id);
            }
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
            active = false;
            v.format_into(fmt, &mut display_buf);
        } else if ctx.io.is_key_pressed(Key::Escape, false) {
            let backup = T::load_backup(&ctx.current_window().state_storage, id, *v);
            if !is_readonly && backup != *v {
                *v = backup;
                value_changed = true;
            }
            ctx.clear_active_id();
            ctx.input_text_id = Id::INVALID;
            active = false;
            escaped = true;
            v.format_into(fmt, &mut display_buf);
        } else {
            if ctx.io.key_ctrl && !ctx.io.key_alt && ctx.io.is_key_pressed(Key::A, false) {
                select_start = 0;
                cursor = edit_buf.len();
            }
            if ctx.io.is_key_pressed(Key::LeftArrow, true) {
                if !shift
                    && let Some((lo, _)) = selection_range(edit_buf.as_str(), cursor, select_start)
                {
                    cursor = lo;
                } else {
                    cursor = prev_char_boundary(edit_buf.as_str(), cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::RightArrow, true) {
                if !shift
                    && let Some((_, hi)) = selection_range(edit_buf.as_str(), cursor, select_start)
                {
                    cursor = hi;
                } else {
                    cursor = next_char_boundary(edit_buf.as_str(), cursor);
                }
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::Home, false) {
                cursor = 0;
                if !shift {
                    select_start = cursor;
                }
            }
            if ctx.io.is_key_pressed(Key::End, false) {
                cursor = edit_buf.len();
                if !shift {
                    select_start = cursor;
                }
            }

            if handle_scalar_clipboard(
                ctx,
                &mut edit_buf,
                &mut cursor,
                &mut select_start,
                T::DATA_TYPE,
                flags,
            ) {
                buf_modified = true;
            }

            if !is_readonly {
                if ctx.io.is_key_pressed(Key::Backspace, true) {
                    if delete_selection(&mut edit_buf, &mut cursor, &mut select_start) {
                        buf_modified = true;
                    } else if cursor > 0 {
                        let prev = prev_char_boundary(edit_buf.as_str(), cursor);
                        edit_buf.drain(prev, cursor);
                        cursor = prev;
                        select_start = cursor;
                        buf_modified = true;
                    }
                }
                if ctx.io.is_key_pressed(Key::Delete, true) {
                    if delete_selection(&mut edit_buf, &mut cursor, &mut select_start) {
                        buf_modified = true;
                    } else if cursor < edit_buf.len() {
                        let next = next_char_boundary(edit_buf.as_str(), cursor);
                        edit_buf.drain(cursor, next);
                        buf_modified = true;
                    }
                }

                let chars = core::mem::take(&mut ctx.io.input_queue_characters);
                for ch in chars {
                    if let Some(filtered) = filter_scalar_char(ch, T::DATA_TYPE, flags) {
                        if delete_selection(&mut edit_buf, &mut cursor, &mut select_start) {
                            buf_modified = true;
                        }
                        if edit_buf.insert_char(cursor, filtered) {
                            cursor += filtered.len_utf8();
                            select_start = cursor;
                            buf_modified = true;
                        }
                    }
                }
            }

            let pressed_enter = !just_kbd_activated
                && (ctx.io.is_key_pressed(Key::Enter, false)
                    || ctx.io.is_key_pressed(Key::KeyPadEnter, false));

            if buf_modified
                && !flags.contains(InputTextFlags::ENTER_RETURNS_TRUE)
                && let Some(parsed) = T::parse_from(edit_buf.as_str(), fmt, is_hex)
                && parsed != *v
            {
                *v = parsed;
                value_changed = true;
                ctx.mark_item_edited(id);
            }

            if pressed_enter {
                if !is_readonly
                    && let Some(parsed) = T::parse_from(edit_buf.as_str(), fmt, is_hex)
                    && parsed != *v
                {
                    *v = parsed;
                    value_changed = true;
                    ctx.mark_item_edited(id);
                }
                enter_pressed = true;
                ctx.clear_active_id();
                ctx.input_text_id = Id::INVALID;
                active = false;
                v.format_into(fmt, &mut display_buf);
            } else {
                ctx.input_text_cursor = cursor;
                ctx.input_text_select_start = select_start;
                if buf_modified {
                    edit_buf.store_to_storage(&mut ctx.current_window_mut().state_storage, id);
                }
                display_buf = edit_buf;
            }
        }
    } else {
        v.format_into(fmt, &mut display_buf);
    }

    // Render frame background, selection highlight, text, caret, and label.
    let bg_col = ctx.get_color_u32(if active {
        Col::FrameBgActive
    } else if hovered {
        Col::FrameBgHovered
    } else {
        Col::FrameBg
    });
    let text_col = ctx.get_color_u32(Col::Text);
    let cursor_col = ctx.get_color_u32(Col::InputTextCursor);
    let sel_bg_col = ctx.get_color_u32(Col::TextSelectedBg);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        frame_bb.min,
        frame_bb.max,
        bg_col,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );

    ctx.draw_lists[dl_idx].push_clip_rect(frame_bb.min, frame_bb.max, true);
    let text_str = display_buf.as_str();
    if flags.contains(InputTextFlags::PASSWORD) {
        let mut masked = ScalarBuf::new();
        for _ in text_str.chars() {
            if !masked.push_byte(b'*') {
                break;
            }
        }
        if active
            && let Some((lo, hi)) =
                selection_range(text_str, ctx.input_text_cursor, ctx.input_text_select_start)
        {
            let star_w = ctx.fonts.calc_text_size("*").x;
            let pre_chars = text_str[..lo].chars().count() as f32;
            let sel_chars = text_str[lo..hi].chars().count() as f32;
            ctx.draw_lists[dl_idx].add_rect_filled(
                Vec2::new(inner_min.x + pre_chars * star_w, inner_min.y),
                Vec2::new(
                    inner_min.x + (pre_chars + sel_chars) * star_w,
                    frame_bb.max.y - frame_padding.y,
                ),
                sel_bg_col,
            );
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, text_col, masked.as_str());
    } else {
        if active
            && let Some((lo, hi)) =
                selection_range(text_str, ctx.input_text_cursor, ctx.input_text_select_start)
        {
            let x0 = inner_min.x + ctx.fonts.calc_text_size(&text_str[..lo]).x;
            let x1 = inner_min.x + ctx.fonts.calc_text_size(&text_str[..hi]).x;
            ctx.draw_lists[dl_idx].add_rect_filled(
                Vec2::new(x0, inner_min.y),
                Vec2::new(x1, frame_bb.max.y - frame_padding.y),
                sel_bg_col,
            );
        }
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, inner_min, text_col, text_str);
    }
    if active && ((ctx.time * 2.0) as i64 % 2 == 0) {
        let cur = clamp_char_boundary(text_str, ctx.input_text_cursor);
        let cx = inner_min.x + ctx.fonts.calc_text_size(&text_str[..cur]).x;
        ctx.draw_lists[dl_idx].add_line(
            Vec2::new(cx, inner_min.y),
            Vec2::new(cx, frame_bb.max.y - frame_padding.y),
            cursor_col,
            1.0,
        );
    }
    ctx.draw_lists[dl_idx].pop_clip_rect();

    if !visible.is_empty() {
        let label_pos = Vec2::new(
            frame_bb.max.x + inner_spacing.x,
            frame_bb.min.y + frame_padding.y,
        );
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, label_pos, text_col, visible);
    }

    if flags.contains(InputTextFlags::ENTER_RETURNS_TRUE) {
        enter_pressed
    } else {
        value_changed && !escaped
    }
}

fn input_scalar_impl<T: InputScalarValue>(
    ctx: &mut Context,
    label: &str,
    v: &mut T,
    step: Option<T>,
    step_fast: Option<T>,
    format: Option<&str>,
    mut flags: InputTextFlags,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }

    // Match Dear ImGui InputScalar default flags.
    let fmt_str = match format {
        Some(f) if !f.is_empty() => f,
        _ => T::default_format(flags.contains(InputTextFlags::CHARS_HEXADECIMAL)),
    };
    if !flags.contains(InputTextFlags::CHARS_DECIMAL)
        && !flags.contains(InputTextFlags::CHARS_HEXADECIMAL)
    {
        if format_uses_hex(fmt_str) {
            flags.insert(InputTextFlags::CHARS_HEXADECIMAL);
        } else {
            flags.insert(InputTextFlags::CHARS_DECIMAL);
        }
    }
    flags.insert(InputTextFlags::AUTO_SELECT_ALL);

    let has_step = step.is_some_and(InputScalarValue::step_positive);
    if !has_step {
        return input_scalar_field(ctx, label, v, fmt_str, flags);
    }

    let step_val = step.expect("checked above");
    let eff_step = match step_fast {
        Some(sf) if sf.step_positive() && ctx.io.key_ctrl => sf,
        _ => step_val,
    };
    let is_readonly = flags.contains(InputTextFlags::READ_ONLY);

    let h = ctx.get_frame_height();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let total_w = ctx.calc_item_width();
    let buttons_w = (h + inner_sp) * 2.0;
    let field_w = (total_w - buttons_w).max(1.0);
    let mut changed = false;

    ctx.begin_group();
    ctx.push_id_str(label);

    ctx.set_next_item_width(field_w);
    if input_scalar_field(ctx, "##v", v, fmt_str, flags) {
        changed = true;
    }

    if is_readonly {
        ctx.begin_disabled(true);
    }
    ctx.same_line_ex(0.0, inner_sp);
    if button_ex(ctx, "-", Vec2::splat(h)) && !is_readonly {
        let next = v.sub_step(eff_step);
        if next != *v {
            *v = next;
            changed = true;
            ctx.mark_item_edited(ctx.last_item_data.id);
        }
    }
    ctx.same_line_ex(0.0, inner_sp);
    if button_ex(ctx, "+", Vec2::splat(h)) && !is_readonly {
        let next = v.add_step(eff_step);
        if next != *v {
            *v = next;
            changed = true;
            ctx.mark_item_edited(ctx.last_item_data.id);
        }
    }
    if is_readonly {
        ctx.end_disabled();
    }

    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }

    ctx.pop_id();
    ctx.end_group();
    changed
}

fn input_scalar_n_impl<T: InputScalarValue>(
    ctx: &mut Context,
    label: &str,
    v: &mut [T],
    format: Option<&str>,
    flags: InputTextFlags,
) -> bool {
    if ctx.current_window().skip_items || v.is_empty() {
        return false;
    }
    let count = v.len();
    let total_w = ctx.calc_item_width();
    let inner_sp = ctx.style.item_inner_spacing.x;
    let mut changed = false;

    ctx.begin_group();
    ctx.push_id_str(label);
    for (i, val) in v.iter_mut().enumerate() {
        if i > 0 {
            ctx.same_line_ex(0.0, inner_sp);
        }
        ctx.push_id_int(i as i32);
        let comp_w = multi_item_width(total_w, inner_sp, count, i);
        ctx.set_next_item_width(comp_w);
        if input_scalar_impl(ctx, "##v", val, None, None, format, flags) {
            changed = true;
        }
        ctx.pop_id();
    }
    let visible = find_rendered_text_end(label);
    if !visible.is_empty() {
        ctx.same_line_ex(0.0, inner_sp);
        align_text_to_frame_padding(ctx);
        text_unformatted(ctx, visible);
    }
    ctx.pop_id();
    ctx.end_group();
    changed
}

// ---------------------------------------------------------------------------
// Public API matching Dear ImGui 1:1 semantics & RimGui `_ex` pairs
// ---------------------------------------------------------------------------

/// Signed 32-bit integer input with default formatting (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_i32(ctx: &mut Context, label: &str, v: &mut i32) -> bool {
    input_scalar_i32_ex(ctx, label, v, None, None, None, InputTextFlags::NONE)
}

/// Signed 32-bit integer input with optional `-`/`+` steppers, fast step
/// (when `Ctrl` is held), printf-style format string, and flags
/// (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_i32_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut i32,
    step: Option<i32>,
    step_fast: Option<i32>,
    format: Option<&str>,
    flags: InputTextFlags,
) -> bool {
    input_scalar_impl(ctx, label, v, step, step_fast, format, flags)
}

/// 32-bit float input with default `"%.3f"` formatting (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_f32(ctx: &mut Context, label: &str, v: &mut f32) -> bool {
    input_scalar_f32_ex(ctx, label, v, None, None, None, InputTextFlags::NONE)
}

/// 32-bit float input with optional `-`/`+` steppers, fast step (when `Ctrl`
/// is held), printf-style format string, and flags (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_f32_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut f32,
    step: Option<f32>,
    step_fast: Option<f32>,
    format: Option<&str>,
    flags: InputTextFlags,
) -> bool {
    input_scalar_impl(ctx, label, v, step, step_fast, format, flags)
}

/// 64-bit float input with default `"%.6f"` formatting (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_f64(ctx: &mut Context, label: &str, v: &mut f64) -> bool {
    input_scalar_f64_ex(ctx, label, v, None, None, None, InputTextFlags::NONE)
}

/// 64-bit float input with optional `-`/`+` steppers, fast step (when `Ctrl`
/// is held), printf-style format string, and flags (`ImGui::InputScalar`).
#[inline]
pub fn input_scalar_f64_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut f64,
    step: Option<f64>,
    step_fast: Option<f64>,
    format: Option<&str>,
    flags: InputTextFlags,
) -> bool {
    input_scalar_impl(ctx, label, v, step, step_fast, format, flags)
}

/// Two-component integer input (`ImGui::InputInt2`).
#[inline]
pub fn input_int2(ctx: &mut Context, label: &str, v: &mut [i32; 2]) -> bool {
    input_int2_ex(ctx, label, v, InputTextFlags::NONE)
}

/// Two-component integer input with flags (`ImGui::InputInt2`).
#[inline]
pub fn input_int2_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [i32; 2],
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some("%d"), flags)
}

/// Three-component integer input (`ImGui::InputInt3`).
#[inline]
pub fn input_int3(ctx: &mut Context, label: &str, v: &mut [i32; 3]) -> bool {
    input_int3_ex(ctx, label, v, InputTextFlags::NONE)
}

/// Three-component integer input with flags (`ImGui::InputInt3`).
#[inline]
pub fn input_int3_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [i32; 3],
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some("%d"), flags)
}

/// Four-component integer input (`ImGui::InputInt4`).
#[inline]
pub fn input_int4(ctx: &mut Context, label: &str, v: &mut [i32; 4]) -> bool {
    input_int4_ex(ctx, label, v, InputTextFlags::NONE)
}

/// Four-component integer input with flags (`ImGui::InputInt4`).
#[inline]
pub fn input_int4_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [i32; 4],
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some("%d"), flags)
}

/// Two-component float input with default `"%.3f"` formatting (`ImGui::InputFloat2`).
#[inline]
pub fn input_float2(ctx: &mut Context, label: &str, v: &mut [f32; 2]) -> bool {
    input_float2_ex(ctx, label, v, "%.3f", InputTextFlags::NONE)
}

/// Two-component float input with custom format and flags (`ImGui::InputFloat2`).
#[inline]
pub fn input_float2_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 2],
    format: &str,
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some(format), flags)
}

/// Three-component float input with default `"%.3f"` formatting (`ImGui::InputFloat3`).
#[inline]
pub fn input_float3(ctx: &mut Context, label: &str, v: &mut [f32; 3]) -> bool {
    input_float3_ex(ctx, label, v, "%.3f", InputTextFlags::NONE)
}

/// Three-component float input with custom format and flags (`ImGui::InputFloat3`).
#[inline]
pub fn input_float3_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 3],
    format: &str,
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some(format), flags)
}

/// Four-component float input with default `"%.3f"` formatting (`ImGui::InputFloat4`).
#[inline]
pub fn input_float4(ctx: &mut Context, label: &str, v: &mut [f32; 4]) -> bool {
    input_float4_ex(ctx, label, v, "%.3f", InputTextFlags::NONE)
}

/// Four-component float input with custom format and flags (`ImGui::InputFloat4`).
#[inline]
pub fn input_float4_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut [f32; 4],
    format: &str,
    flags: InputTextFlags,
) -> bool {
    input_scalar_n_impl(ctx, label, v.as_mut_slice(), Some(format), flags)
}

/// Double-precision floating-point input with default `"%.6f"` formatting
/// (`ImGui::InputDouble`).
#[inline]
pub fn input_double(ctx: &mut Context, label: &str, v: &mut f64) -> bool {
    input_double_ex(ctx, label, v, 0.0, 0.0, "%.6f", InputTextFlags::NONE)
}

/// Double-precision floating-point input with optional steppers, fast step
/// (when `Ctrl` is held), printf-style format string, and flags
/// (`ImGui::InputDouble`).
#[inline]
pub fn input_double_ex(
    ctx: &mut Context,
    label: &str,
    v: &mut f64,
    step: f64,
    step_fast: f64,
    format: &str,
    flags: InputTextFlags,
) -> bool {
    let s = (step > 0.0).then_some(step);
    let sf = (step_fast > 0.0).then_some(step_fast);
    input_scalar_impl(ctx, label, v, s, sf, Some(format), flags)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Cond;

    fn setup_ctx() -> Context {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(640.0, 480.0);
        ctx
    }

    #[test]
    fn format_i32_printf_variants() {
        let mut buf = ScalarBuf::new();

        format_i32(42, "%d", &mut buf);
        assert_eq!(buf.as_str(), "42");
        format_i32(-7, "%d", &mut buf);
        assert_eq!(buf.as_str(), "-7");
        format_i32(7, "%04d", &mut buf);
        assert_eq!(buf.as_str(), "0007");
        format_i32(-7, "%04d", &mut buf);
        assert_eq!(buf.as_str(), "-007");
        format_i32(7, "%+d", &mut buf);
        assert_eq!(buf.as_str(), "+7");
        format_i32(7, "% d", &mut buf);
        assert_eq!(buf.as_str(), " 7");
        format_i32(7, "%5d", &mut buf);
        assert_eq!(buf.as_str(), "    7");
        format_i32(7, "%-5d", &mut buf);
        assert_eq!(buf.as_str(), "7    ");
        format_i32(255, "%X", &mut buf);
        assert_eq!(buf.as_str(), "FF");
        format_i32(255, "%x", &mut buf);
        assert_eq!(buf.as_str(), "ff");
        format_i32(0x1A, "0x%08X", &mut buf);
        assert_eq!(buf.as_str(), "0x0000001A");
        format_i32(0x1A, "%#x", &mut buf);
        assert_eq!(buf.as_str(), "0x1a");
        format_i32(0, "%#X", &mut buf);
        assert_eq!(buf.as_str(), "0");
        format_i32(8, "%o", &mut buf);
        assert_eq!(buf.as_str(), "10");
        format_i32(8, "%#o", &mut buf);
        assert_eq!(buf.as_str(), "010");
        format_i32(-1, "%u", &mut buf);
        assert_eq!(buf.as_str(), "4294967295");
        format_i32(50, "%d%%", &mut buf);
        assert_eq!(buf.as_str(), "50%");
        format_i32(0, "%.0d", &mut buf);
        assert_eq!(buf.as_str(), "");
    }

    #[test]
    fn format_f32_and_f64_printf_variants() {
        let mut buf = ScalarBuf::new();

        format_f32(3.5, "%.3f", &mut buf);
        assert_eq!(buf.as_str(), "3.500");
        format_f32(-0.0, "%.3f", &mut buf);
        assert_eq!(buf.as_str(), "0.000");
        format_f32(45.0, "%.2f deg", &mut buf);
        assert_eq!(buf.as_str(), "45.00 deg");
        format_f32(9.5, "$%.2f", &mut buf);
        assert_eq!(buf.as_str(), "$9.50");
        format_f32(3.6, "%.0f", &mut buf);
        assert_eq!(buf.as_str(), "4");
        format_f64(core::f64::consts::PI, "%.6f", &mut buf);
        assert_eq!(buf.as_str(), "3.141593");
        format_f64(1234.5, "%.2e", &mut buf);
        assert_eq!(buf.as_str(), "1.23e+03");
        format_f64(1234.5, "%.2E", &mut buf);
        assert_eq!(buf.as_str(), "1.23E+03");
        format_f64(1.5, "%g", &mut buf);
        assert_eq!(buf.as_str(), "1.5");
        format_f64(0.0, "%g", &mut buf);
        assert_eq!(buf.as_str(), "0");
        format_f64(1.0e-5, "%g", &mut buf);
        assert_eq!(buf.as_str(), "1e-05");
        format_f64(1.0e7, "%g", &mut buf);
        assert_eq!(buf.as_str(), "1e+07");
    }

    #[test]
    fn parse_i32_decimal_hex_clamping_and_edge_cases() {
        assert_eq!(parse_i32("-42", "%d", false), Some(-42));
        assert_eq!(parse_i32("+7", "%d", false), Some(7));
        assert_eq!(parse_i32(" 123 ", "%d", false), Some(123));
        assert_eq!(parse_i32("999999999999", "%d", false), Some(i32::MAX));
        assert_eq!(parse_i32("-999999999999", "%d", false), Some(i32::MIN));
        assert_eq!(parse_i32("FF", "%X", true), Some(255));
        assert_eq!(parse_i32("0x1A", "%X", true), Some(26));
        assert_eq!(parse_i32("FFFFFFFF", "%X", true), Some(-1));
        assert_eq!(parse_i32("-10", "%X", true), Some(-16));
        assert_eq!(parse_i32("45 px", "%d px", false), Some(45));
        assert_eq!(parse_i32("", "%d", false), None);
        assert_eq!(parse_i32("-", "%d", false), None);
        assert_eq!(parse_i32("+", "%d", false), None);
        assert_eq!(parse_i32("abc", "%d", false), None);
    }

    #[test]
    fn parse_f32_and_f64_edge_cases() {
        assert_eq!(parse_f32("3.25", "%.3f"), Some(3.25_f32));
        assert_eq!(parse_f32("-0.5", "%.3f"), Some(-0.5_f32));
        assert_eq!(parse_f32(".5", "%.3f"), Some(0.5_f32));
        assert_eq!(parse_f32("5.", "%.3f"), Some(5.0_f32));
        assert_eq!(parse_f32("1.5e-3", "%.6f"), Some(0.0015_f32));
        assert_eq!(parse_f32("-0.0", "%.3f").unwrap().to_bits(), 0.0_f32.to_bits());
        assert_eq!(parse_f64("$12.34", "$%.2f"), Some(12.34_f64));
        assert_eq!(parse_f64("45.5 deg", "%.1f deg"), Some(45.5_f64));
        assert_eq!(parse_f64("1.234567890123", "%.12f"), Some(1.234567890123_f64));
        assert_eq!(parse_f32("", "%.3f"), None);
        assert_eq!(parse_f32(".", "%.3f"), None);
        assert_eq!(parse_f32("-", "%.3f"), None);
        assert_eq!(parse_f32("e5", "%.3f"), None);
        assert_eq!(parse_f32("NaN", "%.3f"), None);
        assert_eq!(parse_f32("inf", "%.3f"), None);
    }

    #[test]
    fn format_uses_hex_detection() {
        assert!(format_uses_hex("%X"));
        assert!(format_uses_hex("0x%04x"));
        assert!(!format_uses_hex("%%X"));
        assert!(!format_uses_hex("%d"));
        assert!(!format_uses_hex("%.3f"));
    }

    #[test]
    fn scalar_buf_storage_roundtrip() {
        let mut storage = Storage::new();
        let id = Id(12345);
        let mut buf = ScalarBuf::new();
        let _ = write!(&mut buf, "-1234.5678e+02");
        buf.store_to_storage(&mut storage, id);

        let loaded = ScalarBuf::load_from_storage(&storage, id);
        assert_eq!(loaded.as_str(), "-1234.5678e+02");

        let mut short = ScalarBuf::new();
        let _ = write!(&mut short, "42");
        short.store_to_storage(&mut storage, id);
        assert_eq!(ScalarBuf::load_from_storage(&storage, id).as_str(), "42");
    }

    #[test]
    fn input_scalar_click_type_and_commit_i32_and_f32() {
        let mut ctx = setup_ctx();
        let mut iv = 10_i32;
        let mut fv = 1.5_f32;

        // Warmup frame to capture item rects.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 200.0), Cond::ALWAYS);
        ctx.begin("W");
        input_scalar_i32(&mut ctx, "IntVal", &mut iv);
        let int_bb = ctx.last_item_data.rect;
        input_scalar_f32(&mut ctx, "FloatVal", &mut fv);
        let float_bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        // Click integer box (AUTO_SELECT_ALL selects "10"), type '4','2' -> 42.
        let ic = int_bb.center();
        ctx.add_mouse_pos_event(ic.x, ic.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_input_character('4');
        ctx.add_input_character('2');
        ctx.new_frame();
        ctx.begin("W");
        let changed_i = input_scalar_i32(&mut ctx, "IntVal", &mut iv);
        input_scalar_f32(&mut ctx, "FloatVal", &mut fv);
        ctx.end();
        ctx.end_frame();
        assert!(changed_i);
        assert_eq!(iv, 42);

        // Press Enter to commit and deactivate, then click float box and type "3.25".
        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("W");
        input_scalar_i32(&mut ctx, "IntVal", &mut iv);
        input_scalar_f32(&mut ctx, "FloatVal", &mut fv);
        ctx.end();
        ctx.end_frame();
        assert!(!ctx.active_id.is_valid());

        ctx.add_key_event(Key::Enter, false);
        let fc = float_bb.center();
        ctx.add_mouse_pos_event(fc.x, fc.y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        for ch in "3.25".chars() {
            ctx.add_input_character(ch);
        }
        ctx.new_frame();
        ctx.begin("W");
        input_scalar_i32(&mut ctx, "IntVal", &mut iv);
        let changed_f = input_scalar_f32(&mut ctx, "FloatVal", &mut fv);
        ctx.end();
        ctx.end_frame();
        assert!(changed_f);
        assert!((fv - 3.25).abs() < 1e-6);
    }

    #[test]
    fn input_scalar_step_buttons_and_ctrl_fast_step() {
        let mut ctx = setup_ctx();
        let mut v = 10_i32;

        let run = |c: &mut Context, val: &mut i32| {
            c.new_frame();
            c.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
            c.set_next_window_size(Vec2::new(360.0, 120.0), Cond::ALWAYS);
            c.begin("StepWin");
            let changed = input_scalar_i32_ex(
                c,
                "Count",
                val,
                Some(1),
                Some(10),
                None,
                InputTextFlags::NONE,
            );
            c.end();
            c.end_frame();
            changed
        };

        // Warmup to get exact layout rect.
        run(&mut ctx, &mut v);
        let h = ctx.get_frame_height();
        let sp = ctx.style.item_inner_spacing.x;
        let win_w = 360.0;
        let item_w = (win_w * 0.65_f32).floor().max(1.0);
        let start_x = ctx.style.window_padding.x;
        let start_y = ctx.windows[0].title_bar_height + ctx.style.window_padding.y;
        let field_w = (item_w - (h + sp) * 2.0).max(1.0);
        let minus_x = start_x + field_w + sp + h * 0.5;
        let plus_x = start_x + field_w + sp + h + sp + h * 0.5;
        let btn_y = start_y + h * 0.5;

        // Click '+' -> 11.
        ctx.add_mouse_pos_event(plus_x, btn_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run(&mut ctx, &mut v);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let changed_plus = run(&mut ctx, &mut v);
        assert!(changed_plus);
        assert_eq!(v, 11);

        // Ctrl+Click '+' -> 21.
        ctx.add_key_event(Key::LeftCtrl, true);
        ctx.add_mouse_pos_event(plus_x, btn_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run(&mut ctx, &mut v);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let changed_fast = run(&mut ctx, &mut v);
        assert!(changed_fast);
        assert_eq!(v, 21);

        // Ctrl+Click '-' -> 11.
        ctx.add_mouse_pos_event(minus_x, btn_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run(&mut ctx, &mut v);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let changed_minus = run(&mut ctx, &mut v);
        assert!(changed_minus);
        assert_eq!(v, 11);

        // Saturating overflow guard at i32::MAX.
        ctx.add_key_event(Key::LeftCtrl, false);
        v = i32::MAX;
        ctx.add_mouse_pos_event(plus_x, btn_y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        run(&mut ctx, &mut v);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let changed_sat = run(&mut ctx, &mut v);
        assert!(!changed_sat);
        assert_eq!(v, i32::MAX);
    }

    #[test]
    fn input_scalar_escape_reverts_and_enter_returns_true() {
        let mut ctx = setup_ctx();
        let mut v = 7_i32;

        // Warmup.
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 120.0), Cond::ALWAYS);
        ctx.begin("EscWin");
        input_scalar_i32(&mut ctx, "V", &mut v);
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        // Click, type "99", then Escape -> reverts to 7.
        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_input_character('9');
        ctx.add_input_character('9');
        ctx.new_frame();
        ctx.begin("EscWin");
        input_scalar_i32(&mut ctx, "V", &mut v);
        ctx.end();
        ctx.end_frame();
        assert_eq!(v, 99);

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::Escape, true);
        ctx.new_frame();
        ctx.begin("EscWin");
        input_scalar_i32(&mut ctx, "V", &mut v);
        ctx.end();
        ctx.end_frame();
        assert_eq!(v, 7);
        assert!(!ctx.active_id.is_valid());

        // ENTER_RETURNS_TRUE: typing returns false until Enter is pressed.
        ctx.add_key_event(Key::Escape, false);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_input_character('5');
        ctx.add_input_character('5');
        ctx.new_frame();
        ctx.begin("EscWin");
        let ch_typing = input_scalar_i32_ex(
            &mut ctx,
            "V",
            &mut v,
            None,
            None,
            None,
            InputTextFlags::ENTER_RETURNS_TRUE,
        );
        ctx.end();
        ctx.end_frame();
        assert!(!ch_typing);
        assert_eq!(v, 7);

        ctx.add_mouse_button_event(MouseButton::Left, false);
        ctx.add_key_event(Key::Enter, true);
        ctx.new_frame();
        ctx.begin("EscWin");
        let ch_enter = input_scalar_i32_ex(
            &mut ctx,
            "V",
            &mut v,
            None,
            None,
            None,
            InputTextFlags::ENTER_RETURNS_TRUE,
        );
        ctx.end();
        ctx.end_frame();
        assert!(ch_enter);
        assert_eq!(v, 55);
    }

    #[test]
    fn input_scalar_read_only_blocks_edits() {
        let mut ctx = setup_ctx();
        let mut v = 123_i32;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(360.0, 120.0), Cond::ALWAYS);
        ctx.begin("RO");
        input_scalar_i32_ex(
            &mut ctx,
            "Val",
            &mut v,
            None,
            None,
            None,
            InputTextFlags::READ_ONLY,
        );
        let bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        ctx.add_mouse_pos_event(bb.center().x, bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        ctx.add_input_character('9');
        ctx.new_frame();
        ctx.begin("RO");
        let changed = input_scalar_i32_ex(
            &mut ctx,
            "Val",
            &mut v,
            None,
            None,
            None,
            InputTextFlags::READ_ONLY,
        );
        ctx.end();
        ctx.end_frame();
        assert!(!changed);
        assert_eq!(v, 123);
    }

    #[test]
    fn input_int_and_float_vectors_and_double_precision() {
        let mut ctx = setup_ctx();
        let mut i2 = [1, 2];
        let mut i3 = [1, 2, 3];
        let mut i4 = [1, 2, 3, 4];
        let mut f2 = [0.5_f32, 1.5];
        let mut f3 = [0.5_f32, 1.5, 2.5];
        let mut f4 = [0.5_f32, 1.5, 2.5, 3.5];
        let mut d = 1.000_000_123_456_f64;

        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::ZERO, Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(480.0, 320.0), Cond::ALWAYS);
        ctx.begin("VecWin");
        assert!(!input_int2(&mut ctx, "I2", &mut i2));
        assert!(!input_int3(&mut ctx, "I3", &mut i3));
        assert!(!input_int4(&mut ctx, "I4", &mut i4));
        assert!(!input_float2(&mut ctx, "F2", &mut f2));
        assert!(!input_float3(&mut ctx, "F3", &mut f3));
        assert!(!input_float4(&mut ctx, "F4", &mut f4));
        assert!(!input_double_ex(
            &mut ctx,
            "D",
            &mut d,
            0.0,
            0.0,
            "%.12f",
            InputTextFlags::NONE,
        ));
        let d_bb = ctx.last_item_data.rect;
        ctx.end();
        ctx.end_frame();

        // Double preserves precision beyond f32 mantissa (~7 digits).
        ctx.add_mouse_pos_event(d_bb.center().x, d_bb.center().y);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        for ch in "2.123456789012".chars() {
            ctx.add_input_character(ch);
        }
        ctx.new_frame();
        ctx.begin("VecWin");
        input_int2(&mut ctx, "I2", &mut i2);
        input_int3(&mut ctx, "I3", &mut i3);
        input_int4(&mut ctx, "I4", &mut i4);
        input_float2(&mut ctx, "F2", &mut f2);
        input_float3(&mut ctx, "F3", &mut f3);
        input_float4(&mut ctx, "F4", &mut f4);
        let d_changed = input_double_ex(
            &mut ctx,
            "D",
            &mut d,
            0.0,
            0.0,
            "%.12f",
            InputTextFlags::NONE,
        );
        ctx.end();
        ctx.end_frame();
        assert!(d_changed);
        assert!((d - 2.123_456_789_012_f64).abs() < 1e-12);
    }
}

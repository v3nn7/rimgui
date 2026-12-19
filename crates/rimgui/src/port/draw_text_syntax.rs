// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Zero-allocation, UTF-8-safe syntax highlighter tokenizer inspired by
//! `ImGuiColorTextEdit`.
//!
//! Supported languages ([`SyntaxLanguage`]):
//! - [`SyntaxLanguage::Rust`] — keywords, primitive/std types, macros,
//!   lifetimes, attributes (`#[...]`, `#![...]`), doc comments (`///`, `//!`,
//!   `/**`, `/*!`), arbitrarily nested block comments (`/* /* */ */`), and
//!   cross-line raw/byte/C strings (`r#"..."#`, `br#"..."#`, `cr#"..."#`).
//! - [`SyntaxLanguage::Wgsl`] — WGSL 1.0 keywords, vector/matrix/texture/sampler
//!   types, built-in functions, `@attribute` annotations, nested block comments,
//!   and numeric suffixes (`f`, `h`, `i`, `u`).
//! - [`SyntaxLanguage::Cpp`] — C++20/23 keywords, fixed-width types,
//!   preprocessor directives with `\` line continuation, C++11 raw strings
//!   (`R"delim(...)delim"` with fixed 16-byte stack delimiter), digit separators
//!   (`'`), prefixed strings/chars, line-continued comments/strings, doc
//!   comments, and non-nested block comments.
//! - [`SyntaxLanguage::Glsl`] — GLSL keywords, vector/matrix/sampler types,
//!   built-in functions and `gl_*` variables, `#version`/`#extension`/preprocessor
//!   directives with line continuation, and C-style comments.
//! - [`SyntaxLanguage::Json`] — object keys vs string values, numbers (negative,
//!   fractional, scientific), booleans, `null`, punctuation, and syntax errors
//!   for unterminated strings or invalid characters.
//! - [`SyntaxLanguage::Toml`] — `[table]` and `[[array_of_tables]]` headers,
//!   bare/dotted/quoted keys, basic/literal/multiline strings (`"""`, `'''`),
//!   multi-line array depth tracking, booleans, dates/times, `inf`/`nan`, and
//!   `#` comments.
//! - [`SyntaxLanguage::Ini`] — `[section]` headers, `key = value` / `key: value`
//!   pairs, `;` and `#` comments, quoted values, booleans (`true`/`false`/`yes`/
//!   `no`/`on`/`off`), and numbers.
//! - [`SyntaxLanguage::Plain`] — unhighlighted plain text.
//!
//! # Zero-allocation guarantee
//!
//! Every core entry point ([`tokenize_line`], [`tokenize_line_with`],
//! [`highlight_document`], [`highlight_document_into`],
//! [`highlight_document_range`], [`highlight_line_colors`]) performs **zero heap
//! allocations**. Cross-line lexical state lives in the compact, `Copy`
//! [`LexerState`] value.
//!
//! # Exhaustive & UTF-8-safe invariant
//!
//! Every emitted [`SyntaxToken`] covers valid UTF-8 byte boundaries
//! (`start <= end <= line.len()`), and consecutive tokens for a line are
//! contiguous and non-overlapping, covering `0..line.len()` with zero gaps
//! (unless a caller-supplied output slice truncates; even then, the returned
//! `next_state` is always exact for the full line).

use core::ops::Range;

use crate::types::Color;

// ---------------------------------------------------------------------------
// Language enum
// ---------------------------------------------------------------------------

/// Languages supported by the syntax highlighter tokenizer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SyntaxLanguage {
    /// Rust source code (`.rs`).
    Rust,
    /// WebGPU Shading Language (`.wgsl`).
    Wgsl,
    /// C / C++ source and headers (`.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hpp`).
    Cpp,
    /// OpenGL / Vulkan Shading Language (`.glsl`, `.vert`, `.frag`, `.comp`, etc.).
    Glsl,
    /// JSON data files (`.json`).
    Json,
    /// TOML configuration files (`.toml`).
    Toml,
    /// INI / CFG configuration files (`.ini`, `.cfg`, `.conf`).
    Ini,
    /// Unhighlighted plain text.
    #[default]
    Plain,
}

impl SyntaxLanguage {
    /// All supported languages in canonical declaration order.
    pub const ALL: [Self; 8] = [
        Self::Rust,
        Self::Wgsl,
        Self::Cpp,
        Self::Glsl,
        Self::Json,
        Self::Toml,
        Self::Ini,
        Self::Plain,
    ];

    /// Short lowercase identifier for the language (e.g. `"rust"`, `"wgsl"`).
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Wgsl => "wgsl",
            Self::Cpp => "cpp",
            Self::Glsl => "glsl",
            Self::Json => "json",
            Self::Toml => "toml",
            Self::Ini => "ini",
            Self::Plain => "plain",
        }
    }

    /// Human-readable display name for UI labels.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::Wgsl => "WGSL",
            Self::Cpp => "C++",
            Self::Glsl => "GLSL",
            Self::Json => "JSON",
            Self::Toml => "TOML",
            Self::Ini => "INI",
            Self::Plain => "Plain Text",
        }
    }

    /// Maps a file extension (with or without a leading `.`) to a language.
    /// Matching is ASCII case-insensitive.
    pub fn from_extension(ext: &str) -> Self {
        let ext = ext.strip_prefix('.').unwrap_or(ext);
        if ext.eq_ignore_ascii_case("rs") {
            Self::Rust
        } else if ext.eq_ignore_ascii_case("wgsl") {
            Self::Wgsl
        } else if ext.eq_ignore_ascii_case("c")
            || ext.eq_ignore_ascii_case("cc")
            || ext.eq_ignore_ascii_case("cpp")
            || ext.eq_ignore_ascii_case("cxx")
            || ext.eq_ignore_ascii_case("h")
            || ext.eq_ignore_ascii_case("hh")
            || ext.eq_ignore_ascii_case("hpp")
            || ext.eq_ignore_ascii_case("hxx")
            || ext.eq_ignore_ascii_case("inl")
            || ext.eq_ignore_ascii_case("ipp")
            || ext.eq_ignore_ascii_case("tpp")
        {
            Self::Cpp
        } else if ext.eq_ignore_ascii_case("glsl")
            || ext.eq_ignore_ascii_case("vert")
            || ext.eq_ignore_ascii_case("frag")
            || ext.eq_ignore_ascii_case("geom")
            || ext.eq_ignore_ascii_case("comp")
            || ext.eq_ignore_ascii_case("tesc")
            || ext.eq_ignore_ascii_case("tese")
            || ext.eq_ignore_ascii_case("glslh")
        {
            Self::Glsl
        } else if ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("jsonc") {
            Self::Json
        } else if ext.eq_ignore_ascii_case("toml") {
            Self::Toml
        } else if ext.eq_ignore_ascii_case("ini")
            || ext.eq_ignore_ascii_case("cfg")
            || ext.eq_ignore_ascii_case("conf")
            || ext.eq_ignore_ascii_case("properties")
        {
            Self::Ini
        } else {
            Self::Plain
        }
    }

    /// Detects the language from a file name or path (handles both `/` and `\`).
    pub fn from_filename(path: &str) -> Self {
        let base = path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(path);
        if base.eq_ignore_ascii_case("Cargo.lock") {
            return Self::Toml;
        }
        if base.eq_ignore_ascii_case(".editorconfig")
            || base.eq_ignore_ascii_case(".gitconfig")
        {
            return Self::Ini;
        }
        match base.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() => Self::from_extension(ext),
            _ => Self::Plain,
        }
    }

    /// Whether `/* ... */` block comments nest recursively in this language.
    #[inline]
    pub const fn supports_nested_block_comments(self) -> bool {
        matches!(self, Self::Rust | Self::Wgsl)
    }

    /// Whether the language has dedicated raw string literal syntax.
    #[inline]
    pub const fn supports_raw_strings(self) -> bool {
        matches!(self, Self::Rust | Self::Cpp)
    }

    /// Whether the language supports `#`-prefixed preprocessor directives.
    #[inline]
    pub const fn supports_preprocessor(self) -> bool {
        matches!(self, Self::Cpp | Self::Glsl)
    }

    /// Returns the primary single-line comment prefix, if any.
    #[inline]
    pub const fn line_comment_prefix(self) -> Option<&'static str> {
        match self {
            Self::Rust | Self::Wgsl | Self::Cpp | Self::Glsl => Some("//"),
            Self::Toml => Some("#"),
            Self::Ini => Some(";"),
            Self::Json | Self::Plain => None,
        }
    }

    /// Returns `(open, close)` block comment delimiters, if supported.
    #[inline]
    pub const fn block_comment_delimiters(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Rust | Self::Wgsl | Self::Cpp | Self::Glsl => Some(("/*", "*/")),
            Self::Json | Self::Toml | Self::Ini | Self::Plain => None,
        }
    }

    /// Whether this language is primarily a data or configuration format.
    #[inline]
    pub const fn is_data_format(self) -> bool {
        matches!(self, Self::Json | Self::Toml | Self::Ini)
    }
}

// ---------------------------------------------------------------------------
// TokenKind & SyntaxToken
// ---------------------------------------------------------------------------

/// Semantic classification of a single source span.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TokenKind {
    /// Plain or unclassified text.
    #[default]
    Default,
    /// Horizontal whitespace run (spaces, tabs, Unicode spaces).
    Whitespace,
    /// Language keyword (`fn`, `if`, `return`, `class`, `uniform`, ...).
    Keyword,
    /// Built-in or standard type name (`u32`, `vec4f`, `size_t`, `String`, ...).
    Type,
    /// Built-in function, trait, macro, or shader variable (`println!`, `dot`, ...).
    Builtin,
    /// User-defined identifier.
    Identifier,
    /// Numeric literal (or TOML date/time literal).
    Number,
    /// String literal (basic, raw, byte, C-string, or multiline).
    String,
    /// Character literal (e.g. `'a'`, `'\n'`, `b'x'`, `L'z'`).
    Char,
    /// Regular single-line or block comment.
    Comment,
    /// Documentation comment (`///`, `//!`, `/**`, `/*!`).
    DocComment,
    /// Preprocessor directive (`#include`, `#define`, `#version`, ...).
    Preprocessor,
    /// Language attribute or annotation (`#[derive(...)]`, `@vertex`, `@group`).
    Attribute,
    /// Rust lifetime parameter or loop label (`'a`, `'static`, `'outer`).
    Lifetime,
    /// Symbolic or word operator (`+`, `==`, `->`, `..=`, `<=>`, `and`, ...).
    Operator,
    /// Structural delimiter or separator (`(`, `)`, `{`, `}`, `[`, `]`, `,`, `;`, `::`).
    Punctuation,
    /// INI or TOML section header (`[package]`, `[[bin]]`).
    Section,
    /// Key name in JSON, TOML, or INI key/value pairs.
    Key,
    /// Boolean literal (`true`, `false`, or INI `yes`/`no`/`on`/`off`).
    Boolean,
    /// Null pointer or JSON null literal (`null`, `nullptr`, `NULL`).
    Null,
    /// Lexical error (unterminated string/char, stray invalid character).
    Error,
}

impl TokenKind {
    /// All token kinds in declaration order.
    pub const ALL: [Self; 21] = [
        Self::Default,
        Self::Whitespace,
        Self::Keyword,
        Self::Type,
        Self::Builtin,
        Self::Identifier,
        Self::Number,
        Self::String,
        Self::Char,
        Self::Comment,
        Self::DocComment,
        Self::Preprocessor,
        Self::Attribute,
        Self::Lifetime,
        Self::Operator,
        Self::Punctuation,
        Self::Section,
        Self::Key,
        Self::Boolean,
        Self::Null,
        Self::Error,
    ];

    /// Short lowercase name for diagnostics and debug views.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Whitespace => "whitespace",
            Self::Keyword => "keyword",
            Self::Type => "type",
            Self::Builtin => "builtin",
            Self::Identifier => "identifier",
            Self::Number => "number",
            Self::String => "string",
            Self::Char => "char",
            Self::Comment => "comment",
            Self::DocComment => "doc_comment",
            Self::Preprocessor => "preprocessor",
            Self::Attribute => "attribute",
            Self::Lifetime => "lifetime",
            Self::Operator => "operator",
            Self::Punctuation => "punctuation",
            Self::Section => "section",
            Self::Key => "key",
            Self::Boolean => "boolean",
            Self::Null => "null",
            Self::Error => "error",
        }
    }

    /// Returns `true` for regular and documentation comments.
    #[inline]
    pub const fn is_comment(self) -> bool {
        matches!(self, Self::Comment | Self::DocComment)
    }

    /// Returns `true` for literal values (number, string, char, boolean, null).
    #[inline]
    pub const fn is_literal(self) -> bool {
        matches!(
            self,
            Self::Number | Self::String | Self::Char | Self::Boolean | Self::Null
        )
    }

    /// Returns `true` for whitespace or comment tokens.
    #[inline]
    pub const fn is_trivia(self) -> bool {
        matches!(self, Self::Whitespace | Self::Comment | Self::DocComment)
    }
}

/// A byte-range token pointing into a line or document `&str`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SyntaxToken {
    /// Inclusive UTF-8 start byte offset.
    pub start: usize,
    /// Exclusive UTF-8 end byte offset.
    pub end: usize,
    /// Semantic token classification.
    pub kind: TokenKind,
}

impl SyntaxToken {
    /// Creates a new token covering `start..end`.
    #[inline]
    pub const fn new(start: usize, end: usize, kind: TokenKind) -> Self {
        Self { start, end, kind }
    }

    /// Byte length of this token.
    #[inline]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when `start >= end`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Returns the half-open byte range `start..end`.
    #[inline]
    pub const fn range(self) -> Range<usize> {
        self.start..self.end
    }

    /// Slices `text` using this token's byte range.
    ///
    /// Returns `""` if the token is out of bounds or not on char boundaries.
    #[inline]
    pub fn slice(self, text: &str) -> &str {
        text.get(self.start..self.end).unwrap_or("")
    }

    /// Returns a copy shifted forward by `offset` bytes (saturating).
    #[inline]
    pub const fn shifted(self, offset: usize) -> Self {
        Self {
            start: self.start.saturating_add(offset),
            end: self.end.saturating_add(offset),
            kind: self.kind,
        }
    }
}

// ---------------------------------------------------------------------------
// SyntaxPalette (dark / light / high-contrast dark)
// ---------------------------------------------------------------------------

/// Color palette mapping every [`TokenKind`] plus editor chrome elements to
/// packed RGBA8 [`Color`] values (matching `ImGuiColorTextEdit::Palette`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SyntaxPalette {
    pub default: Color,
    pub whitespace: Color,
    pub keyword: Color,
    pub type_name: Color,
    pub builtin: Color,
    pub identifier: Color,
    pub number: Color,
    pub string: Color,
    pub char_literal: Color,
    pub comment: Color,
    pub doc_comment: Color,
    pub preprocessor: Color,
    pub attribute: Color,
    pub lifetime: Color,
    pub operator: Color,
    pub punctuation: Color,
    pub section: Color,
    pub key: Color,
    pub boolean: Color,
    pub null_literal: Color,
    pub error: Color,
    pub background: Color,
    pub current_line_bg: Color,
    pub selection_bg: Color,
    pub line_number: Color,
    pub cursor: Color,
}

impl Default for SyntaxPalette {
    #[inline]
    fn default() -> Self {
        Self::dark()
    }
}

impl SyntaxPalette {
    /// Modern dark editor theme inspired by VS Code Dark+ / `ImGuiColorTextEdit`.
    pub const fn dark() -> Self {
        Self {
            default: Color::from_rgb(0xD4, 0xD4, 0xD4),
            whitespace: Color::from_rgb(0x4E, 0x4E, 0x4E),
            keyword: Color::from_rgb(0x56, 0x9C, 0xD6),
            type_name: Color::from_rgb(0x4E, 0xC9, 0xB0),
            builtin: Color::from_rgb(0xDC, 0xDC, 0xAA),
            identifier: Color::from_rgb(0x9C, 0xDC, 0xFE),
            number: Color::from_rgb(0xB5, 0xCE, 0xA8),
            string: Color::from_rgb(0xCE, 0x91, 0x78),
            char_literal: Color::from_rgb(0xD7, 0xBA, 0x7D),
            comment: Color::from_rgb(0x6A, 0x99, 0x55),
            doc_comment: Color::from_rgb(0x7C, 0xB6, 0x68),
            preprocessor: Color::from_rgb(0xC5, 0x86, 0xC0),
            attribute: Color::from_rgb(0xC5, 0x86, 0xC0),
            lifetime: Color::from_rgb(0xD7, 0xBA, 0x7D),
            operator: Color::from_rgb(0xD4, 0xD4, 0xD4),
            punctuation: Color::from_rgb(0xB4, 0xB4, 0xB4),
            section: Color::from_rgb(0x4E, 0xC9, 0xB0),
            key: Color::from_rgb(0x9C, 0xDC, 0xFE),
            boolean: Color::from_rgb(0x56, 0x9C, 0xD6),
            null_literal: Color::from_rgb(0x56, 0x9C, 0xD6),
            error: Color::from_rgb(0xF4, 0x47, 0x47),
            background: Color::from_rgb(0x1E, 0x1E, 0x1E),
            current_line_bg: Color::from_rgba(0x2D, 0x2D, 0x30, 0xB0),
            selection_bg: Color::from_rgba(0x26, 0x4F, 0x78, 0xA0),
            line_number: Color::from_rgb(0x85, 0x85, 0x85),
            cursor: Color::from_rgb(0xAE, 0xAF, 0xAD),
        }
    }

    /// Clean light editor theme inspired by VS Code Light+.
    pub const fn light() -> Self {
        Self {
            default: Color::from_rgb(0x1F, 0x1F, 0x1F),
            whitespace: Color::from_rgb(0xB8, 0xB8, 0xB8),
            keyword: Color::from_rgb(0x00, 0x00, 0xFF),
            type_name: Color::from_rgb(0x26, 0x7F, 0x99),
            builtin: Color::from_rgb(0x79, 0x5E, 0x26),
            identifier: Color::from_rgb(0x00, 0x10, 0x80),
            number: Color::from_rgb(0x09, 0x86, 0x58),
            string: Color::from_rgb(0xA3, 0x15, 0x15),
            char_literal: Color::from_rgb(0x9E, 0x4B, 0x00),
            comment: Color::from_rgb(0x00, 0x80, 0x00),
            doc_comment: Color::from_rgb(0x00, 0x64, 0x28),
            preprocessor: Color::from_rgb(0xAF, 0x00, 0xDB),
            attribute: Color::from_rgb(0xAF, 0x00, 0xDB),
            lifetime: Color::from_rgb(0x7A, 0x3E, 0x00),
            operator: Color::from_rgb(0x1F, 0x1F, 0x1F),
            punctuation: Color::from_rgb(0x3B, 0x3B, 0x3B),
            section: Color::from_rgb(0x26, 0x7F, 0x99),
            key: Color::from_rgb(0x04, 0x51, 0xA5),
            boolean: Color::from_rgb(0x00, 0x00, 0xFF),
            null_literal: Color::from_rgb(0x00, 0x00, 0xFF),
            error: Color::from_rgb(0xCD, 0x31, 0x31),
            background: Color::from_rgb(0xFF, 0xFF, 0xFF),
            current_line_bg: Color::from_rgba(0xEA, 0xF2, 0xFB, 0xA0),
            selection_bg: Color::from_rgba(0xAD, 0xD6, 0xFF, 0xB0),
            line_number: Color::from_rgb(0x23, 0x78, 0x93),
            cursor: Color::from_rgb(0x00, 0x00, 0x00),
        }
    }

    /// High-contrast dark palette suitable for accessibility or dimmed viewports.
    pub const fn high_contrast_dark() -> Self {
        Self {
            default: Color::from_rgb(0xFF, 0xFF, 0xFF),
            whitespace: Color::from_rgb(0x7F, 0x7F, 0x7F),
            keyword: Color::from_rgb(0x6C, 0xB6, 0xFF),
            type_name: Color::from_rgb(0x7E, 0xE7, 0x87),
            builtin: Color::from_rgb(0xFF, 0xE5, 0x7F),
            identifier: Color::from_rgb(0xC9, 0xE6, 0xFF),
            number: Color::from_rgb(0xA5, 0xF3, 0xFC),
            string: Color::from_rgb(0xFF, 0xB8, 0x8C),
            char_literal: Color::from_rgb(0xFF, 0xD5, 0x80),
            comment: Color::from_rgb(0x9A, 0xD9, 0x8A),
            doc_comment: Color::from_rgb(0xB4, 0xF2, 0x9D),
            preprocessor: Color::from_rgb(0xF0, 0xA8, 0xFF),
            attribute: Color::from_rgb(0xF0, 0xA8, 0xFF),
            lifetime: Color::from_rgb(0xFF, 0xD5, 0x80),
            operator: Color::from_rgb(0xFF, 0xFF, 0xFF),
            punctuation: Color::from_rgb(0xE0, 0xE0, 0xE0),
            section: Color::from_rgb(0x7E, 0xE7, 0x87),
            key: Color::from_rgb(0xA5, 0xD6, 0xFF),
            boolean: Color::from_rgb(0x6C, 0xB6, 0xFF),
            null_literal: Color::from_rgb(0x6C, 0xB6, 0xFF),
            error: Color::from_rgb(0xFF, 0x6E, 0x6E),
            background: Color::from_rgb(0x00, 0x00, 0x00),
            current_line_bg: Color::from_rgba(0x1E, 0x1E, 0x1E, 0xFF),
            selection_bg: Color::from_rgba(0x26, 0x6F, 0xCC, 0xB0),
            line_number: Color::from_rgb(0xD0, 0xD0, 0xD0),
            cursor: Color::from_rgb(0xFF, 0xFF, 0xFF),
        }
    }

    /// Looks up the RGBA color for a given [`TokenKind`].
    #[inline]
    pub const fn color_for(&self, kind: TokenKind) -> Color {
        match kind {
            TokenKind::Default => self.default,
            TokenKind::Whitespace => self.whitespace,
            TokenKind::Keyword => self.keyword,
            TokenKind::Type => self.type_name,
            TokenKind::Builtin => self.builtin,
            TokenKind::Identifier => self.identifier,
            TokenKind::Number => self.number,
            TokenKind::String => self.string,
            TokenKind::Char => self.char_literal,
            TokenKind::Comment => self.comment,
            TokenKind::DocComment => self.doc_comment,
            TokenKind::Preprocessor => self.preprocessor,
            TokenKind::Attribute => self.attribute,
            TokenKind::Lifetime => self.lifetime,
            TokenKind::Operator => self.operator,
            TokenKind::Punctuation => self.punctuation,
            TokenKind::Section => self.section,
            TokenKind::Key => self.key,
            TokenKind::Boolean => self.boolean,
            TokenKind::Null => self.null_literal,
            TokenKind::Error => self.error,
        }
    }

    /// Overrides the color assigned to `kind`.
    #[inline]
    pub fn set_color(&mut self, kind: TokenKind, color: Color) {
        match kind {
            TokenKind::Default => self.default = color,
            TokenKind::Whitespace => self.whitespace = color,
            TokenKind::Keyword => self.keyword = color,
            TokenKind::Type => self.type_name = color,
            TokenKind::Builtin => self.builtin = color,
            TokenKind::Identifier => self.identifier = color,
            TokenKind::Number => self.number = color,
            TokenKind::String => self.string = color,
            TokenKind::Char => self.char_literal = color,
            TokenKind::Comment => self.comment = color,
            TokenKind::DocComment => self.doc_comment = color,
            TokenKind::Preprocessor => self.preprocessor = color,
            TokenKind::Attribute => self.attribute = color,
            TokenKind::Lifetime => self.lifetime = color,
            TokenKind::Operator => self.operator = color,
            TokenKind::Punctuation => self.punctuation = color,
            TokenKind::Section => self.section = color,
            TokenKind::Key => self.key = color,
            TokenKind::Boolean => self.boolean = color,
            TokenKind::Null => self.null_literal = color,
            TokenKind::Error => self.error = color,
        }
    }
}

// ---------------------------------------------------------------------------
// Cross-line LexerState
// ---------------------------------------------------------------------------

/// Maximum C++11 raw string delimiter length stored inline in [`LexerState`]
/// (matches the C++ standard's minimum guaranteed 16-character delimiter).
pub const MAX_CPP_RAW_DELIM_LEN: usize = 16;

/// Stack-stored delimiter bytes for C++11 `R"delim(...)delim"` raw strings.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CppRawDelim {
    bytes: [u8; MAX_CPP_RAW_DELIM_LEN],
    len: u8,
}

impl CppRawDelim {
    /// Empty delimiter (for `R"(...)"`).
    pub const EMPTY: Self = Self {
        bytes: [0; MAX_CPP_RAW_DELIM_LEN],
        len: 0,
    };

    /// Copies `slice` into a fixed stack buffer if it fits within
    /// [`MAX_CPP_RAW_DELIM_LEN`] bytes.
    #[inline]
    pub fn from_bytes(slice: &[u8]) -> Option<Self> {
        if slice.len() > MAX_CPP_RAW_DELIM_LEN {
            return None;
        }
        let mut bytes = [0u8; MAX_CPP_RAW_DELIM_LEN];
        bytes[..slice.len()].copy_from_slice(slice);
        Some(Self {
            bytes,
            len: slice.len() as u8,
        })
    }

    /// Returns the active delimiter bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

/// Active multi-line lexical construct carried across line boundaries.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockContext {
    /// Normal top-of-line scanning state.
    #[default]
    None,
    /// Inside a `/* ... */`, `/** ... */`, or `/*! ... */` block comment.
    /// For nested-comment languages (Rust, WGSL), `depth >= 1` tracks nesting.
    BlockComment { depth: u16, is_doc: bool },
    /// Inside a Rust raw string (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`).
    RustRawString { hashes: u8 },
    /// Inside a Rust normal/byte/C string literal spanning multiple lines.
    RustMultilineString,
    /// Inside a C++11 raw string literal `R"delim(...)delim"`.
    CppRawString { delim: CppRawDelim },
    /// Inside a C++/GLSL string literal continued with a trailing `\`.
    CppLineContinueString,
    /// Inside a C++/GLSL `//` line comment continued with a trailing `\`.
    CppLineContinueComment { is_doc: bool },
    /// Inside a C++/GLSL `#` preprocessor directive continued with a trailing `\`.
    CppLineContinuePreproc,
    /// Inside a TOML multiline basic string (`"""..."""`).
    TomlBasicMultilineString,
    /// Inside a TOML multiline literal string (`'''...'''`).
    TomlLiteralMultilineString,
}

/// Compact, zero-allocation cross-line lexer state passed from one line to the next.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LexerState {
    /// Active multi-line comment, raw string, or continuation context.
    pub context: BlockContext,
    /// Active `[...]` nesting depth (used by TOML so multi-line array items
    /// are not mistaken for section headers or keys).
    pub bracket_depth: u16,
}

impl LexerState {
    /// Fresh initial state for the first line of a document.
    #[inline]
    pub const fn initial() -> Self {
        Self {
            context: BlockContext::None,
            bracket_depth: 0,
        }
    }

    /// Returns `true` when no multi-line construct or bracket scope is open.
    #[inline]
    pub const fn is_default(self) -> bool {
        matches!(self.context, BlockContext::None) && self.bracket_depth == 0
    }

    /// Returns `true` when currently inside a multi-line comment.
    #[inline]
    pub const fn in_comment(self) -> bool {
        matches!(
            self.context,
            BlockContext::BlockComment { .. } | BlockContext::CppLineContinueComment { .. }
        )
    }

    /// Returns `true` when currently inside a multi-line string literal.
    #[inline]
    pub const fn in_string(self) -> bool {
        matches!(
            self.context,
            BlockContext::RustRawString { .. }
                | BlockContext::RustMultilineString
                | BlockContext::CppRawString { .. }
                | BlockContext::CppLineContinueString
                | BlockContext::TomlBasicMultilineString
                | BlockContext::TomlLiteralMultilineString
        )
    }

    /// Returns `true` when continuing a `#` preprocessor directive across lines.
    #[inline]
    pub const fn in_preprocessor(self) -> bool {
        matches!(self.context, BlockContext::CppLineContinuePreproc)
    }

    /// Current block comment nesting depth (`0` if not in a block comment).
    #[inline]
    pub const fn comment_depth(self) -> u16 {
        match self.context {
            BlockContext::BlockComment { depth, .. } => depth,
            _ => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Public result types & entry points
// ---------------------------------------------------------------------------

/// Result returned by [`tokenize_line`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TokenizeLineResult {
    /// Lexer state to pass into the following line.
    pub next_state: LexerState,
    /// Number of tokens written into the caller's output slice.
    pub count: usize,
    /// `true` if the line produced more tokens than fit in `out`.
    /// `next_state` is still fully accurate for the entire line.
    pub truncated: bool,
}

/// Result returned by [`highlight_document`] and [`highlight_document_into`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HighlightDocResult {
    /// Final lexer state after the last line.
    pub final_state: LexerState,
    /// Total number of lines processed.
    pub line_count: usize,
    /// Number of tokens emitted (or written into `out`).
    pub token_count: usize,
    /// `true` if `out` was filled before finishing the document.
    pub truncated: bool,
}

/// A single line slice with its starting byte offset in the parent document.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LineSpan<'a> {
    /// Zero-based line index.
    pub index: usize,
    /// Starting byte offset of `text` inside the source document.
    pub byte_offset: usize,
    /// Line text without its trailing `\n`, `\r\n`, or `\r`.
    pub text: &'a str,
}

/// Zero-allocation iterator yielding [`LineSpan`]s for `\n`, `\r\n`, and `\r`
/// line endings.
pub struct LineSpanIter<'a> {
    source: &'a str,
    pos: usize,
    index: usize,
    done: bool,
}

impl<'a> Iterator for LineSpanIter<'a> {
    type Item = LineSpan<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let bytes = self.source.as_bytes();
        let start = self.pos;
        if start >= bytes.len() {
            self.done = true;
            return None;
        }
        let mut end = start;
        while end < bytes.len() && bytes[end] != b'\n' && bytes[end] != b'\r' {
            end += 1;
        }
        let text = &self.source[start..end];
        let index = self.index;
        self.index += 1;
        if end < bytes.len() {
            if bytes[end] == b'\r' && end + 1 < bytes.len() && bytes[end + 1] == b'\n' {
                self.pos = end + 2;
            } else {
                self.pos = end + 1;
            }
        } else {
            self.pos = end;
            self.done = true;
        }
        Some(LineSpan {
            index,
            byte_offset: start,
            text,
        })
    }
}

/// Iterates over lines of `source` without allocating, stripping `\r\n`, `\n`,
/// and bare `\r` line terminators while preserving exact byte offsets.
#[inline]
pub fn split_lines_with_offsets(source: &str) -> LineSpanIter<'_> {
    LineSpanIter {
        source,
        pos: 0,
        index: 0,
        done: false,
    }
}

/// Tokenizes a single line into a caller-supplied slice with **zero heap
/// allocations**.
///
/// Even when `out` is too small (`result.truncated == true`), the entire line
/// is still scanned so `result.next_state` is always exact for the next line.
pub fn tokenize_line(
    line: &str,
    language: SyntaxLanguage,
    state: LexerState,
    out: &mut [SyntaxToken],
) -> TokenizeLineResult {
    let mut count = 0usize;
    let mut truncated = false;
    let next_state = tokenize_line_with(line, language, state, |tok| {
        if count < out.len() {
            out[count] = tok;
            count += 1;
        } else {
            truncated = true;
        }
    });
    TokenizeLineResult {
        next_state,
        count,
        truncated,
    }
}

/// Streams every [`SyntaxToken`] of a single line into `on_token` with **zero
/// heap allocations** and no output cap.
pub fn tokenize_line_with<F>(
    line: &str,
    language: SyntaxLanguage,
    state: LexerState,
    mut on_token: F,
) -> LexerState
where
    F: FnMut(SyntaxToken),
{
    if line.is_empty() {
        return match state.context {
            // Line-continuation contexts end on a blank line.
            BlockContext::CppLineContinueComment { .. }
            | BlockContext::CppLineContinuePreproc
            | BlockContext::CppLineContinueString => LexerState {
                context: BlockContext::None,
                bracket_depth: state.bracket_depth,
            },
            _ => state,
        };
    }

    match language {
        SyntaxLanguage::Rust => tokenize_rust_line(line, state, &mut on_token),
        SyntaxLanguage::Wgsl => tokenize_wgsl_line(line, state, &mut on_token),
        SyntaxLanguage::Cpp => tokenize_c_family_line(line, state, CFlavor::Cpp, &mut on_token),
        SyntaxLanguage::Glsl => tokenize_c_family_line(line, state, CFlavor::Glsl, &mut on_token),
        SyntaxLanguage::Json => tokenize_json_line(line, state, &mut on_token),
        SyntaxLanguage::Toml => tokenize_toml_line(line, state, &mut on_token),
        SyntaxLanguage::Ini => tokenize_ini_line(line, state, &mut on_token),
        SyntaxLanguage::Plain => tokenize_plain_line(line, state, &mut on_token),
    }
}

/// Appends tokens for `line` into a caller-owned `Vec<SyntaxToken>` (reusable
/// across frames without reallocating once warmed up).
pub fn tokenize_line_vec(
    line: &str,
    language: SyntaxLanguage,
    state: LexerState,
    out: &mut Vec<SyntaxToken>,
) -> LexerState {
    tokenize_line_with(line, language, state, |tok| out.push(tok))
}

/// Highlights an entire document line-by-line with **zero heap allocations**.
///
/// `on_token` receives `(line_index, line_text, token)` where `token.start..end`
/// are byte offsets relative to `line_text`.
pub fn highlight_document<F>(
    source: &str,
    language: SyntaxLanguage,
    mut on_token: F,
) -> HighlightDocResult
where
    F: FnMut(usize, &str, SyntaxToken),
{
    let mut state = LexerState::initial();
    let mut line_count = 0usize;
    let mut token_count = 0usize;
    for span in split_lines_with_offsets(source) {
        line_count += 1;
        state = tokenize_line_with(span.text, language, state, |tok| {
            token_count += 1;
            on_token(span.index, span.text, tok);
        });
    }
    HighlightDocResult {
        final_state: state,
        line_count,
        token_count,
        truncated: false,
    }
}

/// Highlights an entire document into a caller-supplied slice with **zero heap
/// allocations**. Emitted tokens carry **document-relative** byte offsets.
pub fn highlight_document_into(
    source: &str,
    language: SyntaxLanguage,
    out: &mut [SyntaxToken],
) -> HighlightDocResult {
    let mut state = LexerState::initial();
    let mut line_count = 0usize;
    let mut token_count = 0usize;
    let mut truncated = false;
    for span in split_lines_with_offsets(source) {
        line_count += 1;
        let base = span.byte_offset;
        state = tokenize_line_with(span.text, language, state, |tok| {
            if token_count < out.len() {
                out[token_count] = tok.shifted(base);
                token_count += 1;
            } else {
                truncated = true;
            }
        });
    }
    HighlightDocResult {
        final_state: state,
        line_count,
        token_count,
        truncated,
    }
}

/// Incrementally highlights only lines in `start_line..end_line`, advancing
/// `state` accurately across earlier lines without emitting their tokens.
pub fn highlight_document_range<F>(
    source: &str,
    language: SyntaxLanguage,
    initial_state: LexerState,
    start_line: usize,
    end_line: usize,
    mut on_token: F,
) -> LexerState
where
    F: FnMut(usize, SyntaxToken),
{
    let mut state = initial_state;
    for span in split_lines_with_offsets(source) {
        if span.index >= end_line {
            break;
        }
        if span.index < start_line {
            state = tokenize_line_with(span.text, language, state, |_| {});
        } else {
            let idx = span.index;
            state = tokenize_line_with(span.text, language, state, |tok| {
                on_token(idx, tok);
            });
        }
    }
    state
}

/// Tokenizes a single line and immediately resolves each span to its slice and
/// [`Color`] from `palette`, ready for text rendering.
pub fn highlight_line_colors<'a, F>(
    line: &'a str,
    language: SyntaxLanguage,
    state: LexerState,
    palette: &SyntaxPalette,
    mut on_span: F,
) -> LexerState
where
    F: FnMut(&'a str, Color),
{
    tokenize_line_with(line, language, state, |tok| {
        if !tok.is_empty() {
            on_span(tok.slice(line), palette.color_for(tok.kind));
        }
    })
}

// ---------------------------------------------------------------------------
// Sorted keyword / type / built-in tables (ASCII byte order, binary_search)
// ---------------------------------------------------------------------------

#[inline]
fn lookup_word(table: &[&str], word: &str) -> bool {
    table.binary_search(&word).is_ok()
}

const RUST_KEYWORDS: &[&str] = &[
    "Self",
    "abstract",
    "as",
    "async",
    "await",
    "become",
    "box",
    "break",
    "const",
    "continue",
    "crate",
    "do",
    "dyn",
    "else",
    "enum",
    "extern",
    "final",
    "fn",
    "for",
    "gen",
    "if",
    "impl",
    "in",
    "let",
    "loop",
    "macro",
    "macro_rules",
    "match",
    "mod",
    "move",
    "mut",
    "override",
    "priv",
    "pub",
    "raw",
    "ref",
    "return",
    "self",
    "static",
    "struct",
    "super",
    "trait",
    "try",
    "type",
    "typeof",
    "union",
    "unsafe",
    "unsized",
    "use",
    "virtual",
    "where",
    "while",
    "yield",
];

const RUST_TYPES: &[&str] = &[
    "Arc",
    "BTreeMap",
    "BTreeSet",
    "Box",
    "Cell",
    "Cow",
    "HashMap",
    "HashSet",
    "Mutex",
    "Option",
    "Ordering",
    "OsStr",
    "OsString",
    "Path",
    "PathBuf",
    "Pin",
    "Rc",
    "RefCell",
    "Result",
    "RwLock",
    "String",
    "Vec",
    "VecDeque",
    "bool",
    "char",
    "f128",
    "f16",
    "f32",
    "f64",
    "i128",
    "i16",
    "i32",
    "i64",
    "i8",
    "isize",
    "str",
    "u128",
    "u16",
    "u32",
    "u64",
    "u8",
    "usize",
];

const RUST_BUILTINS: &[&str] = &[
    "AsMut",
    "AsRef",
    "Clone",
    "Copy",
    "Debug",
    "Default",
    "Deref",
    "DerefMut",
    "Display",
    "Drop",
    "Eq",
    "Err",
    "Fn",
    "FnMut",
    "FnOnce",
    "From",
    "Hash",
    "Into",
    "IntoIterator",
    "Iterator",
    "None",
    "Ok",
    "Ord",
    "PartialEq",
    "PartialOrd",
    "Send",
    "Sized",
    "Some",
    "Sync",
    "TryFrom",
    "TryInto",
    "Unpin",
];

const WGSL_KEYWORDS: &[&str] = &[
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "fn",
    "for",
    "function",
    "if",
    "let",
    "loop",
    "override",
    "private",
    "read",
    "read_write",
    "requires",
    "return",
    "storage",
    "struct",
    "switch",
    "uniform",
    "var",
    "while",
    "workgroup",
    "write",
];

const WGSL_TYPES: &[&str] = &[
    "array",
    "atomic",
    "bool",
    "f16",
    "f32",
    "f64",
    "i32",
    "mat2x2",
    "mat2x2f",
    "mat2x2h",
    "mat2x3",
    "mat2x3f",
    "mat2x3h",
    "mat2x4",
    "mat2x4f",
    "mat2x4h",
    "mat3x2",
    "mat3x2f",
    "mat3x2h",
    "mat3x3",
    "mat3x3f",
    "mat3x3h",
    "mat3x4",
    "mat3x4f",
    "mat3x4h",
    "mat4x2",
    "mat4x2f",
    "mat4x2h",
    "mat4x3",
    "mat4x3f",
    "mat4x3h",
    "mat4x4",
    "mat4x4f",
    "mat4x4h",
    "ptr",
    "sampler",
    "sampler_comparison",
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_depth_2d",
    "texture_depth_2d_array",
    "texture_depth_cube",
    "texture_depth_cube_array",
    "texture_depth_multisampled_2d",
    "texture_external",
    "texture_multisampled_2d",
    "texture_storage_1d",
    "texture_storage_2d",
    "texture_storage_2d_array",
    "texture_storage_3d",
    "u32",
    "vec2",
    "vec2f",
    "vec2h",
    "vec2i",
    "vec2u",
    "vec3",
    "vec3f",
    "vec3h",
    "vec3i",
    "vec3u",
    "vec4",
    "vec4f",
    "vec4h",
    "vec4i",
    "vec4u",
];

const WGSL_BUILTINS: &[&str] = &[
    "abs",
    "acos",
    "all",
    "any",
    "asin",
    "atan",
    "atan2",
    "bitcast",
    "ceil",
    "clamp",
    "cos",
    "cross",
    "degrees",
    "determinant",
    "distance",
    "dot",
    "dpdx",
    "dpdy",
    "exp",
    "exp2",
    "faceForward",
    "floor",
    "fma",
    "fract",
    "fwidth",
    "inverseSqrt",
    "length",
    "log",
    "log2",
    "max",
    "min",
    "mix",
    "normalize",
    "pack2x16float",
    "pack4x8unorm",
    "pow",
    "quantizeToF16",
    "radians",
    "reflect",
    "refract",
    "round",
    "saturate",
    "select",
    "sign",
    "sin",
    "smoothstep",
    "sqrt",
    "step",
    "storageBarrier",
    "tan",
    "tanh",
    "textureDimensions",
    "textureLoad",
    "textureSample",
    "textureSampleBias",
    "textureSampleGrad",
    "textureSampleLevel",
    "textureStore",
    "transpose",
    "trunc",
    "unpack2x16float",
    "unpack4x8unorm",
    "workgroupBarrier",
];

const CPP_KEYWORDS: &[&str] = &[
    "alignas",
    "alignof",
    "and",
    "and_eq",
    "asm",
    "auto",
    "bitand",
    "bitor",
    "break",
    "case",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "compl",
    "concept",
    "const",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "continue",
    "decltype",
    "default",
    "delete",
    "do",
    "dynamic_cast",
    "else",
    "enum",
    "explicit",
    "export",
    "extern",
    "final",
    "for",
    "friend",
    "goto",
    "if",
    "inline",
    "mutable",
    "namespace",
    "new",
    "noexcept",
    "not",
    "not_eq",
    "operator",
    "or",
    "or_eq",
    "override",
    "private",
    "protected",
    "public",
    "register",
    "reinterpret_cast",
    "requires",
    "return",
    "sizeof",
    "static",
    "static_assert",
    "static_cast",
    "struct",
    "switch",
    "template",
    "this",
    "thread_local",
    "throw",
    "try",
    "typedef",
    "typeid",
    "typename",
    "union",
    "using",
    "virtual",
    "volatile",
    "while",
    "xor",
    "xor_eq",
];

const CPP_TYPES: &[&str] = &[
    "bool",
    "char",
    "char16_t",
    "char32_t",
    "char8_t",
    "double",
    "float",
    "int",
    "int16_t",
    "int32_t",
    "int64_t",
    "int8_t",
    "intptr_t",
    "long",
    "ptrdiff_t",
    "short",
    "signed",
    "size_t",
    "ssize_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "uint8_t",
    "uintptr_t",
    "unsigned",
    "void",
    "wchar_t",
];

const GLSL_KEYWORDS: &[&str] = &[
    "attribute",
    "break",
    "buffer",
    "case",
    "centroid",
    "coherent",
    "const",
    "continue",
    "default",
    "discard",
    "do",
    "else",
    "flat",
    "for",
    "highp",
    "if",
    "in",
    "inout",
    "invariant",
    "layout",
    "lowp",
    "mediump",
    "noperspective",
    "out",
    "patch",
    "precision",
    "readonly",
    "restrict",
    "return",
    "sample",
    "shared",
    "smooth",
    "struct",
    "subroutine",
    "switch",
    "uniform",
    "varying",
    "volatile",
    "while",
    "writeonly",
];

const GLSL_TYPES: &[&str] = &[
    "bool",
    "bvec2",
    "bvec3",
    "bvec4",
    "dmat2",
    "dmat2x2",
    "dmat2x3",
    "dmat2x4",
    "dmat3",
    "dmat3x2",
    "dmat3x3",
    "dmat3x4",
    "dmat4",
    "dmat4x2",
    "dmat4x3",
    "dmat4x4",
    "double",
    "dvec2",
    "dvec3",
    "dvec4",
    "float",
    "int",
    "isampler1D",
    "isampler2D",
    "isampler3D",
    "isamplerCube",
    "ivec2",
    "ivec3",
    "ivec4",
    "mat2",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    "sampler1D",
    "sampler2D",
    "sampler2DArray",
    "sampler2DShadow",
    "sampler3D",
    "samplerCube",
    "samplerCubeArray",
    "uint",
    "usampler1D",
    "usampler2D",
    "usampler3D",
    "usamplerCube",
    "uvec2",
    "uvec3",
    "uvec4",
    "vec2",
    "vec3",
    "vec4",
    "void",
];

const GLSL_BUILTINS: &[&str] = &[
    "EmitVertex",
    "EndPrimitive",
    "abs",
    "acos",
    "all",
    "any",
    "asin",
    "atan",
    "ceil",
    "clamp",
    "cos",
    "cross",
    "dFdx",
    "dFdy",
    "degrees",
    "distance",
    "dot",
    "exp",
    "exp2",
    "faceforward",
    "floor",
    "fract",
    "fwidth",
    "gl_FragCoord",
    "gl_FragDepth",
    "gl_GlobalInvocationID",
    "gl_InstanceID",
    "gl_LocalInvocationID",
    "gl_Position",
    "gl_VertexID",
    "gl_WorkGroupID",
    "inversesqrt",
    "length",
    "log",
    "log2",
    "max",
    "min",
    "mix",
    "mod",
    "normalize",
    "pow",
    "radians",
    "reflect",
    "refract",
    "round",
    "sign",
    "sin",
    "smoothstep",
    "sqrt",
    "step",
    "tan",
    "tanh",
    "texelFetch",
    "texture",
    "textureGrad",
    "textureLod",
    "textureOffset",
    "textureSize",
    "transpose",
    "trunc",
];

// ---------------------------------------------------------------------------
// Zero-allocation UTF-8 cursor & shared scanners
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    #[inline]
    fn starts_with(&self, needle: &str) -> bool {
        self.src[self.pos..].starts_with(needle)
    }

    #[inline]
    fn rest_bytes(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }

    #[inline]
    fn bump_ascii(&mut self) -> Option<u8> {
        let b = self.peek_byte()?;
        debug_assert!(b < 0x80);
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    #[inline]
    fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.bytes.len());
    }

    #[inline]
    fn slice_from(&self, start: usize) -> &'a str {
        &self.src[start..self.pos]
    }

    #[inline]
    fn emit_since<F: FnMut(SyntaxToken)>(&self, start: usize, kind: TokenKind, emit: &mut F) {
        if self.pos > start {
            emit(SyntaxToken::new(start, self.pos, kind));
        }
    }

    fn consume_whitespace<F: FnMut(SyntaxToken)>(&mut self, emit: &mut F) -> bool {
        let start = self.pos;
        while let Some(ch) = self.peek_char() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos > start {
            self.emit_since(start, TokenKind::Whitespace, emit);
            true
        } else {
            false
        }
    }

    fn consume_ident(&mut self) -> usize {
        let start = self.pos;
        if let Some(ch) = self.peek_char()
            && is_ident_start(ch)
        {
            self.pos += ch.len_utf8();
            while let Some(next) = self.peek_char() {
                if is_ident_continue(next) {
                    self.pos += next.len_utf8();
                } else {
                    break;
                }
            }
        }
        start
    }

    /// Scans a block comment starting inside (or right after `/*`).
    ///
    /// Returns the updated `BlockContext` (`None` if closed on this line).
    fn scan_block_comment<F: FnMut(SyntaxToken)>(
        &mut self,
        start: usize,
        mut depth: u16,
        is_doc: bool,
        nested: bool,
        emit: &mut F,
    ) -> BlockContext {
        while !self.is_eof() {
            if nested && self.starts_with("/*") {
                depth = depth.saturating_add(1);
                self.advance(2);
            } else if self.starts_with("*/") {
                self.advance(2);
                if depth <= 1 {
                    let kind = if is_doc {
                        TokenKind::DocComment
                    } else {
                        TokenKind::Comment
                    };
                    self.emit_since(start, kind, emit);
                    return BlockContext::None;
                }
                depth -= 1;
            } else {
                let _ = self.bump_char();
            }
        }
        let kind = if is_doc {
            TokenKind::DocComment
        } else {
            TokenKind::Comment
        };
        self.emit_since(start, kind, emit);
        BlockContext::BlockComment { depth, is_doc }
    }

    /// Scans a quoted string starting immediately after the opening quote.
    ///
    /// Returns `(closed, ended_with_backslash)`.
    fn scan_quoted_body(&mut self, quote: u8, allow_escapes: bool) -> (bool, bool) {
        while let Some(b) = self.peek_byte() {
            if allow_escapes && b == b'\\' {
                if self.pos + 1 >= self.len() {
                    self.advance(1);
                    return (false, true);
                }
                self.advance(1);
                // Consume full UTF-8 character after backslash so multi-byte
                // chars are never split.
                let _ = self.bump_char();
            } else if b == quote {
                self.advance(1);
                return (true, false);
            } else if b < 0x80 {
                self.advance(1);
            } else {
                let _ = self.bump_char();
            }
        }
        (false, false)
    }

    /// Scans a numeric literal supporting `0x`, `0b`, `0o`, decimal floats,
    /// scientific exponents, digit separators (`_` or `'`), and optional
    /// language-specific type suffixes.
    fn scan_number(&mut self, lang: NumberStyle) {
        let allow_sep = |b: u8| match lang {
            NumberStyle::Rust | NumberStyle::Toml => b == b'_',
            NumberStyle::Cpp => b == b'\'',
            NumberStyle::Wgsl | NumberStyle::Glsl | NumberStyle::Json | NumberStyle::Ini => false,
        };

        if self.peek_byte() == Some(b'0') {
            if let Some(prefix) = self.peek_byte_at(1) {
                if (prefix == b'x' || prefix == b'X') && lang.supports_hex() {
                    self.advance(2);
                    while let Some(b) = self.peek_byte() {
                        if b.is_ascii_hexdigit() || allow_sep(b) {
                            self.advance(1);
                        } else {
                            break;
                        }
                    }
                    // Optional C++/WGSL hex float fraction and p-exponent.
                    if matches!(lang, NumberStyle::Cpp | NumberStyle::Wgsl) {
                        if self.peek_byte() == Some(b'.')
                            && self.peek_byte_at(1).is_some_and(|c| c.is_ascii_hexdigit())
                        {
                            self.advance(1);
                            while let Some(b) = self.peek_byte() {
                                if b.is_ascii_hexdigit() || allow_sep(b) {
                                    self.advance(1);
                                } else {
                                    break;
                                }
                            }
                        }
                        if matches!(self.peek_byte(), Some(b'p' | b'P')) {
                            self.advance(1);
                            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                                self.advance(1);
                            }
                            while let Some(b) = self.peek_byte() {
                                if b.is_ascii_digit() || allow_sep(b) {
                                    self.advance(1);
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                    self.scan_number_suffix(lang);
                    return;
                } else if (prefix == b'b' || prefix == b'B') && lang.supports_bin() {
                    self.advance(2);
                    while let Some(b) = self.peek_byte() {
                        if b == b'0' || b == b'1' || allow_sep(b) {
                            self.advance(1);
                        } else {
                            break;
                        }
                    }
                    self.scan_number_suffix(lang);
                    return;
                } else if (prefix == b'o' || prefix == b'O') && lang.supports_oct() {
                    self.advance(2);
                    while let Some(b) = self.peek_byte() {
                        if (b'0'..=b'7').contains(&b) || allow_sep(b) {
                            self.advance(1);
                        } else {
                            break;
                        }
                    }
                    self.scan_number_suffix(lang);
                    return;
                }
            }
        }

        // Integer digits.
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() || allow_sep(b) {
                self.advance(1);
            } else {
                break;
            }
        }

        // Fractional part — guard against `..` ranges and `.method()` calls.
        if self.peek_byte() == Some(b'.') {
            let next = self.peek_byte_at(1);
            let is_range = next == Some(b'.');
            let is_method = next.is_some_and(|c| c.is_ascii_alphabetic() || c == b'_');
            let trailing_dot_ok = matches!(lang, NumberStyle::Cpp | NumberStyle::Glsl | NumberStyle::Wgsl)
                && !is_range
                && !is_method;
            if next.is_some_and(|c| c.is_ascii_digit()) || trailing_dot_ok {
                self.advance(1);
                while let Some(b) = self.peek_byte() {
                    if b.is_ascii_digit() || allow_sep(b) {
                        self.advance(1);
                    } else {
                        break;
                    }
                }
            }
        }

        // Scientific exponent.
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            let next1 = self.peek_byte_at(1);
            let next2 = self.peek_byte_at(2);
            let has_exp = next1.is_some_and(|c| c.is_ascii_digit())
                || (matches!(next1, Some(b'+' | b'-')) && next2.is_some_and(|c| c.is_ascii_digit()));
            if has_exp {
                self.advance(1);
                if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                    self.advance(1);
                }
                while let Some(b) = self.peek_byte() {
                    if b.is_ascii_digit() || allow_sep(b) {
                        self.advance(1);
                    } else {
                        break;
                    }
                }
            }
        }

        self.scan_number_suffix(lang);
    }

    fn scan_number_suffix(&mut self, lang: NumberStyle) {
        match lang {
            NumberStyle::Rust => {
                const SUFFIXES: &[&str] = &[
                    "usize", "isize", "u128", "i128", "f128", "u64", "i64", "f64", "u32", "i32",
                    "f32", "u16", "i16", "f16", "u8", "i8",
                ];
                let rest = &self.src[self.pos..];
                for s in SUFFIXES {
                    if let Some(after) = rest.strip_prefix(s) {
                        let boundary = after
                            .chars()
                            .next()
                            .is_none_or(|c| !is_ident_continue(c));
                        if boundary {
                            self.advance(s.len());
                            return;
                        }
                    }
                }
            }
            NumberStyle::Wgsl => {
                if matches!(self.peek_byte(), Some(b'f' | b'h' | b'i' | b'u'))
                    && self.peek_byte_at(1).is_none_or(|c| !is_ascii_ident_continue(c))
                {
                    self.advance(1);
                }
            }
            NumberStyle::Cpp | NumberStyle::Glsl => {
                while let Some(b) = self.peek_byte() {
                    if matches!(b, b'u' | b'U' | b'l' | b'L' | b'f' | b'F' | b'z' | b'Z') {
                        self.advance(1);
                    } else {
                        break;
                    }
                }
            }
            NumberStyle::Json | NumberStyle::Toml | NumberStyle::Ini => {}
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum NumberStyle {
    Rust,
    Wgsl,
    Cpp,
    Glsl,
    Json,
    Toml,
    Ini,
}

impl NumberStyle {
    #[inline]
    const fn supports_hex(self) -> bool {
        !matches!(self, Self::Json | Self::Ini)
    }
    #[inline]
    const fn supports_bin(self) -> bool {
        matches!(self, Self::Rust | Self::Cpp | Self::Toml)
    }
    #[inline]
    const fn supports_oct(self) -> bool {
        matches!(self, Self::Rust | Self::Toml)
    }
}

#[inline]
fn is_ascii_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_ident_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

#[inline]
fn is_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

#[inline]
fn is_doc_block_open(rest: &str) -> bool {
    // `/**` and `/*!` are doc comments, except empty `/**/`.
    (rest.starts_with("/**") && !rest.starts_with("/**/")) || rest.starts_with("/*!")
}

#[inline]
fn is_doc_line_open(rest: &str) -> bool {
    // `///` (not `////`) or `//!` are doc comments.
    (rest.starts_with("///") && !rest.starts_with("////")) || rest.starts_with("//!")
}

#[inline]
fn is_punctuation_byte(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'[' | b']' | b'{' | b'}' | b',' | b';' | b':' | b'.' | b'?'
    )
}

#[inline]
fn scan_rust_raw_prefix(bytes: &[u8]) -> Option<(usize, u8)> {
    let offset = if bytes.starts_with(b"br") || bytes.starts_with(b"cr") {
        2
    } else if bytes.starts_with(b"r") {
        1
    } else {
        return None;
    };
    let mut i = offset;
    let mut hashes = 0u8;
    while i < bytes.len() && bytes[i] == b'#' {
        hashes = hashes.checked_add(1)?;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'"' {
        Some((i + 1, hashes))
    } else {
        None
    }
}

fn scan_rust_raw_body<F: FnMut(SyntaxToken)>(
    cur: &mut Cursor<'_>,
    start: usize,
    hashes: u8,
    emit: &mut F,
) -> BlockContext {
    let bytes = cur.bytes;
    let needed = hashes as usize;
    while cur.pos < bytes.len() {
        if bytes[cur.pos] == b'"' {
            let mut matched = 0usize;
            while matched < needed
                && cur.pos + 1 + matched < bytes.len()
                && bytes[cur.pos + 1 + matched] == b'#'
            {
                matched += 1;
            }
            if matched == needed {
                cur.advance(1 + needed);
                cur.emit_since(start, TokenKind::String, emit);
                return BlockContext::None;
            }
            cur.advance(1);
        } else if bytes[cur.pos] < 0x80 {
            cur.advance(1);
        } else {
            let _ = cur.bump_char();
        }
    }
    cur.emit_since(start, TokenKind::String, emit);
    BlockContext::RustRawString { hashes }
}

fn scan_common_operator(cur: &mut Cursor<'_>) -> bool {
    const OPS_3: &[&str] = &["..=", "<<=", ">>=", "<=>", "->*"];
    const OPS_2: &[&str] = &[
        "->", "=>", "..", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=",
        "%=", "&=", "|=", "^=", "++", "--", ".*",
    ];
    for op in OPS_3 {
        if cur.starts_with(op) {
            cur.advance(op.len());
            return true;
        }
    }
    for op in OPS_2 {
        if cur.starts_with(op) {
            cur.advance(op.len());
            return true;
        }
    }
    if matches!(
        cur.peek_byte(),
        Some(
            b'+' | b'-'
                | b'*'
                | b'/'
                | b'%'
                | b'='
                | b'!'
                | b'<'
                | b'>'
                | b'&'
                | b'|'
                | b'^'
                | b'~'
                | b'@'
                | b'#'
                | b'$'
        )
    ) {
        cur.advance(1);
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// Rust tokenizer
// ---------------------------------------------------------------------------

fn tokenize_rust_line<F: FnMut(SyntaxToken)>(
    line: &str,
    state: LexerState,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);
    let mut context = match state.context {
        BlockContext::BlockComment { depth, is_doc } => {
            cur.scan_block_comment(0, depth, is_doc, true, emit)
        }
        BlockContext::RustRawString { hashes } => scan_rust_raw_body(&mut cur, 0, hashes, emit),
        BlockContext::RustMultilineString => {
            let (closed, _) = cur.scan_quoted_body(b'"', true);
            cur.emit_since(0, TokenKind::String, emit);
            if closed {
                BlockContext::None
            } else {
                BlockContext::RustMultilineString
            }
        }
        _ => BlockContext::None,
    };

    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let start = cur.pos;
        let rest = &cur.src[start..];

        // Comments (line, doc, nested block).
        if rest.starts_with("//") {
            let kind = if is_doc_line_open(rest) {
                TokenKind::DocComment
            } else {
                TokenKind::Comment
            };
            cur.pos = cur.len();
            cur.emit_since(start, kind, emit);
            break;
        }
        if rest.starts_with("/*") {
            let is_doc = is_doc_block_open(rest);
            cur.advance(2);
            context = cur.scan_block_comment(start, 1, is_doc, true, emit);
            continue;
        }

        // Outer / inner attributes: `#[...]` and `#![...]`.
        if rest.starts_with("#[") || rest.starts_with("#![") {
            cur.advance(if rest.starts_with("#![") { 3 } else { 2 });
            let mut depth = 1usize;
            while !cur.is_eof() && depth > 0 {
                let b = cur.peek_byte();
                if b == Some(b'"') {
                    cur.advance(1);
                    let _ = cur.scan_quoted_body(b'"', true);
                } else if cur.starts_with("//") {
                    break;
                } else if b == Some(b'[') {
                    depth += 1;
                    cur.advance(1);
                } else if b == Some(b']') {
                    depth -= 1;
                    cur.advance(1);
                } else {
                    let _ = cur.bump_char();
                }
            }
            cur.emit_since(start, TokenKind::Attribute, emit);
            continue;
        }

        // Raw strings: `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`.
        if let Some((body_rel, hashes)) = scan_rust_raw_prefix(cur.rest_bytes()) {
            cur.advance(body_rel);
            context = scan_rust_raw_body(&mut cur, start, hashes, emit);
            continue;
        }

        // Raw identifiers: `r#fn`, `r#match`, `r#type`.
        if rest.starts_with("r#")
            && let Some(after) = rest[2..].chars().next()
            && is_ident_start(after)
        {
            cur.advance(2);
            cur.consume_ident();
            cur.emit_since(start, TokenKind::Identifier, emit);
            continue;
        }

        // Byte / C-string literals: `b"..."`, `c"..."`, `b'a'`.
        if rest.starts_with("b\"") || rest.starts_with("c\"") {
            cur.advance(2);
            let (closed, _) = cur.scan_quoted_body(b'"', true);
            cur.emit_since(start, TokenKind::String, emit);
            if !closed {
                context = BlockContext::RustMultilineString;
            }
            continue;
        }
        if rest.starts_with("b'") {
            cur.advance(2);
            let (closed, _) = cur.scan_quoted_body(b'\'', true);
            let kind = if closed {
                TokenKind::Char
            } else {
                TokenKind::Error
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        // Normal double-quoted string (multiline allowed in Rust).
        if cur.peek_byte() == Some(b'"') {
            cur.advance(1);
            let (closed, _) = cur.scan_quoted_body(b'"', true);
            cur.emit_since(start, TokenKind::String, emit);
            if !closed {
                context = BlockContext::RustMultilineString;
            }
            continue;
        }

        // Lifetime / loop label vs character literal.
        if cur.peek_byte() == Some(b'\'') {
            if is_rust_char_literal(&cur.src[start..]) {
                cur.advance(1);
                let (closed, _) = cur.scan_quoted_body(b'\'', true);
                let kind = if closed {
                    TokenKind::Char
                } else {
                    TokenKind::Error
                };
                cur.emit_since(start, kind, emit);
            } else if let Some(after) = cur.src[start + 1..].chars().next()
                && is_ident_start(after)
            {
                cur.advance(1);
                cur.consume_ident();
                cur.emit_since(start, TokenKind::Lifetime, emit);
            } else {
                cur.advance(1);
                cur.emit_since(start, TokenKind::Punctuation, emit);
            }
            continue;
        }

        // Numbers.
        if cur.peek_byte().is_some_and(|b| b.is_ascii_digit()) {
            cur.scan_number(NumberStyle::Rust);
            cur.emit_since(start, TokenKind::Number, emit);
            continue;
        }

        // Identifiers, keywords, types, builtins, macros.
        if cur.peek_char().is_some_and(is_ident_start) {
            cur.consume_ident();
            let word = cur.slice_from(start);
            let kind = if word == "true" || word == "false" {
                TokenKind::Boolean
            } else if cur.peek_byte() == Some(b'!') && cur.peek_byte_at(1) != Some(b'=') {
                cur.advance(1);
                TokenKind::Builtin
            } else if lookup_word(RUST_KEYWORDS, word) {
                TokenKind::Keyword
            } else if lookup_word(RUST_TYPES, word) {
                TokenKind::Type
            } else if lookup_word(RUST_BUILTINS, word) {
                TokenKind::Builtin
            } else {
                TokenKind::Identifier
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        // Path separator `::`.
        if cur.starts_with("::") {
            cur.advance(2);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        // Operators & punctuation.
        if scan_common_operator(&mut cur) {
            cur.emit_since(start, TokenKind::Operator, emit);
            continue;
        }
        if cur.peek_byte().is_some_and(is_punctuation_byte) {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        let _ = cur.bump_char();
        cur.emit_since(start, TokenKind::Default, emit);
    }

    LexerState {
        context,
        bracket_depth: 0,
    }
}

/// Distinguishes Rust char literals (`'a'`, `'\n'`, `'\u{2026}'`) from
/// lifetimes (`'a`, `'static`, `'label`).
fn is_rust_char_literal(s: &str) -> bool {
    let mut chars = s.chars();
    if chars.next() != Some('\'') {
        return false;
    }
    match chars.next() {
        None => false,
        Some('\\') => {
            // Escape sequence char literal — check there is a closing `'`.
            let mut rest = chars.as_str();
            let mut it = rest.chars();
            let _ = it.next();
            rest = it.as_str();
            rest.contains('\'')
        }
        Some(_) => chars.next() == Some('\''),
    }
}

// ---------------------------------------------------------------------------
// WGSL tokenizer
// ---------------------------------------------------------------------------

fn tokenize_wgsl_line<F: FnMut(SyntaxToken)>(
    line: &str,
    state: LexerState,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);
    let mut context = match state.context {
        BlockContext::BlockComment { depth, is_doc } => {
            cur.scan_block_comment(0, depth, is_doc, true, emit)
        }
        _ => BlockContext::None,
    };

    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let start = cur.pos;
        let rest = &cur.src[start..];

        // Comments (nested block comments in WGSL!).
        if rest.starts_with("//") {
            let kind = if is_doc_line_open(rest) {
                TokenKind::DocComment
            } else {
                TokenKind::Comment
            };
            cur.pos = cur.len();
            cur.emit_since(start, kind, emit);
            break;
        }
        if rest.starts_with("/*") {
            let is_doc = is_doc_block_open(rest);
            cur.advance(2);
            context = cur.scan_block_comment(start, 1, is_doc, true, emit);
            continue;
        }

        // WGSL attributes: `@vertex`, `@group`, `@binding`, `@builtin`, etc.
        if cur.peek_byte() == Some(b'@') {
            cur.advance(1);
            if cur.peek_char().is_some_and(is_ident_start) {
                cur.consume_ident();
            }
            cur.emit_since(start, TokenKind::Attribute, emit);
            continue;
        }

        // Numbers.
        if cur.peek_byte().is_some_and(|b| b.is_ascii_digit()) {
            cur.scan_number(NumberStyle::Wgsl);
            cur.emit_since(start, TokenKind::Number, emit);
            continue;
        }

        // Identifiers / keywords / types / builtins.
        if cur.peek_char().is_some_and(is_ident_start) {
            cur.consume_ident();
            let word = cur.slice_from(start);
            let kind = if word == "true" || word == "false" {
                TokenKind::Boolean
            } else if lookup_word(WGSL_KEYWORDS, word) {
                TokenKind::Keyword
            } else if lookup_word(WGSL_TYPES, word) {
                TokenKind::Type
            } else if lookup_word(WGSL_BUILTINS, word) {
                TokenKind::Builtin
            } else {
                TokenKind::Identifier
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        if scan_common_operator(&mut cur) {
            cur.emit_since(start, TokenKind::Operator, emit);
            continue;
        }
        if cur.peek_byte().is_some_and(is_punctuation_byte) {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        let _ = cur.bump_char();
        cur.emit_since(start, TokenKind::Default, emit);
    }

    LexerState {
        context,
        bracket_depth: 0,
    }
}

// ---------------------------------------------------------------------------
// C++ & GLSL shared tokenizer
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, PartialEq, Eq)]
enum CFlavor {
    Cpp,
    Glsl,
}

#[inline]
fn line_ends_with_continuation(line: &str) -> bool {
    line.as_bytes().last() == Some(&b'\\')
}

fn scan_cpp_raw_prefix(bytes: &[u8]) -> Option<(usize, CppRawDelim)> {
    let prefix_len = if bytes.starts_with(b"u8R\"") {
        4
    } else if bytes.starts_with(b"uR\"")
        || bytes.starts_with(b"UR\"")
        || bytes.starts_with(b"LR\"")
    {
        3
    } else if bytes.starts_with(b"R\"") {
        2
    } else {
        return None;
    };
    let rest = &bytes[prefix_len..];
    let paren_pos = rest.iter().position(|&b| b == b'(')?;
    let delim_bytes = &rest[..paren_pos];
    // C++ raw delimiter cannot contain whitespace, backslash, or ')'.
    if delim_bytes
        .iter()
        .any(|&b| b.is_ascii_whitespace() || b == b'\\' || b == b')')
    {
        return None;
    }
    let delim = CppRawDelim::from_bytes(delim_bytes)?;
    Some((prefix_len + paren_pos + 1, delim))
}

fn scan_cpp_raw_body<F: FnMut(SyntaxToken)>(
    cur: &mut Cursor<'_>,
    start: usize,
    delim: CppRawDelim,
    emit: &mut F,
) -> BlockContext {
    let dbytes = delim.as_bytes();
    let bytes = cur.bytes;
    while cur.pos < bytes.len() {
        if bytes[cur.pos] == b')' {
            let after_paren = cur.pos + 1;
            let end_delim = after_paren + dbytes.len();
            if end_delim < bytes.len()
                && &bytes[after_paren..end_delim] == dbytes
                && bytes[end_delim] == b'"'
            {
                cur.pos = end_delim + 1;
                cur.emit_since(start, TokenKind::String, emit);
                return BlockContext::None;
            }
            cur.advance(1);
        } else if bytes[cur.pos] < 0x80 {
            cur.advance(1);
        } else {
            let _ = cur.bump_char();
        }
    }
    cur.emit_since(start, TokenKind::String, emit);
    BlockContext::CppRawString { delim }
}

fn tokenize_c_family_line<F: FnMut(SyntaxToken)>(
    line: &str,
    state: LexerState,
    flavor: CFlavor,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);
    let mut context = match state.context {
        BlockContext::BlockComment { depth, is_doc } => {
            cur.scan_block_comment(0, depth, is_doc, false, emit)
        }
        BlockContext::CppRawString { delim } => scan_cpp_raw_body(&mut cur, 0, delim, emit),
        BlockContext::CppLineContinueString => {
            let (closed, continued) = cur.scan_quoted_body(b'"', true);
            if closed {
                cur.emit_since(0, TokenKind::String, emit);
                BlockContext::None
            } else if continued {
                cur.emit_since(0, TokenKind::String, emit);
                BlockContext::CppLineContinueString
            } else {
                cur.emit_since(0, TokenKind::Error, emit);
                BlockContext::None
            }
        }
        BlockContext::CppLineContinueComment { is_doc } => {
            let kind = if is_doc {
                TokenKind::DocComment
            } else {
                TokenKind::Comment
            };
            cur.pos = cur.len();
            cur.emit_since(0, kind, emit);
            if line_ends_with_continuation(line) {
                BlockContext::CppLineContinueComment { is_doc }
            } else {
                BlockContext::None
            }
        }
        BlockContext::CppLineContinuePreproc => scan_preprocessor_rest(&mut cur, 0, emit),
        _ => BlockContext::None,
    };

    let mut at_line_start = state.context == BlockContext::None;

    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let start = cur.pos;
        let rest = &cur.src[start..];

        // Preprocessor directive at first non-whitespace token of line.
        if at_line_start && cur.peek_byte() == Some(b'#') {
            context = scan_preprocessor_rest(&mut cur, start, emit);
            break;
        }
        at_line_start = false;

        // Comments (non-nested `/* */`).
        if rest.starts_with("//") {
            let is_doc = is_doc_line_open(rest);
            let kind = if is_doc {
                TokenKind::DocComment
            } else {
                TokenKind::Comment
            };
            cur.pos = cur.len();
            cur.emit_since(start, kind, emit);
            if line_ends_with_continuation(line) {
                context = BlockContext::CppLineContinueComment { is_doc };
            }
            break;
        }
        if rest.starts_with("/*") {
            let is_doc = is_doc_block_open(rest);
            cur.advance(2);
            context = cur.scan_block_comment(start, 1, is_doc, false, emit);
            continue;
        }

        // C++11 raw strings: `R"delim(...)delim"`.
        if flavor == CFlavor::Cpp
            && let Some((body_rel, delim)) = scan_cpp_raw_prefix(cur.rest_bytes())
        {
            cur.advance(body_rel);
            context = scan_cpp_raw_body(&mut cur, start, delim, emit);
            continue;
        }

        // Prefixed string / char literals (`L"..."`, `u8"..."`, `u'x'`, `U"..."`).
        if flavor == CFlavor::Cpp {
            let prefix_len = if rest.starts_with("u8\"") || rest.starts_with("u8'") {
                2
            } else if rest.starts_with("L\"")
                || rest.starts_with("L'")
                || rest.starts_with("u\"")
                || rest.starts_with("u'")
                || rest.starts_with("U\"")
                || rest.starts_with("U'")
            {
                1
            } else {
                0
            };
            if prefix_len > 0 {
                let quote = cur.bytes[start + prefix_len];
                cur.advance(prefix_len + 1);
                let (closed, continued) = cur.scan_quoted_body(quote, true);
                if quote == b'"' {
                    if closed {
                        cur.emit_since(start, TokenKind::String, emit);
                    } else if continued {
                        cur.emit_since(start, TokenKind::String, emit);
                        context = BlockContext::CppLineContinueString;
                    } else {
                        cur.emit_since(start, TokenKind::Error, emit);
                    }
                } else {
                    cur.emit_since(
                        start,
                        if closed {
                            TokenKind::Char
                        } else {
                            TokenKind::Error
                        },
                        emit,
                    );
                }
                continue;
            }
        }

        // Double-quoted strings.
        if cur.peek_byte() == Some(b'"') {
            cur.advance(1);
            let (closed, continued) = cur.scan_quoted_body(b'"', true);
            if closed {
                cur.emit_since(start, TokenKind::String, emit);
            } else if continued {
                cur.emit_since(start, TokenKind::String, emit);
                context = BlockContext::CppLineContinueString;
            } else {
                cur.emit_since(start, TokenKind::Error, emit);
            }
            continue;
        }

        // Single-quoted char literals.
        if cur.peek_byte() == Some(b'\'') {
            cur.advance(1);
            let (closed, _) = cur.scan_quoted_body(b'\'', true);
            cur.emit_since(
                start,
                if closed {
                    TokenKind::Char
                } else {
                    TokenKind::Error
                },
                emit,
            );
            continue;
        }

        // Numbers.
        if cur.peek_byte().is_some_and(|b| b.is_ascii_digit()) {
            let num_style = if flavor == CFlavor::Cpp {
                NumberStyle::Cpp
            } else {
                NumberStyle::Glsl
            };
            cur.scan_number(num_style);
            cur.emit_since(start, TokenKind::Number, emit);
            continue;
        }

        // Identifiers, keywords, types, builtins.
        if cur.peek_char().is_some_and(is_ident_start) {
            cur.consume_ident();
            let word = cur.slice_from(start);
            let kind = match flavor {
                CFlavor::Cpp => {
                    if word == "true" || word == "false" {
                        TokenKind::Boolean
                    } else if word == "nullptr" || word == "NULL" {
                        TokenKind::Null
                    } else if lookup_word(CPP_KEYWORDS, word) {
                        TokenKind::Keyword
                    } else if lookup_word(CPP_TYPES, word) {
                        TokenKind::Type
                    } else {
                        TokenKind::Identifier
                    }
                }
                CFlavor::Glsl => {
                    if word == "true" || word == "false" {
                        TokenKind::Boolean
                    } else if lookup_word(GLSL_KEYWORDS, word) {
                        TokenKind::Keyword
                    } else if lookup_word(GLSL_TYPES, word) {
                        TokenKind::Type
                    } else if lookup_word(GLSL_BUILTINS, word) {
                        TokenKind::Builtin
                    } else {
                        TokenKind::Identifier
                    }
                }
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        if cur.starts_with("::") {
            cur.advance(2);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        if scan_common_operator(&mut cur) {
            cur.emit_since(start, TokenKind::Operator, emit);
            continue;
        }
        if cur.peek_byte().is_some_and(is_punctuation_byte) {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        let _ = cur.bump_char();
        cur.emit_since(start, TokenKind::Default, emit);
    }

    LexerState {
        context,
        bracket_depth: 0,
    }
}

/// Emits a preprocessor line (or continuation line), preserving any trailing
/// `//` or `/* ... */` comment token.
fn scan_preprocessor_rest<F: FnMut(SyntaxToken)>(
    cur: &mut Cursor<'_>,
    start: usize,
    emit: &mut F,
) -> BlockContext {
    let mut continued = false;
    while !cur.is_eof() {
        let rest = &cur.src[cur.pos..];
        if rest.starts_with("//") {
            cur.emit_since(start, TokenKind::Preprocessor, emit);
            let cstart = cur.pos;
            let is_doc = is_doc_line_open(rest);
            cur.pos = cur.len();
            cur.emit_since(
                cstart,
                if is_doc {
                    TokenKind::DocComment
                } else {
                    TokenKind::Comment
                },
                emit,
            );
            return if line_ends_with_continuation(cur.src) {
                BlockContext::CppLineContinueComment { is_doc }
            } else {
                BlockContext::None
            };
        }
        if rest.starts_with("/*") {
            cur.emit_since(start, TokenKind::Preprocessor, emit);
            let cstart = cur.pos;
            let is_doc = is_doc_block_open(rest);
            cur.advance(2);
            let next = cur.scan_block_comment(cstart, 1, is_doc, false, emit);
            if next != BlockContext::None {
                return next;
            }
            // Continue scanning remaining preprocessor text after inline comment.
            return if !cur.is_eof() {
                scan_preprocessor_rest(cur, cur.pos, emit)
            } else {
                BlockContext::None
            };
        }
        if cur.peek_byte() == Some(b'\\') && cur.pos + 1 == cur.len() {
            continued = true;
            cur.advance(1);
            break;
        }
        let _ = cur.bump_char();
    }
    cur.emit_since(start, TokenKind::Preprocessor, emit);
    if continued {
        BlockContext::CppLineContinuePreproc
    } else {
        BlockContext::None
    }
}

// ---------------------------------------------------------------------------
// JSON tokenizer
// ---------------------------------------------------------------------------

fn tokenize_json_line<F: FnMut(SyntaxToken)>(
    line: &str,
    _state: LexerState,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);

    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let start = cur.pos;

        // Strings: classify as `Key` when followed by `:` (skipping whitespace).
        if cur.peek_byte() == Some(b'"') {
            cur.advance(1);
            let (closed, _) = cur.scan_quoted_body(b'"', true);
            if !closed {
                cur.emit_since(start, TokenKind::Error, emit);
            } else {
                let is_key = cur.src[cur.pos..].trim_start().starts_with(':');
                let kind = if is_key {
                    TokenKind::Key
                } else {
                    TokenKind::String
                };
                cur.emit_since(start, kind, emit);
            }
            continue;
        }

        // Numbers (including optional leading `-`).
        if cur.peek_byte().is_some_and(|b| b.is_ascii_digit())
            || (cur.peek_byte() == Some(b'-')
                && cur.peek_byte_at(1).is_some_and(|b| b.is_ascii_digit()))
        {
            if cur.peek_byte() == Some(b'-') {
                cur.advance(1);
            }
            cur.scan_number(NumberStyle::Json);
            cur.emit_since(start, TokenKind::Number, emit);
            continue;
        }

        // Structural JSON punctuation.
        if matches!(
            cur.peek_byte(),
            Some(b'{' | b'}' | b'[' | b']' | b':' | b',')
        ) {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }

        // Literals `true`, `false`, `null`.
        if cur.peek_char().is_some_and(is_ident_start) {
            cur.consume_ident();
            let word = cur.slice_from(start);
            let kind = match word {
                "true" | "false" => TokenKind::Boolean,
                "null" => TokenKind::Null,
                _ => TokenKind::Error,
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        let _ = cur.bump_char();
        cur.emit_since(start, TokenKind::Error, emit);
    }

    LexerState::initial()
}

// ---------------------------------------------------------------------------
// TOML tokenizer
// ---------------------------------------------------------------------------

fn scan_toml_triple_body<F: FnMut(SyntaxToken)>(
    cur: &mut Cursor<'_>,
    start: usize,
    quote: u8,
    allow_escapes: bool,
    emit: &mut F,
) -> BlockContext {
    let bytes = cur.bytes;
    while cur.pos < bytes.len() {
        if allow_escapes && bytes[cur.pos] == b'\\' {
            cur.advance(1);
            if cur.pos < bytes.len() {
                let _ = cur.bump_char();
            }
        } else if cur.pos + 2 < bytes.len()
            && bytes[cur.pos] == quote
            && bytes[cur.pos + 1] == quote
            && bytes[cur.pos + 2] == quote
        {
            cur.advance(3);
            cur.emit_since(start, TokenKind::String, emit);
            return BlockContext::None;
        } else if bytes[cur.pos] < 0x80 {
            cur.advance(1);
        } else {
            let _ = cur.bump_char();
        }
    }
    cur.emit_since(start, TokenKind::String, emit);
    if quote == b'"' {
        BlockContext::TomlBasicMultilineString
    } else {
        BlockContext::TomlLiteralMultilineString
    }
}

fn is_toml_bare_key_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn tokenize_toml_line<F: FnMut(SyntaxToken)>(
    line: &str,
    state: LexerState,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);
    let mut bracket_depth = state.bracket_depth;
    let mut context = match state.context {
        BlockContext::TomlBasicMultilineString => {
            scan_toml_triple_body(&mut cur, 0, b'"', true, emit)
        }
        BlockContext::TomlLiteralMultilineString => {
            scan_toml_triple_body(&mut cur, 0, b'\'', false, emit)
        }
        _ => BlockContext::None,
    };

    let mut expect_value = bracket_depth > 0 || state.context != BlockContext::None;
    let mut at_line_start = state.context == BlockContext::None;

    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let start = cur.pos;
        let rest = &cur.src[start..];

        // Comments.
        if cur.peek_byte() == Some(b'#') {
            cur.pos = cur.len();
            cur.emit_since(start, TokenKind::Comment, emit);
            break;
        }

        // Table / array-of-tables headers at start of line outside arrays.
        if at_line_start && bracket_depth == 0 && cur.peek_byte() == Some(b'[') {
            let is_array_table = rest.starts_with("[[");
            cur.advance(if is_array_table { 2 } else { 1 });
            let close = if is_array_table { "]]" } else { "]" };
            let mut closed = false;
            while !cur.is_eof() {
                if cur.starts_with(close) {
                    cur.advance(close.len());
                    closed = true;
                    break;
                }
                let _ = cur.bump_char();
            }
            cur.emit_since(
                start,
                if closed {
                    TokenKind::Section
                } else {
                    TokenKind::Error
                },
                emit,
            );
            at_line_start = false;
            continue;
        }
        at_line_start = false;

        // Key side of `key = value`.
        if !expect_value {
            if cur.peek_byte() == Some(b'=') {
                cur.advance(1);
                cur.emit_since(start, TokenKind::Operator, emit);
                expect_value = true;
                continue;
            }
            if cur.peek_byte() == Some(b'.') {
                cur.advance(1);
                cur.emit_since(start, TokenKind::Punctuation, emit);
                continue;
            }
            if matches!(cur.peek_byte(), Some(b'"' | b'\'')) {
                let q = cur.bump_ascii().unwrap_or(b'"');
                let (closed, _) = cur.scan_quoted_body(q, q == b'"');
                cur.emit_since(
                    start,
                    if closed {
                        TokenKind::Key
                    } else {
                        TokenKind::Error
                    },
                    emit,
                );
                continue;
            }
            if cur.peek_byte().is_some_and(is_toml_bare_key_char) {
                while cur.peek_byte().is_some_and(is_toml_bare_key_char) {
                    cur.advance(1);
                }
                cur.emit_since(start, TokenKind::Key, emit);
                continue;
            }
            // Fallback: unexpected char before `=`.
            let _ = cur.bump_char();
            cur.emit_since(start, TokenKind::Error, emit);
            continue;
        }

        // Value side.
        if rest.starts_with("\"\"\"") {
            cur.advance(3);
            context = scan_toml_triple_body(&mut cur, start, b'"', true, emit);
            continue;
        }
        if rest.starts_with("'''") {
            cur.advance(3);
            context = scan_toml_triple_body(&mut cur, start, b'\'', false, emit);
            continue;
        }
        if cur.peek_byte() == Some(b'"') {
            cur.advance(1);
            let (closed, _) = cur.scan_quoted_body(b'"', true);
            cur.emit_since(
                start,
                if closed {
                    TokenKind::String
                } else {
                    TokenKind::Error
                },
                emit,
            );
            continue;
        }
        if cur.peek_byte() == Some(b'\'') {
            cur.advance(1);
            let (closed, _) = cur.scan_quoted_body(b'\'', false);
            cur.emit_since(
                start,
                if closed {
                    TokenKind::String
                } else {
                    TokenKind::Error
                },
                emit,
            );
            continue;
        }

        // Track array brackets across lines.
        if cur.peek_byte() == Some(b'[') {
            bracket_depth = bracket_depth.saturating_add(1);
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }
        if cur.peek_byte() == Some(b']') {
            bracket_depth = bracket_depth.saturating_sub(1);
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            continue;
        }
        if cur.peek_byte() == Some(b'{') {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Punctuation, emit);
            expect_value = false;
            continue;
        }
        if matches!(cur.peek_byte(), Some(b'}' | b',')) {
            let b = cur.bump_ascii().unwrap_or(b',');
            cur.emit_since(start, TokenKind::Punctuation, emit);
            if b == b',' && bracket_depth == 0 {
                expect_value = false;
            }
            continue;
        }
        if cur.peek_byte() == Some(b'=') {
            cur.advance(1);
            cur.emit_since(start, TokenKind::Operator, emit);
            continue;
        }

        // Signed numbers, `+inf`/`-inf`, `+nan`/`-nan`, dates/times.
        if cur.peek_byte().is_some_and(|b| b.is_ascii_digit())
            || matches!(cur.peek_byte(), Some(b'+' | b'-'))
        {
            if let Some(word_kind) = try_scan_toml_special_float(&mut cur) {
                cur.emit_since(start, word_kind, emit);
                continue;
            }
            if matches!(cur.peek_byte(), Some(b'+' | b'-')) {
                cur.advance(1);
            }
            if try_scan_toml_datetime(&mut cur) {
                cur.emit_since(start, TokenKind::Number, emit);
                continue;
            }
            cur.scan_number(NumberStyle::Toml);
            cur.emit_since(start, TokenKind::Number, emit);
            continue;
        }

        // Booleans and `inf`/`nan`.
        if cur.peek_char().is_some_and(is_ident_start) {
            cur.consume_ident();
            let word = cur.slice_from(start);
            let kind = match word {
                "true" | "false" => TokenKind::Boolean,
                "inf" | "nan" => TokenKind::Number,
                _ => TokenKind::Identifier,
            };
            cur.emit_since(start, kind, emit);
            continue;
        }

        let _ = cur.bump_char();
        cur.emit_since(start, TokenKind::Default, emit);
    }

    LexerState {
        context,
        bracket_depth,
    }
}

fn try_scan_toml_special_float(cur: &mut Cursor<'_>) -> Option<TokenKind> {
    let rest = &cur.src[cur.pos..];
    for lit in ["+inf", "-inf", "+nan", "-nan"] {
        if let Some(after) = rest.strip_prefix(lit)
            && after.chars().next().is_none_or(|c| !is_ident_continue(c))
        {
            cur.advance(lit.len());
            return Some(TokenKind::Number);
        }
    }
    None
}

/// Matches ISO-8601 TOML dates/times (`YYYY-MM-DD`, `HH:MM:SS`, or combined).
fn try_scan_toml_datetime(cur: &mut Cursor<'_>) -> bool {
    let b = cur.rest_bytes();
    let is_date = b.len() >= 10
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4] == b'-'
        && b[5].is_ascii_digit()
        && b[6].is_ascii_digit()
        && b[7] == b'-'
        && b[8].is_ascii_digit()
        && b[9].is_ascii_digit();
    let is_time = b.len() >= 8
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2] == b':'
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
        && b[5] == b':'
        && b[6].is_ascii_digit()
        && b[7].is_ascii_digit();
    if !is_date && !is_time {
        return false;
    }
    while let Some(ch) = cur.peek_byte() {
        if ch.is_ascii_digit() || matches!(ch, b'-' | b':' | b'T' | b't' | b'Z' | b'z' | b'+' | b'.')
        {
            cur.advance(1);
        } else {
            break;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// INI tokenizer
// ---------------------------------------------------------------------------

fn tokenize_ini_line<F: FnMut(SyntaxToken)>(
    line: &str,
    _state: LexerState,
    emit: &mut F,
) -> LexerState {
    let mut cur = Cursor::new(line);
    if cur.consume_whitespace(emit) && cur.is_eof() {
        return LexerState::initial();
    }
    if cur.is_eof() {
        return LexerState::initial();
    }

    let start = cur.pos;
    // Full-line comment.
    if matches!(cur.peek_byte(), Some(b';' | b'#')) {
        cur.pos = cur.len();
        cur.emit_since(start, TokenKind::Comment, emit);
        return LexerState::initial();
    }

    // Section header `[section]`.
    if cur.peek_byte() == Some(b'[') {
        cur.advance(1);
        let mut closed = false;
        while let Some(ch) = cur.bump_char() {
            if ch == ']' {
                closed = true;
                break;
            }
        }
        cur.emit_since(
            start,
            if closed {
                TokenKind::Section
            } else {
                TokenKind::Error
            },
            emit,
        );
        // Trailing whitespace or inline comment after `]`.
        while !cur.is_eof() {
            if cur.consume_whitespace(emit) {
                continue;
            }
            let rstart = cur.pos;
            if matches!(cur.peek_byte(), Some(b';' | b'#')) {
                cur.pos = cur.len();
                cur.emit_since(rstart, TokenKind::Comment, emit);
                break;
            }
            let _ = cur.bump_char();
            cur.emit_since(rstart, TokenKind::Default, emit);
        }
        return LexerState::initial();
    }

    // Key up to first `=` or `:`.
    while let Some(b) = cur.peek_byte() {
        if b == b'=' || b == b':' || b == b';' || b == b'#' {
            break;
        }
        let _ = cur.bump_char();
    }
    let key_end_with_ws = cur.pos;
    let trimmed_key_len = cur.src[start..key_end_with_ws].trim_end().len();
    if trimmed_key_len > 0 {
        emit(SyntaxToken::new(start, start + trimmed_key_len, TokenKind::Key));
    }
    if start + trimmed_key_len < key_end_with_ws {
        emit(SyntaxToken::new(
            start + trimmed_key_len,
            key_end_with_ws,
            TokenKind::Whitespace,
        ));
    }

    if !matches!(cur.peek_byte(), Some(b'=' | b':')) {
        if matches!(cur.peek_byte(), Some(b';' | b'#')) {
            let cstart = cur.pos;
            cur.pos = cur.len();
            cur.emit_since(cstart, TokenKind::Comment, emit);
        }
        return LexerState::initial();
    }

    // Assignment operator `=` or `:`.
    let op_start = cur.pos;
    cur.advance(1);
    cur.emit_since(op_start, TokenKind::Operator, emit);

    // Value portion.
    while !cur.is_eof() {
        if cur.consume_whitespace(emit) {
            continue;
        }
        let vstart = cur.pos;
        if matches!(cur.peek_byte(), Some(b';' | b'#')) {
            cur.pos = cur.len();
            cur.emit_since(vstart, TokenKind::Comment, emit);
            break;
        }
        if matches!(cur.peek_byte(), Some(b'"' | b'\'')) {
            let q = cur.bump_ascii().unwrap_or(b'"');
            let (closed, _) = cur.scan_quoted_body(q, q == b'"');
            cur.emit_since(
                vstart,
                if closed {
                    TokenKind::String
                } else {
                    TokenKind::Error
                },
                emit,
            );
            continue;
        }
        // Scan until inline comment marker or whitespace.
        while let Some(ch) = cur.peek_char() {
            if ch.is_whitespace() || ch == ';' || ch == '#' {
                break;
            }
            cur.pos += ch.len_utf8();
        }
        let word = cur.slice_from(vstart);
        let kind = if is_ini_bool(word) {
            TokenKind::Boolean
        } else if is_ini_number(word) {
            TokenKind::Number
        } else {
            TokenKind::Default
        };
        cur.emit_since(vstart, kind, emit);
    }

    LexerState::initial()
}

#[inline]
fn is_ini_bool(s: &str) -> bool {
    s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("yes")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("off")
}

fn is_ini_number(s: &str) -> bool {
    let s = s.strip_prefix('-').or_else(|| s.strip_prefix('+')).unwrap_or(s);
    if s.is_empty() {
        return false;
    }
    let mut seen_dot = false;
    let mut seen_digit = false;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            seen_digit = true;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            return false;
        }
    }
    seen_digit
}

// ---------------------------------------------------------------------------
// Plain text tokenizer
// ---------------------------------------------------------------------------

fn tokenize_plain_line<F: FnMut(SyntaxToken)>(
    line: &str,
    _state: LexerState,
    emit: &mut F,
) -> LexerState {
    if !line.is_empty() {
        emit(SyntaxToken::new(0, line.len(), TokenKind::Default));
    }
    LexerState::initial()
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tok_line(line: &str, lang: SyntaxLanguage, state: LexerState) -> (LexerState, Vec<SyntaxToken>) {
        let mut out = Vec::new();
        let next = tokenize_line_vec(line, lang, state, &mut out);
        assert_contiguous(line, &out);
        (next, out)
    }

    fn assert_contiguous(line: &str, tokens: &[SyntaxToken]) {
        let mut cursor = 0usize;
        for tok in tokens {
            assert_eq!(
                tok.start, cursor,
                "gap or overlap in {line:?}: expected start {cursor}, got {tok:?}"
            );
            assert!(
                tok.start <= tok.end && tok.end <= line.len(),
                "out-of-bounds token {tok:?} for {line:?}"
            );
            assert!(
                line.is_char_boundary(tok.start) && line.is_char_boundary(tok.end),
                "non-UTF-8 boundary in {tok:?} for {line:?}"
            );
            cursor = tok.end;
        }
        assert_eq!(cursor, line.len(), "tokens did not cover full line {line:?}");
    }

    fn find_tok<'a>(line: &'a str, tokens: &[SyntaxToken], needle: &str) -> TokenKind {
        tokens
            .iter()
            .find(|t| t.slice(line) == needle)
            .unwrap_or_else(|| panic!("token {needle:?} not found in {line:?}: {tokens:?}"))
            .kind
    }

    fn is_strictly_sorted(table: &[&str]) -> bool {
        table.windows(2).all(|w| w[0] < w[1])
    }

    #[test]
    fn all_lookup_tables_are_strictly_sorted_and_unique() {
        let tables: &[(&str, &[&str])] = &[
            ("RUST_KEYWORDS", RUST_KEYWORDS),
            ("RUST_TYPES", RUST_TYPES),
            ("RUST_BUILTINS", RUST_BUILTINS),
            ("WGSL_KEYWORDS", WGSL_KEYWORDS),
            ("WGSL_TYPES", WGSL_TYPES),
            ("WGSL_BUILTINS", WGSL_BUILTINS),
            ("CPP_KEYWORDS", CPP_KEYWORDS),
            ("CPP_TYPES", CPP_TYPES),
            ("GLSL_KEYWORDS", GLSL_KEYWORDS),
            ("GLSL_TYPES", GLSL_TYPES),
            ("GLSL_BUILTINS", GLSL_BUILTINS),
        ];
        for (name, table) in tables {
            assert!(
                is_strictly_sorted(table),
                "table {name} is not strictly sorted in ASCII byte order"
            );
        }
    }

    #[test]
    fn language_detection_and_metadata() {
        assert_eq!(SyntaxLanguage::from_extension("rs"), SyntaxLanguage::Rust);
        assert_eq!(SyntaxLanguage::from_extension(".RS"), SyntaxLanguage::Rust);
        assert_eq!(SyntaxLanguage::from_extension("wgsl"), SyntaxLanguage::Wgsl);
        assert_eq!(SyntaxLanguage::from_extension("cpp"), SyntaxLanguage::Cpp);
        assert_eq!(SyntaxLanguage::from_extension("hpp"), SyntaxLanguage::Cpp);
        assert_eq!(SyntaxLanguage::from_extension("h"), SyntaxLanguage::Cpp);
        assert_eq!(SyntaxLanguage::from_extension("vert"), SyntaxLanguage::Glsl);
        assert_eq!(SyntaxLanguage::from_extension("frag"), SyntaxLanguage::Glsl);
        assert_eq!(SyntaxLanguage::from_extension("comp"), SyntaxLanguage::Glsl);
        assert_eq!(SyntaxLanguage::from_extension("json"), SyntaxLanguage::Json);
        assert_eq!(SyntaxLanguage::from_extension("toml"), SyntaxLanguage::Toml);
        assert_eq!(SyntaxLanguage::from_extension("ini"), SyntaxLanguage::Ini);
        assert_eq!(SyntaxLanguage::from_extension("cfg"), SyntaxLanguage::Ini);
        assert_eq!(SyntaxLanguage::from_extension("txt"), SyntaxLanguage::Plain);
        assert_eq!(SyntaxLanguage::from_extension(""), SyntaxLanguage::Plain);

        assert_eq!(
            SyntaxLanguage::from_filename("src/port/draw_text_syntax.rs"),
            SyntaxLanguage::Rust
        );
        assert_eq!(
            SyntaxLanguage::from_filename(r"C:\shaders\main.wgsl"),
            SyntaxLanguage::Wgsl
        );
        assert_eq!(
            SyntaxLanguage::from_filename("Cargo.lock"),
            SyntaxLanguage::Toml
        );
        assert_eq!(
            SyntaxLanguage::from_filename(".editorconfig"),
            SyntaxLanguage::Ini
        );
        assert_eq!(
            SyntaxLanguage::from_filename("README"),
            SyntaxLanguage::Plain
        );
        assert_eq!(
            SyntaxLanguage::from_filename(".gitignore"),
            SyntaxLanguage::Plain
        );

        assert!(SyntaxLanguage::Rust.supports_nested_block_comments());
        assert!(SyntaxLanguage::Wgsl.supports_nested_block_comments());
        assert!(!SyntaxLanguage::Cpp.supports_nested_block_comments());
        assert!(!SyntaxLanguage::Glsl.supports_nested_block_comments());
        assert!(SyntaxLanguage::Rust.supports_raw_strings());
        assert!(SyntaxLanguage::Cpp.supports_raw_strings());
        assert!(SyntaxLanguage::Cpp.supports_preprocessor());
        assert!(SyntaxLanguage::Glsl.supports_preprocessor());
        assert!(SyntaxLanguage::Json.is_data_format());
        assert!(SyntaxLanguage::Toml.is_data_format());
        assert!(SyntaxLanguage::Ini.is_data_format());
        assert!(!SyntaxLanguage::Rust.is_data_format());

        for lang in SyntaxLanguage::ALL {
            assert!(!lang.name().is_empty());
            assert!(!lang.display_name().is_empty());
        }
    }

    #[test]
    fn token_kind_and_syntax_token_helpers() {
        assert!(TokenKind::Comment.is_comment());
        assert!(TokenKind::DocComment.is_comment());
        assert!(!TokenKind::String.is_comment());
        assert!(TokenKind::Number.is_literal());
        assert!(TokenKind::Boolean.is_literal());
        assert!(TokenKind::Null.is_literal());
        assert!(!TokenKind::Keyword.is_literal());
        assert!(TokenKind::Whitespace.is_trivia());
        assert!(TokenKind::Comment.is_trivia());

        for kind in TokenKind::ALL {
            assert!(!kind.name().is_empty());
        }

        let s = "hello ąę";
        let tok = SyntaxToken::new(6, s.len(), TokenKind::String);
        assert_eq!(tok.len(), 4);
        assert!(!tok.is_empty());
        assert_eq!(tok.range(), 6..10);
        assert_eq!(tok.slice(s), "ąę");
        assert_eq!(tok.shifted(10).range(), 16..20);
        assert_eq!(SyntaxToken::new(99, 100, TokenKind::Default).slice(s), "");
    }

    #[test]
    fn palette_dark_light_and_mutation() {
        let mut dark = SyntaxPalette::dark();
        let light = SyntaxPalette::light();
        let hc = SyntaxPalette::high_contrast_dark();
        assert_eq!(dark, SyntaxPalette::default());
        assert_ne!(dark.background, light.background);
        assert_ne!(dark.keyword, light.keyword);
        assert_ne!(dark.background, hc.background);

        for kind in TokenKind::ALL {
            let _ = dark.color_for(kind);
            let _ = light.color_for(kind);
            let _ = hc.color_for(kind);
        }

        let custom = Color::from_rgb(0x12, 0x34, 0x56);
        dark.set_color(TokenKind::Keyword, custom);
        assert_eq!(dark.color_for(TokenKind::Keyword), custom);
    }

    #[test]
    fn rust_keywords_types_macros_lifetimes_and_ranges() {
        let line = "pub fn foo<'a>(xs: &'a Vec<u32>) -> Result<(), &'static str> { println!(\"hi\"); }";
        let (st, toks) = tok_line(line, SyntaxLanguage::Rust, LexerState::initial());
        assert!(st.is_default());
        assert_eq!(find_tok(line, &toks, "pub"), TokenKind::Keyword);
        assert_eq!(find_tok(line, &toks, "fn"), TokenKind::Keyword);
        assert_eq!(find_tok(line, &toks, "foo"), TokenKind::Identifier);
        assert_eq!(find_tok(line, &toks, "'a"), TokenKind::Lifetime);
        assert_eq!(find_tok(line, &toks, "'static"), TokenKind::Lifetime);
        assert_eq!(find_tok(line, &toks, "Vec"), TokenKind::Type);
        assert_eq!(find_tok(line, &toks, "u32"), TokenKind::Type);
        assert_eq!(find_tok(line, &toks, "Result"), TokenKind::Type);
        assert_eq!(find_tok(line, &toks, "str"), TokenKind::Type);
        assert_eq!(find_tok(line, &toks, "->"), TokenKind::Operator);
        assert_eq!(find_tok(line, &toks, "println!"), TokenKind::Builtin);
        assert_eq!(find_tok(line, &toks, "\"hi\""), TokenKind::String);

        let range_line = "for i in 0..=10 { let x = 1.5f32; let c = 'z'; let b = b'\\n'; let r#match = 1.max(2); }";
        let (_, rtoks) = tok_line(range_line, SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(find_tok(range_line, &rtoks, "0"), TokenKind::Number);
        assert_eq!(find_tok(range_line, &rtoks, "..="), TokenKind::Operator);
        assert_eq!(find_tok(range_line, &rtoks, "10"), TokenKind::Number);
        assert_eq!(find_tok(range_line, &rtoks, "1.5f32"), TokenKind::Number);
        assert_eq!(find_tok(range_line, &rtoks, "'z'"), TokenKind::Char);
        assert_eq!(find_tok(range_line, &rtoks, "b'\\n'"), TokenKind::Char);
        assert_eq!(find_tok(range_line, &rtoks, "r#match"), TokenKind::Identifier);
        assert_eq!(find_tok(range_line, &rtoks, "1"), TokenKind::Number);
        assert_eq!(find_tok(range_line, &rtoks, "max"), TokenKind::Identifier);
    }

    #[test]
    fn rust_attributes_doc_comments_and_nested_block_comments() {
        let attr = "#[derive(Debug, Clone)]";
        let (_, atoks) = tok_line(attr, SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(atoks.len(), 1);
        assert_eq!(atoks[0].kind, TokenKind::Attribute);

        let doc = "/// Zażółć gęślą jaźń";
        let (_, dtoks) = tok_line(doc, SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(dtoks.len(), 1);
        assert_eq!(dtoks[0].kind, TokenKind::DocComment);

        // Nested doc block comment across 3 lines.
        let (s1, t1) = tok_line("/** outer /* inner", SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(s1.comment_depth(), 2);
        assert!(s1.in_comment());
        assert_eq!(t1[0].kind, TokenKind::DocComment);

        let (s2, t2) = tok_line("still inner */ still outer", SyntaxLanguage::Rust, s1);
        assert_eq!(s2.comment_depth(), 1);
        assert_eq!(t2[0].kind, TokenKind::DocComment);

        let (s3, t3) = tok_line("end */ let x = 1;", SyntaxLanguage::Rust, s2);
        assert!(s3.is_default());
        assert_eq!(t3[0].kind, TokenKind::DocComment);
        assert_eq!(find_tok("end */ let x = 1;", &t3, "let"), TokenKind::Keyword);
        assert_eq!(find_tok("end */ let x = 1;", &t3, "1"), TokenKind::Number);

        // Empty `/**/` is a regular comment, not a doc comment.
        let (s_empty, t_empty) = tok_line("/**/", SyntaxLanguage::Rust, LexerState::initial());
        assert!(s_empty.is_default());
        assert_eq!(t_empty[0].kind, TokenKind::Comment);
    }

    #[test]
    fn rust_raw_and_multiline_strings() {
        let (s1, t1) = tok_line("let s = r##\"line 1 \"#", SyntaxLanguage::Rust, LexerState::initial());
        assert!(s1.in_string());
        assert_eq!(find_tok("let s = r##\"line 1 \"#", &t1, "r##\"line 1 \"#"), TokenKind::String);

        let (s2, t2) = tok_line("line 2 \"##; let n = 0xFF_u32;", SyntaxLanguage::Rust, s1);
        assert!(s2.is_default());
        assert_eq!(find_tok("line 2 \"##; let n = 0xFF_u32;", &t2, "line 2 \"##"), TokenKind::String);
        assert_eq!(find_tok("line 2 \"##; let n = 0xFF_u32;", &t2, "0xFF_u32"), TokenKind::Number);

        // Byte raw string & C string.
        let (_, bt) = tok_line("let a = br#\"abc\"#; let c = c\"nul\";", SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(find_tok("let a = br#\"abc\"#; let c = c\"nul\";", &bt, "br#\"abc\"#"), TokenKind::String);
        assert_eq!(find_tok("let a = br#\"abc\"#; let c = c\"nul\";", &bt, "c\"nul\""), TokenKind::String);

        // Normal multiline string.
        let (m1, mt1) = tok_line("let m = \"hello", SyntaxLanguage::Rust, LexerState::initial());
        assert!(m1.in_string());
        assert_eq!(mt1.last().unwrap().kind, TokenKind::String);
        let (m2, mt2) = tok_line("world\";", SyntaxLanguage::Rust, m1);
        assert!(m2.is_default());
        assert_eq!(mt2[0].kind, TokenKind::String);
    }

    #[test]
    fn rust_numbers_and_operators() {
        let line = "let a = 0b1010_0101u8; let b = 0o755; let c = 1.25e-3_f64;";
        let (_, toks) = tok_line(line, SyntaxLanguage::Rust, LexerState::initial());
        assert_eq!(find_tok(line, &toks, "0b1010_0101u8"), TokenKind::Number);
        assert_eq!(find_tok(line, &toks, "0o755"), TokenKind::Number);
        assert_eq!(find_tok(line, &toks, "1.25e-3_f64"), TokenKind::Number);
    }

    #[test]
    fn wgsl_shader_and_nested_comments() {
        let l1 = "@group(0) @binding(0) var tex: texture_2d<f32>;";
        let (_, t1) = tok_line(l1, SyntaxLanguage::Wgsl, LexerState::initial());
        assert_eq!(find_tok(l1, &t1, "@group"), TokenKind::Attribute);
        assert_eq!(find_tok(l1, &t1, "@binding"), TokenKind::Attribute);
        assert_eq!(find_tok(l1, &t1, "var"), TokenKind::Keyword);
        assert_eq!(find_tok(l1, &t1, "texture_2d"), TokenKind::Type);
        assert_eq!(find_tok(l1, &t1, "f32"), TokenKind::Type);

        let l2 = "@fragment fn main(@location(0) uv: vec2f) -> @location(0) vec4f { return vec4f(sin(uv.x), 1.0f, 0.5h, 1u); }";
        let (_, t2) = tok_line(l2, SyntaxLanguage::Wgsl, LexerState::initial());
        assert_eq!(find_tok(l2, &t2, "@fragment"), TokenKind::Attribute);
        assert_eq!(find_tok(l2, &t2, "fn"), TokenKind::Keyword);
        assert_eq!(find_tok(l2, &t2, "vec2f"), TokenKind::Type);
        assert_eq!(find_tok(l2, &t2, "vec4f"), TokenKind::Type);
        assert_eq!(find_tok(l2, &t2, "sin"), TokenKind::Builtin);
        assert_eq!(find_tok(l2, &t2, "1.0f"), TokenKind::Number);
        assert_eq!(find_tok(l2, &t2, "0.5h"), TokenKind::Number);
        assert_eq!(find_tok(l2, &t2, "1u"), TokenKind::Number);

        let (cs1, _) = tok_line("/* a /* b */", SyntaxLanguage::Wgsl, LexerState::initial());
        assert_eq!(cs1.comment_depth(), 1);
        let (cs2, _) = tok_line("still comment */", SyntaxLanguage::Wgsl, cs1);
        assert!(cs2.is_default());
    }

    #[test]
    fn cpp_preprocessor_raw_strings_and_features() {
        let (p1, pt1) = tok_line("  #define FOO(x) \\", SyntaxLanguage::Cpp, LexerState::initial());
        assert!(p1.in_preprocessor());
        assert_eq!(pt1[1].kind, TokenKind::Preprocessor);
        let (p2, pt2) = tok_line("    ((x) + 1) // trailing", SyntaxLanguage::Cpp, p1);
        assert!(p2.is_default());
        assert_eq!(pt2[0].kind, TokenKind::Preprocessor);
        assert_eq!(pt2[1].kind, TokenKind::Comment);

        // C++11 raw string with custom delimiter spanning lines.
        let (r1, rt1) = tok_line("auto s = R\"END(hello )not_end\"", SyntaxLanguage::Cpp, LexerState::initial());
        assert!(r1.in_string());
        assert_eq!(rt1.last().unwrap().kind, TokenKind::String);
        let (r2, rt2) = tok_line("world )END\"; nullptr;", SyntaxLanguage::Cpp, r1);
        assert!(r2.is_default());
        assert_eq!(rt2[0].kind, TokenKind::String);
        assert_eq!(find_tok("world )END\"; nullptr;", &rt2, "nullptr"), TokenKind::Null);

        let line = "constexpr size_t N = 1'000'000ULL; auto cmp = a <=> b; auto p = u8\"ok\";";
        let (_, toks) = tok_line(line, SyntaxLanguage::Cpp, LexerState::initial());
        assert_eq!(find_tok(line, &toks, "constexpr"), TokenKind::Keyword);
        assert_eq!(find_tok(line, &toks, "size_t"), TokenKind::Type);
        assert_eq!(find_tok(line, &toks, "1'000'000ULL"), TokenKind::Number);
        assert_eq!(find_tok(line, &toks, "<=>"), TokenKind::Operator);
        assert_eq!(find_tok(line, &toks, "u8\"ok\""), TokenKind::String);

        // Block comments do NOT nest in C++.
        let (cb, _) = tok_line("/* outer /* inner */", SyntaxLanguage::Cpp, LexerState::initial());
        assert!(cb.is_default());

        // Empty-delimiter raw string `R"(...)"`.
        let (re, ret) = tok_line("auto e = R\"(plain)\";", SyntaxLanguage::Cpp, LexerState::initial());
        assert!(re.is_default());
        assert_eq!(find_tok("auto e = R\"(plain)\";", &ret, "R\"(plain)\""), TokenKind::String);
    }

    #[test]
    fn glsl_directives_types_and_builtins() {
        let l1 = "#version 450 core";
        let (_, t1) = tok_line(l1, SyntaxLanguage::Glsl, LexerState::initial());
        assert_eq!(t1[0].kind, TokenKind::Preprocessor);

        let l2 = "layout(location = 0) in vec3 a_pos; uniform sampler2D u_tex;";
        let (_, t2) = tok_line(l2, SyntaxLanguage::Glsl, LexerState::initial());
        assert_eq!(find_tok(l2, &t2, "layout"), TokenKind::Keyword);
        assert_eq!(find_tok(l2, &t2, "in"), TokenKind::Keyword);
        assert_eq!(find_tok(l2, &t2, "vec3"), TokenKind::Type);
        assert_eq!(find_tok(l2, &t2, "uniform"), TokenKind::Keyword);
        assert_eq!(find_tok(l2, &t2, "sampler2D"), TokenKind::Type);

        let l3 = "void main() { gl_Position = vec4(texture(u_tex, uv).rgb, 1.0); }";
        let (_, t3) = tok_line(l3, SyntaxLanguage::Glsl, LexerState::initial());
        assert_eq!(find_tok(l3, &t3, "gl_Position"), TokenKind::Builtin);
        assert_eq!(find_tok(l3, &t3, "texture"), TokenKind::Builtin);
        assert_eq!(find_tok(l3, &t3, "vec4"), TokenKind::Type);
    }

    #[test]
    fn json_keys_values_and_errors() {
        let line = r#"{"name": "rimgui", "count": -42, "pi": 3.14e+0, "ok": true, "err": null}"#;
        let (_, toks) = tok_line(line, SyntaxLanguage::Json, LexerState::initial());
        assert_eq!(find_tok(line, &toks, "\"name\""), TokenKind::Key);
        assert_eq!(find_tok(line, &toks, "\"rimgui\""), TokenKind::String);
        assert_eq!(find_tok(line, &toks, "\"count\""), TokenKind::Key);
        assert_eq!(find_tok(line, &toks, "-42"), TokenKind::Number);
        assert_eq!(find_tok(line, &toks, "3.14e+0"), TokenKind::Number);
        assert_eq!(find_tok(line, &toks, "true"), TokenKind::Boolean);
        assert_eq!(find_tok(line, &toks, "null"), TokenKind::Null);

        let bad = r#"{"unclosed: 123"#;
        let (_, btoks) = tok_line(bad, SyntaxLanguage::Json, LexerState::initial());
        assert!(btoks.iter().any(|t| t.kind == TokenKind::Error));
    }

    #[test]
    fn toml_sections_multiline_strings_and_arrays() {
        let doc = "\
[package]
name = \"rimgui\"
version = '0.1.0'
enabled = true
released = 2026-12-19T14:30:00Z
notes = \"\"\"
line inside multiline
\"\"\"
tags = [
  \"ui\",
  \"[not_a_section]\",
]
limit = +inf
[[bin]]
path = \"src/main.rs\" # comment
";
        let mut by_line: Vec<(String, Vec<SyntaxToken>)> = Vec::new();
        let res = highlight_document(doc, SyntaxLanguage::Toml, |idx, line, tok| {
            if idx == by_line.len() {
                by_line.push((line.to_string(), Vec::new()));
            }
            by_line[idx].1.push(tok);
        });
        assert!(res.final_state.is_default());
        assert_eq!(res.line_count, 15);
        assert_eq!(by_line[0].1[0].kind, TokenKind::Section);
        assert_eq!(find_tok(&by_line[1].0, &by_line[1].1, "name"), TokenKind::Key);
        assert_eq!(find_tok(&by_line[1].0, &by_line[1].1, "\"rimgui\""), TokenKind::String);
        assert_eq!(find_tok(&by_line[2].0, &by_line[2].1, "'0.1.0'"), TokenKind::String);
        assert_eq!(find_tok(&by_line[3].0, &by_line[3].1, "true"), TokenKind::Boolean);
        assert_eq!(
            find_tok(&by_line[4].0, &by_line[4].1, "2026-12-19T14:30:00Z"),
            TokenKind::Number
        );
        assert_eq!(by_line[6].1[0].kind, TokenKind::String);
        // Inside multiline array, quoted string must NOT become a Section token.
        assert_eq!(
            find_tok(&by_line[10].0, &by_line[10].1, "\"[not_a_section]\""),
            TokenKind::String
        );
        assert_eq!(find_tok(&by_line[12].0, &by_line[12].1, "+inf"), TokenKind::Number);
        assert_eq!(by_line[13].1[0].kind, TokenKind::Section);
        assert_eq!(find_tok(&by_line[14].0, &by_line[14].1, "# comment"), TokenKind::Comment);
    }

    #[test]
    fn ini_sections_keys_values_and_comments() {
        let (_, s) = tok_line("[window]", SyntaxLanguage::Ini, LexerState::initial());
        assert_eq!(s[0].kind, TokenKind::Section);

        let line = "fullscreen = yes ; enable fullscreen";
        let (_, t) = tok_line(line, SyntaxLanguage::Ini, LexerState::initial());
        assert_eq!(find_tok(line, &t, "fullscreen"), TokenKind::Key);
        assert_eq!(find_tok(line, &t, "="), TokenKind::Operator);
        assert_eq!(find_tok(line, &t, "yes"), TokenKind::Boolean);
        assert_eq!(find_tok(line, &t, "; enable fullscreen"), TokenKind::Comment);

        let line2 = "scale: 1.5";
        let (_, t2) = tok_line(line2, SyntaxLanguage::Ini, LexerState::initial());
        assert_eq!(find_tok(line2, &t2, "scale"), TokenKind::Key);
        assert_eq!(find_tok(line2, &t2, ":"), TokenKind::Operator);
        assert_eq!(find_tok(line2, &t2, "1.5"), TokenKind::Number);
    }

    #[test]
    fn zero_alloc_truncation_keeps_exact_next_state() {
        let mut small = [SyntaxToken::default(); 2];
        let res = tokenize_line(
            "let x = /* open block comment",
            SyntaxLanguage::Rust,
            LexerState::initial(),
            &mut small,
        );
        assert!(res.truncated);
        assert_eq!(res.count, 2);
        assert!(res.next_state.in_comment());
        assert_eq!(res.next_state.comment_depth(), 1);
    }

    #[test]
    fn highlight_document_into_range_and_colors() {
        let doc = "/* start\r\nmiddle\nend */ let x = 42;\rplain";
        let mut buf = [SyntaxToken::default(); 64];
        let res = highlight_document_into(doc, SyntaxLanguage::Rust, &mut buf);
        assert!(!res.truncated);
        assert_eq!(res.line_count, 4);
        assert!(res.final_state.is_default());
        for tok in &buf[..res.token_count] {
            assert!(doc.is_char_boundary(tok.start) && doc.is_char_boundary(tok.end));
        }

        // Incremental range highlighting yields identical tokens for line 2.
        let mut range_toks = Vec::new();
        highlight_document_range(doc, SyntaxLanguage::Rust, LexerState::initial(), 2, 3, |i, t| {
            assert_eq!(i, 2);
            range_toks.push(t);
        });
        assert_eq!(range_toks[0].kind, TokenKind::Comment);
        assert_eq!(find_tok("end */ let x = 42;", &range_toks, "let"), TokenKind::Keyword);
        assert_eq!(find_tok("end */ let x = 42;", &range_toks, "42"), TokenKind::Number);

        // Palette color callback resolves spans cleanly.
        let palette = SyntaxPalette::dark();
        let mut spans = Vec::new();
        highlight_line_colors("fn main()", SyntaxLanguage::Rust, LexerState::initial(), &palette, |s, c| {
            spans.push((s, c));
        });
        assert_eq!(spans[0], ("fn", palette.keyword));
        assert_eq!(spans[2], ("main", palette.identifier));
    }

    #[test]
    fn plain_text_and_adversarial_inputs() {
        let (st, toks) = tok_line("hello 🌍 zażółć", SyntaxLanguage::Plain, LexerState::initial());
        assert!(st.is_default());
        assert_eq!(toks.len(), 1);
        assert_eq!(toks[0].kind, TokenKind::Default);

        // Empty line preserves block comments and clears line continuations.
        let (cs, ct) = tok_line("", SyntaxLanguage::Rust, LexerState {
            context: BlockContext::BlockComment { depth: 1, is_doc: false },
            bracket_depth: 0,
        });
        assert!(ct.is_empty());
        assert!(cs.in_comment());

        let (ls, _) = tok_line("", SyntaxLanguage::Cpp, LexerState {
            context: BlockContext::CppLineContinuePreproc,
            bracket_depth: 0,
        });
        assert!(ls.is_default());

        // Malformed / unclosed constructs never panic and always maintain valid UTF-8 spans.
        let inputs = [
            "\"",
            "'",
            "r###\"unclosed",
            "R\"TOO_LONG_DELIMITER_123456(body)\"",
            "/* /* /*",
            "#include <foo",
            "\\",
            "[[unclosed",
            "[unclosed",
            "\"\"\"unclosed",
            "'''unclosed",
            "ąęćłńóśźż日本語",
        ];
        for lang in SyntaxLanguage::ALL {
            for input in inputs {
                let _ = tok_line(input, lang, LexerState::initial());
            }
        }
    }
}

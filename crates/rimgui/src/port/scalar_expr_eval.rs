// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Safe recursive-descent math expression evaluator for numeric UI inputs.
//!
//! Designed for text-based numeric widgets (`InputFloat`, `InputInt`, `DragFloat`,
//! property inspectors) so users can type expressions such as `"1920 / 2"`,
//! `"0xFF / 255"`, `"sin(rad(45)) * radius"`, or `"clamp(val * 1.5, 0, 100)"`.
//!
//! # Grammar
//!
//! ```text
//! expr     := add
//! add      := mul ( ('+' | '-') mul )*
//! mul      := unary ( ('*' | '/' | '%') unary )*
//! unary    := ('+' | '-') unary | power
//! power    := primary ( '^' unary )?
//! primary  := NUMBER
//!           | IDENT
//!           | IDENT '(' arg_list? ')'
//!           | '(' expr ')'
//! arg_list := expr ( ',' expr )*
//! ```
//!
//! Exponentiation (`^`) is right-associative and binds tighter than unary
//! sign operators, matching standard mathematical notation:
//! - `2^3^2 == 2^(3^2) == 512`
//! - `-2^2 == -(2^2) == -4`
//! - `(-2)^2 == 4`
//! - `2^-3 == 2^(-3) == 0.125`
//!
//! # Supported literals
//!
//! - Decimal integers and floats: `42`, `3.14`, `.5`, `5.`, `1_000.25_5`
//! - Scientific notation: `1e-3`, `1E+3`, `2.5e4`, `.5e-2`, `5.e2`
//! - Hexadecimal integers: `0xFF`, `0X1A_2B`
//! - Binary integers: `0b1010`, `0B1111_0000`
//! - Octal integers: `0o77`, `0O7_5_5`
//!
//! # Built-in constants & functions
//!
//! Constants (custom variables in [`ExprEnv`] take precedence):
//! `pi`, `e`, `tau` (matched ASCII case-insensitively as fallback).
//!
//! Functions (matched ASCII case-insensitively):
//! - Unary: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `abs`,
//!   `floor`, `ceil`, `round`, `ln`, `log10`, `rad`, `deg`
//! - Binary: `min`, `max`, `pow`
//! - Ternary: `clamp`, `lerp`

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::f64::consts::{E, PI, TAU};
use std::fmt;

// ---------------------------------------------------------------------------
// Limits and metadata tables
// ---------------------------------------------------------------------------

/// Default maximum parser/evaluator recursion depth.
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// Default maximum number of tokens accepted from a single input string.
pub const DEFAULT_MAX_TOKENS: usize = 4_096;

/// Default maximum input length in bytes.
pub const DEFAULT_MAX_INPUT_BYTES: usize = 16_384;

/// Built-in mathematical constants available in every [`ExprEnv`].
pub const BUILTIN_CONSTANTS: &[(&str, f64)] = &[("pi", PI), ("e", E), ("tau", TAU)];

/// Metadata describing a built-in function (useful for UI help or autocomplete).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinFunctionInfo {
    /// Canonical lowercase function name.
    pub name: &'static str,
    /// Exact required argument count.
    pub arity: usize,
    /// Parameter signature suitable for UI hints.
    pub signature: &'static str,
    /// Short one-line description.
    pub description: &'static str,
}

/// Complete table of built-in functions supported by the evaluator.
pub const BUILTIN_FUNCTIONS: &[BuiltinFunctionInfo] = &[
    BuiltinFunctionInfo {
        name: "sin",
        arity: 1,
        signature: "sin(x)",
        description: "Sine of x (radians)",
    },
    BuiltinFunctionInfo {
        name: "cos",
        arity: 1,
        signature: "cos(x)",
        description: "Cosine of x (radians)",
    },
    BuiltinFunctionInfo {
        name: "tan",
        arity: 1,
        signature: "tan(x)",
        description: "Tangent of x (radians)",
    },
    BuiltinFunctionInfo {
        name: "asin",
        arity: 1,
        signature: "asin(x)",
        description: "Inverse sine of x in [-1, 1] (radians)",
    },
    BuiltinFunctionInfo {
        name: "acos",
        arity: 1,
        signature: "acos(x)",
        description: "Inverse cosine of x in [-1, 1] (radians)",
    },
    BuiltinFunctionInfo {
        name: "atan",
        arity: 1,
        signature: "atan(x)",
        description: "Inverse tangent of x (radians)",
    },
    BuiltinFunctionInfo {
        name: "sqrt",
        arity: 1,
        signature: "sqrt(x)",
        description: "Principal square root of x >= 0",
    },
    BuiltinFunctionInfo {
        name: "abs",
        arity: 1,
        signature: "abs(x)",
        description: "Absolute value of x",
    },
    BuiltinFunctionInfo {
        name: "floor",
        arity: 1,
        signature: "floor(x)",
        description: "Largest integer <= x",
    },
    BuiltinFunctionInfo {
        name: "ceil",
        arity: 1,
        signature: "ceil(x)",
        description: "Smallest integer >= x",
    },
    BuiltinFunctionInfo {
        name: "round",
        arity: 1,
        signature: "round(x)",
        description: "Nearest integer (half away from zero)",
    },
    BuiltinFunctionInfo {
        name: "ln",
        arity: 1,
        signature: "ln(x)",
        description: "Natural logarithm of x > 0",
    },
    BuiltinFunctionInfo {
        name: "log10",
        arity: 1,
        signature: "log10(x)",
        description: "Base-10 logarithm of x > 0",
    },
    BuiltinFunctionInfo {
        name: "rad",
        arity: 1,
        signature: "rad(deg)",
        description: "Converts degrees to radians",
    },
    BuiltinFunctionInfo {
        name: "deg",
        arity: 1,
        signature: "deg(rad)",
        description: "Converts radians to degrees",
    },
    BuiltinFunctionInfo {
        name: "min",
        arity: 2,
        signature: "min(a, b)",
        description: "Smaller of a and b",
    },
    BuiltinFunctionInfo {
        name: "max",
        arity: 2,
        signature: "max(a, b)",
        description: "Larger of a and b",
    },
    BuiltinFunctionInfo {
        name: "pow",
        arity: 2,
        signature: "pow(base, exp)",
        description: "Raises base to the power exp",
    },
    BuiltinFunctionInfo {
        name: "clamp",
        arity: 3,
        signature: "clamp(x, lo, hi)",
        description: "Clamps x to [lo, hi] (requires lo <= hi)",
    },
    BuiltinFunctionInfo {
        name: "lerp",
        arity: 3,
        signature: "lerp(a, b, t)",
        description: "Linear interpolation between a and b by t",
    },
];

// ---------------------------------------------------------------------------
// Source spans & tokens
// ---------------------------------------------------------------------------

/// Half-open byte span `[start, end)` inside the source expression string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ExprSpan {
    /// Starting byte offset (inclusive).
    pub start: usize,
    /// Ending byte offset (exclusive).
    pub end: usize,
}

impl ExprSpan {
    /// Creates a new byte span.
    #[inline]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Length of the span in bytes.
    #[inline]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if the span covers zero bytes.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Returns the substring covered by this span, if valid UTF-8 boundaries.
    #[inline]
    pub fn slice<'a>(self, source: &'a str) -> Option<&'a str> {
        source.get(self.start..self.end)
    }
}

/// Lexical token produced while scanning a math expression.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprToken {
    /// Numeric literal (decimal, scientific, hex, binary, or octal) stored as `f64`.
    Number(f64),
    /// Identifier representing a variable, constant, or function name.
    Ident(String),
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `^`
    Caret,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `,`
    Comma,
    /// Synthetic end-of-input marker.
    Eof,
}

impl ExprToken {
    /// Human-readable category label for diagnostics.
    #[inline]
    pub const fn describe(&self) -> &'static str {
        match self {
            Self::Number(_) => "number",
            Self::Ident(_) => "identifier",
            Self::Plus => "'+'",
            Self::Minus => "'-'",
            Self::Star => "'*'",
            Self::Slash => "'/'",
            Self::Percent => "'%'",
            Self::Caret => "'^'",
            Self::LParen => "'('",
            Self::RParen => "')'",
            Self::Comma => "','",
            Self::Eof => "end of input",
        }
    }

    /// Returns `true` if this token is a binary operator (`+ - * / % ^`).
    #[inline]
    pub const fn is_binary_op(&self) -> bool {
        matches!(
            self,
            Self::Plus | Self::Minus | Self::Star | Self::Slash | Self::Percent | Self::Caret
        )
    }

    /// Returns `true` if this token is `+` or `-`.
    #[inline]
    pub const fn is_additive_op(&self) -> bool {
        matches!(self, Self::Plus | Self::Minus)
    }

    /// Returns `true` if this token is `*`, `/`, or `%`.
    #[inline]
    pub const fn is_multiplicative_op(&self) -> bool {
        matches!(self, Self::Star | Self::Slash | Self::Percent)
    }

    /// Returns `true` if this token can act as a unary prefix operator (`+` or `-`).
    #[inline]
    pub const fn is_unary_op(&self) -> bool {
        matches!(self, Self::Plus | Self::Minus)
    }

    /// Returns `true` if this token is [`ExprToken::Number`].
    #[inline]
    pub const fn is_number(&self) -> bool {
        matches!(self, Self::Number(_))
    }

    /// Returns `true` if this token is [`ExprToken::Ident`].
    #[inline]
    pub const fn is_ident(&self) -> bool {
        matches!(self, Self::Ident(_))
    }

    /// Extracts the numeric value if this token is [`ExprToken::Number`].
    #[inline]
    pub const fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    /// Extracts the identifier text if this token is [`ExprToken::Ident`].
    #[inline]
    pub fn as_ident(&self) -> Option<&str> {
        match self {
            Self::Ident(name) => Some(name.as_str()),
            _ => None,
        }
    }
}

impl fmt::Display for ExprToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(v) => write!(f, "{v}"),
            Self::Ident(name) => write!(f, "{name}"),
            Self::Plus => f.write_str("+"),
            Self::Minus => f.write_str("-"),
            Self::Star => f.write_str("*"),
            Self::Slash => f.write_str("/"),
            Self::Percent => f.write_str("%"),
            Self::Caret => f.write_str("^"),
            Self::LParen => f.write_str("("),
            Self::RParen => f.write_str(")"),
            Self::Comma => f.write_str(","),
            Self::Eof => f.write_str("<eof>"),
        }
    }
}

/// Token paired with its byte [`ExprSpan`] in the source string.
#[derive(Clone, Debug, PartialEq)]
pub struct SpannedToken {
    /// Lexical token.
    pub token: ExprToken,
    /// Byte span in the original input.
    pub span: ExprSpan,
}

impl SpannedToken {
    /// Creates a new spanned token.
    #[inline]
    pub const fn new(token: ExprToken, span: ExprSpan) -> Self {
        Self { token, span }
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error returned while lexing, parsing, or evaluating a math expression.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprError {
    /// Input was empty or contained only whitespace.
    EmptyExpression,
    /// Input exceeded the configured byte length limit.
    InputTooLong { len: usize, max: usize },
    /// Token count exceeded the configured limit.
    TooManyTokens { max: usize },
    /// Encountered a character that cannot start any valid token.
    UnexpectedChar { ch: char, offset: usize },
    /// Malformed decimal numeric literal.
    InvalidNumber { literal: String, offset: usize },
    /// Malformed hexadecimal integer literal (`0x...`).
    InvalidHexLiteral { literal: String, offset: usize },
    /// Malformed binary integer literal (`0b...`).
    InvalidBinaryLiteral { literal: String, offset: usize },
    /// Malformed octal integer literal (`0o...`).
    InvalidOctalLiteral { literal: String, offset: usize },
    /// Malformed scientific notation exponent (`e`/`E`).
    InvalidExponent { literal: String, offset: usize },
    /// Numeric literal overflowed representable finite bounds.
    NumberOverflow { literal: String, offset: usize },
    /// Encountered an unexpected token where another construct was expected.
    UnexpectedToken {
        found: ExprToken,
        expected: &'static str,
        offset: usize,
    },
    /// Reached end of input before completing the current construct.
    UnexpectedEof {
        expected: &'static str,
        offset: usize,
    },
    /// Opening `(` had no matching `)`.
    UnclosedParen { open_offset: usize },
    /// Encountered `)` without a matching `(`.
    ExtraClosingParen { offset: usize },
    /// Referenced variable or constant was not found in the environment.
    UnknownVariable { name: String, offset: usize },
    /// Called a function name that is not built in.
    UnknownFunction { name: String, offset: usize },
    /// Called a built-in function with the wrong number of arguments.
    WrongArity {
        name: String,
        expected: usize,
        got: usize,
        offset: usize,
    },
    /// Missing expression inside a function argument list (e.g. `min(1, )`).
    EmptyArgument { name: String, offset: usize },
    /// Unconsumed tokens remained after parsing a complete expression.
    TrailingTokens { found: ExprToken, offset: usize },
    /// Nesting depth exceeded the configured safety limit.
    MaxDepthExceeded { max_depth: usize, offset: usize },
    /// Division by zero when non-finite results are disallowed.
    DivisionByZero { offset: usize },
    /// Modulo/remainder by zero when non-finite results are disallowed.
    ModuloByZero { offset: usize },
    /// Function or operator received an argument outside its real domain.
    DomainError {
        function: &'static str,
        detail: &'static str,
        offset: usize,
    },
    /// Intermediate or final evaluation produced `NaN` or infinity.
    NonFiniteResult { detail: &'static str, offset: usize },
}

impl ExprError {
    /// Byte offset inside the input string associated with this error.
    #[inline]
    pub const fn offset(&self) -> usize {
        match self {
            Self::EmptyExpression | Self::InputTooLong { .. } | Self::TooManyTokens { .. } => 0,
            Self::UnexpectedChar { offset, .. }
            | Self::InvalidNumber { offset, .. }
            | Self::InvalidHexLiteral { offset, .. }
            | Self::InvalidBinaryLiteral { offset, .. }
            | Self::InvalidOctalLiteral { offset, .. }
            | Self::InvalidExponent { offset, .. }
            | Self::NumberOverflow { offset, .. }
            | Self::UnexpectedToken { offset, .. }
            | Self::UnexpectedEof { offset, .. }
            | Self::ExtraClosingParen { offset }
            | Self::UnknownVariable { offset, .. }
            | Self::UnknownFunction { offset, .. }
            | Self::WrongArity { offset, .. }
            | Self::EmptyArgument { offset, .. }
            | Self::TrailingTokens { offset, .. }
            | Self::MaxDepthExceeded { offset, .. }
            | Self::DivisionByZero { offset }
            | Self::ModuloByZero { offset }
            | Self::DomainError { offset, .. }
            | Self::NonFiniteResult { offset, .. } => *offset,
            Self::UnclosedParen { open_offset } => *open_offset,
        }
    }

    /// Returns `true` for mathematical domain, division-by-zero, or non-finite errors.
    #[inline]
    pub const fn is_domain_error(&self) -> bool {
        matches!(
            self,
            Self::DivisionByZero { .. }
                | Self::ModuloByZero { .. }
                | Self::DomainError { .. }
                | Self::NonFiniteResult { .. }
        )
    }

    /// Returns `true` for lexical or grammar syntax errors.
    #[inline]
    pub const fn is_syntax_error(&self) -> bool {
        matches!(
            self,
            Self::EmptyExpression
                | Self::UnexpectedChar { .. }
                | Self::InvalidNumber { .. }
                | Self::InvalidHexLiteral { .. }
                | Self::InvalidBinaryLiteral { .. }
                | Self::InvalidOctalLiteral { .. }
                | Self::InvalidExponent { .. }
                | Self::NumberOverflow { .. }
                | Self::UnexpectedToken { .. }
                | Self::UnexpectedEof { .. }
                | Self::UnclosedParen { .. }
                | Self::ExtraClosingParen { .. }
                | Self::EmptyArgument { .. }
                | Self::TrailingTokens { .. }
        )
    }

    /// Returns `true` for safety resource-limit errors.
    #[inline]
    pub const fn is_limit_error(&self) -> bool {
        matches!(
            self,
            Self::InputTooLong { .. } | Self::TooManyTokens { .. } | Self::MaxDepthExceeded { .. }
        )
    }

    /// Formats the error together with the source line and a caret marker.
    ///
    /// Safely handles multi-byte UTF-8 input by counting Unicode scalar values
    /// up to the clamped error byte offset.
    pub fn format_with_source(&self, source: &str) -> String {
        let clamped = clamp_to_char_boundary(source, self.offset());
        let col = source[..clamped].chars().count();
        let caret = " ".repeat(col);
        format!("{self}\n  {source}\n  {caret}^")
    }
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExpression => f.write_str("expression is empty"),
            Self::InputTooLong { len, max } => {
                write!(f, "expression length ({len} bytes) exceeds limit of {max}")
            }
            Self::TooManyTokens { max } => {
                write!(f, "expression exceeds maximum token count of {max}")
            }
            Self::UnexpectedChar { ch, offset } => {
                write!(f, "unexpected character '{ch}' at byte {offset}")
            }
            Self::InvalidNumber { literal, offset } => {
                write!(f, "invalid number '{literal}' at byte {offset}")
            }
            Self::InvalidHexLiteral { literal, offset } => {
                write!(f, "invalid hex literal '{literal}' at byte {offset}")
            }
            Self::InvalidBinaryLiteral { literal, offset } => {
                write!(f, "invalid binary literal '{literal}' at byte {offset}")
            }
            Self::InvalidOctalLiteral { literal, offset } => {
                write!(f, "invalid octal literal '{literal}' at byte {offset}")
            }
            Self::InvalidExponent { literal, offset } => {
                write!(f, "invalid scientific exponent '{literal}' at byte {offset}")
            }
            Self::NumberOverflow { literal, offset } => {
                write!(f, "number literal '{literal}' overflows at byte {offset}")
            }
            Self::UnexpectedToken {
                found,
                expected,
                offset,
            } => write!(
                f,
                "unexpected token '{found}' at byte {offset}; expected {expected}"
            ),
            Self::UnexpectedEof { expected, offset } => {
                write!(f, "unexpected end of input at byte {offset}; expected {expected}")
            }
            Self::UnclosedParen { open_offset } => {
                write!(f, "unclosed '(' opened at byte {open_offset}")
            }
            Self::ExtraClosingParen { offset } => {
                write!(f, "unexpected closing ')' at byte {offset}")
            }
            Self::UnknownVariable { name, offset } => {
                write!(f, "unknown variable '{name}' at byte {offset}")
            }
            Self::UnknownFunction { name, offset } => {
                write!(f, "unknown function '{name}' at byte {offset}")
            }
            Self::WrongArity {
                name,
                expected,
                got,
                offset,
            } => write!(
                f,
                "function '{name}' expects {expected} argument(s), got {got} at byte {offset}"
            ),
            Self::EmptyArgument { name, offset } => {
                write!(f, "empty argument in call to '{name}' at byte {offset}")
            }
            Self::TrailingTokens { found, offset } => {
                write!(f, "unexpected trailing token '{found}' at byte {offset}")
            }
            Self::MaxDepthExceeded { max_depth, offset } => write!(
                f,
                "expression nesting exceeds maximum depth of {max_depth} at byte {offset}"
            ),
            Self::DivisionByZero { offset } => {
                write!(f, "division by zero at byte {offset}")
            }
            Self::ModuloByZero { offset } => {
                write!(f, "modulo by zero at byte {offset}")
            }
            Self::DomainError {
                function,
                detail,
                offset,
            } => write!(f, "domain error in '{function}' at byte {offset}: {detail}"),
            Self::NonFiniteResult { detail, offset } => {
                write!(f, "non-finite result at byte {offset}: {detail}")
            }
        }
    }
}

impl Error for ExprError {}

#[inline]
fn clamp_to_char_boundary(s: &str, byte_offset: usize) -> usize {
    let mut idx = byte_offset.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

// ---------------------------------------------------------------------------
// Environment (built-in constants + custom variables + safety limits)
// ---------------------------------------------------------------------------

/// Evaluation environment holding custom variables, built-in constants, and limits.
///
/// Built-in constants (`pi`, `e`, `tau`) are always available and resolved
/// ASCII case-insensitively as a fallback when no exact custom variable match
/// exists. Custom variables are stored case-sensitively and can shadow built-ins.
#[derive(Clone, Debug, PartialEq)]
pub struct ExprEnv {
    vars: BTreeMap<String, f64>,
    allow_non_finite: bool,
    max_depth: usize,
    max_tokens: usize,
    max_input_bytes: usize,
}

impl Default for ExprEnv {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExprEnv {
    /// Creates a new environment with default safety limits and built-in constants.
    #[inline]
    pub const fn new() -> Self {
        Self {
            vars: BTreeMap::new(),
            allow_non_finite: false,
            max_depth: DEFAULT_MAX_DEPTH,
            max_tokens: DEFAULT_MAX_TOKENS,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
        }
    }

    /// Builder helper to bind or replace a custom variable.
    #[inline]
    pub fn with_var(mut self, name: impl Into<String>, value: f64) -> Self {
        self.vars.insert(name.into(), value);
        self
    }

    /// Sets a custom variable, returning its previous value if one existed.
    #[inline]
    pub fn set_var(&mut self, name: impl Into<String>, value: f64) -> Option<f64> {
        self.vars.insert(name.into(), value)
    }

    /// Removes a custom variable, returning its previous value if present.
    #[inline]
    pub fn remove_var(&mut self, name: &str) -> Option<f64> {
        self.vars.remove(name)
    }

    /// Resolves a variable name: exact custom variable first, then built-in constant.
    #[inline]
    pub fn get_var(&self, name: &str) -> Option<f64> {
        if let Some(&val) = self.vars.get(name) {
            return Some(val);
        }
        Self::lookup_constant(name)
    }

    /// Looks up only custom user-bound variables (exact, case-sensitive match).
    #[inline]
    pub fn get_custom_var(&self, name: &str) -> Option<f64> {
        self.vars.get(name).copied()
    }

    /// Returns `true` if `name` resolves to a custom variable or built-in constant.
    #[inline]
    pub fn has_var(&self, name: &str) -> bool {
        self.get_var(name).is_some()
    }

    /// Returns an immutable view of all custom variables.
    #[inline]
    pub const fn custom_vars(&self) -> &BTreeMap<String, f64> {
        &self.vars
    }

    /// Number of custom user-bound variables.
    #[inline]
    pub fn custom_var_count(&self) -> usize {
        self.vars.len()
    }

    /// Removes all custom user-bound variables (built-in constants remain active).
    #[inline]
    pub fn clear_vars(&mut self) {
        self.vars.clear();
    }

    /// Looks up a built-in constant (ASCII case-insensitive).
    #[inline]
    pub fn lookup_constant(name: &str) -> Option<f64> {
        for &(const_name, value) in BUILTIN_CONSTANTS {
            if name.eq_ignore_ascii_case(const_name) {
                return Some(value);
            }
        }
        None
    }

    /// Returns `true` if `name` matches a built-in constant.
    #[inline]
    pub fn is_builtin_constant(name: &str) -> bool {
        Self::lookup_constant(name).is_some()
    }

    /// Returns `true` if `name` matches a built-in function (ASCII case-insensitive).
    #[inline]
    pub fn is_builtin_function(name: &str) -> bool {
        BuiltinFunction::from_name(name).is_some()
    }

    /// Returns the slice of built-in constant `(name, value)` pairs.
    #[inline]
    pub const fn builtin_constants() -> &'static [(&'static str, f64)] {
        BUILTIN_CONSTANTS
    }

    /// Returns metadata for all supported built-in functions.
    #[inline]
    pub const fn builtin_functions() -> &'static [BuiltinFunctionInfo] {
        BUILTIN_FUNCTIONS
    }

    /// Builder helper to configure maximum nesting depth.
    #[inline]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the maximum nesting depth.
    #[inline]
    pub fn set_max_depth(&mut self, max_depth: usize) {
        self.max_depth = max_depth;
    }

    /// Returns the configured maximum nesting depth.
    #[inline]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Builder helper to configure maximum token count.
    #[inline]
    pub const fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets the maximum token count.
    #[inline]
    pub fn set_max_tokens(&mut self, max_tokens: usize) {
        self.max_tokens = max_tokens;
    }

    /// Returns the configured maximum token count.
    #[inline]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Builder helper to configure maximum input length in bytes.
    #[inline]
    pub const fn with_max_input_bytes(mut self, max_bytes: usize) -> Self {
        self.max_input_bytes = max_bytes;
        self
    }

    /// Sets the maximum input length in bytes.
    #[inline]
    pub fn set_max_input_bytes(&mut self, max_bytes: usize) {
        self.max_input_bytes = max_bytes;
    }

    /// Returns the configured maximum input length in bytes.
    #[inline]
    pub const fn max_input_bytes(&self) -> usize {
        self.max_input_bytes
    }

    /// Builder helper to allow or reject `NaN`/`inf` outcomes.
    #[inline]
    pub const fn with_allow_non_finite(mut self, allow: bool) -> Self {
        self.allow_non_finite = allow;
        self
    }

    /// Configures whether `NaN`/`inf` results and division by zero are allowed.
    #[inline]
    pub fn set_allow_non_finite(&mut self, allow: bool) {
        self.allow_non_finite = allow;
    }

    /// Returns whether non-finite results are allowed.
    #[inline]
    pub const fn allow_non_finite(&self) -> bool {
        self.allow_non_finite
    }
}

// ---------------------------------------------------------------------------
// Internal built-in function dispatch & shared arithmetic semantics
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuiltinFunction {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Round,
    Ln,
    Log10,
    Rad,
    Deg,
    Min,
    Max,
    Pow,
    Clamp,
    Lerp,
}

impl BuiltinFunction {
    fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("sin") {
            Some(Self::Sin)
        } else if name.eq_ignore_ascii_case("cos") {
            Some(Self::Cos)
        } else if name.eq_ignore_ascii_case("tan") {
            Some(Self::Tan)
        } else if name.eq_ignore_ascii_case("asin") {
            Some(Self::Asin)
        } else if name.eq_ignore_ascii_case("acos") {
            Some(Self::Acos)
        } else if name.eq_ignore_ascii_case("atan") {
            Some(Self::Atan)
        } else if name.eq_ignore_ascii_case("sqrt") {
            Some(Self::Sqrt)
        } else if name.eq_ignore_ascii_case("abs") {
            Some(Self::Abs)
        } else if name.eq_ignore_ascii_case("floor") {
            Some(Self::Floor)
        } else if name.eq_ignore_ascii_case("ceil") {
            Some(Self::Ceil)
        } else if name.eq_ignore_ascii_case("round") {
            Some(Self::Round)
        } else if name.eq_ignore_ascii_case("ln") {
            Some(Self::Ln)
        } else if name.eq_ignore_ascii_case("log10") {
            Some(Self::Log10)
        } else if name.eq_ignore_ascii_case("rad") {
            Some(Self::Rad)
        } else if name.eq_ignore_ascii_case("deg") {
            Some(Self::Deg)
        } else if name.eq_ignore_ascii_case("min") {
            Some(Self::Min)
        } else if name.eq_ignore_ascii_case("max") {
            Some(Self::Max)
        } else if name.eq_ignore_ascii_case("pow") {
            Some(Self::Pow)
        } else if name.eq_ignore_ascii_case("clamp") {
            Some(Self::Clamp)
        } else if name.eq_ignore_ascii_case("lerp") {
            Some(Self::Lerp)
        } else {
            None
        }
    }

    #[inline]
    const fn canonical_name(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
            Self::Ln => "ln",
            Self::Log10 => "log10",
            Self::Rad => "rad",
            Self::Deg => "deg",
            Self::Min => "min",
            Self::Max => "max",
            Self::Pow => "pow",
            Self::Clamp => "clamp",
            Self::Lerp => "lerp",
        }
    }

    #[inline]
    const fn arity(self) -> usize {
        match self {
            Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Asin
            | Self::Acos
            | Self::Atan
            | Self::Sqrt
            | Self::Abs
            | Self::Floor
            | Self::Ceil
            | Self::Round
            | Self::Ln
            | Self::Log10
            | Self::Rad
            | Self::Deg => 1,
            Self::Min | Self::Max | Self::Pow => 2,
            Self::Clamp | Self::Lerp => 3,
        }
    }
}

#[inline]
fn check_finite(value: f64, allow_non_finite: bool, detail: &'static str, offset: usize) -> Result<f64, ExprError> {
    if !allow_non_finite && !value.is_finite() {
        return Err(ExprError::NonFiniteResult { detail, offset });
    }
    Ok(value)
}

fn eval_power(
    base: f64,
    exp: f64,
    function: &'static str,
    offset: usize,
    allow_non_finite: bool,
) -> Result<f64, ExprError> {
    if !allow_non_finite {
        if base == 0.0 && exp < 0.0 {
            return Err(ExprError::DomainError {
                function,
                detail: "zero raised to a negative power",
                offset,
            });
        }
        let result = base.powf(exp);
        if result.is_nan() {
            return Err(ExprError::DomainError {
                function,
                detail: "negative base raised to a non-integer exponent",
                offset,
            });
        }
        return check_finite(result, false, "power overflowed", offset);
    }
    Ok(base.powf(exp))
}

fn eval_binary_op(
    op: BinaryOp,
    lhs: f64,
    rhs: f64,
    offset: usize,
    allow_non_finite: bool,
) -> Result<f64, ExprError> {
    match op {
        BinaryOp::Add => check_finite(lhs + rhs, allow_non_finite, "addition overflowed", offset),
        BinaryOp::Sub => check_finite(lhs - rhs, allow_non_finite, "subtraction overflowed", offset),
        BinaryOp::Mul => check_finite(
            lhs * rhs,
            allow_non_finite,
            "multiplication overflowed",
            offset,
        ),
        BinaryOp::Div => {
            if !allow_non_finite && rhs == 0.0 {
                return Err(ExprError::DivisionByZero { offset });
            }
            check_finite(lhs / rhs, allow_non_finite, "division produced non-finite value", offset)
        }
        BinaryOp::Rem => {
            if !allow_non_finite && rhs == 0.0 {
                return Err(ExprError::ModuloByZero { offset });
            }
            check_finite(lhs % rhs, allow_non_finite, "modulo produced non-finite value", offset)
        }
        BinaryOp::Pow => eval_power(lhs, rhs, "^", offset, allow_non_finite),
    }
}

#[inline]
fn eval_unary_op(op: UnaryOp, value: f64) -> f64 {
    match op {
        UnaryOp::Pos => value,
        UnaryOp::Neg => -value,
    }
}

fn eval_builtin_call(
    func: BuiltinFunction,
    args: &[f64],
    raw_name: &str,
    offset: usize,
    allow_non_finite: bool,
) -> Result<f64, ExprError> {
    let expected = func.arity();
    if args.len() != expected {
        return Err(ExprError::WrongArity {
            name: raw_name.to_owned(),
            expected,
            got: args.len(),
            offset,
        });
    }

    let name = func.canonical_name();
    let result = match func {
        BuiltinFunction::Sin => args[0].sin(),
        BuiltinFunction::Cos => args[0].cos(),
        BuiltinFunction::Tan => args[0].tan(),
        BuiltinFunction::Asin => {
            let x = args[0];
            if !allow_non_finite && !(-1.0..=1.0).contains(&x) {
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "argument must be in [-1, 1]",
                    offset,
                });
            }
            x.asin()
        }
        BuiltinFunction::Acos => {
            let x = args[0];
            if !allow_non_finite && !(-1.0..=1.0).contains(&x) {
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "argument must be in [-1, 1]",
                    offset,
                });
            }
            x.acos()
        }
        BuiltinFunction::Atan => args[0].atan(),
        BuiltinFunction::Sqrt => {
            let x = args[0];
            if !allow_non_finite && x < 0.0 {
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "argument must be >= 0",
                    offset,
                });
            }
            x.sqrt()
        }
        BuiltinFunction::Abs => args[0].abs(),
        BuiltinFunction::Floor => args[0].floor(),
        BuiltinFunction::Ceil => args[0].ceil(),
        BuiltinFunction::Round => args[0].round(),
        BuiltinFunction::Ln => {
            let x = args[0];
            if !allow_non_finite {
                if x == 0.0 {
                    return Err(ExprError::DomainError {
                        function: name,
                        detail: "logarithm of zero is undefined",
                        offset,
                    });
                }
                if x < 0.0 {
                    return Err(ExprError::DomainError {
                        function: name,
                        detail: "argument must be > 0",
                        offset,
                    });
                }
            }
            x.ln()
        }
        BuiltinFunction::Log10 => {
            let x = args[0];
            if !allow_non_finite {
                if x == 0.0 {
                    return Err(ExprError::DomainError {
                        function: name,
                        detail: "logarithm of zero is undefined",
                        offset,
                    });
                }
                if x < 0.0 {
                    return Err(ExprError::DomainError {
                        function: name,
                        detail: "argument must be > 0",
                        offset,
                    });
                }
            }
            x.log10()
        }
        BuiltinFunction::Rad => args[0].to_radians(),
        BuiltinFunction::Deg => args[0].to_degrees(),
        BuiltinFunction::Min => args[0].min(args[1]),
        BuiltinFunction::Max => args[0].max(args[1]),
        BuiltinFunction::Pow => return eval_power(args[0], args[1], name, offset, allow_non_finite),
        BuiltinFunction::Clamp => {
            let (x, lo, hi) = (args[0], args[1], args[2]);
            if lo > hi {
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "lower bound exceeds upper bound",
                    offset,
                });
            }
            if lo.is_nan() || hi.is_nan() {
                if allow_non_finite {
                    return Ok(f64::NAN);
                }
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "bounds must be finite numbers",
                    offset,
                });
            }
            if x.is_nan() {
                if allow_non_finite {
                    return Ok(f64::NAN);
                }
                return Err(ExprError::DomainError {
                    function: name,
                    detail: "value must be a finite number",
                    offset,
                });
            }
            x.clamp(lo, hi)
        }
        BuiltinFunction::Lerp => {
            let (a, b, t) = (args[0], args[1], args[2]);
            if t == 0.0 {
                a
            } else if t == 1.0 {
                b
            } else {
                let delta = b - a;
                if delta.is_finite() {
                    a + delta * t
                } else {
                    a * (1.0 - t) + b * t
                }
            }
        }
    };

    check_finite(result, allow_non_finite, "function result is non-finite", offset)
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

/// Tokenizes `input` using default input-length and token-count limits.
#[inline]
pub fn tokenize(input: &str) -> Result<Vec<SpannedToken>, ExprError> {
    tokenize_with_limits(input, DEFAULT_MAX_INPUT_BYTES, DEFAULT_MAX_TOKENS)
}

/// Tokenizes `input` with explicit byte-length and token-count safety limits.
pub fn tokenize_with_limits(
    input: &str,
    max_input_bytes: usize,
    max_tokens: usize,
) -> Result<Vec<SpannedToken>, ExprError> {
    if input.len() > max_input_bytes {
        return Err(ExprError::InputTooLong {
            len: input.len(),
            max: max_input_bytes,
        });
    }

    let mut lexer = Lexer::new(input);
    let mut tokens = Vec::new();

    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.token == ExprToken::Eof;
        if !is_eof && tokens.len() >= max_tokens {
            return Err(ExprError::TooManyTokens { max: max_tokens });
        }
        tokens.push(tok);
        if is_eof {
            break;
        }
    }

    Ok(tokens)
}

struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    #[inline]
    const fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_byte_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.input[self.pos..].chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> Result<SpannedToken, ExprError> {
        self.skip_whitespace();

        let start = self.pos;
        let Some(b) = self.peek_byte() else {
            return Ok(SpannedToken::new(ExprToken::Eof, ExprSpan::new(start, start)));
        };

        let single = match b {
            b'+' => Some(ExprToken::Plus),
            b'-' => Some(ExprToken::Minus),
            b'*' => Some(ExprToken::Star),
            b'/' => Some(ExprToken::Slash),
            b'%' => Some(ExprToken::Percent),
            b'^' => Some(ExprToken::Caret),
            b'(' => Some(ExprToken::LParen),
            b')' => Some(ExprToken::RParen),
            b',' => Some(ExprToken::Comma),
            _ => None,
        };

        if let Some(token) = single {
            self.pos += 1;
            return Ok(SpannedToken::new(token, ExprSpan::new(start, self.pos)));
        }

        if b.is_ascii_digit() {
            return self.scan_number();
        }

        if b == b'.' {
            if self.peek_byte_at(1).is_some_and(|next| next.is_ascii_digit()) {
                return self.scan_decimal_number();
            }
            return Err(ExprError::UnexpectedChar {
                ch: '.',
                offset: start,
            });
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            return Ok(self.scan_ident());
        }

        let ch = self.input[start..].chars().next().unwrap_or(b as char);
        Err(ExprError::UnexpectedChar { ch, offset: start })
    }

    fn scan_ident(&mut self) -> SpannedToken {
        let start = self.pos;
        while let Some(b) = self.peek_byte() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let name = self.input[start..self.pos].to_owned();
        SpannedToken::new(ExprToken::Ident(name), ExprSpan::new(start, self.pos))
    }

    fn scan_number(&mut self) -> Result<SpannedToken, ExprError> {
        if self.peek_byte() == Some(b'0') {
            match self.peek_byte_at(1) {
                Some(b'x' | b'X') => return self.scan_radix_int(16),
                Some(b'b' | b'B') => return self.scan_radix_int(2),
                Some(b'o' | b'O') => return self.scan_radix_int(8),
                _ => {}
            }
        }
        self.scan_decimal_number()
    }

    fn scan_radix_int(&mut self, radix: u32) -> Result<SpannedToken, ExprError> {
        let start = self.pos;
        self.pos += 2; // consume "0x" / "0b" / "0o"

        let mut digit_count = 0usize;
        let mut bad = false;

        while let Some(b) = self.peek_byte() {
            if b == b'_' {
                self.pos += 1;
            } else if is_digit_in_radix(b, radix) {
                digit_count += 1;
                self.pos += 1;
            } else if b.is_ascii_alphanumeric() || b == b'.' {
                bad = true;
                self.pos += 1;
            } else {
                break;
            }
        }

        let raw = &self.input[start..self.pos];
        if bad || digit_count == 0 {
            return Err(make_radix_error(radix, raw.to_owned(), start));
        }

        let digits = &raw[2..];
        let mut acc: u128 = 0;
        let base = radix as u128;
        for b in digits.bytes() {
            if b == b'_' {
                continue;
            }
            let d = digit_value(b) as u128;
            acc = acc
                .checked_mul(base)
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| ExprError::NumberOverflow {
                    literal: raw.to_owned(),
                    offset: start,
                })?;
        }

        let value = acc as f64;
        if !value.is_finite() {
            return Err(ExprError::NumberOverflow {
                literal: raw.to_owned(),
                offset: start,
            });
        }

        Ok(SpannedToken::new(
            ExprToken::Number(value),
            ExprSpan::new(start, self.pos),
        ))
    }

    fn scan_decimal_number(&mut self) -> Result<SpannedToken, ExprError> {
        let start = self.pos;
        let mut has_int_digits = false;
        let mut has_frac_digits = false;
        let mut has_dot = false;
        let mut has_exponent = false;

        while let Some(b) = self.peek_byte() {
            if b.is_ascii_digit() {
                has_int_digits = true;
                self.pos += 1;
            } else if b == b'_' && has_int_digits {
                self.pos += 1;
            } else {
                break;
            }
        }

        if self.peek_byte() == Some(b'.') {
            has_dot = true;
            self.pos += 1;
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_digit() {
                    has_frac_digits = true;
                    self.pos += 1;
                } else if b == b'_' && has_frac_digits {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            // Reject another dot like `1.2.3`.
            if self.peek_byte() == Some(b'.') {
                while let Some(b) = self.peek_byte() {
                    if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                return Err(ExprError::InvalidNumber {
                    literal: self.input[start..self.pos].to_owned(),
                    offset: start,
                });
            }
        }

        if !has_int_digits && !(has_dot && has_frac_digits) {
            let raw = self.input[start..self.pos].to_owned();
            return Err(ExprError::InvalidNumber {
                literal: raw,
                offset: start,
            });
        }

        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            has_exponent = true;
            self.pos += 1;

            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                self.pos += 1;
            }

            let mut exp_digits = 0usize;
            while let Some(b) = self.peek_byte() {
                if b.is_ascii_digit() {
                    exp_digits += 1;
                    self.pos += 1;
                } else if b == b'_' && exp_digits > 0 {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            if exp_digits == 0 {
                while let Some(b) = self.peek_byte() {
                    if b.is_ascii_alphanumeric() || b == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                return Err(ExprError::InvalidExponent {
                    literal: self.input[start..self.pos].to_owned(),
                    offset: start,
                });
            }
        }

        // Reject trailing identifier/dot characters glued onto a number literal
        // (e.g. `12abc`, `1e2.3`, `10_x`).
        if let Some(b) = self.peek_byte() {
            if b.is_ascii_alphabetic() || b == b'_' || b == b'.' {
                while let Some(next) = self.peek_byte() {
                    if next.is_ascii_alphanumeric() || next == b'_' || next == b'.' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = self.input[start..self.pos].to_owned();
                return Err(if has_exponent {
                    ExprError::InvalidExponent {
                        literal: raw,
                        offset: start,
                    }
                } else {
                    ExprError::InvalidNumber {
                        literal: raw,
                        offset: start,
                    }
                });
            }
        }

        let raw = &self.input[start..self.pos];
        let cleaned: String = raw.chars().filter(|&c| c != '_').collect();
        let value = cleaned.parse::<f64>().map_err(|_| {
            if has_exponent {
                ExprError::InvalidExponent {
                    literal: raw.to_owned(),
                    offset: start,
                }
            } else {
                ExprError::InvalidNumber {
                    literal: raw.to_owned(),
                    offset: start,
                }
            }
        })?;

        if !value.is_finite() {
            return Err(ExprError::NumberOverflow {
                literal: raw.to_owned(),
                offset: start,
            });
        }

        Ok(SpannedToken::new(
            ExprToken::Number(value),
            ExprSpan::new(start, self.pos),
        ))
    }
}

#[inline]
const fn is_digit_in_radix(b: u8, radix: u32) -> bool {
    match radix {
        2 => b == b'0' || b == b'1',
        8 => b >= b'0' && b <= b'7',
        16 => b.is_ascii_hexdigit(),
        _ => b.is_ascii_digit(),
    }
}

#[inline]
const fn digit_value(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

#[inline]
fn make_radix_error(radix: u32, literal: String, offset: usize) -> ExprError {
    match radix {
        16 => ExprError::InvalidHexLiteral { literal, offset },
        2 => ExprError::InvalidBinaryLiteral { literal, offset },
        8 => ExprError::InvalidOctalLiteral { literal, offset },
        _ => ExprError::InvalidNumber { literal, offset },
    }
}

// ---------------------------------------------------------------------------
// AST representation (compile-once / inspect / evaluate-many)
// ---------------------------------------------------------------------------

/// Unary prefix operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Unary `+`
    Pos,
    /// Unary `-`
    Neg,
}

/// Binary infix operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `%`
    Rem,
    /// `^`
    Pow,
}

/// Abstract syntax tree produced by [`parse_expr`].
#[derive(Clone, Debug, PartialEq)]
pub enum ExprAst {
    /// Numeric literal.
    Number { value: f64, offset: usize },
    /// Variable or constant reference.
    Var { name: String, offset: usize },
    /// Unary prefix operation.
    Unary {
        op: UnaryOp,
        operand: Box<ExprAst>,
        offset: usize,
    },
    /// Binary infix operation.
    Binary {
        op: BinaryOp,
        lhs: Box<ExprAst>,
        rhs: Box<ExprAst>,
        offset: usize,
    },
    /// Built-in function call.
    Call {
        name: String,
        args: Vec<ExprAst>,
        offset: usize,
    },
}

impl ExprAst {
    /// Returns the total number of AST nodes in this expression tree.
    pub fn node_count(&self) -> usize {
        match self {
            Self::Number { .. } | Self::Var { .. } => 1,
            Self::Unary { operand, .. } => 1 + operand.node_count(),
            Self::Binary { lhs, rhs, .. } => 1 + lhs.node_count() + rhs.node_count(),
            Self::Call { args, .. } => 1 + args.iter().map(Self::node_count).sum::<usize>(),
        }
    }

    /// Returns the maximum nesting depth of this AST (`1` for a single literal/var).
    pub fn depth(&self) -> usize {
        match self {
            Self::Number { .. } | Self::Var { .. } => 1,
            Self::Unary { operand, .. } => 1 + operand.depth(),
            Self::Binary { lhs, rhs, .. } => 1 + lhs.depth().max(rhs.depth()),
            Self::Call { args, .. } => 1 + args.iter().map(Self::depth).max().unwrap_or(0),
        }
    }

    /// Collects all unique variable/constant names referenced by this AST.
    pub fn referenced_vars(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_vars(&mut out);
        out
    }

    fn collect_vars(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Number { .. } => {}
            Self::Var { name, .. } => {
                out.insert(name.clone());
            }
            Self::Unary { operand, .. } => operand.collect_vars(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_vars(out);
                rhs.collect_vars(out);
            }
            Self::Call { args, .. } => {
                for arg in args {
                    arg.collect_vars(out);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Recursive-descent parser (AST & direct zero-AST evaluation)
// ---------------------------------------------------------------------------

/// Parses `input` into an [`ExprAst`] using default safety limits.
#[inline]
pub fn parse_expr(input: &str) -> Result<ExprAst, ExprError> {
    parse_expr_with_limits(
        input,
        DEFAULT_MAX_INPUT_BYTES,
        DEFAULT_MAX_TOKENS,
        DEFAULT_MAX_DEPTH,
    )
}

/// Parses `input` into an [`ExprAst`] using explicit safety limits.
pub fn parse_expr_with_limits(
    input: &str,
    max_input_bytes: usize,
    max_tokens: usize,
    max_depth: usize,
) -> Result<ExprAst, ExprError> {
    let tokens = tokenize_with_limits(input, max_input_bytes, max_tokens)?;
    if tokens.first().is_some_and(|t| t.token == ExprToken::Eof) {
        return Err(ExprError::EmptyExpression);
    }
    let mut parser = AstParser::new(&tokens, max_depth);
    let ast = parser.parse_add()?;
    parser.expect_eof()?;
    Ok(ast)
}

/// Evaluates a previously parsed [`ExprAst`] against `env`.
pub fn eval_ast(ast: &ExprAst, env: &ExprEnv) -> Result<f64, ExprError> {
    let result = eval_ast_node(ast, env, 0)?;
    check_finite(result, env.allow_non_finite, "expression result is non-finite", 0)
}

fn eval_ast_node(ast: &ExprAst, env: &ExprEnv, depth: usize) -> Result<f64, ExprError> {
    let offset = match ast {
        ExprAst::Number { offset, .. }
        | ExprAst::Var { offset, .. }
        | ExprAst::Unary { offset, .. }
        | ExprAst::Binary { offset, .. }
        | ExprAst::Call { offset, .. } => *offset,
    };

    if depth >= env.max_depth {
        return Err(ExprError::MaxDepthExceeded {
            max_depth: env.max_depth,
            offset,
        });
    }

    match ast {
        ExprAst::Number { value, .. } => {
            check_finite(*value, env.allow_non_finite, "literal is non-finite", offset)
        }
        ExprAst::Var { name, .. } => {
            let value = env.get_var(name).ok_or_else(|| ExprError::UnknownVariable {
                name: name.clone(),
                offset,
            })?;
            check_finite(value, env.allow_non_finite, "variable value is non-finite", offset)
        }
        ExprAst::Unary { op, operand, .. } => {
            let val = eval_ast_node(operand, env, depth + 1)?;
            Ok(eval_unary_op(*op, val))
        }
        ExprAst::Binary { op, lhs, rhs, .. } => {
            let left = eval_ast_node(lhs, env, depth + 1)?;
            let right = eval_ast_node(rhs, env, depth + 1)?;
            eval_binary_op(*op, left, right, offset, env.allow_non_finite)
        }
        ExprAst::Call { name, args, .. } => {
            let func = BuiltinFunction::from_name(name).ok_or_else(|| {
                ExprError::UnknownFunction {
                    name: name.clone(),
                    offset,
                }
            })?;
            if args.len() != func.arity() {
                return Err(ExprError::WrongArity {
                    name: name.clone(),
                    expected: func.arity(),
                    got: args.len(),
                    offset,
                });
            }
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                values.push(eval_ast_node(arg, env, depth + 1)?);
            }
            eval_builtin_call(func, &values, name, offset, env.allow_non_finite)
        }
    }
}

/// Evaluates a math expression directly with recursive descent and no AST heap allocation.
pub fn eval_expr(input: &str, env: &ExprEnv) -> Result<f64, ExprError> {
    let tokens = tokenize_with_limits(input, env.max_input_bytes, env.max_tokens)?;
    if tokens.first().is_some_and(|t| t.token == ExprToken::Eof) {
        return Err(ExprError::EmptyExpression);
    }

    let mut parser = EvalParser::new(&tokens, env);
    let value = parser.parse_add()?;
    parser.expect_eof()?;
    check_finite(value, env.allow_non_finite, "expression result is non-finite", 0)
}

/// Convenience wrapper evaluating `input` with a default [`ExprEnv`].
#[inline]
pub fn eval_expr_default(input: &str) -> Result<f64, ExprError> {
    eval_expr(input, &ExprEnv::default())
}

/// Evaluates `input` and casts the result to `f32`, rejecting non-finite overflow.
pub fn eval_expr_f32(input: &str, env: &ExprEnv) -> Result<f32, ExprError> {
    let val = eval_expr(input, env)?;
    let narrowed = val as f32;
    if !env.allow_non_finite && !narrowed.is_finite() {
        return Err(ExprError::NonFiniteResult {
            detail: "result overflows f32 range",
            offset: 0,
        });
    }
    Ok(narrowed)
}

/// Evaluates `input` and clamps the result to `[min, max]`.
pub fn eval_expr_clamped(
    input: &str,
    env: &ExprEnv,
    min: f64,
    max: f64,
) -> Result<f64, ExprError> {
    if min.is_nan() || max.is_nan() {
        return Err(ExprError::DomainError {
            function: "eval_expr_clamped",
            detail: "bounds must not be NaN",
            offset: 0,
        });
    }
    if min > max {
        return Err(ExprError::DomainError {
            function: "eval_expr_clamped",
            detail: "lower bound exceeds upper bound",
            offset: 0,
        });
    }
    let val = eval_expr(input, env)?;
    if val.is_nan() {
        return Ok(val);
    }
    Ok(val.clamp(min, max))
}

struct AstParser<'a> {
    tokens: &'a [SpannedToken],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl<'a> AstParser<'a> {
    #[inline]
    const fn new(tokens: &'a [SpannedToken], max_depth: usize) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            max_depth,
        }
    }

    #[inline]
    fn current(&self) -> &SpannedToken {
        &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))]
    }

    #[inline]
    fn advance(&mut self) -> &SpannedToken {
        let tok = &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))];
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    #[inline]
    fn enter(&mut self, offset: usize) -> Result<(), ExprError> {
        if self.depth >= self.max_depth {
            return Err(ExprError::MaxDepthExceeded {
                max_depth: self.max_depth,
                offset,
            });
        }
        self.depth += 1;
        Ok(())
    }

    #[inline]
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn expect_eof(&self) -> Result<(), ExprError> {
        let cur = self.current();
        match &cur.token {
            ExprToken::Eof => Ok(()),
            ExprToken::RParen => Err(ExprError::ExtraClosingParen {
                offset: cur.span.start,
            }),
            other => Err(ExprError::TrailingTokens {
                found: other.clone(),
                offset: cur.span.start,
            }),
        }
    }

    fn parse_add(&mut self) -> Result<ExprAst, ExprError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.current().token {
                ExprToken::Plus => BinaryOp::Add,
                ExprToken::Minus => BinaryOp::Sub,
                _ => break,
            };
            let offset = self.advance().span.start;
            let rhs = self.parse_mul()?;
            lhs = ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                offset,
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<ExprAst, ExprError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.current().token {
                ExprToken::Star => BinaryOp::Mul,
                ExprToken::Slash => BinaryOp::Div,
                ExprToken::Percent => BinaryOp::Rem,
                _ => break,
            };
            let offset = self.advance().span.start;
            let rhs = self.parse_unary()?;
            lhs = ExprAst::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                offset,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<ExprAst, ExprError> {
        let cur_offset = self.current().span.start;
        match self.current().token {
            ExprToken::Plus => {
                self.enter(cur_offset)?;
                self.advance();
                let operand = self.parse_unary();
                self.leave();
                Ok(ExprAst::Unary {
                    op: UnaryOp::Pos,
                    operand: Box::new(operand?),
                    offset: cur_offset,
                })
            }
            ExprToken::Minus => {
                self.enter(cur_offset)?;
                self.advance();
                let operand = self.parse_unary();
                self.leave();
                Ok(ExprAst::Unary {
                    op: UnaryOp::Neg,
                    operand: Box::new(operand?),
                    offset: cur_offset,
                })
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<ExprAst, ExprError> {
        let base = self.parse_primary()?;
        if self.current().token == ExprToken::Caret {
            let offset = self.advance().span.start;
            self.enter(offset)?;
            let exp = self.parse_unary();
            self.leave();
            return Ok(ExprAst::Binary {
                op: BinaryOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exp?),
                offset,
            });
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<ExprAst, ExprError> {
        let cur = self.current().clone();
        match cur.token {
            ExprToken::Number(value) => {
                self.advance();
                Ok(ExprAst::Number {
                    value,
                    offset: cur.span.start,
                })
            }
            ExprToken::Ident(name) => {
                self.advance();
                if self.current().token == ExprToken::LParen {
                    self.parse_call(name, cur.span.start)
                } else {
                    Ok(ExprAst::Var {
                        name,
                        offset: cur.span.start,
                    })
                }
            }
            ExprToken::LParen => {
                let open_offset = cur.span.start;
                self.enter(open_offset)?;
                self.advance();
                let inner = self.parse_add();
                self.leave();
                let inner = inner?;
                match self.current().token {
                    ExprToken::RParen => {
                        self.advance();
                        Ok(inner)
                    }
                    _ => Err(ExprError::UnclosedParen { open_offset }),
                }
            }
            ExprToken::Eof => Err(ExprError::UnexpectedEof {
                expected: "expression",
                offset: cur.span.start,
            }),
            other => Err(ExprError::UnexpectedToken {
                found: other,
                expected: "expression",
                offset: cur.span.start,
            }),
        }
    }

    fn parse_call(&mut self, name: String, call_offset: usize) -> Result<ExprAst, ExprError> {
        let open_offset = self.advance().span.start; // consume '('
        self.enter(call_offset)?;

        let result = (|| {
            let mut args = Vec::new();
            if self.current().token == ExprToken::RParen {
                self.advance();
                return Ok(args);
            }

            loop {
                if self.current().token == ExprToken::Comma
                    || self.current().token == ExprToken::RParen
                {
                    return Err(ExprError::EmptyArgument {
                        name: name.clone(),
                        offset: self.current().span.start,
                    });
                }

                let arg = self.parse_add()?;
                args.push(arg);

                match &self.current().token {
                    ExprToken::Comma => {
                        self.advance();
                        if self.current().token == ExprToken::RParen {
                            return Err(ExprError::EmptyArgument {
                                name: name.clone(),
                                offset: self.current().span.start,
                            });
                        }
                    }
                    ExprToken::RParen => {
                        self.advance();
                        return Ok(args);
                    }
                    ExprToken::Eof => {
                        return Err(ExprError::UnclosedParen { open_offset });
                    }
                    other => {
                        return Err(ExprError::UnexpectedToken {
                            found: other.clone(),
                            expected: "',' or ')'",
                            offset: self.current().span.start,
                        });
                    }
                }
            }
        })();

        self.leave();
        let args = result?;
        Ok(ExprAst::Call {
            name,
            args,
            offset: call_offset,
        })
    }
}

struct EvalParser<'a> {
    tokens: &'a [SpannedToken],
    pos: usize,
    depth: usize,
    env: &'a ExprEnv,
}

impl<'a> EvalParser<'a> {
    #[inline]
    const fn new(tokens: &'a [SpannedToken], env: &'a ExprEnv) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            env,
        }
    }

    #[inline]
    fn current(&self) -> &SpannedToken {
        &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))]
    }

    #[inline]
    fn advance(&mut self) -> &SpannedToken {
        let tok = &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))];
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    #[inline]
    fn enter(&mut self, offset: usize) -> Result<(), ExprError> {
        if self.depth >= self.env.max_depth {
            return Err(ExprError::MaxDepthExceeded {
                max_depth: self.env.max_depth,
                offset,
            });
        }
        self.depth += 1;
        Ok(())
    }

    #[inline]
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn expect_eof(&self) -> Result<(), ExprError> {
        let cur = self.current();
        match &cur.token {
            ExprToken::Eof => Ok(()),
            ExprToken::RParen => Err(ExprError::ExtraClosingParen {
                offset: cur.span.start,
            }),
            other => Err(ExprError::TrailingTokens {
                found: other.clone(),
                offset: cur.span.start,
            }),
        }
    }

    fn parse_add(&mut self) -> Result<f64, ExprError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.current().token {
                ExprToken::Plus => BinaryOp::Add,
                ExprToken::Minus => BinaryOp::Sub,
                _ => break,
            };
            let offset = self.advance().span.start;
            let rhs = self.parse_mul()?;
            lhs = eval_binary_op(op, lhs, rhs, offset, self.env.allow_non_finite)?;
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<f64, ExprError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.current().token {
                ExprToken::Star => BinaryOp::Mul,
                ExprToken::Slash => BinaryOp::Div,
                ExprToken::Percent => BinaryOp::Rem,
                _ => break,
            };
            let offset = self.advance().span.start;
            let rhs = self.parse_unary()?;
            lhs = eval_binary_op(op, lhs, rhs, offset, self.env.allow_non_finite)?;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64, ExprError> {
        let cur_offset = self.current().span.start;
        match self.current().token {
            ExprToken::Plus => {
                self.enter(cur_offset)?;
                self.advance();
                let val = self.parse_unary();
                self.leave();
                Ok(eval_unary_op(UnaryOp::Pos, val?))
            }
            ExprToken::Minus => {
                self.enter(cur_offset)?;
                self.advance();
                let val = self.parse_unary();
                self.leave();
                Ok(eval_unary_op(UnaryOp::Neg, val?))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<f64, ExprError> {
        let base = self.parse_primary()?;
        if self.current().token == ExprToken::Caret {
            let offset = self.advance().span.start;
            self.enter(offset)?;
            let exp = self.parse_unary();
            self.leave();
            return eval_binary_op(BinaryOp::Pow, base, exp?, offset, self.env.allow_non_finite);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<f64, ExprError> {
        let cur = self.current();
        let start = cur.span.start;
        match &cur.token {
            ExprToken::Number(value) => {
                let value = *value;
                self.advance();
                check_finite(value, self.env.allow_non_finite, "literal is non-finite", start)
            }
            ExprToken::Ident(name) => {
                let name = name.clone();
                self.advance();
                if self.current().token == ExprToken::LParen {
                    self.parse_call(&name, start)
                } else {
                    let value = self.env.get_var(&name).ok_or(ExprError::UnknownVariable {
                        name,
                        offset: start,
                    })?;
                    check_finite(
                        value,
                        self.env.allow_non_finite,
                        "variable value is non-finite",
                        start,
                    )
                }
            }
            ExprToken::LParen => {
                self.enter(start)?;
                self.advance();
                let inner = self.parse_add();
                self.leave();
                let inner = inner?;
                match self.current().token {
                    ExprToken::RParen => {
                        self.advance();
                        Ok(inner)
                    }
                    _ => Err(ExprError::UnclosedParen { open_offset: start }),
                }
            }
            ExprToken::Eof => Err(ExprError::UnexpectedEof {
                expected: "expression",
                offset: start,
            }),
            other => Err(ExprError::UnexpectedToken {
                found: other.clone(),
                expected: "expression",
                offset: start,
            }),
        }
    }

    fn parse_call(&mut self, name: &str, call_offset: usize) -> Result<f64, ExprError> {
        let open_offset = self.advance().span.start; // consume '('
        self.enter(call_offset)?;

        let result = (|| {
            let mut args = [0.0_f64; 3];
            let mut argc = 0usize;
            let mut overflow_args = 0usize;

            if self.current().token == ExprToken::RParen {
                self.advance();
                return Ok((args, 0));
            }

            loop {
                if self.current().token == ExprToken::Comma
                    || self.current().token == ExprToken::RParen
                {
                    return Err(ExprError::EmptyArgument {
                        name: name.to_owned(),
                        offset: self.current().span.start,
                    });
                }

                let arg_val = self.parse_add()?;
                if argc < args.len() {
                    args[argc] = arg_val;
                    argc += 1;
                } else {
                    overflow_args += 1;
                }

                match &self.current().token {
                    ExprToken::Comma => {
                        self.advance();
                        if self.current().token == ExprToken::RParen {
                            return Err(ExprError::EmptyArgument {
                                name: name.to_owned(),
                                offset: self.current().span.start,
                            });
                        }
                    }
                    ExprToken::RParen => {
                        self.advance();
                        return Ok((args, argc + overflow_args));
                    }
                    ExprToken::Eof => {
                        return Err(ExprError::UnclosedParen { open_offset });
                    }
                    other => {
                        return Err(ExprError::UnexpectedToken {
                            found: other.clone(),
                            expected: "',' or ')'",
                            offset: self.current().span.start,
                        });
                    }
                }
            }
        })();

        self.leave();
        let (args, total_argc) = result?;

        let func = BuiltinFunction::from_name(name).ok_or_else(|| ExprError::UnknownFunction {
            name: name.to_owned(),
            offset: call_offset,
        })?;

        if total_argc != func.arity() {
            return Err(ExprError::WrongArity {
                name: name.to_owned(),
                expected: func.arity(),
                got: total_argc,
                offset: call_offset,
            });
        }

        eval_builtin_call(func, &args[..total_argc], name, call_offset, self.env.allow_non_finite)
    }
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-10;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "expected {expected} (±{tol}), got {actual} (diff {diff})"
        );
    }

    fn eval_ok(input: &str) -> f64 {
        eval_expr_default(input).unwrap_or_else(|e| panic!("unexpected error for '{input}': {e}"))
    }

    fn eval_ok_env(input: &str, env: &ExprEnv) -> f64 {
        eval_expr(input, env).unwrap_or_else(|e| panic!("unexpected error for '{input}': {e}"))
    }

    fn eval_err(input: &str) -> ExprError {
        match eval_expr_default(input) {
            Ok(v) => panic!("expected error for '{input}', got {v}"),
            Err(e) => e,
        }
    }

    fn eval_err_env(input: &str, env: &ExprEnv) -> ExprError {
        match eval_expr(input, env) {
            Ok(v) => panic!("expected error for '{input}', got {v}"),
            Err(e) => e,
        }
    }

    // -- Tokenizer tests ----------------------------------------------------

    #[test]
    fn tokenize_basic_operators_and_punctuation() {
        let tokens = tokenize("+-*/%^(),").unwrap();
        let kinds: Vec<ExprToken> = tokens.into_iter().map(|t| t.token).collect();
        assert_eq!(
            kinds,
            vec![
                ExprToken::Plus,
                ExprToken::Minus,
                ExprToken::Star,
                ExprToken::Slash,
                ExprToken::Percent,
                ExprToken::Caret,
                ExprToken::LParen,
                ExprToken::RParen,
                ExprToken::Comma,
                ExprToken::Eof,
            ]
        );
    }

    #[test]
    fn tokenize_skips_unicode_whitespace_and_tracks_byte_spans() {
        let src = " \t12\u{00A0}+  x1 ";
        let tokens = tokenize(src).unwrap();
        assert_eq!(tokens.len(), 4);
        assert_eq!(tokens[0].token, ExprToken::Number(12.0));
        assert_eq!(tokens[0].span.slice(src), Some("12"));
        assert_eq!(tokens[1].token, ExprToken::Plus);
        assert_eq!(tokens[1].span.slice(src), Some("+"));
        assert_eq!(tokens[2].token, ExprToken::Ident("x1".to_owned()));
        assert_eq!(tokens[2].span.slice(src), Some("x1"));
        assert_eq!(tokens[3].token, ExprToken::Eof);
    }

    #[test]
    fn tokenize_number_formats() {
        let cases = [
            ("0", 0.0),
            ("42", 42.0),
            ("0123", 123.0),
            ("3.14", 3.14),
            (".5", 0.5),
            ("5.", 5.0),
            ("1_000_000", 1_000_000.0),
            ("1_0.2_5", 10.25),
            ("0xFF", 255.0),
            ("0X1A_2B", 0x1A2B as f64),
            ("0b1010", 10.0),
            ("0B1111_0000", 240.0),
            ("0o77", 63.0),
            ("0O7_5_5", 493.0),
            ("1e-3", 1e-3),
            ("1E+3", 1e3),
            ("2.5e4", 2.5e4),
            (".5e-2", 0.005),
            ("5.e2", 500.0),
            ("1_0e1_0", 1e11),
            ("1e0", 1.0),
            ("1e-999", 0.0),
        ];
        for (src, expected) in cases {
            let tokens = tokenize(src).unwrap();
            assert_eq!(tokens.len(), 2, "source: {src}");
            assert_close(tokens[0].token.as_number().unwrap(), expected, EPS);
        }
    }

    #[test]
    fn tokenize_helper_predicates_and_display() {
        assert!(ExprToken::Plus.is_binary_op());
        assert!(ExprToken::Plus.is_additive_op());
        assert!(ExprToken::Plus.is_unary_op());
        assert!(!ExprToken::Plus.is_multiplicative_op());

        assert!(ExprToken::Minus.is_additive_op());
        assert!(ExprToken::Minus.is_unary_op());
        assert!(ExprToken::Star.is_multiplicative_op());
        assert!(ExprToken::Slash.is_multiplicative_op());
        assert!(ExprToken::Percent.is_multiplicative_op());
        assert!(ExprToken::Caret.is_binary_op());
        assert!(!ExprToken::Caret.is_unary_op());
        assert!(!ExprToken::LParen.is_binary_op());

        assert!(ExprToken::Number(7.5).is_number());
        assert_eq!(ExprToken::Number(7.5).as_number(), Some(7.5));
        assert_eq!(ExprToken::Plus.as_number(), None);

        assert!(ExprToken::Ident("foo".to_owned()).is_ident());
        assert_eq!(ExprToken::Ident("foo".to_owned()).as_ident(), Some("foo"));
        assert_eq!(ExprToken::Plus.as_ident(), None);

        assert_eq!(ExprToken::Number(3.5).to_string(), "3.5");
        assert_eq!(ExprToken::Ident("abc".to_owned()).to_string(), "abc");
        assert_eq!(ExprToken::Caret.to_string(), "^");
        assert_eq!(ExprToken::Eof.to_string(), "<eof>");
        assert_eq!(ExprToken::Comma.describe(), "','");
        assert_eq!(ExprToken::Eof.describe(), "end of input");
    }

    #[test]
    fn tokenize_span_helpers() {
        let span = ExprSpan::new(2, 5);
        assert_eq!(span.len(), 3);
        assert!(!span.is_empty());
        assert_eq!(span.slice("abcdef"), Some("cde"));

        let empty = ExprSpan::new(4, 4);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.slice("abcdef"), Some(""));
        assert_eq!(ExprSpan::new(0, 99).slice("abc"), None);
    }

    #[test]
    fn tokenize_invalid_literals_and_chars() {
        assert!(matches!(
            tokenize("0x"),
            Err(ExprError::InvalidHexLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0xG"),
            Err(ExprError::InvalidHexLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0x1.5"),
            Err(ExprError::InvalidHexLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0b"),
            Err(ExprError::InvalidBinaryLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0b102"),
            Err(ExprError::InvalidBinaryLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0o"),
            Err(ExprError::InvalidOctalLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0o78"),
            Err(ExprError::InvalidOctalLiteral { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1e"),
            Err(ExprError::InvalidExponent { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1e+"),
            Err(ExprError::InvalidExponent { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1e-x"),
            Err(ExprError::InvalidExponent { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1e2.3"),
            Err(ExprError::InvalidExponent { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1.2.3"),
            Err(ExprError::InvalidNumber { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("12abc"),
            Err(ExprError::InvalidNumber { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("."),
            Err(ExprError::UnexpectedChar { ch: '.', offset: 0 })
        ));
        assert!(matches!(
            tokenize("1e999"),
            Err(ExprError::NumberOverflow { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("0x1_0000_0000_0000_0000_0000_0000_0000_0000"),
            Err(ExprError::NumberOverflow { offset: 0, .. })
        ));
        assert!(matches!(
            tokenize("1 + π"),
            Err(ExprError::UnexpectedChar { ch: 'π', offset: 4 })
        ));
        assert!(matches!(
            tokenize("1 @ 2"),
            Err(ExprError::UnexpectedChar { ch: '@', offset: 2 })
        ));
    }

    #[test]
    fn tokenize_limits() {
        assert!(matches!(
            tokenize_with_limits("1 + 2 + 3", 5, 100),
            Err(ExprError::InputTooLong { len: 9, max: 5 })
        ));
        assert!(matches!(
            tokenize_with_limits("1 + 2 + 3", 100, 4),
            Err(ExprError::TooManyTokens { max: 4 })
        ));
        assert!(tokenize_with_limits("1 + 2", 100, 3).is_ok());
    }

    // -- Arithmetic, precedence, and associativity --------------------------

    #[test]
    fn arithmetic_basic_operations() {
        assert_close(eval_ok("1 + 2"), 3.0, EPS);
        assert_close(eval_ok("10 - 3.5"), 6.5, EPS);
        assert_close(eval_ok("6 * 7"), 42.0, EPS);
        assert_close(eval_ok("15 / 4"), 3.75, EPS);
        assert_close(eval_ok("10 % 3"), 1.0, EPS);
        assert_close(eval_ok("10.5 % 3"), 1.5, EPS);
        assert_close(eval_ok("2 ^ 10"), 1024.0, EPS);
        assert_close(eval_ok("0 ^ 0"), 1.0, EPS);
        assert_close(eval_ok("(-2) ^ 3"), -8.0, EPS);
        assert_close(eval_ok("10 % -3"), 1.0, EPS);
    }

    #[test]
    fn precedence_and_associativity() {
        assert_close(eval_ok("2 + 3 * 4"), 14.0, EPS);
        assert_close(eval_ok("(2 + 3) * 4"), 20.0, EPS);
        assert_close(eval_ok("10 - 3 - 2"), 5.0, EPS);
        assert_close(eval_ok("24 / 6 / 2"), 2.0, EPS);
        assert_close(eval_ok("24 / 6 * 2"), 8.0, EPS);
        assert_close(eval_ok("2 + 10 % 6 * 3"), 14.0, EPS);
        assert_close(eval_ok("2 ^ 3 ^ 2"), 512.0, EPS);
        assert_close(eval_ok("(2 ^ 3) ^ 2"), 64.0, EPS);
        assert_close(eval_ok("2 ^ 3 * 4"), 32.0, EPS);
        assert_close(eval_ok("4 * 2 ^ 3"), 32.0, EPS);
    }

    #[test]
    fn unary_operators_and_power_interaction() {
        assert_close(eval_ok("-5"), -5.0, EPS);
        assert_close(eval_ok("+5"), 5.0, EPS);
        assert_close(eval_ok("--5"), 5.0, EPS);
        assert_close(eval_ok("---5"), -5.0, EPS);
        assert_close(eval_ok("-+5"), -5.0, EPS);
        assert_close(eval_ok("+-5"), -5.0, EPS);
        assert_close(eval_ok("2 * -3"), -6.0, EPS);
        assert_close(eval_ok("2 + -3"), -1.0, EPS);
        assert_close(eval_ok("2 - -3"), 5.0, EPS);
        assert_close(eval_ok("-2 ^ 2"), -4.0, EPS);
        assert_close(eval_ok("(-2) ^ 2"), 4.0, EPS);
        assert_close(eval_ok("2 ^ -3"), 0.125, EPS);
        assert_close(eval_ok("2 ^ +3"), 8.0, EPS);
        assert_close(eval_ok("-2 ^ 3 ^ 2"), -512.0, EPS);
        assert_close(eval_ok("(((42)))"), 42.0, EPS);
    }

    #[test]
    fn negative_zero_behavior() {
        let val = eval_ok("-0");
        assert_eq!(val, 0.0);
        assert!(val.is_sign_negative());
    }

    // -- Radix & scientific literals in full expressions --------------------

    #[test]
    fn radix_and_scientific_expressions() {
        assert_close(eval_ok("0xFF"), 255.0, EPS);
        assert_close(eval_ok("0xFF / 255"), 1.0, EPS);
        assert_close(eval_ok("0x10 + 0b1010 + 0o10"), 34.0, EPS);
        assert_close(eval_ok("0XDEADBEEF"), 0xDEAD_BEEFu64 as f64, EPS);
        assert_close(eval_ok("0xFFFFFFFFFFFFFFFF"), u64::MAX as f64, 1e6);
        assert_close(eval_ok("0b0 + 0o0 + 0x0"), 0.0, EPS);
        assert_close(eval_ok("0B1111_1111"), 255.0, EPS);
        assert_close(eval_ok("0O755"), 493.0, EPS);
        assert_close(eval_ok("1e-3 * 1e3"), 1.0, EPS);
        assert_close(eval_ok("2.5E+2 + .5e2"), 300.0, EPS);
        assert_close(eval_ok("5.e-1 + .5"), 1.0, EPS);
        assert_close(eval_ok("1_000 / 4"), 250.0, EPS);
    }

    // -- Built-in constants & custom environment ----------------------------

    #[test]
    fn builtin_constants_and_case_insensitivity() {
        assert_close(eval_ok("pi"), PI, EPS);
        assert_close(eval_ok("PI"), PI, EPS);
        assert_close(eval_ok("e"), E, EPS);
        assert_close(eval_ok("E"), E, EPS);
        assert_close(eval_ok("tau"), TAU, EPS);
        assert_close(eval_ok("Tau"), TAU, EPS);
        assert_close(eval_ok("tau / pi"), 2.0, EPS);
        assert_close(eval_ok("ln(e)"), 1.0, EPS);
        assert!(ExprEnv::is_builtin_constant("pi"));
        assert!(ExprEnv::is_builtin_constant("TAU"));
        assert!(!ExprEnv::is_builtin_constant("phi"));
        assert_eq!(ExprEnv::builtin_constants().len(), 3);
    }

    #[test]
    fn custom_variables_and_shadowing() {
        let mut env = ExprEnv::new()
            .with_var("x", 3.0)
            .with_var("y", 4.0)
            .with_var("pi", 3.0);

        assert_eq!(env.custom_var_count(), 3);
        assert!(env.has_var("x"));
        assert!(env.has_var("tau"));
        assert_eq!(env.get_custom_var("x"), Some(3.0));
        assert_eq!(env.get_custom_var("tau"), None);
        assert_eq!(env.get_var("X"), None);
        assert_eq!(env.get_var("pi"), Some(3.0));
        assert_close(env.get_var("PI").unwrap(), PI, EPS);

        assert_close(eval_ok_env("sqrt(x^2 + y^2)", &env), 5.0, EPS);
        assert_close(eval_ok_env("pi * 2", &env), 6.0, EPS);

        assert_eq!(env.set_var("x", 10.0), Some(3.0));
        assert_close(eval_ok_env("x + y", &env), 14.0, EPS);

        assert_eq!(env.remove_var("pi"), Some(3.0));
        assert_close(eval_ok_env("pi", &env), PI, EPS);

        env.clear_vars();
        assert_eq!(env.custom_var_count(), 0);
        assert!(env.custom_vars().is_empty());
        assert_close(eval_ok_env("tau", &env), TAU, EPS);
    }

    #[test]
    fn env_limits_and_non_finite_policy() {
        let mut env = ExprEnv::new();
        assert_eq!(env.max_depth(), DEFAULT_MAX_DEPTH);
        assert_eq!(env.max_tokens(), DEFAULT_MAX_TOKENS);
        assert_eq!(env.max_input_bytes(), DEFAULT_MAX_INPUT_BYTES);
        assert!(!env.allow_non_finite());

        env.set_max_depth(8);
        env.set_max_tokens(32);
        env.set_max_input_bytes(128);
        env.set_allow_non_finite(true);

        assert_eq!(env.max_depth(), 8);
        assert_eq!(env.max_tokens(), 32);
        assert_eq!(env.max_input_bytes(), 128);
        assert!(env.allow_non_finite());

        assert!(eval_ok_env("1 / 0", &env).is_infinite());
        assert!(eval_ok_env("0 / 0", &env).is_nan());
        assert!(eval_ok_env("1 % 0", &env).is_nan());
        assert!(eval_ok_env("sqrt(-1)", &env).is_nan());
        assert!(eval_ok_env("ln(0)", &env).is_infinite());
        assert!(eval_ok_env("ln(-2)", &env).is_nan());
        assert!(eval_ok_env("log10(-1)", &env).is_nan());
        assert!(eval_ok_env("asin(2)", &env).is_nan());
        assert!(eval_ok_env("acos(2)", &env).is_nan());
        assert!(eval_ok_env("clamp(1, 0/0, 2)", &env).is_nan());
        assert!(eval_ok_env("clamp(0/0, 0, 2)", &env).is_nan());
        assert!(eval_ok_env("(-2)^0.5", &env).is_nan());
    }

    #[test]
    fn strict_env_rejects_non_finite_custom_var() {
        let env = ExprEnv::new().with_var("bad", f64::NAN);
        assert!(matches!(
            eval_err_env("bad", &env),
            ExprError::NonFiniteResult { .. }
        ));
        let env_inf = ExprEnv::new().with_var("huge", f64::INFINITY);
        assert!(matches!(
            eval_err_env("huge + 1", &env_inf),
            ExprError::NonFiniteResult { .. }
        ));
    }

    // -- All 20 built-in functions ------------------------------------------

    #[test]
    fn builtin_function_metadata() {
        assert_eq!(ExprEnv::builtin_functions().len(), 20);
        for info in ExprEnv::builtin_functions() {
            assert!(ExprEnv::is_builtin_function(info.name));
            assert!(ExprEnv::is_builtin_function(&info.name.to_ascii_uppercase()));
            assert!(!info.signature.is_empty());
            assert!(!info.description.is_empty());
        }
        assert!(!ExprEnv::is_builtin_function("not_a_func"));
    }

    #[test]
    fn trig_and_angle_functions() {
        assert_close(eval_ok("sin(0)"), 0.0, EPS);
        assert_close(eval_ok("sin(pi / 2)"), 1.0, EPS);
        assert_close(eval_ok("cos(0)"), 1.0, EPS);
        assert_close(eval_ok("cos(pi)"), -1.0, EPS);
        assert_close(eval_ok("tan(0)"), 0.0, EPS);
        assert_close(eval_ok("tan(pi / 4)"), 1.0, EPS);
        assert_close(eval_ok("sin(1.23)^2 + cos(1.23)^2"), 1.0, EPS);

        assert_close(eval_ok("asin(1)"), PI / 2.0, EPS);
        assert_close(eval_ok("asin(-1)"), -PI / 2.0, EPS);
        assert_close(eval_ok("acos(1)"), 0.0, EPS);
        assert_close(eval_ok("acos(-1)"), PI, EPS);
        assert_close(eval_ok("atan(1)"), PI / 4.0, EPS);
        assert_close(eval_ok("atan(0)"), 0.0, EPS);

        assert_close(eval_ok("rad(180)"), PI, EPS);
        assert_close(eval_ok("rad(90)"), PI / 2.0, EPS);
        assert_close(eval_ok("deg(pi)"), 180.0, EPS);
        assert_close(eval_ok("deg(rad(37.5))"), 37.5, EPS);
        assert_close(eval_ok("SIN(RAD(30))"), 0.5, EPS);
    }

    #[test]
    fn algebraic_rounding_and_log_functions() {
        assert_close(eval_ok("sqrt(0)"), 0.0, EPS);
        assert_close(eval_ok("sqrt(2)"), std::f64::consts::SQRT_2, EPS);
        assert_close(eval_ok("sqrt(81)"), 9.0, EPS);

        assert_close(eval_ok("abs(-42.5)"), 42.5, EPS);
        assert_close(eval_ok("abs(42.5)"), 42.5, EPS);
        assert_close(eval_ok("abs(0)"), 0.0, EPS);

        assert_close(eval_ok("floor(2.9)"), 2.0, EPS);
        assert_close(eval_ok("floor(-2.1)"), -3.0, EPS);
        assert_close(eval_ok("ceil(2.1)"), 3.0, EPS);
        assert_close(eval_ok("ceil(-2.9)"), -2.0, EPS);
        assert_close(eval_ok("round(2.4)"), 2.0, EPS);
        assert_close(eval_ok("round(2.5)"), 3.0, EPS);
        assert_close(eval_ok("round(-2.5)"), -3.0, EPS);

        assert_close(eval_ok("ln(1)"), 0.0, EPS);
        assert_close(eval_ok("ln(e^3)"), 3.0, EPS);
        assert_close(eval_ok("log10(1)"), 0.0, EPS);
        assert_close(eval_ok("log10(1000)"), 3.0, EPS);
        assert_close(eval_ok("log10(0.01)"), -2.0, EPS);

        assert_close(eval_ok("pow(2, 8)"), 256.0, EPS);
        assert_close(eval_ok("pow(9, 0.5)"), 3.0, EPS);
        assert_close(eval_ok("pow(-3, 3)"), -27.0, EPS);
        assert_close(eval_ok("pow(0, 0)"), 1.0, EPS);
    }

    #[test]
    fn min_max_clamp_and_lerp_functions() {
        assert_close(eval_ok("min(3, 7)"), 3.0, EPS);
        assert_close(eval_ok("min(-1, -5)"), -5.0, EPS);
        assert_close(eval_ok("max(3, 7)"), 7.0, EPS);
        assert_close(eval_ok("max(-1, -5)"), -1.0, EPS);

        assert_close(eval_ok("clamp(5, 0, 10)"), 5.0, EPS);
        assert_close(eval_ok("clamp(-5, 0, 10)"), 0.0, EPS);
        assert_close(eval_ok("clamp(15, 0, 10)"), 10.0, EPS);
        assert_close(eval_ok("clamp(3, 3, 3)"), 3.0, EPS);

        assert_close(eval_ok("lerp(10, 20, 0)"), 10.0, EPS);
        assert_close(eval_ok("lerp(10, 20, 1)"), 20.0, EPS);
        assert_close(eval_ok("lerp(10, 20, 0.25)"), 12.5, EPS);
        assert_close(eval_ok("lerp(10, 20, -0.5)"), 5.0, EPS);
        assert_close(eval_ok("lerp(10, 20, 1.5)"), 25.0, EPS);
        assert_close(eval_ok("lerp(3, 3, 0.3)"), 3.0, 0.0);

        // Fallback branch when `b - a` overflows finite f64.
        let env = ExprEnv::new()
            .with_var("a", -1e308)
            .with_var("b", 1e308);
        assert_close(eval_ok_env("lerp(a, b, 0.5)", &env), 0.0, EPS);
    }

    // -- Error handling & diagnostics ---------------------------------------

    #[test]
    fn syntax_errors_and_classification() {
        let e = eval_err("");
        assert_eq!(e, ExprError::EmptyExpression);
        assert!(e.is_syntax_error());
        assert!(!e.is_domain_error());
        assert!(!e.is_limit_error());

        assert_eq!(eval_err("   \t\n  "), ExprError::EmptyExpression);

        assert!(matches!(
            eval_err("(1 + 2"),
            ExprError::UnclosedParen { open_offset: 0 }
        ));
        assert!(matches!(
            eval_err("1 + 2)"),
            ExprError::ExtraClosingParen { offset: 5 }
        ));
        assert!(matches!(
            eval_err("()"),
            ExprError::UnexpectedToken { offset: 1, .. }
        ));
        assert!(matches!(
            eval_err("1 +"),
            ExprError::UnexpectedEof { offset: 3, .. }
        ));
        assert!(matches!(
            eval_err("1 2"),
            ExprError::TrailingTokens { offset: 2, .. }
        ));
        assert!(matches!(
            eval_err("sin(1"),
            ExprError::UnclosedParen { open_offset: 3 }
        ));
        assert!(matches!(
            eval_err("min(1, )"),
            ExprError::EmptyArgument { offset: 7, .. }
        ));
        assert!(matches!(
            eval_err("min(, 2)"),
            ExprError::EmptyArgument { offset: 4, .. }
        ));
        assert!(matches!(
            eval_err("min(1, , 2)"),
            ExprError::EmptyArgument { offset: 7, .. }
        ));
        assert!(matches!(
            eval_err("min(1 2)"),
            ExprError::UnexpectedToken { offset: 6, .. }
        ));
    }

    #[test]
    fn variable_function_and_arity_errors() {
        assert!(matches!(
            eval_err("unknown"),
            ExprError::UnknownVariable { name, offset: 0 } if name == "unknown"
        ));
        assert!(matches!(
            eval_err("sin + 1"),
            ExprError::UnknownVariable { name, offset: 0 } if name == "sin"
        ));
        assert!(matches!(
            eval_err("foo(1, 2)"),
            ExprError::UnknownFunction { name, offset: 0 } if name == "foo"
        ));
        assert!(matches!(
            eval_err("pi(1)"),
            ExprError::UnknownFunction { name, offset: 0 } if name == "pi"
        ));
        assert!(matches!(
            eval_err("sin()"),
            ExprError::WrongArity { expected: 1, got: 0, .. }
        ));
        assert!(matches!(
            eval_err("sin(1, 2)"),
            ExprError::WrongArity { expected: 1, got: 2, .. }
        ));
        assert!(matches!(
            eval_err("min(1)"),
            ExprError::WrongArity { expected: 2, got: 1, .. }
        ));
        assert!(matches!(
            eval_err("min(1, 2, 3, 4)"),
            ExprError::WrongArity { expected: 2, got: 4, .. }
        ));
        assert!(matches!(
            eval_err("clamp(1, 2)"),
            ExprError::WrongArity { expected: 3, got: 2, .. }
        ));
    }

    #[test]
    fn domain_divzero_and_overflow_errors() {
        let div0 = eval_err("1 / 0");
        assert!(matches!(div0, ExprError::DivisionByZero { offset: 2 }));
        assert!(div0.is_domain_error());

        let mod0 = eval_err("5 % 0");
        assert!(matches!(mod0, ExprError::ModuloByZero { offset: 2 }));
        assert!(mod0.is_domain_error());

        assert!(matches!(
            eval_err("sqrt(-1)"),
            ExprError::DomainError { function: "sqrt", .. }
        ));
        assert!(matches!(
            eval_err("ln(0)"),
            ExprError::DomainError { function: "ln", .. }
        ));
        assert!(matches!(
            eval_err("ln(-5)"),
            ExprError::DomainError { function: "ln", .. }
        ));
        assert!(matches!(
            eval_err("log10(0)"),
            ExprError::DomainError { function: "log10", .. }
        ));
        assert!(matches!(
            eval_err("log10(-10)"),
            ExprError::DomainError { function: "log10", .. }
        ));
        assert!(matches!(
            eval_err("asin(1.1)"),
            ExprError::DomainError { function: "asin", .. }
        ));
        assert!(matches!(
            eval_err("acos(-1.1)"),
            ExprError::DomainError { function: "acos", .. }
        ));
        assert!(matches!(
            eval_err("clamp(5, 10, 0)"),
            ExprError::DomainError { function: "clamp", .. }
        ));
        assert!(matches!(
            eval_err("pow(-2, 0.5)"),
            ExprError::DomainError { function: "pow", .. }
        ));
        assert!(matches!(
            eval_err("(-2)^0.5"),
            ExprError::DomainError { function: "^", .. }
        ));
        assert!(matches!(
            eval_err("0^-1"),
            ExprError::DomainError { function: "^", .. }
        ));
        assert!(matches!(
            eval_err("pow(0, -2)"),
            ExprError::DomainError { function: "pow", .. }
        ));
        assert!(matches!(
            eval_err("2^1024"),
            ExprError::NonFiniteResult { .. }
        ));
        assert!(matches!(
            eval_err("1e308 * 10"),
            ExprError::NonFiniteResult { .. }
        ));
    }

    #[test]
    fn recursion_depth_guards() {
        let deep_parens = format!("{}1{}", "(".repeat(80), ")".repeat(80));
        let err = eval_err(&deep_parens);
        assert!(matches!(err, ExprError::MaxDepthExceeded { .. }));
        assert!(err.is_limit_error());

        let deep_unary = format!("{}1", "-".repeat(80));
        assert!(matches!(
            eval_err(&deep_unary),
            ExprError::MaxDepthExceeded { .. }
        ));

        let deep_power = vec!["2"; 80].join("^");
        assert!(matches!(
            eval_err(&deep_power),
            ExprError::MaxDepthExceeded { .. }
        ));

        let deep_calls = format!("{}1{}", "abs(".repeat(80), ")".repeat(80));
        assert!(matches!(
            eval_err(&deep_calls),
            ExprError::MaxDepthExceeded { .. }
        ));
    }

    #[test]
    fn error_display_and_caret_diagnostics() {
        let err = eval_err("1 + 2 / 0");
        assert_eq!(err.offset(), 6);
        let msg = err.format_with_source("1 + 2 / 0");
        assert!(msg.contains("division by zero"));
        assert!(msg.contains("      ^"));

        let utf8_src = "1 + α";
        let utf8_err = eval_err(utf8_src);
        let utf8_msg = utf8_err.format_with_source(utf8_src);
        assert!(utf8_msg.contains("unexpected character 'α'"));
        assert!(utf8_msg.contains("    ^"));

        // Ensure Display works across representative variants.
        let samples = vec![
            ExprError::EmptyExpression,
            ExprError::InputTooLong { len: 10, max: 5 },
            ExprError::TooManyTokens { max: 3 },
            ExprError::InvalidHexLiteral {
                literal: "0xZ".to_owned(),
                offset: 0,
            },
            ExprError::InvalidBinaryLiteral {
                literal: "0b2".to_owned(),
                offset: 0,
            },
            ExprError::InvalidOctalLiteral {
                literal: "0o9".to_owned(),
                offset: 0,
            },
            ExprError::InvalidExponent {
                literal: "1e".to_owned(),
                offset: 0,
            },
            ExprError::NumberOverflow {
                literal: "1e999".to_owned(),
                offset: 0,
            },
            ExprError::UnclosedParen { open_offset: 0 },
            ExprError::ExtraClosingParen { offset: 2 },
            ExprError::MaxDepthExceeded {
                max_depth: 64,
                offset: 10,
            },
        ];
        for sample in samples {
            assert!(!sample.to_string().is_empty());
        }
    }

    // -- AST, compile-once/eval-many, and parity with direct eval -----------

    #[test]
    fn ast_inspection_and_reuse() {
        let ast = parse_expr("clamp(x * scale + offset, 0, max_v)").unwrap();
        let vars: Vec<String> = ast.referenced_vars().into_iter().collect();
        assert_eq!(vars, vec!["max_v", "offset", "scale", "x"]);
        assert!(ast.node_count() >= 8);
        assert!(ast.depth() >= 4);

        let mut env = ExprEnv::new()
            .with_var("scale", 2.0)
            .with_var("offset", 1.0)
            .with_var("max_v", 10.0)
            .with_var("x", 3.0);
        assert_close(eval_ast(&ast, &env).unwrap(), 7.0, EPS);

        env.set_var("x", 10.0);
        assert_close(eval_ast(&ast, &env).unwrap(), 10.0, EPS);

        env.set_var("x", -5.0);
        assert_close(eval_ast(&ast, &env).unwrap(), 0.0, EPS);
    }

    #[test]
    fn ast_and_direct_eval_parity() {
        let env = ExprEnv::new()
            .with_var("a", 12.5)
            .with_var("b", 3.25)
            .with_var("t", 0.4);

        let expressions = [
            "42",
            "0xFF + 0b1010 + 0o77",
            "1e-3 * 2.5E+3",
            "-2^2 + (-2)^2",
            "2^3^2 / 8",
            "a * b - a / b + a % b",
            "sin(rad(30)) + cos(rad(60))",
            "tan(pi / 4) * atan(1) * 4 / pi",
            "sqrt(abs(floor(-8.2)))",
            "ceil(1.2) + round(2.5)",
            "ln(e^2) + log10(10^3)",
            "clamp(lerp(a, b, t), min(a, b), max(a, b))",
            "pow(2, 5) - 2^5",
        ];

        for expr in expressions {
            let direct = eval_expr(expr, &env).unwrap();
            let ast = parse_expr(expr).unwrap();
            let via_ast = eval_ast(&ast, &env).unwrap();
            assert_close(direct, via_ast, 1e-12);
        }
    }

    #[test]
    fn ast_error_parity_for_depth_and_arity() {
        let ast = parse_expr("min(1, 2, 3)").unwrap();
        assert!(matches!(
            eval_ast(&ast, &ExprEnv::default()),
            Err(ExprError::WrongArity { expected: 2, got: 3, .. })
        ));

        let unknown_fn = parse_expr("bogus(1)").unwrap();
        assert!(matches!(
            eval_ast(&unknown_fn, &ExprEnv::default()),
            Err(ExprError::UnknownFunction { .. })
        ));

        let nested = parse_expr("((1 + 2) * (3 + 4))").unwrap();
        let shallow = ExprEnv::new().with_max_depth(2);
        assert!(matches!(
            eval_ast(&nested, &shallow),
            Err(ExprError::MaxDepthExceeded { max_depth: 2, .. })
        ));
    }

    // -- Typed convenience wrappers & UI scenarios --------------------------

    #[test]
    fn f32_and_clamped_wrappers() {
        let env = ExprEnv::new().with_var("alpha", 0.95);
        assert_close(eval_expr_f32("1 / 4", &env).unwrap() as f64, 0.25, 1e-6);
        assert!(matches!(
            eval_expr_f32("1e100", &env),
            Err(ExprError::NonFiniteResult { .. })
        ));
        assert_close(
            eval_expr_clamped("alpha + 0.2", &env, 0.0, 1.0).unwrap(),
            1.0,
            EPS,
        );
        assert_close(
            eval_expr_clamped("alpha - 2.0", &env, 0.0, 1.0).unwrap(),
            0.0,
            EPS,
        );
        assert!(matches!(
            eval_expr_clamped("0.5", &env, 1.0, 0.0),
            Err(ExprError::DomainError { .. })
        ));
    }

    #[test]
    fn realistic_numeric_ui_inputs() {
        let env = ExprEnv::new()
            .with_var("width", 1920.0)
            .with_var("height", 1080.0)
            .with_var("dpi", 1.5)
            .with_var("value", 72.0);

        assert_close(eval_ok_env("width / height", &env), 16.0 / 9.0, EPS);
        assert_close(eval_ok_env("round(14 * dpi)", &env), 21.0, EPS);
        assert_close(eval_ok_env("0xCC / 0xFF", &env), 0.8, EPS);
        assert_close(eval_ok_env("1000 / 60", &env), 16.666666666666668, EPS);
        assert_close(eval_ok_env("clamp(value + 50, 0, 100)", &env), 100.0, EPS);
        assert_close(eval_ok_env("sin(rad(45))", &env), std::f64::consts::FRAC_1_SQRT_2, EPS);
        assert_close(eval_ok_env("deg(atan(1))", &env), 45.0, EPS);
        assert_close(eval_ok_env("lerp(100, 200, 0.35)", &env), 135.0, EPS);
    }
}

// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 v3nn7

//! Pure-Rust Gregorian calendar math, ISO 8601 parsing/formatting, and
//! interactive date/time picker widgets for `rimgui`.
//!
//! All calendar computations operate in the **proleptic Gregorian calendar**
//! using astronomical year numbering (year `0` is `1 BCE`, year `-1` is
//! `2 BCE`). Epoch day conversion uses Howard Hinnant's branch-free
//! `days_from_civil` / `civil_from_days` algorithm, which is exact for the
//! full `i32` year range without floating-point rounding or heap allocation.
//!
//! # Key Entry Points
//!
//! - Core value types: [`Date`], [`TimeOfDay`], [`DateTime`], [`Weekday`]
//! - Calendar math: [`is_leap_year`], [`days_in_month`], [`day_of_week`],
//!   [`days_since_epoch`], [`date_from_days_since_epoch`], [`iso_week_date`]
//! - ISO 8601 codecs: [`parse_iso_date`], [`format_iso_date`],
//!   [`parse_iso_time`], [`format_iso_time`], [`parse_iso_datetime`],
//!   [`format_iso_datetime`]
//! - Widget state & grid model: [`DatePickerState`], [`CalendarStyle`],
//!   [`CalendarViewMode`], [`FirstDayOfWeek`], [`CalendarGrid`],
//!   [`build_calendar_grid`]
//! - Immediate-mode widgets: [`draw_calendar_picker`], [`draw_time_picker`],
//!   [`draw_datetime_picker`], [`draw_date_picker_combo`]

use core::f32::consts::{FRAC_PI_2, TAU};
use core::fmt;

use crate::context::Context;
use crate::types::{
    ButtonFlags, Col, Color, DrawFlags, HoveredFlags, Key, Rect, Vec2, WindowFlags, im_col32,
};
use crate::widgets::button_behavior;

// ---------------------------------------------------------------------------
// Constants & lookup tables
// ---------------------------------------------------------------------------

/// Unix epoch date (`1970-01-01`, Thursday).
pub const UNIX_EPOCH_DATE: Date = Date {
    year: 1970,
    month: 1,
    day: 1,
};

/// Minimum standard 4-digit positive ISO 8601 year (`0000`).
pub const ISO_DATE_MIN_YEAR: i32 = 0;

/// Maximum standard 4-digit ISO 8601 year (`9999`).
pub const ISO_DATE_MAX_YEAR: i32 = 9999;

/// Number of columns in a calendar week grid (always 7).
pub const CALENDAR_GRID_COLS: usize = 7;

/// Number of rows in a fixed-height calendar month grid (always 6).
pub const CALENDAR_GRID_ROWS: usize = 6;

/// Total cells in a fixed-height calendar month grid (`6 * 7 = 42`).
pub const CALENDAR_GRID_CELLS: usize = CALENDAR_GRID_COLS * CALENDAR_GRID_ROWS;

/// Number of years displayed per page in [`CalendarViewMode::Years`] (`4 * 3`).
pub const YEARS_VIEW_PAGE_SIZE: i32 = 12;

/// Number of seconds in one 24-hour day (no leap seconds).
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Number of seconds in one hour.
pub const SECONDS_PER_HOUR: i64 = 3_600;

/// Number of seconds in one minute.
pub const SECONDS_PER_MINUTE: i64 = 60;

/// Days between `0000-03-01` and `1970-01-01` (used by Hinnant's algorithm).
const EPOCH_DAY_OFFSET: i64 = 719_468;

/// Number of days in a complete 400-year Gregorian era (`400 * 365 + 97`).
const DAYS_PER_ERA: i64 = 146_097;

/// Full English month names indexed by `month - 1` (`0..12`).
pub const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Three-letter English month abbreviations indexed by `month - 1` (`0..12`).
pub const MONTH_SHORT_NAMES: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Full English weekday names indexed by [`Weekday::index_sunday_first`].
pub const WEEKDAY_FULL_NAMES: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

/// Three-letter weekday abbreviations indexed by [`Weekday::index_sunday_first`].
pub const WEEKDAY_SHORT_NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

/// Two-letter compact weekday headers indexed by [`Weekday::index_sunday_first`].
pub const WEEKDAY_TWO_CHAR_NAMES: [&str; 7] = ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"];

/// Cumulative days before the start of each month in a common year.
const DAYS_BEFORE_MONTH_COMMON: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

// ---------------------------------------------------------------------------
// Error type for ISO 8601 parsing
// ---------------------------------------------------------------------------

/// Error returned when parsing an ISO 8601 date, time, or date-time string fails.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DateParseError {
    /// Input string was empty.
    Empty,
    /// Input did not match the expected ISO 8601 structural layout.
    InvalidFormat,
    /// Year component could not be parsed or had fewer than 4 digits.
    InvalidYear,
    /// Month component was malformed or outside `01..=12`.
    InvalidMonth,
    /// Day component was malformed or invalid for the given year and month.
    InvalidDay,
    /// Hour component was malformed or outside `00..=23`.
    InvalidHour,
    /// Minute component was malformed or outside `00..=59`.
    InvalidMinute,
    /// Second component was malformed or outside `00..=59`.
    InvalidSecond,
    /// Expected separator (`-`, `:`, `T`, or space) was missing or wrong.
    InvalidSeparator,
    /// Unexpected extra characters remained after a valid value.
    TrailingCharacters,
    /// Parsed integer year or value overflowed the target representation.
    OutOfRange,
}

impl DateParseError {
    /// Returns a concise static human-readable description of this error.
    #[inline]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Empty => "input is empty",
            Self::InvalidFormat => "invalid ISO 8601 format",
            Self::InvalidYear => "invalid year component",
            Self::InvalidMonth => "invalid month component",
            Self::InvalidDay => "invalid day component",
            Self::InvalidHour => "invalid hour component",
            Self::InvalidMinute => "invalid minute component",
            Self::InvalidSecond => "invalid second component",
            Self::InvalidSeparator => "invalid separator character",
            Self::TrailingCharacters => "unexpected trailing characters",
            Self::OutOfRange => "value out of range",
        }
    }
}

impl fmt::Display for DateParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.description())
    }
}

impl core::error::Error for DateParseError {}

// ---------------------------------------------------------------------------
// Weekday & FirstDayOfWeek
// ---------------------------------------------------------------------------

/// Day of the week in the Gregorian calendar (`Sunday = 0` .. `Saturday = 6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Weekday {
    #[default]
    Sunday = 0,
    Monday = 1,
    Tuesday = 2,
    Wednesday = 3,
    Thursday = 4,
    Friday = 5,
    Saturday = 6,
}

impl Weekday {
    /// All seven weekdays in Sunday-first order.
    pub const ALL_SUNDAY_FIRST: [Self; 7] = [
        Self::Sunday,
        Self::Monday,
        Self::Tuesday,
        Self::Wednesday,
        Self::Thursday,
        Self::Friday,
        Self::Saturday,
    ];

    /// All seven weekdays in ISO 8601 Monday-first order.
    pub const ALL_MONDAY_FIRST: [Self; 7] = [
        Self::Monday,
        Self::Tuesday,
        Self::Wednesday,
        Self::Thursday,
        Self::Friday,
        Self::Saturday,
        Self::Sunday,
    ];

    /// Zero-based index where `Sunday = 0`, `Monday = 1`, ..., `Saturday = 6`.
    #[inline]
    pub const fn index_sunday_first(self) -> usize {
        self as usize
    }

    /// Zero-based index where `Monday = 0`, `Tuesday = 1`, ..., `Sunday = 6`.
    #[inline]
    pub const fn index_monday_first(self) -> usize {
        (self as usize + 6) % 7
    }

    /// ISO 8601 weekday number (`1 = Monday` .. `7 = Sunday`).
    #[inline]
    pub const fn iso_number(self) -> u8 {
        match self {
            Self::Monday => 1,
            Self::Tuesday => 2,
            Self::Wednesday => 3,
            Self::Thursday => 4,
            Self::Friday => 5,
            Self::Saturday => 6,
            Self::Sunday => 7,
        }
    }

    /// Constructs a [`Weekday`] from a Sunday-first index (`0..=6`), wrapping modulo 7.
    #[inline]
    pub const fn from_index_sunday_first(idx: u8) -> Self {
        match idx % 7 {
            0 => Self::Sunday,
            1 => Self::Monday,
            2 => Self::Tuesday,
            3 => Self::Wednesday,
            4 => Self::Thursday,
            5 => Self::Friday,
            _ => Self::Saturday,
        }
    }

    /// Constructs a [`Weekday`] from an ISO 8601 weekday number (`1..=7`).
    #[inline]
    pub const fn from_iso_number(iso: u8) -> Option<Self> {
        match iso {
            1 => Some(Self::Monday),
            2 => Some(Self::Tuesday),
            3 => Some(Self::Wednesday),
            4 => Some(Self::Thursday),
            5 => Some(Self::Friday),
            6 => Some(Self::Saturday),
            7 => Some(Self::Sunday),
            _ => None,
        }
    }

    /// Returns the following weekday (wrapping `Saturday -> Sunday`).
    #[inline]
    pub const fn next(self) -> Self {
        Self::from_index_sunday_first(self as u8 + 1)
    }

    /// Returns the preceding weekday (wrapping `Sunday -> Saturday`).
    #[inline]
    pub const fn prev(self) -> Self {
        Self::from_index_sunday_first(self as u8 + 6)
    }

    /// Returns `true` for Saturday or Sunday.
    #[inline]
    pub const fn is_weekend(self) -> bool {
        matches!(self, Self::Saturday | Self::Sunday)
    }

    /// Full English name (e.g. `"Wednesday"`).
    #[inline]
    pub const fn full_name(self) -> &'static str {
        WEEKDAY_FULL_NAMES[self as usize]
    }

    /// Three-letter English abbreviation (e.g. `"Wed"`).
    #[inline]
    pub const fn short_name(self) -> &'static str {
        WEEKDAY_SHORT_NAMES[self as usize]
    }

    /// Two-letter compact header label (e.g. `"We"`).
    #[inline]
    pub const fn two_char_name(self) -> &'static str {
        WEEKDAY_TWO_CHAR_NAMES[self as usize]
    }
}

impl fmt::Display for Weekday {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.full_name())
    }
}

/// Configures which weekday appears in the leftmost column of the calendar grid.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FirstDayOfWeek {
    /// Sunday-first layout (common in the US, Canada, Japan).
    Sunday = 0,
    /// Monday-first layout (ISO 8601, most of Europe and Asia).
    #[default]
    Monday = 1,
    /// Saturday-first layout (common in parts of the Middle East).
    Saturday = 6,
}

impl FirstDayOfWeek {
    /// Returns the [`Weekday`] corresponding to column `0`.
    #[inline]
    pub const fn as_weekday(self) -> Weekday {
        Weekday::from_index_sunday_first(self as u8)
    }

    /// Returns the column index (`0..7`) occupied by `weekday`.
    #[inline]
    pub const fn column_offset(self, weekday: Weekday) -> usize {
        (weekday as usize + 7 - self as usize) % 7
    }

    /// Returns all seven weekdays ordered left-to-right for header rendering.
    #[inline]
    pub const fn header_order(self) -> [Weekday; 7] {
        let start = self as u8;
        [
            Weekday::from_index_sunday_first(start),
            Weekday::from_index_sunday_first(start + 1),
            Weekday::from_index_sunday_first(start + 2),
            Weekday::from_index_sunday_first(start + 3),
            Weekday::from_index_sunday_first(start + 4),
            Weekday::from_index_sunday_first(start + 5),
            Weekday::from_index_sunday_first(start + 6),
        ]
    }
}

// ---------------------------------------------------------------------------
// Core calendar math functions
// ---------------------------------------------------------------------------

/// Returns `true` if `year` is a leap year in the proleptic Gregorian calendar.
///
/// Uses Euclidean remainder (`rem_euclid`) so negative astronomical years
/// behave correctly (`year 0` = `1 BCE` is a leap year, `-4` is a leap year,
/// `-100` is not, `-400` is).
#[inline]
pub const fn is_leap_year(year: i32) -> bool {
    (year.rem_euclid(4) == 0 && year.rem_euclid(100) != 0) || year.rem_euclid(400) == 0
}

/// Returns the number of days in `year` (`366` for leap years, `365` otherwise).
#[inline]
pub const fn days_in_year(year: i32) -> u16 {
    if is_leap_year(year) { 366 } else { 365 }
}

/// Returns the number of days in `(year, month)` (`28..=31`), or `0` if
/// `month` is outside `1..=12`.
#[inline]
pub const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Returns the full English name for `month` (`1..=12`), or `""` if invalid.
#[inline]
pub const fn month_name(month: u8) -> &'static str {
    if month >= 1 && month <= 12 {
        MONTH_NAMES[(month - 1) as usize]
    } else {
        ""
    }
}

/// Returns the 3-letter abbreviation for `month` (`1..=12`), or `""` if invalid.
#[inline]
pub const fn month_short_name(month: u8) -> &'static str {
    if month >= 1 && month <= 12 {
        MONTH_SHORT_NAMES[(month - 1) as usize]
    } else {
        ""
    }
}

/// Returns the calendar quarter (`1..=4`) for `month` (`1..=12`), or `0` if invalid.
#[inline]
pub const fn quarter(month: u8) -> u8 {
    if month >= 1 && month <= 12 {
        (month - 1) / 3 + 1
    } else {
        0
    }
}

/// Returns the signed number of days from `1970-01-01` (Unix epoch = `0`) to
/// `date` in the proleptic Gregorian calendar.
///
/// Implements Howard Hinnant's `days_from_civil` algorithm; exact across the
/// full `i32` year range.
#[inline]
pub const fn days_since_epoch(date: Date) -> i64 {
    let y = date.year as i64 - if date.month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = date.month as i64;
    let d = date.day as i64;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * DAYS_PER_ERA + doe - EPOCH_DAY_OFFSET
}

/// Inverse of [`days_since_epoch`]: converts a signed Unix day offset back to
/// a proleptic Gregorian [`Date`].
///
/// Implements Howard Hinnant's `civil_from_days` algorithm.
#[inline]
pub const fn date_from_days_since_epoch(days: i64) -> Date {
    let z = days.saturating_add(EPOCH_DAY_OFFSET);
    let era = if z >= 0 { z } else { z - (DAYS_PER_ERA - 1) } / DAYS_PER_ERA;
    let doe = z - era * DAYS_PER_ERA;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / (DAYS_PER_ERA - 1)) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    Date {
        year: year as i32,
        month: m as u8,
        day: d as u8,
    }
}

/// Computes the [`Weekday`] for `date`.
///
/// Since `1970-01-01` (epoch day `0`) was a Thursday (`4`), the weekday index
/// is `(days_since_epoch(date) + 4).rem_euclid(7)`.
#[inline]
pub const fn day_of_week(date: Date) -> Weekday {
    let d = days_since_epoch(date);
    let idx = (d + 4).rem_euclid(7) as u8;
    Weekday::from_index_sunday_first(idx)
}

/// Returns the 1-based ordinal day of the year (`1..=366`) for `date`.
#[inline]
pub const fn day_of_year(date: Date) -> u16 {
    if date.month < 1 || date.month > 12 {
        return 0;
    }
    let base = DAYS_BEFORE_MONTH_COMMON[(date.month - 1) as usize];
    let leap_bonus = if date.month > 2 && is_leap_year(date.year) {
        1
    } else {
        0
    };
    base + leap_bonus + date.day as u16
}

/// Returns the ISO 8601 week date tuple `(iso_week_year, iso_week, iso_weekday)`.
///
/// - `iso_week_year` may differ from `date.year` near late December / early January.
/// - `iso_week` is in `1..=53`.
/// - `iso_weekday` is in `1..=7` (`1 = Monday`, `7 = Sunday`).
#[inline]
pub const fn iso_week_date(date: Date) -> (i32, u8, u8) {
    let iso_day = day_of_week(date).iso_number();
    let thursday = add_days(date, 4 - iso_day as i64);
    let thursday_doy = day_of_year(thursday);
    let week = ((thursday_doy - 1) / 7 + 1) as u8;
    (thursday.year, week, iso_day)
}

/// Returns the number of ISO 8601 weeks in `year` (`52` or `53`).
///
/// A year has 53 ISO weeks if and only if January 1 is a Thursday, or it is a
/// leap year and January 1 is a Wednesday (equivalently, December 31 is a Thursday).
#[inline]
pub const fn iso_weeks_in_year(year: i32) -> u8 {
    let jan1 = day_of_week(Date {
        year,
        month: 1,
        day: 1,
    });
    if matches!(jan1, Weekday::Thursday) || (is_leap_year(year) && matches!(jan1, Weekday::Wednesday))
    {
        53
    } else {
        52
    }
}

/// Adds a signed number of days to `date`.
#[inline]
pub const fn add_days(date: Date, delta: i64) -> Date {
    date_from_days_since_epoch(days_since_epoch(date).saturating_add(delta))
}

/// Adds a signed number of calendar months to `date`, clamping the day to the
/// target month's length (e.g. `2024-01-31 + 1 month == 2024-02-29`).
#[inline]
pub const fn add_months(date: Date, delta: i32) -> Date {
    let total_months = date.year as i64 * 12 + (date.month as i64 - 1) + delta as i64;
    let new_year = total_months.div_euclid(12) as i32;
    let new_month = (total_months.rem_euclid(12) + 1) as u8;
    let max_day = days_in_month(new_year, new_month);
    let new_day = if date.day > max_day {
        max_day
    } else {
        date.day
    };
    Date {
        year: new_year,
        month: new_month,
        day: new_day,
    }
}

/// Adds a signed number of calendar years to `date`, clamping `Feb 29` to
/// `Feb 28` when the target year is not a leap year.
#[inline]
pub const fn add_years(date: Date, delta: i32) -> Date {
    let new_year = date.year.saturating_add(delta);
    let max_day = days_in_month(new_year, date.month);
    let new_day = if date.day > max_day {
        max_day
    } else {
        date.day
    };
    Date {
        year: new_year,
        month: date.month,
        day: new_day,
    }
}

/// Returns the signed number of days from `a` to `b` (`days_since_epoch(b) - days_since_epoch(a)`).
#[inline]
pub const fn days_between(a: Date, b: Date) -> i64 {
    days_since_epoch(b) - days_since_epoch(a)
}

/// Returns the first day of `(year, month)`.
#[inline]
pub const fn first_day_of_month(year: i32, month: u8) -> Date {
    Date {
        year,
        month,
        day: 1,
    }
}

/// Returns the last day of `(year, month)`.
#[inline]
pub const fn last_day_of_month(year: i32, month: u8) -> Date {
    Date {
        year,
        month,
        day: days_in_month(year, month),
    }
}

/// Returns the `n`-th occurrence (1-based) of `weekday` in `(year, month)`,
/// or `None` if `n == 0` or the month does not contain `n` occurrences.
pub const fn nth_weekday_of_month(year: i32, month: u8, weekday: Weekday, n: u8) -> Option<Date> {
    if n == 0 || month < 1 || month > 12 {
        return None;
    }
    let first = Date {
        year,
        month,
        day: 1,
    };
    let first_dow = day_of_week(first) as u8;
    let target_dow = weekday as u8;
    let offset = (target_dow + 7 - first_dow) % 7;
    let day = 1 + offset + (n - 1) * 7;
    if day <= days_in_month(year, month) {
        Some(Date { year, month, day })
    } else {
        None
    }
}

/// Returns the last occurrence of `weekday` in `(year, month)`, or `None` if
/// `month` is outside `1..=12`.
pub const fn last_weekday_of_month(year: i32, month: u8, weekday: Weekday) -> Option<Date> {
    if month < 1 || month > 12 {
        return None;
    }
    let last_day = days_in_month(year, month);
    let last = Date {
        year,
        month,
        day: last_day,
    };
    let last_dow = day_of_week(last) as u8;
    let target_dow = weekday as u8;
    let back = (last_dow + 7 - target_dow) % 7;
    Some(Date {
        year,
        month,
        day: last_day - back,
    })
}

/// Returns the first year of the 12-year page containing `year` (aligned to multiples of 12).
#[inline]
pub const fn year_page_start(year: i32) -> i32 {
    year - year.rem_euclid(YEARS_VIEW_PAGE_SIZE)
}

// ---------------------------------------------------------------------------
// Date
// ---------------------------------------------------------------------------

/// Proleptic Gregorian calendar date (`year`, `month`, `day`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Date {
    /// Astronomical year (`0` = `1 BCE`, `-1` = `2 BCE`).
    pub year: i32,
    /// Calendar month in `1..=12`.
    pub month: u8,
    /// Day of month in `1..=31`.
    pub day: u8,
}

impl Default for Date {
    #[inline]
    fn default() -> Self {
        UNIX_EPOCH_DATE
    }
}

impl Date {
    /// Creates a new [`Date`] without validation.
    #[inline]
    pub const fn new(year: i32, month: u8, day: u8) -> Self {
        Self { year, month, day }
    }

    /// Creates a validated [`Date`], returning `None` if `month` or `day` is invalid.
    #[inline]
    pub const fn try_new(year: i32, month: u8, day: u8) -> Option<Self> {
        let max_day = days_in_month(year, month);
        if max_day == 0 || day < 1 || day > max_day {
            None
        } else {
            Some(Self { year, month, day })
        }
    }

    /// Returns `true` if `month` is `1..=12` and `day` is valid for `(year, month)`.
    #[inline]
    pub const fn is_valid(self) -> bool {
        let max_day = days_in_month(self.year, self.month);
        max_day > 0 && self.day >= 1 && self.day <= max_day
    }

    /// Returns a valid date obtained by clamping `month` to `1..=12` and `day`
    /// to `1..=days_in_month(year, clamped_month)`.
    #[inline]
    pub const fn clamped(self) -> Self {
        let month = if self.month < 1 {
            1
        } else if self.month > 12 {
            12
        } else {
            self.month
        };
        let max_day = days_in_month(self.year, month);
        let day = if self.day < 1 {
            1
        } else if self.day > max_day {
            max_day
        } else {
            self.day
        };
        Self {
            year: self.year,
            month,
            day,
        }
    }

    /// Returns the weekday of this date.
    #[inline]
    pub const fn day_of_week(self) -> Weekday {
        day_of_week(self)
    }

    /// Returns the 1-based day of the year (`1..=366`).
    #[inline]
    pub const fn day_of_year(self) -> u16 {
        day_of_year(self)
    }

    /// Returns the ISO 8601 week number (`1..=53`).
    #[inline]
    pub const fn iso_week(self) -> u8 {
        iso_week_date(self).1
    }

    /// Returns the full ISO 8601 week date `(iso_year, iso_week, iso_weekday)`.
    #[inline]
    pub const fn iso_week_date(self) -> (i32, u8, u8) {
        iso_week_date(self)
    }

    /// Returns signed days since `1970-01-01`.
    #[inline]
    pub const fn days_since_epoch(self) -> i64 {
        days_since_epoch(self)
    }

    /// Reconstructs a [`Date`] from signed days since `1970-01-01`.
    #[inline]
    pub const fn from_days_since_epoch(days: i64) -> Self {
        date_from_days_since_epoch(days)
    }

    /// Adds a signed number of days.
    #[inline]
    pub const fn add_days(self, delta: i64) -> Self {
        add_days(self, delta)
    }

    /// Adds a signed number of months with end-of-month clamping.
    #[inline]
    pub const fn add_months(self, delta: i32) -> Self {
        add_months(self, delta)
    }

    /// Adds a signed number of years with `Feb 29 -> Feb 28` clamping.
    #[inline]
    pub const fn add_years(self, delta: i32) -> Self {
        add_years(self, delta)
    }

    /// Returns the next calendar day.
    #[inline]
    pub const fn next_day(self) -> Self {
        add_days(self, 1)
    }

    /// Returns the previous calendar day.
    #[inline]
    pub const fn prev_day(self) -> Self {
        add_days(self, -1)
    }

    /// Signed day distance from `self` to `other`.
    #[inline]
    pub const fn days_until(self, other: Self) -> i64 {
        days_between(self, other)
    }

    /// Returns `true` if `self.year` is a leap year.
    #[inline]
    pub const fn is_leap_year(self) -> bool {
        is_leap_year(self.year)
    }

    /// Returns `true` if this date falls on Saturday or Sunday.
    #[inline]
    pub const fn is_weekend(self) -> bool {
        self.day_of_week().is_weekend()
    }

    /// Returns `true` if this date falls on Monday through Friday.
    #[inline]
    pub const fn is_weekday(self) -> bool {
        !self.is_weekend()
    }

    /// Returns `true` if `self` satisfies optional inclusive bounds `[min, max]`.
    #[inline]
    pub fn is_in_bounds(self, min: Option<Self>, max: Option<Self>) -> bool {
        if let Some(lo) = min
            && self < lo
        {
            return false;
        }
        if let Some(hi) = max
            && self > hi
        {
            return false;
        }
        true
    }

    /// Clamps `self` to optional inclusive bounds `[min, max]`.
    #[inline]
    pub fn clamp_bounds(mut self, min: Option<Self>, max: Option<Self>) -> Self {
        if let Some(lo) = min
            && self < lo
        {
            self = lo;
        }
        if let Some(hi) = max
            && self > hi
        {
            self = hi;
        }
        self
    }

    /// Returns `true` if `self` falls inclusively between `a` and `b` regardless of ordering.
    #[inline]
    pub fn is_between(self, a: Self, b: Self) -> bool {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        self >= lo && self <= hi
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.year < 0 {
            write!(
                f,
                "-{:04}-{:02}-{:02}",
                self.year.unsigned_abs(),
                self.month,
                self.day
            )
        } else {
            write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
        }
    }
}

// ---------------------------------------------------------------------------
// TimeOfDay
// ---------------------------------------------------------------------------

/// Wall-clock time of day in 24-hour representation (`hour`, `min`, `sec`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimeOfDay {
    /// Hour in `0..=23`.
    pub hour: u8,
    /// Minute in `0..=59`.
    pub min: u8,
    /// Second in `0..=59`.
    pub sec: u8,
}

impl TimeOfDay {
    /// `00:00:00` (midnight).
    pub const MIDNIGHT: Self = Self {
        hour: 0,
        min: 0,
        sec: 0,
    };

    /// `12:00:00` (noon).
    pub const NOON: Self = Self {
        hour: 12,
        min: 0,
        sec: 0,
    };

    /// `23:59:59` (last whole second of a day).
    pub const END_OF_DAY: Self = Self {
        hour: 23,
        min: 59,
        sec: 59,
    };

    /// Creates a new [`TimeOfDay`] without validation.
    #[inline]
    pub const fn new(hour: u8, min: u8, sec: u8) -> Self {
        Self { hour, min, sec }
    }

    /// Creates a validated [`TimeOfDay`], returning `None` if any field is out of range.
    #[inline]
    pub const fn try_new(hour: u8, min: u8, sec: u8) -> Option<Self> {
        if hour < 24 && min < 60 && sec < 60 {
            Some(Self { hour, min, sec })
        } else {
            None
        }
    }

    /// Returns `true` if `hour < 24`, `min < 60`, and `sec < 60`.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.hour < 24 && self.min < 60 && self.sec < 60
    }

    /// Clamps each component independently into its valid range.
    #[inline]
    pub const fn clamped(self) -> Self {
        Self {
            hour: if self.hour > 23 { 23 } else { self.hour },
            min: if self.min > 59 { 59 } else { self.min },
            sec: if self.sec > 59 { 59 } else { self.sec },
        }
    }

    /// Total whole seconds elapsed since `00:00:00` (`0..=86399`).
    #[inline]
    pub const fn to_seconds_since_midnight(self) -> u32 {
        self.hour as u32 * 3600 + self.min as u32 * 60 + self.sec as u32
    }

    /// Constructs a [`TimeOfDay`] from seconds since midnight, wrapping modulo 86,400.
    #[inline]
    pub const fn from_seconds_since_midnight(secs: i64) -> Self {
        let s = secs.rem_euclid(SECONDS_PER_DAY) as u32;
        Self {
            hour: (s / 3600) as u8,
            min: ((s % 3600) / 60) as u8,
            sec: (s % 60) as u8,
        }
    }

    /// Adds a signed number of seconds, returning `(wrapped_time, day_carry)`.
    #[inline]
    pub const fn add_seconds(self, delta: i64) -> (Self, i64) {
        let total = self.to_seconds_since_midnight() as i64 + delta;
        let carry = total.div_euclid(SECONDS_PER_DAY);
        (Self::from_seconds_since_midnight(total), carry)
    }

    /// Adds a signed number of minutes, returning `(wrapped_time, day_carry)`.
    #[inline]
    pub const fn add_minutes(self, delta: i64) -> (Self, i64) {
        self.add_seconds(delta.saturating_mul(SECONDS_PER_MINUTE))
    }

    /// Adds a signed number of hours, returning `(wrapped_time, day_carry)`.
    #[inline]
    pub const fn add_hours(self, delta: i64) -> (Self, i64) {
        self.add_seconds(delta.saturating_mul(SECONDS_PER_HOUR))
    }

    /// Converts 24-hour time to `(hour_12, is_pm)` where `hour_12` is in `1..=12`.
    #[inline]
    pub const fn to_12h(self) -> (u8, bool) {
        let is_pm = self.hour >= 12;
        let hour_12 = match self.hour % 12 {
            0 => 12,
            h => h,
        };
        (hour_12, is_pm)
    }

    /// Builds a [`TimeOfDay`] from 12-hour clock components (`hour_12` in `1..=12`).
    #[inline]
    pub const fn from_12h(hour_12: u8, min: u8, sec: u8, is_pm: bool) -> Option<Self> {
        if hour_12 < 1 || hour_12 > 12 || min >= 60 || sec >= 60 {
            return None;
        }
        let hour = match (hour_12, is_pm) {
            (12, false) => 0,
            (12, true) => 12,
            (h, false) => h,
            (h, true) => h + 12,
        };
        Some(Self { hour, min, sec })
    }

    /// Returns a copy with AM/PM flipped (`hour` shifted by `±12`).
    #[inline]
    pub const fn toggle_am_pm(self) -> Self {
        Self {
            hour: (self.hour + 12) % 24,
            min: self.min,
            sec: self.sec,
        }
    }

    /// Snaps this time down to the nearest multiple of `step_seconds` (if `step_seconds > 0`).
    #[inline]
    pub const fn snap_to_step(self, step_seconds: u32) -> Self {
        if step_seconds == 0 {
            return self;
        }
        let secs = self.to_seconds_since_midnight();
        let snapped = (secs / step_seconds) * step_seconds;
        Self::from_seconds_since_midnight(snapped as i64)
    }
}

impl fmt::Display for TimeOfDay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:02}:{:02}:{:02}", self.hour, self.min, self.sec)
    }
}

// ---------------------------------------------------------------------------
// DateTime
// ---------------------------------------------------------------------------

/// Naive Gregorian date paired with a wall-clock [`TimeOfDay`] (UTC-style, no DST).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DateTime {
    pub date: Date,
    pub time: TimeOfDay,
}

impl DateTime {
    /// Unix epoch timestamp `1970-01-01T00:00:00`.
    pub const UNIX_EPOCH: Self = Self {
        date: UNIX_EPOCH_DATE,
        time: TimeOfDay::MIDNIGHT,
    };

    /// Creates a new [`DateTime`] without validation.
    #[inline]
    pub const fn new(date: Date, time: TimeOfDay) -> Self {
        Self { date, time }
    }

    /// Creates a validated [`DateTime`], returning `None` if date or time is invalid.
    #[inline]
    pub const fn try_new(year: i32, month: u8, day: u8, hour: u8, min: u8, sec: u8) -> Option<Self> {
        match (Date::try_new(year, month, day), TimeOfDay::try_new(hour, min, sec)) {
            (Some(date), Some(time)) => Some(Self { date, time }),
            _ => None,
        }
    }

    /// Returns `true` if both `date` and `time` are valid.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.date.is_valid() && self.time.is_valid()
    }

    /// Returns signed seconds since `1970-01-01T00:00:00`.
    #[inline]
    pub const fn unix_timestamp(self) -> i64 {
        days_since_epoch(self.date)
            .saturating_mul(SECONDS_PER_DAY)
            .saturating_add(self.time.to_seconds_since_midnight() as i64)
    }

    /// Reconstructs a [`DateTime`] from signed seconds since `1970-01-01T00:00:00`.
    #[inline]
    pub const fn from_unix_timestamp(timestamp: i64) -> Self {
        let days = timestamp.div_euclid(SECONDS_PER_DAY);
        let secs = timestamp.rem_euclid(SECONDS_PER_DAY);
        Self {
            date: date_from_days_since_epoch(days),
            time: TimeOfDay::from_seconds_since_midnight(secs),
        }
    }

    /// Adds a signed number of seconds, carrying across midnight and leap days.
    #[inline]
    pub const fn add_seconds(self, delta: i64) -> Self {
        let (time, carry_days) = self.time.add_seconds(delta);
        Self {
            date: add_days(self.date, carry_days),
            time,
        }
    }

    /// Adds a signed number of minutes.
    #[inline]
    pub const fn add_minutes(self, delta: i64) -> Self {
        self.add_seconds(delta.saturating_mul(SECONDS_PER_MINUTE))
    }

    /// Adds a signed number of hours.
    #[inline]
    pub const fn add_hours(self, delta: i64) -> Self {
        self.add_seconds(delta.saturating_mul(SECONDS_PER_HOUR))
    }

    /// Adds a signed number of days.
    #[inline]
    pub const fn add_days(self, delta: i64) -> Self {
        Self {
            date: add_days(self.date, delta),
            time: self.time,
        }
    }

    /// Adds a signed number of months with end-of-month clamping.
    #[inline]
    pub const fn add_months(self, delta: i32) -> Self {
        Self {
            date: add_months(self.date, delta),
            time: self.time,
        }
    }

    /// Adds a signed number of years with `Feb 29 -> Feb 28` clamping.
    #[inline]
    pub const fn add_years(self, delta: i32) -> Self {
        Self {
            date: add_years(self.date, delta),
            time: self.time,
        }
    }

    /// Signed difference in seconds from `self` to `other`.
    #[inline]
    pub const fn seconds_until(self, other: Self) -> i64 {
        other.unix_timestamp().saturating_sub(self.unix_timestamp())
    }
}

impl fmt::Display for DateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}T{}", self.date, self.time)
    }
}

// ---------------------------------------------------------------------------
// ISO 8601 parsing & formatting
// ---------------------------------------------------------------------------

#[inline]
fn parse_fixed_u32(bytes: &[u8], err: DateParseError) -> Result<u32, DateParseError> {
    let mut val: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err(err);
        }
        val = val
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as u32))
            .ok_or(DateParseError::OutOfRange)?;
    }
    Ok(val)
}

fn parse_iso_date_prefix(bytes: &[u8]) -> Result<(Date, usize), DateParseError> {
    if bytes.is_empty() {
        return Err(DateParseError::Empty);
    }

    let mut pos = 0usize;
    let negative = match bytes[0] {
        b'-' => {
            pos = 1;
            true
        }
        b'+' => {
            pos = 1;
            false
        }
        _ => false,
    };

    let year_start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    let year_len = pos - year_start;
    if year_len < 4 {
        return Err(DateParseError::InvalidYear);
    }

    let mut year_abs: i64 = 0;
    for &b in &bytes[year_start..pos] {
        year_abs = year_abs
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as i64))
            .ok_or(DateParseError::OutOfRange)?;
        if year_abs > i32::MAX as i64 {
            return Err(DateParseError::OutOfRange);
        }
    }
    let year = if negative {
        -(year_abs as i32)
    } else {
        year_abs as i32
    };

    // Expect "-MM-DD" (6 bytes).
    if pos >= bytes.len() {
        return Err(DateParseError::InvalidFormat);
    }
    if bytes[pos] != b'-' {
        return Err(DateParseError::InvalidSeparator);
    }
    pos += 1;

    if pos + 2 > bytes.len() {
        return Err(DateParseError::InvalidMonth);
    }
    let month = parse_fixed_u32(&bytes[pos..pos + 2], DateParseError::InvalidMonth)?;
    if !(1..=12).contains(&month) {
        return Err(DateParseError::InvalidMonth);
    }
    pos += 2;

    if pos >= bytes.len() {
        return Err(DateParseError::InvalidFormat);
    }
    if bytes[pos] != b'-' {
        return Err(DateParseError::InvalidSeparator);
    }
    pos += 1;

    if pos + 2 > bytes.len() {
        return Err(DateParseError::InvalidDay);
    }
    let day = parse_fixed_u32(&bytes[pos..pos + 2], DateParseError::InvalidDay)?;
    let max_day = days_in_month(year, month as u8) as u32;
    if day < 1 || day > max_day {
        return Err(DateParseError::InvalidDay);
    }
    pos += 2;

    Ok((
        Date {
            year,
            month: month as u8,
            day: day as u8,
        },
        pos,
    ))
}

fn parse_iso_time_prefix(bytes: &[u8]) -> Result<(TimeOfDay, usize), DateParseError> {
    if bytes.is_empty() {
        return Err(DateParseError::Empty);
    }
    if bytes.len() < 5 {
        return Err(DateParseError::InvalidFormat);
    }

    let hour = parse_fixed_u32(&bytes[0..2], DateParseError::InvalidHour)?;
    if hour >= 24 {
        return Err(DateParseError::InvalidHour);
    }
    if bytes[2] != b':' {
        return Err(DateParseError::InvalidSeparator);
    }
    let min = parse_fixed_u32(&bytes[3..5], DateParseError::InvalidMinute)?;
    if min >= 60 {
        return Err(DateParseError::InvalidMinute);
    }

    let mut pos = 5usize;
    let mut sec = 0u32;
    if pos < bytes.len() && bytes[pos] == b':' {
        if pos + 3 > bytes.len() {
            return Err(DateParseError::InvalidSecond);
        }
        sec = parse_fixed_u32(&bytes[pos + 1..pos + 3], DateParseError::InvalidSecond)?;
        if sec >= 60 {
            return Err(DateParseError::InvalidSecond);
        }
        pos += 3;
    }

    Ok((
        TimeOfDay {
            hour: hour as u8,
            min: min as u8,
            sec: sec as u8,
        },
        pos,
    ))
}

/// Strictly parses an ISO 8601 calendar date (`YYYY-MM-DD`, or signed extended
/// year `-YYYY-MM-DD` / `+YYYY-MM-DD`).
///
/// Rejects invalid calendar dates (e.g. `2023-02-29`, `2026-04-31`, `2026-13-01`),
/// wrong separators, missing leading zeros on month/day, and trailing characters.
pub fn parse_iso_date(input: &str) -> Result<Date, DateParseError> {
    let bytes = input.as_bytes();
    let (date, consumed) = parse_iso_date_prefix(bytes)?;
    if consumed != bytes.len() {
        return Err(DateParseError::TrailingCharacters);
    }
    Ok(date)
}

/// Formats a [`Date`] as an ISO 8601 string (`YYYY-MM-DD`, or `-YYYY-MM-DD`
/// for negative astronomical years).
pub fn format_iso_date(date: Date) -> String {
    if date.year < 0 {
        format!(
            "-{:04}-{:02}-{:02}",
            date.year.unsigned_abs(),
            date.month,
            date.day
        )
    } else {
        format!("{:04}-{:02}-{:02}", date.year, date.month, date.day)
    }
}

/// Parses an ISO 8601 wall-clock time (`HH:MM:SS` or `HH:MM`).
pub fn parse_iso_time(input: &str) -> Result<TimeOfDay, DateParseError> {
    let bytes = input.as_bytes();
    let (time, consumed) = parse_iso_time_prefix(bytes)?;
    if consumed != bytes.len() {
        return Err(DateParseError::TrailingCharacters);
    }
    Ok(time)
}

/// Formats a [`TimeOfDay`] as `HH:MM:SS` (when `include_seconds`) or `HH:MM`.
pub fn format_iso_time(time: TimeOfDay, include_seconds: bool) -> String {
    if include_seconds {
        format!("{:02}:{:02}:{:02}", time.hour, time.min, time.sec)
    } else {
        format!("{:02}:{:02}", time.hour, time.min)
    }
}

/// Formats a [`TimeOfDay`] in 12-hour clock format (e.g. `"09:30 AM"` or `"12:00:15 PM"`).
pub fn format_time_12h(time: TimeOfDay, include_seconds: bool) -> String {
    let (hour_12, is_pm) = time.to_12h();
    let suffix = if is_pm { "PM" } else { "AM" };
    if include_seconds {
        format!("{:02}:{:02}:{:02} {}", hour_12, time.min, time.sec, suffix)
    } else {
        format!("{:02}:{:02} {}", hour_12, time.min, suffix)
    }
}

/// Strictly parses an ISO 8601 date-time (`YYYY-MM-DDTHH:MM[:SS][Z]` or with a
/// space separator instead of `T`).
pub fn parse_iso_datetime(input: &str) -> Result<DateTime, DateParseError> {
    let bytes = input.as_bytes();
    let (date, pos) = parse_iso_date_prefix(bytes)?;
    if pos >= bytes.len() {
        return Err(DateParseError::InvalidFormat);
    }
    if !matches!(bytes[pos], b'T' | b't' | b' ') {
        return Err(DateParseError::InvalidSeparator);
    }
    let time_bytes = &bytes[pos + 1..];
    let (time, t_consumed) = parse_iso_time_prefix(time_bytes)?;
    let rest = &time_bytes[t_consumed..];
    if !rest.is_empty() && rest != b"Z" && rest != b"z" {
        return Err(DateParseError::TrailingCharacters);
    }
    Ok(DateTime { date, time })
}

/// Formats a [`DateTime`] as an ISO 8601 string.
pub fn format_iso_datetime(
    dt: DateTime,
    include_seconds: bool,
    use_t_separator: bool,
) -> String {
    let sep = if use_t_separator { 'T' } else { ' ' };
    let d = format_iso_date(dt.date);
    let t = format_iso_time(dt.time, include_seconds);
    format!("{d}{sep}{t}")
}

/// Formats a month-year header label such as `"March 2026"`.
pub fn format_month_year(year: i32, month: u8) -> String {
    format!("{} {}", month_name(month), year)
}

// ---------------------------------------------------------------------------
// CalendarViewMode, CalendarStyle & Keyboard action model
// ---------------------------------------------------------------------------

/// Active drill-down view displayed by [`draw_calendar_picker`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CalendarViewMode {
    /// Standard 6×7 day-of-month matrix.
    #[default]
    Days = 0,
    /// 4×3 month selection grid (`Jan`..`Dec`) for `view_year`.
    Months = 1,
    /// 4×3 year selection grid covering 12 consecutive years.
    Years = 2,
}

/// Geometry metrics and optional color overrides for the calendar & time widgets.
///
/// Any `None` color falls back to the active [`crate::types::Style`] palette on
/// [`Context`], so the picker adapts automatically to dark, light, or custom themes.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CalendarStyle {
    /// Width and height of each square day cell in pixels.
    pub cell_size: f32,
    /// Horizontal and vertical gap between adjacent cells.
    pub cell_spacing: f32,
    /// Height of the navigation header bar (`<< < Month YYYY > >>`).
    pub header_height: f32,
    /// Height of the weekday abbreviation row.
    pub weekday_height: f32,
    /// Width of the optional ISO week number column on the left.
    pub week_col_width: f32,
    /// Inner padding between the widget frame and its contents.
    pub padding: f32,
    /// Height of footer action buttons (`Today`, `Clear`).
    pub footer_height: f32,
    /// Corner rounding radius applied to frames and day cells.
    pub rounding: f32,
    /// Width of each numeric spinner column in [`draw_time_picker`].
    pub time_spinner_width: f32,
    /// Height of the numeric display box in each time spinner column.
    pub time_box_height: f32,
    /// Height of the `▲` / `▼` stepper buttons in each time spinner column.
    pub time_arrow_height: f32,
    /// Radius of the optional analog clock preview rendered beside the spinners.
    pub clock_radius: f32,
    /// Optional frame background override (`IM_COL32`).
    pub bg_color: Option<u32>,
    /// Optional outer border override (`IM_COL32`).
    pub border_color: Option<u32>,
    /// Optional selected day/month/year fill override (`IM_COL32`).
    pub selected_color: Option<u32>,
    /// Optional text color on selected cells (`IM_COL32`).
    pub selected_text_color: Option<u32>,
    /// Optional range fill tint between range start and end (`IM_COL32`).
    pub range_color: Option<u32>,
    /// Optional ring/accent color for today's date (`IM_COL32`).
    pub today_color: Option<u32>,
    /// Optional tint for weekend headers and day numbers (`IM_COL32`).
    pub weekend_color: Option<u32>,
    /// Optional hover highlight fill (`IM_COL32`).
    pub hover_color: Option<u32>,
    /// Optional muted text color for overflow/disabled days (`IM_COL32`).
    pub muted_text_color: Option<u32>,
}

impl Default for CalendarStyle {
    fn default() -> Self {
        Self {
            cell_size: 28.0,
            cell_spacing: 2.0,
            header_height: 26.0,
            weekday_height: 20.0,
            week_col_width: 24.0,
            padding: 8.0,
            footer_height: 24.0,
            rounding: 4.0,
            time_spinner_width: 44.0,
            time_box_height: 28.0,
            time_arrow_height: 18.0,
            clock_radius: 30.0,
            bg_color: None,
            border_color: None,
            selected_color: None,
            selected_text_color: None,
            range_color: None,
            today_color: None,
            weekend_color: None,
            hover_color: None,
            muted_text_color: None,
        }
    }
}

impl CalendarStyle {
    /// Compact preset suitable for tight inspector panels.
    pub const fn compact() -> Self {
        Self {
            cell_size: 22.0,
            cell_spacing: 1.0,
            header_height: 22.0,
            weekday_height: 16.0,
            week_col_width: 20.0,
            padding: 5.0,
            footer_height: 20.0,
            rounding: 3.0,
            time_spinner_width: 36.0,
            time_box_height: 22.0,
            time_arrow_height: 15.0,
            clock_radius: 22.0,
            bg_color: None,
            border_color: None,
            selected_color: None,
            selected_text_color: None,
            range_color: None,
            today_color: None,
            weekend_color: None,
            hover_color: None,
            muted_text_color: None,
        }
    }

    /// Computes total pixel width of the 7-column day matrix (excluding padding & week column).
    #[inline]
    pub fn grid_width(&self) -> f32 {
        CALENDAR_GRID_COLS as f32 * self.cell_size
            + (CALENDAR_GRID_COLS - 1) as f32 * self.cell_spacing
    }

    /// Computes total pixel height of the 6-row day matrix.
    #[inline]
    pub fn grid_height(&self) -> f32 {
        CALENDAR_GRID_ROWS as f32 * self.cell_size
            + (CALENDAR_GRID_ROWS - 1) as f32 * self.cell_spacing
    }

    /// Computes total outer widget size for [`draw_calendar_picker`].
    pub fn total_calendar_size(
        &self,
        show_week_numbers: bool,
        show_footer: bool,
    ) -> Vec2 {
        let week_w = if show_week_numbers {
            self.week_col_width + self.cell_spacing * 2.0
        } else {
            0.0
        };
        let w = self.padding * 2.0 + week_w + self.grid_width();
        let footer_h = if show_footer {
            self.cell_spacing * 3.0 + self.footer_height
        } else {
            0.0
        };
        let h = self.padding * 2.0
            + self.header_height
            + self.cell_spacing * 2.0
            + self.weekday_height
            + self.cell_spacing
            + self.grid_height()
            + footer_h;
        Vec2::new(w, h)
    }

    /// Computes total outer widget size for [`draw_time_picker`].
    pub fn total_time_size(
        &self,
        show_seconds: bool,
        time_24h: bool,
        show_analog_clock: bool,
    ) -> Vec2 {
        let cols = if show_seconds { 3 } else { 2 };
        let sep_w = 10.0;
        let spinners_w = cols as f32 * self.time_spinner_width + (cols - 1) as f32 * sep_w;
        let ampm_w = if time_24h { 0.0 } else { 42.0 + 6.0 };
        let clock_w = if show_analog_clock {
            self.clock_radius * 2.0 + 12.0
        } else {
            0.0
        };
        let spinner_h = self.time_arrow_height * 2.0 + self.time_box_height + 4.0;
        let content_h = if show_analog_clock {
            spinner_h.max(self.clock_radius * 2.0)
        } else {
            spinner_h
        };
        Vec2::new(
            self.padding * 2.0 + spinners_w + ampm_w + clock_w,
            self.padding * 2.0 + content_h,
        )
    }
}

/// Computes the bounding rectangle of the 6×7 day matrix inside `widget_rect`.
#[inline]
pub fn month_grid_bounds(
    widget_rect: Rect,
    style: &CalendarStyle,
    show_week_numbers: bool,
) -> Rect {
    let week_w = if show_week_numbers {
        style.week_col_width + style.cell_spacing * 2.0
    } else {
        0.0
    };
    let min_x = widget_rect.min.x + style.padding + week_w;
    let min_y = widget_rect.min.y
        + style.padding
        + style.header_height
        + style.cell_spacing * 2.0
        + style.weekday_height
        + style.cell_spacing;
    Rect::from_pos_size(
        Vec2::new(min_x, min_y),
        Vec2::new(style.grid_width(), style.grid_height()),
    )
}

/// Computes the pixel rectangle for cell `(row, col)` inside `grid_rect`.
#[inline]
pub fn day_cell_rect(grid_rect: Rect, row: usize, col: usize, style: &CalendarStyle) -> Rect {
    let step = style.cell_size + style.cell_spacing;
    let pos = Vec2::new(
        grid_rect.min.x + col as f32 * step,
        grid_rect.min.y + row as f32 * step,
    );
    Rect::from_pos_size(pos, Vec2::splat(style.cell_size))
}

/// Hit-tests `pos` against a 6×7 calendar day grid, returning `Some((row, col))`.
pub fn hit_test_day_cell(
    grid_rect: Rect,
    pos: Vec2,
    style: &CalendarStyle,
) -> Option<(usize, usize)> {
    if !grid_rect.contains(pos) {
        return None;
    }
    let step = style.cell_size + style.cell_spacing;
    if step <= 0.0 {
        return None;
    }
    let rx = pos.x - grid_rect.min.x;
    let ry = pos.y - grid_rect.min.y;
    let col = (rx / step).floor() as isize;
    let row = (ry / step).floor() as isize;
    if col < 0
        || col >= CALENDAR_GRID_COLS as isize
        || row < 0
        || row >= CALENDAR_GRID_ROWS as isize
    {
        return None;
    }
    let local_x = rx - col as f32 * step;
    let local_y = ry - row as f32 * step;
    if local_x <= style.cell_size && local_y <= style.cell_size {
        Some((row as usize, col as usize))
    } else {
        None
    }
}

/// Computes the bounding rectangle of tile `(row, col)` in a 4×3 month/year sub-grid.
#[inline]
pub fn subgrid_tile_rect(
    area_rect: Rect,
    row: usize,
    col: usize,
    spacing: f32,
) -> Rect {
    let cols = 4.0_f32;
    let rows = 3.0_f32;
    let tile_w = ((area_rect.width() - spacing * (cols - 1.0)) / cols).max(1.0);
    let tile_h = ((area_rect.height() - spacing * (rows - 1.0)) / rows).max(1.0);
    let pos = Vec2::new(
        area_rect.min.x + col as f32 * (tile_w + spacing),
        area_rect.min.y + row as f32 * (tile_h + spacing),
    );
    Rect::from_pos_size(pos, Vec2::new(tile_w, tile_h))
}

// ---------------------------------------------------------------------------
// CalendarCell & CalendarGrid (pure data representation)
// ---------------------------------------------------------------------------

/// Metadata for one cell in a 6×7 monthly calendar grid.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CalendarCell {
    /// Exact calendar date represented by this cell.
    pub date: Date,
    /// `true` if `date` belongs to the displayed `(view_year, view_month)`.
    pub in_current_month: bool,
    /// `true` if `date` matches `state.today`.
    pub is_today: bool,
    /// `true` if `date` matches the primary selected date.
    pub is_selected: bool,
    /// `true` if range mode is active and `date` is the normalized range start.
    pub is_range_start: bool,
    /// `true` if range mode is active and `date` is the normalized range end.
    pub is_range_end: bool,
    /// `true` if range mode is active and `date` falls strictly inside or on the range.
    pub is_in_range: bool,
    /// `true` if `date` falls on Saturday or Sunday.
    pub is_weekend: bool,
    /// `true` if `date` is outside `[min_date, max_date]`.
    pub is_disabled: bool,
    /// `true` if `date` holds the keyboard navigation focus cursor.
    pub is_focused: bool,
    /// ISO 8601 week number for this cell's row (`1..=53`).
    pub week_number: u8,
    /// Row index in `0..6`.
    pub row: u8,
    /// Column index in `0..7`.
    pub col: u8,
}

/// Complete 6×7 month grid produced by [`build_calendar_grid`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CalendarGrid {
    pub view_year: i32,
    pub view_month: u8,
    pub first_day_of_week: FirstDayOfWeek,
    /// Week headers ordered left-to-right according to `first_day_of_week`.
    pub weekday_headers: [Weekday; 7],
    /// ISO 8601 week number for each of the 6 visible rows.
    pub week_numbers: [u8; CALENDAR_GRID_ROWS],
    /// Row-major flat array of 42 calendar cells.
    pub cells: [CalendarCell; CALENDAR_GRID_CELLS],
}

impl CalendarGrid {
    /// Returns a reference to the cell at `(row, col)`.
    #[inline]
    pub const fn cell(&self, row: usize, col: usize) -> &CalendarCell {
        &self.cells[row * CALENDAR_GRID_COLS + col]
    }

    /// Finds the grid position `(row, col)` containing `date`, if visible.
    pub fn find_date(&self, date: Date) -> Option<(usize, usize)> {
        for cell in &self.cells {
            if cell.date == date {
                return Some((cell.row as usize, cell.col as usize));
            }
        }
        None
    }
}

/// Builds a pure 6×7 [`CalendarGrid`] snapshot from `state`.
pub fn build_calendar_grid(state: &DatePickerState) -> CalendarGrid {
    let view_year = state.view_year;
    let view_month = state.view_month.clamp(1, 12);
    let first_of_month = first_day_of_month(view_year, view_month);
    let lead = state
        .first_day_of_week
        .column_offset(day_of_week(first_of_month)) as i64;
    let grid_start = add_days(first_of_month, -lead);
    let range = state.normalized_range();

    let dummy_cell = CalendarCell {
        date: grid_start,
        in_current_month: false,
        is_today: false,
        is_selected: false,
        is_range_start: false,
        is_range_end: false,
        is_in_range: false,
        is_weekend: false,
        is_disabled: false,
        is_focused: false,
        week_number: 1,
        row: 0,
        col: 0,
    };
    let mut cells = [dummy_cell; CALENDAR_GRID_CELLS];
    let mut week_numbers = [0u8; CALENDAR_GRID_ROWS];

    for row in 0..CALENDAR_GRID_ROWS {
        let row_monday_ref = add_days(grid_start, (row * CALENDAR_GRID_COLS + 3) as i64);
        let wk = iso_week_date(row_monday_ref).1;
        week_numbers[row] = wk;

        for col in 0..CALENDAR_GRID_COLS {
            let idx = row * CALENDAR_GRID_COLS + col;
            let date = add_days(grid_start, idx as i64);
            let in_current_month = date.year == view_year && date.month == view_month;
            let is_today = state.today == Some(date);
            let is_selected = state.selected == Some(date);
            let (is_range_start, is_range_end, is_in_range) = match range {
                Some((start, end)) if state.range_mode => (
                    date == start,
                    date == end,
                    date >= start && date <= end,
                ),
                _ => (false, false, false),
            };
            cells[idx] = CalendarCell {
                date,
                in_current_month,
                is_today,
                is_selected,
                is_range_start,
                is_range_end,
                is_in_range,
                is_weekend: date.is_weekend(),
                is_disabled: !state.is_date_allowed(date),
                is_focused: state.focused_date == Some(date),
                week_number: wk,
                row: row as u8,
                col: col as u8,
            };
        }
    }

    CalendarGrid {
        view_year,
        view_month,
        first_day_of_week: state.first_day_of_week,
        weekday_headers: state.first_day_of_week.header_order(),
        week_numbers,
        cells,
    }
}

// ---------------------------------------------------------------------------
// DatePickerState
// ---------------------------------------------------------------------------

/// Persistent interactive state for [`draw_calendar_picker`], [`draw_time_picker`],
/// [`draw_datetime_picker`], and [`draw_date_picker_combo`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatePickerState {
    /// Currently selected date (`None` when cleared).
    pub selected: Option<Date>,
    /// Optional second endpoint when `range_mode` is enabled.
    pub range_end: Option<Date>,
    /// Enables two-click inclusive date range selection (`[selected, range_end]`).
    pub range_mode: bool,
    /// Internal toggle tracking whether the next click completes a range.
    pub awaiting_range_end: bool,

    /// Currently displayed month year.
    pub view_year: i32,
    /// Currently displayed month (`1..=12`).
    pub view_month: u8,
    /// Active drill-down view (`Days`, `Months`, or `Years`).
    pub view_mode: CalendarViewMode,

    /// First weekday shown in column `0`.
    pub first_day_of_week: FirstDayOfWeek,
    /// Optional date highlighted as "Today" and jumped to by the Today button.
    pub today: Option<Date>,
    /// Optional inclusive minimum selectable date.
    pub min_date: Option<Date>,
    /// Optional inclusive maximum selectable date.
    pub max_date: Option<Date>,
    /// Optional keyboard focus cursor date.
    pub focused_date: Option<Date>,

    /// Selected wall-clock time of day.
    pub time: TimeOfDay,
    /// Display time in 24-hour format (`true`) or 12-hour AM/PM format (`false`).
    pub time_24h: bool,
    /// Show the seconds column in [`draw_time_picker`].
    pub show_seconds: bool,
    /// Draw a compact analog clock dial beside the numeric spinners.
    pub show_analog_clock: bool,
    /// Step size in seconds for minute/second adjustments when using `step_time`.
    pub time_step_seconds: u32,
    /// When `true`, incrementing hour/min/sec past the max wraps around cleanly.
    pub wrap_time_components: bool,

    /// Show ISO 8601 week numbers in a dedicated column on the left.
    pub show_week_numbers: bool,
    /// Show the footer bar (`Today` / `Clear` buttons).
    pub show_footer: bool,
    /// Show the `Today` button in the footer bar.
    pub show_today_button: bool,
    /// Show the `Clear` button in the footer bar.
    pub show_clear_button: bool,
    /// Include the time picker when using [`draw_date_picker_combo`].
    pub show_time_in_combo: bool,

    /// Editable ISO date text buffer for combo/input synchronization.
    pub input_buf: String,
    /// Last parse error produced by [`Self::commit_input_buf`].
    pub input_error: Option<DateParseError>,
    /// Tracks whether the combo popup is currently open.
    pub popup_open: bool,
    /// Most recent change flag set by the last draw call.
    pub last_changed: bool,
    /// Visual sizing and optional color overrides.
    pub style: CalendarStyle,
}

impl Default for DatePickerState {
    fn default() -> Self {
        Self::new(Date::new(2026, 1, 1))
    }
}

impl DatePickerState {
    /// Creates a new picker initialized to `initial_date` with default settings.
    pub fn new(initial_date: Date) -> Self {
        let valid = initial_date.clamped();
        Self {
            selected: Some(valid),
            range_end: None,
            range_mode: false,
            awaiting_range_end: false,
            view_year: valid.year,
            view_month: valid.month,
            view_mode: CalendarViewMode::Days,
            first_day_of_week: FirstDayOfWeek::Monday,
            today: Some(valid),
            min_date: None,
            max_date: None,
            focused_date: Some(valid),
            time: TimeOfDay::MIDNIGHT,
            time_24h: true,
            show_seconds: true,
            show_analog_clock: true,
            time_step_seconds: 60,
            wrap_time_components: true,
            show_week_numbers: true,
            show_footer: true,
            show_today_button: true,
            show_clear_button: true,
            show_time_in_combo: false,
            input_buf: format_iso_date(valid),
            input_error: None,
            popup_open: false,
            last_changed: false,
            style: CalendarStyle::default(),
        }
    }

    /// Creates a picker pre-populated with a [`DateTime`].
    pub fn with_datetime(dt: DateTime) -> Self {
        let mut s = Self::new(dt.date);
        s.time = dt.time.clamped();
        s.show_time_in_combo = true;
        s.sync_input_buf();
        s
    }

    /// Creates a picker configured in range selection mode with `[start, end]`.
    pub fn with_range(start: Date, end: Date) -> Self {
        let mut s = Self::new(start);
        s.range_mode = true;
        s.set_range(start, end);
        s
    }

    /// Returns the combined selected [`DateTime`], if a date is selected.
    #[inline]
    pub fn selected_datetime(&self) -> Option<DateTime> {
        self.selected.map(|date| DateTime::new(date, self.time))
    }

    /// Sets both date and time, syncing the visible month and text buffer.
    pub fn set_selected_datetime(&mut self, dt: DateTime) {
        let clamped_date = self.clamp_date(dt.date.clamped());
        self.selected = Some(clamped_date);
        self.time = dt.time.clamped();
        self.view_year = clamped_date.year;
        self.view_month = clamped_date.month;
        self.focused_date = Some(clamped_date);
        self.sync_input_buf();
    }

    /// Returns `true` if `date` is within `[min_date, max_date]`.
    #[inline]
    pub fn is_date_allowed(&self, date: Date) -> bool {
        date.is_in_bounds(self.min_date, self.max_date)
    }

    /// Clamps `date` into `[min_date, max_date]` if bounds are configured.
    #[inline]
    pub fn clamp_date(&self, date: Date) -> Date {
        date.clamp_bounds(self.min_date, self.max_date)
    }

    /// Returns the normalized `(start, end)` range tuple with `start <= end`,
    /// or `None` if no primary date is selected.
    pub fn normalized_range(&self) -> Option<(Date, Date)> {
        let start = self.selected?;
        let end = self.range_end.unwrap_or(start);
        if start <= end {
            Some((start, end))
        } else {
            Some((end, start))
        }
    }

    /// Sets an inclusive date range, normalizing so `selected <= range_end`.
    pub fn set_range(&mut self, a: Date, b: Date) {
        let ca = self.clamp_date(a.clamped());
        let cb = self.clamp_date(b.clamped());
        let (lo, hi) = if ca <= cb { (ca, cb) } else { (cb, ca) };
        self.selected = Some(lo);
        self.range_end = Some(hi);
        self.awaiting_range_end = false;
        self.view_year = lo.year;
        self.view_month = lo.month;
        self.focused_date = Some(hi);
        self.sync_input_buf();
    }

    /// Selects a date according to single-date or two-click range rules.
    ///
    /// Returns `false` if the date is disallowed by `[min_date, max_date]`.
    pub fn select_date(&mut self, date: Date) -> bool {
        let date = date.clamped();
        if !self.is_date_allowed(date) {
            return false;
        }
        if self.range_mode {
            if !self.awaiting_range_end || self.selected.is_none() {
                self.selected = Some(date);
                self.range_end = Some(date);
                self.awaiting_range_end = true;
            } else {
                let first = self.selected.unwrap_or(date);
                let (lo, hi) = if first <= date {
                    (first, date)
                } else {
                    (date, first)
                };
                self.selected = Some(lo);
                self.range_end = Some(hi);
                self.awaiting_range_end = false;
            }
        } else {
            self.selected = Some(date);
            self.range_end = None;
            self.awaiting_range_end = false;
        }
        self.view_year = date.year;
        self.view_month = date.month;
        self.focused_date = Some(date);
        self.sync_input_buf();
        self.last_changed = true;
        true
    }

    /// Clears the current selection (and any active range).
    pub fn clear_selection(&mut self) {
        self.selected = None;
        self.range_end = None;
        self.awaiting_range_end = false;
        self.input_buf.clear();
        self.input_error = None;
        self.last_changed = true;
    }

    /// Moves the view to the month containing `date` without modifying `selected`.
    pub fn jump_to_date(&mut self, date: Date) {
        let d = date.clamped();
        self.view_year = d.year;
        self.view_month = d.month;
        self.focused_date = Some(d);
    }

    /// Jumps to `today` (if configured) and selects it if allowed by bounds.
    pub fn jump_to_today(&mut self) -> bool {
        if let Some(today) = self.today {
            self.view_year = today.year;
            self.view_month = today.month;
            self.view_mode = CalendarViewMode::Days;
            self.focused_date = Some(today);
            self.select_date(today)
        } else {
            false
        }
    }

    /// Moves the view backward by one month (`Jan 2026 -> Dec 2025`).
    pub fn prev_month(&mut self) {
        if self.view_month <= 1 {
            self.view_month = 12;
            self.view_year = self.view_year.saturating_sub(1);
        } else {
            self.view_month -= 1;
        }
    }

    /// Moves the view forward by one month (`Dec 2025 -> Jan 2026`).
    pub fn next_month(&mut self) {
        if self.view_month >= 12 {
            self.view_month = 1;
            self.view_year = self.view_year.saturating_add(1);
        } else {
            self.view_month += 1;
        }
    }

    /// Moves the view backward by one year.
    pub fn prev_year(&mut self) {
        self.view_year = self.view_year.saturating_sub(1);
    }

    /// Moves the view forward by one year.
    pub fn next_year(&mut self) {
        self.view_year = self.view_year.saturating_add(1);
    }

    /// Moves the view backward by one 12-year page.
    pub fn prev_decade(&mut self) {
        self.view_year = self.view_year.saturating_sub(YEARS_VIEW_PAGE_SIZE);
    }

    /// Moves the view forward by one 12-year page.
    pub fn next_decade(&mut self) {
        self.view_year = self.view_year.saturating_add(YEARS_VIEW_PAGE_SIZE);
    }

    /// Steps one level up in the drill-down hierarchy (`Days -> Months -> Years`).
    pub fn step_view_up(&mut self) {
        self.view_mode = match self.view_mode {
            CalendarViewMode::Days => CalendarViewMode::Months,
            CalendarViewMode::Months => CalendarViewMode::Years,
            CalendarViewMode::Years => CalendarViewMode::Years,
        };
    }

    /// Cycles view mode (`Days -> Months -> Years -> Days`).
    pub fn cycle_view_mode(&mut self) {
        self.view_mode = match self.view_mode {
            CalendarViewMode::Days => CalendarViewMode::Months,
            CalendarViewMode::Months => CalendarViewMode::Years,
            CalendarViewMode::Years => CalendarViewMode::Days,
        };
    }

    /// Synchronizes `input_buf` from the current `selected` date (and `time` if shown in combo).
    pub fn sync_input_buf(&mut self) {
        self.input_error = None;
        self.input_buf = match self.selected {
            Some(date) if self.show_time_in_combo => {
                format_iso_datetime(DateTime::new(date, self.time), self.show_seconds, false)
            }
            Some(date) => format_iso_date(date),
            None => String::new(),
        };
    }

    /// Parses `input_buf` as an ISO date (or date-time when `show_time_in_combo` is true)
    /// and applies it if valid and within bounds.
    pub fn commit_input_buf(&mut self) -> Result<(), DateParseError> {
        let trimmed = self.input_buf.trim();
        if trimmed.is_empty() {
            self.clear_selection();
            return Ok(());
        }
        if self.show_time_in_combo
            && let Ok(dt) = parse_iso_datetime(trimmed)
        {
            if !self.is_date_allowed(dt.date) {
                self.input_error = Some(DateParseError::OutOfRange);
                return Err(DateParseError::OutOfRange);
            }
            self.time = dt.time;
            self.select_date(dt.date);
            self.input_error = None;
            return Ok(());
        }
        match parse_iso_date(trimmed) {
            Ok(date) => {
                if !self.is_date_allowed(date) {
                    self.input_error = Some(DateParseError::OutOfRange);
                    return Err(DateParseError::OutOfRange);
                }
                self.select_date(date);
                self.input_error = None;
                Ok(())
            }
            Err(err) => {
                self.input_error = Some(err);
                Err(err)
            }
        }
    }

    /// Adjusts the time hour by `delta` (`±1`), respecting `wrap_time_components`.
    pub fn adjust_hour(&mut self, delta: i32) {
        let cur = self.time.hour as i32;
        let next = if self.wrap_time_components {
            (cur + delta).rem_euclid(24)
        } else {
            (cur + delta).clamp(0, 23)
        };
        self.time.hour = next as u8;
        self.last_changed = true;
    }

    /// Adjusts the time minute by `delta`, optionally wrapping or carrying into hours.
    pub fn adjust_minute(&mut self, delta: i32) {
        let cur = self.time.min as i32;
        if self.wrap_time_components {
            let total = cur + delta;
            let carry = total.div_euclid(60);
            self.time.min = total.rem_euclid(60) as u8;
            if carry != 0 {
                self.adjust_hour(carry);
            }
        } else {
            self.time.min = (cur + delta).clamp(0, 59) as u8;
        }
        self.last_changed = true;
    }

    /// Adjusts the time second by `delta`, optionally wrapping or carrying into minutes.
    pub fn adjust_second(&mut self, delta: i32) {
        let cur = self.time.sec as i32;
        if self.wrap_time_components {
            let total = cur + delta;
            let carry = total.div_euclid(60);
            self.time.sec = total.rem_euclid(60) as u8;
            if carry != 0 {
                self.adjust_minute(carry);
            }
        } else {
            self.time.sec = (cur + delta).clamp(0, 59) as u8;
        }
        self.last_changed = true;
    }

    /// Steps the time by `±time_step_seconds`, carrying across midnight onto `selected`.
    pub fn step_time(&mut self, steps: i64) {
        let delta = steps.saturating_mul(self.time_step_seconds.max(1) as i64);
        let (new_time, day_carry) = self.time.add_seconds(delta);
        self.time = new_time;
        if day_carry != 0
            && let Some(date) = self.selected
        {
            let shifted = add_days(date, day_carry);
            if self.is_date_allowed(shifted) {
                self.selected = Some(shifted);
                self.view_year = shifted.year;
                self.view_month = shifted.month;
                self.focused_date = Some(shifted);
            }
        }
        self.sync_input_buf();
        self.last_changed = true;
    }

    /// Processes a single keyboard navigation command on the calendar state.
    ///
    /// Returns `true` if the selected date changed.
    pub fn handle_calendar_key(&mut self, key: Key) -> bool {
        let anchor = self
            .focused_date
            .or(self.selected)
            .or(self.today)
            .unwrap_or_else(|| first_day_of_month(self.view_year, self.view_month));

        match key {
            Key::LeftArrow => {
                let d = add_days(anchor, -1);
                self.jump_to_date(d);
                false
            }
            Key::RightArrow => {
                let d = add_days(anchor, 1);
                self.jump_to_date(d);
                false
            }
            Key::UpArrow => {
                let d = add_days(anchor, -7);
                self.jump_to_date(d);
                false
            }
            Key::DownArrow => {
                let d = add_days(anchor, 7);
                self.jump_to_date(d);
                false
            }
            Key::PageUp => {
                let d = add_months(anchor, -1);
                self.jump_to_date(d);
                false
            }
            Key::PageDown => {
                let d = add_months(anchor, 1);
                self.jump_to_date(d);
                false
            }
            Key::Home => {
                let d = first_day_of_month(anchor.year, anchor.month);
                self.jump_to_date(d);
                false
            }
            Key::End => {
                let d = last_day_of_month(anchor.year, anchor.month);
                self.jump_to_date(d);
                false
            }
            Key::Enter | Key::KeyPadEnter | Key::Space => {
                if self.view_mode == CalendarViewMode::Days {
                    self.select_date(anchor)
                } else {
                    self.view_mode = CalendarViewMode::Days;
                    false
                }
            }
            Key::Escape => {
                if self.view_mode != CalendarViewMode::Days {
                    self.view_mode = match self.view_mode {
                        CalendarViewMode::Years => CalendarViewMode::Months,
                        CalendarViewMode::Months => CalendarViewMode::Days,
                        CalendarViewMode::Days => CalendarViewMode::Days,
                    };
                }
                false
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal drawing helpers (zero-alloc text tables & resolved palette)
// ---------------------------------------------------------------------------

/// Static day label lookup (`"0"`..`"31"`) so the 42-cell grid renders zero allocations per frame.
const DAY_LABELS: [&str; 32] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
];

/// Static zero-padded two-digit lookup (`"00"`..`"59"`) for week numbers and time spinners.
const TWO_DIGIT_LABELS: [&str; 60] = [
    "00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15",
    "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
    "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47",
    "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59",
];

#[inline]
fn day_label(day: u8) -> &'static str {
    DAY_LABELS.get(day as usize).copied().unwrap_or("")
}

#[inline]
fn two_digit_label(val: u8) -> &'static str {
    TWO_DIGIT_LABELS.get(val as usize).copied().unwrap_or("00")
}

#[inline]
fn scale_alpha(col: u32, factor: f32) -> u32 {
    let c = Color::from_u32(col);
    let a = (f32::from(c.a()) * factor.clamp(0.0, 1.0)).round() as u8;
    c.with_alpha(a).to_u32()
}

struct ResolvedPalette {
    bg: u32,
    border: u32,
    text: u32,
    text_muted: u32,
    selected: u32,
    selected_text: u32,
    range_bg: u32,
    today: u32,
    weekend: u32,
    hover: u32,
    held: u32,
    frame_bg: u32,
    header_btn: u32,
    accent: u32,
}

impl ResolvedPalette {
    fn from_ctx(ctx: &Context, style: &CalendarStyle) -> Self {
        let text = ctx.get_color_u32(Col::Text);
        let text_disabled = ctx.get_color_u32(Col::TextDisabled);
        let btn_active = ctx.get_color_u32(Col::ButtonActive);
        let btn_hover = ctx.get_color_u32(Col::ButtonHovered);
        let header_active = ctx.get_color_u32(Col::HeaderActive);
        let accent = ctx.get_color_u32(Col::CheckMark);
        Self {
            bg: style.bg_color.unwrap_or_else(|| ctx.get_color_u32(Col::PopupBg)),
            border: style.border_color.unwrap_or_else(|| ctx.get_color_u32(Col::Border)),
            text,
            text_muted: style.muted_text_color.unwrap_or(text_disabled),
            selected: style.selected_color.unwrap_or(btn_active),
            selected_text: style
                .selected_text_color
                .unwrap_or_else(|| im_col32(255, 255, 255, 255)),
            range_bg: style
                .range_color
                .unwrap_or_else(|| scale_alpha(header_active, 0.38)),
            today: style.today_color.unwrap_or(accent),
            weekend: style
                .weekend_color
                .unwrap_or_else(|| im_col32(220, 145, 130, 255)),
            hover: style.hover_color.unwrap_or_else(|| scale_alpha(btn_hover, 0.65)),
            held: btn_active,
            frame_bg: ctx.get_color_u32(Col::FrameBg),
            header_btn: scale_alpha(ctx.get_color_u32(Col::Button), 0.70),
            accent,
        }
    }
}

#[inline]
fn draw_centered_text(ctx: &mut Context, dl_idx: usize, bb: Rect, col: u32, text: &str) {
    let sz = ctx.fonts.calc_text_size(text);
    let pos = Vec2::new(
        bb.min.x + (bb.width() - sz.x) * 0.5,
        bb.min.y + (bb.height() - sz.y) * 0.5,
    )
    .floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, pos, col, text);
}

fn draw_chevron_glyph(
    ctx: &mut Context,
    dl_idx: usize,
    center: Vec2,
    half: f32,
    col: u32,
    dir: i8, // -1 left, +1 right, -2 up, +2 down
) {
    let (p1, p2, p3) = match dir {
        -1 => (
            Vec2::new(center.x - half * 0.55, center.y),
            Vec2::new(center.x + half * 0.55, center.y - half * 0.75),
            Vec2::new(center.x + half * 0.55, center.y + half * 0.75),
        ),
        1 => (
            Vec2::new(center.x + half * 0.55, center.y),
            Vec2::new(center.x - half * 0.55, center.y - half * 0.75),
            Vec2::new(center.x - half * 0.55, center.y + half * 0.75),
        ),
        -2 => (
            Vec2::new(center.x, center.y - half * 0.55),
            Vec2::new(center.x - half * 0.75, center.y + half * 0.55),
            Vec2::new(center.x + half * 0.75, center.y + half * 0.55),
        ),
        _ => (
            Vec2::new(center.x, center.y + half * 0.55),
            Vec2::new(center.x - half * 0.75, center.y - half * 0.55),
            Vec2::new(center.x + half * 0.75, center.y - half * 0.55),
        ),
    };
    ctx.draw_lists[dl_idx].add_triangle_filled(p1, p2, p3, col);
}

fn draw_nav_button(
    ctx: &mut Context,
    dl_idx: usize,
    str_id: &str,
    bb: Rect,
    palette: &ResolvedPalette,
    rounding: f32,
    label: &str,
) -> bool {
    let id = ctx.current_window().get_id_str(str_id);
    if !ctx.item_add(bb, id) {
        return false;
    }
    let (pressed, hovered, held) = button_behavior(ctx, bb, id, ButtonFlags::NONE);
    let bg = if held && hovered {
        palette.held
    } else if hovered {
        palette.hover
    } else {
        palette.header_btn
    };
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        bb.min,
        bb.max,
        bg,
        rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    draw_centered_text(ctx, dl_idx, bb, palette.text, label);
    pressed
}

/// Renders a compact calendar icon (frame + header bar + tiny day dots) inside `bb`.
fn draw_calendar_icon(ctx: &mut Context, dl_idx: usize, bb: Rect, col: u32) {
    let dl = &mut ctx.draw_lists[dl_idx];
    let pad = 2.0;
    let body = Rect::from_coords(
        bb.min.x + pad,
        bb.min.y + pad + 1.5,
        bb.max.x - pad,
        bb.max.y - pad,
    );
    if body.width() < 6.0 || body.height() < 6.0 {
        return;
    }
    dl.add_rect_ex(body.min, body.max, col, 1.5, DrawFlags::ROUND_CORNERS_ALL, 1.2);
    let bar_y = body.min.y + body.height() * 0.30;
    dl.add_line(
        Vec2::new(body.min.x, bar_y),
        Vec2::new(body.max.x, bar_y),
        col,
        1.2,
    );
    // Two top binding rings.
    let rx1 = body.min.x + body.width() * 0.30;
    let rx2 = body.min.x + body.width() * 0.70;
    dl.add_line(
        Vec2::new(rx1, body.min.y - 2.0),
        Vec2::new(rx1, body.min.y + 1.5),
        col,
        1.2,
    );
    dl.add_line(
        Vec2::new(rx2, body.min.y - 2.0),
        Vec2::new(rx2, body.min.y + 1.5),
        col,
        1.2,
    );
    // Tiny inner day squares.
    let dot_r = 1.0;
    for r in 0..2 {
        for c in 0..3 {
            let cx = body.min.x + body.width() * (0.25 + c as f32 * 0.25);
            let cy = bar_y + (body.max.y - bar_y) * (0.35 + r as f32 * 0.35);
            dl.add_circle_filled_ex(Vec2::new(cx, cy), dot_r, col, 6);
        }
    }
}

/// Renders a crisp analog clock dial reflecting `time`.
fn draw_analog_clock(
    ctx: &mut Context,
    dl_idx: usize,
    center: Vec2,
    radius: f32,
    time: TimeOfDay,
    show_seconds: bool,
    palette: &ResolvedPalette,
) {
    if radius < 8.0 {
        return;
    }
    let dl = &mut ctx.draw_lists[dl_idx];
    dl.add_circle_filled_ex(center, radius, palette.frame_bg, 32);
    dl.add_circle_ex(center, radius, palette.border, 32, 1.2);

    // 12 hour tick marks (longer ticks at 12, 3, 6, 9).
    for i in 0..12 {
        let angle = (i as f32 / 12.0) * TAU - FRAC_PI_2;
        let dir = Vec2::new(angle.cos(), angle.sin());
        let inner_r = if i % 3 == 0 {
            radius * 0.72
        } else {
            radius * 0.84
        };
        let outer_r = radius * 0.94;
        dl.add_line(
            center + dir * inner_r,
            center + dir * outer_r,
            if i % 3 == 0 {
                palette.text
            } else {
                palette.text_muted
            },
            if i % 3 == 0 { 1.6 } else { 1.0 },
        );
    }

    // Hour hand (smoothly interpolated by minutes).
    let hour_frac = ((time.hour % 12) as f32 + time.min as f32 / 60.0) / 12.0;
    let hour_ang = hour_frac * TAU - FRAC_PI_2;
    let hour_tip = center + Vec2::new(hour_ang.cos(), hour_ang.sin()) * (radius * 0.50);
    dl.add_line(center, hour_tip, palette.text, 2.2);

    // Minute hand (smoothly interpolated by seconds).
    let min_frac = (time.min as f32 + time.sec as f32 / 60.0) / 60.0;
    let min_ang = min_frac * TAU - FRAC_PI_2;
    let min_tip = center + Vec2::new(min_ang.cos(), min_ang.sin()) * (radius * 0.72);
    dl.add_line(center, min_tip, palette.text, 1.5);

    // Optional second hand.
    if show_seconds {
        let sec_frac = time.sec as f32 / 60.0;
        let sec_ang = sec_frac * TAU - FRAC_PI_2;
        let sec_tip = center + Vec2::new(sec_ang.cos(), sec_ang.sin()) * (radius * 0.82);
        dl.add_line(center, sec_tip, palette.accent, 1.0);
    }

    // Center cap.
    dl.add_circle_filled_ex(center, 2.2, palette.accent, 10);
}

// ---------------------------------------------------------------------------
// Public immediate-mode widgets
// ---------------------------------------------------------------------------

/// Renders an interactive Gregorian calendar picker widget with `Days`, `Months`,
/// and `Years` drill-down views, optional ISO week numbers, range selection,
/// mouse-wheel month scrolling, keyboard navigation, and `Today`/`Clear` actions.
///
/// Returns `true` if the selection changed during this frame.
pub fn draw_calendar_picker(ctx: &mut Context, state: &mut DatePickerState) -> bool {
    state.last_changed = false;
    if ctx.current_window().skip_items {
        return false;
    }

    let style = state.style;
    let show_footer = state.show_footer && (state.show_today_button || state.show_clear_button);
    let total_size = style.total_calendar_size(state.show_week_numbers, show_footer);
    let origin = ctx.current_window().dc.cursor_pos;
    let widget_bb = Rect::from_pos_size(origin, total_size);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.item_size(total_size, -1.0);
    let root_id = ctx.current_window().get_id_str("##calendar_picker_root");
    if !ctx.item_add(widget_bb, root_id) {
        return false;
    }

    let palette = ResolvedPalette::from_ctx(ctx, &style);
    let mut changed = false;

    // Frame background & border.
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        widget_bb.min,
        widget_bb.max,
        palette.bg,
        style.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    ctx.draw_lists[dl_idx].add_rect_ex(
        widget_bb.min,
        widget_bb.max,
        palette.border,
        style.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    ctx.push_id_str("##rimgui_calendar_picker");

    // -----------------------------------------------------------------------
    // Header bar: [<<] [<] [   Month YYYY   ] [>] [>>]
    // -----------------------------------------------------------------------
    let inner_min_x = widget_bb.min.x + style.padding;
    let inner_max_x = widget_bb.max.x - style.padding;
    let header_y = widget_bb.min.y + style.padding;
    let nav_w = style.header_height.clamp(20.0, 28.0);
    let gap = style.cell_spacing;

    let bb_prev_year = Rect::from_pos_size(Vec2::new(inner_min_x, header_y), Vec2::new(nav_w, style.header_height));
    let bb_prev_month = Rect::from_pos_size(Vec2::new(bb_prev_year.max.x + gap, header_y), Vec2::new(nav_w, style.header_height));
    let bb_next_year = Rect::from_pos_size(Vec2::new(inner_max_x - nav_w, header_y), Vec2::new(nav_w, style.header_height));
    let bb_next_month = Rect::from_pos_size(Vec2::new(bb_next_year.min.x - gap - nav_w, header_y), Vec2::new(nav_w, style.header_height));
    let bb_title = Rect::from_coords(
        bb_prev_month.max.x + gap,
        header_y,
        bb_next_month.min.x - gap,
        header_y + style.header_height,
    );

    if draw_nav_button(ctx, dl_idx, "##cal_prev_yr", bb_prev_year, &palette, style.rounding, "<<") {
        match state.view_mode {
            CalendarViewMode::Years => state.view_year = state.view_year.saturating_sub(YEARS_VIEW_PAGE_SIZE * 4),
            _ => state.prev_decade_or_year(true),
        }
    }
    if draw_nav_button(ctx, dl_idx, "##cal_prev_mo", bb_prev_month, &palette, style.rounding, "<") {
        match state.view_mode {
            CalendarViewMode::Days => state.prev_month(),
            CalendarViewMode::Months => state.prev_year(),
            CalendarViewMode::Years => state.prev_decade(),
        }
    }

    let title_label = match state.view_mode {
        CalendarViewMode::Days => format_month_year(state.view_year, state.view_month),
        CalendarViewMode::Months => format!("{}", state.view_year),
        CalendarViewMode::Years => {
            let start = year_page_start(state.view_year);
            let end = start + YEARS_VIEW_PAGE_SIZE - 1;
            format!("{start}-{end}")
        }
    };
    if draw_nav_button(ctx, dl_idx, "##cal_title", bb_title, &palette, style.rounding, &title_label) {
        state.cycle_view_mode();
    }

    if draw_nav_button(ctx, dl_idx, "##cal_next_mo", bb_next_month, &palette, style.rounding, ">") {
        match state.view_mode {
            CalendarViewMode::Days => state.next_month(),
            CalendarViewMode::Months => state.next_year(),
            CalendarViewMode::Years => state.next_decade(),
        }
    }
    if draw_nav_button(ctx, dl_idx, "##cal_next_yr", bb_next_year, &palette, style.rounding, ">>") {
        match state.view_mode {
            CalendarViewMode::Years => state.view_year = state.view_year.saturating_add(YEARS_VIEW_PAGE_SIZE * 4),
            _ => state.prev_decade_or_year(false),
        }
    }

    // -----------------------------------------------------------------------
    // Mouse wheel navigation when hovering inside the widget
    // -----------------------------------------------------------------------
    if widget_bb.contains(ctx.io.mouse_pos)
        && ctx.is_window_hovered(HoveredFlags::NONE)
        && ctx.io.mouse_wheel.abs() >= 0.5
    {
        if ctx.io.mouse_wheel > 0.0 {
            match state.view_mode {
                CalendarViewMode::Days => state.prev_month(),
                CalendarViewMode::Months => state.prev_year(),
                CalendarViewMode::Years => state.prev_decade(),
            }
        } else {
            match state.view_mode {
                CalendarViewMode::Days => state.next_month(),
                CalendarViewMode::Months => state.next_year(),
                CalendarViewMode::Years => state.next_decade(),
            }
        }
    }

    // -----------------------------------------------------------------------
    // Keyboard navigation when focused inside this calendar window
    // -----------------------------------------------------------------------
    if ctx.io.want_capture_keyboard || widget_bb.contains(ctx.io.mouse_pos) {
        for key in [
            Key::LeftArrow,
            Key::RightArrow,
            Key::UpArrow,
            Key::DownArrow,
            Key::PageUp,
            Key::PageDown,
            Key::Home,
            Key::End,
            Key::Enter,
            Key::KeyPadEnter,
            Key::Escape,
        ] {
            if ctx.io.is_key_pressed(key, true) && state.handle_calendar_key(key) {
                changed = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Content area: Days (6x7), Months (4x3), or Years (4x3)
    // -----------------------------------------------------------------------
    let grid_rect = month_grid_bounds(widget_bb, &style, state.show_week_numbers);
    let body_top = header_y + style.header_height + style.cell_spacing * 2.0;
    let body_rect = Rect::from_coords(inner_min_x, body_top, inner_max_x, grid_rect.max.y);

    match state.view_mode {
        CalendarViewMode::Days => {
            let snapshot = build_calendar_grid(state);
            let wk_header_y = body_top;

            // Optional "Wk" label above the ISO week-number column.
            if state.show_week_numbers {
                let wk_hdr_bb = Rect::from_pos_size(
                    Vec2::new(inner_min_x, wk_header_y),
                    Vec2::new(style.week_col_width, style.weekday_height),
                );
                draw_centered_text(ctx, dl_idx, wk_hdr_bb, palette.text_muted, "Wk");
                let sep_x = inner_min_x + style.week_col_width + style.cell_spacing;
                ctx.draw_lists[dl_idx].add_line(
                    Vec2::new(sep_x, wk_header_y + 2.0),
                    Vec2::new(sep_x, grid_rect.max.y - 2.0),
                    scale_alpha(palette.border, 0.70),
                    1.0,
                );
            }

            // Weekday column headers.
            for col in 0..CALENDAR_GRID_COLS {
                let wd = snapshot.weekday_headers[col];
                let x = grid_rect.min.x + col as f32 * (style.cell_size + style.cell_spacing);
                let hdr_bb = Rect::from_pos_size(
                    Vec2::new(x, wk_header_y),
                    Vec2::new(style.cell_size, style.weekday_height),
                );
                let col_u32 = if wd.is_weekend() {
                    palette.weekend
                } else {
                    palette.text_muted
                };
                draw_centered_text(ctx, dl_idx, hdr_bb, col_u32, wd.two_char_name());
            }

            // 6 rows x 7 columns of day cells.
            for row in 0..CALENDAR_GRID_ROWS {
                if state.show_week_numbers {
                    let row_y = grid_rect.min.y + row as f32 * (style.cell_size + style.cell_spacing);
                    let wk_bb = Rect::from_pos_size(
                        Vec2::new(inner_min_x, row_y),
                        Vec2::new(style.week_col_width, style.cell_size),
                    );
                    draw_centered_text(
                        ctx,
                        dl_idx,
                        wk_bb,
                        palette.text_muted,
                        two_digit_label(snapshot.week_numbers[row]),
                    );
                }

                for col in 0..CALENDAR_GRID_COLS {
                    let cell = snapshot.cell(row, col);
                    let bb = day_cell_rect(grid_rect, row, col, &style);
                    let cell_idx = (row * CALENDAR_GRID_COLS + col) as i32;
                    ctx.push_id_int(cell_idx);
                    let id = ctx.current_window().get_id_int(cell_idx);
                    let added = ctx.item_add(bb, id);
                    let (pressed, hovered, held) = if added && !cell.is_disabled {
                        button_behavior(ctx, bb, id, ButtonFlags::NONE)
                    } else {
                        (false, false, false)
                    };
                    ctx.pop_id();

                    // Range highlight strip behind start/middle/end cells.
                    if cell.is_in_range {
                        let expand_l = if !cell.is_range_start && col > 0 {
                            style.cell_spacing * 0.5
                        } else {
                            0.0
                        };
                        let expand_r = if !cell.is_range_end && col + 1 < CALENDAR_GRID_COLS {
                            style.cell_spacing * 0.5
                        } else {
                            0.0
                        };
                        let strip = Rect::from_coords(
                            bb.min.x - expand_l,
                            bb.min.y + 1.0,
                            bb.max.x + expand_r,
                            bb.max.y - 1.0,
                        );
                        ctx.draw_lists[dl_idx].add_rect_filled_ex(
                            strip.min,
                            strip.max,
                            palette.range_bg,
                            if cell.is_range_start || cell.is_range_end {
                                style.rounding
                            } else {
                                0.0
                            },
                            DrawFlags::ROUND_CORNERS_ALL,
                        );
                    }

                    // Active cell fill (selected / range endpoint / pressed / hovered).
                    let is_endpoint = cell.is_selected || cell.is_range_start || cell.is_range_end;
                    if is_endpoint {
                        ctx.draw_lists[dl_idx].add_rect_filled_ex(
                            bb.min,
                            bb.max,
                            palette.selected,
                            style.rounding,
                            DrawFlags::ROUND_CORNERS_ALL,
                        );
                    } else if held && hovered {
                        ctx.draw_lists[dl_idx].add_rect_filled_ex(
                            bb.min,
                            bb.max,
                            palette.held,
                            style.rounding,
                            DrawFlags::ROUND_CORNERS_ALL,
                        );
                    } else if hovered {
                        ctx.draw_lists[dl_idx].add_rect_filled_ex(
                            bb.min,
                            bb.max,
                            palette.hover,
                            style.rounding,
                            DrawFlags::ROUND_CORNERS_ALL,
                        );
                    }

                    // Today indicator ring.
                    if cell.is_today && !is_endpoint {
                        ctx.draw_lists[dl_idx].add_rect_ex(
                            bb.min,
                            bb.max,
                            palette.today,
                            style.rounding,
                            DrawFlags::ROUND_CORNERS_ALL,
                            1.5,
                        );
                    } else if cell.is_focused && !is_endpoint {
                        ctx.draw_lists[dl_idx].add_rect_ex(
                            bb.min,
                            bb.max,
                            scale_alpha(palette.accent, 0.70),
                            style.rounding,
                            DrawFlags::ROUND_CORNERS_ALL,
                            1.0,
                        );
                    }

                    // Day number text color.
                    let text_col = if cell.is_disabled {
                        scale_alpha(palette.text_muted, 0.45)
                    } else if is_endpoint {
                        palette.selected_text
                    } else if !cell.in_current_month {
                        palette.text_muted
                    } else if cell.is_weekend {
                        palette.weekend
                    } else {
                        palette.text
                    };
                    draw_centered_text(ctx, dl_idx, bb, text_col, day_label(cell.date.day));

                    // Handle click selection.
                    if pressed && state.select_date(cell.date) {
                        ctx.mark_item_edited(id);
                        changed = true;
                    }
                }
            }
        }
        CalendarViewMode::Months => {
            for m in 1u8..=12 {
                let idx = (m - 1) as usize;
                let row = idx / 4;
                let col = idx % 4;
                let bb = subgrid_tile_rect(body_rect, row, col, style.cell_spacing * 2.0);
                let id = ctx.current_window().get_id_int(1000 + m as i32);
                let (pressed, hovered, held) = if ctx.item_add(bb, id) {
                    button_behavior(ctx, bb, id, ButtonFlags::NONE)
                } else {
                    (false, false, false)
                };
                let is_selected = state
                    .selected
                    .is_some_and(|d| d.year == state.view_year && d.month == m);
                let is_current_view = state.view_month == m;
                let bg = if is_selected {
                    palette.selected
                } else if held && hovered {
                    palette.held
                } else if hovered {
                    palette.hover
                } else {
                    palette.frame_bg
                };
                ctx.draw_lists[dl_idx].add_rect_filled_ex(
                    bb.min,
                    bb.max,
                    bg,
                    style.rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
                if is_current_view && !is_selected {
                    ctx.draw_lists[dl_idx].add_rect_ex(
                        bb.min,
                        bb.max,
                        palette.today,
                        style.rounding,
                        DrawFlags::ROUND_CORNERS_ALL,
                        1.4,
                    );
                }
                let text_col = if is_selected {
                    palette.selected_text
                } else {
                    palette.text
                };
                draw_centered_text(ctx, dl_idx, bb, text_col, month_short_name(m));
                if pressed {
                    state.view_month = m;
                    state.view_mode = CalendarViewMode::Days;
                }
            }
        }
        CalendarViewMode::Years => {
            let page_start = year_page_start(state.view_year);
            for i in 0..YEARS_VIEW_PAGE_SIZE {
                let year = page_start + i;
                let row = (i / 4) as usize;
                let col = (i % 4) as usize;
                let bb = subgrid_tile_rect(body_rect, row, col, style.cell_spacing * 2.0);
                let id = ctx.current_window().get_id_int(2000 + i);
                let (pressed, hovered, held) = if ctx.item_add(bb, id) {
                    button_behavior(ctx, bb, id, ButtonFlags::NONE)
                } else {
                    (false, false, false)
                };
                let is_selected = state.selected.is_some_and(|d| d.year == year);
                let is_today_year = state.today.is_some_and(|d| d.year == year);
                let bg = if is_selected {
                    palette.selected
                } else if held && hovered {
                    palette.held
                } else if hovered {
                    palette.hover
                } else {
                    palette.frame_bg
                };
                ctx.draw_lists[dl_idx].add_rect_filled_ex(
                    bb.min,
                    bb.max,
                    bg,
                    style.rounding,
                    DrawFlags::ROUND_CORNERS_ALL,
                );
                if is_today_year && !is_selected {
                    ctx.draw_lists[dl_idx].add_rect_ex(
                        bb.min,
                        bb.max,
                        palette.today,
                        style.rounding,
                        DrawFlags::ROUND_CORNERS_ALL,
                        1.4,
                    );
                }
                let text_col = if is_selected {
                    palette.selected_text
                } else {
                    palette.text
                };
                let yr_label = format!("{year}");
                draw_centered_text(ctx, dl_idx, bb, text_col, &yr_label);
                if pressed {
                    state.view_year = year;
                    state.view_mode = CalendarViewMode::Months;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Footer bar: [Today]  [Clear]
    // -----------------------------------------------------------------------
    if show_footer {
        let footer_y = grid_rect.max.y + style.cell_spacing * 3.0;
        let avail_w = inner_max_x - inner_min_x;
        let btn_count = u8::from(state.show_today_button) + u8::from(state.show_clear_button);
        let btn_w = if btn_count == 2 {
            (avail_w - style.cell_spacing * 2.0) * 0.5
        } else {
            avail_w
        };
        let mut bx = inner_min_x;

        if state.show_today_button {
            let bb = Rect::from_pos_size(Vec2::new(bx, footer_y), Vec2::new(btn_w, style.footer_height));
            if draw_nav_button(ctx, dl_idx, "##cal_today", bb, &palette, style.rounding, "Today")
                && state.jump_to_today()
            {
                changed = true;
            }
            bx = bb.max.x + style.cell_spacing * 2.0;
        }
        if state.show_clear_button {
            let bb = Rect::from_pos_size(Vec2::new(bx, footer_y), Vec2::new(btn_w, style.footer_height));
            if draw_nav_button(ctx, dl_idx, "##cal_clear", bb, &palette, style.rounding, "Clear") {
                state.clear_selection();
                changed = true;
            }
        }
    }

    ctx.pop_id();
    state.last_changed = changed;
    changed
}

impl DatePickerState {
    /// Internal helper used by the `<<` / `>>` header buttons.
    #[inline]
    fn prev_decade_or_year(&mut self, back: bool) {
        match (self.view_mode, back) {
            (CalendarViewMode::Months, true) => self.prev_decade(),
            (CalendarViewMode::Months, false) => self.next_decade(),
            (_, true) => self.prev_year(),
            (_, false) => self.next_year(),
        }
    }
}

/// Renders an interactive time-of-day spinner widget (hours, minutes, optional
/// seconds, optional 12-hour `AM`/`PM` toggle, and optional analog clock face).
///
/// Mouse-wheel scrolling over each numeric column increments/decrements that field.
/// Returns `true` if `state.time` changed during this frame.
pub fn draw_time_picker(ctx: &mut Context, state: &mut DatePickerState) -> bool {
    state.last_changed = false;
    if ctx.current_window().skip_items {
        return false;
    }

    let style = state.style;
    let total_size =
        style.total_time_size(state.show_seconds, state.time_24h, state.show_analog_clock);
    let origin = ctx.current_window().dc.cursor_pos;
    let widget_bb = Rect::from_pos_size(origin, total_size);
    let dl_idx = ctx.current_window().draw_list_idx;

    ctx.item_size(total_size, -1.0);
    let root_id = ctx.current_window().get_id_str("##time_picker_root");
    if !ctx.item_add(widget_bb, root_id) {
        return false;
    }

    let palette = ResolvedPalette::from_ctx(ctx, &style);
    let mut changed = false;

    // Frame background & border.
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        widget_bb.min,
        widget_bb.max,
        palette.bg,
        style.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    ctx.draw_lists[dl_idx].add_rect_ex(
        widget_bb.min,
        widget_bb.max,
        palette.border,
        style.rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    ctx.push_id_str("##rimgui_time_picker");

    let spinner_h = style.time_arrow_height * 2.0 + style.time_box_height + 4.0;
    let start_y = widget_bb.min.y + (total_size.y - spinner_h) * 0.5;
    let mut cur_x = widget_bb.min.x + style.padding;
    let sep_w = 10.0;
    let col_count: usize = if state.show_seconds { 3 } else { 2 };

    let (hour_12, is_pm) = state.time.to_12h();

    for col in 0..col_count {
        let up_bb = Rect::from_pos_size(
            Vec2::new(cur_x, start_y),
            Vec2::new(style.time_spinner_width, style.time_arrow_height),
        );
        let box_bb = Rect::from_pos_size(
            Vec2::new(cur_x, up_bb.max.y + 2.0),
            Vec2::new(style.time_spinner_width, style.time_box_height),
        );
        let dn_bb = Rect::from_pos_size(
            Vec2::new(cur_x, box_bb.max.y + 2.0),
            Vec2::new(style.time_spinner_width, style.time_arrow_height),
        );

        ctx.push_id_int(col as i32);

        // Up button (▲).
        let up_id = ctx.current_window().get_id_str("##tp_up");
        let (up_pressed, up_hov, up_held) = if ctx.item_add(up_bb, up_id) {
            button_behavior(ctx, up_bb, up_id, ButtonFlags::NONE)
        } else {
            (false, false, false)
        };
        let up_bg = if up_held && up_hov {
            palette.held
        } else if up_hov {
            palette.hover
        } else {
            palette.header_btn
        };
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            up_bb.min,
            up_bb.max,
            up_bg,
            style.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        draw_chevron_glyph(ctx, dl_idx, up_bb.center(), 4.5, palette.text, -2);

        // Numeric display box.
        let box_id = ctx.current_window().get_id_str("##tp_val");
        let _ = ctx.item_add(box_bb, box_id);
        let box_hovered = box_bb.contains(ctx.io.mouse_pos);
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            box_bb.min,
            box_bb.max,
            palette.frame_bg,
            style.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        ctx.draw_lists[dl_idx].add_rect_ex(
            box_bb.min,
            box_bb.max,
            if box_hovered {
                palette.accent
            } else {
                palette.border
            },
            style.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
            1.0,
        );
        let num_val = match col {
            0 => {
                if state.time_24h {
                    state.time.hour
                } else {
                    hour_12
                }
            }
            1 => state.time.min,
            _ => state.time.sec,
        };
        draw_centered_text(ctx, dl_idx, box_bb, palette.text, two_digit_label(num_val));

        // Down button (▼).
        let dn_id = ctx.current_window().get_id_str("##tp_dn");
        let (dn_pressed, dn_hov, dn_held) = if ctx.item_add(dn_bb, dn_id) {
            button_behavior(ctx, dn_bb, dn_id, ButtonFlags::NONE)
        } else {
            (false, false, false)
        };
        let dn_bg = if dn_held && dn_hov {
            palette.held
        } else if dn_hov {
            palette.hover
        } else {
            palette.header_btn
        };
        ctx.draw_lists[dl_idx].add_rect_filled_ex(
            dn_bb.min,
            dn_bb.max,
            dn_bg,
            style.rounding,
            DrawFlags::ROUND_CORNERS_ALL,
        );
        draw_chevron_glyph(ctx, dl_idx, dn_bb.center(), 4.5, palette.text, 2);

        // Mouse-wheel adjustment over the numeric box.
        let wheel_delta = if box_hovered
            && ctx.is_window_hovered(HoveredFlags::NONE)
            && ctx.io.mouse_wheel.abs() >= 0.5
        {
            if ctx.io.mouse_wheel > 0.0 { 1 } else { -1 }
        } else {
            0
        };

        let delta = i32::from(up_pressed) - i32::from(dn_pressed) + wheel_delta;
        if delta != 0 {
            match col {
                0 => state.adjust_hour(delta),
                1 => state.adjust_minute(delta),
                _ => state.adjust_second(delta),
            }
            state.sync_input_buf();
            ctx.mark_item_edited(box_id);
            changed = true;
        }

        ctx.pop_id();

        cur_x += style.time_spinner_width;
        if col + 1 < col_count {
            let sep_bb = Rect::from_pos_size(
                Vec2::new(cur_x, box_bb.min.y),
                Vec2::new(sep_w, style.time_box_height),
            );
            draw_centered_text(ctx, dl_idx, sep_bb, palette.text, ":");
            cur_x += sep_w;
        }
    }

    // Optional 12-hour AM / PM toggle button.
    if !state.time_24h {
        cur_x += 6.0;
        let ampm_bb = Rect::from_pos_size(
            Vec2::new(cur_x, start_y + style.time_arrow_height + 2.0),
            Vec2::new(42.0, style.time_box_height),
        );
        let label = if is_pm { "PM" } else { "AM" };
        if draw_nav_button(ctx, dl_idx, "##tp_ampm", ampm_bb, &palette, style.rounding, label) {
            state.time = state.time.toggle_am_pm();
            state.sync_input_buf();
            changed = true;
        }
        cur_x += 42.0;
    }

    // Optional compact analog clock face preview.
    if state.show_analog_clock {
        let clock_center = Vec2::new(
            cur_x + 12.0 + style.clock_radius,
            widget_bb.min.y + total_size.y * 0.5,
        );
        draw_analog_clock(
            ctx,
            dl_idx,
            clock_center,
            style.clock_radius,
            state.time,
            state.show_seconds,
            &palette,
        );
    }

    ctx.pop_id();
    state.last_changed = changed;
    changed
}

/// Renders a combined date-and-time picker stacking [`draw_calendar_picker`]
/// above [`draw_time_picker`] with an ISO 8601 summary readout.
pub fn draw_datetime_picker(ctx: &mut Context, state: &mut DatePickerState) -> bool {
    let date_changed = draw_calendar_picker(ctx, state);
    ctx.spacing();
    let time_changed = draw_time_picker(ctx, state);
    let summary = match state.selected_datetime() {
        Some(dt) => format_iso_datetime(dt, state.show_seconds, true),
        None => String::from("(none)"),
    };
    crate::widgets::text_disabled(ctx, &summary);
    let any = date_changed || time_changed;
    state.last_changed = any;
    any
}

/// Renders a compact combo button showing the selected ISO date (plus a vector
/// calendar icon) that opens a popup containing [`draw_calendar_picker`] and,
/// when `state.show_time_in_combo` is `true`, [`draw_time_picker`].
///
/// Returns `true` if the selected date or time changed during this frame.
pub fn draw_date_picker_combo(
    ctx: &mut Context,
    label: &str,
    state: &mut DatePickerState,
) -> bool {
    if ctx.current_window().skip_items {
        return false;
    }
    let dl_idx = ctx.current_window().draw_list_idx;
    let frame_h = ctx.get_frame_height();
    let fp = ctx.style.frame_padding;
    let display_text = match state.selected {
        Some(d) if state.show_time_in_combo => {
            format_iso_datetime(DateTime::new(d, state.time), state.show_seconds, false)
        }
        Some(d) => format_iso_date(d),
        None => String::from("Select date..."),
    };
    let text_sz = ctx.fonts.calc_text_size(&display_text);
    let icon_w = frame_h;
    let box_w = (icon_w + text_sz.x + fp.x * 3.0).max(128.0);
    let pos = ctx.current_window().dc.cursor_pos;
    let box_bb = Rect::from_pos_size(pos, Vec2::new(box_w, frame_h));

    let label_visible = crate::types::find_rendered_text_end(label);
    let label_sz = ctx.fonts.calc_text_size(label_visible);
    let total_w = box_w
        + if label_sz.x > 0.0 {
            ctx.style.item_inner_spacing.x + label_sz.x
        } else {
            0.0
        };
    ctx.item_size(Vec2::new(total_w, frame_h), fp.y);

    let btn_id = ctx.current_window().get_id_str(label);
    if !ctx.item_add(box_bb, btn_id) {
        return false;
    }
    let (pressed, hovered, held) = button_behavior(ctx, box_bb, btn_id, ButtonFlags::NONE);

    let palette = ResolvedPalette::from_ctx(ctx, &state.style);
    let bg = if held && hovered {
        palette.held
    } else if hovered {
        palette.hover
    } else {
        palette.frame_bg
    };
    ctx.draw_lists[dl_idx].add_rect_filled_ex(
        box_bb.min,
        box_bb.max,
        bg,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
    );
    ctx.draw_lists[dl_idx].add_rect_ex(
        box_bb.min,
        box_bb.max,
        palette.border,
        ctx.style.frame_rounding,
        DrawFlags::ROUND_CORNERS_ALL,
        1.0,
    );

    let text_pos = Vec2::new(box_bb.min.x + fp.x, box_bb.min.y + (frame_h - text_sz.y) * 0.5).floor();
    ctx.draw_lists[dl_idx].add_text_with_atlas(
        &ctx.fonts,
        text_pos,
        if state.selected.is_some() {
            palette.text
        } else {
            palette.text_muted
        },
        &display_text,
    );

    let icon_bb = Rect::from_pos_size(
        Vec2::new(box_bb.max.x - icon_w, box_bb.min.y),
        Vec2::splat(icon_w),
    );
    draw_calendar_icon(ctx, dl_idx, icon_bb, palette.text_muted);

    if !label_visible.is_empty() {
        let lbl_pos = Vec2::new(
            box_bb.max.x + ctx.style.item_inner_spacing.x,
            box_bb.min.y + fp.y,
        );
        ctx.draw_lists[dl_idx].add_text_with_atlas(&ctx.fonts, lbl_pos, palette.text, label_visible);
    }

    let popup_id = format!("##calendar_popup_{label}");
    if pressed {
        ctx.open_popup(&popup_id);
        ctx.set_next_window_pos(
            Vec2::new(box_bb.min.x, box_bb.max.y + 2.0),
            crate::types::Cond::APPEARING,
        );
        state.popup_open = true;
    }

    let mut changed = false;
    if ctx.begin_popup_ex(&popup_id, WindowFlags::ALWAYS_AUTO_RESIZE | WindowFlags::NO_MOVE) {
        state.popup_open = true;
        let date_changed = draw_calendar_picker(ctx, state);
        if date_changed {
            changed = true;
            if !state.range_mode && !state.show_time_in_combo {
                ctx.close_current_popup();
                state.popup_open = false;
            }
        }
        if state.show_time_in_combo {
            ctx.spacing();
            if draw_time_picker(ctx, state) {
                changed = true;
            }
        }
        ctx.end_popup();
    } else {
        state.popup_open = false;
    }

    state.last_changed = changed;
    changed
}

// ---------------------------------------------------------------------------
// Exhaustive unit & headless multi-frame widget tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Cond, MouseButton};

    // -----------------------------------------------------------------------
    // Helper to perform a full hover -> mouse-down -> mouse-up click sequence
    // -----------------------------------------------------------------------

    fn render_calendar_once(ctx: &mut Context, state: &mut DatePickerState) -> (Vec2, bool) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(480.0, 520.0), Cond::ALWAYS);
        let mut origin = Vec2::ZERO;
        let mut changed = false;
        if ctx.begin("CalendarWidgetTest") {
            origin = ctx.current_window().dc.cursor_pos;
            changed = draw_calendar_picker(ctx, state);
        }
        ctx.end();
        let data = ctx.render();
        assert!(data.valid);
        (origin, changed)
    }

    fn click_calendar_at(ctx: &mut Context, state: &mut DatePickerState, pos: Vec2) -> bool {
        ctx.add_mouse_pos_event(pos.x, pos.y);
        let _ = render_calendar_once(ctx, state);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        let (_, c1) = render_calendar_once(ctx, state);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let (_, c2) = render_calendar_once(ctx, state);
        c1 || c2
    }

    fn render_time_once(ctx: &mut Context, state: &mut DatePickerState) -> (Vec2, bool) {
        ctx.new_frame();
        ctx.set_next_window_pos(Vec2::new(20.0, 20.0), Cond::ALWAYS);
        ctx.set_next_window_size(Vec2::new(480.0, 320.0), Cond::ALWAYS);
        let mut origin = Vec2::ZERO;
        let mut changed = false;
        if ctx.begin("TimeWidgetTest") {
            origin = ctx.current_window().dc.cursor_pos;
            changed = draw_time_picker(ctx, state);
        }
        ctx.end();
        let data = ctx.render();
        assert!(data.valid);
        (origin, changed)
    }

    fn click_time_at(ctx: &mut Context, state: &mut DatePickerState, pos: Vec2) -> bool {
        ctx.add_mouse_pos_event(pos.x, pos.y);
        let _ = render_time_once(ctx, state);
        ctx.add_mouse_button_event(MouseButton::Left, true);
        let (_, c1) = render_time_once(ctx, state);
        ctx.add_mouse_button_event(MouseButton::Left, false);
        let (_, c2) = render_time_once(ctx, state);
        c1 || c2
    }

    // -----------------------------------------------------------------------
    // Leap year & days_in_month / days_in_year
    // -----------------------------------------------------------------------

    #[test]
    fn leap_year_gregorian_rules() {
        let leaps = [-800, -400, -4, 0, 4, 1600, 1996, 2000, 2004, 2020, 2024, 2028, 2400];
        for y in leaps {
            assert!(is_leap_year(y), "expected {y} to be a leap year");
            assert_eq!(days_in_year(y), 366);
            assert_eq!(days_in_month(y, 2), 29);
        }

        let commons = [-500, -300, -200, -100, -1, 1, 1700, 1800, 1900, 1999, 2023, 2025, 2026, 2100, 2200, 2300];
        for y in commons {
            assert!(!is_leap_year(y), "expected {y} to be a common year");
            assert_eq!(days_in_year(y), 365);
            assert_eq!(days_in_month(y, 2), 28);
        }
    }

    #[test]
    fn days_in_month_all_months_and_invalid() {
        let common = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        let leap = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        for m in 1u8..=12 {
            assert_eq!(days_in_month(2025, m), common[(m - 1) as usize]);
            assert_eq!(days_in_month(2024, m), leap[(m - 1) as usize]);
        }
        assert_eq!(days_in_month(2024, 0), 0);
        assert_eq!(days_in_month(2024, 13), 0);
        assert_eq!(days_in_month(2024, 255), 0);
        assert_eq!(month_name(0), "");
        assert_eq!(month_name(1), "January");
        assert_eq!(month_name(12), "December");
        assert_eq!(month_name(13), "");
        assert_eq!(month_short_name(2), "Feb");
        assert_eq!(quarter(1), 1);
        assert_eq!(quarter(3), 1);
        assert_eq!(quarter(4), 2);
        assert_eq!(quarter(7), 3);
        assert_eq!(quarter(12), 4);
        assert_eq!(quarter(0), 0);
    }

    // -----------------------------------------------------------------------
    // Epoch conversion & exhaustive 200-year roundtrip
    // -----------------------------------------------------------------------

    #[test]
    fn days_since_epoch_known_anchors() {
        assert_eq!(days_since_epoch(Date::new(1970, 1, 1)), 0);
        assert_eq!(days_since_epoch(Date::new(1970, 1, 2)), 1);
        assert_eq!(days_since_epoch(Date::new(1969, 12, 31)), -1);
        assert_eq!(days_since_epoch(Date::new(1900, 1, 1)), -25_567);
        assert_eq!(days_since_epoch(Date::new(2000, 1, 1)), 10_957);
        assert_eq!(days_since_epoch(Date::new(2000, 2, 29)), 11_016);
        assert_eq!(days_since_epoch(Date::new(2024, 2, 29)), 19_782);
        assert_eq!(days_since_epoch(Date::new(2038, 1, 19)), 24_855);

        // Year 0 <-> -1 boundary (no gap in astronomical year numbering).
        assert_eq!(
            days_since_epoch(Date::new(0, 1, 1)) - days_since_epoch(Date::new(-1, 12, 31)),
            1
        );
        // Leap day 0000-02-29 exists and sits between Feb 28 and Mar 1.
        assert_eq!(
            days_since_epoch(Date::new(0, 3, 1)) - days_since_epoch(Date::new(0, 2, 28)),
            2
        );
    }

    #[test]
    fn epoch_roundtrip_exhaustive_1899_to_2101() {
        let mut prev_days: Option<i64> = None;
        let mut count = 0usize;
        for year in 1899..=2101 {
            for month in 1u8..=12 {
                let dim = days_in_month(year, month);
                for day in 1u8..=dim {
                    let d = Date::new(year, month, day);
                    assert!(d.is_valid());
                    let days = days_since_epoch(d);
                    let back = date_from_days_since_epoch(days);
                    assert_eq!(back, d, "roundtrip failed for {d:?} (days={days})");
                    if let Some(p) = prev_days {
                        assert_eq!(days, p + 1, "non-monotonic at {d:?}");
                    }
                    prev_days = Some(days);
                    count += 1;
                }
            }
        }
        assert!(count > 73_000);
    }

    // -----------------------------------------------------------------------
    // Weekday, day_of_year, ISO week date
    // -----------------------------------------------------------------------

    #[test]
    fn day_of_week_historical_anchors() {
        assert_eq!(day_of_week(Date::new(1776, 7, 4)), Weekday::Thursday);
        assert_eq!(day_of_week(Date::new(1969, 7, 20)), Weekday::Sunday);
        assert_eq!(day_of_week(Date::new(1970, 1, 1)), Weekday::Thursday);
        assert_eq!(day_of_week(Date::new(2000, 1, 1)), Weekday::Saturday);
        assert_eq!(day_of_week(Date::new(2000, 2, 29)), Weekday::Tuesday);
        assert_eq!(day_of_week(Date::new(2024, 2, 29)), Weekday::Thursday);
        assert_eq!(day_of_week(Date::new(2026, 12, 19)), Weekday::Saturday);
        assert_eq!(day_of_week(Date::new(2100, 3, 1)), Weekday::Monday);
        assert_eq!(Weekday::Monday.iso_number(), 1);
        assert_eq!(Weekday::Sunday.iso_number(), 7);
        assert_eq!(Weekday::from_iso_number(1), Some(Weekday::Monday));
        assert_eq!(Weekday::from_iso_number(7), Some(Weekday::Sunday));
        assert_eq!(Weekday::from_iso_number(0), None);
        assert_eq!(Weekday::from_iso_number(8), None);
        assert_eq!(Weekday::Saturday.next(), Weekday::Sunday);
        assert_eq!(Weekday::Sunday.prev(), Weekday::Saturday);
        assert!(Weekday::Saturday.is_weekend());
        assert!(Weekday::Sunday.is_weekend());
        assert!(!Weekday::Wednesday.is_weekend());
    }

    #[test]
    fn iso_week_date_boundary_cases() {
        assert_eq!(iso_week_date(Date::new(2015, 12, 31)), (2015, 53, 4));
        assert_eq!(iso_week_date(Date::new(2020, 12, 31)), (2020, 53, 4));
        assert_eq!(iso_week_date(Date::new(2021, 1, 1)), (2020, 53, 5));
        assert_eq!(iso_week_date(Date::new(2021, 1, 3)), (2020, 53, 7));
        assert_eq!(iso_week_date(Date::new(2021, 1, 4)), (2021, 1, 1));
        assert_eq!(iso_week_date(Date::new(2024, 12, 30)), (2025, 1, 1));
        assert_eq!(iso_week_date(Date::new(2025, 12, 29)), (2026, 1, 1));
        assert_eq!(iso_week_date(Date::new(2026, 1, 1)), (2026, 1, 4));
        assert_eq!(iso_weeks_in_year(2020), 53);
        assert_eq!(iso_weeks_in_year(2021), 52);
        assert_eq!(iso_weeks_in_year(2026), 53);
        assert_eq!(iso_weeks_in_year(2024), 52);
        assert_eq!(day_of_year(Date::new(2024, 12, 31)), 366);
        assert_eq!(day_of_year(Date::new(2025, 12, 31)), 365);
        assert_eq!(day_of_year(Date::new(2024, 2, 29)), 60);
        assert_eq!(day_of_year(Date::new(2024, 3, 1)), 61);
        assert_eq!(day_of_year(Date::new(2025, 3, 1)), 60);
    }

    // -----------------------------------------------------------------------
    // Date arithmetic & weekday queries
    // -----------------------------------------------------------------------

    #[test]
    fn date_arithmetic_clamping() {
        assert_eq!(add_months(Date::new(2024, 1, 31), 1), Date::new(2024, 2, 29));
        assert_eq!(add_months(Date::new(2025, 1, 31), 1), Date::new(2025, 2, 28));
        assert_eq!(add_months(Date::new(2024, 3, 31), -1), Date::new(2024, 2, 29));
        assert_eq!(add_months(Date::new(2025, 3, 31), -1), Date::new(2025, 2, 28));
        assert_eq!(add_months(Date::new(2025, 1, 15), -1), Date::new(2024, 12, 15));
        assert_eq!(add_months(Date::new(2025, 12, 15), 14), Date::new(2027, 2, 15));
        assert_eq!(add_years(Date::new(2024, 2, 29), 1), Date::new(2025, 2, 28));
        assert_eq!(add_years(Date::new(2024, 2, 29), 4), Date::new(2028, 2, 29));
        assert_eq!(add_years(Date::new(2024, 2, 29), -100), Date::new(1924, 2, 29));
        assert_eq!(add_years(Date::new(2000, 2, 29), 100), Date::new(2100, 2, 28));
        assert_eq!(days_between(Date::new(2024, 1, 1), Date::new(2025, 1, 1)), 366);
        assert_eq!(days_between(Date::new(2025, 1, 1), Date::new(2026, 1, 1)), 365);
    }

    #[test]
    fn nth_and_last_weekday_of_month_tests() {
        // US Thanksgiving 2026: 4th Thursday of November.
        assert_eq!(
            nth_weekday_of_month(2026, 11, Weekday::Thursday, 4),
            Some(Date::new(2026, 11, 26))
        );
        // US Memorial Day 2026: last Monday of May.
        assert_eq!(
            last_weekday_of_month(2026, 5, Weekday::Monday),
            Some(Date::new(2026, 5, 25))
        );
        assert_eq!(nth_weekday_of_month(2026, 2, Weekday::Monday, 5), None);
        assert_eq!(nth_weekday_of_month(2026, 1, Weekday::Monday, 0), None);
        assert_eq!(last_weekday_of_month(2026, 0, Weekday::Monday), None);
    }

    // -----------------------------------------------------------------------
    // TimeOfDay & DateTime
    // -----------------------------------------------------------------------

    #[test]
    fn time_of_day_conversions_and_carry() {
        assert_eq!(TimeOfDay::MIDNIGHT.to_12h(), (12, false));
        assert_eq!(TimeOfDay::new(0, 30, 0).to_12h(), (12, false));
        assert_eq!(TimeOfDay::new(1, 0, 0).to_12h(), (1, false));
        assert_eq!(TimeOfDay::NOON.to_12h(), (12, true));
        assert_eq!(TimeOfDay::new(13, 15, 0).to_12h(), (1, true));
        assert_eq!(TimeOfDay::new(23, 59, 59).to_12h(), (11, true));

        for h in 0u8..24 {
            let t = TimeOfDay::new(h, 42, 17);
            let (h12, is_pm) = t.to_12h();
            assert_eq!(TimeOfDay::from_12h(h12, 42, 17, is_pm), Some(t));
        }
        assert_eq!(TimeOfDay::from_12h(0, 0, 0, false), None);
        assert_eq!(TimeOfDay::from_12h(13, 0, 0, true), None);

        assert_eq!(TimeOfDay::END_OF_DAY.add_seconds(1), (TimeOfDay::MIDNIGHT, 1));
        assert_eq!(TimeOfDay::MIDNIGHT.add_seconds(-1), (TimeOfDay::END_OF_DAY, -1));
        assert_eq!(TimeOfDay::new(10, 14, 55).snap_to_step(300), TimeOfDay::new(10, 10, 0));
        assert_eq!(TimeOfDay::new(9, 0, 0).toggle_am_pm(), TimeOfDay::new(21, 0, 0));
        assert_eq!(TimeOfDay::new(21, 0, 0).toggle_am_pm(), TimeOfDay::new(9, 0, 0));
        assert_eq!(format_time_12h(TimeOfDay::MIDNIGHT, false), "12:00 AM");
        assert_eq!(format_time_12h(TimeOfDay::NOON, true), "12:00:00 PM");
    }

    #[test]
    fn datetime_unix_timestamp_roundtrip() {
        let cases = [
            (DateTime::UNIX_EPOCH, 0i64),
            (DateTime::try_new(1969, 12, 31, 23, 59, 59).unwrap(), -1),
            (DateTime::try_new(2000, 1, 1, 0, 0, 0).unwrap(), 946_684_800),
            (DateTime::try_new(2024, 2, 29, 12, 30, 45).unwrap(), 1_709_209_845),
            (DateTime::try_new(2038, 1, 19, 3, 14, 7).unwrap(), 2_147_483_647),
            (DateTime::try_new(2050, 6, 15, 18, 45, 0).unwrap(), 2_538_931_500),
        ];
        for (dt, ts) in cases {
            assert_eq!(dt.unix_timestamp(), ts, "ts mismatch for {dt}");
            assert_eq!(DateTime::from_unix_timestamp(ts), dt, "inverse mismatch for {ts}");
        }

        let leap_eve = DateTime::try_new(2024, 2, 28, 23, 59, 59).unwrap();
        assert_eq!(
            leap_eve.add_seconds(1),
            DateTime::try_new(2024, 2, 29, 0, 0, 0).unwrap()
        );
        let common_eve = DateTime::try_new(2025, 2, 28, 23, 59, 59).unwrap();
        assert_eq!(
            common_eve.add_seconds(1),
            DateTime::try_new(2025, 3, 1, 0, 0, 0).unwrap()
        );
    }

    // -----------------------------------------------------------------------
    // ISO 8601 parsing & formatting
    // -----------------------------------------------------------------------

    #[test]
    fn iso_date_parse_and_format_valid() {
        let valid = [
            ("1970-01-01", Date::new(1970, 1, 1)),
            ("2000-02-29", Date::new(2000, 2, 29)),
            ("2024-02-29", Date::new(2024, 2, 29)),
            ("0000-02-29", Date::new(0, 2, 29)),
            ("-0004-02-29", Date::new(-4, 2, 29)),
            ("9999-12-31", Date::new(9999, 12, 31)),
            ("2026-12-19", Date::new(2026, 12, 19)),
        ];
        for (text, expected) in valid {
            assert_eq!(parse_iso_date(text), Ok(expected), "failed for {text}");
            assert_eq!(format_iso_date(expected), text);
        }
        assert_eq!(parse_iso_date("+2026-03-05"), Ok(Date::new(2026, 3, 5)));
    }

    #[test]
    fn iso_date_parse_rejects_invalid() {
        assert_eq!(parse_iso_date(""), Err(DateParseError::Empty));
        assert_eq!(parse_iso_date("2023-02-29"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("1900-02-29"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2100-02-29"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2026-04-31"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2026-00-10"), Err(DateParseError::InvalidMonth));
        assert_eq!(parse_iso_date("2026-13-10"), Err(DateParseError::InvalidMonth));
        assert_eq!(parse_iso_date("2026-01-00"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2026-01-32"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2026/01/01"), Err(DateParseError::InvalidSeparator));
        assert_eq!(parse_iso_date("2026-01/01"), Err(DateParseError::InvalidSeparator));
        assert_eq!(parse_iso_date("26-01-01"), Err(DateParseError::InvalidYear));
        assert_eq!(parse_iso_date("2026-1-01"), Err(DateParseError::InvalidMonth));
        assert_eq!(parse_iso_date("2026-01-1"), Err(DateParseError::InvalidDay));
        assert_eq!(parse_iso_date("2026-01-01extra"), Err(DateParseError::TrailingCharacters));
        assert_eq!(parse_iso_date(" 2026-01-01"), Err(DateParseError::InvalidYear));
        assert_eq!(parse_iso_date("2026-01-01 "), Err(DateParseError::TrailingCharacters));
    }

    #[test]
    fn iso_time_and_datetime_parse_and_format() {
        assert_eq!(parse_iso_time("00:00:00"), Ok(TimeOfDay::MIDNIGHT));
        assert_eq!(parse_iso_time("23:59:59"), Ok(TimeOfDay::END_OF_DAY));
        assert_eq!(parse_iso_time("08:30"), Ok(TimeOfDay::new(8, 30, 0)));
        assert_eq!(parse_iso_time("24:00:00"), Err(DateParseError::InvalidHour));
        assert_eq!(parse_iso_time("12:60:00"), Err(DateParseError::InvalidMinute));
        assert_eq!(parse_iso_time("12:00:60"), Err(DateParseError::InvalidSecond));
        assert_eq!(format_iso_time(TimeOfDay::new(7, 5, 9), true), "07:05:09");
        assert_eq!(format_iso_time(TimeOfDay::new(7, 5, 9), false), "07:05");

        let dt = DateTime::try_new(2026, 12, 19, 14, 39, 5).unwrap();
        assert_eq!(parse_iso_datetime("2026-12-19T14:39:05Z"), Ok(dt));
        assert_eq!(parse_iso_datetime("2026-12-19 14:39:05"), Ok(dt));
        assert_eq!(
            parse_iso_datetime("2026-12-19T14:39"),
            Ok(DateTime::try_new(2026, 12, 19, 14, 39, 0).unwrap())
        );
        assert_eq!(format_iso_datetime(dt, true, true), "2026-12-19T14:39:05");
        assert_eq!(format_iso_datetime(dt, false, false), "2026-12-19 14:39");
        assert_eq!(
            parse_iso_datetime("2023-02-29T12:00:00"),
            Err(DateParseError::InvalidDay)
        );
    }

    // -----------------------------------------------------------------------
    // Calendar grid & state logic
    // -----------------------------------------------------------------------

    #[test]
    fn calendar_grid_layout_across_first_day_modes() {
        let mut state = DatePickerState::new(Date::new(2026, 2, 1)); // Sunday
        state.first_day_of_week = FirstDayOfWeek::Sunday;
        let g_sun = build_calendar_grid(&state);
        assert_eq!(g_sun.cells.len(), CALENDAR_GRID_CELLS);
        assert_eq!(g_sun.cell(0, 0).date, Date::new(2026, 2, 1));
        assert_eq!(g_sun.cell(0, 0).in_current_month, true);
        assert_eq!(g_sun.cell(3, 6).date, Date::new(2026, 2, 28));
        assert_eq!(g_sun.cell(4, 0).date, Date::new(2026, 3, 1));
        assert_eq!(g_sun.cell(4, 0).in_current_month, false);

        state.first_day_of_week = FirstDayOfWeek::Monday;
        let g_mon = build_calendar_grid(&state);
        assert_eq!(g_mon.cell(0, 0).date, Date::new(2026, 1, 26));
        assert_eq!(g_mon.cell(0, 6).date, Date::new(2026, 2, 1));
        assert_eq!(g_mon.weekday_headers[0], Weekday::Monday);
        assert_eq!(g_mon.weekday_headers[6], Weekday::Sunday);

        state.first_day_of_week = FirstDayOfWeek::Saturday;
        let g_sat = build_calendar_grid(&state);
        assert_eq!(g_sat.weekday_headers[0], Weekday::Saturday);
        assert_eq!(g_sat.cell(0, 1).date, Date::new(2026, 2, 1));
    }

    #[test]
    fn state_range_bounds_and_keyboard_navigation() {
        let mut state = DatePickerState::new(Date::new(2026, 3, 10));
        state.range_mode = true;
        assert!(state.select_date(Date::new(2026, 3, 15)));
        assert!(state.awaiting_range_end);
        // Selecting an earlier date automatically normalizes start <= end.
        assert!(state.select_date(Date::new(2026, 3, 8)));
        assert!(!state.awaiting_range_end);
        assert_eq!(
            state.normalized_range(),
            Some((Date::new(2026, 3, 8), Date::new(2026, 3, 15)))
        );

        let g = build_calendar_grid(&state);
        let (_, _, _) = (g.cell(0, 0).is_range_start, g.cell(0, 0).is_in_range, g.cell(0, 0).is_range_end);
        let (sr, sc) = g.find_date(Date::new(2026, 3, 8)).unwrap();
        let (mr, mc) = g.find_date(Date::new(2026, 3, 12)).unwrap();
        let (er, ec) = g.find_date(Date::new(2026, 3, 15)).unwrap();
        assert!(g.cell(sr, sc).is_range_start);
        assert!(g.cell(mr, mc).is_in_range && !g.cell(mr, mc).is_range_start && !g.cell(mr, mc).is_range_end);
        assert!(g.cell(er, ec).is_range_end);

        // Bounds enforcement.
        state.range_mode = false;
        state.min_date = Some(Date::new(2026, 3, 5));
        state.max_date = Some(Date::new(2026, 3, 20));
        assert!(!state.select_date(Date::new(2026, 3, 4)));
        assert!(!state.select_date(Date::new(2026, 3, 21)));
        assert!(state.select_date(Date::new(2026, 3, 20)));

        // Input buffer validation & commit.
        state.input_buf = "bad-date".to_owned();
        assert!(state.commit_input_buf().is_err());
        assert!(state.input_error.is_some());
        state.input_buf = "2026-03-11".to_owned();
        assert_eq!(state.commit_input_buf(), Ok(()));
        assert_eq!(state.selected, Some(Date::new(2026, 3, 11)));

        // Keyboard stepping & enter.
        state.focused_date = Some(Date::new(2026, 3, 11));
        assert!(!state.handle_calendar_key(Key::RightArrow));
        assert_eq!(state.focused_date, Some(Date::new(2026, 3, 12)));
        assert!(!state.handle_calendar_key(Key::DownArrow));
        assert_eq!(state.focused_date, Some(Date::new(2026, 3, 19)));
        assert!(state.handle_calendar_key(Key::Enter));
        assert_eq!(state.selected, Some(Date::new(2026, 3, 19)));
    }

    #[test]
    fn hit_test_day_cell_exact_roundtrip() {
        let style = CalendarStyle::default();
        let widget_bb = Rect::from_pos_size(Vec2::new(50.0, 40.0), style.total_calendar_size(true, true));
        let grid_bb = month_grid_bounds(widget_bb, &style, true);
        for row in 0..CALENDAR_GRID_ROWS {
            for col in 0..CALENDAR_GRID_COLS {
                let c = day_cell_rect(grid_bb, row, col, &style).center();
                assert_eq!(hit_test_day_cell(grid_bb, c, &style), Some((row, col)));
            }
        }
        assert_eq!(hit_test_day_cell(grid_bb, Vec2::new(0.0, 0.0), &style), None);
    }

    // -----------------------------------------------------------------------
    // Headless multi-frame widget interaction tests
    // -----------------------------------------------------------------------

    #[test]
    fn draw_calendar_picker_clicks_day_and_drill_down_views() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut state = DatePickerState::new(Date::new(2026, 3, 10));

        // Initial render emits geometry.
        let (origin, changed0) = render_calendar_once(&mut ctx, &mut state);
        assert!(!changed0);
        let sz = state.style.total_calendar_size(true, true);
        let widget_bb = Rect::from_pos_size(origin, sz);
        let grid_bb = month_grid_bounds(widget_bb, &state.style, true);

        // Click March 18, 2026.
        let g = build_calendar_grid(&state);
        let (r, c) = g.find_date(Date::new(2026, 3, 18)).unwrap();
        let cell_center = day_cell_rect(grid_bb, r, c, &state.style).center();
        assert!(click_calendar_at(&mut ctx, &mut state, cell_center));
        assert_eq!(state.selected, Some(Date::new(2026, 3, 18)));

        // Click next-month (>) button.
        let inner_max_x = widget_bb.max.x - state.style.padding;
        let header_y = widget_bb.min.y + state.style.padding;
        let nav_w = state.style.header_height.clamp(20.0, 28.0);
        let next_yr_x = inner_max_x - nav_w;
        let next_mo_center = Vec2::new(
            next_yr_x - state.style.cell_spacing - nav_w * 0.5,
            header_y + state.style.header_height * 0.5,
        );
        let _ = click_calendar_at(&mut ctx, &mut state, next_mo_center);
        assert_eq!((state.view_year, state.view_month), (2026, 4));

        // Click title bar to cycle Days -> Months -> Years.
        let title_center = Vec2::new(widget_bb.center().x, header_y + state.style.header_height * 0.5);
        let _ = click_calendar_at(&mut ctx, &mut state, title_center);
        assert_eq!(state.view_mode, CalendarViewMode::Months);
        let _ = click_calendar_at(&mut ctx, &mut state, title_center);
        assert_eq!(state.view_mode, CalendarViewMode::Years);
        let _ = click_calendar_at(&mut ctx, &mut state, title_center);
        assert_eq!(state.view_mode, CalendarViewMode::Days);

        // Click Clear footer button.
        let footer_y = grid_bb.max.y + state.style.cell_spacing * 3.0;
        let clear_center = Vec2::new(widget_bb.max.x - state.style.padding - 20.0, footer_y + state.style.footer_height * 0.5);
        assert!(click_calendar_at(&mut ctx, &mut state, clear_center));
        assert_eq!(state.selected, None);

        // Click Today footer button restores today.
        let today_center = Vec2::new(widget_bb.min.x + state.style.padding + 20.0, footer_y + state.style.footer_height * 0.5);
        assert!(click_calendar_at(&mut ctx, &mut state, today_center));
        assert_eq!(state.selected, state.today);
    }

    #[test]
    fn draw_time_picker_spinners_wrap_and_ampm_toggle() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(800.0, 600.0);
        let mut state = DatePickerState::new(Date::new(2026, 3, 10));
        state.time = TimeOfDay::new(23, 59, 59);
        state.time_24h = false;
        state.show_seconds = true;
        state.show_analog_clock = true;

        let (origin, _) = render_time_once(&mut ctx, &mut state);
        let s = state.style;
        let total_sz = s.total_time_size(true, false, true);
        let spinner_h = s.time_arrow_height * 2.0 + s.time_box_height + 4.0;
        let start_y = origin.y + (total_sz.y - spinner_h) * 0.5;
        let sec_x = origin.x + s.padding + (s.time_spinner_width + 10.0) * 2.0;

        // Click second UP button -> 23:59:59 wraps cleanly to 00:00:00!
        let sec_up = Vec2::new(sec_x + s.time_spinner_width * 0.5, start_y + s.time_arrow_height * 0.5);
        assert!(click_time_at(&mut ctx, &mut state, sec_up));
        assert_eq!(state.time, TimeOfDay::new(0, 0, 0));

        // Click AM/PM toggle -> flips 00:00:00 (12 AM) to 12:00:00 (12 PM).
        let ampm_x = sec_x + s.time_spinner_width + 6.0;
        let ampm_center = Vec2::new(ampm_x + 21.0, start_y + s.time_arrow_height + 2.0 + s.time_box_height * 0.5);
        assert!(click_time_at(&mut ctx, &mut state, ampm_center));
        assert_eq!(state.time, TimeOfDay::new(12, 0, 0));
    }

    #[test]
    fn draw_datetime_and_combo_run_multiple_frames_cleanly() {
        let mut ctx = Context::new();
        ctx.io.display_size = Vec2::new(1024.0, 768.0);
        let mut state = DatePickerState::with_datetime(
            DateTime::try_new(2026, 6, 15, 9, 30, 0).unwrap(),
        );
        for _ in 0..5 {
            ctx.new_frame();
            if ctx.begin("ComboAndDateTimeTest") {
                let _ = draw_datetime_picker(&mut ctx, &mut state);
                let _ = draw_date_picker_combo(&mut ctx, "Start date", &mut state);
            }
            ctx.end();
            let dd = ctx.render();
            assert!(dd.valid);
            assert!(!dd.vertices.is_empty());
            assert!(!dd.indices.is_empty());
        }
    }
}

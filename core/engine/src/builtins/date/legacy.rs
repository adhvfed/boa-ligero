//! The date strings `Date.parse` accepts beside the formats of the
//! specification, such as `Mar 4, 2026 10:20 UTC`, `4 March 2026` and
//! `2026/03/04`. The specification leaves them to the implementation. These
//! are the rules of V8, which web pages are written for.

use super::utils::{MS_PER_MINUTE, make_date, make_day, make_time, time_clip, utc_t};
use crate::{JsStr, context::HostHooks};

/// The time value of `text`, or `None` when it is not a date.
pub(super) fn parse(text: JsStr<'_>, hooks: &dyn HostHooks) -> Option<i64> {
    let units: Vec<u16> = text.iter().collect();
    let mut parser = Parser {
        tokens: Tokens::new(&units),
        day: Day::default(),
        time: Time::default(),
        zone: Zone::default(),
        has_read_number: false,
    };
    parser.read()?;

    let day = parser.day.resolve()?;
    let time = parser.time.resolve()?;
    let local = make_date(day, time);
    let time_value = match parser.zone.offset_minutes() {
        Some(offset) => local - offset * MS_PER_MINUTE,
        None => utc_t(local, hooks),
    };
    let time_value = time_clip(time_value);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a time value is an integer"
    )]
    time_value.is_finite().then_some(time_value as i64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Token {
    Number {
        value: u32,
        length: usize,
    },
    Word(Word),
    Symbol(u8),
    Space,
    /// A character or a comment in parentheses without a meaning.
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Word {
    /// From 1.
    Month(u32),
    /// The hours that `AM` and `PM` add.
    HalfDay(u32),
    /// The hours a zone such as `EST` is ahead of UTC.
    Zone(i32),
    Unknown,
}

impl Word {
    const MONTHS: [&'static [u8; 3]; 12] = [
        b"jan", b"feb", b"mar", b"apr", b"may", b"jun", b"jul", b"aug", b"sep", b"oct", b"nov",
        b"dec",
    ];

    /// The meaning of a word of `length` characters whose first ones are
    /// `start`, in lower case. Only the start of a month's name counts.
    fn new(start: &[u8], length: usize) -> Self {
        if let Some(month) = Self::MONTHS
            .iter()
            .zip(1..)
            .find(|(name, _)| start == **name)
        {
            return Self::Month(month.1);
        }
        if length > start.len() {
            return Self::Unknown;
        }
        match start {
            b"am" => Self::HalfDay(0),
            b"pm" => Self::HalfDay(12),
            b"z" | b"ut" | b"utc" | b"gmt" => Self::Zone(0),
            b"edt" => Self::Zone(-4),
            b"est" | b"cdt" => Self::Zone(-5),
            b"cst" | b"mdt" => Self::Zone(-6),
            b"mst" | b"pdt" => Self::Zone(-7),
            b"pst" => Self::Zone(-8),
            _ => Self::Unknown,
        }
    }
}

struct Tokens<'a> {
    rest: &'a [u16],
    next: Option<Token>,
}

impl<'a> Tokens<'a> {
    fn new(units: &'a [u16]) -> Self {
        let mut tokens = Self {
            rest: units,
            next: None,
        };
        tokens.take();
        tokens
    }

    fn take(&mut self) -> Option<Token> {
        let next = self.scan();
        std::mem::replace(&mut self.next, next)
    }

    fn skip_symbol(&mut self, symbol: u8) -> bool {
        let found = self.next == Some(Token::Symbol(symbol));
        if found {
            self.take();
        }
        found
    }

    fn scan(&mut self) -> Option<Token> {
        let &first = self.rest.first()?;
        if is_digit(first) {
            let digits = self.skip_while(is_digit);
            let significant = digits.iter().skip_while(|&&unit| unit == u16::from(b'0'));
            // More digits than nine are the same: too many.
            let value = significant.take(9).fold(0, |value, &unit| {
                value * 10 + u32::from(unit - u16::from(b'0'))
            });
            return Some(Token::Number {
                value,
                length: digits.len(),
            });
        }
        if is_letter(first) {
            let word = self.skip_while(is_letter);
            let start: Vec<u8> = word
                .iter()
                .take(3)
                .map(|&unit| u8::try_from(unit).map_or(0, |unit| unit.to_ascii_lowercase()))
                .collect();
            return Some(Token::Word(Word::new(&start, word.len())));
        }
        if first == u16::from(b'(') {
            self.skip_comment();
            return Some(Token::Other);
        }
        self.rest = &self.rest[1..];
        Some(match u8::try_from(first) {
            Ok(symbol @ (b':' | b'-' | b'+' | b'.' | b')')) => Token::Symbol(symbol),
            _ if is_space(first) => Token::Space,
            _ => Token::Other,
        })
    }

    fn skip_while(&mut self, accept: fn(u16) -> bool) -> &'a [u16] {
        let end = self.rest.iter().position(|&unit| !accept(unit));
        let (skipped, rest) = self.rest.split_at(end.unwrap_or(self.rest.len()));
        self.rest = rest;
        skipped
    }

    /// Skips text in parentheses, which can have others inside.
    fn skip_comment(&mut self) {
        let mut depth = 0_usize;
        while let Some((&unit, rest)) = self.rest.split_first() {
            self.rest = rest;
            if unit == u16::from(b'(') {
                depth += 1;
            } else if unit == u16::from(b')') {
                depth -= 1;
            }
            if depth == 0 {
                break;
            }
        }
    }
}

fn is_digit(unit: u16) -> bool {
    u8::try_from(unit).is_ok_and(|unit| unit.is_ascii_digit())
}

fn is_letter(unit: u16) -> bool {
    unit >= u16::from(b'A') && !is_space(unit)
}

fn is_space(unit: u16) -> bool {
    char::from_u32(unit.into()).is_some_and(|c| c.is_whitespace() || c == '\u{feff}')
}

struct Parser<'a> {
    tokens: Tokens<'a>,
    day: Day,
    time: Time,
    zone: Zone,
    has_read_number: bool,
}

impl Parser<'_> {
    fn read(&mut self) -> Option<()> {
        while let Some(token) = self.tokens.take() {
            match token {
                Token::Number { value, .. } => {
                    self.has_read_number = true;
                    self.read_number(value)?;
                }
                Token::Word(word) => self.read_word(word)?,
                Token::Symbol(sign @ (b'+' | b'-'))
                    if self.zone.is_utc() || !self.time.is_empty() =>
                {
                    self.read_offset(sign == b'-')?;
                }
                Token::Symbol(b'+' | b'-' | b')') if self.has_read_number => return None,
                Token::Symbol(_) | Token::Space | Token::Other => {}
            }
        }
        Some(())
    }

    fn read_number(&mut self, value: u32) -> Option<()> {
        if self.tokens.skip_symbol(b':') {
            if self.tokens.skip_symbol(b':') {
                // Hours without minutes: `10::`.
                if !self.time.is_empty() {
                    return None;
                }
                self.time.add(value)?;
                return self.time.add(0);
            }
            self.time.add(value)?;
            self.tokens.skip_symbol(b'.');
            return Some(());
        }
        let has_point = self.tokens.skip_symbol(b'.');
        if has_point && self.time.expects(value) {
            self.time.add(value)?;
            let Some(Token::Number { value, length }) = self.tokens.take() else {
                return None;
            };
            self.time.add_last(milliseconds(value, length));
        } else if self.zone.expects_minutes(value) {
            self.zone.minutes = Some(value);
        } else if self.time.expects(value) {
            self.time.add_last(value);
            let ends = matches!(
                self.tokens.next,
                None | Some(Token::Space | Token::Symbol(b'+' | b'-') | Token::Word(Word::Zone(0)))
            );
            return ends.then_some(());
        } else {
            self.day.add(value)?;
            self.tokens.skip_symbol(b'-');
        }
        Some(())
    }

    fn read_word(&mut self, word: Word) -> Option<()> {
        match word {
            Word::HalfDay(offset) if !self.time.is_empty() => self.time.half_day = Some(offset),
            Word::Month(month) => {
                self.day.named_month = Some(month);
                self.tokens.skip_symbol(b'-');
            }
            Word::Zone(hours) if self.has_read_number => {
                self.zone = Zone {
                    is_behind: hours < 0,
                    hours: Some(hours.unsigned_abs()),
                    minutes: Some(0),
                    is_set: true,
                };
            }
            // Other words can only be before the numbers, and apart from
            // them.
            _ if self.has_read_number || matches!(self.tokens.next, Some(Token::Number { .. })) => {
                return None;
            }
            _ => {}
        }
        Some(())
    }

    /// Reads what is after the sign of an offset: `1`, `01`, `0130`, `01:30`
    /// or nothing.
    fn read_offset(&mut self, is_behind: bool) -> Option<()> {
        let (value, length) = match self.tokens.next {
            Some(Token::Number { value, length }) => {
                self.tokens.take();
                (value, length)
            }
            _ => (0, 0),
        };
        self.has_read_number = true;
        let (hours, minutes) = if self.tokens.next == Some(Token::Symbol(b':')) {
            (value, None)
        } else {
            match length {
                1 | 2 => (value, Some(0)),
                3 | 4 => (value / 100, Some(value % 100)),
                _ => return None,
            }
        };
        self.zone = Zone {
            is_behind,
            hours: Some(hours),
            minutes,
            is_set: true,
        };
        Some(())
    }
}

/// The first three digits after the point of `length` digits.
fn milliseconds(value: u32, length: usize) -> u32 {
    match length {
        1 => value * 100,
        2 => value * 10,
        _ => value / 10_u32.pow(length.min(9).saturating_sub(3) as u32),
    }
}

/// The numbers of a date in the order they were written.
#[derive(Debug, Default)]
struct Day {
    numbers: Vec<u32>,
    named_month: Option<u32>,
}

impl Day {
    fn add(&mut self, number: u32) -> Option<()> {
        (self.numbers.len() < 3).then(|| self.numbers.push(number))
    }

    /// The day number of the date. What is missing is 1.
    fn resolve(&self) -> Option<f64> {
        let is_day = |number: u32| (1..=31).contains(&number);
        let &first = self.numbers.first()?;
        let second = self.numbers.get(1).copied().unwrap_or(1);
        let third = self.numbers.get(2).copied().unwrap_or(1);
        let (year, month, day) = match self.named_month {
            Some(month) if is_day(first) => (second, month, first),
            Some(month) => (first, month, second),
            None if is_day(first) => (third, first, second),
            None => (first, second, third),
        };
        let year = match year {
            0..=49 => year + 2000,
            50..=99 => year + 1900,
            _ => year,
        };
        ((1..=12).contains(&month) && is_day(day))
            .then(|| make_day(year.into(), (month - 1).into(), day.into()))
    }
}

/// Hours, minutes, seconds and milliseconds, as far as they were written.
#[derive(Debug, Default)]
struct Time {
    numbers: Vec<u32>,
    half_day: Option<u32>,
}

impl Time {
    fn is_empty(&self) -> bool {
        self.numbers.is_empty()
    }

    fn expects(&self, number: u32) -> bool {
        match self.numbers.len() {
            1 | 2 => number < 60,
            3 => number < 1000,
            _ => false,
        }
    }

    fn add(&mut self, number: u32) -> Option<()> {
        (self.numbers.len() < 4).then(|| self.numbers.push(number))
    }

    fn add_last(&mut self, number: u32) {
        self.numbers.push(number);
        self.numbers.resize(4, 0);
    }

    fn resolve(&self) -> Option<f64> {
        let number = |index: usize| self.numbers.get(index).copied().unwrap_or(0);
        let (mut hour, minute, second, millisecond) = (number(0), number(1), number(2), number(3));
        if let Some(offset) = self.half_day {
            if hour > 12 {
                return None;
            }
            hour = hour % 12 + offset;
        }
        let is_midnight = hour == 24 && minute == 0 && second == 0 && millisecond == 0;
        let is_valid = hour < 24 && minute < 60 && second < 60 && millisecond < 1000;
        (is_valid || is_midnight).then(|| {
            make_time(
                hour.into(),
                minute.into(),
                second.into(),
                millisecond.into(),
            )
        })
    }
}

/// The offset from UTC. Without one a date is in the local time zone.
#[derive(Debug, Default)]
struct Zone {
    is_set: bool,
    is_behind: bool,
    hours: Option<u32>,
    minutes: Option<u32>,
}

impl Zone {
    fn is_utc(&self) -> bool {
        self.hours == Some(0) && self.minutes == Some(0)
    }

    fn expects_minutes(&self, number: u32) -> bool {
        self.hours.is_some() && self.minutes.is_none() && number < 60
    }

    fn offset_minutes(&self) -> Option<f64> {
        let minutes =
            f64::from(self.hours.unwrap_or(0)) * 60.0 + f64::from(self.minutes.unwrap_or(0));
        self.is_set
            .then_some(if self.is_behind { -minutes } else { minutes })
    }
}

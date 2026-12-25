//! Finds the CLDR pattern for a set of date and time fields.
//!
//! This follows ICU's `DateTimePatternGenerator`, which other engines use, so
//! that a combination of options gives the same text here. ICU4X's semantic
//! skeletons cannot express every combination that ECMA-402 allows.
//!
//! A *skeleton* names fields and their lengths in any order (`yMMMd`), while a
//! *pattern* also has their order and the text between them (`d MMM y`).

use boa_icu_data::DateTimePatterns;
use cow_utils::CowUtils;

/// The fields of a pattern, in the order that ICU ranks them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Field {
    Era,
    Year,
    Quarter,
    Month,
    WeekOfYear,
    WeekOfMonth,
    Weekday,
    DayOfYear,
    DayOfWeekInMonth,
    Day,
    DayPeriod,
    Hour,
    Minute,
    Second,
    FractionalSecond,
    Zone,
}

const FIELD_COUNT: usize = Field::Zone as usize + 1;

const ALL_FIELDS: u32 = (1 << FIELD_COUNT) - 1;
const DATE_FIELDS: u32 = Field::DayPeriod.bit() - 1;
const TIME_FIELDS: u32 = ALL_FIELDS & !DATE_FIELDS;

/// The `appendItems` entry of each field, and the name it is introduced by.
const APPEND_ITEMS: [(&str, &str); FIELD_COUNT] = [
    ("append/Era", "long/era"),
    ("append/Year", "long/year"),
    ("append/Quarter", "long/quarter"),
    ("append/Month", "long/month"),
    ("append/Week", "long/weekOfYear"),
    ("append/Week", "long/weekOfYear"),
    ("append/Day-Of-Week", "long/weekday"),
    ("append/Day", "long/day"),
    ("append/Day", "long/day"),
    ("append/Day", "long/day"),
    ("append/Hour", "long/dayPeriod"),
    ("append/Hour", "long/hour"),
    ("append/Minute", "long/minute"),
    ("append/Second", "long/second"),
    ("append/Second", "long/second"),
    ("append/Timezone", "long/timeZoneName"),
];

impl Field {
    const fn bit(self) -> u32 {
        1 << self as usize
    }
}

/// How a field is written, as a number whose distance from another one says how
/// well the two match. Text styles are negative and numeric ones positive, so
/// these never match well.
type Style = i32;

const NARROW: Style = -0x101;
const SHORT: Style = -0x103;
const LONG: Style = -0x104;
const NUMERIC: Style = 0x100;
/// The step between letters that stand for the same field.
const VARIANT: Style = 0x10;

/// One kind of field that a letter can stand for.
#[derive(Clone, Copy)]
struct FieldKind {
    field: Field,
    style: Style,
    /// The length that stands for this kind in a base skeleton.
    base_length: usize,
}

/// The kind of field that `length` times `letter` stands for.
fn field_kind(letter: char, length: usize) -> Option<FieldKind> {
    let kind = |field, style, base_length| {
        Some(FieldKind {
            field,
            style,
            base_length,
        })
    };
    // Months and weekdays: numeric, then short, long and narrow text.
    let numeric_or_text = |field, numeric, text| match length {
        1 | 2 => kind(field, numeric, 1),
        3 => kind(field, SHORT + text, 3),
        4 => kind(field, LONG + text, 4),
        _ => kind(field, NARROW + text, 5),
    };
    let text = |field, variant| match length {
        1..=3 => kind(field, SHORT + variant, 1),
        4 => kind(field, LONG + variant, 4),
        _ => kind(field, NARROW + variant, 5),
    };
    let zone = |short, long| match length {
        1..=3 => kind(Field::Zone, short, 1),
        _ => kind(Field::Zone, long, 4),
    };
    match letter {
        'G' => text(Field::Era, 0),
        'y' => kind(Field::Year, NUMERIC, 1),
        'Y' => kind(Field::Year, NUMERIC + VARIANT, 1),
        'u' => kind(Field::Year, NUMERIC + 2 * VARIANT, 1),
        'r' => kind(Field::Year, NUMERIC + 3 * VARIANT, 1),
        'Q' => numeric_or_text(Field::Quarter, NUMERIC, 0),
        'q' => numeric_or_text(Field::Quarter, NUMERIC + VARIANT, -VARIANT),
        'M' => numeric_or_text(Field::Month, NUMERIC, 0),
        'L' => numeric_or_text(Field::Month, NUMERIC + VARIANT, -VARIANT),
        'w' => kind(Field::WeekOfYear, NUMERIC, 1),
        'W' => kind(Field::WeekOfMonth, NUMERIC, 1),
        'E' => text(Field::Weekday, 0),
        'c' => numeric_or_text(Field::Weekday, NUMERIC + 2 * VARIANT, -2 * VARIANT),
        'e' => numeric_or_text(Field::Weekday, NUMERIC + VARIANT, -VARIANT),
        'd' => kind(Field::Day, NUMERIC, 1),
        'D' => kind(Field::DayOfYear, NUMERIC, 1),
        'F' => kind(Field::DayOfWeekInMonth, NUMERIC, 1),
        'a' => text(Field::DayPeriod, 0),
        'b' => text(Field::DayPeriod, -VARIANT),
        'B' => text(Field::DayPeriod, -3 * VARIANT),
        'h' => kind(Field::Hour, NUMERIC, 1),
        'K' => kind(Field::Hour, NUMERIC + VARIANT, 1),
        'H' => kind(Field::Hour, NUMERIC + 10 * VARIANT, 1),
        'k' => kind(Field::Hour, NUMERIC + 11 * VARIANT, 1),
        'm' => kind(Field::Minute, NUMERIC, 1),
        's' => kind(Field::Second, NUMERIC, 1),
        'S' => kind(Field::FractionalSecond, NUMERIC, 1),
        'v' => zone(SHORT - 2 * VARIANT, LONG - 2 * VARIANT),
        'z' => zone(SHORT, LONG),
        'O' => zone(SHORT - VARIANT, LONG - VARIANT),
        _ => None,
    }
}

/// A piece of a pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
    /// A letter and the number of times it is repeated.
    Field(char, usize),
    /// Text to copy, with its quotes.
    Literal(&'a str),
}

/// Splits a pattern into its fields and the text between them.
fn tokens(pattern: &str) -> impl Iterator<Item = Token<'_>> {
    let mut rest = pattern;
    std::iter::from_fn(move || {
        let first = rest.chars().next()?;
        let length = if first.is_ascii_alphabetic() {
            rest.bytes().take_while(|&b| b == first as u8).count()
        } else if first == '\'' {
            rest[1..].find('\'').map_or(rest.len(), |end| end + 2)
        } else {
            rest.find(|c: char| c == '\'' || c.is_ascii_alphabetic())
                .unwrap_or(rest.len())
        };
        let (token, tail) = rest.split_at(length);
        rest = tail;
        Some(if first.is_ascii_alphabetic() {
            Token::Field(first, length)
        } else {
            Token::Literal(token)
        })
    })
}

/// A field as a skeleton names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SkeletonField {
    style: Style,
    letter: char,
    length: usize,
    /// The shortest length with the same meaning as `length`.
    base_length: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Skeleton([Option<SkeletonField>; FIELD_COUNT]);

impl Skeleton {
    /// The fields of a pattern or a skeleton.
    fn of(pattern: &str) -> Self {
        let mut skeleton = Self::default();
        for token in tokens(pattern) {
            if let Token::Field(letter, length) = token {
                skeleton.set(letter, length);
            }
        }

        if skeleton.get(Field::FractionalSecond).is_some()
            && skeleton.get(Field::Minute).is_some()
            && skeleton.get(Field::Second).is_none()
        {
            skeleton.set('s', 1);
        }
        match skeleton.get(Field::Hour).map(|hour| hour.letter) {
            // A 12-hour clock needs a day period.
            Some('h' | 'K') if skeleton.get(Field::DayPeriod).is_none() => skeleton.set('a', 1),
            Some('H' | 'k') => skeleton.0[Field::DayPeriod as usize] = None,
            _ => {}
        }
        skeleton
    }

    fn set(&mut self, letter: char, length: usize) {
        let Some(kind) = field_kind(letter, length) else {
            return;
        };
        let numeric_length = if kind.style > 0 { length as Style } else { 0 };
        self.0[kind.field as usize] = Some(SkeletonField {
            style: kind.style + numeric_length,
            letter,
            length,
            base_length: kind.base_length,
        });
    }

    fn get(&self, field: Field) -> Option<SkeletonField> {
        self.0[field as usize]
    }

    /// The fields that the skeleton names, as a bit set.
    fn fields(&self) -> u32 {
        (0..FIELD_COUNT)
            .filter(|&index| self.0[index].is_some())
            .fold(0, |fields, index| fields | 1 << index)
    }

    fn has_base_of(&self, other: &Self) -> bool {
        let base =
            |field: &Option<SkeletonField>| field.map(|field| (field.letter, field.base_length));
        self.0.iter().map(base).eq(other.0.iter().map(base))
    }

    fn has_styles_of(&self, other: &Self) -> bool {
        let style = |field: &Option<SkeletonField>| field.map(|field| field.style);
        self.0.iter().map(style).eq(other.0.iter().map(style))
    }

    /// How far `other` is from the wanted fields of this skeleton.
    fn distance(&self, other: &Self, wanted: u32) -> Distance {
        const EXTRA_FIELD: i32 = 0x10000;
        const MISSING_FIELD: i32 = 0x1000;

        let mut distance = Distance::default();
        for index in 0..FIELD_COUNT {
            let mine = self.0[index].filter(|_| wanted & 1 << index != 0);
            match (mine, other.0[index]) {
                (None, None) => {}
                (None, Some(_)) => {
                    distance.total += EXTRA_FIELD;
                    distance.has_extra = true;
                }
                (Some(_), None) => {
                    distance.total += MISSING_FIELD;
                    distance.missing |= 1 << index;
                }
                (Some(mine), Some(theirs)) => distance.total += (mine.style - theirs.style).abs(),
            }
        }
        distance
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Distance {
    total: i32,
    /// The wanted fields that the pattern does not have.
    missing: u32,
    /// The pattern has fields that are not wanted.
    has_extra: bool,
}

/// A pattern to choose from.
#[derive(Debug, Clone)]
struct Candidate {
    skeleton: Skeleton,
    pattern: String,
    /// The skeleton comes from CLDR instead of from the pattern.
    has_own_skeleton: bool,
}

#[derive(Debug, Clone)]
struct Match<'a> {
    candidate: &'a Candidate,
    distance: Distance,
}

/// The patterns of one locale.
pub(super) struct PatternGenerator<'a> {
    data: &'a DateTimePatterns<'a>,
    /// The name of a field, by its `<style>/<field>` key.
    field_name: &'a dyn Fn(&str) -> Option<String>,
    candidates: Vec<Candidate>,
}

impl<'a> PatternGenerator<'a> {
    pub(super) fn new(
        data: &'a DateTimePatterns<'a>,
        field_name: &'a dyn Fn(&str) -> Option<String>,
    ) -> Self {
        let mut generator = Self {
            data,
            field_name,
            candidates: Vec::new(),
        };
        for field in ["G", "y", "Q", "M", "w", "W", "E", "d", "D", "F", "a"] {
            generator.add_pattern(field);
        }
        for field in ["H", "m", "s", "S", "v"] {
            generator.add_pattern(field);
        }
        for style in ["full", "long", "medium", "short"] {
            for kind in ["date", "time"] {
                if let Some(pattern) = data.get(&format!("{kind}/{style}")) {
                    generator.add_pattern(pattern);
                }
            }
        }
        for (skeleton, pattern) in data.available() {
            generator.add_with_skeleton(skeleton, pattern);
        }
        // ICU goes through the patterns by the first letter of their base.
        generator.candidates.sort_by_key(|candidate| {
            let fields = &candidate.skeleton.0;
            fields.iter().flatten().next().map(|field| field.letter)
        });
        generator
    }

    /// Adds a pattern whose fields no other pattern has yet.
    fn add_pattern(&mut self, pattern: &str) {
        let skeleton = Skeleton::of(pattern);
        if !self
            .candidates
            .iter()
            .any(|candidate| candidate.skeleton.has_base_of(&skeleton))
        {
            self.candidates.push(Candidate {
                skeleton,
                pattern: pattern.to_owned(),
                has_own_skeleton: false,
            });
        }
    }

    /// Adds a pattern under the skeleton that CLDR gives it.
    fn add_with_skeleton(&mut self, skeleton: &str, pattern: &str) {
        let candidate = Candidate {
            skeleton: Skeleton::of(skeleton),
            pattern: pattern.to_owned(),
            has_own_skeleton: true,
        };
        match self.candidates.iter_mut().find(|other| {
            other.skeleton.has_base_of(&candidate.skeleton)
                && other.skeleton.has_styles_of(&candidate.skeleton)
        }) {
            Some(other) => *other = candidate,
            None => self.candidates.push(candidate),
        }
    }

    /// The pattern for `dateStyle` and `timeStyle`, with `hour_letter` for the
    /// hour, or the clock of the locale.
    pub(super) fn style_pattern(
        &self,
        date_style: Option<&str>,
        time_style: Option<&str>,
        hour_letter: Option<char>,
    ) -> Option<String> {
        let date = match date_style {
            Some(style) => Some(self.data.get(&format!("date/{style}"))?),
            None => None,
        };
        let time = match time_style {
            Some(style) => Some(self.data.get(&format!("time/{style}"))?),
            None => None,
        };
        let pattern = match (date, time) {
            (Some(date), Some(time)) => {
                let join = self.data.get(&format!("at/{}", date_style?))?;
                fill(join, &[time, date])
            }
            (Some(pattern), None) | (None, Some(pattern)) => pattern.to_owned(),
            (None, None) => return None,
        };
        let Some(letter) = hour_letter else {
            return Some(pattern);
        };
        let has_other_clock = tokens(&pattern).any(|token| {
            matches!(token, Token::Field(found @ ('h' | 'H' | 'K' | 'k'), _) if found != letter)
        });
        if !has_other_clock {
            return Some(pattern);
        }
        let skeleton: String = tokens(&pattern)
            .filter_map(|token| match token {
                Token::Field('a' | 'b' | 'B', _) | Token::Literal(_) => None,
                Token::Field('h' | 'H' | 'K' | 'k', length) => Some((letter, length)),
                Token::Field(other, length) => Some((other, length)),
            })
            .flat_map(|(letter, length)| std::iter::repeat_n(letter, length))
            .collect();
        self.best_pattern(&skeleton)
    }

    /// The letter of the clock that the locale uses.
    pub(super) fn default_hour_letter(&self) -> char {
        let time = self.data.get("time/short").unwrap_or_default();
        tokens(time)
            .find_map(|token| match token {
                Token::Field(letter @ ('h' | 'H' | 'K' | 'k'), _) => Some(letter),
                _ => None,
            })
            .unwrap_or('H')
    }

    /// The pattern for the fields of `skeleton`.
    pub(super) fn best_pattern(&self, skeleton: &str) -> Option<String> {
        let wanted = Skeleton::of(skeleton);
        let best = self.best_match(&wanted, ALL_FIELDS)?;
        let pattern = if best.distance.missing == 0 && !best.distance.has_extra {
            adjust(best.candidate, &wanted, false)
        } else {
            let date = self.assemble(&wanted, wanted.fields() & DATE_FIELDS);
            let time = self.assemble(&wanted, wanted.fields() & TIME_FIELDS);
            match (date, time) {
                (Some(date), Some(time)) => fill(self.join_pattern(&wanted)?, &[&time, &date]),
                (Some(pattern), None) | (None, Some(pattern)) => pattern,
                (None, None) => return None,
            }
        };
        let hour = wanted.get(Field::Hour).map(|hour| hour.letter);
        Some(match hour {
            Some(letter) => with_hour_letter(&pattern, letter),
            None => pattern,
        })
    }

    /// The pattern that joins a time (`{0}`) and a date (`{1}`).
    fn join_pattern(&self, wanted: &Skeleton) -> Option<&str> {
        let month_length = wanted
            .get(Field::Month)
            .map_or(0, |month| month.base_length);
        let style = match month_length {
            4 if wanted.get(Field::Weekday).is_some() => "full",
            4 => "long",
            3 => "medium",
            _ => "short",
        };
        self.data.get(&format!("at/{style}"))
    }

    fn best_match(&self, wanted: &Skeleton, fields: u32) -> Option<Match<'_>> {
        let mut best: Option<Match<'_>> = None;
        for candidate in &self.candidates {
            let distance = wanted.distance(&candidate.skeleton, fields);
            let is_better = best.as_ref().is_none_or(|best| {
                distance.total < best.distance.total
                    || distance.total == best.distance.total
                        && best.distance.missing < distance.missing
            });
            if is_better {
                best = Some(Match {
                    candidate,
                    distance,
                });
                if distance.total == 0 {
                    break;
                }
            }
        }
        best
    }

    /// The best pattern for `fields`, with the fields that it lacks after it.
    fn assemble(&self, wanted: &Skeleton, fields: u32) -> Option<String> {
        const FRACTION: u32 = Field::FractionalSecond.bit();
        const SECOND_AND_FRACTION: u32 = Field::Second.bit() | FRACTION;

        if fields == 0 {
            return None;
        }
        let best = self.best_match(wanted, fields)?;
        let mut pattern = adjust(best.candidate, wanted, false);
        let mut missing = best.distance.missing;
        while missing != 0 {
            if missing & SECOND_AND_FRACTION == FRACTION
                && fields & SECOND_AND_FRACTION == SECOND_AND_FRACTION
            {
                let candidate = Candidate {
                    pattern,
                    ..best.candidate.clone()
                };
                pattern = adjust(&candidate, wanted, true);
                missing &= !FRACTION;
                continue;
            }
            let next = self.best_match(wanted, missing)?;
            let found = missing & !next.distance.missing;
            if found == 0 {
                break;
            }
            let (append_key, name_key) = APPEND_ITEMS[found.ilog2() as usize];
            if let Some(append) = self.data.get(append_key) {
                let name = (self.field_name)(name_key).unwrap_or_default();
                let name = format!("'{}'", name.cow_replace('\'', "''"));
                let next = adjust(next.candidate, wanted, false);
                pattern = fill(append, &[&pattern, &next, &name]);
            }
            missing = next.distance.missing;
        }
        Some(pattern)
    }
}

/// Replaces `{0}`, `{1}` and so on.
fn fill(template: &str, values: &[&str]) -> String {
    let mut filled = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        filled.push_str(&rest[..start]);
        let index = rest[start + 1..]
            .bytes()
            .next()
            .map(|b| b.wrapping_sub(b'0'));
        filled.push_str(
            index
                .and_then(|i| values.get(usize::from(i)))
                .unwrap_or(&""),
        );
        rest = rest.get(start + 3..).unwrap_or_default();
    }
    filled.push_str(rest);
    filled
}

/// Gives the fields of a pattern the lengths that `wanted` asks for.
///
/// `with_fraction` adds the fraction of a second to the seconds.
fn adjust(candidate: &Candidate, wanted: &Skeleton, with_fraction: bool) -> String {
    let mut adjusted = String::with_capacity(candidate.pattern.len() + 4);
    for token in tokens(&candidate.pattern) {
        let (letter, length) = match token {
            Token::Field(letter, length) => (letter, length),
            Token::Literal(literal) => {
                adjusted.push_str(literal);
                continue;
            }
        };
        let field = |letter, length| std::iter::repeat_n(letter, length);
        let Some(kind) = field_kind(letter, length) else {
            adjusted.extend(field(letter, length));
            continue;
        };
        if with_fraction && kind.field == Field::Second {
            adjusted.extend(field(letter, length));
            if let Some(fraction) = wanted.get(Field::FractionalSecond) {
                adjusted.push('.');
                adjusted.extend(field('S', fraction.length));
            }
            continue;
        }
        let Some(wanted) = wanted.get(kind.field) else {
            adjusted.extend(field(letter, length));
            continue;
        };

        // One to three letters mean the same for `E`, but not for `c` and `e`.
        let wanted_length = if wanted.letter == 'E' {
            wanted.length.max(3)
        } else {
            wanted.length
        };
        let keeps_length = matches!(kind.field, Field::Minute | Field::Second)
            || candidate.has_own_skeleton
                && candidate.skeleton.get(kind.field).is_none_or(|own| {
                    own.length == wanted_length || (kind.style > 0) != (own.style > 0)
                });
        let adjusted_length = if keeps_length { length } else { wanted_length };
        let keeps_letter = matches!(
            kind.field,
            Field::Hour | Field::Month | Field::Weekday | Field::Year
        );
        let adjusted_letter = match if keeps_letter { letter } else { wanted.letter } {
            'E' if adjusted_length < 3 => 'e',
            letter => letter,
        };
        adjusted.extend(field(adjusted_letter, adjusted_length));
    }
    adjusted
}

/// Writes the hours of a pattern with `letter`.
fn with_hour_letter(pattern: &str, letter: char) -> String {
    let mut replaced = String::with_capacity(pattern.len());
    for token in tokens(pattern) {
        match token {
            Token::Field('h' | 'H' | 'K' | 'k', length) => {
                replaced.extend(std::iter::repeat_n(letter, length));
            }
            Token::Field(other, length) => replaced.extend(std::iter::repeat_n(other, length)),
            Token::Literal(literal) => replaced.push_str(literal),
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGLISH: DateTimePatterns<'static> = DateTimePatterns {
        available: std::borrow::Cow::Borrowed(
            "Hm\tHH:mm\nHms\tHH:mm:ss\nMMMd\tMMM d\nMd\tM/d\nhm\th:mm a\nyM\tM/y\nyMMMd\tMMM d, y\nyMd\tM/d/y\n",
        ),
        other: std::borrow::Cow::Borrowed(
            "date/full\tEEEE, MMMM d, y\ndate/short\tM/d/yy\ntime/short\th:mm a\n\
             at/medium\t{1}, {0}\nat/short\t{1}, {0}\nat/full\t{1} 'at' {0}\n\
             append/Day\t{0} ({2}: {1})\n",
        ),
    };

    fn best(skeleton: &str) -> String {
        let field_name = |key: &str| (key == "long/day").then(|| "day".to_owned());
        PatternGenerator::new(&ENGLISH, &field_name)
            .best_pattern(skeleton)
            .unwrap()
    }

    #[test]
    fn splits_quoted_text_from_fields() {
        let found: Vec<_> = tokens("d 'de' MMMM, y").collect();
        assert_eq!(
            found,
            [
                Token::Field('d', 1),
                Token::Literal(" "),
                Token::Literal("'de'"),
                Token::Literal(" "),
                Token::Field('M', 4),
                Token::Literal(", "),
                Token::Field('y', 1),
            ]
        );
    }

    #[test]
    fn takes_the_lengths_that_are_asked_for() {
        assert_eq!(best("yMd"), "M/d/y");
        assert_eq!(best("yMMdd"), "MM/dd/y");
        assert_eq!(best("yyMMMd"), "MMM d, yy");
        assert_eq!(best("yMMMMd"), "MMMM d, y");
    }

    #[test]
    fn joins_a_date_and_a_time() {
        assert_eq!(best("MMMdhmm"), "MMM d, h:mm a");
        assert_eq!(best("Mdhhmm"), "M/d, hh:mm a");
    }

    #[test]
    fn appends_a_field_that_no_pattern_has() {
        assert_eq!(best("yd"), "y ('day': d)");
    }

    #[test]
    fn styles_follow_the_clock() {
        let generator = PatternGenerator::new(&ENGLISH, &|_| None);
        let style = |hour| generator.style_pattern(Some("full"), Some("short"), Some(hour));
        assert_eq!(style('h').unwrap(), "EEEE, MMMM d, y 'at' h:mm a");
        assert_eq!(
            generator
                .style_pattern(None, Some("short"), Some('H'))
                .unwrap(),
            "HH:mm"
        );
    }
}

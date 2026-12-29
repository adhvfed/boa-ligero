use crate::classicalbacktrack;
use crate::emit;
use crate::exec;
use crate::indexing;
use crate::insn::CompiledRegex;
use crate::optimizer;
use crate::parse;
#[cfg(feature = "utf16")]
use crate::steps::{Counter, NoCount, StepCheck};
use crate::types::MAX_CAPTURE_GROUPS;
use std::iter::FusedIterator;

#[cfg(feature = "utf16")]
use crate::{
    classicalbacktrack::BacktrackExecutor,
    indexing::{Latin1Input, Ucs2Input, Utf16Input},
};

#[cfg(feature = "backend-pikevm")]
use crate::pikevm;
use crate::util::to_char_sat;

use core::{fmt, str::FromStr};
#[cfg(feature = "std")]
#[cfg(not(feature = "std"))]
use {
    alloc::{string::String, vec::Vec},
    hashbrown::{HashMap, hash_map::Iter},
};

pub use parse::Error;

/// Flags used to control regex parsing.
/// The default flags are case-sensitive, not-multiline, and optimizing.
#[derive(Debug, Copy, Clone, Default)]
pub struct Flags {
    /// If set, make the regex case-insensitive.
    /// Equivalent to the 'i' flag in JavaScript.
    pub icase: bool,

    /// If set, ^ and $ match at line separators, not just the input boundaries.
    /// Equivalent to the 'm' flag in JavaScript.
    pub multiline: bool,

    /// If set, . matches at line separators as well as any other character.
    /// Equivalent to the 's' flag in JavaScript.
    pub dot_all: bool,

    /// If set, disable regex IR passes.
    pub no_opt: bool,

    /// If set, the regex is interpreted as a Unicode regex.
    /// Equivalent to the 'u' flag in JavaScript.
    pub unicode: bool,

    /// If set, the regex is interpreted as a UnicodeSets regex.
    /// Equivalent to the 'v' flag in JavaScript.
    pub unicode_sets: bool,
}

impl Flags {
    /// Whether either Unicode mode is active.
    #[inline]
    pub(crate) const fn unicode_mode(self) -> bool {
        self.unicode || self.unicode_sets
    }

    /// Construct a Flags from a Unicode codepoints iterator, using JavaScript field names.
    /// 'i' means to ignore case, 'm' means multiline, 'u' means Unicode, and 'v' means UnicodeSets.
    /// Note the 'g' flag implies a stateful regex and is not supported.
    /// Other flags are not implemented and are ignored.
    #[inline]
    pub fn new<T: Iterator<Item = u32>>(chars: T) -> Self {
        let mut result = Self::default();
        for c in chars {
            match to_char_sat(c) {
                'm' => {
                    result.multiline = true;
                }
                'i' => {
                    result.icase = true;
                }
                's' => {
                    result.dot_all = true;
                }
                'u' => {
                    result.unicode = true;
                }
                'v' => {
                    result.unicode_sets = true;
                }
                _ => {
                    // Silently skip unsupported flags.
                }
            }
        }
        result
    }
}

impl From<&str> for Flags {
    /// Construct a Flags from a string, using JavaScript field names.
    ///
    /// See also: [`Flags::new`].
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s.chars().map(u32::from))
    }
}

impl fmt::Display for Flags {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.multiline {
            f.write_str("m")?;
        }
        if self.icase {
            f.write_str("i")?;
        }
        if self.dot_all {
            f.write_str("s")?;
        }
        if self.unicode {
            f.write_str("u")?;
        }
        if self.unicode_sets {
            f.write_str("v")?;
        }
        Ok(())
    }
}

/// Range is used to express the extent of a match, as indexes into the input
/// string.
pub type Range = core::ops::Range<usize>;

/// An iterator type which yields `Match`es found in a string.
pub type Matches<'r, 't> = exec::Matches<backends::DefaultExecutor<'r, 't>>;

/// An iterator type which yields `Match`es found in a string, supporting ASCII
/// only.
pub type AsciiMatches<'r, 't> = exec::Matches<backends::DefaultAsciiExecutor<'r, 't>>;

/// A Match represents a portion of a string which was found to match a Regex.
#[derive(Debug, Clone)]
pub struct Match {
    /// The total range of the match. Note this may be empty, if the regex
    /// matched an empty string.
    pub range: Range,

    /// The list of captures. This has length equal to the number of capturing
    /// groups in the regex. For each capture, if the value is None, that group
    /// did not match (for example, it was in a not-taken branch of an
    /// alternation). If the value is Some, the group did match with the
    /// enclosed range.
    pub captures: Vec<Option<Range>>,

    // A list of capture group names. This is either:
    //   - Empty, if there were no named capture groups.
    //   - A list of names with length `captures.len()`, corresponding to the
    //     capture group names in order. Groups without names have an empty string.
    pub(crate) group_names: Box<[Box<str>]>,
}

impl Match {
    /// Access a group by index, using the convention of Python's group()
    /// function. Index 0 is the total match, index 1 is the first capture
    /// group.
    #[inline]
    pub fn group(&self, idx: usize) -> Option<Range> {
        if idx == 0 {
            Some(self.range.clone())
        } else if idx <= self.captures.len() {
            self.captures[idx - 1].clone()
        } else {
            None
        }
    }

    /// Access a named group by name.
    #[inline]
    pub fn named_group(&self, name: &str) -> Option<Range> {
        // Empty strings are used as sentinels to indicate unnamed group.
        if name.is_empty() {
            return None;
        }
        let pos = self.group_names.iter().position(|s| s.as_ref() == name)?;
        self.captures[pos].clone()
    }

    /// Return an iterator over the named groups of a Match.
    #[inline]
    pub fn named_groups(&self) -> NamedGroups<'_> {
        NamedGroups::new(self)
    }

    /// Returns the range over the starting and ending byte offsets of the match in the haystack.
    ///
    /// This is a convenience function to work around
    /// the fact that Range does not support Copy.
    #[inline]
    pub fn range(&self) -> Range {
        self.range.clone()
    }

    /// Returns the starting byte offset of the match in the haystack.
    #[inline]
    pub fn start(&self) -> usize {
        self.range.start
    }

    /// Returns the ending byte offset of the match in the haystack.
    #[inline]
    pub fn end(&self) -> usize {
        self.range.end
    }

    /// Returns the matched text as a string slice.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use regress::Regex;
    ///
    /// let re = Regex::new(r"\d+").unwrap();
    /// let text = "Price: $123";
    /// let m = re.find(text).unwrap();
    /// assert_eq!(m.as_str(text), "123");
    /// ```
    #[inline]
    pub fn as_str<'t>(&self, text: &'t str) -> &'t str {
        &text[self.range()]
    }

    /// Return an iterator over a Match. The first returned value is the total
    /// match, and subsequent values represent the capture groups.
    #[inline]
    pub fn groups(&self) -> Groups<'_> {
        Groups::new(self)
    }
}

/// An iterator over the capture groups of a [`Match`]
///
/// This struct is created by the [`groups`] method on [`Match`].
///
/// [`Match`]: ../struct.Match.html
/// [`groups`]: ../struct.Match.html#method.groups
#[derive(Clone)]
pub struct Groups<'m> {
    mat: &'m Match,

    // The next group index to return, where 0 references the total match.
    next_group_idx: usize,

    // The maximum group index to return, with a +1 for the implicit total match.
    // For example, in a regex with 1 capture group, this will be 2.
    max: usize,
}

impl<'m> Groups<'m> {
    #[inline]
    fn new(mat: &'m Match) -> Self {
        Self {
            mat,
            next_group_idx: 0,
            max: mat.captures.len() + 1, // +1 for the total match
        }
    }
}

impl Iterator for Groups<'_> {
    type Item = Option<Range>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.next_group_idx;
        if i < self.max {
            self.next_group_idx += 1;
            Some(self.mat.group(i))
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let size = self.max.saturating_sub(self.next_group_idx);
        (size, Some(size))
    }
}

impl<'m> ExactSizeIterator for Groups<'m> {}
impl<'m> FusedIterator for Groups<'m> {}

/// An iterator over the named capture groups of a [`Match`]
///
/// This struct is created by the [`named_groups`] method on [`Match`].
///
/// [`Match`]: ../struct.Match.html
/// [`named_groups`]: ../struct.Match.html#method.named_groups
#[derive(Clone)]
pub struct NamedGroups<'m> {
    mat: &'m Match,

    // The next group name index to return.
    // Note unlike `Groups` this does NOT include the implicit total match.
    // That is, group 0 is the first capture group, NOT the total match.
    next_group_idx: usize,
}

impl<'m> NamedGroups<'m> {
    #[inline]
    fn new(mat: &'m Match) -> Self {
        Self {
            mat,
            next_group_idx: 0,
        }
    }
}

impl<'m> Iterator for NamedGroups<'m> {
    type Item = (&'m str, Option<Range>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // Increment next_group_idx until we find a non-empty name that we haven't seen yet.
        debug_assert!(self.next_group_idx <= self.mat.group_names.len());
        let end = self.mat.group_names.len();

        loop {
            let mut idx = self.next_group_idx;
            // Skip empty names
            while idx < end && self.mat.group_names[idx].is_empty() {
                idx += 1;
            }
            if idx == end {
                return None;
            }

            let name = self.mat.group_names[idx].as_ref();

            // Check if we've already returned this name (by looking backwards)
            let already_seen = self.mat.group_names[..idx]
                .iter()
                .any(|n| n.as_ref() == name);

            if already_seen {
                // Skip this duplicate and continue to next
                self.next_group_idx = idx + 1;
                continue;
            }

            // This is the first occurrence of this name. Find the best range value.
            // Prefer a Some value over None when there are duplicate names.
            let mut best_range = self.mat.captures[idx].clone();
            for check_idx in (idx + 1)..end {
                if self.mat.group_names[check_idx].as_ref() == name {
                    // Found a duplicate name. Prefer a Some value over None.
                    if best_range.is_none() && self.mat.captures[check_idx].is_some() {
                        best_range = self.mat.captures[check_idx].clone();
                        break; // Stop once we find a Some value
                    }
                }
            }

            self.next_group_idx = idx + 1;
            return Some((name, best_range));
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let size = self.mat.group_names[self.next_group_idx..]
            .iter()
            .filter(|s| !s.is_empty())
            .count();

        (size, Some(size))
    }
}

impl<'m> ExactSizeIterator for NamedGroups<'m> {}
impl<'m> FusedIterator for NamedGroups<'m> {}

/// A Regex is the compiled version of a pattern.
#[derive(Debug, Clone)]
pub struct Regex {
    cr: CompiledRegex,
}

impl From<CompiledRegex> for Regex {
    fn from(cr: CompiledRegex) -> Self {
        Self { cr }
    }
}

impl Regex {
    /// Construct a regex by parsing `pattern` using the default flags.
    /// An Error may be returned if the syntax is invalid.
    /// Note that this is rather expensive; prefer to cache a Regex which is
    /// intended to be used more than once.
    #[inline]
    pub fn new(pattern: &str) -> Result<Regex, Error> {
        Self::with_flags(pattern, Flags::default())
    }

    /// Construct a regex by parsing `pattern` with `flags`.
    /// An Error may be returned if the syntax is invalid.
    //
    /// Note it is preferable to cache a Regex which is intended to be used more
    /// than once, as the parse may be expensive. For example:
    #[inline]
    pub fn with_flags<F>(pattern: &str, flags: F) -> Result<Regex, Error>
    where
        F: Into<Flags>,
    {
        Self::from_unicode(pattern.chars().map(u32::from), flags)
    }

    /// Construct a regex by parsing `pattern` with `flags`, where
    /// `pattern` is an iterator of `u32` Unicode codepoints.
    /// An Error may be returned if the syntax is invalid.
    /// This allows parsing regular expressions from exotic strings in
    /// other encodings, such as UTF-16 or UTF-32.
    pub fn from_unicode<I, F>(pattern: I, flags: F) -> Result<Regex, Error>
    where
        I: Iterator<Item = u32> + Clone,
        F: Into<Flags>,
    {
        let flags = flags.into();
        let mut ire = parse::try_parse(pattern, flags)?;
        if !flags.no_opt {
            optimizer::optimize(&mut ire);
        }
        let cr = emit::emit(&ire);
        Ok(Regex { cr })
    }

    /// Searches `text` to find the first match.
    #[inline]
    pub fn find(&self, text: &str) -> Option<Match> {
        self.find_iter(text).next()
    }

    /// Searches `text`, returning an iterator over non-overlapping matches.
    /// Note that the resulting Iterator borrows both the regex `'r` and the
    /// input string as `'t`.
    #[inline]
    pub fn find_iter<'r, 't>(&'r self, text: &'t str) -> Matches<'r, 't> {
        self.find_from(text, 0)
    }

    /// Returns an iterator for matches found in 'text' starting at byte index
    /// `start`. Note this may be different from passing a sliced `text` in
    /// the case of lookbehind assertions.
    /// Example:
    ///
    ///  ```rust
    ///   use regress::Regex;
    ///   let text = "xyxy";
    ///   let re = Regex::new(r"(?<=x)y").unwrap();
    ///   let t1 = re.find(&text[1..]).unwrap().range();
    ///   assert!(t1 == (2..3));
    ///   let t2 = re.find_from(text, 1).next().unwrap().range();
    ///   assert!(t2 == (1..2));
    ///   ```
    #[inline]
    pub fn find_from<'r, 't>(&'r self, text: &'t str, start: usize) -> Matches<'r, 't> {
        backends::find(self, text, start)
    }

    /// Searches `text` to find the first match.
    /// The input text is expected to be ascii-only: only ASCII case-folding is
    /// supported.
    #[inline]
    pub fn find_ascii(&self, text: &str) -> Option<Match> {
        self.find_iter_ascii(text).next()
    }

    /// Searches `text`, returning an iterator over non-overlapping matches.
    /// The input text is expected to be ascii-only: only ASCII case-folding is
    /// supported.
    #[inline]
    pub fn find_iter_ascii<'r, 't>(&'r self, text: &'t str) -> AsciiMatches<'r, 't> {
        self.find_from_ascii(text, 0)
    }

    /// Returns an iterator for matches found in 'text' starting at byte index
    /// `start`.
    #[inline]
    pub fn find_from_ascii<'r, 't>(&'r self, text: &'t str, start: usize) -> AsciiMatches<'r, 't> {
        backends::find(self, text, start)
    }

    /// Returns whether the program has a match at every valid start position.
    ///
    /// A caller that needs only a boolean can use this proof. A match may
    /// still prefer a longer alternative, and metered execution must run
    /// the program to account for its steps.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn has_unconditional_match(&self) -> bool {
        self.cr.unconditional_match
    }

    /// Whether the search program proves that every match consumes input.
    /// A missing proof does not imply that an empty match is possible.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn requires_nonempty_match(&self) -> bool {
        self.is_plain_literal()
            || matches!(&self.cr.start_char, Some(start) if !matches!(start, crate::insn::StartChar::Anchors(_)))
    }

    /// Returns whether this regex is a plain literal with a direct fast-path matcher.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn is_plain_literal(&self) -> bool {
        self.cr.plain_literal.is_some()
    }

    /// Invokes `f` for every non-overlapping match in Latin-1 `text` when this regex
    /// is a plain literal, returning `true`. Returns `false` if not a plain literal.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn for_each_plain_literal_latin1(&self, text: &[u8], mut f: impl FnMut(Range)) -> bool {
        let Some(lit) = &self.cr.plain_literal else {
            return false;
        };
        if lit.anchored {
            if let Some(end) = lit.match_latin1_at(text, 0) {
                f(0..end);
            }
            return true;
        }
        let Some(bytes) = lit.latin1_bytes.as_deref() else {
            return true;
        };
        match bytes {
            [] => return false,
            &[b0] => {
                for pos in memchr::memchr_iter(b0, text) {
                    f(pos..pos + 1);
                }
            }
            &[b0, b1] => {
                let mut pos = 0;
                while pos + 2 <= text.len() {
                    let Some(off) = memchr::memchr(b0, &text[pos..text.len() - 1]) else {
                        break;
                    };
                    let start = pos + off;
                    if text[start + 1] == b1 {
                        f(start..start + 2);
                        pos = start + 2;
                    } else {
                        pos = start + 1;
                    }
                }
            }
            _ if text.len() < bytes.len() => {}
            _ => {
                // Find each occurrence of the rarest byte, then compare the
                // whole literal around it. Matches do not overlap.
                let len = bytes.len();
                let rare = lit.latin1_rare;
                let candidates = &text[rare..text.len() - (len - 1 - rare)];
                let mut pos = 0;
                while let Some(offset) = memchr::memchr(bytes[rare], &candidates[pos..]) {
                    let start = pos + offset;
                    if crate::insn::short_bytes_equal(&text[start..start + len], bytes) {
                        f(start..start + len);
                        pos = start + len;
                    } else {
                        pos = start + 1;
                    }
                    if pos >= candidates.len() {
                        break;
                    }
                }
            }
        }
        true
    }

    /// Visit all non-overlapping Latin-1 ranges without materializing captures.
    /// For metered execution use [`Self::find_ranges_from_latin1_checked`] instead.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn for_each_range_latin1(&self, text: &[u8], mut found: impl FnMut(Range)) {
        if !self.for_each_plain_literal_latin1(text, &mut found)
            && !self
                .cr
                .fixed_span
                .as_ref()
                .is_some_and(|span| span.visit_runs_latin1(&self.cr, text, &mut found))
        {
            self.find_ranges_from_latin1(text, 0).for_each(found);
        }
    }

    /// Counts non-overlapping Latin-1 matches without materializing captures.
    #[cfg(feature = "utf16")]
    pub fn count_ranges_latin1(&self, text: &[u8]) -> usize {
        if let Some(literal) = &self.cr.plain_literal
            && let Some(&[byte]) = literal.latin1_bytes.as_deref()
            && !literal.anchored
        {
            return memchr::memchr_iter(byte, text).count();
        }
        let mut count = 0;
        self.for_each_range_latin1(text, |_| count += 1);
        count
    }

    /// Returns an iterator for matches found in 'text' starting at index `start`.
    #[cfg(feature = "utf16")]
    pub fn find_from_utf16<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
    ) -> exec::Matches<BacktrackExecutor<'r, Utf16Input<'t>>> {
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount),
            start,
        )
    }

    /// Like [`Self::find_from_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_from_utf16_checked<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> exec::Matches<BacktrackExecutor<'r, Utf16Input<'t>, Counter<'r>>> {
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check)),
            start,
        )
    }

    /// Returns an iterator for matches found in 'text' starting at index `start`.
    #[cfg(feature = "utf16")]
    pub fn find_from_ucs2<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
    ) -> exec::Matches<BacktrackExecutor<'r, Ucs2Input<'t>>> {
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount),
            start,
        )
    }

    /// Like [`Self::find_from_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_from_ucs2_checked<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> exec::Matches<BacktrackExecutor<'r, Ucs2Input<'t>, Counter<'r>>> {
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check)),
            start,
        )
    }

    /// Returns an iterator for matches found in Latin-1 text starting at a byte offset.
    #[cfg(feature = "utf16")]
    pub fn find_from_latin1<'r, 't>(
        &'r self,
        text: &'t [u8],
        start: usize,
    ) -> exec::Matches<BacktrackExecutor<'r, Latin1Input<'t>>> {
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount),
            start,
        )
    }

    /// Like [`Self::find_from_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_from_latin1_checked<'r, 't>(
        &'r self,
        text: &'t [u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> exec::Matches<BacktrackExecutor<'r, Latin1Input<'t>, Counter<'r>>> {
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        exec::Matches::new(
            BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check)),
            start,
        )
    }

    /// Iterates over UTF-16 match ranges without materializing capture results.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_utf16<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).ranges(start)
    }

    /// Like [`Self::find_ranges_from_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_utf16_checked<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .ranges(start)
    }

    /// Iterates over UCS-2 match ranges without materializing capture results.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_ucs2<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        if self.cr.fixed_span.is_some() || self.cr.plain_literal.is_some() {
            let mut position = start;
            return exec::EitherIter::Left(core::iter::from_fn(move || {
                let range = self.find_first_range_ucs2(text, position)?;
                position = range.end + usize::from(range.is_empty());
                Some(range)
            }));
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        exec::EitherIter::Right(
            BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).ranges(start),
        )
    }

    /// Like [`Self::find_ranges_from_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_ucs2_checked<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .ranges(start)
    }

    /// Like [`Self::find_ranges_from_ucs2_checked`], allowing a forward
    /// scanner that polls on code units instead of backtracks. Use this
    /// for cancellation, not for an exact backtracking budget.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_ucs2_preemptible<'r, 't>(
        &'r self,
        text: &'t [u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        if let Some(dispatch) = self.cr.fixed_span.as_ref().and_then(|span| span.dispatch()) {
            return exec::EitherIter::Left(dispatch.ranges_checked(
                &self.cr,
                text,
                start,
                Counter::new(check),
            ));
        }
        exec::EitherIter::Right(self.find_ranges_from_ucs2_checked(text, start, check))
    }

    /// Iterates over Latin-1 match ranges without materializing capture results.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_latin1<'r, 't>(
        &'r self,
        text: &'t [u8],
        start: usize,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        if self.cr.fixed_span.is_some() || self.cr.plain_literal.is_some() {
            let mut position = start;
            return exec::EitherIter::Left(core::iter::from_fn(move || {
                let range = self.find_first_range_latin1(text, position)?;
                position = range.end + usize::from(range.is_empty());
                Some(range)
            }));
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        exec::EitherIter::Right(
            BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).ranges(start),
        )
    }

    /// Like [`Self::find_ranges_from_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_latin1_checked<'r, 't>(
        &'r self,
        text: &'t [u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .ranges(start)
    }

    /// Like [`Self::find_ranges_from_latin1_checked`], allowing a forward
    /// scanner that polls on code units instead of backtracks. Use this
    /// for cancellation, not for an exact backtracking budget.
    #[cfg(feature = "utf16")]
    pub fn find_ranges_from_latin1_preemptible<'r, 't>(
        &'r self,
        text: &'t [u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> impl Iterator<Item = Range> + use<'r, 't> {
        if let Some(dispatch) = self.cr.fixed_span.as_ref().and_then(|span| span.dispatch()) {
            return exec::EitherIter::Left(dispatch.ranges_checked(
                &self.cr,
                text,
                start,
                Counter::new(check),
            ));
        }
        exec::EitherIter::Right(self.find_ranges_from_latin1_checked(text, start, check))
    }

    /// Returns the number of capturing groups in this regex.
    #[inline]
    pub fn captures_count(&self) -> usize {
        self.cr.groups as usize
    }

    #[cfg(feature = "utf16")]
    #[inline]
    fn plain_match(range: Range) -> Match {
        Match {
            range,
            captures: Vec::new(),
            group_names: Box::new([]),
        }
    }

    /// Finds the first match in Latin-1 text starting at byte offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_latin1(&self, text: &[u8], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_latin1_from(text, start).map(Self::plain_match);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).find_first(start)
    }

    /// Like [`Self::find_first_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_latin1_checked<'r>(
        &'r self,
        text: &[u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_latin1_from(text, start).map(Self::plain_match);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .find_first(start)
    }

    /// Finds the first match in UCS-2 text starting at code unit offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_ucs2(&self, text: &[u16], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_ucs2_from(text, start).map(Self::plain_match);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).find_first(start)
    }

    /// Like [`Self::find_first_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_ucs2_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_ucs2_from(text, start).map(Self::plain_match);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .find_first(start)
    }

    /// Finds the first match in UTF-16 text starting at code unit offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_utf16(&self, text: &[u16], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_utf16_from(text, start).map(Self::plain_match);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).find_first(start)
    }

    /// Like [`Self::find_first_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_utf16_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_utf16_from(text, start).map(Self::plain_match);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .find_first(start)
    }

    /// Finds the first match range in Latin-1 text starting at byte offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_latin1(&self, text: &[u8], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_latin1_from(text, start);
        }
        if let Some(program) = &self.cr.fixed_span {
            return program.find(&self.cr, text, start);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).find_first_range(start)
    }

    /// Like [`Self::find_first_range_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_latin1_checked<'r>(
        &'r self,
        text: &[u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_latin1_from(text, start);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .find_first_range(start)
    }

    /// Finds the first match range in UCS-2 text starting at code unit offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_ucs2(&self, text: &[u16], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_ucs2_from(text, start);
        }
        if let Some(program) = &self.cr.fixed_span {
            return program.find(&self.cr, text, start);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).find_first_range(start)
    }

    /// Like [`Self::find_first_range_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_ucs2_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_ucs2_from(text, start);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .find_first_range(start)
    }

    /// Finds the first match range in UTF-16 text starting at code unit offset `start`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_utf16(&self, text: &[u16], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_utf16_from(text, start);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).find_first_range(start)
    }

    /// Like [`Self::find_first_range_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_first_range_utf16_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            return literal.find_utf16_from(text, start);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .find_first_range(start)
    }

    /// Matches Latin-1 text at exactly the given byte offset.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_latin1(&self, text: &[u8], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_latin1_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).match_at(start)
    }

    /// Like [`Self::find_at_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_latin1_checked<'r>(
        &'r self,
        text: &[u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_latin1_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .match_at(start)
    }

    /// Matches UTF-16 text at exactly the given code unit offset.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_utf16(&self, text: &[u16], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_utf16_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).match_at(start)
    }

    /// Like [`Self::find_at_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_utf16_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_utf16_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .match_at(start)
    }

    /// Matches UCS-2 text at exactly the given code unit offset.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_ucs2(&self, text: &[u16], start: usize) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_ucs2_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, NoCount).match_at(start)
    }

    /// Like [`Self::find_at_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_at_ucs2_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Match> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_ucs2_at(text, start)?;
            return Some(Self::plain_match(start..end));
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, true, Counter::new(check))
            .match_at(start)
    }

    /// Matches Latin-1 text at the given byte offset and returns only the range.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_latin1(&self, text: &[u8], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_latin1_at(text, start)?;
            return Some(start..end);
        }
        if let Some(program) = &self.cr.fixed_span {
            return program.match_at(&self.cr, text, start);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).match_range_at(start)
    }

    /// Like [`Self::find_range_at_latin1`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_latin1_checked<'r>(
        &'r self,
        text: &[u8],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_latin1_at(text, start)?;
            return Some(start..end);
        }
        let input = Latin1Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .match_range_at(start)
    }

    /// Matches UTF-16 text at the given code unit offset and returns only the range.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_utf16(&self, text: &[u16], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_utf16_at(text, start)?;
            return Some(start..end);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).match_range_at(start)
    }

    /// Like [`Self::find_range_at_utf16`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_utf16_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_utf16_at(text, start)?;
            return Some(start..end);
        }
        let input = Utf16Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .match_range_at(start)
    }

    /// Matches UCS-2 text at the given code unit offset and returns only the range.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_ucs2(&self, text: &[u16], start: usize) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_ucs2_at(text, start)?;
            return Some(start..end);
        }
        if let Some(program) = &self.cr.fixed_span {
            return program.match_at(&self.cr, text, start);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, NoCount).match_range_at(start)
    }

    /// Like [`Self::find_range_at_ucs2`], and reports the steps of the match to `check`.
    #[cfg(feature = "utf16")]
    #[inline]
    pub fn find_range_at_ucs2_checked<'r>(
        &'r self,
        text: &[u16],
        start: usize,
        check: StepCheck<'r>,
    ) -> Option<Range> {
        if let Some(literal) = &self.cr.plain_literal {
            let end = literal.match_ucs2_at(text, start)?;
            return Some(start..end);
        }
        let input = Ucs2Input::new(text, self.cr.flags.unicode_mode());
        BacktrackExecutor::with_unit_input(input, &self.cr, false, Counter::new(check))
            .match_range_at(start)
    }

    /// Replaces the first match of the regex in `text` with the replacement string.
    ///
    /// The replacement string may contain capture group references in the form `$1`, `$2`, etc.,
    /// where `$1` refers to the first capture group, `$2` to the second, and so on.
    /// `$0` refers to the entire match. Use `$$` to insert a literal `$`.
    ///
    /// If no match is found, the original text is returned unchanged.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use regress::Regex;
    ///
    /// let re = Regex::new(r"(\w+)\s+(\w+)").unwrap();
    /// let result = re.replace("hello world", "$2 $1");
    /// assert_eq!(result, "world hello");
    ///
    /// let re = Regex::new(r"(\d{4})-(\d{2})-(\d{2})").unwrap();
    /// let result = re.replace("2023-12-25", "$2/$3/$1");
    /// assert_eq!(result, "12/25/2023");
    /// ```
    pub fn replace(&self, text: &str, replacement: &str) -> String {
        match self.find(text) {
            Some(m) => {
                let mut result = String::with_capacity(text.len());
                result.push_str(&text[..m.start()]);
                self.expand_replacement(&m, text, replacement, &mut result);
                result.push_str(&text[m.end()..]);
                result
            }
            None => text.to_string(),
        }
    }

    /// Replaces all matches of the regex in `text` with the replacement string.
    ///
    /// The replacement string may contain capture group references in the form `$1`, `$2`, etc.,
    /// where `$1` refers to the first capture group, `$2` to the second, and so on.
    /// `$0` refers to the entire match. Use `$$` to insert a literal `$`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use regress::Regex;
    ///
    /// let re = Regex::new(r"(\w+)\s+(\w+)").unwrap();
    /// let result = re.replace_all("hello world foo bar", "$2-$1");
    /// assert_eq!(result, "world-hello bar-foo");
    ///
    /// let re = Regex::new(r"\b(\w)(\w+)").unwrap();
    /// let result = re.replace_all("hello world", "$1.$2");
    /// assert_eq!(result, "h.ello w.orld");
    /// ```
    pub fn replace_all(&self, text: &str, replacement: &str) -> String {
        let mut result = String::with_capacity(text.len());
        let mut last_end = 0;

        for m in self.find_iter(text) {
            result.push_str(&text[last_end..m.start()]);
            self.expand_replacement(&m, text, replacement, &mut result);
            last_end = m.end();
        }

        result.push_str(&text[last_end..]);
        result
    }

    /// Replaces the first match of the regex in `text` using a closure.
    ///
    /// The closure receives a `&Match` and should return the replacement string.
    /// This is useful for dynamic replacements that depend on the match details.
    ///
    /// If no match is found, the original text is returned unchanged.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use regress::Regex;
    ///
    /// let re = Regex::new(r"\d+").unwrap();
    /// let text = "Price: $123";
    /// let result = re.replace_with(text, |m| {
    ///     let num: i32 = m.as_str(text).parse().unwrap();
    ///     format!("{}", num * 2)
    /// });
    /// assert_eq!(result, "Price: $246");
    /// ```
    pub fn replace_with<F>(&self, text: &str, replacement: F) -> String
    where
        F: FnOnce(&Match) -> String,
    {
        match self.find(text) {
            Some(m) => {
                let mut result = String::with_capacity(text.len());
                result.push_str(&text[..m.start()]);
                result.push_str(&replacement(&m));
                result.push_str(&text[m.end()..]);
                result
            }
            None => text.to_string(),
        }
    }

    /// Replaces all matches of the regex in `text` using a closure.
    ///
    /// The closure receives a `&Match` and should return the replacement string.
    /// This is useful for dynamic replacements that depend on the match details.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use regress::Regex;
    ///
    /// let re = Regex::new(r"\d+").unwrap();
    /// let text = "Items: 5, 10, 15";
    /// let result = re.replace_all_with(text, |m| {
    ///     let num: i32 = m.as_str(text).parse().unwrap();
    ///     format!("[{}]", num * 10)
    /// });
    /// assert_eq!(result, "Items: [50], [100], [150]");
    /// ```
    pub fn replace_all_with<F>(&self, text: &str, replacement: F) -> String
    where
        F: Fn(&Match) -> String,
    {
        let mut result = String::with_capacity(text.len());
        let mut last_end = 0;

        for m in self.find_iter(text) {
            result.push_str(&text[last_end..m.start()]);
            result.push_str(&replacement(&m));
            last_end = m.end();
        }

        result.push_str(&text[last_end..]);
        result
    }

    /// Helper method to expand replacement strings with capture group substitutions.
    fn expand_replacement(&self, m: &Match, text: &str, replacement: &str, output: &mut String) {
        let mut chars = replacement.chars().peekable();

        while let Some(ch) = chars.next() {
            if ch == '$' {
                match chars.peek() {
                    Some('$') => {
                        // $$ -> literal $
                        chars.next();
                        output.push('$');
                    }
                    Some(&digit) if digit.is_ascii_digit() => {
                        // Parse the group number
                        let mut group_num = 0;
                        while let Some(&digit) = chars.peek() {
                            if digit.is_ascii_digit() {
                                chars.next();
                                group_num = group_num * 10 + (digit as u32 - '0' as u32) as usize;
                                // Limit to reasonable group numbers to avoid overflow
                                if group_num > MAX_CAPTURE_GROUPS {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        // Get the matched text for this group
                        if let Some(range) = m.group(group_num) {
                            output.push_str(&text[range]);
                        }
                        // If group doesn't exist or didn't match, add nothing
                    }
                    Some('{') => {
                        // Handle ${name} syntax for named groups
                        chars.next(); // consume '{'
                        let mut name = String::new();
                        let mut found_closing_brace = false;

                        for ch in chars.by_ref() {
                            if ch == '}' {
                                found_closing_brace = true;
                                break;
                            }
                            name.push(ch);
                        }

                        if found_closing_brace {
                            if let Some(range) = m.named_group(&name) {
                                output.push_str(&text[range]);
                            }
                        } else {
                            // Malformed ${...}, treat as literal
                            output.push_str("${");
                            output.push_str(&name);
                        }
                    }
                    _ => {
                        // Just a $ at end or followed by non-digit
                        output.push('$');
                    }
                }
            } else {
                output.push(ch);
            }
        }
    }
}

impl FromStr for Regex {
    type Err = Error;

    /// Attempts to parse a string into a regular expression
    #[inline]
    fn from_str(s: &str) -> Result<Self, Error> {
        Self::new(s)
    }
}

// Support for using regress with different regex backends.
// Currently there is only the classical backtracking, and PikeVM.
#[doc(hidden)]
pub mod backends {
    use super::Regex;
    use super::exec;
    use super::indexing;
    pub use crate::emit::emit;
    pub use crate::optimizer::optimize;
    pub use crate::parse::try_parse;

    /// An Executor using the classical backtracking algorithm.
    pub type BacktrackExecutor<'r, 't> =
        super::classicalbacktrack::BacktrackExecutor<'r, indexing::Utf8Input<'t>>;

    /// A Executor using the PikeVM executor.
    #[cfg(feature = "backend-pikevm")]
    pub type PikeVMExecutor<'r, 't> = super::pikevm::PikeVMExecutor<'r, indexing::Utf8Input<'t>>;

    /// An alias type to the default Executor.
    pub type DefaultExecutor<'r, 't> = BacktrackExecutor<'r, 't>;

    /// An alias type to the default executor's ASCII form.
    pub type DefaultAsciiExecutor<'r, 't> =
        <DefaultExecutor<'r, 't> as exec::Executor<'r, 't>>::AsAscii;

    /// Searches `text`, returning an iterator over non-overlapping matches.
    pub fn find<'r, 't, Executor: exec::Executor<'r, 't>>(
        re: &'r Regex,
        text: &'t str,
        start: usize,
    ) -> exec::Matches<Executor> {
        exec::Matches::new(Executor::new(&re.cr, text), start)
    }

    /// Searches `text`, returning an iterator over non-overlapping matches.
    /// This is a convenience method to avoid E0223.
    pub fn find_ascii<'r, 't, Executor: exec::Executor<'r, 't>>(
        re: &'r Regex,
        text: &'t str,
        start: usize,
    ) -> exec::Matches<Executor::AsAscii> {
        find::<Executor::AsAscii>(re, text, start)
    }
}

/// Escapes all special regex characters in a string to make it a literal match.
///
/// This function takes a string and returns a new string with all special
/// regex characters escaped with backslashes, so the resulting string can be
/// used as a literal pattern in a regular expression.
///
/// # Example
///
/// ```
/// use regress::escape;
///
/// let escaped = escape("Hello. How are you?");
/// assert_eq!(escaped, "Hello\\. How are you\\?");
///
/// let escaped = escape("$100 + tax (15%)");
/// assert_eq!(escaped, "\\$100 \\+ tax \\(15%\\)");
/// ```
pub fn escape(text: &str) -> String {
    let mut result = String::with_capacity(text.len());

    for c in text.chars() {
        match c {
            // Characters that have special meaning in regex and need escaping
            '\\' | '^' | '$' | '.' | '|' | '?' | '*' | '+' | '(' | ')' | '[' | ']' | '{' | '}' => {
                result.push('\\');
                result.push(c);
            }
            // All other characters are literal
            _ => result.push(c),
        }
    }

    result
}

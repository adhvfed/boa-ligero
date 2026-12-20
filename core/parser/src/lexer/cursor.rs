//! Boa's lexer cursor that manages the input byte stream.

use crate::source::{ReadChar, UTF8SliceInput};
use boa_ast::{LinearPosition, Position, PositionGroup, SourceText};
use std::io::{self, Error, ErrorKind};

/// Cursor over the source code.
#[derive(Debug)]
pub(super) struct Cursor<R> {
    iter: R,
    pos: Position,
    module: bool,
    strict: bool,
    peeked: [Option<u32>; 4],
    source_collector: SourceText,
    /// When reading a UTF-8 byte slice whose consumed prefix so far is pure
    /// ASCII, tracks the consumed byte count so we skip writing to
    /// `source_collector` on every character and materialize it once at the end.
    deferred_ascii_end: Option<usize>,
    linear_offset: usize,
    identifier_buffer: String,
    string_buffer: Vec<u16>,
}

impl<R> Cursor<R> {
    /// Gets the current position of the cursor in the source code.
    #[inline]
    pub(super) fn pos_group(&self) -> PositionGroup {
        PositionGroup::new(self.pos, self.linear_pos())
    }

    /// Gets the current position of the cursor in the source code.
    #[inline]
    pub(super) const fn pos(&self) -> Position {
        self.pos
    }

    /// Gets the current linear position of the cursor in the source code.
    #[inline]
    pub(super) fn linear_pos(&self) -> LinearPosition {
        let len = self
            .deferred_ascii_end
            .unwrap_or_else(|| self.source_collector.cur_linear_position().pos());
        LinearPosition::new(self.linear_offset + len)
    }

    /// Sets a base UTF-16 offset added to all reported linear positions.
    #[inline]
    pub(super) fn set_linear_offset(&mut self, offset: usize) {
        self.linear_offset = offset;
    }

    pub(super) fn take_source(&mut self) -> SourceText
    where
        R: ReadChar,
    {
        if let Some(end) = self.deferred_ascii_end.take()
            && let Some(full) = self.iter.full_bytes()
        {
            let mut source = SourceText::with_capacity(end);
            source.collect_ascii(&full[..end]);
            return source;
        }
        let replace_with = SourceText::with_capacity(0);
        std::mem::replace(&mut self.source_collector, replace_with)
    }

    /// Advances the position to the next column.
    fn next_column(&mut self) {
        let current_line = self.pos.line_number();
        let next_column = self.pos.column_number() + 1;
        self.pos = Position::new(current_line, next_column);
    }

    /// Advances the position to the next line.
    fn next_line(&mut self) {
        let next_line = self.pos.line_number() + 1;
        self.pos = Position::new(next_line, 1);
    }

    /// Returns if strict mode is currently active.
    pub(super) const fn strict(&self) -> bool {
        self.strict
    }

    /// Sets the current strict mode.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Returns if the module mode is currently active.
    pub(super) const fn module(&self) -> bool {
        self.module
    }

    /// Sets the current goal symbol to module.
    pub(super) fn set_module(&mut self, module: bool) {
        self.module = module;
        self.strict = module;
    }
}

impl<R: ReadChar> Cursor<R> {
    /// Creates a new Lexer cursor.
    pub(super) fn new(inner: R) -> Self {
        let has_full_bytes = inner.full_bytes().is_some();
        Self {
            pos: Position::new(1, 1),
            strict: false,
            module: false,
            peeked: [None; 4],
            source_collector: if has_full_bytes {
                SourceText::with_capacity(0)
            } else {
                match inner.utf16_len_hint() {
                    0 => SourceText::default(),
                    len => SourceText::with_capacity(len),
                }
            },
            deferred_ascii_end: has_full_bytes.then_some(0),
            linear_offset: 0,
            identifier_buffer: String::new(),
            string_buffer: Vec::new(),
            iter: inner,
        }
    }

    #[inline(never)]
    fn materialize_deferred_source(&mut self) {
        if let Some(end) = self.deferred_ascii_end.take()
            && let Some(full) = self.iter.full_bytes()
        {
            let mut collector = SourceText::with_capacity(full.len());
            collector.collect_ascii(&full[..end]);
            self.source_collector = collector;
        }
    }

    /// Returns the remaining raw input bytes if no characters are buffered in
    /// `peeked` and the reader is backed by a UTF-8 byte slice.
    #[inline]
    pub(super) fn peek_slice_bytes(&self) -> Option<&[u8]> {
        if self.peeked[0].is_some() {
            return None;
        }
        self.iter.remaining_bytes()
    }

    /// Advances the cursor by `len` ASCII bytes that contain no line
    /// terminators, updating position and source tracking in one step.
    ///
    /// Caller must ensure `self.peeked[0].is_none()` and that the next `len`
    /// bytes of `self.iter.remaining_bytes()` are ASCII without `\n` or `\r`.
    #[inline]
    pub(super) fn advance_ascii(&mut self, len: usize) {
        debug_assert!(self.peeked[0].is_none());
        if len == 0 {
            return;
        }
        if let Some(end) = &mut self.deferred_ascii_end {
            *end += len;
        } else if let Some(bytes) = self.iter.remaining_bytes() {
            self.source_collector.collect_ascii(&bytes[..len]);
        }
        #[allow(clippy::cast_possible_truncation)]
        let column = self.pos.column_number() + len as u32;
        self.pos = Position::new(self.pos.line_number(), column);
        self.iter.skip_bytes(len);
    }

    /// Takes the buffer that holds the name of the identifier being lexed.
    ///
    /// Reusing one buffer saves an allocation per identifier. Give it back
    /// with [`Self::return_identifier_buffer`].
    pub(super) fn take_identifier_buffer(&mut self) -> String {
        let mut buffer = std::mem::take(&mut self.identifier_buffer);
        buffer.clear();
        buffer
    }

    /// Gives back the buffer from [`Self::take_identifier_buffer`].
    pub(super) fn return_identifier_buffer(&mut self, buffer: String) {
        self.identifier_buffer = buffer;
    }

    /// Takes the buffer that holds the value of the string literal being
    /// lexed.
    ///
    /// Reusing one buffer saves an allocation per string literal. Give it
    /// back with [`Self::return_string_buffer`].
    pub(super) fn take_string_buffer(&mut self) -> Vec<u16> {
        let mut buffer = std::mem::take(&mut self.string_buffer);
        buffer.clear();
        buffer
    }

    /// Gives back the buffer from [`Self::take_string_buffer`].
    pub(super) fn return_string_buffer(&mut self, buffer: Vec<u16>) {
        self.string_buffer = buffer;
    }

    /// Consumes the longest run of ASCII characters that satisfy `pred`, and
    /// passes the run to `each`.
    ///
    /// This reads the input as bytes, which is much faster than one
    /// [`Self::next_char`] per character. It consumes nothing if the input is
    /// not a byte slice or a character is already peeked. `pred` must reject
    /// line terminators, because the run only moves the column.
    #[inline]
    pub(super) fn take_ascii_run<P, F>(&mut self, pred: P, each: F)
    where
        P: Fn(u8) -> bool,
        F: FnOnce(&[u8]),
    {
        if self.peeked[0].is_some() {
            return;
        }
        let Some(bytes) = self.iter.remaining_bytes() else {
            return;
        };
        let len = bytes
            .iter()
            .position(|&b| !(b.is_ascii() && pred(b)))
            .unwrap_or(bytes.len());
        if len == 0 {
            return;
        }
        let run = &bytes[..len];
        debug_assert!(
            !run.contains(&b'\n') && !run.contains(&b'\r'),
            "an ASCII run cannot contain a line terminator"
        );
        each(run);
        if let Some(end) = &mut self.deferred_ascii_end {
            *end += len;
        } else {
            self.source_collector.collect_ascii(run);
        }
        #[allow(clippy::cast_possible_truncation)]
        let column = self.pos.column_number() + len as u32;
        self.pos = Position::new(self.pos.line_number(), column);
        self.iter.skip_bytes(len);
    }

    /// Peeks the next n bytes, the maximum number of peeked bytes is 4 (n <= 4).
    pub(super) fn peek_n(&mut self, n: u8) -> Result<&[Option<u32>; 4], Error> {
        let peeked = self.peeked.iter().filter(|c| c.is_some()).count();
        let needs_peek = n as usize - peeked;

        for i in 0..needs_peek {
            let next = self.iter.next_char()?;
            self.peeked[i + peeked] = next;
        }

        Ok(&self.peeked)
    }

    /// Peeks the next UTF-8 character in u32 code point.
    #[inline]
    pub(super) fn peek_char(&mut self) -> Result<Option<u32>, Error> {
        if let Some(c) = self.peeked[0] {
            return Ok(Some(c));
        }

        // Fast path for ASCII byte slices: peek without mutating `self.peeked`,
        // keeping slice-based run scanners enabled for the following token.
        if let Some(bytes) = self.iter.remaining_bytes() {
            return match bytes.first() {
                Some(&b) if b < 0x80 => Ok(Some(u32::from(b))),
                None => Ok(None),
                Some(_) => {
                    let next = self.iter.next_char()?;
                    self.peeked[0] = next;
                    Ok(next)
                }
            };
        }

        let next = self.iter.next_char()?;
        self.peeked[0] = next;
        Ok(next)
    }

    pub(super) fn next_if(&mut self, c: u32) -> io::Result<bool> {
        if self.peek_char()? == Some(c) {
            self.next_char()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Applies the predicate to the next character and returns the result.
    /// Returns false if the next character is not a valid ascii or there is no next character.
    /// Otherwise returns the result from the predicate on the ascii in char
    ///
    /// The buffer is not incremented.
    pub(super) fn next_is_ascii_pred<F>(&mut self, pred: &F) -> io::Result<bool>
    where
        F: Fn(char) -> bool,
    {
        Ok(match self.peek_char()? {
            Some(byte) if (0..=0x7F).contains(&byte) =>
            {
                #[allow(clippy::cast_possible_truncation)]
                pred(char::from(byte as u8))
            }
            Some(_) | None => false,
        })
    }

    /// Fills the buffer with all bytes until the stop byte is found.
    /// Returns error when reaching the end of the buffer.
    ///
    /// Note that all bytes up until the stop byte are added to the buffer, including the byte right before.
    pub(super) fn take_until(&mut self, stop: u32, buf: &mut Vec<u32>) -> io::Result<()> {
        loop {
            if self.next_if(stop)? {
                return Ok(());
            } else if let Some(c) = self.next_char()? {
                buf.push(c);
            } else {
                return Err(Error::new(
                    ErrorKind::UnexpectedEof,
                    format!("Unexpected end of file when looking for character {stop}"),
                ));
            }
        }
    }

    /// Fills a mutable slice up to the ends while characters are alphabetic. Returns
    /// the number of characters read, or `N+1` if the buffer was filled but there were
    /// still characters after.
    pub(super) fn take_array_alphabetic<const N: usize>(
        &mut self,
        arr: &mut [u32; N],
    ) -> io::Result<usize> {
        for (i, out) in arr.iter_mut().enumerate() {
            match self.peek_char()? {
                // A..Z | a..z
                Some(0x41..=0x5A | 0x61..=0x7A) => {
                    *out = self.next_char()?.expect("Already checked.");
                }
                _ => return Ok(i),
            }
        }
        // Check the next character and return N+1 if it's alphabetic.
        match self.peek_char() {
            // A..Z | a..z
            Ok(Some(0x41..=0x5A | 0x61..=0x7A)) => Ok(N + 1),
            _ => Ok(N),
        }
    }

    /// Retrieves the next UTF-8 character.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn next_char(&mut self) -> Result<Option<u32>, Error> {
        // Most characters are ASCII and not a line terminator, so they only
        // move the column. A character that is peeked alone is taken out of
        // `peeked` without shifting the rest.
        let ascii = match self.peeked {
            [Some(c), None, ..] if c < 0x80 => Some(c),
            [None, ..] => self
                .iter
                .remaining_bytes()
                .and_then(<[u8]>::first)
                .filter(|b| b.is_ascii())
                .map(|&b| u32::from(b)),
            _ => None,
        };
        if let Some(c) = ascii
            && c != 0x0A
            && c != 0x0D
        {
            if self.peeked[0].is_some() {
                self.peeked[0] = None;
            } else {
                self.iter.skip_bytes(1);
            }
            if let Some(end) = &mut self.deferred_ascii_end {
                *end += 1;
            } else {
                self.source_collector.collect_code_point(c);
            }
            self.next_column();
            return Ok(Some(c));
        }
        self.next_char_slow()
    }

    /// The part of [`Self::next_char`] that decodes and handles line
    /// terminators.
    #[inline(never)]
    fn next_char_slow(&mut self) -> Result<Option<u32>, Error> {
        let ch = if let Some(c) = self.peeked[0] {
            self.peeked[0] = None;
            self.peeked.rotate_left(1);
            Some(c)
        } else {
            self.iter.next_char()?
        };

        if let Some(ch) = ch {
            if ch < 0x80
                && let Some(end) = &mut self.deferred_ascii_end
            {
                *end += 1;
            } else {
                self.materialize_deferred_source();
                self.source_collector.collect_code_point(ch);
            }
        }

        match ch {
            Some(0xD) => {
                // Try to take a newline if it's next, for windows "\r\n" newlines
                // Otherwise, treat as a Mac OS9 bare '\r' newline
                if self.peek_char()? == Some(0xA) {
                    if self.peeked[0].is_some() {
                        self.peeked[0] = None;
                        self.peeked.rotate_left(1);
                    } else {
                        self.iter.skip_bytes(1);
                    }
                    if let Some(end) = &mut self.deferred_ascii_end {
                        *end += 1;
                    } else {
                        self.source_collector.collect_code_point(0xA);
                    }
                }
                self.next_line();
            }
            // '\n' | '\u{2028}' | '\u{2029}'
            Some(0xA | 0x2028 | 0x2029) => self.next_line(),
            Some(_) => self.next_column(),
            _ => {}
        }

        Ok(ch)
    }
}

impl<'a> From<&'a [u8]> for Cursor<UTF8SliceInput<'a>> {
    fn from(input: &'a [u8]) -> Self {
        Self::new(UTF8SliceInput::new(input))
    }
}

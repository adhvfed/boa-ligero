use crate::{
    Error,
    lexer::{InputElement, Lexer, Token, TokenKind},
    parser::ParseResult,
    source::{ReadChar, UTF8SliceInput},
};
use boa_ast::{LinearPosition, Position, PositionGroup, Spanned};
use boa_interner::Interner;

#[cfg(test)]
mod tests;

/// The maximum number of tokens which can be peeked ahead.
const MAX_PEEK_SKIP: usize = 3;

/// The fixed size of the buffer used for storing values that are peeked ahead.
///
/// The size must hold the worst case scenario, where we want to peek `MAX_PEEK_SKIP` tokens
/// skipping line terminators, and the stream ends just after:
/// ```text
/// [\n, B, \n, C, \n, D, \n, E, \n, F, None]
///   0  0   1  1   2  2   3  3   4  4  5
/// ```
/// It is rounded up to a power of two, so that moving an index around the
/// buffer is a mask instead of a division.
const PEEK_BUF_SIZE: usize = ((MAX_PEEK_SKIP + 1) * 2 + 1).next_power_of_two();

#[derive(Debug)]
pub(super) struct BufferedLexer<R> {
    lexer: Lexer<R>,
    peeked: [Option<Token>; PEEK_BUF_SIZE],
    read_index: usize,
    write_index: usize,
    last_linear_pos: LinearPosition,
}

impl<R> From<Lexer<R>> for BufferedLexer<R>
where
    R: ReadChar,
{
    fn from(lexer: Lexer<R>) -> Self {
        Self {
            lexer,
            peeked: [const { None }; PEEK_BUF_SIZE],
            read_index: 0,
            write_index: 0,
            last_linear_pos: LinearPosition::default(),
        }
    }
}

impl<R> From<R> for BufferedLexer<R>
where
    R: ReadChar,
{
    fn from(reader: R) -> Self {
        Lexer::new(reader).into()
    }
}

impl<'a> From<&'a [u8]> for BufferedLexer<UTF8SliceInput<'a>> {
    fn from(reader: &'a [u8]) -> Self {
        Lexer::from(reader).into()
    }
}

impl<R> BufferedLexer<R>
where
    R: ReadChar,
{
    /// Sets the goal symbol for the lexer.
    pub(super) fn set_goal(&mut self, elm: InputElement) {
        self.lexer.set_goal(elm);
    }

    /// Lexes the next tokens as a regex assuming that the starting '/' has already been consumed.
    /// If `init_with_eq` is `true`, then assuming that the starting '/=' has already been consumed.
    pub(super) fn lex_regex(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
        init_with_eq: bool,
    ) -> ParseResult<Token> {
        self.set_goal(InputElement::RegExp);
        self.lexer
            .lex_slash_token(start, interner, init_with_eq)
            .map_err(Into::into)
    }

    /// Lexes the next tokens as template middle or template tail assuming that the starting
    /// '}' has already been consumed.
    pub(super) fn lex_template(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
    ) -> ParseResult<Token> {
        self.lexer
            .lex_template(start, interner)
            .map_err(Error::from)
    }

    pub(super) const fn strict(&self) -> bool {
        self.lexer.strict()
    }

    pub(super) fn set_strict(&mut self, strict: bool) {
        self.lexer.set_strict(strict);
    }

    /// Validates any tokens already buffered in the lookahead window against
    /// strict-mode lexical restrictions (legacy octal/leading-zero numbers and
    /// legacy octal / non-octal decimal string escapes).
    pub(super) fn check_strict_buffered_tokens(&self) -> ParseResult<()> {
        let mut idx = self.read_index;
        while idx != self.write_index {
            if let Some(token) = &self.peeked[idx] {
                if token.is_legacy_octal() {
                    return Err(Error::general(
                        "implicit octal literals are not allowed in strict mode",
                        token.span().start(),
                    ));
                }
                if let TokenKind::StringLiteral((_, escape)) = token.kind() {
                    if escape.contains(crate::lexer::token::EscapeSequence::LEGACY_OCTAL) {
                        return Err(Error::general(
                            "legacy octal escape sequences are not allowed in strict mode",
                            token.span().start(),
                        ));
                    }
                    if escape.contains(crate::lexer::token::EscapeSequence::NON_OCTAL_DECIMAL) {
                        return Err(Error::general(
                            "decimal escape sequences are not allowed in strict mode",
                            token.span().start(),
                        ));
                    }
                }
            }
            idx = (idx + 1) % PEEK_BUF_SIZE;
        }
        Ok(())
    }

    pub(super) const fn module(&self) -> bool {
        self.lexer.module()
    }

    pub(super) const fn saw_private_identifier(&self) -> bool {
        self.lexer.saw_private_identifier()
    }

    pub(super) fn saw_super(&self) -> bool {
        self.lexer.saw_super()
    }

    pub(super) fn saw_super_between(&self, start: Position, end: Position) -> bool {
        self.lexer.saw_super_between(start, end)
    }

    pub(super) fn set_module(&mut self, module: bool) {
        self.lexer.set_module(module);
    }

    /// Fills the peeking buffer with the next token.
    ///
    /// It will not fill two line terminators one after the other.
    fn fill(&mut self, interner: &mut Interner) -> ParseResult<()> {
        debug_assert!(
            self.write_index < PEEK_BUF_SIZE,
            "write index went out of bounds"
        );

        let at_start = self.lexer.get_goal() == InputElement::HashbangOrRegExp;
        if at_start {
            self.lexer.skip_hashbang(interner)?;
        }

        let previous_index = (self.write_index + PEEK_BUF_SIZE - 1) % PEEK_BUF_SIZE;

        let after_line_terminator = at_start
            || self.peeked[previous_index]
                .as_ref()
                .is_some_and(|token| token.kind() == &TokenKind::LineTerminator);
        let slot = &mut self.peeked[self.write_index];
        if after_line_terminator {
            // We don't want to have multiple contiguous line terminators in the buffer, since
            // they have no meaning.
            loop {
                self.lexer.skip_html_close(interner)?;
                self.lexer.next_no_skip_into(slot, interner)?;
                match slot.as_ref().map(Token::kind) {
                    Some(TokenKind::LineTerminator) => { /* skip */ }
                    Some(TokenKind::Comment) => self.lexer.skip_html_close(interner)?,
                    _ => break,
                }
            }
        } else {
            self.lexer.next_into(slot, interner)?;
        }

        self.write_index = (self.write_index + 1) % PEEK_BUF_SIZE;
        debug_assert_ne!(
            self.read_index, self.write_index,
            "we reached the read index with the write index"
        );
        debug_assert!(
            self.read_index < PEEK_BUF_SIZE,
            "read index went out of bounds"
        );

        Ok(())
    }

    /// Moves the cursor to the next token and returns the token.
    ///
    /// If `skip_line_terminators` is true then line terminators will be discarded.
    ///
    /// This follows iterator semantics in that a `peek(0, false)` followed by a `next(false)` will
    /// return the same value. Note that because a `peek(n, false)` may return a line terminator a
    /// subsequent `next(true)` may not return the same value.
    #[inline]
    pub(super) fn next(
        &mut self,
        skip_line_terminators: bool,
        interner: &mut Interner,
    ) -> ParseResult<Option<Token>> {
        // The parser mostly consumes a token it has already peeked at. Take it
        // without a call.
        if self.read_index != self.write_index
            && let Some(token) = &self.peeked[self.read_index]
            && !(skip_line_terminators && token.kind() == &TokenKind::LineTerminator)
        {
            self.last_linear_pos = token.linear_span().end();
            let token = self.peeked[self.read_index].take();
            self.read_index = (self.read_index + 1) % PEEK_BUF_SIZE;
            return Ok(token);
        }
        self.next_slow(skip_line_terminators, interner)
    }

    /// The part of [`Self::next`] that may need to lex more tokens.
    #[inline(never)]
    fn next_slow(
        &mut self,
        skip_line_terminators: bool,
        interner: &mut Interner,
    ) -> ParseResult<Option<Token>> {
        if self.read_index == self.write_index {
            self.fill(interner)?;
        }

        if let Some(ref token) = self.peeked[self.read_index] {
            if skip_line_terminators && token.kind() == &TokenKind::LineTerminator {
                // We only store 1 contiguous line terminator, so if the one at `self.read_index`
                // was a line terminator, we know that the next won't be one.
                self.read_index = (self.read_index + 1) % PEEK_BUF_SIZE;
                if self.read_index == self.write_index {
                    self.fill(interner)?;
                }
            }
            let tok = self.peeked[self.read_index].take();
            self.read_index = (self.read_index + 1) % PEEK_BUF_SIZE;

            if let Some(tok) = &tok {
                self.last_linear_pos = tok.linear_span().end();
            }

            Ok(tok)
        } else {
            // We do not update the read index, since we should always return `None` from now on.
            Ok(None)
        }
    }

    /// Peeks the `n`th token after the next token.
    ///
    /// **Note:** `n` must be in the range `[0, 3]`.
    /// i.e. if there are tokens `A`, `B`, `C`, `D`, `E` and `peek(0, false)` returns `A` then:
    ///  - `peek(1, false) == peek(1, true) == B`.
    ///  - `peek(2, false)` will return `C`.
    ///    where `A`, `B`, `C`, `D` and `E` are tokens but not line terminators.
    ///
    /// If `skip_line_terminators` is `true` then line terminators will be discarded.
    /// i.e. If there are tokens `A`, `\n`, `B` and `peek(0, false)` is `A` then the following
    /// will hold:
    ///  - `peek(0, true) == A`
    ///  - `peek(0, false) == A`
    ///  - `peek(1, true) == B`
    ///  - `peek(1, false) == \n`
    ///  - `peek(2, true) == None` (End of stream)
    ///  - `peek(2, false) == B`
    #[inline]
    pub(super) fn peek(
        &mut self,
        skip_n: usize,
        skip_line_terminators: bool,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        // The parser mostly asks for the current token after it is already
        // lexed. Answer that without a call.
        if skip_n == 0 && self.read_index != self.write_index {
            let is_line_terminator = self.peeked[self.read_index]
                .as_ref()
                .is_some_and(|token| token.kind() == &TokenKind::LineTerminator);
            if !(skip_line_terminators && is_line_terminator) {
                return Ok(self.peeked[self.read_index].as_ref());
            }
        }
        self.peek_slow(skip_n, skip_line_terminators, interner)
    }

    /// The part of [`Self::peek`] that may need to lex more tokens.
    #[inline(never)]
    fn peek_slow(
        &mut self,
        skip_n: usize,
        skip_line_terminators: bool,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        assert!(
            skip_n <= MAX_PEEK_SKIP,
            "you cannot skip more than {MAX_PEEK_SKIP} elements",
        );

        // Nearly three quarters of parser lookahead sites ask only for the
        // current token. Keep that path out of the general skip loop.
        if skip_n == 0 {
            if self.read_index == self.write_index {
                self.fill(interner)?;
            }

            let should_skip_line_terminator = skip_line_terminators
                && self.peeked[self.read_index]
                    .as_ref()
                    .is_some_and(|token| token.kind() == &TokenKind::LineTerminator);
            if !should_skip_line_terminator {
                return Ok(self.peeked[self.read_index].as_ref());
            }

            // `fill` coalesces contiguous line terminators, so the following
            // buffered token is either a real token or end-of-input.
            let next_index = (self.read_index + 1) % PEEK_BUF_SIZE;
            if next_index == self.write_index {
                self.fill(interner)?;
            }
            return Ok(self.peeked[next_index].as_ref());
        }

        let mut read_index = self.read_index;
        let mut count = 0;
        let res_token = loop {
            if read_index == self.write_index {
                self.fill(interner)?;
            }

            if let Some(ref token) = self.peeked[read_index] {
                if skip_line_terminators && token.kind() == &TokenKind::LineTerminator {
                    read_index = (read_index + 1) % PEEK_BUF_SIZE;
                    // We only store 1 contiguous line terminator, so if the one at `self.read_index`
                    // was a line terminator, we know that the next won't be one.
                    if read_index == self.write_index {
                        self.fill(interner)?;
                    }
                }
                if count == skip_n {
                    break self.peeked[read_index].as_ref();
                }
            } else {
                break None;
            }
            read_index = (read_index + 1) % PEEK_BUF_SIZE;
            count += 1;
        };

        Ok(res_token)
    }

    /// Peeks the token that follows the next token that is not a line
    /// terminator, without skipping a line terminator between the two.
    ///
    /// This is `peek(1, false)`, or `peek(2, false)` if the next token is a
    /// line terminator.
    pub(super) fn peek_following_no_skip(
        &mut self,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        let mut index = self.read_index;
        if index == self.write_index {
            self.fill(interner)?;
        }
        if self.peeked[index]
            .as_ref()
            .is_some_and(|token| matches!(token.kind(), TokenKind::LineTerminator))
        {
            // `fill` coalesces contiguous line terminators, so the following
            // buffered token is either a real token or end-of-input.
            index = (index + 1) % PEEK_BUF_SIZE;
            if index == self.write_index {
                self.fill(interner)?;
            }
        }
        if self.peeked[index].is_none() {
            return Ok(None);
        }
        index = (index + 1) % PEEK_BUF_SIZE;
        if index == self.write_index {
            self.fill(interner)?;
        }
        Ok(self.peeked[index].as_ref())
    }

    /// Gets current linear position in the source code.
    #[inline]
    pub(super) fn linear_pos(&self) -> LinearPosition {
        self.last_linear_pos
    }

    pub(super) fn set_linear_offset(&mut self, offset: usize) {
        self.lexer.set_linear_offset(offset);
        self.last_linear_pos = LinearPosition::new(offset);
    }

    pub(super) fn take_source(&mut self) -> boa_ast::SourceText {
        self.lexer.take_source()
    }
}

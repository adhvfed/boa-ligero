//! Cursor implementation for the parser.
mod buffered_lexer;

use crate::{
    Error,
    lexer::{InputElement, Lexer, Token, TokenKind},
    parser::{
        OrAbrupt, ParseResult,
        nesting::{HEAVY_COST, LIGHT_COST, Nesting},
    },
    source::ReadChar,
};
use boa_ast::{LinearPosition, Position, PositionGroup, Punctuator, Spanned};
use boa_interner::Interner;
use buffered_lexer::BufferedLexer;

/// The result of a peek for a semicolon.
#[derive(Debug)]
pub(super) enum SemicolonResult<'s> {
    Found(Option<&'s Token>),
    NotFound(&'s Token),
}

/// Token cursor.
///
/// This internal structure gives basic testable operations to the parser.
#[derive(Debug)]
pub(super) struct Cursor<R> {
    buffered_lexer: BufferedLexer<R>,

    /// Tracks if the cursor is in a arrow function declaration.
    arrow: bool,

    /// Indicate if the cursor is used in `JSON.parse`.
    json_parse: bool,

    /// A unique identifier for each parser instance.
    /// This is used to generate unique identifiers tagged template literals.
    identifier: u32,

    /// Tracks the number of tagged templates that are currently being parsed.
    tagged_templates_count: u32,

    /// Tracks if the parser has built a `CoverInitializedName` such as `{ a = 1 }`.
    saw_cover_initialized_name: bool,

    /// The arguments of the argument lists being parsed, the innermost list
    /// last. Each list moves its arguments into a slice of the exact length
    /// when it ends.
    arguments: Vec<boa_ast::Expression>,

    /// The items of the statement lists being parsed, the innermost list
    /// last. Each list moves its items into a slice of the exact length when
    /// it ends.
    statement_list_items: Vec<boa_ast::StatementListItem>,

    /// How deeply the source being parsed is nested.
    nesting: Nesting,
}

impl<R> Cursor<R>
where
    R: ReadChar,
{
    /// Creates a new cursor with the given reader.
    pub(super) fn new(reader: R) -> Self {
        Self {
            buffered_lexer: Lexer::new(reader).into(),
            arrow: false,
            json_parse: false,
            identifier: 0,
            tagged_templates_count: 0,
            saw_cover_initialized_name: false,
            arguments: Vec::new(),
            statement_list_items: Vec::new(),
            nesting: Nesting::default(),
        }
    }

    /// Runs `parse` one nesting level deeper, on a native stack that has room
    /// for it. Fails if the source is nested too deeply.
    ///
    /// Use it for each grammar rule that can end up calling itself. The level
    /// counts as half if [`Self::mark_next_light`] was called before.
    #[inline]
    pub(super) fn nested<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        let cost = if self.nesting.take_light() {
            LIGHT_COST
        } else {
            HEAVY_COST
        };
        self.nested_with_cost(cost, parse)
    }

    /// Makes the next level of nesting count as half. Call it before parsing the
    /// next part of a chain that the grammar makes with recursive calls.
    #[inline]
    pub(super) const fn mark_next_light(&mut self) {
        self.nesting.mark_light();
    }

    /// Like [`Self::nested`], for a level that counts as half.
    #[inline]
    pub(super) fn nested_light<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        self.nested_with_cost(LIGHT_COST, parse)
    }

    #[inline]
    fn nested_with_cost<T>(
        &mut self,
        cost: u32,
        parse: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        if !self.nesting.enter(cost) {
            return Err(Error::nesting_too_deep());
        }
        let taken = self.nesting.take();
        let result = boa_ast::stack::maybe_grow_deep(|| parse(self));
        self.nesting.leave(cost);
        if result.is_ok() && !self.nesting.finish_node(taken) {
            return Err(Error::nesting_too_deep());
        }
        result
    }

    /// Fails if a chain of `length` nodes, like `1+1+1`, `a.b.c` or `f()()()`,
    /// is too tall. A loop that builds such a chain calls this each time it
    /// adds a node, and [`Self::add_chain`] when it ends.
    #[inline]
    pub(super) fn check_chain(&self, length: u32) -> ParseResult<()> {
        if self.nesting.fits_chain(length) {
            Ok(())
        } else {
            Err(Error::nesting_too_deep())
        }
    }

    /// Puts the chain that a loop built on top of the operands that it parsed.
    #[inline]
    pub(super) const fn add_chain(&mut self, length: u32) {
        self.nesting.add_chain(length);
    }

    /// Sets the operands that a loop parsed so far aside while it parses the
    /// next one that is not a [nested](Self::nested) rule. Hand the result to
    /// [`Self::fold_operand`] afterwards.
    #[inline]
    pub(super) const fn take_operands(&mut self) -> u32 {
        self.nesting.take()
    }

    /// Adds the operands that [`Self::take_operands`] set aside back.
    #[inline]
    pub(super) const fn fold_operand(&mut self, taken: u32) {
        self.nesting.fold(taken);
    }

    /// Sets the goal symbol of the cursor to `Module`.
    pub(super) fn set_module(&mut self) {
        self.buffered_lexer.set_module(true);
    }

    /// Returns `true` if the cursor is currently parsing a `Module`.
    pub(super) const fn module(&self) -> bool {
        self.buffered_lexer.module()
    }

    pub(super) fn set_goal(&mut self, elm: InputElement) {
        self.buffered_lexer.set_goal(elm);
    }

    /// Lexes the next tokens as a regex assuming that the starting '/' has already been consumed.
    /// If `init_with_eq` is `true`, then assuming that the starting '/=' has already been consumed.
    pub(super) fn lex_regex(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
        init_with_eq: bool,
    ) -> ParseResult<Token> {
        self.buffered_lexer.lex_regex(start, interner, init_with_eq)
    }

    pub(super) fn lex_template(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
    ) -> ParseResult<Token> {
        self.buffered_lexer.lex_template(start, interner)
    }

    /// Advances the cursor and returns the next token.
    pub(super) fn next(&mut self, interner: &mut Interner) -> ParseResult<Option<Token>> {
        self.buffered_lexer.next(true, interner)
    }

    /// Advances the cursor without returning the next token.
    ///
    /// # Panics
    ///
    /// This function will panic if there is no further token in the cursor.
    #[track_caller]
    pub(super) fn advance(&mut self, interner: &mut Interner) {
        self.next(interner)
            .expect("tried to advance cursor, but the buffer was empty");
    }

    /// Peeks a future token, without consuming it or advancing the cursor.
    /// This peeking **skips** line terminators.
    ///
    /// You can skip some tokens with the `skip_n` option.
    pub(super) fn peek(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        self.buffered_lexer.peek(skip_n, true, interner)
    }

    /// Peeks a future token, without consuming it or advancing the cursor.
    /// This peeking **does not skips** line terminators.
    ///
    /// You can skip some tokens with the `skip_n` option.
    pub(super) fn peek_no_skip_line_term(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        self.buffered_lexer.peek(skip_n, false, interner)
    }

    /// Peeks the token that follows the next token, without skipping a line
    /// terminator between the two.
    pub(super) fn peek_following_no_skip_line_term(
        &mut self,
        interner: &mut Interner,
    ) -> ParseResult<Option<&Token>> {
        self.buffered_lexer.peek_following_no_skip(interner)
    }

    /// Returns `true` if the source read so far had a private name such as `#x`.
    pub(super) const fn saw_private_identifier(&self) -> bool {
        self.buffered_lexer.saw_private_identifier()
    }

    /// Returns `true` if the source read so far had the `super` keyword.
    pub(super) fn saw_super(&self) -> bool {
        self.buffered_lexer.saw_super()
    }

    /// Returns `true` if the source read so far had a `super` keyword that
    /// starts between `start` and `end`, both included.
    pub(super) fn saw_super_between(&self, start: Position, end: Position) -> bool {
        self.buffered_lexer.saw_super_between(start, end)
    }

    /// Returns `true` if the parser has built a `CoverInitializedName` such as
    /// `{ a = 1 }` in the source read so far.
    pub(super) const fn saw_cover_initialized_name(&self) -> bool {
        self.saw_cover_initialized_name
    }

    /// Records that the parser has built a `CoverInitializedName`.
    pub(super) fn set_saw_cover_initialized_name(&mut self) {
        self.saw_cover_initialized_name = true;
    }

    /// Returns the arguments of the argument lists being parsed.
    pub(super) fn arguments(&mut self) -> &mut Vec<boa_ast::Expression> {
        &mut self.arguments
    }

    /// Returns the items of the statement lists being parsed.
    pub(super) fn statement_list_items(&mut self) -> &mut Vec<boa_ast::StatementListItem> {
        &mut self.statement_list_items
    }

    /// Gets the current strict mode for the cursor.
    pub(super) const fn strict(&self) -> bool {
        self.buffered_lexer.strict()
    }

    /// Sets the strict mode to strict or non-strict.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.buffered_lexer.set_strict(strict);
    }

    /// Validates buffered lookahead tokens against strict-mode lexical restrictions.
    pub(super) fn check_strict_buffered_tokens(&self) -> ParseResult<()> {
        self.buffered_lexer.check_strict_buffered_tokens()
    }

    /// Returns if the cursor is currently in an arrow function declaration.
    pub(super) const fn arrow(&self) -> bool {
        self.arrow
    }

    /// Set if the cursor is currently in a arrow function declaration.
    pub(super) fn set_arrow(&mut self, arrow: bool) {
        self.arrow = arrow;
    }

    /// Returns if the cursor is currently used in `JSON.parse`.
    pub(super) const fn json_parse(&self) -> bool {
        self.json_parse
    }

    /// Set if the cursor is currently used in `JSON.parse`.
    pub(super) fn set_json_parse(&mut self, json_parse: bool) {
        self.json_parse = json_parse;
    }

    /// Set the identifier of the cursor.
    #[inline]
    pub(super) fn set_identifier(&mut self, identifier: u32) {
        self.identifier = identifier;
    }

    /// Sets a base UTF-16 offset added to all reported linear positions.
    #[inline]
    pub(super) fn set_linear_offset(&mut self, offset: usize) {
        self.buffered_lexer.set_linear_offset(offset);
    }

    /// Get the identifier for a tagged template.
    #[inline]
    pub(super) fn tagged_template_identifier(&mut self) -> u64 {
        self.tagged_templates_count += 1;

        let identifier = u64::from(self.identifier);
        let count = u64::from(self.tagged_templates_count);

        (count << 32) | identifier
    }

    /// Returns an error if the next token is not of kind `kind`.
    pub(super) fn expect<K>(
        &mut self,
        kind: K,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<Token>
    where
        K: Into<TokenKind>,
    {
        let next_token = self.next(interner).or_abrupt()?;
        let kind = kind.into();

        if next_token.kind() == &kind {
            Ok(next_token)
        } else {
            Err(Error::expected(
                [kind.to_string(interner)],
                next_token.to_string(interner),
                next_token.span(),
                context,
            ))
        }
    }

    /// It will peek for the next token, to see if it's a semicolon.
    ///
    /// It will automatically insert a semicolon if needed, as specified in the [spec][spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-automatic-semicolon-insertion
    pub(super) fn peek_semicolon(
        &mut self,
        interner: &mut Interner,
    ) -> ParseResult<SemicolonResult<'_>> {
        self.peek_no_skip_line_term(0, interner)?
            .map_or(Ok(SemicolonResult::Found(None)), |tk| match tk.kind() {
                TokenKind::Punctuator(Punctuator::Semicolon | Punctuator::CloseBlock)
                | TokenKind::LineTerminator => Ok(SemicolonResult::Found(Some(tk))),
                _ => Ok(SemicolonResult::NotFound(tk)),
            })
    }

    /// Consumes the next token if it is a semicolon, or returns a `Error` if it's not.
    ///
    /// It will automatically insert a semicolon if needed, as specified in the [spec][spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-automatic-semicolon-insertion
    pub(super) fn expect_semicolon(
        &mut self,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<()> {
        match self.peek_semicolon(interner)? {
            SemicolonResult::Found(Some(tk)) => match *tk.kind() {
                TokenKind::Punctuator(Punctuator::Semicolon) | TokenKind::LineTerminator => {
                    let _next = self.buffered_lexer.next(false, interner)?;
                    Ok(())
                }
                _ => Ok(()),
            },
            SemicolonResult::Found(None) => Ok(()),
            SemicolonResult::NotFound(tk) => Err(Error::expected(
                [";".to_owned()],
                tk.to_string(interner),
                tk.span(),
                context,
            )),
        }
    }

    /// It will make sure that the peeked token (skipping n tokens) is not a line terminator.
    ///
    /// It expects that the token stream does not end here.
    ///
    /// This is just syntactic sugar for a `.peek(skip_n)` call followed by a check that the result
    /// is not a line terminator or `None`.
    pub(super) fn peek_expect_no_lineterminator(
        &mut self,
        skip_n: usize,
        context: &'static str,
        interner: &mut Interner,
    ) -> ParseResult<&Token> {
        let tok = self.peek_no_skip_line_term(skip_n, interner).or_abrupt()?;

        if tok.kind() == &TokenKind::LineTerminator {
            Err(Error::unexpected(
                tok.to_string(interner),
                tok.span(),
                context,
            ))
        } else {
            Ok(tok)
        }
    }

    /// Check if the peeked token is a line terminator.
    pub(super) fn peek_is_line_terminator(
        &mut self,
        skip_n: usize,
        interner: &mut Interner,
    ) -> ParseResult<Option<bool>> {
        self.peek_no_skip_line_term(skip_n, interner)?
            .map_or(Ok(None), |t| {
                Ok(Some(t.kind() == &TokenKind::LineTerminator))
            })
    }

    /// Advance the cursor to the next token and retrieve it, only if it's of `kind` type.
    ///
    /// When the next token is a `kind` token, get the token, otherwise return `None`.
    ///
    /// No next token also returns None.
    pub(super) fn next_if<K>(
        &mut self,
        kind: K,
        interner: &mut Interner,
    ) -> ParseResult<Option<Token>>
    where
        K: Into<TokenKind>,
    {
        if let Some(token) = self.peek(0, interner)?
            && token.kind() == &kind.into()
        {
            self.next(interner)
        } else {
            Ok(None)
        }
    }

    /// Gets current linear position in the source code.
    #[inline]
    pub(super) fn linear_pos(&self) -> LinearPosition {
        self.buffered_lexer.linear_pos()
    }

    pub(super) fn take_source(&mut self) -> boa_ast::SourceText {
        self.buffered_lexer.take_source()
    }
}

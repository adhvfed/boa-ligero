//! Cursor implementation for the parser.
mod buffered_lexer;

use crate::parser::lazy::LazyState;
use crate::{
    Error,
    lexer::{InputElement, Lexer, Token, TokenKind},
    parser::{OrAbrupt, ParseResult},
    source::ReadChar,
};
use boa_ast::{LinearPosition, PositionGroup, Punctuator, Spanned};
use boa_interner::Interner;
use buffered_lexer::BufferedLexer;
use std::rc::Rc;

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

    /// The value of `tagged_templates_count` up to which identifiers are
    /// numbered. A parser of a skipped function body numbers its tagged
    /// templates in the range the parser of the whole text kept for them.
    tagged_templates_limit: u32,

    /// Skips the bodies of nested functions, see [`crate::parser::lazy`].
    lazy: Option<Rc<LazyState>>,

    /// The number of statement lists being parsed, one inside the other.
    statement_lists: u32,

    /// The value of `statement_lists` in the statement list of a script.
    script_statement_list: Option<u32>,

    /// The start of the token right after a `(` or a unary operator. A
    /// function expression that starts there is usually called at once, as
    /// in `(function () {})()` and `!function () {}()`.
    called_at_once: Option<LinearPosition>,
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
            tagged_templates_limit: u32::MAX,
            lazy: None,
            statement_lists: 0,
            script_statement_list: None,
            called_at_once: None,
        }
    }

    /// Starts the input at `start` of a larger source text, so that positions
    /// and spans are the ones of the larger text.
    ///
    /// Must be called before anything is read.
    pub(super) fn set_start(&mut self, start: PositionGroup) {
        self.buffered_lexer.set_start(start);
    }

    /// Keeps the identifiers of the next `count` tagged templates for a
    /// skipped function body, and returns the number of the first one.
    pub(super) fn reserve_tagged_templates(&mut self, count: u32) -> u32 {
        let base = self.tagged_templates_count;
        self.tagged_templates_count = base.saturating_add(count);
        base
    }

    /// Numbers the tagged templates from `base`, up to `limit`.
    pub(super) fn set_tagged_templates(&mut self, base: u32, limit: u32) {
        self.tagged_templates_count = base;
        self.tagged_templates_limit = limit;
    }

    /// Returns the number of tagged templates so far.
    pub(super) const fn tagged_templates_count(&self) -> u32 {
        self.tagged_templates_count
    }

    /// Returns the number up to which tagged templates are numbered.
    pub(super) const fn tagged_templates_limit(&self) -> u32 {
        self.tagged_templates_limit
    }

    /// Returns the source text read so far between two linear positions.
    pub(super) fn source_between(&self, start: LinearPosition, end: LinearPosition) -> &[u16] {
        self.buffered_lexer.source_between(start, end)
    }

    /// Returns `true` if no token after the next `{` was lexed yet.
    pub(super) fn nothing_buffered_after_open_block(&self) -> bool {
        self.buffered_lexer.nothing_buffered_after_open_block()
    }

    /// Returns the state of lazy parsing, if this parser skips function bodies.
    pub(super) fn lazy(&self) -> Option<&Rc<LazyState>> {
        self.lazy.as_ref()
    }

    /// Sets the state of lazy parsing.
    pub(super) fn set_lazy(&mut self, lazy: Option<Rc<LazyState>>) {
        self.lazy = lazy;
    }

    /// Notes that a function expression that starts at `start` is probably
    /// called at once, because a `(` or a unary operator comes right before.
    pub(super) fn set_called_at_once(&mut self, start: LinearPosition) {
        self.called_at_once = Some(start);
    }

    /// Returns `true` if a function expression that starts at `start` is
    /// probably called at once, see [`Self::set_called_at_once`].
    pub(super) fn called_at_once(&self, start: LinearPosition) -> bool {
        self.called_at_once == Some(start)
    }

    /// Notes that a statement list starts.
    pub(super) fn enter_statement_list(&mut self) {
        self.statement_lists += 1;
    }

    /// Notes that a statement list ends.
    pub(super) fn leave_statement_list(&mut self) {
        self.statement_lists -= 1;
    }

    /// Notes that the next statement list is the one of a script.
    pub(super) fn set_next_statement_list_in_script(&mut self) {
        self.script_statement_list = Some(self.statement_lists + 1);
    }

    /// Returns `true` if the parser is in the statement list of a script, and
    /// not in a block or function inside it.
    pub(super) fn in_script_statement_list(&self) -> bool {
        self.script_statement_list == Some(self.statement_lists)
    }

    /// Returns the identifier of this parser.
    pub(super) const fn identifier(&self) -> u32 {
        self.identifier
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

    /// Returns `true` if the source read so far had a private name such as `#x`.
    pub(super) const fn saw_private_identifier(&self) -> bool {
        self.buffered_lexer.saw_private_identifier()
    }

    /// Returns `true` if the source read so far had the `super` keyword.
    pub(super) const fn saw_super(&self) -> bool {
        self.buffered_lexer.saw_super()
    }

    /// Gets the current strict mode for the cursor.
    pub(super) const fn strict(&self) -> bool {
        self.buffered_lexer.strict()
    }

    /// Sets the strict mode to strict or non-strict.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.buffered_lexer.set_strict(strict);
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

    /// Get the identifier for the tagged template that starts at `start`.
    #[inline]
    pub(super) fn tagged_template_identifier(&mut self, start: LinearPosition) -> u64 {
        let identifier = u64::from(self.identifier);
        if self.tagged_templates_count >= self.tagged_templates_limit {
            // The scan of this skipped body counted fewer tagged templates,
            // which happens after `yield` or `await` used as a name. Number
            // the rest by position. A count never reaches 2^31, so the high
            // bit keeps these apart from the counted ones.
            let position = u64::try_from(start.pos()).unwrap_or(u64::MAX) | (1 << 31);
            return (position << 32) | identifier;
        }

        self.tagged_templates_count += 1;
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

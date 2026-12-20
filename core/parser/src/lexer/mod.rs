//! Boa's lexical analyzer(Lexer) for ECMAScript source code.
//!
//! The Lexer splits its input source code into a sequence of input elements called tokens,
//! represented by the [Token] structure. It also removes
//! whitespace and comments and attaches them to the next token.
//!
//! This is tightly coupled with the parser due to the javascript goal-symbol requirements
//! as documented by the spec.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-ecmascript-language-lexical-grammar

pub mod error;
pub mod regex;
pub mod token;

mod comment;
mod cursor;
mod identifier;
mod number;
mod operator;
mod private_identifier;
mod spread;
mod string;
mod template;

#[cfg(test)]
mod tests;

use self::{
    comment::{HashbangComment, MultiLineComment, SingleLineComment},
    cursor::Cursor,
    identifier::Identifier,
    number::NumberLiteral,
    operator::Operator,
    private_identifier::PrivateIdentifier,
    regex::RegexLiteral,
    spread::SpreadLiteral,
    string::StringLiteral,
    template::TemplateLiteral,
};
use crate::source::{ReadChar, UTF8SliceInput};
use boa_ast::{Keyword, Position, PositionGroup, Punctuator, Spanned};
use boa_interner::Interner;

pub use self::{
    error::Error,
    token::{Token, TokenKind},
};

trait Tokenizer<R> {
    /// Lexes the next token.
    fn lex(
        &mut self,
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        interner: &mut Interner,
    ) -> Result<Token, Error>
    where
        R: ReadChar;
}

/// Lexer or tokenizer for the Boa JavaScript Engine.
#[derive(Debug)]
pub struct Lexer<R> {
    cursor: Cursor<R>,
    goal_symbol: InputElement,
    saw_private_identifier: bool,
    /// The start of every `super` keyword produced so far, in source order.
    super_positions: Vec<Position>,
}

impl<R> Lexer<R> {
    /// Sets the goal symbol for the lexer.
    pub(crate) fn set_goal(&mut self, elm: InputElement) {
        self.goal_symbol = elm;
    }

    /// Returns `true` if the lexer has seen a `#` outside of strings, comments,
    /// regular expressions and templates.
    ///
    /// Every private name in the AST comes from such a token, so a script
    /// without one has no private names to check.
    pub(crate) const fn saw_private_identifier(&self) -> bool {
        self.saw_private_identifier
    }

    /// Returns `true` if the lexer has produced a `super` keyword.
    ///
    /// Every `super` in the AST comes from such a token.
    pub(crate) fn saw_super(&self) -> bool {
        !self.super_positions.is_empty()
    }

    /// Returns `true` if the lexer has produced a `super` keyword that starts
    /// between `start` and `end`, both included.
    pub(crate) fn saw_super_between(&self, start: Position, end: Position) -> bool {
        let first = self.super_positions.partition_point(|&p| p < start);
        self.super_positions.get(first).is_some_and(|&p| p <= end)
    }

    /// Gets the goal symbol the lexer is currently using.
    pub(crate) const fn get_goal(&self) -> InputElement {
        self.goal_symbol
    }

    /// Returns if strict mode is currently active.
    pub(super) const fn strict(&self) -> bool {
        self.cursor.strict()
    }

    /// Sets the current strict mode.
    pub(super) fn set_strict(&mut self, strict: bool) {
        self.cursor.set_strict(strict);
    }

    /// Returns if module mode is currently active.
    pub(super) const fn module(&self) -> bool {
        self.cursor.module()
    }

    /// Signals that the goal symbol is a module
    pub(super) fn set_module(&mut self, module: bool) {
        self.cursor.set_module(module);
    }

    pub(super) fn set_linear_offset(&mut self, offset: usize) {
        self.cursor.set_linear_offset(offset);
    }

    /// Creates a new lexer.
    pub fn new(reader: R) -> Self
    where
        R: ReadChar,
    {
        Self {
            cursor: Cursor::new(reader),
            goal_symbol: InputElement::default(),
            saw_private_identifier: false,
            super_positions: Vec::new(),
        }
    }

    /// Handles lexing of a token starting '/' with the '/' already being consumed.
    /// This could be a divide symbol or the start of a regex.
    ///
    /// If `init_with_eq` is `true`, assume that '/=' has already been consumed.
    ///
    /// A '/' symbol can always be a comment but if as tested above it is not then
    /// that means it could be multiple different tokens depending on the input token.
    ///
    /// As per <https://tc39.es/ecma262/#sec-ecmascript-language-lexical-grammar>
    pub(crate) fn lex_slash_token(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
        init_with_eq: bool,
    ) -> Result<Token, Error>
    where
        R: ReadChar,
    {
        if let Some(c) = self.cursor.peek_char()? {
            match (c, init_with_eq) {
                // /
                (0x002F, false) => {
                    self.cursor.next_char()?.expect("/ token vanished"); // Consume the '/'
                    SingleLineComment.lex(&mut self.cursor, start, interner)
                }
                // *
                (0x002A, false) => {
                    self.cursor.next_char()?.expect("* token vanished"); // Consume the '*'
                    MultiLineComment.lex(&mut self.cursor, start, interner)
                }
                (ch, init_with_eq) => {
                    match self.get_goal() {
                        InputElement::Div | InputElement::TemplateTail => {
                            // Only div punctuator allowed, regex not.

                            // =
                            if init_with_eq || ch == 0x003D {
                                // if `=` is not consumed, consume it
                                if !init_with_eq {
                                    // Indicates this is an AssignDiv.
                                    // Consume the '='
                                    self.cursor.next_char()?.expect("= token vanished");
                                }
                                Ok(Token::new_by_position_group(
                                    Punctuator::AssignDiv.into(),
                                    start,
                                    self.cursor.pos_group(),
                                ))
                            } else {
                                Ok(Token::new_by_position_group(
                                    Punctuator::Div.into(),
                                    start,
                                    self.cursor.pos_group(),
                                ))
                            }
                        }
                        InputElement::RegExp | InputElement::HashbangOrRegExp => {
                            // Can be a regular expression.
                            RegexLiteral::new(init_with_eq).lex(&mut self.cursor, start, interner)
                        }
                    }
                }
            }
        } else {
            Ok(Token::new_by_position_group(
                Punctuator::Div.into(),
                start,
                self.cursor.pos_group(),
            ))
        }
    }

    /// Skips an HTML close comment (`-->`) if the `annex-b` feature is enabled.
    pub(crate) fn skip_html_close(&mut self, interner: &mut Interner) -> Result<(), Error>
    where
        R: ReadChar,
    {
        if cfg!(not(feature = "annex-b")) || self.module() {
            return Ok(());
        }

        while self.cursor.peek_char()?.is_some_and(is_whitespace) {
            let _next = self.cursor.next_char();
        }

        // -->
        if self.cursor.peek_n(3)?[..3] == [Some(0x2D), Some(0x2D), Some(0x3E)] {
            let _next = self.cursor.next_char();
            let _next = self.cursor.next_char();
            let _next = self.cursor.next_char();

            let start = self.cursor.pos_group();
            SingleLineComment.lex(&mut self.cursor, start, interner)?;
        }

        Ok(())
    }

    /// Skips a leading hashbang comment (`#!`) when the goal is `HashbangOrRegExp`
    /// and transitions the goal to `RegExp`.
    pub(crate) fn skip_hashbang(&mut self, interner: &mut Interner) -> Result<(), Error>
    where
        R: ReadChar,
    {
        if self.get_goal() == InputElement::HashbangOrRegExp {
            self.set_goal(InputElement::RegExp);
            if self.cursor.peek_n(2)?[..2] == [Some(0x23), Some(0x21)] {
                let start = self.cursor.pos_group();
                let _next = self.cursor.next_char();
                let _token = HashbangComment.lex(&mut self.cursor, start, interner)?;
            }
        }
        Ok(())
    }

    /// Lexes the next token into `out`, or sets `out` to `None` at the end of
    /// the input.
    ///
    /// Writing into the caller's slot saves copying each token through the
    /// return values of the calls in between.
    ///
    /// # Errors
    ///
    /// Will return `Err` on invalid tokens and invalid reads of the bytes being lexed.
    pub(crate) fn next_no_skip_into(
        &mut self,
        out: &mut Option<Token>,
        interner: &mut Interner,
    ) -> Result<(), Error>
    where
        R: ReadChar,
    {
        // Fast ASCII slice path: skip leading spaces/tabs and handle single-char
        // punctuators and unescaped ASCII identifiers directly on the input
        // slice with zero buffer copies.
        if self.get_goal() != InputElement::HashbangOrRegExp
            && let Some(bytes) = self.cursor.peek_slice_bytes()
        {
            let ws_len = bytes
                .iter()
                .position(|&b| b != b' ' && b != b'\t')
                .unwrap_or(bytes.len());
            if ws_len > 0 {
                self.cursor.advance_ascii(ws_len);
            }
            if let Some(bytes) = self.cursor.peek_slice_bytes()
                && let Some(&first) = bytes.first()
            {
                if let Some(punctuator) = single_char_punctuator(u32::from(first)) {
                    let start = self.cursor.pos_group();
                    self.cursor.advance_ascii(1);
                    *out = Some(Token::new_by_position_group(
                        punctuator.into(),
                        start,
                        self.cursor.pos_group(),
                    ));
                    return Ok(());
                }
                if Identifier::is_ascii_identifier_start(first) {
                    let len = 1 + bytes[1..]
                        .iter()
                        .position(|&b| !Identifier::is_ascii_identifier_part(b))
                        .unwrap_or(bytes.len() - 1);
                    let next_byte = bytes.get(len).copied();
                    if next_byte.is_none_or(|b| b < 0x80 && b != b'\\') {
                        let start = self.cursor.pos_group();
                        // SAFETY: `bytes[..len]` are all ASCII identifier bytes.
                        let name = unsafe { std::str::from_utf8_unchecked(&bytes[..len]) };
                        let token_kind = Identifier::classify_ascii(name, interner);
                        self.cursor.advance_ascii(len);
                        let token = Token::new_by_position_group(
                            token_kind,
                            start,
                            self.cursor.pos_group(),
                        );
                        if let TokenKind::Keyword((Keyword::Super, _)) = token.kind() {
                            self.super_positions.push(token.span().start());
                        }
                        *out = Some(token);
                        return Ok(());
                    }
                }
            }
        }

        let mut start = self.cursor.pos_group();
        let Some(mut next_ch) = self.cursor.next_char()? else {
            *out = None;
            return Ok(());
        };

        // If the goal symbol is HashbangOrRegExp, then we need to check if the next token is a hashbang comment.
        // Since the goal symbol is only valid for the first token, we need to change it to RegExp after the first token.
        if self.get_goal() == InputElement::HashbangOrRegExp {
            self.set_goal(InputElement::RegExp);
            if next_ch == 0x23 && self.cursor.peek_char()? == Some(0x21) {
                let _token = HashbangComment.lex(&mut self.cursor, start, interner);
                return self.next_into(out, interner);
            }
        }

        // Ignore whitespace
        if is_whitespace(next_ch) {
            self.cursor
                .take_ascii_run(|b| b == b' ' || b == b'\t', |_| {});
            loop {
                start = self.cursor.pos_group();
                let Some(next) = self.cursor.next_char()? else {
                    *out = None;
                    return Ok(());
                };
                if !is_whitespace(next) {
                    next_ch = next;
                    break;
                }
            }
        }

        if let Some(punctuator) = single_char_punctuator(next_ch) {
            *out = Some(Token::new_by_position_group(
                punctuator.into(),
                start,
                self.cursor.pos_group(),
            ));
            return Ok(());
        }

        if let Ok(c) = char::try_from(next_ch) {
            let token = match c {
                '\r' | '\n' | '\u{2028}' | '\u{2029}' => Ok(Token::new_by_position_group(
                    TokenKind::LineTerminator,
                    start,
                    self.cursor.pos_group(),
                )),
                '"' | '\'' => StringLiteral::new(c).lex(&mut self.cursor, start, interner),
                '`' => TemplateLiteral.lex(&mut self.cursor, start, interner),
                '.' => {
                    if self
                        .cursor
                        .peek_char()?
                        .as_ref()
                        .is_some_and(|c| (0x30..=0x39/* 0..=9 */).contains(c))
                    {
                        NumberLiteral::new(b'.').lex(&mut self.cursor, start, interner)
                    } else {
                        SpreadLiteral::new().lex(&mut self.cursor, start, interner)
                    }
                }
                '#' => {
                    self.saw_private_identifier = true;
                    PrivateIdentifier::new().lex(&mut self.cursor, start, interner)
                }
                '/' => self.lex_slash_token(start, interner, false),
                #[cfg(feature = "annex-b")]
                // <!--
                '<' if !self.module()
                    && self.cursor.peek_n(3)?[..3] == [Some(0x21), Some(0x2D), Some(0x2D)] =>
                {
                    let _next = self.cursor.next_char();
                    let _next = self.cursor.next_char();
                    let _next = self.cursor.next_char();
                    let start = self.cursor.pos_group();
                    SingleLineComment.lex(&mut self.cursor, start, interner)
                }
                #[allow(clippy::cast_possible_truncation)]
                '=' | '*' | '+' | '-' | '%' | '|' | '&' | '^' | '<' | '>' | '!' | '~' | '?' => {
                    Operator::new(next_ch as u8).lex(&mut self.cursor, start, interner)
                }
                '\\' if self.cursor.peek_char()? == Some(0x0075 /* u */) => {
                    Identifier::new(c).lex(&mut self.cursor, start, interner)
                }
                _ if Identifier::is_identifier_start(c as u32) => {
                    Identifier::new(c).lex(&mut self.cursor, start, interner)
                }
                #[allow(clippy::cast_possible_truncation)]
                _ if c.is_ascii_digit() => {
                    NumberLiteral::new(next_ch as u8).lex(&mut self.cursor, start, interner)
                }
                _ => {
                    let details = format!("unexpected '{c}'");
                    Err(Error::syntax(details, start.position()))
                }
            }?;

            if let TokenKind::Keyword((Keyword::Super, _)) = token.kind() {
                self.super_positions.push(token.span().start());
            }

            *out = Some(token);
            Ok(())
        } else {
            Err(Error::syntax(
                format!(
                    "unexpected utf-8 char '\\u{next_ch}' at line {}, column {}",
                    start.line_number(),
                    start.column_number()
                ),
                start.position(),
            ))
        }
    }

    /// Retrieves the next token from the lexer, skipping comments.
    ///
    /// # Errors
    ///
    /// Will return `Err` on invalid tokens and invalid reads of the bytes being lexed.
    // We intentionally don't implement Iterator trait as Result<Option> is cleaner to handle.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self, interner: &mut Interner) -> Result<Option<Token>, Error>
    where
        R: ReadChar,
    {
        let mut token = None;
        self.next_into(&mut token, interner)?;
        Ok(token)
    }

    /// Lexes the next token that is not a comment into `out`, or sets `out`
    /// to `None` at the end of the input.
    ///
    /// # Errors
    ///
    /// Will return `Err` on invalid tokens and invalid reads of the bytes being lexed.
    pub(crate) fn next_into(
        &mut self,
        out: &mut Option<Token>,
        interner: &mut Interner,
    ) -> Result<(), Error>
    where
        R: ReadChar,
    {
        loop {
            self.next_no_skip_into(out, interner)?;
            if !out
                .as_ref()
                .is_some_and(|token| token.kind() == &TokenKind::Comment)
            {
                return Ok(());
            }
        }
    }

    /// Performs the lexing of a template literal.
    pub(crate) fn lex_template(
        &mut self,
        start: PositionGroup,
        interner: &mut Interner,
    ) -> Result<Token, Error>
    where
        R: ReadChar,
    {
        TemplateLiteral.lex(&mut self.cursor, start, interner)
    }

    pub(super) fn take_source(&mut self) -> boa_ast::SourceText
    where
        R: ReadChar,
    {
        self.cursor.take_source()
    }
}

impl<'a> From<&'a [u8]> for Lexer<UTF8SliceInput<'a>> {
    fn from(input: &'a [u8]) -> Self {
        Self::new(UTF8SliceInput::new(input))
    }
}

/// ECMAScript goal symbols.
///
/// <https://tc39.es/ecma262/#sec-ecmascript-language-lexical-grammar>
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputElement {
    Div,
    #[default]
    RegExp,
    TemplateTail,
    HashbangOrRegExp,
}

/// Returns the punctuator that `ch` is on its own, if `ch` cannot start a
/// longer token.
///
/// The parser sees these more than any other token, so they skip the
/// general match on the first character.
#[inline]
const fn single_char_punctuator(ch: u32) -> Option<Punctuator> {
    Some(match ch {
        0x3B /* ; */ => Punctuator::Semicolon,
        0x3A /* : */ => Punctuator::Colon,
        0x28 /* ( */ => Punctuator::OpenParen,
        0x29 /* ) */ => Punctuator::CloseParen,
        0x2C /* , */ => Punctuator::Comma,
        0x7B /* { */ => Punctuator::OpenBlock,
        0x7D /* } */ => Punctuator::CloseBlock,
        0x5B /* [ */ => Punctuator::OpenBracket,
        0x5D /* ] */ => Punctuator::CloseBracket,
        0x40 /* @ */ => Punctuator::At,
        _ => return None,
    })
}

/// Checks if a character is whitespace as per ECMAScript standards.
///
/// The Rust `char::is_whitespace` function and the ECMAScript standard use different sets of
/// characters as whitespaces:
///  * Rust uses `\p{White_Space}`,
///  * ECMAScript standard uses `\{Space_Separator}` + `\u{0009}`, `\u{000B}`, `\u{000C}`, `\u{FEFF}`
///
/// [More information](https://tc39.es/ecma262/#table-32)
const fn is_whitespace(ch: u32) -> bool {
    matches!(
        ch,
        0x0020 | 0x0009 | 0x000B | 0x000C | 0x00A0 | 0xFEFF |
            // Unicode Space_Separator category (minus \u{0020} and \u{00A0} which are already stated above)
            0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000
    )
}

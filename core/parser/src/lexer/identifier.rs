//! This module implements lexing for identifiers (foo, myvar, etc.) used in ECMAScript.

use crate::lexer::{
    Cursor, Error, StringLiteral, Token, TokenKind, Tokenizer, token::ContainsEscapeSequence,
};
use crate::source::ReadChar;
use boa_ast::PositionGroup;
use boa_interner::Interner;
use icu_properties::props::{IdContinue, IdStart};
use icu_properties::{CodePointSetData, CodePointSetDataBorrowed};
/// Identifier lexing.
///
/// More information:
///  - [ECMAScript reference][spec]
///  - [MDN documentation][mdn]
///
/// [spec]: https://tc39.es/ecma262/#prod-Identifier
/// [mdn]: https://developer.mozilla.org/en-US/docs/Glossary/Identifier
#[derive(Debug, Clone, Copy)]
pub(super) struct Identifier {
    init: char,
}

impl Identifier {
    /// Creates a new identifier/keyword lexer.
    pub(super) const fn new(init: char) -> Self {
        Self { init }
    }

    /// Checks if a character is `IdentifierStart` as per ECMAScript standards.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-names-and-keywords
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) fn is_identifier_start(ch: u32) -> bool {
        matches!(
            ch,
            0x0024 /* $ */
                | 0x0041..=0x005A /* A-Z */
                | 0x005F /* _ */
                | 0x0061..=0x007A /* a-z */
        ) || (ch > 0x007F && Self::is_non_ascii_identifier_start(ch))
    }

    /// Checks if a character above U+007F is `IdentifierStart`.
    #[inline(never)]
    fn is_non_ascii_identifier_start(ch: u32) -> bool {
        const ID_START: CodePointSetDataBorrowed<'static> = CodePointSetData::new::<IdStart>();
        ID_START.contains32(ch)
    }

    /// Checks if a character is `IdentifierPart` as per ECMAScript standards.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-names-and-keywords
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn is_identifier_part(ch: u32) -> bool {
        matches!(
            ch,
            0x0024 /* $ */
                | 0x0030..=0x0039 /* 0-9 */
                | 0x0041..=0x005A /* A-Z */
                | 0x005F /* _ */
                | 0x0061..=0x007A /* a-z */
        ) || (ch > 0x007F && Self::is_non_ascii_identifier_part(ch))
    }

    /// Checks if a character above U+007F is `IdentifierPart`.
    #[inline(never)]
    fn is_non_ascii_identifier_part(ch: u32) -> bool {
        const ID_CONTINUE: CodePointSetDataBorrowed<'static> =
            CodePointSetData::new::<IdContinue>();
        matches!(ch, 0x200C /* <ZWNJ> */ | 0x200D /* <ZWJ> */) || ID_CONTINUE.contains32(ch)
    }
}

impl Identifier {
    /// Checks if an ASCII byte is an `IdentifierStartChar`.
    #[inline]
    pub(super) const fn is_ascii_identifier_start(byte: u8) -> bool {
        byte.is_ascii_alphabetic() || byte == b'$' || byte == b'_'
    }

    /// Checks if an ASCII character is an `IdentifierPartChar`.
    #[inline]
    pub(super) const fn is_ascii_identifier_part(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'$' || byte == b'_'
    }

    /// Classifies an unescaped ASCII identifier slice without allocating or
    /// copying into the cursor scratch buffer.
    #[inline]
    pub(super) fn classify_ascii(name: &str, interner: &mut Interner) -> TokenKind {
        match name.parse() {
            Ok(keyword) => TokenKind::Keyword((keyword, false)),
            Err(_) if name == "true" => {
                TokenKind::BooleanLiteral((true, ContainsEscapeSequence(false)))
            }
            Err(_) if name == "false" => {
                TokenKind::BooleanLiteral((false, ContainsEscapeSequence(false)))
            }
            Err(_) if name == "null" => TokenKind::NullLiteral(ContainsEscapeSequence(false)),
            Err(_) => TokenKind::IdentifierName((
                interner.get_or_intern(name),
                ContainsEscapeSequence(false),
            )),
        }
    }
}

impl<R> Tokenizer<R> for Identifier {
    fn lex(
        &mut self,
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        interner: &mut Interner,
    ) -> Result<Token, Error>
    where
        R: ReadChar,
    {
        let (identifier_name, contains_escaped_chars) =
            Self::take_identifier_name(cursor, start_pos, self.init)?;

        let token_kind = match identifier_name.parse() {
            Ok(keyword) => TokenKind::Keyword((keyword, contains_escaped_chars)),
            Err(_) if identifier_name == "true" => {
                TokenKind::BooleanLiteral((true, ContainsEscapeSequence(contains_escaped_chars)))
            }
            Err(_) if identifier_name == "false" => {
                TokenKind::BooleanLiteral((false, ContainsEscapeSequence(contains_escaped_chars)))
            }
            Err(_) if identifier_name == "null" => {
                TokenKind::NullLiteral(ContainsEscapeSequence(contains_escaped_chars))
            }
            Err(_) => TokenKind::IdentifierName((
                interner.get_or_intern(identifier_name.as_str()),
                ContainsEscapeSequence(contains_escaped_chars),
            )),
        };
        cursor.return_identifier_buffer(identifier_name);

        Ok(Token::new_by_position_group(
            token_kind,
            start_pos,
            cursor.pos_group(),
        ))
    }
}

impl Identifier {
    pub(super) fn take_identifier_name<R>(
        cursor: &mut Cursor<R>,
        start_pos: PositionGroup,
        init: char,
    ) -> Result<(String, bool), Error>
    where
        R: ReadChar,
    {
        let mut contains_escaped_chars = false;
        let mut identifier_name = cursor.take_identifier_buffer();
        if init == '\\' && cursor.next_if(0x75 /* u */)? {
            let ch = StringLiteral::take_unicode_escape_sequence(cursor, start_pos.position())?;

            if Self::is_identifier_start(ch) {
                contains_escaped_chars = true;
                identifier_name.push(
                    char::try_from(ch)
                        .expect("all identifier starts must be convertible to strings"),
                );
            } else {
                return Err(Error::syntax("invalid identifier start", start_pos));
            }
        } else {
            // The caller guarantees that `init` is a valid identifier start
            identifier_name.push(init);
        }

        loop {
            cursor.take_ascii_run(Self::is_ascii_identifier_part, |run| {
                // SAFETY: The run is ASCII, so the name stays valid UTF-8.
                unsafe { identifier_name.as_mut_vec() }.extend_from_slice(run);
            });
            let ch = match cursor.peek_char()? {
                Some(0x005C /* \ */) if cursor.peek_n(2)?[1] == Some(0x75) /* u */ => {
                    let pos = cursor.pos();
                    let _next = cursor.next_char();
                    let _next = cursor.next_char();
                    let ch = StringLiteral::take_unicode_escape_sequence(cursor, pos)?;

                    if Self::is_identifier_part(ch) {
                        contains_escaped_chars = true;
                        ch
                    } else {
                        return Err(Error::Syntax("invalid identifier part".into(), pos));
                    }
                }
                Some(ch) if Self::is_identifier_part(ch) => {
                    cursor.next_char()?;
                    ch
                },
                _ => break,
            };

            identifier_name.push(char::try_from(ch).expect("checked character value"));
        }

        Ok((identifier_name, contains_escaped_chars))
    }
}

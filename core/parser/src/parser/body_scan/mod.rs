//! Scanning of a function body without building its AST.
//!
//! Most function bodies on a page are never called. Lazy parsing skips each
//! body with [`scan_function_body`] and parses it fully only when the function
//! is first called. The scan still reports what outer scope analysis needs:
//! the names the body may reference, and whether it uses `eval`, `this`,
//! `arguments` and the like.
//!
//! The scan reads tokens from the parser [`Cursor`] and builds no AST. The
//! lexer can only tell a regular expression from a division (`/`) when it knows
//! whether an operand or an operator comes next. The parser knows this from the
//! grammar. The scanner knows it from the previous token and from a stack of
//! the open brackets, which says what each `)` and `}` closes.
//!
//! The scan finds no early errors. On code the parser accepts, it ends at the
//! same `}` as [`FunctionStatementList`][crate::parser::function::FunctionStatementList].

#[cfg(test)]
mod tests;

use crate::{
    Error,
    lexer::{InputElement, Token, TokenKind, token::EscapeSequence},
    parser::{OrAbrupt, ParseResult, cursor::Cursor},
    source::ReadChar,
};
use bitflags::bitflags;
use boa_ast::{Keyword, LinearPosition, Position, PositionGroup, Punctuator, Spanned};
use boa_interner::{Interner, Sym};
use boa_macros::utf16;

bitflags! {
    /// What a scanned function body contains.
    ///
    /// Apart from [`Self::STRICT`], each flag may be set when the body does
    /// not need it, but is never missing when it does.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct BodyScanFlags: u8 {
        /// The body starts with a `"use strict"` directive.
        const STRICT = 1 << 0;

        /// The body may call `eval` directly, at any depth, nested functions
        /// included. This is set for `eval` followed by `(`, and for `eval`
        /// followed by one or more `)` and then `(`, as in `(eval)(code)`.
        const DIRECT_EVAL = 1 << 1;

        /// The body uses `this`.
        const THIS = 1 << 2;

        /// The body uses `super`.
        const SUPER = 1 << 3;

        /// The body uses `new.target`.
        const NEW_TARGET = 1 << 4;

        /// The body uses `arguments`.
        const ARGUMENTS = 1 << 5;

        /// The body has the `class` keyword, outside of a property name
        /// after `.` or `?.`.
        const CLASS = 1 << 6;
    }
}

/// The flags that describe the body's own function, which nested non-arrow
/// functions replace with their own.
///
/// The scanner recognises a nested non-arrow function by the `function`
/// keyword, and a method by a `(...) {` directly inside an object literal or a
/// class body. Inside those bodies, these flags are not set. Everywhere else
/// they are set, which includes the parameters of nested functions, class
/// field initializers and static blocks.
const OWN_FUNCTION_FLAGS: BodyScanFlags = BodyScanFlags::THIS
    .union(BodyScanFlags::SUPER)
    .union(BodyScanFlags::NEW_TARGET)
    .union(BodyScanFlags::ARGUMENTS);

/// The result of [`scan_function_body`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyScan {
    end: Position,
    linear_end: LinearPosition,
    identifiers: Vec<Sym>,
    private_names: Vec<Sym>,
    tagged_templates: u32,
    flags: BodyScanFlags,
}

impl BodyScan {
    /// The position right after the closing `}` of the body.
    #[must_use]
    pub const fn end(&self) -> Position {
        self.end
    }

    /// The linear position right after the closing `}` of the body.
    #[must_use]
    pub const fn linear_end(&self) -> LinearPosition {
        self.linear_end
    }

    /// The names the body may reference from outer scopes, sorted and without
    /// duplicates.
    ///
    /// This holds every identifier in the body except a property name after
    /// `.` or `?.`, so it also holds local names, labels and object keys. The
    /// keywords that can be identifiers (`await`, `yield`, `let`, `async`,
    /// `of` and `using`) are included too.
    #[must_use]
    pub fn identifiers(&self) -> &[Sym] {
        &self.identifiers
    }

    /// The private names such as `#x` in the body, sorted and without
    /// duplicates.
    #[must_use]
    pub fn private_names(&self) -> &[Sym] {
        &self.private_names
    }

    /// What the body contains.
    #[must_use]
    pub const fn flags(&self) -> BodyScanFlags {
        self.flags
    }

    /// The number of tagged templates in the body, such as ``tag`a` ``.
    ///
    /// A template is tagged if an operand comes before it. `yield` and
    /// `await` count as operators, so a template right after `yield` or
    /// `await` used as a name is not counted.
    #[must_use]
    pub const fn tagged_templates(&self) -> u32 {
        self.tagged_templates
    }

    /// Takes the identifiers and the private names out of the scan.
    pub(in crate::parser) fn into_names(self) -> (Vec<Sym>, Vec<Sym>) {
        (self.identifiers, self.private_names)
    }
}

/// Scans the function body that starts at the next token, which must be `{`.
///
/// After the scan, the cursor is right after the closing `}`, as after
/// [`FunctionStatementList`][crate::parser::function::FunctionStatementList].
///
/// No token after the `{` may be buffered in the cursor yet, because it would
/// have been lexed without knowing if a regular expression may come next.
///
/// # Errors
///
/// Returns an error if the input ends before the body does, if the brackets do
/// not match, or if the lexer fails.
pub(in crate::parser) fn scan_function_body<R: ReadChar>(
    cursor: &mut Cursor<R>,
    interner: &mut Interner,
) -> ParseResult<BodyScan> {
    let strict = cursor.strict();
    let result = Scanner::default().run(cursor, interner);
    cursor.set_strict(strict);
    result
}

/// What the previous token leaves the scanner expecting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Next {
    /// A statement may start: after `;`, a block's `{` or `}`, or `else`.
    #[default]
    Statement,
    /// An operand: after an operator, `(`, `,` or a keyword such as `return`.
    Operand,
    /// An operator: after an identifier, a literal, `)` or `]`. Only here is
    /// `/` a division.
    Operator,
}

/// What an open `{` belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Brace {
    /// The body being scanned.
    Body,
    /// A block statement, or the body of `switch`, `try`, `catch` and the like.
    Block,
    /// An object literal, or an object pattern.
    Object,
    /// The body of a function written with the `function` keyword.
    Function { expression: bool },
    /// The body of a method, getter, setter or constructor.
    Method,
    /// The body of an arrow function.
    Arrow,
    /// The body of a class.
    Class { expression: bool },
    /// A `${` substitution in a template literal.
    Substitution,
}

impl Brace {
    /// Returns `true` if a `(...) {` inside this brace is a method.
    const fn holds_methods(self) -> bool {
        matches!(self, Self::Object | Self::Class { .. })
    }

    /// Returns `true` if this brace holds statements, where `:` ends a label
    /// or a `case`.
    const fn holds_statements(self) -> bool {
        matches!(
            self,
            Self::Body | Self::Block | Self::Function { .. } | Self::Method | Self::Arrow
        )
    }

    /// Returns `true` if this brace starts a non-arrow function, which has its
    /// own `this` and `arguments`.
    const fn is_non_arrow_function(self) -> bool {
        matches!(self, Self::Function { .. } | Self::Method)
    }
}

/// What an open `(` belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Paren {
    /// The head of `if`, `while`, `for`, `with`, `switch` or `catch`. A
    /// statement or a block follows the `)`.
    Head,
    /// The parameters of a function written with the `function` keyword.
    Parameters { expression: bool },
    /// Any other parenthesis.
    Other,
}

/// An open bracket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    Brace(Brace),
    Paren(Paren),
    Bracket,
}

#[derive(Debug, Clone, Copy)]
struct Open {
    frame: Frame,

    /// The `?` of conditional expressions directly inside this bracket that
    /// still wait for their `:`.
    conditionals: u32,
}

/// Where the scanner is in the directive prologue at the start of the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Prologue {
    /// The next token starts a statement of the prologue.
    #[default]
    StatementStart,
    /// The last token is a string literal that starts a statement. It is a
    /// directive if the statement ends right after it.
    AfterString { use_strict: bool },
    /// The prologue is over.
    Done,
}

/// What the previous tokens leave for the next one.
#[derive(Debug, Clone, Copy, Default)]
struct Last {
    /// The keyword of the previous token, unless it was a property name.
    keyword: Option<Keyword>,

    /// The keyword of the token before the previous one.
    keyword_before: Option<Keyword>,

    /// What the scanner expected before the previous token.
    next_before: Next,

    /// The previous token is `.` or `?.`, so an identifier or keyword is a
    /// property name.
    dot: bool,

    /// The tokens so far end with `eval`, possibly followed by `)`.
    eval: bool,

    /// The tokens so far are `function`, `function *` or `function name`, and
    /// the parameters come next. Holds whether the function is an expression.
    function_head: Option<bool>,

    /// What the next `{` opens, if the previous token decides it.
    pending_brace: Option<Brace>,
}

#[derive(Debug, Default)]
struct Scanner {
    stack: Vec<Open>,
    next: Next,
    prologue: Prologue,
    flags: BodyScanFlags,
    identifiers: Vec<Sym>,
    private_names: Vec<Sym>,
    tagged_templates: u32,

    /// The number of non-arrow function bodies open inside the scanned body.
    nested_functions: u32,

    /// A `class` keyword was seen and its body has not started. Holds the
    /// stack depth of the `class` and whether the class is an expression.
    class_head: Option<(usize, bool)>,

    /// What the previous tokens leave for the next one.
    last: Last,
}

impl Scanner {
    fn run<R: ReadChar>(
        mut self,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<BodyScan> {
        cursor.set_goal(InputElement::RegExp);
        let open = cursor.next(interner).or_abrupt()?;
        if open.kind() != &TokenKind::Punctuator(Punctuator::OpenBlock) {
            return Err(Error::expected(
                ["{".to_owned()],
                open.to_string(interner),
                open.span(),
                "function body",
            ));
        }
        self.push(Frame::Brace(Brace::Body));

        loop {
            cursor.set_goal(if self.next == Next::Operator {
                InputElement::Div
            } else {
                InputElement::RegExp
            });
            let newline_before = cursor
                .peek_is_line_terminator(0, interner)?
                .ok_or(Error::AbruptEnd)?;
            let token = cursor.next(interner).or_abrupt()?;

            if self.step(&token, newline_before, cursor, interner)? {
                self.identifiers.sort_unstable();
                self.identifiers.dedup();
                self.private_names.sort_unstable();
                self.private_names.dedup();
                return Ok(BodyScan {
                    end: token.span().end(),
                    linear_end: token.linear_span().end(),
                    identifiers: self.identifiers,
                    private_names: self.private_names,
                    tagged_templates: self.tagged_templates,
                    flags: self.flags,
                });
            }
        }
    }

    /// Takes in one token. Returns `true` if it is the `}` that ends the body.
    fn step<R: ReadChar>(
        &mut self,
        token: &Token,
        newline_before: bool,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<bool> {
        let kind = token.kind();

        if self.prologue != Prologue::Done {
            self.prologue(kind, newline_before, cursor, interner);
        }

        // A template after an operand is tagged, as in ``tag`a` ``.
        if matches!(
            kind,
            TokenKind::TemplateMiddle(_) | TokenKind::TemplateNoSubstitution(_)
        ) && self.next == Next::Operator
        {
            self.tagged_templates += 1;
        }

        let last = std::mem::take(&mut self.last);
        self.last.keyword_before = last.keyword;
        self.last.next_before = self.next;

        // A line break after these keywords ends the statement.
        if newline_before
            && matches!(
                last.keyword,
                Some(
                    Keyword::Return
                        | Keyword::Break
                        | Keyword::Continue
                        | Keyword::Yield
                        | Keyword::Throw
                )
            )
        {
            self.next = Next::Statement;
        }

        // `class` followed by something other than a name, `extends` or `{`
        // is a property name, as in `{ class: 1 }`.
        if last.keyword == Some(Keyword::Class)
            && !matches!(
                kind,
                TokenKind::IdentifierName(_)
                    | TokenKind::Keyword(_)
                    | TokenKind::Punctuator(Punctuator::OpenBlock)
            )
        {
            self.class_head = None;
        }

        match kind {
            TokenKind::IdentifierName((sym, _)) => {
                if last.dot {
                    if last.keyword_before == Some(Keyword::New) && *sym == Sym::TARGET {
                        self.set_own(BodyScanFlags::NEW_TARGET);
                    }
                    self.next = Next::Operator;
                } else {
                    self.identifiers.push(*sym);
                    if *sym == Sym::ARGUMENTS {
                        self.set_own(BodyScanFlags::ARGUMENTS);
                    }
                    self.last.eval = *sym == Sym::EVAL;
                    if last.function_head.is_some() {
                        self.last.function_head = last.function_head;
                    }
                    // The label of `break` or `continue` ends the statement.
                    self.next = if matches!(last.keyword, Some(Keyword::Break | Keyword::Continue))
                    {
                        Next::Statement
                    } else {
                        Next::Operator
                    };
                }
            }
            TokenKind::Keyword((keyword, _)) => {
                if last.dot {
                    self.next = Next::Operator;
                } else {
                    self.keyword(*keyword, last);
                }
            }
            TokenKind::Punctuator(punctuator) => {
                return self.punctuator(*punctuator, token, newline_before, last, cursor, interner);
            }
            TokenKind::TemplateMiddle(_) => {
                self.push(Frame::Brace(Brace::Substitution));
                self.next = Next::Operand;
            }
            TokenKind::PrivateIdentifier(sym) => {
                self.private_names.push(*sym);
                self.next = Next::Operator;
            }
            TokenKind::BooleanLiteral(_)
            | TokenKind::NullLiteral(_)
            | TokenKind::NumericLiteral(_)
            | TokenKind::StringLiteral(_)
            | TokenKind::TemplateNoSubstitution(_)
            | TokenKind::RegularExpressionLiteral(_, _) => self.next = Next::Operator,
            TokenKind::EOF | TokenKind::LineTerminator | TokenKind::Comment => {}
        }

        Ok(false)
    }

    /// Follows the directive prologue, the strings that may start the body.
    fn prologue<R: ReadChar>(
        &mut self,
        kind: &TokenKind,
        newline_before: bool,
        cursor: &mut Cursor<R>,
        interner: &Interner,
    ) {
        let mut statement_start = self.prologue == Prologue::StatementStart;

        if let Prologue::AfterString { use_strict } = self.prologue {
            // The string is a directive if its statement ends after it, at a
            // `;`, at the end of the body, or by automatic semicolon insertion.
            let ends_directive = match kind {
                TokenKind::Punctuator(Punctuator::Semicolon) => {
                    self.prologue = Prologue::StatementStart;
                    true
                }
                TokenKind::Punctuator(Punctuator::CloseBlock) => {
                    self.prologue = Prologue::Done;
                    true
                }
                _ if newline_before && !continues_expression(kind) => {
                    statement_start = true;
                    true
                }
                _ => {
                    self.prologue = Prologue::Done;
                    false
                }
            };
            if ends_directive && use_strict {
                self.flags |= BodyScanFlags::STRICT;
                cursor.set_strict(true);
            }
        }

        if statement_start {
            self.prologue = match kind {
                TokenKind::StringLiteral((sym, escape)) => Prologue::AfterString {
                    use_strict: *escape == EscapeSequence::empty()
                        && interner.resolve_expect(*sym).join(
                            |s| s == "use strict",
                            |g| g == utf16!("use strict"),
                            true,
                        ),
                },
                _ => Prologue::Done,
            };
        }
    }

    fn keyword(&mut self, keyword: Keyword, last: Last) {
        let next = self.next;
        self.last.keyword = Some(keyword);

        match keyword {
            Keyword::This => self.set_own(BodyScanFlags::THIS),
            Keyword::Super => self.set_own(BodyScanFlags::SUPER),
            Keyword::Function => {
                // After `async`, what came before `async` decides.
                let expression = if last.keyword == Some(Keyword::Async) {
                    last.next_before == Next::Operand
                } else {
                    next == Next::Operand
                };
                self.last.function_head = Some(expression);
            }
            Keyword::Class => {
                self.class_head = Some((self.stack.len(), next == Next::Operand));
                self.flags |= BodyScanFlags::CLASS;
            }
            _ => {}
        }

        // A keyword can be the name in `function yield()` or `class let {}`.
        if keyword != Keyword::Function && last.function_head.is_some() {
            self.last.function_head = last.function_head;
        }

        if matches!(
            keyword,
            Keyword::Await
                | Keyword::Yield
                | Keyword::Let
                | Keyword::Async
                | Keyword::Of
                | Keyword::Using
        ) {
            self.identifiers.push(keyword.to_sym());
        }

        self.next = match keyword {
            Keyword::This | Keyword::Super | Keyword::Async | Keyword::Using | Keyword::Import => {
                Next::Operator
            }
            // `of` is an operator only in the head of a `for`.
            Keyword::Of if !self.in_head() => Next::Operator,
            Keyword::Else
            | Keyword::Do
            | Keyword::Try
            | Keyword::Finally
            | Keyword::Catch
            | Keyword::Debugger
            | Keyword::Break
            | Keyword::Continue => Next::Statement,
            _ => Next::Operand,
        };
    }

    fn punctuator<R: ReadChar>(
        &mut self,
        punctuator: Punctuator,
        token: &Token,
        newline_before: bool,
        last: Last,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<bool> {
        let next = self.next;
        self.next = Next::Operand;

        match punctuator {
            Punctuator::OpenBlock => {
                let brace = if let Some(brace) = last.pending_brace {
                    brace
                } else if let Some((depth, expression)) = self.class_head
                    && depth == self.stack.len()
                {
                    self.class_head = None;
                    Brace::Class { expression }
                } else if next == Next::Operand {
                    Brace::Object
                } else {
                    Brace::Block
                };
                if brace.is_non_arrow_function() {
                    self.nested_functions += 1;
                }
                self.push(Frame::Brace(brace));
                if brace != Brace::Object {
                    self.next = Next::Statement;
                }
            }
            Punctuator::CloseBlock => {
                let Some(Open {
                    frame: Frame::Brace(brace),
                    ..
                }) = self.stack.pop()
                else {
                    return Err(unexpected(token, interner));
                };
                if brace.is_non_arrow_function() {
                    self.nested_functions -= 1;
                }
                self.next = match brace {
                    Brace::Body => return Ok(true),
                    Brace::Substitution => {
                        return self
                            .continue_template(token, cursor, interner)
                            .map(|()| false);
                    }
                    Brace::Object
                    | Brace::Function { expression: true }
                    | Brace::Class { expression: true } => Next::Operator,
                    Brace::Block
                    | Brace::Function { expression: false }
                    | Brace::Method
                    | Brace::Arrow
                    | Brace::Class { expression: false } => Next::Statement,
                };
            }
            Punctuator::OpenParen => {
                if last.eval {
                    self.flags |= BodyScanFlags::DIRECT_EVAL;
                }
                let paren = if let Some(expression) = last.function_head {
                    Paren::Parameters { expression }
                } else if matches!(
                    last.keyword,
                    Some(
                        Keyword::If
                            | Keyword::While
                            | Keyword::For
                            | Keyword::With
                            | Keyword::Switch
                            | Keyword::Catch
                    )
                ) || (last.keyword == Some(Keyword::Await)
                    && last.keyword_before == Some(Keyword::For))
                {
                    Paren::Head
                } else {
                    Paren::Other
                };
                self.push(Frame::Paren(paren));
            }
            Punctuator::CloseParen => {
                let Some(Open {
                    frame: Frame::Paren(paren),
                    ..
                }) = self.stack.pop()
                else {
                    return Err(unexpected(token, interner));
                };
                match paren {
                    Paren::Head => {
                        self.next = Next::Statement;
                        self.last.pending_brace = Some(Brace::Block);
                    }
                    Paren::Parameters { expression } => {
                        self.next = Next::Operator;
                        self.last.pending_brace = Some(Brace::Function { expression });
                    }
                    Paren::Other => {
                        self.next = Next::Operator;
                        self.last.eval = last.eval;
                        if self.top_brace().is_some_and(Brace::holds_methods) {
                            self.last.pending_brace = Some(Brace::Method);
                        }
                    }
                }
            }
            Punctuator::OpenBracket => self.push(Frame::Bracket),
            Punctuator::CloseBracket => {
                let Some(Open {
                    frame: Frame::Bracket,
                    ..
                }) = self.stack.pop()
                else {
                    return Err(unexpected(token, interner));
                };
                self.next = Next::Operator;
            }
            Punctuator::Semicolon => self.next = Next::Statement,
            Punctuator::Dot | Punctuator::Optional => self.last.dot = true,
            Punctuator::Arrow => self.last.pending_brace = Some(Brace::Arrow),
            Punctuator::Question => {
                if let Some(open) = self.stack.last_mut() {
                    open.conditionals += 1;
                }
            }
            Punctuator::Colon => {
                if let Some(open) = self.stack.last_mut() {
                    if open.conditionals > 0 {
                        open.conditionals -= 1;
                    } else if let Frame::Brace(brace) = open.frame
                        && brace.holds_statements()
                    {
                        // The end of a label, or of `case x` or `default`.
                        self.next = Next::Statement;
                    }
                }
            }
            Punctuator::Inc | Punctuator::Dec => {
                // A postfix `++` ends an operand. A line break before it makes
                // it a prefix of the next statement.
                if next == Next::Operator && !newline_before {
                    self.next = Next::Operator;
                }
            }
            Punctuator::Mul => {
                // `function *name()`
                if last.function_head.is_some() {
                    self.last.function_head = last.function_head;
                }
            }
            _ => {}
        }

        Ok(false)
    }

    /// Lexes the rest of a template literal after the `}` of a substitution.
    fn continue_template<R: ReadChar>(
        &mut self,
        close: &Token,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<()> {
        let start = PositionGroup::new(close.span().start(), close.linear_span().start());
        let token = cursor.lex_template(start, interner)?;
        match token.kind() {
            TokenKind::TemplateMiddle(_) => {
                self.push(Frame::Brace(Brace::Substitution));
                self.next = Next::Operand;
            }
            TokenKind::TemplateNoSubstitution(_) => self.next = Next::Operator,
            _ => return Err(unexpected(&token, interner)),
        }
        Ok(())
    }

    fn push(&mut self, frame: Frame) {
        self.stack.push(Open {
            frame,
            conditionals: 0,
        });
    }

    fn top_brace(&self) -> Option<Brace> {
        match self.stack.last()?.frame {
            Frame::Brace(brace) => Some(brace),
            Frame::Paren(_) | Frame::Bracket => None,
        }
    }

    /// Returns `true` if the innermost bracket is the head of a statement.
    fn in_head(&self) -> bool {
        matches!(
            self.stack.last(),
            Some(Open {
                frame: Frame::Paren(Paren::Head),
                ..
            })
        )
    }

    /// Sets a flag that nested non-arrow functions replace with their own.
    fn set_own(&mut self, flag: BodyScanFlags) {
        debug_assert!(OWN_FUNCTION_FLAGS.contains(flag));
        if self.nested_functions == 0 {
            self.flags |= flag;
        }
    }
}

/// Returns `true` if a token right after a string literal, on a new line,
/// continues the expression instead of starting a new statement.
fn continues_expression(kind: &TokenKind) -> bool {
    match kind {
        TokenKind::Punctuator(punctuator) => !matches!(
            punctuator,
            Punctuator::OpenBlock
                | Punctuator::CloseBlock
                | Punctuator::CloseParen
                | Punctuator::CloseBracket
                | Punctuator::Semicolon
                | Punctuator::Colon
                | Punctuator::Not
                | Punctuator::Neg
                | Punctuator::Spread
                | Punctuator::Inc
                | Punctuator::Dec
                | Punctuator::Arrow
        ),
        TokenKind::Keyword((Keyword::In | Keyword::InstanceOf, _))
        | TokenKind::TemplateMiddle(_)
        | TokenKind::TemplateNoSubstitution(_) => true,
        _ => false,
    }
}

fn unexpected(token: &Token, interner: &Interner) -> Error {
    Error::unexpected(token.to_string(interner), token.span(), "function body")
}

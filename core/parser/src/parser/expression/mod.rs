//! Expression parsing.
//!
//! More information:
//!  - [MDN documentation][mdn]
//!  - [ECMAScript specification][spec]
//!
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators
//! [spec]: https://tc39.es/ecma262/#sec-ecmascript-language-expressions

mod assignment;
mod fpl_or_exp;
mod identifiers;
mod left_hand_side;
mod primary;
mod unary;
mod update;

pub(in crate::parser) mod await_expr;

#[cfg(test)]
mod tests;

use crate::{
    Error,
    lexer::{InputElement, TokenKind},
    parser::{
        AllowAwait, AllowIn, AllowYield, Cursor, OrAbrupt, ParseResult, TokenParser,
        expression::assignment::ExponentiationExpression,
    },
    source::ReadChar,
};
use boa_ast::{
    self as ast, Keyword, Position, Punctuator, Spanned,
    expression::{
        Identifier,
        operator::{
            Binary, BinaryInPrivate,
            binary::{BinaryOp, LogicalOp},
        },
    },
    function::PrivateName,
};
use boa_interner::{Interner, Sym};

pub(super) use self::{
    assignment::AssignmentExpression, identifiers::IdentifierReference, left_hand_side::Arguments,
    primary::Initializer,
};
pub(in crate::parser) use {
    fpl_or_exp::FormalParameterListOrExpression,
    identifiers::{BindingIdentifier, LabelIdentifier},
    left_hand_side::LeftHandSideExpression,
    primary::object_initializer::{
        AsyncGeneratorMethod, AsyncMethod, GeneratorMethod, PropertyName,
    },
};

/// Expression parsing.
///
/// More information:
///  - [MDN documentation][mdn]
///  - [ECMAScript specification][spec]
///
/// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators
/// [spec]: https://tc39.es/ecma262/#prod-Expression
#[derive(Debug, Clone, Copy)]
pub(super) struct Expression {
    allow_in: AllowIn,
    allow_yield: AllowYield,
    allow_await: AllowAwait,
}

impl Expression {
    /// Creates a new `Expression` parser.
    pub(super) fn new<I, Y, A>(allow_in: I, allow_yield: Y, allow_await: A) -> Self
    where
        I: Into<AllowIn>,
        Y: Into<AllowYield>,
        A: Into<AllowAwait>,
    {
        Self {
            allow_in: allow_in.into(),
            allow_yield: allow_yield.into(),
            allow_await: allow_await.into(),
        }
    }
}

impl<R> TokenParser<R> for Expression
where
    R: ReadChar,
{
    type Output = ast::Expression;

    fn parse(self, cursor: &mut Cursor<R>, interner: &mut Interner) -> ParseResult<Self::Output> {
        let mut lhs = AssignmentExpression::new(self.allow_in, self.allow_yield, self.allow_await)
            .parse(cursor, interner)?;
        let mut chain_length = 0;
        while let Some(tok) = cursor.peek(0, interner)? {
            match *tok.kind() {
                TokenKind::Punctuator(Punctuator::Comma) => {
                    if cursor.peek(1, interner).or_abrupt()?.kind()
                        == &TokenKind::Punctuator(Punctuator::CloseParen)
                    {
                        break;
                    }

                    if cursor.peek(1, interner).or_abrupt()?.kind()
                        == &TokenKind::Punctuator(Punctuator::Spread)
                    {
                        break;
                    }

                    cursor.advance(interner);
                    chain_length += 1;
                    cursor.check_chain(chain_length)?;

                    lhs = Binary::new(
                        Punctuator::Comma
                            .as_binary_op()
                            .expect("Could not get binary operation."),
                        lhs,
                        AssignmentExpression::new(
                            self.allow_in,
                            self.allow_yield,
                            self.allow_await,
                        )
                        .parse(cursor, interner)?,
                    )
                    .into();
                }
                _ => break,
            }
        }

        if chain_length != 0 {
            cursor.add_chain(chain_length);
        }
        Ok(lhs)
    }
}

/// Parses a logical expression expression.
///
/// More information:
///  - [MDN documentation][mdn]
///  - [ECMAScript specification][spec]
///
/// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Operators/Logical_Operators
/// [spec]: https://tc39.es/ecma262/#prod-ShortCircuitExpression
#[derive(Debug, Clone, Copy)]
struct ShortCircuitExpression {
    allow_in: AllowIn,
    allow_yield: AllowYield,
    allow_await: AllowAwait,
    previous: PreviousExpr,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PreviousExpr {
    None,
    Logical,
    Coalesce,
}

impl ShortCircuitExpression {
    /// Creates a new `ShortCircuitExpression` parser.
    pub(super) fn new<I, Y, A>(allow_in: I, allow_yield: Y, allow_await: A) -> Self
    where
        I: Into<AllowIn>,
        Y: Into<AllowYield>,
        A: Into<AllowAwait>,
    {
        Self {
            allow_in: allow_in.into(),
            allow_yield: allow_yield.into(),
            allow_await: allow_await.into(),
            previous: PreviousExpr::None,
        }
    }

    fn with_previous<I, Y, A>(
        allow_in: I,
        allow_yield: Y,
        allow_await: A,
        previous: PreviousExpr,
    ) -> Self
    where
        I: Into<AllowIn>,
        Y: Into<AllowYield>,
        A: Into<AllowAwait>,
    {
        Self {
            allow_in: allow_in.into(),
            allow_yield: allow_yield.into(),
            allow_await: allow_await.into(),
            previous,
        }
    }
}

impl<R> TokenParser<R> for ShortCircuitExpression
where
    R: ReadChar,
{
    type Output = FormalParameterListOrExpression;

    fn parse(self, cursor: &mut Cursor<R>, interner: &mut Interner) -> ParseResult<Self::Output> {
        let current_node =
            BitwiseORExpression::new(self.allow_in, self.allow_yield, self.allow_await)
                .parse(cursor, interner)?;
        let FormalParameterListOrExpression::Expression(current_node) = current_node else {
            return Ok(current_node);
        };
        self.parse_rest(current_node, cursor, interner)
            .map(Into::into)
    }
}

impl ShortCircuitExpression {
    /// Parses the `&&`, `||` and `??` operators that follow `current_node`,
    /// the first operand of the expression.
    fn parse_rest<R: ReadChar>(
        self,
        mut current_node: ast::Expression,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<ast::Expression> {
        let mut previous = self.previous;
        let mut chain_length = 0;

        while let Some(tok) = cursor.peek(0, interner)? {
            match tok.kind() {
                TokenKind::Punctuator(Punctuator::BoolAnd) => {
                    if previous == PreviousExpr::Coalesce {
                        return Err(Error::expected(
                            ["??".to_owned()],
                            tok.to_string(interner),
                            tok.span(),
                            "logical expression (cannot use '??' without parentheses within '||' or '&&')",
                        ));
                    }
                    cursor.advance(interner);
                    previous = PreviousExpr::Logical;
                    chain_length += 1;
                    cursor.check_chain(chain_length)?;
                    let operands = cursor.take_operands();
                    let rhs =
                        BitwiseORExpression::new(self.allow_in, self.allow_yield, self.allow_await)
                            .parse(cursor, interner)?
                            .try_into_expression()?;
                    cursor.fold_operand(operands);

                    current_node =
                        Binary::new(BinaryOp::Logical(LogicalOp::And), current_node, rhs).into();
                }
                TokenKind::Punctuator(Punctuator::BoolOr) => {
                    if previous == PreviousExpr::Coalesce {
                        return Err(Error::expected(
                            ["??".to_owned()],
                            tok.to_string(interner),
                            tok.span(),
                            "logical expression (cannot use '??' without parentheses within '||' or '&&')",
                        ));
                    }
                    cursor.advance(interner);
                    previous = PreviousExpr::Logical;
                    let rhs = cursor
                        .nested_light(|cursor| {
                            Self::with_previous(
                                self.allow_in,
                                self.allow_yield,
                                self.allow_await,
                                PreviousExpr::Logical,
                            )
                            .parse(cursor, interner)
                        })?
                        .try_into_expression()?;
                    current_node =
                        Binary::new(BinaryOp::Logical(LogicalOp::Or), current_node, rhs).into();
                }
                TokenKind::Punctuator(Punctuator::Coalesce) => {
                    if previous == PreviousExpr::Logical {
                        return Err(Error::expected(
                            ["&&".to_owned(), "||".to_owned()],
                            tok.to_string(interner),
                            tok.span(),
                            "cannot use '??' unparenthesized within '||' or '&&'",
                        ));
                    }
                    cursor.advance(interner);
                    previous = PreviousExpr::Coalesce;
                    chain_length += 1;
                    cursor.check_chain(chain_length)?;
                    let operands = cursor.take_operands();
                    let rhs =
                        BitwiseORExpression::new(self.allow_in, self.allow_yield, self.allow_await)
                            .parse(cursor, interner)?
                            .try_into_expression()?;
                    cursor.fold_operand(operands);
                    current_node =
                        Binary::new(BinaryOp::Logical(LogicalOp::Coalesce), current_node, rhs)
                            .into();
                }
                _ => break,
            }
        }
        if chain_length != 0 {
            cursor.add_chain(chain_length);
        }
        Ok(current_node)
    }
}

/// Parses the binary operators from `|` down to `*`, `/` and `%`.
///
/// The specification has one production per precedence level, from
/// [`BitwiseORExpression`][spec] down to `MultiplicativeExpression`. Parsing
/// them as one level each costs a call and a token check per level for every
/// operand. This parser climbs the levels in one loop instead and builds the
/// same tree.
///
/// [spec]: https://tc39.es/ecma262/#prod-BitwiseORExpression
#[derive(Debug, Clone, Copy)]
struct BitwiseORExpression {
    allow_in: AllowIn,
    allow_yield: AllowYield,
    allow_await: AllowAwait,
}

/// Precedence of `|`, the lowest level this parser handles.
const BITWISE_OR: u8 = 1;
/// Precedence of `<`, `>`, `<=`, `>=`, `instanceof` and `in`.
const RELATIONAL: u8 = 5;
/// Precedence of `<<`, `>>` and `>>>`.
const SHIFT: u8 = 6;
/// Precedence of `*`, `/` and `%`, the highest level this parser handles.
const MULTIPLICATIVE: u8 = 8;

/// Returns the precedence and the operation of a binary operator token.
///
/// `in` only counts as an operator where the grammar has the `[+In]`
/// parameter.
fn binary_operator(kind: &TokenKind, allow_in: AllowIn) -> Option<(u8, BinaryOp)> {
    let precedence = match *kind {
        TokenKind::Punctuator(op) => match op {
            Punctuator::Or => 1,
            Punctuator::Xor => 2,
            Punctuator::And => 3,
            Punctuator::Eq | Punctuator::NotEq | Punctuator::StrictEq | Punctuator::StrictNotEq => {
                4
            }
            Punctuator::LessThan
            | Punctuator::GreaterThan
            | Punctuator::LessThanOrEq
            | Punctuator::GreaterThanOrEq => RELATIONAL,
            Punctuator::LeftSh | Punctuator::RightSh | Punctuator::URightSh => SHIFT,
            Punctuator::Add | Punctuator::Sub => 7,
            Punctuator::Mul | Punctuator::Div | Punctuator::Mod => MULTIPLICATIVE,
            _ => return None,
        },
        TokenKind::Keyword((Keyword::InstanceOf, false)) => RELATIONAL,
        TokenKind::Keyword((Keyword::In, false)) if allow_in.0 => RELATIONAL,
        _ => return None,
    };
    let op = match *kind {
        TokenKind::Punctuator(op) => op.as_binary_op(),
        TokenKind::Keyword((keyword, _)) => keyword.as_binary_op(),
        _ => None,
    };
    Some((precedence, op.expect("Could not get binary operation.")))
}

/// Returns `true` if a token of this kind may continue an expression from
/// `||` down to `*`, `/` and `%` after its first operand.
///
/// It may return `true` for a token that the parsers then reject, but never
/// `false` for a token that they would read.
fn may_continue_short_circuit(kind: &TokenKind) -> bool {
    match *kind {
        TokenKind::Punctuator(op) => matches!(
            op,
            Punctuator::BoolAnd
                | Punctuator::BoolOr
                | Punctuator::Coalesce
                | Punctuator::Or
                | Punctuator::Xor
                | Punctuator::And
                | Punctuator::Eq
                | Punctuator::NotEq
                | Punctuator::StrictEq
                | Punctuator::StrictNotEq
                | Punctuator::LessThan
                | Punctuator::GreaterThan
                | Punctuator::LessThanOrEq
                | Punctuator::GreaterThanOrEq
                | Punctuator::LeftSh
                | Punctuator::RightSh
                | Punctuator::URightSh
                | Punctuator::Add
                | Punctuator::Sub
                | Punctuator::Mul
                | Punctuator::Div
                | Punctuator::Mod
        ),
        TokenKind::Keyword((Keyword::InstanceOf | Keyword::In, _)) => true,
        _ => false,
    }
}

impl ShortCircuitExpression {
    /// Parses a `ShortCircuitExpression` the same way as [`TokenParser::parse`].
    ///
    /// Most operands are not followed by a binary or logical operator. For
    /// those, this parses the operand and returns it without entering the
    /// loops of [`BitwiseORExpression`] and of this parser.
    fn parse_operand_first<R: ReadChar>(
        self,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<FormalParameterListOrExpression> {
        // `#x in y` is only parsed by `BitwiseORExpression`.
        if self.allow_in.0
            && cursor
                .peek(0, interner)?
                .is_some_and(|tok| matches!(tok.kind(), TokenKind::PrivateIdentifier(_)))
        {
            return self.parse(cursor, interner);
        }

        cursor.set_goal(InputElement::Div);
        let operand = ExponentiationExpression::new(self.allow_yield, self.allow_await)
            .parse(cursor, interner)?;
        let FormalParameterListOrExpression::Expression(operand) = operand else {
            return Ok(operand);
        };
        if !cursor
            .peek(0, interner)?
            .is_some_and(|tok| may_continue_short_circuit(tok.kind()))
        {
            return Ok(operand.into());
        }
        let lhs = BitwiseORExpression::new(self.allow_in, self.allow_yield, self.allow_await)
            .parse_rest(BITWISE_OR, MULTIPLICATIVE, operand, cursor, interner)?;
        self.parse_rest(lhs, cursor, interner).map(Into::into)
    }
}

impl BitwiseORExpression {
    /// Creates a new `BitwiseORExpression` parser.
    pub(super) fn new<I, Y, A>(allow_in: I, allow_yield: Y, allow_await: A) -> Self
    where
        I: Into<AllowIn>,
        Y: Into<AllowYield>,
        A: Into<AllowAwait>,
    {
        Self {
            allow_in: allow_in.into(),
            allow_yield: allow_yield.into(),
            allow_await: allow_await.into(),
        }
    }

    /// Parses operators of precedence `min_precedence` and higher.
    ///
    /// The loop takes an operator only if its precedence is at most the
    /// precedence of the operator it took before, as one level of the
    /// specification's grammar would. A higher one can only be left over when
    /// `#x in y` ended a relational expression early, and the grammar does not
    /// allow it there.
    fn parse_from<R: ReadChar>(
        self,
        min_precedence: u8,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<FormalParameterListOrExpression> {
        let mut max_precedence = MULTIPLICATIVE;

        // A relational expression starts here. Only there can it be `#x in y`.
        let private_in = if min_precedence <= RELATIONAL && self.allow_in.0 {
            self.parse_private_in(cursor, interner)?
        } else {
            None
        };

        let lhs = if let Some(private_in) = private_in {
            // `#x in y` is a whole relational expression. No relational
            // operator may follow it.
            max_precedence = RELATIONAL - 1;
            private_in
        } else {
            // A multiplicative expression starts here, unless the operand
            // follows `*`, `/` or `%`.
            if min_precedence <= MULTIPLICATIVE {
                cursor.set_goal(InputElement::Div);
            }
            let lhs = ExponentiationExpression::new(self.allow_yield, self.allow_await)
                .parse(cursor, interner)?;
            let FormalParameterListOrExpression::Expression(lhs) = lhs else {
                return Ok(lhs);
            };
            lhs
        };

        self.parse_rest(min_precedence, max_precedence, lhs, cursor, interner)
            .map(Into::into)
    }

    /// Parses the operators of precedence `min_precedence` to `max_precedence`
    /// that follow `lhs`, the first operand of the expression.
    fn parse_rest<R: ReadChar>(
        self,
        min_precedence: u8,
        mut max_precedence: u8,
        mut lhs: ast::Expression,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<ast::Expression> {
        let mut chain_length = 0;
        while let Some(tok) = cursor.peek(0, interner)? {
            if let TokenKind::Keyword((Keyword::InstanceOf | Keyword::In, true)) = tok.kind() {
                // Only a relational expression reads `in` and `instanceof`.
                if min_precedence <= RELATIONAL && RELATIONAL <= max_precedence {
                    return Err(Error::general(
                        "Keyword must not contain escaped characters",
                        tok.span().start(),
                    ));
                }
                break;
            }
            let Some((precedence, op)) = binary_operator(tok.kind(), self.allow_in) else {
                break;
            };
            if precedence < min_precedence || precedence > max_precedence {
                break;
            }
            cursor.advance(interner);
            chain_length += 1;
            cursor.check_chain(chain_length)?;
            let operands = cursor.take_operands();
            let rhs = self
                .parse_from(precedence + 1, cursor, interner)?
                .try_into_expression()?;
            cursor.fold_operand(operands);
            lhs = Binary::new(op, lhs, rhs).into();
            max_precedence = precedence;
        }

        if chain_length != 0 {
            cursor.add_chain(chain_length);
        }
        Ok(lhs)
    }

    /// Parses `#x in y` if the next two tokens are `#x` and `in`.
    fn parse_private_in<R: ReadChar>(
        self,
        cursor: &mut Cursor<R>,
        interner: &mut Interner,
    ) -> ParseResult<Option<ast::Expression>> {
        let token = cursor.peek(0, interner).or_abrupt()?;
        let TokenKind::PrivateIdentifier(identifier) = token.kind() else {
            return Ok(None);
        };
        let identifier = *identifier;
        let identifier_span = token.span();
        let token = cursor.peek(1, interner).or_abrupt()?;
        match token.kind() {
            TokenKind::Keyword((Keyword::In, true)) => Err(Error::general(
                "Keyword must not contain escaped characters",
                token.span().start(),
            )),
            TokenKind::Keyword((Keyword::In, false)) => {
                cursor.advance(interner);
                cursor.advance(interner);

                let rhs = self
                    .parse_from(SHIFT, cursor, interner)?
                    .try_into_expression()?;

                Ok(Some(
                    BinaryInPrivate::new(PrivateName::new(identifier, identifier_span), rhs).into(),
                ))
            }
            _ => Ok(None),
        }
    }
}

impl<R> TokenParser<R> for BitwiseORExpression
where
    R: ReadChar,
{
    type Output = FormalParameterListOrExpression;

    fn parse(self, cursor: &mut Cursor<R>, interner: &mut Interner) -> ParseResult<Self::Output> {
        self.parse_from(BITWISE_OR, cursor, interner)
    }
}

/// Returns an error if `arguments` or `eval` are used as identifier in strict mode.
fn check_strict_arguments_or_eval(ident: Identifier, position: Position) -> ParseResult<()> {
    match ident.sym() {
        Sym::ARGUMENTS => Err(Error::general(
            "unexpected identifier `arguments` in strict mode",
            position,
        )),
        Sym::EVAL => Err(Error::general(
            "unexpected identifier `eval` in strict mode",
            position,
        )),
        _ => Ok(()),
    }
}

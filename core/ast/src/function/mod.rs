//! This module contains Function and Class AST nodes.
//!
//! ECMAScript defines multiple types of functions and classes.
//! They are split into different AST nodes to reduce ambiguity and to make the AST more readable.
//!
//! - Functions:
//!   - [`FunctionDeclaration`]
//!   - [`FunctionExpression`]
//! - Async functions:
//!   - [`AsyncFunctionDeclaration`]
//!   - [`AsyncFunctionExpression`]
//! - Generators
//!   - [`GeneratorDeclaration`]
//!   - [`GeneratorExpression`]
//! - Async Generators
//!   - [`AsyncGeneratorDeclaration`]
//!   - [`AsyncGeneratorExpression`]
//! - Arrow Functions
//!   - [`ArrowFunction`]
//! - Async Arrow Functions
//!   - [`AsyncArrowFunction`]
//! - Classes
//!   - [`ClassDeclaration`]
//!   - [`ClassExpression`]

mod arrow_function;
mod async_arrow_function;
mod async_function;
mod async_generator;
mod class;
mod generator;
mod ordinary_function;
mod parameters;
pub(crate) mod skipped_body;

use std::{ops::ControlFlow, rc::Rc};

pub use arrow_function::ArrowFunction;
pub use async_arrow_function::AsyncArrowFunction;
pub use async_function::{AsyncFunctionDeclaration, AsyncFunctionExpression};
pub use async_generator::{AsyncGeneratorDeclaration, AsyncGeneratorExpression};
use boa_interner::{Interner, ToIndentedString};
pub use class::{
    ClassDeclaration, ClassElement, ClassElementName, ClassExpression, ClassFieldDefinition,
    ClassMethodDefinition, PrivateFieldDefinition, PrivateName, StaticBlockBody,
};
pub use generator::{GeneratorDeclaration, GeneratorExpression};
pub use ordinary_function::{FunctionDeclaration, FunctionExpression};
pub use parameters::{FormalParameter, FormalParameterList, FormalParameterListFlags};
pub use skipped_body::{LateAnalysis, LazyParse, SkippedBodyFlags, SkippedFunctionBody};

use crate::{
    LinearPosition, Span, Spanned, StatementList, StatementListItem,
    visitor::{VisitWith, Visitor, VisitorMut},
};

/// A Function body.
///
/// Since `Script` and `FunctionBody` have the same semantics, this is currently
/// only an alias of the former.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#prod-FunctionBody
///
/// Cloning a body shares its statements instead of copying them, so a
/// compiler can keep the body of a function it compiles later.
///
/// A body can also be [skipped](SkippedFunctionBody): the parser found where it
/// ends without building its statements, and parses it when the function is
/// first called. A skipped body has no statements, so [`Self::statements`] and
/// [`Self::statement_list`] panic on it. Every pass over the AST that needs the
/// statements checks [`Self::skipped`] first.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct FunctionBody {
    contents: BodyContents,
    span: Span,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
enum BodyContents {
    Parsed(Rc<StatementList>),
    Skipped(Rc<SkippedFunctionBody>),
}

#[cfg(feature = "arbitrary")]
impl<'a> arbitrary::Arbitrary<'a> for FunctionBody {
    fn arbitrary(u: &mut arbitrary::Unstructured<'a>) -> arbitrary::Result<Self> {
        Ok(Self::new(StatementList::arbitrary(u)?, Span::arbitrary(u)?))
    }
}

impl FunctionBody {
    /// Creates a new `FunctionBody` AST node.
    #[inline]
    #[must_use]
    pub fn new(statements: StatementList, span: Span) -> Self {
        Self {
            contents: BodyContents::Parsed(Rc::new(statements)),
            span,
        }
    }

    /// Creates a body that the parser skipped.
    #[inline]
    #[must_use]
    pub fn new_skipped(skipped: SkippedFunctionBody) -> Self {
        let span = Span::new(skipped.start.position(), skipped.end.position());
        Self {
            contents: BodyContents::Skipped(Rc::new(skipped)),
            span,
        }
    }

    /// Returns the skipped body, if the parser skipped this body.
    #[inline]
    #[must_use]
    pub fn skipped(&self) -> Option<&SkippedFunctionBody> {
        match &self.contents {
            BodyContents::Parsed(_) => None,
            BodyContents::Skipped(skipped) => Some(skipped),
        }
    }

    /// Returns `true` if the parser skipped this body.
    #[inline]
    #[must_use]
    pub fn is_skipped(&self) -> bool {
        matches!(self.contents, BodyContents::Skipped(_))
    }

    /// Returns the skipped body mutably, if the parser skipped this body.
    pub(crate) fn skipped_mut(&mut self) -> Option<&mut SkippedFunctionBody> {
        match &mut self.contents {
            BodyContents::Parsed(_) => None,
            BodyContents::Skipped(skipped) => Some(Rc::make_mut(skipped)),
        }
    }

    /// Gets the list of statements.
    ///
    /// # Panics
    ///
    /// Panics if the body was skipped.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn statements(&self) -> &[StatementListItem] {
        self.statement_list().statements()
    }

    /// Gets the statement list.
    ///
    /// # Panics
    ///
    /// Panics if the body was skipped.
    #[inline]
    #[must_use]
    #[track_caller]
    pub fn statement_list(&self) -> &StatementList {
        match &self.contents {
            BodyContents::Parsed(statements) => statements,
            BodyContents::Skipped(_) => {
                panic!("a skipped function body has no statements until it is parsed")
            }
        }
    }

    /// Gets the statement list mutably.
    ///
    /// # Panics
    ///
    /// Panics if the body was skipped.
    #[track_caller]
    pub fn statement_list_mut(&mut self) -> &mut StatementList {
        match &mut self.contents {
            BodyContents::Parsed(statements) => Rc::make_mut(statements),
            BodyContents::Skipped(_) => {
                panic!("a skipped function body has no statements until it is parsed")
            }
        }
    }

    /// Get the strict mode.
    #[inline]
    #[must_use]
    pub fn strict(&self) -> bool {
        match &self.contents {
            BodyContents::Parsed(statements) => statements.strict(),
            BodyContents::Skipped(skipped) => skipped.flags.contains(SkippedBodyFlags::STRICT),
        }
    }

    /// Get end of linear position in source code.
    #[inline]
    #[must_use]
    pub fn linear_pos_end(&self) -> LinearPosition {
        match &self.contents {
            BodyContents::Parsed(statements) => statements.linear_pos_end(),
            BodyContents::Skipped(skipped) => skipped.end.linear_position(),
        }
    }

    /// Displays the body with its curly braces, like [`crate::block_to_string`].
    pub(crate) fn to_block_string(&self, interner: &Interner, indentation: usize) -> String {
        match &self.contents {
            BodyContents::Parsed(statements) => {
                crate::block_to_string(statements, interner, indentation)
            }
            BodyContents::Skipped(_) => format!(
                "{{\n{}/* parsed on the first call */\n{}}}",
                "    ".repeat(indentation + 1),
                "    ".repeat(indentation)
            ),
        }
    }
}

impl Spanned for FunctionBody {
    #[inline]
    fn span(&self) -> Span {
        self.span
    }
}

impl ToIndentedString for FunctionBody {
    fn to_indented_string(&self, interner: &Interner, indentation: usize) -> String {
        match &self.contents {
            BodyContents::Parsed(statements) => {
                statements.to_indented_string(interner, indentation)
            }
            BodyContents::Skipped(_) => format!(
                "{}/* parsed on the first call */\n",
                "    ".repeat(indentation)
            ),
        }
    }
}

impl VisitWith for FunctionBody {
    fn visit_with<'a, V>(&'a self, visitor: &mut V) -> ControlFlow<V::BreakTy>
    where
        V: Visitor<'a>,
    {
        match &self.contents {
            BodyContents::Parsed(statements) => {
                for statement in statements.statements() {
                    visitor.visit_statement_list_item(statement)?;
                }
                ControlFlow::Continue(())
            }
            BodyContents::Skipped(skipped) => visitor.visit_skipped_function_body(skipped),
        }
    }

    fn visit_with_mut<'a, V>(&'a mut self, visitor: &mut V) -> ControlFlow<V::BreakTy>
    where
        V: VisitorMut<'a>,
    {
        // The statements are only shared once a compiler keeps the body, after
        // every pass that changes the AST, so this does not copy them.
        match &mut self.contents {
            BodyContents::Parsed(statements) => {
                for statement in &mut *Rc::make_mut(statements).statements {
                    visitor.visit_statement_list_item_mut(statement)?;
                }
                ControlFlow::Continue(())
            }
            BodyContents::Skipped(skipped) => {
                visitor.visit_skipped_function_body_mut(Rc::make_mut(skipped))
            }
        }
    }
}

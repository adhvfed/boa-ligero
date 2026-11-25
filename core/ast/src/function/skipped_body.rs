//! A function body that the parser skipped.

use crate::{PositionGroup, expression::Identifier, scope::Scope};
use bitflags::bitflags;
use boa_interner::Sym;

bitflags! {
    /// What a skipped function body contains.
    ///
    /// Apart from [`Self::STRICT`], each flag may be set when the body does
    /// not need it, but is never missing when it does.
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct SkippedBodyFlags: u8 {
        /// The body starts with a `"use strict"` directive.
        const STRICT = 1 << 0;

        /// The body may call `eval` directly, nested functions included.
        const DIRECT_EVAL = 1 << 1;

        /// The body uses `this`, outside nested non-arrow functions.
        const THIS = 1 << 2;

        /// The body uses `super`, outside nested non-arrow functions.
        const SUPER = 1 << 3;

        /// The body uses `new.target`, outside nested non-arrow functions.
        const NEW_TARGET = 1 << 4;

        /// The body uses `arguments`, outside nested non-arrow functions.
        const ARGUMENTS = 1 << 5;
    }
}

/// What parsing a skipped body later needs, besides its source text.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct LazyParse {
    /// `yield` is an operator in the body.
    pub allow_yield: bool,

    /// `await` is an operator in the body.
    pub allow_await: bool,

    /// The code around the body is strict.
    pub strict: bool,

    /// The body is in a module.
    pub module: bool,

    /// The identifier of the parser that skipped the body, which tells
    /// tagged templates of different scripts apart.
    pub parser_identifier: u32,

    /// The number of the first tagged template in the body. Tagged templates
    /// are numbered in source order, and a skipped body keeps its numbers.
    pub tagged_template_base: u32,

    /// The number of tagged templates in the body, as the scan counted them.
    pub tagged_templates: u32,
}

/// A function body that the parser skipped.
///
/// Most functions in a page's scripts are never called. For a nested
/// function that is not called at once, the parser only scans the body for
/// where it ends and for the names it may use from outer scopes, and parses
/// it when the function is first called.
///
/// The outer scope analysis treats every name in [`Self::identifiers`] as used
/// from inside the function, and every flag as used. Each of these is a
/// superset of what the parsed body uses, so the analysis of the parsed body
/// later finds every outer binding it uses already escaping.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub struct SkippedFunctionBody {
    pub(crate) start: PositionGroup,
    pub(crate) end: PositionGroup,
    identifiers: Box<[Sym]>,
    private_names: Box<[Sym]>,
    pub(crate) flags: SkippedBodyFlags,
    parse: LazyParse,

    /// The state of the scope analysis where the function is, saved by the
    /// outer analysis so that the analysis of the parsed body can start from
    /// the same state.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub(crate) analysis: LateAnalysis,
}

impl PartialEq for SkippedFunctionBody {
    fn eq(&self, other: &Self) -> bool {
        self.start == other.start
            && self.end == other.end
            && self.identifiers == other.identifiers
            && self.private_names == other.private_names
            && self.flags == other.flags
            && self.parse == other.parse
    }
}

impl SkippedFunctionBody {
    /// Creates a skipped body.
    ///
    /// `start` is the position of the `{`, `end` the position right after
    /// the `}`. `identifiers` and `private_names` must be sorted.
    #[must_use]
    pub fn new(
        start: PositionGroup,
        end: PositionGroup,
        identifiers: Box<[Sym]>,
        private_names: Box<[Sym]>,
        flags: SkippedBodyFlags,
        parse: LazyParse,
    ) -> Self {
        Self {
            start,
            end,
            identifiers,
            private_names,
            flags,
            parse,
            analysis: LateAnalysis::default(),
        }
    }

    /// The position of the `{` that starts the body.
    #[must_use]
    pub const fn start(&self) -> PositionGroup {
        self.start
    }

    /// The position right after the `}` that ends the body.
    #[must_use]
    pub const fn end(&self) -> PositionGroup {
        self.end
    }

    /// The names the body may use from outer scopes, sorted.
    ///
    /// This holds every identifier in the body except property names after
    /// `.`, so local names, labels and object keys are included too.
    #[must_use]
    pub fn identifiers(&self) -> &[Sym] {
        &self.identifiers
    }

    /// The private names such as `#x` that the body uses, sorted.
    ///
    /// The body declares no class, so each of them must be declared by a
    /// class around the function.
    #[must_use]
    pub fn private_names(&self) -> &[Sym] {
        &self.private_names
    }

    /// What the body contains.
    #[must_use]
    pub const fn flags(&self) -> SkippedBodyFlags {
        self.flags
    }

    /// What parsing the body later needs.
    #[must_use]
    pub const fn lazy_parse(&self) -> LazyParse {
        self.parse
    }

    /// Returns the saved state of the scope analysis where the function is.
    #[must_use]
    pub fn late_analysis(&self) -> &LateAnalysis {
        &self.analysis
    }
}

/// The state of the three scope analysis passes where a function with a
/// skipped body is. The analysis of the parsed body restarts each pass from
/// this state, see [`crate::scope_analyzer::analyze_late_function`].
#[derive(Clone, Debug, Default)]
pub struct LateAnalysis {
    /// The binding collector's state.
    pub(crate) collect: Option<LateCollect>,
    /// The binding escape analyzer's state.
    pub(crate) escapes: Option<LateEscapes>,
    /// The scope index of the code around the function.
    pub(crate) index: Option<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct LateCollect {
    pub(crate) scope: Scope,
    pub(crate) this_scope: Scope,
    pub(crate) strict: bool,
    pub(crate) eval: bool,
    pub(crate) name: Option<Identifier>,
    pub(crate) arrow: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct LateEscapes {
    pub(crate) scope: Scope,
    pub(crate) direct_eval: bool,
    pub(crate) with: bool,
}

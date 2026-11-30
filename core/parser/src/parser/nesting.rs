//! Limits on how deeply the parser nests its input.
//!
//! Every later step over the syntax tree (scope analysis, the optimizer, the
//! bytecode compiler, dropping the tree) walks it recursively. Without a limit,
//! a few kilobytes of `[[[[…` would make them use gigabytes of native stack.
//! The parser therefore keeps two measures and stops with
//! [`Error::nesting_too_deep`](crate::Error) when either one goes over its
//! limit:
//!
//! - **Nesting depth** counts the grammar rules that are active on the native
//!   stack at the same time. It bounds the memory the parser itself uses.
//! - **Tree height** counts the nodes on the longest path from the root of a
//!   subtree to a leaf. It also counts the nodes that the parser builds in
//!   loops (`1+1+1…`, `a.b.c…`, `f()()()…`). Those need no native stack while
//!   parsing, but they make the tree as deep as the chain is long.
//!
//! The height of a tree is only known when its last node exists. The parser
//! therefore tracks, for the constructs it is building, the largest height of
//! their finished children, and adds the nodes of the construct on top of it.
//! This makes the measure follow every path through the tree, however many
//! kinds of nesting that path mixes.

/// The most grammar rules that can be nested inside each other, such as
/// `((((x))))` or `[[[[x]]]]`. A source text that nests deeper is a
/// `RangeError`.
///
/// A level of nesting holds a few nodes of the tree. Chains that the grammar makes with one
/// recursive call for each part, like `else if`, `a||b||c`, `c?x:c?x:y` and `a=b=c`, use less
/// native stack for each part than parentheses do, so each part counts as half a level. The parser uses about 8 `KiB` of native
/// stack for each level in an optimized build, so the limit makes it use about 40 `MiB`.
pub const MAX_NESTING_DEPTH: u32 = 5_000;

/// The most nodes on one path from a node to its deepest descendant. A flat
/// chain like `1+1+1+…` counts one for each operator. A source text with a
/// taller tree is a `RangeError`.
///
/// Generated code has concatenations and `else if` chains with thousands of parts, so this
/// is higher than what nested source needs.
pub const MAX_TREE_HEIGHT: u32 = 10_000;

/// The cost of a level of nesting that uses the most native stack, like a pair of parentheses.
pub(super) const HEAVY_COST: u32 = 2;

/// The cost of a level of a chain that the grammar makes with recursive calls.
pub(super) const LIGHT_COST: u32 = 1;

/// The most cost that the open levels can have in total.
const MAX_NESTING_COST: u32 = MAX_NESTING_DEPTH * HEAVY_COST;

/// What the parser keeps to enforce [`MAX_NESTING_DEPTH`] and
/// [`MAX_TREE_HEIGHT`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Nesting {
    /// The cost of the grammar rules that are active, see [`MAX_NESTING_DEPTH`].
    depth: u32,

    /// The largest height among the finished nodes that the rule being parsed
    /// has built so far, not counting the nodes of other rules that wait for it.
    height: u32,

    /// Whether the next level counts as half, see [`Self::mark_light`].
    light: bool,
}

impl Nesting {
    /// Makes the next level of nesting count as half.
    #[inline]
    pub(super) const fn mark_light(&mut self) {
        self.light = true;
    }

    /// Whether the next level counts as half. The mark is for one level only.
    #[inline]
    pub(super) const fn take_light(&mut self) -> bool {
        std::mem::replace(&mut self.light, false)
    }

    /// Enters one more level of nested grammar rules, which costs `cost`.
    ///
    /// Returns `false` if that is too deep.
    #[inline]
    #[must_use]
    pub(super) const fn enter(&mut self, cost: u32) -> bool {
        self.depth += cost;
        self.depth <= MAX_NESTING_COST
    }

    /// Leaves a level that [`Self::enter`] entered.
    #[inline]
    pub(super) const fn leave(&mut self, cost: u32) {
        self.depth -= cost;
    }

    /// Takes the height of the nodes that the current rule has finished, and
    /// starts counting again from zero. Hand the result to [`Self::fold`].
    #[inline]
    pub(super) const fn take(&mut self) -> u32 {
        std::mem::replace(&mut self.height, 0)
    }

    /// Adds the height that [`Self::take`] returned back, as the height of
    /// another child.
    #[inline]
    pub(super) const fn fold(&mut self, taken: u32) {
        if taken > self.height {
            self.height = taken;
        }
    }

    /// Finishes a node whose children are the nodes finished since
    /// [`Self::take`] returned `taken`.
    ///
    /// Returns `false` if the node is too tall.
    #[inline]
    #[must_use]
    pub(super) const fn finish_node(&mut self, taken: u32) -> bool {
        let height = self.height + 1;
        self.height = if height > taken { height } else { taken };
        height <= MAX_TREE_HEIGHT
    }

    /// Whether a chain of `length` nodes fits on top of the finished nodes.
    #[inline]
    #[must_use]
    pub(super) const fn fits_chain(self, length: u32) -> bool {
        self.height + length <= MAX_TREE_HEIGHT
    }

    /// Puts a chain of `length` nodes on top of the finished nodes.
    #[inline]
    pub(super) const fn add_chain(&mut self, length: u32) {
        self.height += length;
    }
}

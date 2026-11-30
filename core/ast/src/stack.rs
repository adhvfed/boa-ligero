//! Growing the native stack for code that follows the nesting of a syntax tree.
//!
//! Source text can nest many levels deep, and every pass over the tree
//! recurses once for each level. Such a pass calls [`maybe_grow`] where it
//! recurses, so that it continues on a new native stack segment when the
//! current one is nearly used up.

/// Grow the native stack when less than this much remains.
///
/// This must be more than the stack that the code uses between two calls to
/// [`maybe_grow`], or the stack could run out before the next call.
pub const RED_ZONE: usize = 1024 * 1024;

/// The size of a new native stack segment. The operating system only commits
/// the memory that is used.
pub const SEGMENT_SIZE: usize = 8 * 1024 * 1024;

/// Runs `f` on a native stack that has at least [`RED_ZONE`] bytes left,
/// growing the stack by [`SEGMENT_SIZE`] bytes when needed.
#[inline]
pub fn maybe_grow<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(RED_ZONE, SEGMENT_SIZE, f)
}

/// Grow the native stack when less than this much remains, for code that
/// recurses over a whole subtree of a syntax tree without calling
/// [`maybe_grow`] at each level, such as the `Drop` and `Clone` code that
/// Rust generates.
///
/// The parser rejects trees that are taller than the size that this much
/// stack fits. The stack that such code needs for the tallest tree is about
/// 400 bytes for each level of height.
pub const DEEP_RED_ZONE: usize = 4 * 1024 * 1024;

/// The size of a new native stack segment for [`maybe_grow_deep`].
pub const DEEP_SEGMENT_SIZE: usize = 16 * 1024 * 1024;

/// Runs `f` on a native stack that has at least [`DEEP_RED_ZONE`] bytes left,
/// growing the stack by [`DEEP_SEGMENT_SIZE`] bytes when needed.
///
/// Use this where code starts to recurse over a subtree of unknown height.
#[inline]
pub fn maybe_grow_deep<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(DEEP_RED_ZONE, DEEP_SEGMENT_SIZE, f)
}

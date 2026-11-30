//! Growing the native stack for code that follows the nesting of a syntax tree.
//!
//! Source text can nest many levels deep, and every pass over the tree
//! recurses once for each level. Such a pass calls [`maybe_grow`] where it
//! recurses, so that it continues on a new native stack segment when the
//! current one is nearly used up.

use std::cell::Cell;

/// Grow the native stack when less than this much remains.
///
/// This must be more than the stack that the code uses between two calls to
/// [`maybe_grow`], or the stack could run out before the next call.
pub const RED_ZONE: usize = 1024 * 1024;

/// The size of a new native stack segment. The operating system only commits
/// the memory that is used.
pub const SEGMENT_SIZE: usize = 8 * 1024 * 1024;

/// Grow the native stack when less than this much remains, for code that
/// recurses over a whole subtree of a syntax tree without calling
/// [`maybe_grow`] at each level, such as the `Drop` code that Rust generates.
///
/// The parser rejects trees that are taller than the size that this much
/// stack fits. The stack that such code needs for the tallest tree is about
/// 400 bytes for each level of height.
pub const DEEP_RED_ZONE: usize = 4 * 1024 * 1024;

/// The size of a new native stack segment for [`maybe_grow_deep`].
pub const DEEP_SEGMENT_SIZE: usize = 16 * 1024 * 1024;

thread_local! {
    /// The addresses `(low, high)` of the native stack segment that the thread is on, as far
    /// as the thread knows. Inside this range, `low` is the lowest address that the segment
    /// can use. `(0, 0)` means that the thread has not measured its stack yet.
    ///
    /// Asking the system how much stack remains costs much more than reading this cell, and
    /// the passes over a tree ask once for each node.
    static SEGMENT: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// An address on the native stack of the caller.
#[inline(always)]
#[allow(clippy::inline_always)]
fn stack_address() -> usize {
    let marker = 0_u8;
    std::hint::black_box(&raw const marker) as usize
}

/// Runs `f` on a native stack that has at least [`RED_ZONE`] bytes left,
/// growing the stack by [`SEGMENT_SIZE`] bytes when needed.
#[inline]
pub fn maybe_grow<R>(f: impl FnOnce() -> R) -> R {
    maybe_grow_with(RED_ZONE, SEGMENT_SIZE, f)
}

/// Runs `f` on a native stack that has at least [`DEEP_RED_ZONE`] bytes left,
/// growing the stack by [`DEEP_SEGMENT_SIZE`] bytes when needed.
///
/// Use this where code starts to recurse over a subtree of unknown height.
#[inline]
pub fn maybe_grow_deep<R>(f: impl FnOnce() -> R) -> R {
    maybe_grow_with(DEEP_RED_ZONE, DEEP_SEGMENT_SIZE, f)
}

#[inline(always)]
#[allow(clippy::inline_always)]
fn maybe_grow_with<R>(red_zone: usize, segment_size: usize, f: impl FnOnce() -> R) -> R {
    let address = stack_address();
    let (low, high) = SEGMENT.with(Cell::get);
    if low < address && address <= high && address - low >= red_zone {
        f()
    } else {
        measure_or_grow(red_zone, segment_size, f)
    }
}

/// Puts back the segment that the thread was on, also when the code unwinds.
struct Restore((usize, usize));

impl Drop for Restore {
    fn drop(&mut self) {
        SEGMENT.with(|segment| segment.set(self.0));
    }
}

#[cold]
#[inline(never)]
fn measure_or_grow<R>(red_zone: usize, segment_size: usize, f: impl FnOnce() -> R) -> R {
    let address = stack_address();
    match stacker::remaining_stack() {
        Some(remaining) if remaining >= red_zone => {
            let low = address - remaining;
            SEGMENT.with(|segment| {
                let (known_low, known_high) = segment.get();
                segment.set(if known_low == low {
                    (low, known_high.max(address))
                } else {
                    (low, address)
                });
            });
            f()
        }
        _ => {
            let _restore = Restore(SEGMENT.with(Cell::get));
            stacker::grow(segment_size, || {
                let address = stack_address();
                let segment = stacker::remaining_stack()
                    .map_or((0, 0), |remaining| (address - remaining, address));
                SEGMENT.with(|cell| cell.set(segment));
                f()
            })
        }
    }
}

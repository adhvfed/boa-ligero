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
/// The parser rejects trees that are taller than 10,000 nodes. Dropping such a tree used at
/// most 1.9 `MiB` of stack in a build without optimizations, so this is more than three times
/// the stack that it needs.
pub const DEEP_RED_ZONE: usize = 6 * 1024 * 1024;

/// The size of a new native stack segment for [`maybe_grow_deep`].
pub const DEEP_SEGMENT_SIZE: usize = 16 * 1024 * 1024;

/// Stack at the low end of the native stack that is not counted as free, for the guard page and
/// for the stack that the system maps when it is first used.
const GUARD: usize = 64 * 1024;

thread_local! {
    /// The addresses `(low, high)` of the native stack that the thread started with. `(0, 0)`
    /// means that they are not known.
    ///
    /// Asking the system how much stack remains costs much more than reading this cell, and
    /// the passes over a tree ask once for each node. Only the stack of the thread is cached.
    /// The segments that [`stacker`] makes live at other addresses, and a stale range for a
    /// segment that was freed could count as free stack, so code that runs on a segment
    /// always asks [`stacker`].
    static NATIVE_STACK: Cell<(usize, usize)> = const { Cell::new((0, 0)) };

    /// Whether [`NATIVE_STACK`] was looked up.
    static LOOKED_UP: Cell<bool> = const { Cell::new(false) };
}

/// The addresses `(low, high)` of the stack of the current thread, if the system tells them.
fn lookup_native_stack() -> Option<(usize, usize)> {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: These functions only read the properties of the calling thread.
        let (top, size) = unsafe {
            let thread = libc::pthread_self();
            (
                libc::pthread_get_stackaddr_np(thread) as usize,
                libc::pthread_get_stacksize_np(thread),
            )
        };
        (top > size).then(|| (top - size, top))
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: The attribute is initialized by `pthread_getattr_np` before it is read and
        // destroyed after, and the functions only read the properties of the calling thread.
        unsafe {
            let mut attributes: libc::pthread_attr_t = std::mem::zeroed();
            if libc::pthread_getattr_np(libc::pthread_self(), &raw mut attributes) != 0 {
                return None;
            }
            let mut base: *mut libc::c_void = std::ptr::null_mut();
            let mut size: libc::size_t = 0;
            let result =
                libc::pthread_attr_getstack(&raw const attributes, &raw mut base, &raw mut size);
            libc::pthread_attr_destroy(&raw mut attributes);
            (result == 0 && !base.is_null()).then(|| (base as usize, base as usize + size))
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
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
    let (low, high) = NATIVE_STACK.with(Cell::get);
    // The stack of the thread has its lowest address at `low`, so the stack that remains is
    // the distance to it.
    if low < address && address <= high && address - low >= red_zone {
        f()
    } else {
        grow_or_look_up(red_zone, segment_size, f)
    }
}

#[cold]
#[inline(never)]
fn grow_or_look_up<R>(red_zone: usize, segment_size: usize, f: impl FnOnce() -> R) -> R {
    if !LOOKED_UP.with(Cell::get) {
        LOOKED_UP.with(|looked_up| looked_up.set(true));
        // The range is of the thread, whatever stack this call is on.
        if let Some((low, high)) = lookup_native_stack() {
            NATIVE_STACK.with(|native| native.set((low + GUARD, high)));
        }
    }
    stacker::maybe_grow(red_zone, segment_size, f)
}

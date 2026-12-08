use std::{
    any::TypeId,
    borrow::{Cow, ToOwned},
    cell::{Cell, OnceCell},
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque},
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    num::{
        NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize, NonZeroU8,
        NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize,
    },
    path::{Path, PathBuf},
    ptr::NonNull,
    rc::Rc,
    sync::atomic,
    time::{Instant, SystemTime},
};

use crate::GcErasedPointer;

/// A stack used to trace [`crate::Gc<T>`] non-recursively.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct Tracer {
    stack: Vec<GcErasedPointer>,
    marked_count: usize,
    mark_bit: u32,
}

/// Register-resident write cursor into [`Tracer`]'s mark stack.
///
/// Keeps the backing buffer pointer, current length, and active mark epoch bit in local variables
/// across a batch of unchecked enqueues so LLVM does not reload the buffer pointer or store
/// `stack.len` after every pushed edge, writing `stack.len` back once when finished.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
pub struct MarkCursor<'a> {
    tracer: &'a mut Tracer,
    ptr: *mut GcErasedPointer,
    len: usize,
    mark_bit: u32,
}

impl MarkCursor<'_> {
    /// Marks `gc`'s box if unmarked and pushes it onto the mark stack without a capacity check.
    ///
    /// # Safety
    ///
    /// The caller must ensure `self.len < self.tracer.stack.capacity()` before calling this method.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_gc_unchecked<T: Trace + ?Sized>(&mut self, gc: &crate::Gc<T>) {
        let node = gc.as_erased_pointer();
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        if node_ref.header.raw_non_root_count() != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            debug_assert!(self.len < self.tracer.stack.capacity());
            // SAFETY: Caller guarantees `self.len < capacity`.
            unsafe {
                self.ptr.add(self.len).write(node);
            }
            self.len += 1;
        }
    }

    /// Commits the updated mark-stack length back to the owning [`Tracer`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn finish(self) {
        // SAFETY: Every slot in `..self.len` was initialized and `self.len <= capacity`.
        unsafe { self.tracer.stack.set_len(self.len) };
    }
}

impl Tracer {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::new(),
            marked_count: 0,
            mark_bit: crate::internals::MARK_A,
        }
    }

    pub(crate) fn from_vec(mut stack: Vec<GcErasedPointer>, mark_bit: u32) -> Self {
        stack.clear();
        Self {
            stack,
            marked_count: 0,
            mark_bit,
        }
    }

    #[inline]
    pub(crate) const fn mark_bit(&self) -> u32 {
        self.mark_bit
    }

    pub(crate) fn into_vec(self) -> Vec<GcErasedPointer> {
        self.stack
    }

    pub(crate) fn take_stack(&mut self) -> Vec<GcErasedPointer> {
        debug_assert_eq!(self.stack.len(), 0);
        std::mem::take(&mut self.stack)
    }

    pub(crate) fn restore_stack(&mut self, mut stack: Vec<GcErasedPointer>) {
        stack.clear();
        self.stack = stack;
    }

    #[inline]
    pub(crate) fn reset_marked_count(&mut self) {
        self.marked_count = 0;
    }

    #[inline]
    pub(crate) fn marked_count(&self) -> usize {
        self.marked_count
    }

    #[cold]
    #[inline(never)]
    fn push_slow(&mut self, node: GcErasedPointer) {
        self.stack.push(node);
    }

    /// Returns how many additional nodes can be enqueued without reallocating the mark stack.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn remaining_capacity(&self) -> usize {
        self.stack.capacity() - self.stack.len()
    }

    /// Ensures the mark stack can hold at least `additional` more nodes without reallocating.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    pub fn reserve(&mut self, additional: usize) {
        self.stack.reserve(additional);
    }

    /// Opens a register-resident write cursor into the mark stack for batch unchecked enqueues.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn unchecked_cursor(&mut self) -> MarkCursor<'_> {
        let ptr = self.stack.as_mut_ptr();
        let len = self.stack.len();
        let mark_bit = self.mark_bit;
        MarkCursor {
            tracer: self,
            ptr,
            len,
            mark_bit,
        }
    }

    /// Marks `gc`'s box if unmarked and pushes it onto the mark stack without a capacity check.
    ///
    /// # Safety
    ///
    /// The caller must ensure `self.remaining_capacity() >= 1` before calling this method.
    #[doc(hidden)]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub unsafe fn enqueue_gc_unchecked<T: Trace + ?Sized>(&mut self, gc: &crate::Gc<T>) {
        let node = gc.as_erased_pointer();
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        if node_ref.header.raw_non_root_count() != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            let len = self.stack.len();
            debug_assert!(len < self.stack.capacity());
            // SAFETY: Caller guarantees `len < capacity`.
            unsafe {
                self.stack.as_mut_ptr().add(len).write(node);
                self.stack.set_len(len + 1);
            }
        }
    }

    #[inline]
    pub(crate) fn enqueue(&mut self, node: GcErasedPointer) {
        // SAFETY: All enqueued nodes are live GC boxes belonging to the current heap.
        let node_ref = unsafe { node.as_ref() };
        if node_ref.header.raw_non_root_count() != self.mark_bit {
            node_ref.header.mark_and_reset_with(self.mark_bit);
            let len = self.stack.len();
            if len < self.stack.capacity() {
                // SAFETY: `len < capacity`, so the slot is within the allocated buffer.
                unsafe {
                    self.stack.as_mut_ptr().add(len).write(node);
                    self.stack.set_len(len + 1);
                }
            } else {
                self.push_slow(node);
            }
        }
    }

    /// Marks `node` directly and traces its descendants without pushing `node` itself onto the
    /// work stack. Returns `true` if tracing `node` discovered and marked any other node.
    ///
    /// # Safety
    ///
    /// `node` must point to a valid, unmarked GC box belonging to the current heap.
    #[inline]
    pub(crate) unsafe fn trace_single_root(&mut self, node: GcErasedPointer) -> bool {
        debug_assert!(self.is_empty());
        // SAFETY: Caller guarantees `node` is a valid, unmarked GC box.
        let node_ref = unsafe { node.as_ref() };
        node_ref.header.mark_and_reset_with(self.mark_bit);
        self.marked_count += 1;
        let before = self.marked_count;
        let trace_fn = node_ref.trace_fn();
        // SAFETY: `trace_fn` comes from `node`'s own vtable.
        unsafe { trace_fn(node, self) };
        if self.is_empty() {
            return false;
        }
        // SAFETY: All pointers enqueued by `trace_fn` are valid live GC boxes.
        unsafe { self.trace_until_empty() };
        self.marked_count > before
    }

    /// Traces through all queued nodes until the stack is empty.
    ///
    /// # Safety
    ///
    /// All pointers inside the stack must point to valid memory.
    pub(crate) unsafe fn trace_until_empty(&mut self) {
        let mut count = 0usize;
        let mut len = self.stack.len();
        while len > 0 {
            len -= 1;
            // SAFETY: `len` is in bounds of `self.stack`, and all queued pointers are valid.
            let node = unsafe {
                let ptr = self.stack.as_ptr();
                let node = *ptr.add(len);
                self.stack.set_len(len);
                if len > 0 {
                    let next = (*ptr.add(len - 1)).as_ptr().cast::<u8>();
                    crate::prefetch_read(next);
                    crate::prefetch_read(next.wrapping_add(64));
                    if len >= 3 {
                        crate::prefetch_read((*ptr.add(len - 3)).as_ptr());
                    }
                }
                node
            };
            count += 1;
            // SAFETY: The caller guarantees all queued pointers are valid.
            let trace_fn = unsafe { node.as_ref() }.trace_fn();

            // SAFETY: The function pointer is appropriate for this node type because we extract it from its VTable.
            // Additionally, the node pointer is valid per the caller's guarantee.
            unsafe { trace_fn(node, self) }
            len = self.stack.len();
        }
        self.marked_count += count;
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.stack.is_empty()
    }
}

/// Substitute for the [`Drop`] trait for garbage collected types.
pub trait Finalize {
    /// Cleanup logic for a type.
    fn finalize(&self) {}
}

/// The Trace trait, which needs to be implemented on garbage-collected objects.
///
/// # Safety
///
/// - An incorrect implementation of the trait can result in heap overflows, data corruption,
///   use-after-free, or Undefined Behaviour in general.
///
/// - Calling any of the functions marked as `unsafe` outside of the context of the garbage collector
///   can result in Undefined Behaviour.
pub unsafe trait Trace: Finalize {
    /// Whether running finalizers on this type or any contained field may run custom code
    /// capable of resurrecting an unreachable allocation.
    ///
    /// Defaults to `true` so unknown or derived types conservatively run the post-finalize
    /// resurrection pass.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn needs_finalize_resurrection_check() -> bool
    where
        Self: Sized,
    {
        true
    }

    /// Finalizes and drops `*this` during GC sweep (`!crate::finalizer_safe()`) when no
    /// unreachable object in the collection can resurrect.
    ///
    /// # Safety
    ///
    /// - `this` must point to a valid, initialized `Self` inside a `GcBox<Self>`.
    /// - Must be called at most once, only while `!crate::finalizer_safe()`, and `*this`
    ///   must not be read or dropped afterwards.
    #[doc(hidden)]
    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, _cascade: &crate::CascadeSink)
    where
        Self: Sized,
    {
        // SAFETY: Caller guarantees `this` points to an initialized `Self` during sweep
        // and will not be used or dropped afterwards.
        unsafe {
            Self::run_finalizer(&*this);
            std::ptr::drop_in_place(this);
        }
    }

    /// Finalizes and drops `*this` inside an extended arena `GcBox<Self>` whose trailing
    /// payload sits at `own_payload`, returning what remains of the slot.
    ///
    /// When `*this` still exclusively owned the [`crate::RawTrailingStorage`] lease at
    /// `own_payload`, an implementation can consume it without touching the trailing owner header
    /// word and return [`crate::DropStorage::Release`] directly. Otherwise it must release its
    /// own storage normally and return [`crate::release_dropped_head_from_payload`]`(own_payload)`.
    ///
    /// # Safety
    ///
    /// Same as [`Self::finalize_and_drop_in_sweep`]; additionally, `own_payload` must be the
    /// exact trailing payload address of `this`'s owning extended `GcBox<Self>`.
    #[doc(hidden)]
    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: NonNull<u8>,
        cascade: &crate::CascadeSink,
    ) -> crate::internals::DropStorage
    where
        Self: Sized,
    {
        // SAFETY: Forwarded to caller's contract.
        unsafe {
            Self::finalize_and_drop_in_sweep(this, cascade);
            crate::trailing::release_dropped_head_from_payload(own_payload)
        }
    }

    /// Marks all contained `Gc`s.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace(&self, tracer: &mut Tracer);

    /// Trace handles located in GC heap, and mark them as non root.
    ///
    /// # Safety
    ///
    /// See [`Trace`].
    unsafe fn trace_non_roots(&self);

    /// Runs [`Finalize::finalize`] on this object and all
    /// contained subobjects.
    fn run_finalizer(&self);
}

/// Utility macro to define an empty implementation of [`Trace`].
///
/// Use this for marking types as not containing any `Trace` types.
#[macro_export]
macro_rules! empty_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, _tracer: &mut $crate::Tracer) {}
        #[inline]
        unsafe fn trace_non_roots(&self) {}
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self)
        }
    };
}

/// Utility macro to manually implement [`Trace`] on a type.
///
/// You define a `this` parameter name and pass in a body, which should call `mark` on every
/// traceable element inside the body. The mark implementation will automatically delegate to the
/// correct method on the argument.
///
/// # Safety
///
/// Misusing the `mark` function may result in Undefined Behaviour.
#[macro_export]
macro_rules! custom_trace {
    ($this:ident, $marker:ident, $body:expr) => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            let mut $marker = |it: &dyn $crate::Trace| {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(it, tracer);
                }
            };
            let $this = self;
            $body
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(it);
                }
            }
            let $this = self;
            $body
        }
        #[inline]
        fn run_finalizer(&self) {
            fn $marker<T: $crate::Trace + ?Sized>(it: &T) {
                $crate::Trace::run_finalizer(it);
            }
            $crate::Finalize::finalize(self);
            let $this = self;
            $body
        }
    };
}

impl<T: ?Sized> Finalize for &'static T {}
// SAFETY: 'static references don't need to be traced, since they live indefinitely.
unsafe impl<T: ?Sized> Trace for &'static T {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }
    empty_trace!();
}

macro_rules! simple_empty_finalize_trace {
    ($($T:ty),*) => {
        $(
            impl Finalize for $T {}

            // SAFETY:
            // Primitive types and string types don't have inner nodes that need to be marked.
            unsafe impl Trace for $T {
                #[inline]
                fn needs_finalize_resurrection_check() -> bool {
                    false
                }
                empty_trace!();
            }
        )*
    }
}

simple_empty_finalize_trace![
    (),
    bool,
    isize,
    usize,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    i128,
    u128,
    f32,
    f64,
    char,
    TypeId,
    String,
    Rc<str>,
    PathBuf,
    Instant,
    SystemTime,
    NonZeroIsize,
    NonZeroUsize,
    NonZeroI8,
    NonZeroU8,
    NonZeroI16,
    NonZeroU16,
    NonZeroI32,
    NonZeroU32,
    NonZeroI64,
    NonZeroU64,
    NonZeroI128,
    NonZeroU128
];

impl Finalize for str {}
// SAFETY: `str` does not contain any traceable data.
unsafe impl Trace for str {
    empty_trace!();
}

impl Finalize for Path {}
// SAFETY: `Path` does not contain any traceable data.
unsafe impl Trace for Path {
    empty_trace!();
}

#[cfg(not(target_family = "wasm"))]
simple_empty_finalize_trace![
    std::fs::File,
    std::fs::FileType,
    std::net::TcpStream,
    std::net::UdpSocket
];

#[cfg(target_has_atomic = "8")]
simple_empty_finalize_trace![atomic::AtomicBool, atomic::AtomicI8, atomic::AtomicU8];

#[cfg(target_has_atomic = "16")]
simple_empty_finalize_trace![atomic::AtomicI16, atomic::AtomicU16];

#[cfg(target_has_atomic = "32")]
simple_empty_finalize_trace![atomic::AtomicI32, atomic::AtomicU32];

#[cfg(target_has_atomic = "64")]
simple_empty_finalize_trace![atomic::AtomicI64, atomic::AtomicU64];

#[cfg(target_has_atomic = "ptr")]
simple_empty_finalize_trace![atomic::AtomicIsize, atomic::AtomicUsize];

macro_rules! iter_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            for e in self.iter() {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(e, tracer);
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            for e in self.iter() {
                // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(e);
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self);
            for e in self.iter() {
                $crate::Trace::run_finalizer(e);
            }
        }
    };
}

macro_rules! map_iter_trace {
    () => {
        #[inline]
        unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
            for (k, v) in self {
                // SAFETY: The implementor must ensure that `trace` is correctly implemented.
                unsafe {
                    $crate::Trace::trace(k, tracer);
                    $crate::Trace::trace(v, tracer);
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            for (k, v) in self {
                // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
                unsafe {
                    $crate::Trace::trace_non_roots(k);
                    $crate::Trace::trace_non_roots(v);
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            $crate::Finalize::finalize(self);
            for (k, v) in self {
                $crate::Trace::run_finalizer(k);
                $crate::Trace::run_finalizer(v);
            }
        }
    };
}

impl<T: Trace, const N: usize> Finalize for [T; N] {}
// SAFETY:
// All elements inside the array are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for [T; N] {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

macro_rules! fn_finalize_trace_one {
    ($ty:ty $(,$args:ident)*) => {
        impl<Ret $(,$args)*> Finalize for $ty {}
        // SAFETY:
        // Function pointers don't have inner nodes that need to be marked.
        unsafe impl<Ret $(,$args)*> Trace for $ty {
            #[inline]
            fn needs_finalize_resurrection_check() -> bool {
                false
            }
            empty_trace!();
        }
    }
}
macro_rules! fn_finalize_trace_group {
    () => {
        fn_finalize_trace_one!(extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(extern "C" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "Rust" fn () -> Ret);
        fn_finalize_trace_one!(unsafe extern "C" fn () -> Ret);
    };
    ($($args:ident),*) => {
        fn_finalize_trace_one!(extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "Rust" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*) -> Ret, $($args),*);
        fn_finalize_trace_one!(unsafe extern "C" fn ($($args),*, ...) -> Ret, $($args),*);
    }
}

macro_rules! tuple_finalize_trace {
    () => {}; // This case is handled above, by simple_finalize_empty_trace!().
    ($($args:ident),*) => {
        impl<$($args),*> Finalize for ($($args,)*) {}
        // SAFETY:
        // All elements inside the tuple are correctly marked.
        unsafe impl<$($args: $crate::Trace),*> Trace for ($($args,)*) {
            #[inline]
            fn needs_finalize_resurrection_check() -> bool {
                false $(|| $args::needs_finalize_resurrection_check())*
            }

            #[inline]
            #[allow(non_snake_case)]
            unsafe fn trace(&self, tracer: &mut $crate::Tracer) {
                let ($(ref $args,)*) = *self;
                // SAFETY: All elements inside the tuple are correctly marked.
                unsafe {
                    $($crate::Trace::trace($args, tracer);)*
                }
            }
            #[inline]
            #[allow(non_snake_case)]
            unsafe fn trace_non_roots(&self) {
                let ($(ref $args,)*) = *self;
                // SAFETY: All elements inside the tuple are correctly marked.
                unsafe {
                    $($crate::Trace::trace_non_roots($args);)*
                }
            }
            #[inline]
            #[allow(non_snake_case)]
            fn run_finalizer(&self) {
                $crate::Finalize::finalize(self);
                let ($(ref $args,)*) = *self;
                $($crate::Trace::run_finalizer($args);)*
            }
        }
    }
}

macro_rules! type_arg_tuple_based_finalize_trace_impls {
    ($(($($args:ident),*);)*) => {
        $(
            fn_finalize_trace_group!($($args),*);
            tuple_finalize_trace!($($args),*);
        )*
    }
}

type_arg_tuple_based_finalize_trace_impls![
    ();
    (A);
    (A, B);
    (A, B, C);
    (A, B, C, D);
    (A, B, C, D, E);
    (A, B, C, D, E, F);
    (A, B, C, D, E, F, G);
    (A, B, C, D, E, F, G, H);
    (A, B, C, D, E, F, G, H, I);
    (A, B, C, D, E, F, G, H, I, J);
    (A, B, C, D, E, F, G, H, I, J, K);
    (A, B, C, D, E, F, G, H, I, J, K, L);
];

impl<T: Trace + ?Sized> Finalize for Box<T> {}
// SAFETY: The inner value of the `Box` is correctly marked.
unsafe impl<T: Trace + ?Sized> Trace for Box<T> {
    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(&**self, tracer);
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Trace::trace_non_roots(&**self);
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        Trace::run_finalizer(&**self);
    }
}

impl<T: Trace> Finalize for Box<[T]> {}
// SAFETY: All the inner elements of the `Box` array are correctly marked.
unsafe impl<T: Trace> Trace for Box<[T]> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Trace> Finalize for Vec<T> {}
// SAFETY: All the inner elements of the `Vec` are correctly marked.
unsafe impl<T: Trace> Trace for Vec<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

#[cfg(feature = "thin-vec")]
impl<T: Trace> Finalize for thin_vec::ThinVec<T> {}

#[cfg(feature = "thin-vec")]
// SAFETY: All the inner elements of the `ThinVec` are correctly marked.
unsafe impl<T: Trace> Trace for thin_vec::ThinVec<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

#[cfg(feature = "arrayvec")]
impl<T: Trace, const N: usize> Finalize for arrayvec::ArrayVec<T, N> {}

#[cfg(feature = "arrayvec")]
// SAFETY: All the inner elements of the `ArrayVec` are correctly marked.
unsafe impl<T: Trace, const N: usize> Trace for arrayvec::ArrayVec<T, N> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Trace> Finalize for Option<T> {}
// SAFETY: The inner value of the `Option` is correctly marked.
unsafe impl<T: Trace> Trace for Option<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Some(ref v) = *self {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Some(ref v) = *self {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Some(ref v) = *self {
            Trace::run_finalizer(v);
        }
    }
}

impl<T: Trace, E: Trace> Finalize for Result<T, E> {}
// SAFETY: Both inner values of the `Result` are correctly marked.
unsafe impl<T: Trace, E: Trace> Trace for Result<T, E> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check() || E::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            match *self {
                Ok(ref v) => Trace::trace(v, tracer),
                Err(ref v) => Trace::trace(v, tracer),
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            match *self {
                Ok(ref v) => Trace::trace_non_roots(v),
                Err(ref v) => Trace::trace_non_roots(v),
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        match *self {
            Ok(ref v) => Trace::run_finalizer(v),
            Err(ref v) => Trace::run_finalizer(v),
        }
    }
}

impl<T: Ord + Trace> Finalize for BinaryHeap<T> {}
// SAFETY: All the elements of the `BinaryHeap` are correctly marked.
unsafe impl<T: Ord + Trace> Trace for BinaryHeap<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<K: Trace, V: Trace> Finalize for BTreeMap<K, V> {}
// SAFETY: All the elements of the `BTreeMap` are correctly marked.
unsafe impl<K: Trace, V: Trace> Trace for BTreeMap<K, V> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<T: Trace> Finalize for BTreeSet<T> {}
// SAFETY: All the elements of the `BTreeSet` are correctly marked.
unsafe impl<T: Trace> Trace for BTreeSet<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize
    for hashbrown::hash_map::HashMap<K, V, S>
{
}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace
    for hashbrown::hash_map::HashMap<K, V, S>
{
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Finalize for HashMap<K, V, S> {}
// SAFETY: All the elements of the `HashMap` are correctly marked.
unsafe impl<K: Eq + Hash + Trace, V: Trace, S: BuildHasher> Trace for HashMap<K, V, S> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        K::needs_finalize_resurrection_check() || V::needs_finalize_resurrection_check()
    }
    map_iter_trace!();
}

impl<T: Eq + Hash + Trace, S: BuildHasher> Finalize for HashSet<T, S> {}
// SAFETY: All the elements of the `HashSet` are correctly marked.
unsafe impl<T: Eq + Hash + Trace, S: BuildHasher> Trace for HashSet<T, S> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: Eq + Hash + Trace> Finalize for LinkedList<T> {}
// SAFETY: All the elements of the `LinkedList` are correctly marked.
unsafe impl<T: Eq + Hash + Trace> Trace for LinkedList<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T> Finalize for PhantomData<T> {}
// SAFETY: A `PhantomData` doesn't have inner data that needs to be marked.
unsafe impl<T> Trace for PhantomData<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        false
    }
    empty_trace!();
}

impl<T: Trace> Finalize for VecDeque<T> {}
// SAFETY: All the elements of the `VecDeque` are correctly marked.
unsafe impl<T: Trace> Trace for VecDeque<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }
    iter_trace!();
}

impl<T: ToOwned + Trace + ?Sized> Finalize for Cow<'static, T> {}
// SAFETY: 'static references don't need to be traced, since they live indefinitely, and the owned
// variant is correctly marked.
unsafe impl<T: ToOwned + Trace + ?Sized> Trace for Cow<'static, T>
where
    T::Owned: Trace,
{
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::Owned::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Cow::Owned(v) = self {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Cow::Owned(v) = self {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Cow::Owned(v) = self {
            Trace::run_finalizer(v);
        }
    }
}

impl<T: Trace + Default> Finalize for Cell<T> {}
// SAFETY: Taking and setting is done in a single action, and recursive traces should find a default
// value instead of the original `T`, making this safe.
unsafe impl<T: Trace + Default> Trace for Cell<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        let v = self.take();
        // SAFETY: The implementor must ensure that `trace` is correctly implemented.
        unsafe {
            Trace::trace(&v, tracer);
        }
        self.set(v);
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        let v = self.take();
        // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
        unsafe {
            Trace::trace_non_roots(&v);
        }
        self.set(v);
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        let v = self.take();
        Trace::run_finalizer(&v);
        self.set(v);
    }
}

impl<T: Trace> Finalize for OnceCell<T> {}
// SAFETY: We only trace the inner cell if the cell has a value.
unsafe impl<T: Trace> Trace for OnceCell<T> {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        T::needs_finalize_resurrection_check()
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Some(v) = self.get() {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                Trace::trace(v, tracer);
            }
        }
    }
    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Some(v) = self.get() {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                Trace::trace_non_roots(v);
            }
        }
    }
    #[inline]
    fn run_finalizer(&self) {
        Finalize::finalize(self);
        if let Some(v) = self.get() {
            Trace::run_finalizer(v);
        }
    }
}

#[cfg(feature = "icu")]
mod icu {
    use icu_locale_core::{LanguageIdentifier, Locale};

    use crate::{Finalize, Trace};

    impl Finalize for LanguageIdentifier {}

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for LanguageIdentifier {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }

    impl Finalize for Locale {}

    // SAFETY: `LanguageIdentifier` doesn't have any traceable data.
    unsafe impl Trace for Locale {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }
}

#[cfg(feature = "boa_string")]
mod boa_string_trace {
    use crate::{Finalize, Trace};

    // SAFETY: `boa_string::JsString` doesn't have any traceable data.
    unsafe impl Trace for boa_string::JsString {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            false
        }
        empty_trace!();
    }

    impl Finalize for boa_string::JsString {}
}
#[cfg(feature = "either")]
mod either_trace {
    use crate::{Finalize, Trace, Tracer};

    impl<L: Trace, R: Trace> Finalize for either::Either<L, R> {}

    unsafe impl<L: Trace, R: Trace> Trace for either::Either<L, R> {
        #[inline]
        fn needs_finalize_resurrection_check() -> bool {
            L::needs_finalize_resurrection_check() || R::needs_finalize_resurrection_check()
        }

        #[inline]
        unsafe fn trace(&self, tracer: &mut Tracer) {
            // SAFETY: The implementor must ensure that `trace` is correctly implemented.
            unsafe {
                match self {
                    either::Either::Left(l) => Trace::trace(l, tracer),
                    either::Either::Right(r) => Trace::trace(r, tracer),
                }
            }
        }
        #[inline]
        unsafe fn trace_non_roots(&self) {
            // SAFETY: The implementor must ensure that `trace_non_roots` is correctly implemented.
            unsafe {
                match self {
                    either::Either::Left(l) => Trace::trace_non_roots(l),
                    either::Either::Right(r) => Trace::trace_non_roots(r),
                }
            }
        }
        #[inline]
        fn run_finalizer(&self) {
            Finalize::finalize(self);
            match self {
                either::Either::Left(l) => Trace::run_finalizer(l),
                either::Either::Right(r) => Trace::run_finalizer(r),
            }
        }
    }
}

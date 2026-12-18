mod function;
mod global;
mod lexical;
mod module;

pub(crate) use function::{FunctionEnvironment, FunctionSlots, ThisBindingStatus};
pub(crate) use global::GlobalEnvironment;
pub(crate) use lexical::LexicalEnvironment;
pub(crate) use module::ModuleEnvironment;

use super::EnvironmentParent;
use crate::{JsResult, JsValue};
use boa_gc::{Finalize, RawTrailingStorage, Trace, Tracer, custom_trace};
use std::{
    cell::{Cell, UnsafeCell},
    fmt,
    mem::MaybeUninit,
    ops::{Deref, DerefMut},
    ptr::{self, NonNull},
};

/// Direct binding slots. Only object values own GC edges.
#[derive(Debug, Default, Finalize)]
pub(crate) struct BindingValues(Vec<Option<JsValue>>);

impl Deref for BindingValues {
    type Target = Vec<Option<JsValue>>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for BindingValues {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

// SAFETY: Each initialized object binding contributes exactly one GC edge. Other values
// own no GC edges, and their normal destructors still run when the binding vector drops.
unsafe impl Trace for BindingValues {
    custom_trace!(this, mark, {
        for value in this.0.iter().flatten() {
            if let Some(object) = value.as_object_borrowed() {
                mark(&*object);
            }
        }
    });
}

/// Address an initialized value without deriving the pointer from a shared
/// reference to the value. JIT kernels also write numeric slots, and must
/// discard addresses before the vector can grow or JS can run again.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
#[allow(
    clippy::ptr_arg,
    reason = "Vec::as_ptr preserves the allocation's provenance for JIT writes"
)]
#[inline]
fn jit_vector_slot(values: &Vec<Option<JsValue>>, index: usize) -> Option<*const JsValue> {
    let value = values.get(index)?.as_ref()?;
    Some(
        values
            .as_ptr()
            .cast::<JsValue>()
            .with_addr(ptr::from_ref(value).addr()),
    )
}

/// Compact interior-mutable binding storage for [`FunctionEnvironment`] and [`LexicalEnvironment`].
///
/// Layout (24 bytes, no `GcRefCell` borrow flag):
/// - `INLINE_TAG | len` (`1 <= len <= MAX_INLINE_BINDINGS`): `data` leases `len`
///   `MaybeUninit<JsValue>` slots in the owning `GcBox`'s trailing storage via
///   [`RawTrailingStorage`], and bit `i` of `init_mask` records whether slot `i` is initialized.
/// - `0`: zero bindings, no allocation (`data` is dangling).
/// - `len > 0` (high bit clear): heap fallback where `data` owns a `Box<Vec<Option<JsValue>>>`.
pub(crate) struct CompactBindings {
    inner: UnsafeCell<CompactBindingsInner>,
}

struct CompactBindingsInner {
    data: NonNull<u8>,
    init_mask: u64,
    len_and_tag: usize,
}

#[cold]
#[inline(never)]
fn binding_index_out_of_range() -> ! {
    panic!("binding index out of range");
}

impl CompactBindingsInner {
    const INLINE_TAG: usize = 1 << (usize::BITS - 1);

    #[inline]
    const fn is_inline(&self) -> bool {
        (self.len_and_tag as isize) < 0
    }

    #[inline]
    const fn inline_len(&self) -> usize {
        self.len_and_tag & !Self::INLINE_TAG
    }

    #[inline]
    const fn inline_ptr(&self) -> *mut MaybeUninit<JsValue> {
        self.data.as_ptr().cast()
    }

    /// The boxed `Vec` that non-inline, non-empty storage owns.
    #[inline]
    #[allow(
        clippy::cast_ptr_alignment,
        reason = "non-inline storage holds a pointer from `Box::into_raw` of this type"
    )]
    const fn heap_ptr(&self) -> *mut Vec<Option<JsValue>> {
        self.data.as_ptr().cast()
    }

    #[inline]
    unsafe fn heap_ref(&self) -> &Vec<Option<JsValue>> {
        debug_assert!(!self.is_inline() && self.len_and_tag != 0);
        // SAFETY: Non-inline non-empty storage owns a `Box<Vec<Option<JsValue>>>` in `data`.
        unsafe { &*self.heap_ptr() }
    }

    #[inline]
    unsafe fn heap_mut(&mut self) -> &mut Vec<Option<JsValue>> {
        debug_assert!(!self.is_inline() && self.len_and_tag != 0);
        // SAFETY: Non-inline non-empty storage owns a `Box<Vec<Option<JsValue>>>` in `data`.
        unsafe { &mut *self.heap_ptr() }
    }

    #[cold]
    #[inline(never)]
    #[track_caller]
    fn get_heap(&self, idx: usize) -> Option<JsValue> {
        assert!(self.len_and_tag != 0, "binding index out of range");
        // SAFETY: `self.len_and_tag != 0` and not inline.
        unsafe { self.heap_ref()[idx].clone() }
    }

    #[cold]
    #[inline(never)]
    #[track_caller]
    fn set_heap(&mut self, idx: usize, value: JsValue) -> Option<JsValue> {
        assert!(self.len_and_tag != 0, "binding index out of range");
        // SAFETY: `self.len_and_tag != 0` and not inline.
        unsafe { self.heap_mut()[idx].replace(value) }
    }

    #[cold]
    #[inline(never)]
    fn set_if_uninitialized_heap(&mut self, idx: usize, value: JsValue) -> Option<JsValue> {
        assert!(self.len_and_tag != 0, "binding index out of range");
        // SAFETY: `self.len_and_tag != 0` and not inline.
        let slot = &mut unsafe { self.heap_mut() }[idx];
        if slot.is_none() {
            *slot = Some(value);
            None
        } else {
            Some(value)
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[cold]
    #[inline(never)]
    fn jit_slot_heap(&self, idx: usize) -> Option<*const JsValue> {
        if self.len_and_tag == 0 {
            return None;
        }
        // SAFETY: `self.len_and_tag != 0` and not inline.
        let values = unsafe { self.heap_ref() };
        jit_vector_slot(values, idx)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[cold]
    #[inline(never)]
    fn jit_write_slot_heap(&mut self, idx: usize, value: JsValue) -> bool {
        if self.len_and_tag == 0 {
            return false;
        }
        // SAFETY: `self.len_and_tag != 0` and not inline.
        let Some(Some(slot)) = unsafe { self.heap_mut() }.get_mut(idx) else {
            return false;
        };
        slot.overwrite(value);
        true
    }

    #[cold]
    #[inline(never)]
    unsafe fn trace_heap(&self, tracer: &mut Tracer) {
        // SAFETY: `self.len_and_tag != 0` and not inline.
        for value in unsafe { self.heap_ref() }.iter().flatten() {
            if let Some(object) = value.as_object_borrowed() {
                // SAFETY: Tracing each initialized object binding.
                unsafe { Trace::trace(&*object, tracer) };
            }
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn trace_non_roots_heap(&self) {
        // SAFETY: `self.len_and_tag != 0` and not inline.
        for value in unsafe { self.heap_ref() }.iter().flatten() {
            if let Some(object) = value.as_object_borrowed() {
                // SAFETY: Tracing non-roots for each initialized object binding.
                unsafe { Trace::trace_non_roots(&*object) };
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn run_finalizer_heap(&self) {
        // SAFETY: `self.len_and_tag != 0` and not inline.
        for value in unsafe { self.heap_ref() }.iter().flatten() {
            if let Some(object) = value.as_object_borrowed() {
                Trace::run_finalizer(&*object);
            }
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn finalize_and_drop_heap_in_sweep(&mut self) {
        // SAFETY: `self.len_and_tag != 0` and not inline. Take ownership of the boxed `Vec`.
        let vec = unsafe { Box::from_raw(self.heap_ptr()) };
        self.len_and_tag = 0;
        for value in vec.iter().flatten() {
            if let Some(object) = value.as_object_borrowed() {
                Trace::run_finalizer(&*object);
            }
        }
        drop(vec);
    }

    #[cold]
    #[inline(never)]
    fn drop_heap(&mut self) {
        // SAFETY: `self.len_and_tag != 0` and not inline.
        let vec = unsafe { Box::from_raw(self.heap_ptr()) };
        self.len_and_tag = 0;
        drop(vec);
    }
}

impl CompactBindings {
    /// Maximum number of bindings represented in the 64-bit `init_mask`.
    pub(crate) const MAX_INLINE_BINDINGS: usize = 64;

    /// Creates an empty [`CompactBindings`] with zero bindings and no allocation.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            inner: UnsafeCell::new(CompactBindingsInner {
                data: NonNull::dangling(),
                init_mask: 0,
                len_and_tag: 0,
            }),
        }
    }

    /// Creates an inline [`CompactBindings`] backed by `storage` with `len` uninitialized slots.
    ///
    /// # Safety
    ///
    /// `storage` must lease at least `len * size_of::<JsValue>()` 8-byte-aligned bytes, with
    /// `1 <= len <= Self::MAX_INLINE_BINDINGS`.
    #[inline]
    pub(crate) unsafe fn from_inline(storage: RawTrailingStorage, len: usize) -> Self {
        const { assert!(align_of::<JsValue>() <= 8) };
        debug_assert!((1..=Self::MAX_INLINE_BINDINGS).contains(&len));
        Self {
            inner: UnsafeCell::new(CompactBindingsInner {
                data: storage.into_raw(),
                init_mask: 0,
                len_and_tag: CompactBindingsInner::INLINE_TAG | len,
            }),
        }
    }

    /// Creates a heap-backed [`CompactBindings`] with `count` uninitialized slots.
    #[inline]
    pub(crate) fn from_heap(count: u32) -> Self {
        let len = count as usize;
        if len == 0 {
            return Self::empty();
        }
        let boxed = Box::new(vec![None::<JsValue>; len]);
        // SAFETY: `Box::into_raw` is always non-null.
        let data = unsafe { NonNull::new_unchecked(Box::into_raw(boxed).cast::<u8>()) };
        Self {
            inner: UnsafeCell::new(CompactBindingsInner {
                data,
                init_mask: 0,
                len_and_tag: len,
            }),
        }
    }

    /// Returns the number of binding slots.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        // SAFETY: Single-threaded VM; no mutable reference escapes.
        let inner = unsafe { &*self.inner.get() };
        if inner.is_inline() {
            inner.inline_len()
        } else if inner.len_and_tag == 0 {
            0
        } else {
            // SAFETY: Non-inline non-empty storage holds a `Vec`.
            unsafe { inner.heap_ref() }.len()
        }
    }

    /// Gets the binding at `index`, returning `None` if uninitialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        // SAFETY: Single-threaded VM; `JsValue::clone` never re-enters or collects.
        let inner = unsafe { &*self.inner.get() };
        let idx = index as usize;
        if inner.is_inline() {
            let len = inner.inline_len();
            if idx >= len {
                binding_index_out_of_range();
            }
            if ((inner.init_mask >> idx) & 1) != 0 {
                // SAFETY: Bit `idx` is set in `init_mask`, so slot `idx` is initialized.
                let val = unsafe { &*inner.inline_ptr().add(idx).cast::<JsValue>() };
                Some(val.clone())
            } else {
                None
            }
        } else {
            inner.get_heap(idx)
        }
    }

    /// Sets the binding at `index` to `value`.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        let old = {
            // SAFETY: Single-threaded VM; we release the `&mut` before dropping `old`.
            let inner = unsafe { &mut *self.inner.get() };
            let idx = index as usize;
            if inner.is_inline() {
                let len = inner.inline_len();
                if idx >= len {
                    binding_index_out_of_range();
                }
                let bit = 1u64 << idx;
                // SAFETY: `idx < len` and `data` owns `len` inline slots.
                let slot = unsafe { inner.inline_ptr().add(idx).cast::<JsValue>() };
                if (inner.init_mask & bit) != 0 {
                    // SAFETY: Slot `idx` is already initialized; replace in place.
                    let prev = unsafe { slot.read() };
                    unsafe { slot.write(value) };
                    Some(prev)
                } else {
                    // SAFETY: Slot `idx` was uninitialized; write value then publish init bit.
                    unsafe { slot.write(value) };
                    inner.init_mask |= bit;
                    None
                }
            } else {
                inner.set_heap(idx, value)
            }
        };
        drop(old);
    }

    /// Sets the binding at `index` to `value` only if it is currently uninitialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set_if_uninitialized(&self, index: u32, value: JsValue) {
        let unused = {
            // SAFETY: Single-threaded VM; release `&mut inner` before dropping `unused`.
            let inner = unsafe { &mut *self.inner.get() };
            let idx = index as usize;
            if inner.is_inline() {
                let len = inner.inline_len();
                if idx >= len {
                    binding_index_out_of_range();
                }
                let bit = 1u64 << idx;
                if (inner.init_mask & bit) == 0 {
                    // SAFETY: `idx < len` and slot `idx` is uninitialized; write value then publish bit.
                    unsafe { inner.inline_ptr().add(idx).cast::<JsValue>().write(value) };
                    inner.init_mask |= bit;
                    None
                } else {
                    Some(value)
                }
            } else {
                inner.set_if_uninitialized_heap(idx, value)
            }
        };
        drop(unused);
    }

    /// Clears the binding at `index` back to uninitialized.
    #[cold]
    #[inline(never)]
    #[track_caller]
    pub(crate) fn clear_slot(&self, index: usize) {
        let old = {
            // SAFETY: Single-threaded VM; we release the `&mut` before dropping `old`.
            let inner = unsafe { &mut *self.inner.get() };
            if inner.is_inline() {
                let len = inner.inline_len();
                assert!(index < len, "binding index out of range");
                let bit = 1u64 << index;
                if (inner.init_mask & bit) != 0 {
                    inner.init_mask &= !bit;
                    // SAFETY: Slot `index` was initialized and we just cleared its init bit.
                    Some(unsafe { inner.inline_ptr().add(index).cast::<JsValue>().read() })
                } else {
                    None
                }
            } else {
                assert!(inner.len_and_tag != 0, "binding index out of range");
                // SAFETY: Non-inline non-empty storage holds a `Vec`.
                unsafe { inner.heap_mut()[index].take() }
            }
        };
        drop(old);
    }

    /// Grows binding storage to `new_len`, moving inline slots to a heap `Vec` if needed.
    #[cold]
    #[inline(never)]
    pub(crate) fn resize_to(&self, new_len: usize) {
        // SAFETY: Single-threaded VM; no concurrent access.
        let inner = unsafe { &mut *self.inner.get() };
        if inner.is_inline() {
            let mut vec = vec![None::<JsValue>; new_len];
            let mut mask = inner.init_mask;
            inner.init_mask = 0;
            let base = inner.inline_ptr().cast::<JsValue>();
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                // SAFETY: Bit `idx` was set in `init_mask` and `idx < inline_len < new_len`.
                vec[idx] = Some(unsafe { base.add(idx).read() });
            }
            let old_data = inner.data;
            let boxed = Box::new(vec);
            // SAFETY: `Box::into_raw` is always non-null.
            inner.data = unsafe { NonNull::new_unchecked(Box::into_raw(boxed).cast::<u8>()) };
            inner.len_and_tag = new_len;
            // SAFETY: `old_data` was a `RawTrailingStorage` lease and is no longer referenced.
            unsafe { drop(RawTrailingStorage::from_raw(old_data)) };
        } else if inner.len_and_tag == 0 {
            let boxed = Box::new(vec![None::<JsValue>; new_len]);
            // SAFETY: `Box::into_raw` is always non-null.
            inner.data = unsafe { NonNull::new_unchecked(Box::into_raw(boxed).cast::<u8>()) };
            inner.len_and_tag = new_len;
        } else {
            // SAFETY: Non-inline non-empty storage holds a `Vec`.
            unsafe { inner.heap_mut() }.resize(new_len, None);
            inner.len_and_tag = new_len;
        }
    }

    /// Returns the address of an initialized binding slot for JIT direct access.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_slot(&self, index: u32) -> Option<*const JsValue> {
        // SAFETY: Single-threaded VM; no mutation occurs here.
        let inner = unsafe { &*self.inner.get() };
        let idx = index as usize;
        if inner.is_inline() {
            if idx < inner.inline_len() && ((inner.init_mask >> idx) & 1) != 0 {
                // SAFETY: `idx < inline_len` and slot `idx` is initialized.
                return Some(unsafe { inner.inline_ptr().add(idx).cast::<JsValue>() });
            }
            return None;
        }
        inner.jit_slot_heap(idx)
    }

    /// Overwrites an already-initialized binding slot for JIT fast writes.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_write_slot(&self, index: u32, value: JsValue) -> bool {
        // SAFETY: Single-threaded VM; `JsValue::overwrite` does not re-enter.
        let inner = unsafe { &mut *self.inner.get() };
        let idx = index as usize;
        if inner.is_inline() {
            if idx < inner.inline_len() && ((inner.init_mask >> idx) & 1) != 0 {
                // SAFETY: `idx < inline_len` and slot `idx` is initialized.
                unsafe { (*inner.inline_ptr().add(idx).cast::<JsValue>()).overwrite(value) };
                return true;
            }
            return false;
        }
        inner.jit_write_slot_heap(idx, value)
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    unsafe fn drop_binding_value_slow_in_sweep(value: &mut JsValue) {
        if value.is_string() {
            // SAFETY: Tag confirmed `JsString`; slot will not be dropped again.
            unsafe { value.drop_string_in_place() };
        } else {
            // SAFETY: Non-object heap value dropped once before releasing lease.
            unsafe { ptr::drop_in_place(value) };
        }
    }

    /// Finalizes and drops all bindings and releases backing storage using an active
    /// [`boa_gc::CascadeCursor`].
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep (`!boa_gc::finalizer_safe()`); `self` must
    /// not be used or dropped afterwards.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn finalize_and_drop_with_cursor(
        &mut self,
        cursor: &mut boa_gc::CascadeCursor<'_>,
    ) {
        #[cold]
        #[inline(never)]
        unsafe fn release_inline_lease(data: NonNull<u8>) {
            // SAFETY: Inline storage owns a single `RawTrailingStorage` lease.
            unsafe { drop(RawTrailingStorage::from_raw(data)) };
        }

        let inner = self.inner.get_mut();
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            inner.init_mask = 0;
            let base = inner.inline_ptr().cast::<JsValue>();
            #[cfg(not(feature = "trace"))]
            {
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` was set in `init_mask`.
                    let value = unsafe { &mut *base.add(idx) };
                    if !unsafe { value.try_finalize_in_sweep_fast(cursor) } {
                        // SAFETY: `try_finalize_in_sweep_fast` returned `false`.
                        unsafe { Self::drop_binding_value_slow_in_sweep(value) };
                    }
                }
            }
            #[cfg(feature = "trace")]
            {
                let _ = cursor;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` was set in `init_mask`.
                    let slot = unsafe { base.add(idx) };
                    Trace::run_finalizer(unsafe { &*slot });
                    unsafe { ptr::drop_in_place(slot) };
                }
            }
            inner.len_and_tag = 0;
            // SAFETY: Inline storage owns a single `RawTrailingStorage` lease.
            unsafe { release_inline_lease(inner.data) };
        } else if inner.len_and_tag != 0 {
            // SAFETY: Forwarded to caller's contract.
            unsafe { inner.finalize_and_drop_heap_in_sweep() };
        }
    }

    /// Finalizes and drops all bindings and releases backing storage in a single sweep pass.
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep (`!boa_gc::finalizer_safe()`); `self` must
    /// not be used or dropped afterwards.
    #[inline]
    pub(crate) unsafe fn finalize_and_drop_in_sweep(&mut self, cascade: &boa_gc::CascadeSink) {
        let mut cursor = cascade.cursor();
        // SAFETY: Forwarded to caller's contract.
        unsafe { self.finalize_and_drop_with_cursor(&mut cursor) };
        cursor.finish();
    }

    /// Finalizes and drops all bindings for an extended arena `GcBox` whose trailing payload sits
    /// at `own_payload`, using an active [`boa_gc::CascadeCursor`].
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep (`!boa_gc::finalizer_safe()`); `own_payload`
    /// must be the enclosing extended `GcBox`'s trailing payload address, and `self` must not be
    /// used or dropped afterwards.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn finalize_and_drop_extended_with_cursor(
        &mut self,
        own_payload: NonNull<u8>,
        cursor: &mut boa_gc::CascadeCursor<'_>,
    ) -> boa_gc::DropStorage {
        #[cold]
        #[inline(never)]
        unsafe fn release_non_own(
            inner: &mut CompactBindingsInner,
            own_payload: NonNull<u8>,
        ) -> boa_gc::DropStorage {
            if inner.is_inline() {
                // SAFETY: Inline storage owns a single `RawTrailingStorage` lease to another box.
                unsafe { drop(RawTrailingStorage::from_raw(inner.data)) };
            } else if inner.len_and_tag != 0 {
                // SAFETY: Non-inline non-empty storage owns a `Box<Vec<Option<JsValue>>>`.
                unsafe { inner.finalize_and_drop_heap_in_sweep() };
            }
            // SAFETY: Enclosing box head was dropped; inspect its own trailing owner word.
            unsafe { boa_gc::release_dropped_head_from_payload(own_payload) }
        }

        let inner = self.inner.get_mut();
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            let base = inner.inline_ptr().cast::<JsValue>();
            #[cfg(not(feature = "trace"))]
            {
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` was set in `init_mask`.
                    let value = unsafe { &mut *base.add(idx) };
                    if !unsafe { value.try_finalize_in_sweep_fast(cursor) } {
                        // SAFETY: `try_finalize_in_sweep_fast` returned `false`.
                        unsafe { Self::drop_binding_value_slow_in_sweep(value) };
                    }
                }
            }
            #[cfg(feature = "trace")]
            {
                let _ = cursor;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` was set in `init_mask`.
                    let slot = unsafe { base.add(idx) };
                    Trace::run_finalizer(unsafe { &*slot });
                    unsafe { ptr::drop_in_place(slot) };
                }
            }
            if inner.data == own_payload {
                return boa_gc::DropStorage::Release;
            }
        }
        // SAFETY: Either non-own inline lease, heap storage, or empty bindings.
        unsafe { release_non_own(inner, own_payload) }
    }

    /// Finalizes and drops all bindings for an extended arena `GcBox` whose trailing payload sits
    /// at `own_payload`, returning what remains of the slot.
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep (`!boa_gc::finalizer_safe()`); `own_payload`
    /// must be the enclosing extended `GcBox`'s trailing payload address, and `self` must not be
    /// used or dropped afterwards.
    #[inline]
    pub(crate) unsafe fn finalize_and_drop_extended_in_sweep(
        &mut self,
        own_payload: NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage {
        let mut cursor = cascade.cursor();
        // SAFETY: Forwarded to caller's contract.
        let storage =
            unsafe { self.finalize_and_drop_extended_with_cursor(own_payload, &mut cursor) };
        cursor.finish();
        storage
    }
}

impl fmt::Debug for CompactBindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: Single-threaded VM; formatting does not mutate bindings.
        let inner = unsafe { &*self.inner.get() };
        let mut list = f.debug_list();
        if inner.is_inline() {
            let base = inner.inline_ptr().cast::<JsValue>();
            for idx in 0..inner.inline_len() {
                if ((inner.init_mask >> idx) & 1) != 0 {
                    // SAFETY: Slot `idx` is initialized.
                    list.entry(&Some(unsafe { &*base.add(idx) }));
                } else {
                    list.entry(&None::<&JsValue>);
                }
            }
        } else if inner.len_and_tag != 0 {
            // SAFETY: Non-inline non-empty storage holds a `Vec`.
            for slot in unsafe { inner.heap_ref() } {
                list.entry(slot);
            }
        }
        list.finish()
    }
}

impl Drop for CompactBindings {
    #[inline]
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            inner.init_mask = 0;
            let base = inner.inline_ptr().cast::<JsValue>();
            #[cfg(not(feature = "trace"))]
            {
                if boa_gc::finalizer_safe() {
                    while mask != 0 {
                        let idx = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        // SAFETY: Bit `idx` was set in `init_mask`.
                        let slot = unsafe { base.add(idx) };
                        if unsafe { (*slot).has_pointer() } {
                            unsafe { ptr::drop_in_place(slot) };
                        }
                    }
                } else {
                    while mask != 0 {
                        let idx = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        // SAFETY: Bit `idx` was set in `init_mask`.
                        let slot = unsafe { base.add(idx) };
                        let value = unsafe { &*slot };
                        if value.has_pointer() && !value.is_object() {
                            unsafe { ptr::drop_in_place(slot) };
                        }
                    }
                }
            }
            #[cfg(feature = "trace")]
            {
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` was set in `init_mask`.
                    unsafe { ptr::drop_in_place(base.add(idx)) };
                }
            }
            inner.len_and_tag = 0;
            // SAFETY: Inline storage owns a single `RawTrailingStorage` lease.
            unsafe { drop(RawTrailingStorage::from_raw(inner.data)) };
        } else if inner.len_and_tag != 0 {
            inner.drop_heap();
        }
    }
}

impl Finalize for CompactBindings {}

// SAFETY: Traces and finalizes every initialized object binding in inline or heap storage.
unsafe impl Trace for CompactBindings {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Tracing does not mutate `CompactBindings`.
        let inner = unsafe { &*self.inner.get() };
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            if mask != 0 {
                let needed = mask.count_ones() as usize;
                if tracer.remaining_capacity() < needed {
                    tracer.reserve(needed);
                }
                let mut cursor = tracer.unchecked_cursor();
                let base = inner.inline_ptr().cast::<JsValue>();
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    // SAFETY: Bit `idx` is set in `init_mask`.
                    let value = unsafe { &*base.add(idx) };
                    if let Some(object) = value.as_object_borrowed() {
                        // SAFETY: Capacity was reserved for at least `needed` entries.
                        unsafe { object.trace_unchecked(&mut cursor) };
                    }
                }
                cursor.finish();
            }
        } else if inner.len_and_tag != 0 {
            // SAFETY: Forwarded to caller's contract.
            unsafe { inner.trace_heap(tracer) };
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Tracing non-roots does not mutate `CompactBindings`.
        let inner = unsafe { &*self.inner.get() };
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            let base = inner.inline_ptr().cast::<JsValue>();
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                // SAFETY: Bit `idx` is set in `init_mask`.
                let value = unsafe { &*base.add(idx) };
                if let Some(object) = value.as_object_borrowed() {
                    // SAFETY: Forwarding trace_non_roots to initialized object binding.
                    unsafe { Trace::trace_non_roots(&*object) };
                }
            }
        } else if inner.len_and_tag != 0 {
            // SAFETY: Forwarded to caller's contract.
            unsafe { inner.trace_non_roots_heap() };
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        // SAFETY: Finalizing does not mutate `CompactBindings`.
        let inner = unsafe { &*self.inner.get() };
        if inner.is_inline() {
            let mut mask = inner.init_mask;
            let base = inner.inline_ptr().cast::<JsValue>();
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                // SAFETY: Bit `idx` is set in `init_mask`.
                let value = unsafe { &*base.add(idx) };
                if let Some(object) = value.as_object_borrowed() {
                    Trace::run_finalizer(&*object);
                }
            }
        } else if inner.len_and_tag != 0 {
            inner.run_finalizer_heap();
        }
    }
}

/// A declarative environment holds binding values at runtime.
///
/// Bindings are stored in a fixed size list of optional values.
/// If a binding is not initialized, the value is `None`.
///
/// Optionally, an environment can hold a `this` value.
/// The `this` value is present only if the environment is a function environment.
///
/// Code evaluation at runtime (e.g. the `eval` built-in function) can add
/// bindings to existing, compiled function environments.
/// This makes it impossible to determine the location of all bindings at compile time.
/// To dynamically check for added bindings at runtime, a reference to the
/// corresponding compile time environment is needed.
///
/// Checking all environments for potential added bindings at runtime on every get/set
/// would offset the performance improvement of determining binding locations at compile time.
/// To minimize this, each environment holds a `poisoned` flag.
/// If bindings where added at runtime, the current environment and all inner environments
/// are marked as poisoned.
/// All poisoned environments have to be checked for added bindings.
/// Module Environments are never poisoned as they run in strict mode.
#[derive(Debug, Finalize)]
pub(crate) struct DeclarativeEnvironment {
    kind: DeclarativeEnvironmentKind,
    parent: EnvironmentParent,
    poisoned: Cell<bool>,
    with: bool,
}

// SAFETY: Traces and finalizes `kind` and `parent`; `poisoned` and `with` are primitive `bool`s.
unsafe impl Trace for DeclarativeEnvironment {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_rare(env: &DeclarativeEnvironment, tracer: &mut Tracer) {
            // SAFETY: Forwarding trace to heap-backed or rare environment kinds and parent.
            unsafe {
                Trace::trace(&env.kind, tracer);
                Trace::trace(&env.parent, tracer);
            }
        }

        // SAFETY: Tracing does not mutate `CompactBindings` or `FunctionSlots`.
        unsafe {
            match &self.kind {
                DeclarativeEnvironmentKind::Function(inner) => {
                    let bindings = &*inner.bindings().inner.get();
                    if !bindings.is_inline() && bindings.len_and_tag != 0 {
                        trace_rare(self, tracer);
                        return;
                    }
                    let mut mask = bindings.init_mask;
                    let needed = mask.count_ones() as usize + 4;
                    if tracer.remaining_capacity() < needed {
                        tracer.reserve(needed);
                    }
                    let mut cursor = tracer.unchecked_cursor();
                    if mask != 0 {
                        let base = bindings.inline_ptr().cast::<JsValue>();
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            // SAFETY: Bit `idx` is set in `init_mask`.
                            if let Some(object) = (&*base.add(idx)).as_object_borrowed() {
                                object.trace_unchecked(&mut cursor);
                            }
                        }
                    }
                    inner.slots().trace_unchecked(&mut cursor);
                    self.parent.trace_unchecked(&mut cursor);
                    cursor.finish();
                }
                DeclarativeEnvironmentKind::Lexical(inner) => {
                    let bindings = &*inner.bindings().inner.get();
                    if !bindings.is_inline() && bindings.len_and_tag != 0 {
                        trace_rare(self, tracer);
                        return;
                    }
                    let mut mask = bindings.init_mask;
                    let needed = mask.count_ones() as usize + 1;
                    if tracer.remaining_capacity() < needed {
                        tracer.reserve(needed);
                    }
                    let mut cursor = tracer.unchecked_cursor();
                    if mask != 0 {
                        let base = bindings.inline_ptr().cast::<JsValue>();
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            // SAFETY: Bit `idx` is set in `init_mask`.
                            if let Some(object) = (&*base.add(idx)).as_object_borrowed() {
                                object.trace_unchecked(&mut cursor);
                            }
                        }
                    }
                    self.parent.trace_unchecked(&mut cursor);
                    cursor.finish();
                }
                DeclarativeEnvironmentKind::Global(_) | DeclarativeEnvironmentKind::Module(_) => {
                    trace_rare(self, tracer);
                }
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_non_roots_rare(env: &DeclarativeEnvironment) {
            // SAFETY: Forwarding trace_non_roots to heap-backed or rare environment kinds and parent.
            unsafe {
                Trace::trace_non_roots(&env.kind);
                Trace::trace_non_roots(&env.parent);
            }
        }

        // SAFETY: Tracing non-roots does not mutate `CompactBindings` or `FunctionSlots`.
        unsafe {
            match &self.kind {
                DeclarativeEnvironmentKind::Function(inner) => {
                    let bindings = &*inner.bindings().inner.get();
                    if !bindings.is_inline() && bindings.len_and_tag != 0 {
                        trace_non_roots_rare(self);
                        return;
                    }
                    let mut mask = bindings.init_mask;
                    if mask != 0 {
                        let base = bindings.inline_ptr().cast::<JsValue>();
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            // SAFETY: Bit `idx` is set in `init_mask`.
                            if let Some(object) = (&*base.add(idx)).as_object_borrowed() {
                                Trace::trace_non_roots(&*object);
                            }
                        }
                    }
                    inner.slots().trace_non_roots_inline();
                    self.parent.trace_non_roots_inline();
                }
                DeclarativeEnvironmentKind::Lexical(inner) => {
                    let bindings = &*inner.bindings().inner.get();
                    if !bindings.is_inline() && bindings.len_and_tag != 0 {
                        trace_non_roots_rare(self);
                        return;
                    }
                    let mut mask = bindings.init_mask;
                    if mask != 0 {
                        let base = bindings.inline_ptr().cast::<JsValue>();
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            // SAFETY: Bit `idx` is set in `init_mask`.
                            if let Some(object) = (&*base.add(idx)).as_object_borrowed() {
                                Trace::trace_non_roots(&*object);
                            }
                        }
                    }
                    self.parent.trace_non_roots_inline();
                }
                DeclarativeEnvironmentKind::Global(_) | DeclarativeEnvironmentKind::Module(_) => {
                    trace_non_roots_rare(self);
                }
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.kind);
        Trace::run_finalizer(&self.parent);
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        #[cold]
        #[inline(never)]
        unsafe fn drop_rare_env(env: *mut DeclarativeEnvironment, cascade: &boa_gc::CascadeSink) {
            // SAFETY: Caller guarantees `env` is swept once and not dropped again.
            unsafe {
                Trace::run_finalizer(&(*env).kind);
                ptr::drop_in_place(&raw mut (*env).kind);
                (*env).parent.finalize_with_cascade(cascade);
            }
        }

        // SAFETY: `poisoned` and `with` are `Copy` primitives with no drop glue.
        unsafe {
            let env = &mut *this;
            match &mut env.kind {
                DeclarativeEnvironmentKind::Function(inner) => {
                    let mut cursor = cascade.cursor();
                    inner
                        .bindings_mut()
                        .finalize_and_drop_with_cursor(&mut cursor);
                    inner.slots_mut().finalize_with_cascade_cursor(&mut cursor);
                    env.parent.finalize_with_cascade_cursor(&mut cursor);
                    cursor.finish();
                    inner.drop_non_gc_fields_in_sweep();
                }
                DeclarativeEnvironmentKind::Lexical(inner) => {
                    let mut cursor = cascade.cursor();
                    inner
                        .bindings_mut()
                        .finalize_and_drop_with_cursor(&mut cursor);
                    env.parent.finalize_with_cascade_cursor(&mut cursor);
                    cursor.finish();
                }
                DeclarativeEnvironmentKind::Global(_) | DeclarativeEnvironmentKind::Module(_) => {
                    drop_rare_env(this, cascade);
                }
            }
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage {
        #[cold]
        #[inline(never)]
        unsafe fn drop_rare_env_extended(
            env: *mut DeclarativeEnvironment,
            own_payload: NonNull<u8>,
            cascade: &boa_gc::CascadeSink,
        ) -> boa_gc::DropStorage {
            // SAFETY: Caller guarantees `env` is swept once and not dropped again.
            unsafe {
                Trace::run_finalizer(&(*env).kind);
                ptr::drop_in_place(&raw mut (*env).kind);
                (*env).parent.finalize_with_cascade(cascade);
                boa_gc::release_dropped_head_from_payload(own_payload)
            }
        }

        // SAFETY: `poisoned` and `with` are `Copy` primitives with no drop glue.
        unsafe {
            let env = &mut *this;
            match &mut env.kind {
                DeclarativeEnvironmentKind::Function(inner) => {
                    let mut cursor = cascade.cursor();
                    let storage = inner
                        .bindings_mut()
                        .finalize_and_drop_extended_with_cursor(own_payload, &mut cursor);
                    inner.slots_mut().finalize_with_cascade_cursor(&mut cursor);
                    env.parent.finalize_with_cascade_cursor(&mut cursor);
                    cursor.finish();
                    inner.drop_non_gc_fields_in_sweep();
                    storage
                }
                DeclarativeEnvironmentKind::Lexical(inner) => {
                    let mut cursor = cascade.cursor();
                    let storage = inner
                        .bindings_mut()
                        .finalize_and_drop_extended_with_cursor(own_payload, &mut cursor);
                    env.parent.finalize_with_cascade_cursor(&mut cursor);
                    cursor.finish();
                    storage
                }
                DeclarativeEnvironmentKind::Global(_) | DeclarativeEnvironmentKind::Module(_) => {
                    drop_rare_env_extended(this, own_payload, cascade)
                }
            }
        }
    }
}

impl DeclarativeEnvironment {
    /// Creates a new global `DeclarativeEnvironment`.
    pub(crate) fn global() -> Self {
        Self {
            kind: DeclarativeEnvironmentKind::Global(GlobalEnvironment::new()),
            parent: EnvironmentParent::None,
            poisoned: Cell::new(false),
            with: false,
        }
    }

    /// Creates a new `DeclarativeEnvironment` from its kind, parent, and flags.
    #[inline]
    pub(super) fn new(
        kind: DeclarativeEnvironmentKind,
        parent: EnvironmentParent,
        poisoned: bool,
        with: bool,
    ) -> Self {
        Self {
            kind,
            parent,
            poisoned: Cell::new(poisoned),
            with,
        }
    }

    /// Returns a reference to this environment's parent link in the environment chain.
    #[inline]
    pub(super) const fn parent(&self) -> &EnvironmentParent {
        &self.parent
    }

    /// Returns a reference to the kind of the environment.
    #[inline]
    pub(crate) const fn kind(&self) -> &DeclarativeEnvironmentKind {
        &self.kind
    }

    /// Returns whether this environment is a function environment.
    #[inline]
    pub(crate) fn is_function(&self) -> bool {
        matches!(self.kind(), DeclarativeEnvironmentKind::Function(_))
    }

    /// Gets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range or not initialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        self.kind.get(index)
    }

    /// Sets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        self.kind.set(index, value);
    }

    /// Sets the binding value at `index` only if it is currently uninitialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set_if_uninitialized(&self, index: u32, value: JsValue) {
        self.kind.set_if_uninitialized(index, value);
    }

    #[track_caller]
    pub(crate) fn delete_binding(&self, index: u32) -> bool {
        self.kind.delete_binding(index)
    }

    #[inline]
    pub(crate) fn is_absent_binding(&self, index: u32) -> bool {
        self.kind.is_absent_binding(index)
    }

    #[track_caller]
    pub(crate) fn declare_absent_binding(&self, index: u32) {
        self.kind.declare_absent_binding(index);
    }

    /// `GetThisBinding`
    ///
    /// Returns the `this` binding of this environment.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-getthisbinding
    #[inline]
    pub(crate) fn get_this_binding(&self) -> JsResult<Option<JsValue>> {
        self.kind.get_this_binding()
    }

    /// `HasThisBinding`
    ///
    /// Returns if the environment has a `this` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hasthisbinding
    #[inline]
    pub(crate) fn has_this_binding(&self) -> bool {
        self.kind.has_this_binding()
    }

    /// Returns `true` if this environment is poisoned.
    #[inline]
    pub(crate) fn poisoned(&self) -> bool {
        self.poisoned.get()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_poison_flag(&self) -> *const bool {
        self.poisoned.as_ptr()
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_slot(&self, index: u32) -> Option<*const JsValue> {
        self.kind.jit_slot(index)
    }

    /// Get the current address for a numeric kernel that may write back
    /// before returning to the VM. Compact bindings use interior mutability
    /// directly. Global vectors must additionally pass the borrow check.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_mutable_slot(&self, index: u32) -> Option<*const JsValue> {
        if let Some(global) = self.kind.as_global() {
            global.jit_mutable_slot(index)
        } else {
            self.jit_slot(index)
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_write_slot(&self, index: u32, value: JsValue) -> bool {
        self.kind.jit_write_slot(index, value)
    }

    /// Returns `true` if this environment is inside a `with` environment.
    #[inline]
    pub(crate) fn with(&self) -> bool {
        self.with
    }

    /// Poisons this environment for future binding searches.
    #[inline]
    pub(crate) fn poison(&self) {
        self.poisoned.set(true);
    }

    /// Extends the environment with the bindings from the compile time environment.
    pub(crate) fn extend_from_compile(&self) {
        if let Some(env) = self.kind().as_function() {
            env.extend_from_compile();
        }
    }
}

/// The kind of the declarative environment.
#[derive(Debug, Finalize)]
pub(crate) enum DeclarativeEnvironmentKind {
    /// Only stores lexical bindings.
    Lexical(LexicalEnvironment),
    /// Stores lexical bindings, global var bindings and the global this.
    Global(GlobalEnvironment),
    /// Stores lexical bindings, var bindings and the `FunctionSlots` of the function environment.
    Function(FunctionEnvironment),
    /// Stores module bindings, which include references to bindings on other environments.
    Module(ModuleEnvironment),
}

// SAFETY: Traces and finalizes the active environment variant.
unsafe impl Trace for DeclarativeEnvironmentKind {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to the active variant.
        unsafe {
            match self {
                Self::Function(inner) => Trace::trace(inner, tracer),
                Self::Lexical(inner) => Trace::trace(inner, tracer),
                Self::Global(inner) => Trace::trace(inner, tracer),
                Self::Module(inner) => Trace::trace(inner, tracer),
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_non_roots_rare(kind: &DeclarativeEnvironmentKind) {
            // SAFETY: Forwarding trace_non_roots to rare environment variants.
            unsafe {
                match kind {
                    DeclarativeEnvironmentKind::Global(inner) => Trace::trace_non_roots(inner),
                    DeclarativeEnvironmentKind::Module(inner) => Trace::trace_non_roots(inner),
                    DeclarativeEnvironmentKind::Function(_)
                    | DeclarativeEnvironmentKind::Lexical(_) => unreachable!(),
                }
            }
        }

        // SAFETY: Forwarding trace_non_roots to the active variant.
        unsafe {
            match self {
                Self::Function(inner) => Trace::trace_non_roots(inner),
                Self::Lexical(inner) => Trace::trace_non_roots(inner),
                Self::Global(_) | Self::Module(_) => trace_non_roots_rare(self),
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        match self {
            Self::Function(inner) => Trace::run_finalizer(inner),
            Self::Lexical(inner) => Trace::run_finalizer(inner),
            Self::Global(inner) => Trace::run_finalizer(inner),
            Self::Module(inner) => Trace::run_finalizer(inner),
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        #[cold]
        #[inline(never)]
        unsafe fn drop_rare_kind(kind: *mut DeclarativeEnvironmentKind) {
            // SAFETY: Caller guarantees `kind` is swept once and not dropped again.
            unsafe {
                Trace::run_finalizer(&*kind);
                ptr::drop_in_place(kind);
            }
        }

        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        match unsafe { &mut *this } {
            // SAFETY: Single-pass sweep of `FunctionEnvironment` and `LexicalEnvironment`.
            Self::Function(inner) => unsafe {
                <FunctionEnvironment as Trace>::finalize_and_drop_in_sweep(inner, cascade);
            },
            Self::Lexical(inner) => unsafe {
                <LexicalEnvironment as Trace>::finalize_and_drop_in_sweep(inner, cascade);
            },
            Self::Global(_) | Self::Module(_) => unsafe { drop_rare_kind(this) },
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage {
        #[cold]
        #[inline(never)]
        unsafe fn drop_rare_kind(
            kind: *mut DeclarativeEnvironmentKind,
            own_payload: NonNull<u8>,
        ) -> boa_gc::DropStorage {
            // SAFETY: Caller guarantees `kind` is swept once and not dropped again.
            unsafe {
                Trace::run_finalizer(&*kind);
                ptr::drop_in_place(kind);
                boa_gc::release_dropped_head_from_payload(own_payload)
            }
        }

        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        match unsafe { &mut *this } {
            // SAFETY: Single-pass sweep of `FunctionEnvironment` and `LexicalEnvironment`.
            Self::Function(inner) => unsafe {
                <FunctionEnvironment as Trace>::finalize_and_drop_extended_in_sweep(
                    inner,
                    own_payload,
                    cascade,
                )
            },
            Self::Lexical(inner) => unsafe {
                <LexicalEnvironment as Trace>::finalize_and_drop_extended_in_sweep(
                    inner,
                    own_payload,
                    cascade,
                )
            },
            Self::Global(_) | Self::Module(_) => unsafe { drop_rare_kind(this, own_payload) },
        }
    }
}

impl DeclarativeEnvironmentKind {
    /// Unwraps the inner function environment if possible. Returns `None` otherwise.
    #[inline]
    pub(crate) const fn as_function(&self) -> Option<&FunctionEnvironment> {
        if let Self::Function(fun) = &self {
            Some(fun)
        } else {
            None
        }
    }

    /// Unwraps the inner global environment if possible. Returns `None` otherwise.
    #[inline]
    pub(crate) const fn as_global(&self) -> Option<&GlobalEnvironment> {
        if let Self::Global(fun) = &self {
            Some(fun)
        } else {
            None
        }
    }

    /// Unwraps the inner module environment if possible. Returns `None` otherwise.
    #[inline]
    pub(crate) const fn as_module(&self) -> Option<&ModuleEnvironment> {
        if let Self::Module(module) = &self {
            Some(module)
        } else {
            None
        }
    }

    /// The address of an initialized binding. Module environments hold
    /// references to other environments, so they have no address here.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_slot(&self, index: u32) -> Option<*const JsValue> {
        match self {
            Self::Function(inner) => inner.jit_slot(index),
            Self::Lexical(inner) => inner.jit_slot(index),
            Self::Global(inner) => inner.jit_slot(index),
            Self::Module(_) => None,
        }
    }

    /// Writes a value into an initialized declarative binding slot if it is
    /// not currently borrowed. Returns `false` for uninitialized, borrowed,
    /// out-of-range, or module bindings so the caller can deopt.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_write_slot(&self, index: u32, value: JsValue) -> bool {
        match self {
            Self::Function(inner) => inner.jit_write_slot(index, value),
            Self::Lexical(inner) => inner.jit_write_slot(index, value),
            Self::Global(inner) => inner.jit_write_slot(index, value),
            Self::Module(_) => false,
        }
    }

    #[cold]
    #[inline(never)]
    fn get_rare(&self, index: u32) -> Option<JsValue> {
        match self {
            Self::Global(inner) => inner.get(index),
            Self::Module(inner) => inner.get(index),
            Self::Function(_) | Self::Lexical(_) => unreachable!(),
        }
    }

    #[cold]
    #[inline(never)]
    fn set_rare(&self, index: u32, value: JsValue) {
        match self {
            Self::Global(inner) => inner.set(index, value),
            Self::Module(inner) => inner.set(index, value),
            Self::Function(_) | Self::Lexical(_) => unreachable!(),
        }
    }

    /// Get the binding value from the environment by it's index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range or not initialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        match self {
            Self::Function(inner) => inner.get(index),
            Self::Lexical(inner) => inner.get(index),
            Self::Global(_) | Self::Module(_) => self.get_rare(index),
        }
    }

    #[cold]
    #[inline(never)]
    fn set_if_uninitialized_rare(&self, index: u32, value: JsValue) {
        match self {
            Self::Global(inner) => {
                if inner.get(index).is_none() {
                    inner.set(index, value);
                }
            }
            Self::Module(inner) => {
                if inner.get(index).is_none() {
                    inner.set(index, value);
                }
            }
            Self::Function(_) | Self::Lexical(_) => unreachable!(),
        }
    }

    /// Sets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        match self {
            Self::Function(inner) => inner.set(index, value),
            Self::Lexical(inner) => inner.set(index, value),
            Self::Global(_) | Self::Module(_) => self.set_rare(index, value),
        }
    }

    /// Sets the binding value at `index` only if it is currently uninitialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set_if_uninitialized(&self, index: u32, value: JsValue) {
        match self {
            Self::Function(inner) => inner.set_if_uninitialized(index, value),
            Self::Lexical(inner) => inner.set_if_uninitialized(index, value),
            Self::Global(_) | Self::Module(_) => self.set_if_uninitialized_rare(index, value),
        }
    }

    #[track_caller]
    pub(crate) fn delete_binding(&self, index: u32) -> bool {
        match self {
            Self::Function(inner) => inner.delete_binding(index),
            Self::Lexical(_) | Self::Global(_) | Self::Module(_) => false,
        }
    }

    #[inline]
    pub(crate) fn is_absent_binding(&self, index: u32) -> bool {
        match self {
            Self::Function(inner) => inner.is_absent_binding(index),
            Self::Lexical(_) | Self::Global(_) | Self::Module(_) => false,
        }
    }

    #[track_caller]
    pub(crate) fn declare_absent_binding(&self, index: u32) {
        if let Self::Function(inner) = self {
            inner.declare_absent_binding(index);
        }
    }

    /// `GetThisBinding`
    ///
    /// Returns the `this` binding of this environment.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-getthisbinding
    #[inline]
    pub(crate) fn get_this_binding(&self) -> JsResult<Option<JsValue>> {
        match self {
            Self::Lexical(_) | Self::Global(_) => Ok(None),
            Self::Function(f) => f.get_this_binding(),
            Self::Module(_) => Ok(Some(JsValue::undefined())),
        }
    }

    /// `HasThisBinding`
    ///
    /// Returns if the environment has a `this` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hasthisbinding
    #[inline]
    pub(crate) fn has_this_binding(&self) -> bool {
        match self {
            Self::Lexical(_) => false,
            Self::Function(f) => f.has_this_binding(),
            Self::Global(_) | Self::Module(_) => true,
        }
    }
}

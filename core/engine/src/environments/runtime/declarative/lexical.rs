use super::CompactBindings;
use boa_gc::{Finalize, Trace, Tracer};

use crate::JsValue;

#[derive(Debug, Finalize)]
pub(crate) struct LexicalEnvironment {
    bindings: CompactBindings,
}

// SAFETY: Traces and finalizes `bindings`.
unsafe impl Trace for LexicalEnvironment {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to `bindings`.
        unsafe { Trace::trace(&self.bindings, tracer) };
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to `bindings`.
        unsafe { Trace::trace_non_roots(&self.bindings) };
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.bindings);
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe { (*this).bindings.finalize_and_drop_in_sweep(cascade) };
    }

    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: std::ptr::NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe {
            (*this)
                .bindings
                .finalize_and_drop_extended_in_sweep(own_payload, cascade)
        }
    }
}

impl LexicalEnvironment {
    /// Creates a new `LexicalEnvironment` with pre-constructed [`CompactBindings`].
    #[inline]
    pub(crate) const fn with_bindings(bindings: CompactBindings) -> Self {
        Self { bindings }
    }

    #[inline]
    pub(super) const fn bindings(&self) -> &CompactBindings {
        &self.bindings
    }

    #[inline]
    pub(super) const fn bindings_mut(&mut self) -> &mut CompactBindings {
        &mut self.bindings
    }

    /// The address of an initialized binding, for optimized code that reads
    /// the value before anything can resize or replace it.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_slot(&self, index: u32) -> Option<*const JsValue> {
        self.bindings.jit_slot(index)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_write_slot(&self, index: u32, value: JsValue) -> bool {
        self.bindings.jit_write_slot(index, value)
    }

    /// Gets the binding value from the environment by it's index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range or not initialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        self.bindings.get(index)
    }

    /// Sets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        self.bindings.set(index, value);
    }

    /// Sets the binding value at `index` only if it is currently uninitialized.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) fn set_if_uninitialized(&self, index: u32, value: JsValue) {
        self.bindings.set_if_uninitialized(index, value);
    }
}

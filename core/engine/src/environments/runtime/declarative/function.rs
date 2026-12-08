use super::CompactBindings;
use boa_ast::scope::Scope;
use boa_gc::{Finalize, MarkCursor, Trace, Tracer};
use std::{cell::UnsafeCell, fmt, ptr};

use crate::{JsNativeError, JsObject, JsResult, JsValue, builtins::function::OrdinaryFunction};

#[derive(Finalize)]
pub(crate) struct FunctionEnvironment {
    bindings: CompactBindings,
    #[allow(
        clippy::box_collection,
        reason = "the box keeps the field one word wide"
    )]
    binding_statuses: UnsafeCell<Option<Box<Vec<BindingStatus>>>>,
    slots: FunctionSlots,
    scope: Scope,
}

impl FunctionEnvironment {
    #[inline]
    pub(super) const fn bindings(&self) -> &CompactBindings {
        &self.bindings
    }

    #[inline]
    pub(super) const fn bindings_mut(&mut self) -> &mut CompactBindings {
        &mut self.bindings
    }

    #[inline]
    pub(super) const fn slots_mut(&mut self) -> &mut FunctionSlots {
        &mut self.slots
    }

    /// Drops `binding_statuses` (cold) and `scope` during single-pass GC sweep.
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep; `self` must not be used or dropped afterwards.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn drop_non_gc_fields_in_sweep(&mut self) {
        #[cold]
        #[inline(never)]
        #[allow(clippy::box_collection)]
        fn drop_statuses(statuses: Box<Vec<BindingStatus>>) {
            drop(statuses);
        }

        if let Some(statuses) = self.binding_statuses.get_mut().take() {
            drop_statuses(statuses);
        }
        // SAFETY: Called once during sweep; `self` will not be dropped again.
        unsafe { ptr::drop_in_place(&raw mut self.scope) };
    }
}

impl fmt::Debug for FunctionEnvironment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: Single-threaded VM; formatting does not mutate `binding_statuses`.
        let statuses = unsafe { &*self.binding_statuses.get() };
        f.debug_struct("FunctionEnvironment")
            .field("bindings", &self.bindings)
            .field("binding_statuses", statuses)
            .field("slots", &self.slots)
            .field("scope", &self.scope)
            .finish()
    }
}

// SAFETY: Traces and finalizes `bindings` and `slots`. `binding_statuses` and `scope` hold no GC
// pointers.
unsafe impl Trace for FunctionEnvironment {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: Forwarding trace to GC-managed fields.
        unsafe {
            Trace::trace(&self.bindings, tracer);
            Trace::trace(&self.slots, tracer);
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to GC-managed fields.
        unsafe {
            Trace::trace_non_roots(&self.bindings);
            self.slots.trace_non_roots_inline();
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.bindings);
        Trace::run_finalizer(&self.slots);
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe {
            let this = &mut *this;
            let mut cursor = cascade.cursor();
            this.bindings.finalize_and_drop_with_cursor(&mut cursor);
            this.slots.finalize_with_cascade_cursor(&mut cursor);
            cursor.finish();
            this.drop_non_gc_fields_in_sweep();
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_extended_in_sweep(
        this: *mut Self,
        own_payload: ptr::NonNull<u8>,
        cascade: &boa_gc::CascadeSink,
    ) -> boa_gc::DropStorage {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe {
            let this = &mut *this;
            let mut cursor = cascade.cursor();
            let storage = this
                .bindings
                .finalize_and_drop_extended_with_cursor(own_payload, &mut cursor);
            this.slots.finalize_with_cascade_cursor(&mut cursor);
            cursor.finish();
            this.drop_non_gc_fields_in_sweep();
            storage
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum BindingStatus {
    /// The function itself declares the variable.
    Fixed,
    /// An `eval` in this call declared the variable, so `delete` can remove it.
    Deletable,
    /// This call does not have the variable. It was deleted, or only the
    /// `eval` of another call declared it. All calls of a function share one
    /// compile time scope, which keeps the variables of all of them.
    Absent,
}

impl FunctionEnvironment {
    /// Creates a new `FunctionEnvironment` with pre-constructed [`CompactBindings`].
    #[inline]
    pub(crate) const fn with_bindings(
        bindings: CompactBindings,
        slots: FunctionSlots,
        scope: Scope,
    ) -> Self {
        Self {
            bindings,
            // Only bindings introduced by eval can be deleted. The flags are
            // allocated when extend_from_compile adds those bindings.
            binding_statuses: UnsafeCell::new(None),
            slots,
            scope,
        }
    }

    /// Gets the slots of this function environment.
    #[inline]
    pub(crate) const fn slots(&self) -> &FunctionSlots {
        &self.slots
    }

    /// Gets the compile time environment of this function environment.
    #[inline]
    pub(crate) const fn compile(&self) -> &Scope {
        &self.scope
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

    /// Adds slots for the variables that the compile time scope has gained.
    /// They stay absent until the code of an `eval` in this call declares them
    /// with [`Self::declare_absent_binding`].
    #[cold]
    #[inline(never)]
    pub(crate) fn extend_from_compile(&self) {
        let compile_bindings_len = self.scope.num_bindings() as usize;
        let bindings_len = self.bindings.len();

        if compile_bindings_len <= bindings_len {
            return;
        }

        self.bindings.resize_to(compile_bindings_len);

        // SAFETY: Single-threaded VM; `binding_statuses` never escapes this method.
        let statuses_opt = unsafe { &mut *self.binding_statuses.get() };
        let statuses = statuses_opt.get_or_insert_with(|| Box::new(Vec::new()));
        statuses.resize(bindings_len, BindingStatus::Fixed);
        statuses.resize(compile_bindings_len, BindingStatus::Absent);
    }

    /// Whether this call does not have the variable at `index` of the compile
    /// time scope.
    #[inline]
    pub(crate) fn is_absent_binding(&self, index: u32) -> bool {
        let index = index as usize;
        // SAFETY: Single-threaded VM; reference does not escape.
        if let Some(statuses) = unsafe { &*self.binding_statuses.get() }.as_deref()
            && let Some(&status) = statuses.get(index)
        {
            return matches!(status, BindingStatus::Absent);
        }
        index >= self.bindings.len()
    }

    /// Makes the variable at `index` one that this call has, if it is absent.
    #[track_caller]
    pub(crate) fn declare_absent_binding(&self, index: u32) {
        let index = index as usize;
        // SAFETY: Single-threaded VM; reference does not escape.
        if let Some(statuses) = unsafe { &mut *self.binding_statuses.get() }.as_deref_mut()
            && let Some(status @ BindingStatus::Absent) = statuses.get_mut(index)
        {
            *status = BindingStatus::Deletable;
        }
    }

    #[track_caller]
    pub(crate) fn delete_binding(&self, index: u32) -> bool {
        let index = index as usize;
        // SAFETY: Single-threaded VM; reference does not escape.
        let status = unsafe { &mut *self.binding_statuses.get() }
            .as_deref_mut()
            .and_then(|statuses| statuses.get_mut(index));

        match status {
            Some(status @ BindingStatus::Deletable) => {
                *status = BindingStatus::Absent;
                self.bindings.clear_slot(index);
                true
            }
            Some(BindingStatus::Absent) => true,
            Some(BindingStatus::Fixed) | None => false,
        }
    }

    /// `BindThisValue`
    ///
    /// Sets the given value as the `this` binding of the environment.
    /// Returns `false` if the `this` binding has already been initialized.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-bindthisvalue
    pub(crate) fn bind_this_value(&self, value: JsObject) -> JsResult<()> {
        // SAFETY: Single-threaded VM; `ThisBindingStatus::Uninitialized` has no drop glue and
        // no JS code runs while the mutable reference is held.
        let this = unsafe { &mut *self.slots.this.get() };
        match this {
            ThisBindingStatus::Lexical => {
                unreachable!("1. Assert: envRec.[[ThisBindingStatus]] is not lexical.")
            }
            ThisBindingStatus::Initialized(_) => {
                // 2. If envRec.[[ThisBindingStatus]] is initialized, throw a ReferenceError exception.
                return Err(JsNativeError::reference()
                    .with_message("cannot reinitialize `this` binding")
                    .into());
            }
            ThisBindingStatus::Uninitialized => {
                // 3. Set envRec.[[ThisValue]] to V.
                // 4. Set envRec.[[ThisBindingStatus]] to initialized.
                *this = ThisBindingStatus::Initialized(value.into());
            }
        }

        // 5. Return V.
        Ok(())
    }

    /// `HasSuperBinding`
    ///
    /// Returns `true` if the environment has a `super` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hassuperbinding
    ///
    /// # Panics
    ///
    /// Panics if the function object of the environment is not a function.
    #[track_caller]
    pub(crate) fn has_super_binding(&self) -> bool {
        // 1.If envRec.[[ThisBindingStatus]] is lexical, return false.
        // SAFETY: Single-threaded VM; reference does not escape.
        if matches!(
            unsafe { &*self.slots.this.get() },
            ThisBindingStatus::Lexical
        ) {
            return false;
        }

        // 2. If envRec.[[FunctionObject]].[[HomeObject]] is undefined, return false; otherwise, return true.
        self.slots
            .function_object
            .downcast_ref::<OrdinaryFunction>()
            .expect("function object must be function")
            .get_home_object()
            .is_some()
    }

    /// `HasThisBinding`
    ///
    /// Returns `true` if the environment has a `this` binding.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-hasthisbinding
    #[inline]
    pub(crate) fn has_this_binding(&self) -> bool {
        // 1. If envRec.[[ThisBindingStatus]] is lexical, return false; otherwise, return true.
        // SAFETY: Single-threaded VM; reference does not escape.
        !matches!(
            unsafe { &*self.slots.this.get() },
            ThisBindingStatus::Lexical
        )
    }

    /// `GetThisBinding`
    ///
    /// Returns the `this` binding of the current environment.
    ///
    /// Differs slightly from the spec where lexical this (arrow functions) doesn't get asserted,
    /// but instead is returned as `None`.
    ///
    /// More information:
    ///  - [ECMAScript specification][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-environment-records-getthisbinding
    #[inline]
    pub(crate) fn get_this_binding(&self) -> JsResult<Option<JsValue>> {
        // SAFETY: Single-threaded VM; `JsValue::clone` does not re-enter.
        match unsafe { &*self.slots.this.get() } {
            ThisBindingStatus::Lexical => Ok(None),
            // 2. If envRec.[[ThisBindingStatus]] is uninitialized, throw a ReferenceError exception.
            ThisBindingStatus::Uninitialized => Err(JsNativeError::reference()
                .with_message(
                    "Must call super constructor in derived \
                    class before accessing 'this' or returning from derived constructor",
                )
                .into()),
            // 3. Return envRec.[[ThisValue]].
            ThisBindingStatus::Initialized(this) => Ok(Some(this.clone())),
        }
    }
}

/// Describes the status of a `this` binding in function environments.
#[derive(Clone, Debug, Finalize)]
pub(crate) enum ThisBindingStatus {
    /// Function doesn't have a `this` binding. (arrow functions and async arrow functions)
    Lexical,
    /// Function has a `this` binding, but is uninitialized. (derived constructors)
    Uninitialized,
    /// Function has an initialized `this` binding. (base constructors and most callable objects)
    Initialized(JsValue),
}

// SAFETY: Traces and finalizes the `JsValue` when `ThisBindingStatus::Initialized`.
unsafe impl Trace for ThisBindingStatus {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if let Self::Initialized(val) = self
            && let Some(object) = val.as_object_borrowed()
        {
            // SAFETY: Forwarding trace to initialized `this` object.
            unsafe { Trace::trace(&*object, tracer) };
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        if let Self::Initialized(val) = self
            && let Some(object) = val.as_object_borrowed()
        {
            // SAFETY: Forwarding trace_non_roots to initialized `this` object.
            unsafe { Trace::trace_non_roots(&*object) };
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        if let Self::Initialized(val) = self
            && let Some(object) = val.as_object_borrowed()
        {
            Trace::run_finalizer(&*object);
        }
    }
}

/// Holds the internal slots of a function environment.
#[derive(Finalize)]
pub(crate) struct FunctionSlots {
    /// The `[[ThisValue]]` and `[[ThisBindingStatus]]`  internal slots.
    this: UnsafeCell<ThisBindingStatus>,

    /// The `[[FunctionObject]]` internal slot.
    function_object: JsObject,

    /// The `[[NewTarget]]` internal slot.
    new_target: Option<JsObject>,
}

impl Clone for FunctionSlots {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: Single-threaded VM; `ThisBindingStatus::clone` does not re-enter.
        let this = unsafe { (&*self.this.get()).clone() };
        Self {
            this: UnsafeCell::new(this),
            function_object: self.function_object.clone(),
            new_target: self.new_target.clone(),
        }
    }
}

impl fmt::Debug for FunctionSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: Single-threaded VM; formatting does not mutate `this`.
        let this = unsafe { &*self.this.get() };
        f.debug_struct("FunctionSlots")
            .field("this", this)
            .field("function_object", &self.function_object)
            .field("new_target", &self.new_target)
            .finish()
    }
}

impl FunctionSlots {
    /// Marks `this`, `function_object`, and `new_target` without mark-stack capacity checks.
    ///
    /// # Safety
    ///
    /// Caller must ensure `cursor` has capacity for at least 3 entries.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_unchecked(&self, cursor: &mut MarkCursor<'_>) {
        // SAFETY: Tracing does not mutate `this`, and caller guarantees capacity for 3 entries.
        unsafe {
            if let ThisBindingStatus::Initialized(val) = &*self.this.get()
                && let Some(object) = val.as_object_borrowed()
            {
                object.trace_unchecked(cursor);
            }
            self.function_object.trace_unchecked(cursor);
            if let Some(new_target) = &self.new_target {
                new_target.trace_unchecked(cursor);
            }
        }
    }

    /// Decrements non-root counts on `this`, `function_object`, and `new_target` inline.
    ///
    /// # Safety
    ///
    /// Must only be called as part of GC non-root tracing.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn trace_non_roots_inline(&self) {
        // SAFETY: Tracing non-roots does not mutate `this`.
        unsafe {
            if let ThisBindingStatus::Initialized(val) = &*self.this.get()
                && let Some(object) = val.as_object_borrowed()
            {
                Trace::trace_non_roots(&*object);
            }
            Trace::trace_non_roots(&self.function_object);
            if let Some(new_target) = &self.new_target {
                Trace::trace_non_roots(new_target);
            }
        }
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    #[inline(never)]
    unsafe fn drop_non_object_this(val: &mut JsValue) {
        if val.is_string() {
            // SAFETY: Tag confirmed `JsString`; slot will not be dropped again.
            unsafe { val.drop_string_in_place() };
        } else {
            // SAFETY: Non-object, non-string heap pointer (Symbol/BigInt) dropped once during sweep.
            unsafe { ptr::drop_in_place(val) };
        }
    }

    /// Finalizes `this`, `function_object`, and `new_target` through a single register-resident
    /// [`boa_gc::CascadeCursor`].
    ///
    /// # Safety
    ///
    /// Must be called at most once during GC sweep under `!finalizer_safe()`; `self` must not be
    /// used or dropped afterwards.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn finalize_with_cascade_cursor(
        &mut self,
        cursor: &mut boa_gc::CascadeCursor<'_>,
    ) {
        if let ThisBindingStatus::Initialized(val) = self.this.get_mut() {
            #[cfg(not(feature = "trace"))]
            {
                // SAFETY: Single sweep pass under `!finalizer_safe()`; `val` is not dropped again.
                if !unsafe { val.try_finalize_in_sweep_fast(cursor) } {
                    // SAFETY: `try_finalize_in_sweep_fast` returned `false`, so `val` needs slow drop.
                    unsafe { Self::drop_non_object_this(val) };
                }
            }
            #[cfg(feature = "trace")]
            {
                Trace::run_finalizer(val);
                // SAFETY: Dropped once during sweep.
                unsafe { ptr::drop_in_place(val) };
            }
        }
        self.function_object.finalize_with_cascade_cursor(cursor);
        if let Some(new_target) = &self.new_target {
            new_target.finalize_with_cascade_cursor(cursor);
        }
    }
}

// SAFETY: Traces and finalizes `this`, `function_object`, and `new_target`.
unsafe impl Trace for FunctionSlots {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        if tracer.remaining_capacity() < 3 {
            tracer.reserve(3);
        }
        let mut cursor = tracer.unchecked_cursor();
        // SAFETY: Mark stack has capacity for at least 3 entries.
        unsafe { self.trace_unchecked(&mut cursor) };
        cursor.finish();
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        // SAFETY: Forwarding trace_non_roots to GC-managed fields.
        unsafe { self.trace_non_roots_inline() };
    }

    #[inline]
    fn run_finalizer(&self) {
        // SAFETY: Finalizing does not mutate `this`.
        Trace::run_finalizer(unsafe { &*self.this.get() });
        Trace::run_finalizer(&self.function_object);
        if let Some(new_target) = &self.new_target {
            Trace::run_finalizer(new_target);
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        let mut cursor = cascade.cursor();
        unsafe { (*this).finalize_with_cascade_cursor(&mut cursor) };
        cursor.finish();
    }
}

impl FunctionSlots {
    /// Creates a new `FunctionSlots`.
    #[inline]
    pub(crate) const fn new(
        this: ThisBindingStatus,
        function_object: JsObject,
        new_target: Option<JsObject>,
    ) -> Self {
        Self {
            this: UnsafeCell::new(this),
            function_object,
            new_target,
        }
    }

    /// Returns the value of the `[[FunctionObject]]` internal slot.
    #[inline]
    pub(crate) const fn function_object(&self) -> &JsObject {
        &self.function_object
    }

    /// Returns the value of the `[[NewTarget]]` internal slot.
    #[inline]
    pub(crate) const fn new_target(&self) -> Option<&JsObject> {
        self.new_target.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use crate::{Context, Source};

    #[test]
    fn sweep_function_env_with_symbol_bigint_and_string_this() {
        let mut context = Context::default();
        let src = r#"
            "use strict";
            function makeClosure(x) {
                return () => [this, x];
            }
            for (let i = 0; i < 64; i++) {
                makeClosure.call(Symbol.iterator, i);
                makeClosure.call(Symbol("local-" + i), i);
                makeClosure.call(123456789012345678901234567890n + BigInt(i), i);
                makeClosure.call("heap-string-payload-" + i + "-" + "x".repeat(40), i);
                makeClosure.call({ i }, i);
            }
            true
        "#;
        let res = context.eval(Source::from_bytes(src)).unwrap();
        assert_eq!(res.as_boolean(), Some(true));
        boa_gc::force_collect();
    }
}

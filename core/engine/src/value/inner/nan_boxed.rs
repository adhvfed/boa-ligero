//! A NaN-boxed inner value for JavaScript values.
//!
//! This [`JsValue`] is a float using `NaN` values to represent an inner
//! JavaScript value.
//!
//! # Assumptions
//!
//! This implementation makes exactly two architecture assumptions. Everything
//! else is independent of the arch where it's run.
//!
//! The first assumption is easy to verify: JavaScript numbers must be 64 bits
//! IEEE-754, which is guaranteed by Rust and JavaScript implementations.
//!
//! The second assumption is that pointers are 48 bits maximum. This is a bit
//! more complex to verify, but it is a safe assumption for all current
//! architectures. The only exception is RISC-V and Intel processors that
//! enable 5-level paging extensions.
//!
//! This is clarified here: <https://en.m.wikipedia.org/wiki/64-bit_computing>:
//!
//! > not all 64-bit instruction sets support full 64-bit virtual memory
//! > addresses; x86-64 and AArch64 for example, support only 48 bits of
//! > virtual address, with the remaining 16 bits of the virtual address
//! > required to be all zeros (000...) or all ones (111...), and several
//! > 64-bit instruction sets support fewer than 64 bits of physical
//! > memory address.
//!
//! ALL 32 bits architectures are compatible, of course, as their pointers
//! are 32 bits.
//!
//! Wasm with MEMORY64 (which is very rare) follows the pointer structure
//! of its host architecture.
//! For more info, see
//! <https://spidermonkey.dev/blog/2025/01/15/is-memory64-actually-worth-using.html>
//!
//! This leaves RISC-V and processes that enable 5-level paging extensions
//! on Intel (<https://en.m.wikipedia.org/wiki/Intel_5-level_paging>).
//!
//! We could feature gate on RISC-V, but it's not worth it. The only
//! RISC-V processors that support 64-bit are the ones that support 64-bit
//! virtual memory addresses. So it's a safe assumption.
//!
//! There is no way to feature gate on 5-level paging as it's a software
//! trigger.
//!
//! There is a software assertion in the code that will panic if the pointer
//! uses more than 48 bits.
//!
//! # Design
//!
//! This [`JsValue`] inner type is a NaN-boxed value, which is a 64-bits value
//! that can represent any JavaScript value. If the integer is a non-NaN value,
//! it will be stored as a 64-bits float. If it is a `f64::NAN` value, it will
//! be stored as a quiet `NaN` value. Subnormal numbers are regular float.
//!
//! For any other type of values, the value will be stored as a 51-bits non-zero
//! integer.
//!
//! In short, the memory layout of a NaN-boxed value is as follows:
//!
//! | Type of           | Bit Layout | Comment |
//! |-------------------|------------|---------|
//! | `+Infinity`       | `7FF0:0000:0000:0000`    | |
//! | `-Infinity`       | `FFF0:0000:0000:0000`    | |
//! | `NAN` (quiet)     | `7FF8:0000:0000:0000`    | |
//! | `Integer32`       | `7FF9:0000:IIII:IIII`    | 32-bits integer. |
//! | `False`           | `7FFA:0000:0000:0000`    | |
//! | `True`            | `7FFA:0000:0000:0001`    | |
//! | `Undefined`       | `7FFB:0000:0000:0000`    | |
//! | `Null`            | `7FFB:FFFF:FFFF:FFFF`    | |
//! | `Object`          | `7FFC:PPPP:PPPP:PPPP`    | 48-bits pointer. Assumes non-null pointer. |
//! | `String`          | `7FFD:PPPP:PPPP:PPPP`    | 48-bits pointer. Assumes non-null pointer. |
//! | `Symbol`          | `7FFE:PPPP:PPPP:PPPP`    | 48-bits pointer. Assumes non-null pointer. |
//! | `BigInt`          | `7FFF:PPPP:PPPP:PPPP`    | 48-bits pointer. Assumes non-null pointer. |
//! | `Float64`         | Any other values.        | |
//!
//! Another way to visualize this is by looking at the bit layout of a NaN-boxed
//! value:
//! ```text
//!                           ....--<| The type of inner value is represented by this.
//!                           |..|   | 11?? - Pointer, where ?? is the subtype of pointer:
//!                           |..|   |        b00 - Object, b01 - String,
//!                           |..|   |        b10 - Symbol, b11 - BigInt.
//!                           |..|   | 10?? - Non-pointer, where ?? is the subtype:
//!                           |..|   |        b01 - Integer32, b10 - Boolean,
//!                           |..|   |        b11 - Other
//!                           vvvv
//! bit index: 63   59   55   51   47   43   39   35   31 .. 3  0
//!            0000 0000 0000 0000 0000 0000 0000 0000 0000 .. 0000
//! +Inf       0111 1111 1111 0000 0000 0000 0000 0000 0000 .. 0000
//! -Inf       1111 1111 1111 0000 0000 0000 0000 0000 0000 .. 0000
//! NaN (q)    0111 1111 1111 1000 0000 0000 0000 0000 0000 .. 0000
//! Integer32  0111 1111 1111 1001 0000 0000 0000 0000 IIII .. IIII
//! False      0111 1111 1111 1010 0000 0000 0000 0000 0000 .. 0000
//! True       0111 1111 1111 1010 0000 0000 0000 0000 0000 .. 0001
//! Undefined  0111 1111 1111 1011 0000 0000 0000 0000 0000 .. 0000
//! Null       0111 1111 1111 1011 1111 1111 1111 1111 1111 .. 1111
//! Object     0111 1111 1111 1100 PPPP PPPP PPPP PPPP PPPP .. PPPP
//! String     0111 1111 1111 1101 PPPP PPPP PPPP PPPP PPPP .. PPPP
//! Symbol     0111 1111 1111 1110 PPPP PPPP PPPP PPPP PPPP .. PPPP
//! BigInt     0111 1111 1111 1111 PPPP PPPP PPPP PPPP PPPP .. PPPP
//! Float64    Any other value.
//! ```
//!
//! The pointers are assumed to never be NULL, and as such no clash
//! with regular NAN should happen.
#![allow(clippy::inline_always)]

use crate::{
    JsBigInt, JsObject, JsSymbol, JsVariant, bigint::RawBigInt, object::ErasedVTableObject,
    symbol::RawJsSymbol, value::Type,
};
use boa_gc::{Finalize, GcBox, Trace};
use boa_string::JsString;
use core::fmt;
use static_assertions::const_assert;
use std::{
    mem::{self, ManuallyDrop},
    ptr::{self, NonNull},
};

const _NAN_BOX_COMPAT_CHECK: () = const {
    // We can only NaN-box pointers that are 32 or 64 bits.
    assert!(
        size_of::<usize>() == size_of::<u64>() || size_of::<usize>() == size_of::<u32>(),
        "this platform is not compatible with a nan-boxed `JsValueInner`\n\
        enable the `jsvalue-enum` feature to use the enum-based `JsValueInner`"
    );

    // We cannot NaN-box pointers that are not 4-bytes aligned.
    assert!(
        align_of::<*mut ()>() >= 4,
        "this platform is not compatible with a nan-boxed `JsValueInner`\n\
        enable the `jsvalue-enum` feature to use the enum-based `JsValueInner`"
    );
};

/// Internal module for bit masks and constants.
///
/// All bit magic is done here.
mod bits {
    use std::ptr::NonNull;

    /// The mask for the bits that indicate if the value is a NaN-value.
    const MASK_NAN: u64 = 0x7FF0_0000_0000_0000;

    /// The mask for the bits that indicate the kind of the value.
    pub(super) const MASK_KIND: u64 = MASK_NAN | 0xF_0000_0000_0000;

    // The tag bits for the different kinds of values.
    const TAG_NAN: u64 = 0x8_0000_0000_0000;
    const TAG_INT32: u64 = 0x9_0000_0000_0000;
    const TAG_BOOLEAN: u64 = 0xA_0000_0000_0000;
    const TAG_OTHER: u64 = 0xB_0000_0000_0000;
    const TAG_OBJECT: u64 = 0xC_0000_0000_0000;
    const TAG_STRING: u64 = 0xD_0000_0000_0000;
    const TAG_SYMBOL: u64 = 0xE_0000_0000_0000;
    const TAG_BIGINT: u64 = 0xF_0000_0000_0000;

    // The low two tag bits distinguish the four pointer representations.
    pub(super) const POINTER_SUBTYPE: u64 = 0x3_0000_0000_0000;
    pub(super) const OBJECT_SUBTYPE: u64 = TAG_OBJECT & POINTER_SUBTYPE;
    pub(super) const STRING_SUBTYPE: u64 = TAG_STRING & POINTER_SUBTYPE;
    pub(super) const SYMBOL_SUBTYPE: u64 = TAG_SYMBOL & POINTER_SUBTYPE;
    pub(super) const BIGINT_SUBTYPE: u64 = TAG_BIGINT & POINTER_SUBTYPE;

    // The masks for the different kinds of tag bits.
    pub(super) const MASK_QUIET_NAN: u64 = MASK_NAN | TAG_NAN;
    pub(super) const MASK_INT32: u64 = MASK_NAN | TAG_INT32;
    pub(super) const MASK_BOOLEAN: u64 = MASK_NAN | TAG_BOOLEAN;
    pub(super) const MASK_OTHER: u64 = MASK_NAN | TAG_OTHER;
    pub(super) const MASK_OBJECT: u64 = MASK_NAN | TAG_OBJECT;
    pub(super) const MASK_STRING: u64 = MASK_NAN | TAG_STRING;
    pub(super) const MASK_SYMBOL: u64 = MASK_NAN | TAG_SYMBOL;
    pub(super) const MASK_BIGINT: u64 = MASK_NAN | TAG_BIGINT;

    // The masks for the different kinds of values.
    const MASK_INT32_VALUE: u64 = 0xFFFF_FFFF;
    pub(super) const MASK_POINTER_VALUE: u64 = 0x0000_FFFF_FFFF_FFFF;
    const MASK_BOOLEAN_VALUE: u64 = 1;

    // The JIT compares signed boxed words at the boolean, object and
    // string boundaries. Payloads never overlap the tag or sign bit.
    const _: () = {
        assert!(MASK_QUIET_NAN < MASK_INT32);
        assert!(MASK_INT32 + MASK_INT32_VALUE < MASK_BOOLEAN);
        assert!(MASK_BOOLEAN + MASK_BOOLEAN_VALUE < MASK_OTHER);
        assert!(MASK_OBJECT - MASK_OTHER > MASK_POINTER_VALUE);
        assert!(MASK_STRING - MASK_OBJECT == MASK_POINTER_VALUE + 1);
        assert!(MASK_SYMBOL - MASK_STRING == MASK_POINTER_VALUE + 1);
        assert!(MASK_BIGINT - MASK_SYMBOL == MASK_POINTER_VALUE + 1);
        assert!(MASK_BIGINT + MASK_POINTER_VALUE == i64::MAX as u64);
    };

    /// The constant undefined value.
    pub(super) const VALUE_UNDEFINED: u64 = MASK_OTHER;

    /// The constant null value. Placed at `MASK_OBJECT - 1` so:
    /// - `[VALUE_NULL, MASK_STRING - 1]` is a gap-free signed `i64` interval for `{ null } ∪ Objects`
    /// - `((bits + 1) >> 48) == (MASK_OBJECT >> 48)` tests `ObjectOrNull` with no 64-bit immediates
    ///   (object pointers are at least 4-byte aligned, so `bits + 1` never carries out of `MASK_OBJECT`)
    /// - bit 0 distinguishes `null` (`1`) from every aligned `JsObject` (`0`).
    pub(super) const VALUE_NULL: u64 = MASK_OTHER | MASK_POINTER_VALUE;

    /// The constant false value.
    pub(super) const VALUE_FALSE: u64 = MASK_BOOLEAN;

    /// The constant true value.
    pub(super) const VALUE_TRUE: u64 = MASK_BOOLEAN | 1;

    // The constant `-0` value.
    pub(super) const VALUE_NEGATIVE_ZERO: u64 = (-0f64).to_bits();

    /// Checks that a value is a valid boolean (either true or false).
    #[inline(always)]
    pub(super) const fn is_bool(value: u64) -> bool {
        value & MASK_KIND == MASK_BOOLEAN
    }

    /// Checks that a value is a valid float, not a tagged nan boxed value.
    #[inline(always)]
    pub(super) const fn is_float(value: u64) -> bool {
        // The sign does not affect the tag. All NaNs use the canonical tag,
        // and the non-float tags follow it.
        (value & MASK_KIND) <= (MASK_NAN | TAG_NAN)
    }

    /// Checks that a value is a negative zero (`-0`).
    #[inline(always)]
    pub(super) const fn is_negative_zero(value: u64) -> bool {
        value == VALUE_NEGATIVE_ZERO
    }

    /// Checks that a value is a valid integer32.
    #[inline(always)]
    pub(super) const fn is_integer32(value: u64) -> bool {
        value & MASK_KIND == MASK_INT32
    }

    /// Checks that a value is a valid `BigInt`.
    #[inline(always)]
    pub(super) const fn is_bigint(value: u64) -> bool {
        value & MASK_KIND == MASK_BIGINT
    }

    /// Checks that a value is a valid Object.
    #[inline(always)]
    pub(super) const fn is_object(value: u64) -> bool {
        value & MASK_KIND == MASK_OBJECT
    }

    /// Checks that a value is a valid Symbol.
    #[inline(always)]
    pub(super) const fn is_symbol(value: u64) -> bool {
        value & MASK_KIND == MASK_SYMBOL
    }

    /// Checks that a value is a valid String.
    #[inline(always)]
    pub(super) const fn is_string(value: u64) -> bool {
        value & MASK_KIND == MASK_STRING
    }

    /// Returns a tagged u64 of a 64-bits float.
    #[inline(always)]
    pub(super) const fn tag_f64(value: f64) -> u64 {
        if value.is_nan() {
            // Reduce any NAN to a canonical NAN representation.
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        }
    }

    /// Returns a tagged u64 of a 32-bits integer.
    #[inline(always)]
    pub(super) const fn tag_i32(value: i32) -> u64 {
        value as u64 & MASK_INT32_VALUE | MASK_INT32
    }

    /// Returns a i32-bits from a tagged integer.
    #[inline(always)]
    pub(super) const fn untag_i32(value: u64) -> i32 {
        value as i32
    }

    /// Returns a tagged u64 of a boolean.
    #[inline(always)]
    pub(super) const fn tag_bool(value: bool) -> u64 {
        value as u64 | MASK_BOOLEAN
    }

    /// Returns a boolean from a tagged value.
    #[inline(always)]
    pub(super) const fn untag_bool(value: u64) -> bool {
        value & MASK_BOOLEAN_VALUE != 0
    }

    #[inline(always)]
    pub(super) fn tag_pointer<T>(ptr: NonNull<T>, type_mask: u64) -> u64 {
        // Mark this as `cold` since on well-behaved platforms
        // this will never be called.
        #[cold]
        #[inline(never)]
        fn unsupported_platform() {
            panic!(
                "this platform is not compatible with a nan-boxed `JsValueInner`\n\
                enable the `jsvalue-enum` feature to use the enum-based `JsValueInner`"
            )
        }

        let value = ptr.addr().get() as u64;
        let value_masked: u64 = value & MASK_POINTER_VALUE;

        // Assert alignment and location of the pointer.
        // TODO: we may want to have nan-boxing be the default only on
        // certain platforms, and make it an unsafe operation
        // to manually enable the implementation.
        if value_masked != value {
            unsupported_platform();
        }

        value_masked | type_mask
    }

    /// Returns the pointer address of the inner value.
    #[inline(always)]
    pub(super) const fn untag_pointer(value: u64) -> usize {
        (value & MASK_POINTER_VALUE) as usize
    }
}

// Verify that all const values and masks are nan.
const_assert!(f64::from_bits(bits::VALUE_UNDEFINED).is_nan());
const_assert!(f64::from_bits(bits::VALUE_NULL).is_nan());
const_assert!(bits::VALUE_NULL + 1 == bits::MASK_OBJECT);
const_assert!(bits::VALUE_NULL & 1 == 1);
const_assert!(align_of::<GcBox<ErasedVTableObject>>() >= 4);
const_assert!(f64::from_bits(bits::VALUE_FALSE).is_nan());
const_assert!(f64::from_bits(bits::VALUE_TRUE).is_nan());
const_assert!(f64::from_bits(bits::MASK_INT32).is_nan());
const_assert!(f64::from_bits(bits::MASK_BOOLEAN).is_nan());
const_assert!(f64::from_bits(bits::MASK_OTHER).is_nan());
const_assert!(f64::from_bits(bits::MASK_OBJECT).is_nan());
const_assert!(f64::from_bits(bits::MASK_STRING).is_nan());
const_assert!(f64::from_bits(bits::MASK_SYMBOL).is_nan());
const_assert!(f64::from_bits(bits::MASK_BIGINT).is_nan());

/// A NaN-boxed [`JsValue`]'s inner.
#[cfg_attr(target_pointer_width = "64", repr(transparent))]
pub(crate) struct NanBoxedValue {
    #[cfg(target_pointer_width = "32")]
    half: u32,
    ptr: *mut (),
}

impl fmt::Debug for NanBoxedValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_variant() {
            JsVariant::Undefined => f.debug_tuple("Undefined").finish(),
            JsVariant::Null => f.debug_tuple("Null").finish(),
            JsVariant::Boolean(b) => f.debug_tuple("Boolean").field(&b).finish(),
            JsVariant::Float64(n) => f.debug_tuple("Float64").field(&n).finish(),
            JsVariant::Integer32(n) => f.debug_tuple("Integer32").field(&n).finish(),
            JsVariant::BigInt(n) => f.debug_tuple("BigInt").field(&n).finish(),
            JsVariant::Object(n) => f.debug_tuple("Object").field(&n).finish(),
            JsVariant::Symbol(n) => f.debug_tuple("Symbol").field(&n).finish(),
            JsVariant::String(n) => f.debug_tuple("String").field(&n).finish(),
        }
    }
}

impl Finalize for NanBoxedValue {}

// SAFETY: Only `JsObject` values contain a GC pointer. `as_object_unchecked` creates a
// `ManuallyDrop<JsObject>` without touching the reference count, and forwards `trace`,
// `trace_non_roots`, and `run_finalizer` directly.
unsafe impl Trace for NanBoxedValue {
    #[inline]
    unsafe fn trace(&self, tracer: &mut boa_gc::Tracer) {
        if self.is_object() {
            // SAFETY: Tag confirmed this is a `JsObject`.
            let object = unsafe { self.as_object_unchecked() };
            // SAFETY: Forwarding `Trace::trace` to the contained `JsObject`.
            unsafe { Trace::trace(&*object, tracer) };
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        if self.is_object() {
            // SAFETY: Tag confirmed this is a `JsObject`.
            let object = unsafe { self.as_object_unchecked() };
            // SAFETY: Forwarding `Trace::trace_non_roots` to the contained `JsObject`.
            unsafe { Trace::trace_non_roots(&*object) };
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        if self.is_object() {
            // SAFETY: Tag confirmed this is a `JsObject`.
            let object = unsafe { self.as_object_unchecked() };
            Trace::run_finalizer(&*object);
        }
    }
}

impl Clone for NanBoxedValue {
    #[inline(always)]
    fn clone(&self) -> Self {
        if let Some(copy) = self.clone_without_call() {
            return copy;
        }
        // SAFETY: Only strings, symbols and bigints need a separate retain.
        unsafe {
            if self.is_string() {
                mem::forget((*self.as_string_unchecked()).clone());
            } else {
                self.clone_symbol_or_bigint();
            }
        }

        Self {
            #[cfg(target_pointer_width = "32")]
            half: self.half,
            ptr: self.ptr,
        }
    }
}

impl NanBoxedValue {
    #[cold]
    #[inline(never)]
    unsafe fn clone_symbol_or_bigint(&self) {
        // SAFETY: Caller verified `self` is a Symbol or BigInt pointer value.
        unsafe {
            if self.is_symbol() {
                mem::forget((*self.as_symbol_unchecked()).clone());
            } else {
                debug_assert!(self.is_bigint());
                mem::forget((*self.as_bigint_unchecked()).clone());
            }
        }
    }
    /// What `==` and `===` look at to tell the types of two values apart.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    pub(crate) fn equality_kind(&self) -> crate::value::EqualityKind {
        use crate::value::EqualityKind;
        let value = self.value();
        match value & bits::MASK_KIND {
            bits::MASK_BOOLEAN => EqualityKind::Boolean,
            bits::MASK_OTHER if value == bits::VALUE_NULL => EqualityKind::Null,
            bits::MASK_OTHER => EqualityKind::Undefined,
            bits::MASK_OBJECT => EqualityKind::Object,
            bits::MASK_STRING | bits::MASK_SYMBOL | bits::MASK_BIGINT => EqualityKind::Other,
            // Integers and every float.
            _ => EqualityKind::Number,
        }
    }

    /// Clones a value when the copy needs no function call: a value without a heap reference,
    /// or an object, whose copy only counts one more reference. `None` for a string, a symbol
    /// and a bigint.
    #[inline(always)]
    pub(crate) fn clone_without_call(&self) -> Option<Self> {
        // Signed order puts negative numbers below every pointer. The
        // object and string tags bound precisely the range of object words.
        let raw = self.value();
        if raw.cast_signed() >= bits::MASK_OBJECT.cast_signed() {
            if raw >= bits::MASK_STRING {
                return None;
            }
            // SAFETY: the tag says that this is an object. The handle is forgotten, so the
            // count that it added stays with the copy.
            unsafe {
                mem::forget((*self.as_object_unchecked()).clone());
            }
        }
        Some(Self {
            #[cfg(target_pointer_width = "32")]
            half: self.half,
            ptr: self.ptr,
        })
    }

    /// Releases this value, handling primitives and `JsObject` inline and outlining
    /// non-object heap types (`String`, `Symbol`, `BigInt`).
    #[inline(always)]
    pub(crate) fn release(self) {
        let bits = self.value();
        if bits & bits::MASK_OBJECT != bits::MASK_OBJECT {
            mem::forget(self);
            return;
        }
        if bits & bits::POINTER_SUBTYPE == bits::OBJECT_SUBTYPE {
            // SAFETY: Tag confirmed this is a `JsObject`. Ownership moves out of `self`.
            let object = unsafe { ManuallyDrop::into_inner(self.as_object_unchecked()) };
            mem::forget(self);
            drop(object);
            return;
        }
        Self::release_other(self);
    }

    #[cold]
    #[inline(never)]
    fn release_other(value: Self) {
        drop(value);
    }

    /// Returns whether this value owns a reference to heap storage.
    #[inline(always)]
    pub(crate) fn has_pointer(&self) -> bool {
        // The four pointer tags share the exponent and the top two tag bits.
        self.value() & bits::MASK_OBJECT == bits::MASK_OBJECT
    }

    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_KIND_MASK: u64 = bits::MASK_KIND;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_INT32_TAG: u64 = bits::MASK_INT32;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_BOOLEAN_TAG: u64 = bits::MASK_BOOLEAN;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_NULLISH_TAG: u64 = bits::MASK_OTHER;

    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_NULL_BITS: u64 = bits::VALUE_NULL;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_FIRST_POINTER_TAG: u64 = bits::MASK_OBJECT;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_STRING_TAG: u64 = bits::MASK_STRING;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_SYMBOL_TAG: u64 = bits::MASK_SYMBOL;
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) const JIT_POINTER_MASK: u64 = bits::MASK_POINTER_VALUE;

    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    #[inline]
    pub(crate) fn jit_bits(&self) -> u64 {
        // Native code may round-trip a live tagged pointer through an integer
        // register and spill it back into a borrowed JsValue for a helper.
        self.ptr.expose_provenance() as u64
    }

    /// # Safety
    /// The bits must encode a valid non-owning value.
    #[cfg(all(feature = "jit", target_pointer_width = "64"))]
    pub(crate) unsafe fn from_jit_primitive(bits: u64) -> Self {
        debug_assert!(bits & bits::MASK_KIND < bits::MASK_OBJECT);
        Self::from_inner_unchecked(bits)
    }

    /// Creates a new `NanBoxedValue` from an u64 value without checking the validity
    /// of the value.
    #[must_use]
    #[inline(always)]
    const fn from_inner_unchecked(inner: u64) -> Self {
        Self {
            #[cfg(target_pointer_width = "32")]
            half: (inner >> 32) as u32,
            ptr: ptr::without_provenance_mut(inner as usize),
        }
    }

    /// Creates a new `NanBoxedValue` from a pointer to an object-like and the tagged address of that
    /// pointer.
    ///
    /// This preserves the provenance of the original pointer.
    fn from_object_like<T>(ptr: NonNull<T>, addr: u64) -> Self {
        Self {
            #[cfg(target_pointer_width = "32")]
            half: (addr >> 32) as u32,
            ptr: ptr.cast::<()>().as_ptr().with_addr(addr as usize),
        }
    }

    /// Returns the value contained within this structure as a `u64`.
    #[must_use]
    #[inline(always)]
    fn value(&self) -> u64 {
        let value = self.ptr.addr() as u64;

        #[cfg(target_pointer_width = "32")]
        let value = ((self.half as u64) << 32) | value;

        value
    }

    /// Returns a `InnerValue` from a Null.
    #[must_use]
    #[inline(always)]
    pub(crate) const fn null() -> Self {
        Self::from_inner_unchecked(bits::VALUE_NULL)
    }

    /// Returns a `InnerValue` from an undefined.
    #[must_use]
    #[inline(always)]
    pub(crate) const fn undefined() -> Self {
        Self::from_inner_unchecked(bits::VALUE_UNDEFINED)
    }

    /// Returns a `InnerValue` from a 64-bits float. If the float is `NaN`,
    /// it will be reduced to a canonical `NaN` representation.
    #[must_use]
    #[inline(always)]
    pub(crate) const fn float64(value: f64) -> Self {
        Self::from_inner_unchecked(bits::tag_f64(value))
    }

    /// Returns a `InnerValue` from a 32-bits integer.
    #[must_use]
    #[inline(always)]
    pub(crate) const fn integer32(value: i32) -> Self {
        Self::from_inner_unchecked(bits::tag_i32(value))
    }

    /// Returns a `InnerValue` from a boolean.
    #[must_use]
    #[inline(always)]
    pub(crate) const fn boolean(value: bool) -> Self {
        Self::from_inner_unchecked(bits::tag_bool(value))
    }

    /// Returns a `InnerValue` from a boxed [`JsBigInt`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn bigint(value: JsBigInt) -> Self {
        let ptr = value.into_raw();
        let addr = bits::tag_pointer(ptr, bits::MASK_BIGINT);
        Self::from_object_like(ptr, addr)
    }

    /// Returns a `InnerValue` from a boxed [`JsObject`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn object(value: JsObject) -> Self {
        let ptr = value.into_raw();
        let addr = bits::tag_pointer(ptr, bits::MASK_OBJECT);
        Self::from_object_like(ptr, addr)
    }

    /// Returns a `InnerValue` from a boxed [`JsSymbol`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn symbol(value: JsSymbol) -> Self {
        let ptr = value.into_raw();
        let addr = bits::tag_pointer(ptr, bits::MASK_SYMBOL);
        Self::from_object_like(ptr, addr)
    }

    /// Returns a `InnerValue` from a boxed [`JsString`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn string(value: JsString) -> Self {
        let ptr = value.into_raw();
        let addr = bits::tag_pointer(ptr, bits::MASK_STRING);
        Self::from_object_like(ptr, addr)
    }

    /// Returns true if a value is undefined.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_undefined(&self) -> bool {
        self.value() == bits::VALUE_UNDEFINED
    }

    /// Returns true if a value is null.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_null(&self) -> bool {
        self.value() == bits::VALUE_NULL
    }

    /// Returns true if a value is null or undefined.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_null_or_undefined(&self) -> bool {
        self.value() & bits::MASK_KIND == bits::MASK_OTHER
    }

    /// Returns true if a value is a boolean.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_bool(&self) -> bool {
        bits::is_bool(self.value())
    }

    /// Returns true if a value is a 64-bits float.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_float64(&self) -> bool {
        bits::is_float(self.value())
    }

    /// Returns true if a value is negative zero (`-0.0`).
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_negative_zero(&self) -> bool {
        bits::is_negative_zero(self.value())
    }

    /// Returns true if a value is a 32-bits integer.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_integer32(&self) -> bool {
        bits::is_integer32(self.value())
    }

    /// Returns true if a value is a [`JsBigInt`]. A `NaN` will not match here.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_bigint(&self) -> bool {
        bits::is_bigint(self.value())
    }

    /// Returns true if a value is a boxed Object.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_object(&self) -> bool {
        bits::is_object(self.value())
    }

    /// An object has one tagged pointer representation, distinct from all primitives.
    #[inline]
    pub(crate) fn same_object(&self, other: &Self) -> bool {
        self.is_object() && self.value() == other.value()
    }

    /// Returns true if a value is a boxed Symbol.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_symbol(&self) -> bool {
        bits::is_symbol(self.value())
    }

    /// Returns true if a value is a boxed String.
    #[must_use]
    #[inline(always)]
    pub(crate) fn is_string(&self) -> bool {
        bits::is_string(self.value())
    }

    /// Returns the [`Type`] of this value using only the tag bits,
    /// without extracting or cloning the inner value.
    #[must_use]
    #[inline(always)]
    pub(crate) fn get_type(&self) -> Type {
        match self.value() & bits::MASK_KIND {
            bits::MASK_OBJECT => Type::Object,
            bits::MASK_STRING => Type::String,
            bits::MASK_SYMBOL => Type::Symbol,
            bits::MASK_BIGINT => Type::BigInt,
            bits::MASK_BOOLEAN => Type::Boolean,
            bits::MASK_OTHER => match self.value() {
                bits::VALUE_NULL => Type::Null,
                _ => Type::Undefined,
            },
            // Same arm as below.
            // bits::MASK_INT32 => Type::Number,
            _ => Type::Number, // Float64
        }
    }

    /// Returns the value as a f64 if it is a float.
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_float64(&self) -> Option<f64> {
        if self.is_float64() {
            Some(f64::from_bits(self.value()))
        } else {
            None
        }
    }

    /// Returns the value as an i32 if it is an integer.
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_integer32(&self) -> Option<i32> {
        if self.is_integer32() {
            Some(bits::untag_i32(self.value()))
        } else {
            None
        }
    }

    /// Returns the value as a boolean if it is a boolean.
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self.value() {
            bits::VALUE_FALSE => Some(false),
            bits::VALUE_TRUE => Some(true),
            _ => None,
        }
    }

    /// Returns the value as a boxed [`JsBigInt`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_bigint(&self) -> Option<JsBigInt> {
        if self.is_bigint() {
            // SAFETY: the inner address must hold a valid, non-null JsBigInt.
            unsafe { Some((*self.as_bigint_unchecked()).clone()) }
        } else {
            None
        }
    }

    /// Returns the value as a [`JsBigInt`] without checking the inner tag.
    ///
    /// # Safety
    ///
    /// The inner value must be a valid `JsBigInt`.
    #[must_use]
    #[inline(always)]
    unsafe fn as_bigint_unchecked(&self) -> ManuallyDrop<JsBigInt> {
        let addr = bits::untag_pointer(self.value());
        // SAFETY: This is guaranteed by the caller.
        unsafe {
            ManuallyDrop::new(JsBigInt::from_raw(
                self.ptr.with_addr(addr).cast::<RawBigInt>().cast_const(),
            ))
        }
    }

    /// Returns the value as a boxed [`JsObject`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_object(&self) -> Option<JsObject> {
        if self.is_object() {
            // SAFETY: the inner address must hold a valid, non-null JsObject.
            unsafe { Some((*self.as_object_unchecked()).clone()) }
        } else {
            None
        }
    }

    /// Returns the value as a boxed [`JsObject`] without checking the inner tag.
    ///
    /// # Safety
    ///
    /// The inner value must be a valid `JsObject`.
    #[must_use]
    #[inline(always)]
    pub(crate) unsafe fn as_object_unchecked(&self) -> ManuallyDrop<JsObject> {
        let addr = bits::untag_pointer(self.value());
        // SAFETY: This is guaranteed by the caller.
        unsafe {
            ManuallyDrop::new(JsObject::from_raw(NonNull::new_unchecked(
                self.ptr.with_addr(addr).cast::<GcBox<ErasedVTableObject>>(),
            )))
        }
    }

    /// Returns the value as a [`JsSymbol`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_symbol(&self) -> Option<JsSymbol> {
        if self.is_symbol() {
            // SAFETY: the inner address must hold a valid, non-null JsSymbol.
            unsafe { Some((*self.as_symbol_unchecked()).clone()) }
        } else {
            None
        }
    }

    /// Returns the value as a [`JsSymbol`] without checking the inner tag.
    ///
    /// # Safety
    ///
    /// The inner value must be a valid `JsSymbol`.
    #[must_use]
    #[inline(always)]
    unsafe fn as_symbol_unchecked(&self) -> ManuallyDrop<JsSymbol> {
        let addr = bits::untag_pointer(self.value());
        // SAFETY: This is guaranteed by the caller.
        unsafe {
            ManuallyDrop::new(JsSymbol::from_raw(NonNull::new_unchecked(
                self.ptr.with_addr(addr).cast::<RawJsSymbol>(),
            )))
        }
    }

    /// Returns the value as a boxed [`JsString`].
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_string(&self) -> Option<JsString> {
        if self.is_string() {
            // SAFETY: the inner address must hold a valid, non-null JsString.
            unsafe { Some((*self.as_string_unchecked()).clone()) }
        } else {
            None
        }
    }

    /// Returns the string of the value without taking a reference. The caller must not drop
    /// the result, and it must not outlive the value.
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_string_borrowed(&self) -> Option<ManuallyDrop<JsString>> {
        if self.is_string() {
            // SAFETY: the tag says that the address holds a valid, non-null JsString.
            Some(unsafe { self.as_string_unchecked() })
        } else {
            None
        }
    }

    /// Returns the value as a [`JsString`] without checking the inner tag.
    ///
    /// # Safety
    ///
    /// The inner value must be a valid `JsString`.
    #[must_use]
    #[inline(always)]
    unsafe fn as_string_unchecked(&self) -> ManuallyDrop<JsString> {
        let addr = bits::untag_pointer(self.value());
        // SAFETY: the inner address must hold a valid, non-null JsString.
        unsafe {
            ManuallyDrop::new(JsString::from_raw(NonNull::new_unchecked(
                self.ptr.with_addr(addr).cast(),
            )))
        }
    }

    /// Converts the value to a boolean without cloning pointer types.
    ///
    /// Objects and Symbols are always truthy. For `String` and `BigInt`,
    /// the pointer is temporarily reconstructed via [`ManuallyDrop`] to
    /// call `is_empty()` / `is_zero()` without touching the refcount.
    #[must_use]
    #[inline(always)]
    pub(crate) fn to_boolean(&self) -> bool {
        match self.value() & bits::MASK_KIND {
            // Symbols are always truthy.
            bits::MASK_SYMBOL => true,
            // Objects are truthy, unless they have [[IsHTMLDDA]] (Annex B §B.3.6.1).
            bits::MASK_OBJECT => {
                #[cfg(feature = "annex-b")]
                {
                    // SAFETY: tag confirmed this is an Object.
                    if unsafe { self.as_object_unchecked().is_html_dda() } {
                        return false;
                    }
                }
                true
            }
            // Null and Undefined are always falsy.
            bits::MASK_OTHER => false,
            bits::MASK_INT32 => bits::untag_i32(self.value()) != 0,
            bits::MASK_BOOLEAN => bits::untag_bool(self.value()),
            bits::MASK_STRING => {
                // SAFETY: tag confirmed this is a String.
                unsafe { !self.as_string_unchecked().is_empty() }
            }
            bits::MASK_BIGINT => {
                // SAFETY: tag confirmed this is a BigInt.
                unsafe { !self.as_bigint_unchecked().is_zero() }
            }
            // Float64: falsy if 0.0, -0.0, or NaN.
            _ => {
                let f = f64::from_bits(self.value());
                f != 0.0 && !f.is_nan()
            }
        }
    }

    /// Returns the [`JsVariant`] of this inner value.
    #[must_use]
    #[inline(always)]
    pub(crate) fn as_variant(&self) -> JsVariant {
        match self.value() & bits::MASK_KIND {
            bits::MASK_OBJECT => {
                JsVariant::Object(unsafe { (*self.as_object_unchecked()).clone() })
            }
            bits::MASK_STRING => {
                JsVariant::String(unsafe { (*self.as_string_unchecked()).clone() })
            }
            bits::MASK_SYMBOL => {
                JsVariant::Symbol(unsafe { (*self.as_symbol_unchecked()).clone() })
            }
            bits::MASK_BIGINT => {
                JsVariant::BigInt(unsafe { (*self.as_bigint_unchecked()).clone() })
            }
            bits::MASK_INT32 => JsVariant::Integer32(bits::untag_i32(self.value())),
            bits::MASK_BOOLEAN => JsVariant::Boolean(bits::untag_bool(self.value())),
            bits::MASK_OTHER => match self.value() {
                bits::VALUE_NULL => JsVariant::Null,
                _ => JsVariant::Undefined,
            },
            _ => JsVariant::Float64(f64::from_bits(self.value())),
        }
    }
}

impl NanBoxedValue {
    /// Strict equality (`===`) operating directly on NaN-boxed bits without cloning handles.
    #[inline]
    pub(crate) fn strict_equals(&self, other: &Self) -> bool {
        let a = self.value();
        let b = other.value();
        if a == b {
            // All non-NaN bit patterns are strictly equal to themselves; canonical NaN is the
            // only NaN representation stored in `NanBoxedValue`.
            return (a & bits::MASK_KIND) != bits::MASK_QUIET_NAN;
        }

        let ka = a & bits::MASK_KIND;
        let kb = b & bits::MASK_KIND;

        // Numeric comparison: float64 (<= MASK_NAN) or integer32 (MASK_INT32).
        if ka <= bits::MASK_INT32 {
            if kb > bits::MASK_INT32 {
                return false;
            }
            // Two distinct Integer32 values are never equal.
            if ka == bits::MASK_INT32 && kb == bits::MASK_INT32 {
                return false;
            }
            let x = if ka == bits::MASK_INT32 {
                f64::from(bits::untag_i32(a))
            } else {
                f64::from_bits(a)
            };
            let y = if kb == bits::MASK_INT32 {
                f64::from(bits::untag_i32(b))
            } else {
                f64::from_bits(b)
            };
            #[allow(clippy::float_cmp)]
            return x == y;
        }

        // Non-numeric values with different kinds (or non-identical Object/Bool/Null/Undefined/Symbol)
        // are never strictly equal.
        if ka != kb {
            return false;
        }

        match ka {
            bits::MASK_STRING => {
                // SAFETY: Both values have `MASK_STRING` tag.
                unsafe { *self.as_string_unchecked() == *other.as_string_unchecked() }
            }
            bits::MASK_BIGINT => {
                // SAFETY: Both values have `MASK_BIGINT` tag.
                unsafe {
                    JsBigInt::equal(&self.as_bigint_unchecked(), &other.as_bigint_unchecked())
                }
            }
            _ => false,
        }
    }

    /// Returns `true` iff this value owns a non-GC heap resource (`JsString`, `JsSymbol`, or
    /// `JsBigInt`) that requires `Rc` drop cleanup even when `JsObject` edges are uncounted.
    #[inline(always)]
    pub(crate) fn is_non_gc_owned(&self) -> bool {
        self.value().cast_signed() >= bits::MASK_STRING.cast_signed()
    }

    /// Clones this value into an uncounted-object slot: primitives and `JsObject` copy bitwise
    /// without touching `GcHeader::ref_count`, while `JsString`/`JsSymbol`/`JsBigInt` clone
    /// normally.
    #[inline(always)]
    pub(crate) fn clone_uncounted_object_slot(&self) -> ManuallyDrop<Self> {
        if self.is_non_gc_owned() {
            ManuallyDrop::new(self.clone())
        } else {
            ManuallyDrop::new(Self { ptr: self.ptr })
        }
    }

    /// Skip finalized objects and immediates, and release shared or static strings.
    ///
    /// # Safety
    ///
    /// Only during sweep, after object edges have been finalized. On success,
    /// the caller must never use or drop this slot again. On failure, it is
    /// untouched and holds a string, symbol or bigint.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    pub(crate) unsafe fn try_drop_in_sweep_fast(&mut self) -> bool {
        if self.value().cast_signed() < bits::MASK_STRING.cast_signed() {
            return true;
        }
        // SAFETY: The only pointer between the string and symbol tags is a
        // string. The caller relinquishes ownership on success.
        self.value() < bits::MASK_SYMBOL && unsafe { self.as_string_unchecked().try_drop_fast() }
    }

    /// Attempts to finalize/drop a `NanBoxedValue` inline during GC sweep without leaving the
    /// leaf path.
    ///
    /// Handles primitives, `JsObject` (via `cursor`), and static/shared `JsString` inline in a
    /// single tag read. Returns `false` only for uniquely-owned strings, symbols, or bigints,
    /// leaving `self` untouched for the slow-path continuation.
    ///
    /// # Safety
    ///
    /// Must only be called during GC sweep (`!boa_gc::finalizer_safe()`). If this returns `true`,
    /// `self` must not be accessed or dropped again.
    #[cfg(not(feature = "trace"))]
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub(crate) unsafe fn try_finalize_in_sweep_fast(
        &mut self,
        cursor: &mut boa_gc::CascadeCursor<'_>,
    ) -> bool {
        if self.is_object() {
            // SAFETY: Tag confirmed `JsObject`.
            let object = unsafe { self.as_object_unchecked() };
            object.finalize_with_cascade_cursor(cursor);
            return true;
        }
        // SAFETY: No object edge remains to finalize.
        unsafe { self.try_drop_in_sweep_fast() }
    }

    /// Drops a known-string `NanBoxedValue` directly without going through `drop_pointer`.
    ///
    /// # Safety
    ///
    /// `self.is_string()` must be `true`, and `self` must not be accessed or dropped again.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) unsafe fn drop_string_in_place(&mut self) {
        debug_assert!(self.is_string());
        // SAFETY: Caller guarantees `self` is a `JsString` and will not be dropped again.
        unsafe { ManuallyDrop::into_inner(self.as_string_unchecked()) };
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::needless_pass_by_value)]
    fn drop_string_slow(value: ManuallyDrop<Self>) {
        // SAFETY: Caller verified `STRING_SUBTYPE` and refcount == 1.
        unsafe { ManuallyDrop::into_inner(value.as_string_unchecked()) };
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::needless_pass_by_value)]
    fn drop_symbol_or_bigint(value: ManuallyDrop<Self>) {
        if value.value() & bits::POINTER_SUBTYPE == bits::SYMBOL_SUBTYPE {
            // SAFETY: Tag confirmed `SYMBOL_SUBTYPE`.
            unsafe { ManuallyDrop::into_inner(value.as_symbol_unchecked()) };
        } else {
            // SAFETY: Remaining pointer subtype is `BIGINT_SUBTYPE`.
            unsafe { ManuallyDrop::into_inner(value.as_bigint_unchecked()) };
        }
    }

    // Passed by value intentionally so callers keep the 64-bit NaN-boxed word
    // in a register instead of spilling to a stack slot for a reference.
    #[cold]
    #[inline(never)]
    #[allow(clippy::needless_pass_by_value)]
    fn drop_pointer(value: ManuallyDrop<Self>) {
        match value.value() & bits::POINTER_SUBTYPE {
            bits::OBJECT_SUBTYPE => {
                unsafe { ManuallyDrop::into_inner(value.as_object_unchecked()) };
            }
            bits::STRING_SUBTYPE => {
                // Keep `drop_pointer` a leaf function for static and shared strings.
                let mut string = unsafe { value.as_string_unchecked() };
                if !unsafe { string.try_drop_fast() } {
                    Self::drop_string_slow(value);
                }
            }
            bits::SYMBOL_SUBTYPE | bits::BIGINT_SUBTYPE => {
                Self::drop_symbol_or_bigint(value);
            }
            _ => unreachable!("pointer subtype uses two bits"),
        }
    }
}

impl Drop for NanBoxedValue {
    #[inline(always)]
    fn drop(&mut self) {
        if self.has_pointer() {
            Self::drop_pointer(ManuallyDrop::new(Self {
                #[cfg(target_pointer_width = "32")]
                half: self.half,
                ptr: self.ptr,
            }));
        }
    }
}

#[cfg(test)]
macro_rules! assert_type {
    (@@is $value: ident, $u: literal, $n: literal, $b: literal, $i: literal, $f: literal, $bi: literal, $s: literal, $o: literal, $sy: literal) => {
        assert_eq!($u  != 0, $value.is_undefined());
        assert_eq!($n  != 0, $value.is_null());
        assert_eq!($b  != 0, $value.is_bool());
        assert_eq!($i  != 0, $value.is_integer32());
        assert_eq!($f  != 0, $value.is_float64());
        assert_eq!($bi != 0, $value.is_bigint());
        assert_eq!($s  != 0, $value.is_string());
        assert_eq!($o  != 0, $value.is_object());
        assert_eq!($sy != 0, $value.is_symbol());
    };
    (@@as $value: ident, $u: literal, $n: literal, $b: literal, $i: literal, $f: literal, $bi: literal, $s: literal, $o: literal, $sy: literal) => {
        if $b  == 0 { assert_eq!($value.as_bool(), None); }
        if $i  == 0 { assert_eq!($value.as_integer32(), None); }
        if $f  == 0 { assert_eq!($value.as_float64(), None); }
        if $bi == 0 { assert_eq!($value.as_bigint(), None); }
        if $s  == 0 { assert_eq!($value.as_string(), None); }
        if $o  == 0 { assert_eq!($value.as_object(), None); }
        if $sy == 0 { assert_eq!($value.as_symbol(), None); }
    };
    ($value: ident is undefined) => {
        assert_type!(@@is $value, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!($value.as_variant(), JsVariant::Undefined);
    };
    ($value: ident is null) => {
        assert_type!(@@is $value, 0, 1, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!($value.as_variant(), JsVariant::Null);
    };
    ($value: ident is bool($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 1, 0, 0, 0, 0, 0, 0);
        assert_type!(@@as $value, 0, 0, 1, 0, 0, 0, 0, 0, 0);
        assert_eq!(Some($scalar), $value.as_bool());
        assert_eq!($value.as_variant(), JsVariant::Boolean($scalar));
    };
    ($value: ident is integer($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 1, 0, 0, 0, 0, 0);
        assert_type!(@@as $value, 0, 0, 0, 1, 0, 0, 0, 0, 0);
        assert_eq!(Some($scalar), $value.as_integer32());
        assert_eq!($value.as_variant(), JsVariant::Integer32($scalar));
    };
    ($value: ident is float($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 1, 0, 0, 0, 0);
        assert_type!(@@as $value, 0, 0, 0, 0, 1, 0, 0, 0, 0);
        assert_eq!(Some($scalar), $value.as_float64());
        // Verify parity.
        assert_eq!(Some(1.0 / $scalar), $value.as_float64().map(|f| 1.0 / f));
        assert_eq!($value.as_variant(), JsVariant::Float64($scalar));

        // Verify that the clone is still the same.
        let new_value = $value.clone();

        assert_eq!(Some($scalar), new_value.as_float64());
        assert_eq!($value.as_float64(), new_value.as_float64());
        // Verify parity.
        assert_eq!(Some(1.0 / $scalar), new_value.as_float64().map(|f| 1.0 / f));
        assert_eq!(new_value.as_variant(), JsVariant::Float64($scalar));

        let JsVariant::Float64(new_scalar) = new_value.as_variant() else {
            panic!("Expected Float64, got {:?}", new_value.as_variant());
        };
        assert_eq!(Some(new_scalar), new_value.as_float64());
        assert_eq!($value.as_float64(), new_value.as_float64());
        // Verify parity.
        assert_eq!(Some(1.0 / new_scalar), new_value.as_float64().map(|f| 1.0 / f));
        assert_eq!(new_value.as_variant(), JsVariant::Float64(new_scalar));
    };
    ($value: ident is nan) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 1, 0, 0, 0, 0);
        assert_type!(@@as $value, 0, 0, 0, 0, 1, 0, 0, 0, 0);
        assert!($value.as_float64().unwrap().is_nan());
        assert!(matches!($value.as_variant(), JsVariant::Float64(f) if f.is_nan()));
    };
    ($value: ident is bigint($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 0, 1, 0, 0, 0);
        assert_type!(@@as $value, 0, 0, 0, 0, 0, 1, 0, 0, 0);
        assert_eq!(Some(&$scalar), $value.as_bigint().as_ref());
        assert_eq!($value.as_variant(), JsVariant::BigInt($scalar));
    };
    ($value: ident is object($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 0, 0, 0, 1, 0);
        assert_type!(@@as $value, 0, 0, 0, 0, 0, 0, 0, 1, 0);
        assert_eq!(Some(&$scalar), $value.as_object().as_ref());
        assert_eq!($value.as_variant(), JsVariant::Object($scalar));
    };
    ($value: ident is symbol($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 0, 0, 0, 0, 1);
        assert_type!(@@as $value, 0, 0, 0, 0, 0, 0, 0, 0, 1);
        assert_eq!(Some(&$scalar), $value.as_symbol().as_ref());
        assert_eq!($value.as_variant(), JsVariant::Symbol($scalar));
    };
    ($value: ident is string($scalar: ident)) => {
        assert_type!(@@is $value, 0, 0, 0, 0, 0, 0, 1, 0, 0);
        assert_type!(@@as $value, 0, 0, 0, 0, 0, 0, 1, 0, 0);
        assert_eq!(Some(&$scalar), $value.as_string().as_ref());
        assert_eq!($value.as_variant(), JsVariant::String($scalar));
    };
}

#[test]
fn clone_preserves_words_and_retains_the_right_owners() {
    for value in [
        NanBoxedValue::null(),
        NanBoxedValue::undefined(),
        NanBoxedValue::boolean(true),
        NanBoxedValue::integer32(i32::MIN),
        NanBoxedValue::float64(-0.0),
        NanBoxedValue::float64(f64::NEG_INFINITY),
        NanBoxedValue::float64(f64::INFINITY),
        NanBoxedValue::float64(f64::from_bits(u64::MAX)),
        NanBoxedValue::object(JsObject::with_null_proto()),
        NanBoxedValue::string(JsString::from("allocated text")),
        NanBoxedValue::symbol(JsSymbol::new(Some(JsString::from("token"))).unwrap()),
        NanBoxedValue::bigint(JsBigInt::from(-42)),
    ] {
        let bits = value.value();
        let fast = value.clone_without_call();
        assert_eq!(
            fast.is_none(),
            value.is_string() || value.is_symbol() || value.is_bigint()
        );
        if let Some(fast) = fast {
            assert_eq!(fast.value(), bits);
        }
        let weak = value.as_object().map(|obj| obj.downgrade());
        let copy = value.clone();
        drop(value);
        assert_eq!(copy.value(), bits);
        if let Some(weak) = weak {
            boa_gc::force_collect();
            assert!(weak.upgrade().is_some());
            drop(copy);
            boa_gc::force_collect();
            assert!(weak.upgrade().is_none());
        } else if let Some(string) = copy.as_string() {
            assert_eq!(string, JsString::from("allocated text"));
        } else if let Some(symbol) = copy.as_symbol() {
            assert_eq!(symbol.description(), Some(JsString::from("token")));
        } else if let Some(bigint) = copy.as_bigint() {
            assert_eq!(bigint, JsBigInt::from(-42));
        }
    }
}

#[test]
fn null() {
    let v = NanBoxedValue::null();
    assert_type!(v is null);
}

#[test]
fn undefined() {
    let v = NanBoxedValue::undefined();
    assert_type!(v is undefined);
}

#[test]
fn boolean() {
    let v = NanBoxedValue::boolean(true);
    assert_type!(v is bool(true));

    let v = NanBoxedValue::boolean(false);
    assert_type!(v is bool(false));
}

#[test]
fn integer() {
    fn assert_integer(i: i32) {
        let v = NanBoxedValue::integer32(i);
        assert_type!(v is integer(i));
    }

    assert_integer(0);
    assert_integer(1);
    assert_integer(-1);
    assert_integer(42);
    assert_integer(-42);
    assert_integer(i32::MAX);
    assert_integer(i32::MIN);
    assert_integer(i32::MAX - 1);
    assert_integer(i32::MIN + 1);
}

#[test]
#[allow(clippy::float_cmp)]
fn float() {
    fn assert_float(f: f64) {
        let v = NanBoxedValue::float64(f);
        assert_type!(v is float(f));
    }

    assert_float(0.0);
    assert_float(-0.0);
    assert_float(0.1 + 0.2);
    assert_float(-42.123);
    assert_float(f64::MAX);
    assert_float(f64::from_bits(1));
    assert_float(f64::INFINITY);
    assert_float(f64::NEG_INFINITY);

    // Some edge cases around zeroes.
    let neg_zero = NanBoxedValue::float64(-0.0);
    assert!(neg_zero.as_float64().unwrap().is_sign_negative());
    assert_eq!(0.0f64, neg_zero.as_float64().unwrap());

    let pos_zero = NanBoxedValue::float64(0.0);
    assert!(!pos_zero.as_float64().unwrap().is_sign_negative());
    assert_eq!(0.0f64, pos_zero.as_float64().unwrap());

    assert_eq!(pos_zero.as_float64(), neg_zero.as_float64());

    let nan = NanBoxedValue::float64(f64::NAN);
    assert_type!(nan is nan);

    let nan = NanBoxedValue::float64(f64::from_bits(u64::MAX));
    assert_type!(nan is nan);
}

#[test]
fn bigint() {
    let bigint = JsBigInt::from(42);
    let v = NanBoxedValue::bigint(bigint.clone());
    assert_type!(v is bigint(bigint));
}

#[test]
fn object() {
    let object = JsObject::with_null_proto();
    let v = NanBoxedValue::object(object.clone());
    assert_type!(v is object(object));
}

#[test]
fn string() {
    let str = crate::js_string!("Hello World");
    let v = NanBoxedValue::string(str.clone());
    assert_type!(v is string(str));
}

#[test]
fn symbol() {
    let sym = JsSymbol::new(Some(JsString::from("Hello World"))).unwrap();
    let v = NanBoxedValue::symbol(sym.clone());
    assert_type!(v is symbol(sym));

    let sym = JsSymbol::new(None).unwrap();
    let v = NanBoxedValue::symbol(sym.clone());
    assert_type!(v is symbol(sym));
}

//! Implementations of discarded `RegExp` calls fused by the boxed baseline.

use super::{
    IntrinsicSlot, Intrinsics, JsObject, JsString, JsValue, MatchSummary, Number, RegExp,
    RegExpFlags, RegExpPrototypeSlots, Regex, Shape, with_literal_entry,
};
use crate::js_string;
use boa_gc::{Finalize, Trace};
use std::rc::Rc;

#[derive(Debug, Trace, Finalize)]
pub(super) struct StringReplaceGuard {
    prototype: JsObject,
    shape: Shape,
    replace: IntrinsicSlot,
}

impl StringReplaceGuard {
    pub(super) fn new(intrinsics: &Intrinsics) -> Self {
        let prototype = intrinsics.constructors().string().prototype();
        let object = prototype.borrow();
        let shape = object.shape();
        let replace = IntrinsicSlot::new(
            shape,
            &object.properties().storage,
            &js_string!("replace").into(),
        );
        Self {
            prototype: prototype.clone(),
            shape: shape.clone(),
            replace,
        }
    }

    #[inline]
    fn is_original(&self) -> bool {
        let Ok(prototype) = self.prototype.try_borrow() else {
            return false;
        };
        prototype.shape().to_addr_usize() == self.shape.to_addr_usize()
            && self.replace.is_original(&prototype.properties().storage)
    }
}

/// Keep the matcher alive across the loop, independently of cache eviction
/// or the temporary used to resolve an object. Literals belong to this realm.
pub(crate) struct FusedMatcher {
    matcher: Rc<Regex>,
    flags: RegExpFlags,
    legacy_enabled: bool,
}

impl FusedMatcher {
    pub(crate) fn literal(source: &JsString, flags_source: &JsString) -> Option<Self> {
        with_cached_literal(source, flags_source, |matcher, flags| Self {
            matcher: Rc::clone(matcher),
            flags,
            legacy_enabled: true,
        })
    }

    pub(crate) fn from_object(
        this: &JsObject,
        intrinsics: &Intrinsics,
    ) -> Option<(Self, u64, Option<i32>)> {
        let object = RegExp::borrow_standard(this, intrinsics)?;
        let raw = &object.properties().storage[0];
        let index = (raw.as_number()? as u64).min(Number::MAX_SAFE_INTEGER as u64);
        let re = object.data();
        Some((
            Self {
                matcher: Rc::clone(&re.matcher),
                flags: re.flags,
                legacy_enabled: re.legacy_realm_id == intrinsics.realm_id(),
            },
            index,
            raw.as_i32(),
        ))
    }

    pub(crate) fn sticky(&self) -> bool {
        self.flags.contains(RegExpFlags::STICKY)
    }

    pub(crate) fn stateful(&self) -> bool {
        self.flags
            .intersects(RegExpFlags::GLOBAL | RegExpFlags::STICKY)
    }

    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keep match ranges in registers inside fused loops"
    )]
    pub(crate) fn run(
        &self,
        replace: bool,
        input: &JsString,
        last_index: &mut u64,
    ) -> Option<MatchSummary> {
        let result = if replace {
            if self.flags.contains(RegExpFlags::GLOBAL) {
                *last_index = 0;
            }
            RegExp::discarded_replace_match(&self.matcher, self.flags, input)
        } else {
            RegExp::exec_matcher_unchecked(&self.matcher, self.flags, last_index, input)
        };
        result.filter(|_| self.legacy_enabled)
    }

    /// A single stateful exec over an unchanged string is deterministic
    /// given lastIndex. Once the starting index recurs, a complete cycle
    /// repeats both the final index and the last successful match.
    pub(crate) fn repeat_exec(
        &self,
        input: &JsString,
        last_index: &mut u64,
        count: u32,
    ) -> Option<MatchSummary> {
        debug_assert!(self.stateful());
        let initial = *last_index;
        let mut pending = None;
        let mut remaining = count;
        while remaining > 0 {
            let previous = *last_index;
            if let Some(summary) = self.run(false, input, last_index) {
                pending = Some(summary);
            }
            remaining -= 1;
            if *last_index == previous {
                break;
            }
            if *last_index == initial {
                remaining %= count - remaining;
            }
        }
        pending
    }

    pub(crate) fn publish(&self, summary: MatchSummary, input: &JsString, intrinsics: &Intrinsics) {
        summary.publish(&self.matcher, self.flags, input, intrinsics);
    }
}

#[inline]
fn with_cached_literal<R>(
    source: &JsString,
    flags_source: &JsString,
    f: impl FnOnce(&Rc<Regex>, RegExpFlags) -> R,
) -> Option<R> {
    with_literal_entry(source, flags_source, |entry| f(&entry.matcher, entry.flags))
}

impl RegExp {
    /// Execute a fused `re.exec(str)` whose result is discarded when
    /// `RegExp.prototype.exec` is original and `re` has the standard shape.
    #[inline]
    pub(crate) fn try_fused_discarded_exec_obj(
        this: &JsObject,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        if !Self::fused_exec_prototypes_original(intrinsics) {
            return false;
        }
        Self::try_discarded_exec_unchecked(this, input, intrinsics)
    }

    /// Execute a fused `/pattern/flags.exec(str)` whose result is discarded
    /// without allocating a temporary `RegExp` object when `RegExp.prototype.exec`
    /// is original and the compiled pattern is already in `LITERAL_REGEXP_CACHE`.
    #[inline]
    pub(crate) fn try_fused_discarded_exec_literal(
        source: &JsString,
        flags_source: &JsString,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        if !Self::fused_exec_prototypes_original(intrinsics) {
            return false;
        }
        with_cached_literal(source, flags_source, |matcher, flags| {
            if let Some(summary) = Self::exec_matcher_unchecked(matcher, flags, &mut 0, input) {
                summary.publish(matcher, flags, input, intrinsics);
            }
        })
        .is_some()
    }

    /// Check whether `RegExp.prototype.exec` is unmodified for fused loop execution.
    #[inline]
    pub(crate) fn fused_exec_prototypes_original(intrinsics: &Intrinsics) -> bool {
        intrinsics
            .regexp_prototype_slots
            .get()
            .is_some_and(RegExpPrototypeSlots::exec_is_original)
    }

    /// Check whether `String.prototype.replace` and `RegExp.prototype` methods/flag
    /// getters are unmodified for fused loop execution.
    #[inline]
    pub(crate) fn fused_replace_prototypes_original(intrinsics: &Intrinsics) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        slots.string_replace.is_original() && slots.replace_methods_are_original()
    }

    /// Execute a fused `str.replace(re, 'lit')` whose result is discarded and
    /// whose literal replacement has already been verified to contain no `$`.
    #[inline]
    pub(crate) fn try_fused_discarded_replace_obj(
        input: &JsString,
        pattern: &JsObject,
        intrinsics: &Intrinsics,
    ) -> bool {
        if !Self::fused_replace_prototypes_original(intrinsics) {
            return false;
        }
        let Some(mut object) = Self::borrow_standard(pattern, intrinsics) else {
            return false;
        };
        let flags = object.data().flags;
        let global = flags.contains(RegExpFlags::GLOBAL);
        if flags.contains(RegExpFlags::STICKY)
            || (!global && object.properties().storage[0].as_number().is_none())
        {
            return false;
        }
        let re = object.data();
        if re.legacy_realm_id == intrinsics.realm_id()
            && let Some(summary) = Self::discarded_replace_match(&re.matcher, flags, input)
        {
            summary.publish(&re.matcher, flags, input, intrinsics);
        }
        if global && object.properties().storage[0].as_i32() != Some(0) {
            object.properties_mut().storage.set(0, JsValue::new(0));
        }
        true
    }

    /// Execute a fused `str.replace(/pattern/flags, 'lit')` whose result is
    /// discarded without allocating a temporary `RegExp` object when the
    /// compiled literal is already cached in `LITERAL_REGEXP_CACHE`.
    #[inline]
    pub(crate) fn try_fused_discarded_replace_literal(
        input: &JsString,
        source: &JsString,
        flags_source: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        if !Self::fused_replace_prototypes_original(intrinsics) {
            return false;
        }
        with_cached_literal(source, flags_source, |matcher, flags| {
            if flags.contains(RegExpFlags::STICKY) {
                return false;
            }
            if let Some(summary) = Self::discarded_replace_match(matcher, flags, input) {
                summary.publish(matcher, flags, input, intrinsics);
            }
            true
        })
        .unwrap_or(false)
    }
}

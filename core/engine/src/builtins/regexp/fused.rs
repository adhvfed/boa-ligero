//! Implementations of discarded `RegExp` calls fused by the boxed baseline.

use super::{
    IntrinsicSlot, Intrinsics, JsObject, JsString, JsValue, MatchSummary, Number, RegExp,
    RegExpFlags, RegExpPrototypeSlots, Regex, Shape, with_literal_entry,
};
use crate::{builtins::BuiltInConstructor, js_string};
use boa_gc::{Finalize, Trace};
use std::rc::Rc;

#[derive(Debug, Trace, Finalize)]
pub(super) struct StringMethodGuard {
    prototype: JsObject,
    shape: Shape,
    replace: IntrinsicSlot,
    split: IntrinsicSlot,
    match_method: IntrinsicSlot,
}

impl StringMethodGuard {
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
            split: IntrinsicSlot::new(
                shape,
                &object.properties().storage,
                &js_string!("split").into(),
            ),
            match_method: IntrinsicSlot::new(
                shape,
                &object.properties().storage,
                &js_string!("match").into(),
            ),
        }
    }

    #[inline]
    fn is_original(&self, method: Method) -> bool {
        let Ok(prototype) = self.prototype.try_borrow() else {
            return false;
        };
        let slot = match method {
            Method::Exec => return false,
            Method::Replace => &self.replace,
            Method::Match => &self.match_method,
            Method::Split => &self.split,
        };
        prototype.shape().to_addr_usize() == self.shape.to_addr_usize()
            && slot.is_original(&prototype.properties().storage)
    }
}

/// Observable operations of a discarded call. Split uses a temporary
/// matcher and never reads or writes the original expression's lastIndex.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    Exec,
    Replace,
    Match,
    Split,
}

impl Method {
    pub(crate) fn guarded(self, context: &crate::Context) -> bool {
        let intrinsics = context.intrinsics();
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        if self == Self::Exec {
            return slots.exec_is_original();
        }
        slots.string_methods.is_original(self)
            && match self {
                Self::Exec => unreachable!(),
                Self::Replace => slots.replace_methods_are_original(),
                Self::Match => slots.getters_are_original(|storage| {
                    slots.match_method.is_original(storage)
                        && slots.flags.is_original(storage)
                        && slots.exec.is_original(storage)
                }),
                Self::Split => {
                    context.runtime_limits().stack_size_limit()
                        > context
                            .vm
                            .stack
                            .len()
                            .saturating_add(RegExp::CONSTRUCTOR_ARGUMENTS + 3)
                        && slots.splitter_is_builtin(true)
                }
            }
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

    // Non-replace calls carry a zero replacement length.
    pub(crate) fn can_discard(&self, input: &JsString, replacement_len: usize) -> bool {
        replacement_len == 0
            || RegExp::literal_replacement_fits(self.flags, input.len(), replacement_len)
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
        method: Method,
        input: &JsString,
        last_index: &mut u64,
    ) -> Option<MatchSummary> {
        let result = if method == Method::Split {
            let unicode = self
                .flags
                .intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
            // Split ignores a terminal empty match unless the input itself
            // is empty. Publish only the last match the splitter would see.
            super::MatchInput::new(input, unicode)
                .find_ranges_from(&self.matcher, 0, None)
                .take_while(|range| input.is_empty() || range.start < input.len())
                .last()
                .map(MatchSummary::Range)
        } else if method != Method::Exec {
            if self.flags.contains(RegExpFlags::GLOBAL) {
                *last_index = 0;
            }
            RegExp::discarded_replace_match(&self.matcher, self.flags, input)
        } else {
            RegExp::exec_matcher_unchecked(&self.matcher, self.flags, last_index, input)
        };
        // @@split constructs a fresh intrinsic splitter even when the
        // original expression was constructed with a different newTarget.
        result.filter(|_| method == Method::Split || self.legacy_enabled)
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
            if let Some(summary) = self.run(Method::Exec, input, last_index) {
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

    /// Guarded by `Method::guarded` before resolving the operands.
    pub(crate) fn fused_string_call(
        method: Method,
        replacement_len: usize,
        matcher: &FusedMatcher,
        object: Option<&JsObject>,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        if (matcher.sticky() && method != Method::Split)
            || !matcher.can_discard(input, replacement_len)
        {
            return false;
        }
        if method != Method::Split
            && matcher.stateful()
            && let Some(object) = object
        {
            let Ok(mut object) = object.try_borrow_mut() else {
                return false;
            };
            object.properties_mut().write_slot(0, JsValue::new(0));
        }
        if let Some(summary) = matcher.run(method, input, &mut 0) {
            matcher.publish(summary, input, intrinsics);
        }
        true
    }
}

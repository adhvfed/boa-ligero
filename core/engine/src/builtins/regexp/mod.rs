//! Boa's implementation of ECMAScript's global `RegExp` object.
//!
//! The `RegExp` object is used for matching text with a pattern.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma262/#sec-regexp-constructor
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp

use crate::{
    Context, JsArgs, JsData, JsResult, JsStr, JsString,
    builtins::{
        BuiltInObject,
        array::Array,
        number::{Number, f64_to_uint32},
        string,
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    error::JsNativeError,
    js_string,
    native_function::NativeFunctionObject,
    object::{
        CONSTRUCTOR, IndexedProperties, JsObject, Object,
        internal_methods::get_prototype_from_constructor, shape::Shape,
    },
    property::{Attribute, PropertyKey},
    realm::Realm,
    string::{
        CodePoint, CommonJsStringBuilder, JsStrVariant, Latin1JsStringBuilder, StaticJsStrings,
        Utf16JsStringBuilder,
    },
    symbol::JsSymbol,
    value::JsValue,
};
use boa_gc::{Finalize, GcRefMut, Trace};
use boa_macros::{js_str, utf16};
use boa_parser::lexer::regex::RegExpFlags;
use itertools::Either;
use regress::{Flags, Range, Regex, STEP_CHECK_INTERVAL, StepCheck};
use std::cell::RefCell;
use std::rc::Rc;
use std::str::FromStr;
use thin_vec::ThinVec;

use super::{BuiltInBuilder, BuiltInConstructor, IntrinsicObject};

mod regexp_string_iterator;
pub(crate) use regexp_string_iterator::RegExpStringIterator;
#[cfg(test)]
mod tests;

/// The internal representation of a `RegExp` object.
#[derive(Debug, Clone, Trace, Finalize, JsData)]
// Safety: `RegExp` does not contain any objects which needs to be traced, so this is safe.
#[boa_gc(unsafe_empty_trace)]
pub struct RegExp {
    /// Regex matcher.
    ///
    /// Shared: the compiled pattern depends only on the source and flags, and
    /// a regex *literal* produces a fresh object on every evaluation (each
    /// needs its own `lastIndex`) while reusing the same compiled program.
    matcher: Rc<Regex>,
    flags: RegExpFlags,
    original_source: JsString,
    original_flags: JsString,
}

const FLAG_PROPERTIES: [(JsStr<'static>, u8, RegExpFlags); 8] = [
    (js_str!("hasIndices"), b'd', RegExpFlags::HAS_INDICES),
    (js_str!("global"), b'g', RegExpFlags::GLOBAL),
    (js_str!("ignoreCase"), b'i', RegExpFlags::IGNORE_CASE),
    (js_str!("multiline"), b'm', RegExpFlags::MULTILINE),
    (js_str!("dotAll"), b's', RegExpFlags::DOT_ALL),
    (js_str!("unicode"), b'u', RegExpFlags::UNICODE),
    (js_str!("unicodeSets"), b'v', RegExpFlags::UNICODE_SETS),
    (js_str!("sticky"), b'y', RegExpFlags::STICKY),
];

#[derive(Debug, Trace, Finalize)]
struct IntrinsicSlot {
    index: usize,
    original: JsObject,
}

impl IntrinsicSlot {
    fn new(shape: &Shape, storage: &[JsValue], key: &PropertyKey) -> Self {
        let index = shape
            .lookup(key)
            .expect("the intrinsic RegExp property must exist")
            .index as usize;
        let original = storage[index]
            .as_object()
            .expect("the intrinsic RegExp property must hold an object");
        Self { index, original }
    }

    fn is_original(&self, storage: &[JsValue]) -> bool {
        storage[self.index]
            .as_object_borrowed()
            .is_some_and(|object| JsObject::equals(&object, &self.original))
    }
}

/// Slot layout and original values on the `RegExp` prototype.
#[derive(Debug, Trace, Finalize)]
pub(crate) struct RegExpPrototypeSlots {
    prototype: JsObject,
    shape: Shape,
    getters: [IntrinsicSlot; FLAG_PROPERTIES.len()],
    flags: IntrinsicSlot,
    exec: IntrinsicSlot,
    replace: IntrinsicSlot,
    constructor: IntrinsicSlot,
    match_method: IntrinsicSlot,
    split_method: IntrinsicSlot,
    constructor_shape: Shape,
    species: IntrinsicSlot,
    constructor_prototype: IntrinsicSlot,
    string_prototype: JsObject,
    string_shape: Shape,
    string_replace: IntrinsicSlot,
}

impl RegExpPrototypeSlots {
    fn new(prototype: &JsObject, string_prototype: &JsObject) -> Self {
        let object = prototype.borrow();
        let shape = object.shape().clone();
        let storage = &object.properties().storage;
        let slot = |key| IntrinsicSlot::new(&shape, storage, &key);
        let getters = FLAG_PROPERTIES.map(|(name, ..)| slot(JsString::from(name).into()));
        let flags = slot(js_string!("flags").into());
        let exec = slot(js_string!("exec").into());
        let replace = slot(JsSymbol::replace().into());
        let constructor = slot(CONSTRUCTOR.into());
        let match_method = slot(JsSymbol::r#match().into());
        let split_method = slot(JsSymbol::split().into());
        let (constructor_shape, species, constructor_prototype) = {
            let object = constructor.original.borrow();
            let shape = object.shape();
            let storage = &object.properties().storage;
            let species = IntrinsicSlot::new(shape, storage, &JsSymbol::species().into());
            let prototype = IntrinsicSlot::new(shape, storage, &js_string!("prototype").into());
            (shape.clone(), species, prototype)
        };
        let (string_shape, string_replace) = {
            let object = string_prototype.borrow();
            let shape = object.shape();
            let storage = &object.properties().storage;
            let replace = IntrinsicSlot::new(shape, storage, &js_string!("replace").into());
            (shape.clone(), replace)
        };
        Self {
            prototype: prototype.clone(),
            shape,
            getters,
            flags,
            exec,
            replace,
            constructor,
            match_method,
            split_method,
            constructor_shape,
            species,
            constructor_prototype,
            string_prototype: string_prototype.clone(),
            string_shape,
            string_replace,
        }
    }

    fn getters_are_original(&self, check_methods: impl FnOnce(&[JsValue]) -> bool) -> bool {
        #[cfg(not(feature = "trace"))]
        let Some(prototype) = (unsafe { self.prototype.try_borrow_unguarded() }) else {
            return false;
        };
        #[cfg(feature = "trace")]
        let Ok(prototype) = self.prototype.try_borrow() else {
            return false;
        };
        // Inserting a property can append to a unique shape. Moving or
        // changing the attributes of an existing slot replaces that shape.
        if prototype.shape().to_addr_usize() != self.shape.to_addr_usize() {
            return false;
        }

        let storage = &prototype.properties().storage;
        check_methods(storage) && self.getters.iter().all(|slot| slot.is_original(storage))
    }

    fn exec_is_original(&self) -> bool {
        #[cfg(not(feature = "trace"))]
        let Some(prototype) = (unsafe { self.prototype.try_borrow_unguarded() }) else {
            return false;
        };
        #[cfg(feature = "trace")]
        let Ok(prototype) = self.prototype.try_borrow() else {
            return false;
        };
        if prototype.shape().to_addr_usize() != self.shape.to_addr_usize() {
            return false;
        }
        self.exec.is_original(&prototype.properties().storage)
    }

    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    fn string_replace_is_original(&self) -> bool {
        // SAFETY: No JS or GC allocation runs while `prototype` is borrowed.
        let Some(prototype) = (unsafe { self.string_prototype.try_borrow_unguarded() }) else {
            return false;
        };
        if prototype.shape().to_addr_usize() != self.string_shape.to_addr_usize() {
            return false;
        }
        self.string_replace
            .is_original(&prototype.properties().storage)
    }

    fn splitter_is_builtin(&self, require_builtin_split: bool) -> bool {
        if !self.getters_are_original(|storage| {
            self.constructor.is_original(storage)
                && self.match_method.is_original(storage)
                && self.flags.is_original(storage)
                && self.exec.is_original(storage)
                && (!require_builtin_split || self.split_method.is_original(storage))
        }) {
            return false;
        }
        let Ok(constructor) = self.constructor.original.try_borrow() else {
            return false;
        };
        let storage = &constructor.properties().storage;
        constructor.shape().to_addr_usize() == self.constructor_shape.to_addr_usize()
            && self.species.is_original(storage)
            && self.constructor_prototype.is_original(storage)
    }
}

enum MatchInput<'a> {
    Latin1(&'a [u8]),
    Ucs2(&'a [u16]),
    Utf16(&'a [u16]),
}

impl<'a> MatchInput<'a> {
    fn new(input: &'a JsString, full_unicode: bool) -> Self {
        match input.as_str().variant() {
            JsStrVariant::Latin1(bytes) => Self::Latin1(bytes),
            JsStrVariant::Utf16(units) if full_unicode => Self::Utf16(units),
            JsStrVariant::Utf16(units) => Self::Ucs2(units),
        }
    }

    fn find_at<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> Option<regress::Match> {
        let Some(check) = shorten(check) else {
            return match self {
                Self::Latin1(bytes) => matcher.find_at_latin1(bytes, start),
                Self::Ucs2(units) => matcher.find_at_ucs2(units, start),
                Self::Utf16(units) => matcher.find_at_utf16(units, start),
            };
        };
        match self {
            Self::Latin1(bytes) => matcher.find_at_latin1_checked(bytes, start, check),
            Self::Ucs2(units) => matcher.find_at_ucs2_checked(units, start, check),
            Self::Utf16(units) => matcher.find_at_utf16_checked(units, start, check),
        }
    }

    fn find_range_at<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> Option<Range> {
        let Some(check) = shorten(check) else {
            return match self {
                Self::Latin1(bytes) => matcher.find_range_at_latin1(bytes, start),
                Self::Ucs2(units) => matcher.find_range_at_ucs2(units, start),
                Self::Utf16(units) => matcher.find_range_at_utf16(units, start),
            };
        };
        match self {
            Self::Latin1(bytes) => matcher.find_range_at_latin1_checked(bytes, start, check),
            Self::Ucs2(units) => matcher.find_range_at_ucs2_checked(units, start, check),
            Self::Utf16(units) => matcher.find_range_at_utf16_checked(units, start, check),
        }
    }

    #[inline]
    fn find_first_range<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> Option<Range> {
        let Some(check) = shorten(check) else {
            return match self {
                Self::Latin1(bytes) => matcher.find_first_range_latin1(bytes, start),
                Self::Ucs2(units) => matcher.find_first_range_ucs2(units, start),
                Self::Utf16(units) => matcher.find_first_range_utf16(units, start),
            };
        };
        match self {
            Self::Latin1(bytes) => matcher.find_first_range_latin1_checked(bytes, start, check),
            Self::Ucs2(units) => matcher.find_first_range_ucs2_checked(units, start, check),
            Self::Utf16(units) => matcher.find_first_range_utf16_checked(units, start, check),
        }
    }

    #[inline]
    fn find_first<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> Option<regress::Match> {
        let Some(check) = shorten(check) else {
            return match self {
                Self::Latin1(bytes) => matcher.find_first_latin1(bytes, start),
                Self::Ucs2(units) => matcher.find_first_ucs2(units, start),
                Self::Utf16(units) => matcher.find_first_utf16(units, start),
            };
        };
        match self {
            Self::Latin1(bytes) => matcher.find_first_latin1_checked(bytes, start, check),
            Self::Ucs2(units) => matcher.find_first_ucs2_checked(units, start, check),
            Self::Utf16(units) => matcher.find_first_utf16_checked(units, start, check),
        }
    }

    fn find_ranges_from<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> impl Iterator<Item = Range> + 'b {
        let Some(check) = shorten(check) else {
            return Either::Left(match self {
                Self::Latin1(bytes) => Either::Left(matcher.find_ranges_from_latin1(bytes, start)),
                Self::Ucs2(units) => {
                    Either::Right(Either::Left(matcher.find_ranges_from_ucs2(units, start)))
                }
                Self::Utf16(units) => {
                    Either::Right(Either::Right(matcher.find_ranges_from_utf16(units, start)))
                }
            });
        };
        Either::Right(match self {
            Self::Latin1(bytes) => {
                Either::Left(matcher.find_ranges_from_latin1_checked(bytes, start, check))
            }
            Self::Ucs2(units) => Either::Right(Either::Left(
                matcher.find_ranges_from_ucs2_checked(units, start, check),
            )),
            Self::Utf16(units) => Either::Right(Either::Right(
                matcher.find_ranges_from_utf16_checked(units, start, check),
            )),
        })
    }

    fn find_from<'b, 'c: 'b>(
        &'b self,
        matcher: &'b Regex,
        start: usize,
        check: Option<StepCheck<'c>>,
    ) -> impl Iterator<Item = regress::Match> + 'b {
        let Some(check) = shorten(check) else {
            return Either::Left(match self {
                Self::Latin1(bytes) => Either::Left(matcher.find_from_latin1(bytes, start)),
                Self::Ucs2(units) => {
                    Either::Right(Either::Left(matcher.find_from_ucs2(units, start)))
                }
                Self::Utf16(units) => {
                    Either::Right(Either::Right(matcher.find_from_utf16(units, start)))
                }
            });
        };
        Either::Right(match self {
            Self::Latin1(bytes) => {
                Either::Left(matcher.find_from_latin1_checked(bytes, start, check))
            }
            Self::Ucs2(units) => Either::Right(Either::Left(
                matcher.find_from_ucs2_checked(units, start, check),
            )),
            Self::Utf16(units) => Either::Right(Either::Right(
                matcher.find_from_utf16_checked(units, start, check),
            )),
        })
    }
}

/// The step check, borrowed for a shorter time. A check in an `Option` keeps
/// its lifetime, which would tie the borrows of the regular expression and
/// the text to it.
fn shorten<'b, 'c: 'b>(check: Option<StepCheck<'c>>) -> Option<StepCheck<'b>> {
    check.map(|check| StepCheck {
        steps_left: check.steps_left,
        check: check.check,
    })
}

/// Evaluates `$find`, which matches a regular expression with the step check
/// `$check`, and charges the steps of the match as native work. The match
/// stops at the deadline and when the instruction budget runs out, and then
/// the error of the interpreter is returned from the enclosing function.
/// Without a budget or a deadline, `$check` is `None`, and this costs one
/// check of a flag.
macro_rules! limit_match {
    ($context:expr, |$check:ident| $find:expr) => {
        if $context.requires_execution_checkpoints() {
            limit_match_with_checkpoints($context, |$check| $find)?
        } else {
            let $check = None;
            $find
        }
    };
}

/// The part of `limit_match!` that runs with a budget or a deadline. The
/// steps of the matches add up in `Context::regex_steps_left`, and every
/// [`STEP_CHECK_INTERVAL`] of them are charged at once, which reads the clock
/// when it is due.
#[inline(never)]
fn limit_match_with_checkpoints<R>(
    context: &mut Context,
    find: impl FnOnce(Option<StepCheck<'_>>) -> R,
) -> JsResult<R> {
    let mut steps_left = context.regex_steps_left;
    let mut stop = None;
    let result = find(Some(StepCheck {
        steps_left: &mut steps_left,
        check: &mut |steps| match context.charge_native_work(steps) {
            Ok(()) => true,
            Err(error) => {
                stop = Some(error);
                false
            }
        },
    }));
    if let Some(error) = stop {
        context.regex_steps_left = STEP_CHECK_INTERVAL as isize;
        return Err(error.into());
    }
    context.regex_steps_left = steps_left;
    Ok(result)
}

/// A `replace` of a primitive string with an original `RegExp` and a
/// replacement without `$`, which runs without observable steps.
pub(crate) struct LiteralReplace {
    matcher: Rc<Regex>,
    flags: RegExpFlags,
    input: JsString,
    replacement: JsString,
}

impl LiteralReplace {
    /// Returns the string with the matches replaced.
    pub(crate) fn run(&self, context: &mut Context) -> JsResult<JsString> {
        RegExp::replace_literal(
            &self.matcher,
            self.flags,
            &self.input,
            &self.replacement,
            context,
        )
    }
}

/// Distinct compiled patterns retained per thread. Bounded so a page that
/// builds regexes from user input cannot grow this without limit; real code
/// reuses a small set.
const COMPILED_REGEXP_CACHE_CAP: usize = 256;
const FAST_REGEXP_CACHE_LEN: usize = 128;

#[inline]
fn fast_regexp_slot(source: &JsString, flags_bits: u8) -> usize {
    let (first, last, len) = match source.as_str().variant() {
        JsStrVariant::Latin1(bytes) => (
            usize::from(bytes.first().copied().unwrap_or(0)),
            usize::from(bytes.last().copied().unwrap_or(0)),
            bytes.len(),
        ),
        JsStrVariant::Utf16(units) => (
            usize::from(units.first().copied().unwrap_or(0)),
            usize::from(units.last().copied().unwrap_or(0)),
            units.len(),
        ),
    };
    let h = len
        .wrapping_mul(31)
        .wrapping_add(first.wrapping_mul(17))
        .wrapping_add(last.wrapping_mul(7))
        ^ usize::from(flags_bits).wrapping_mul(13);
    h & (FAST_REGEXP_CACHE_LEN - 1)
}

#[inline]
fn parse_regexp_flags(f: &JsString) -> Result<RegExpFlags, String> {
    match f.as_str().variant() {
        JsStrVariant::Latin1(bytes) => {
            let mut flags = RegExpFlags::default();
            for &c in bytes {
                let new_flag = match c {
                    b'g' => RegExpFlags::GLOBAL,
                    b'i' => RegExpFlags::IGNORE_CASE,
                    b'm' => RegExpFlags::MULTILINE,
                    b's' => RegExpFlags::DOT_ALL,
                    b'u' => RegExpFlags::UNICODE,
                    b'y' => RegExpFlags::STICKY,
                    b'd' => RegExpFlags::HAS_INDICES,
                    b'v' => RegExpFlags::UNICODE_SETS,
                    _ => {
                        return Err(format!("invalid regular expression flag {}", char::from(c)));
                    }
                };
                if flags.contains(new_flag) {
                    return Err(format!(
                        "repeated regular expression flag {}",
                        char::from(c)
                    ));
                }
                flags.insert(new_flag);
            }
            if flags.contains(RegExpFlags::UNICODE) && flags.contains(RegExpFlags::UNICODE_SETS) {
                return Err("cannot use both 'u' and 'v' flags".into());
            }
            Ok(flags)
        }
        JsStrVariant::Utf16(_) => RegExpFlags::from_str(&f.to_std_string_escaped()),
    }
}

/// One slot of [`FAST_REGEXP_CACHE`]: the source text, the flag bits and the compiled pattern.
type FastRegexpCacheSlot = Option<(JsString, u8, Rc<Regex>)>;

thread_local! {
    /// Small direct-mapped L1 cache to avoid `JsString::clone` and full hashing on hot hits.
    static FAST_REGEXP_CACHE: RefCell<Box<[FastRegexpCacheSlot; FAST_REGEXP_CACHE_LEN]>> =
        RefCell::new(Box::new([const { None }; FAST_REGEXP_CACHE_LEN]));

    /// Compiled patterns keyed by source text and flag bits.
    ///
    /// A regex *literal* evaluates to a fresh object every time its expression
    /// runs — each needs its own `lastIndex` — but the compiled program behind
    /// it depends only on the source and the flags. Recompiling it (parse,
    /// optimize, emit) on every evaluation is pure waste inside a loop or a hot
    /// function, and it was 2.4% of a live developer.mozilla.org load, nearly
    /// all of it under the regex-literal opcode.
    ///
    /// Sharing across realms and `Context`s on the same thread is sound because
    /// a compiled pattern is a pure function of its key: it holds no realm,
    /// object, or match state.
    static COMPILED_REGEXPS: RefCell<rustc_hash::FxHashMap<(JsString, u8), Rc<Regex>>> =
        RefCell::new(rustc_hash::FxHashMap::default());
}

/// Sets of [`LITERAL_REGEXP_CACHE`]. Each set can retain two literals.
const LITERAL_REGEXP_CACHE_BITS: u32 = 8;
const LITERAL_REGEXP_CACHE_LEN: usize = 1 << LITERAL_REGEXP_CACHE_BITS;

struct LiteralRegExp {
    source: JsString,
    flags_source: JsString,
    flags: RegExpFlags,
    matcher: Rc<Regex>,
}

type LiteralRegExpSet = [Option<LiteralRegExp>; 2];

thread_local! {
    /// A literal reuses the strings in its code block. Each entry keeps its
    /// strings alive so another allocation cannot reuse their addresses.
    static LITERAL_REGEXP_CACHE: RefCell<Box<[LiteralRegExpSet; LITERAL_REGEXP_CACHE_LEN]>> =
        RefCell::new(Box::new([const { [None, None] }; LITERAL_REGEXP_CACHE_LEN]));
}

#[inline]
fn literal_regexp_slot(source: &JsString) -> usize {
    let address = match source.as_str().variant() {
        JsStrVariant::Latin1(bytes) => bytes.as_ptr().addr(),
        JsStrVariant::Utf16(units) => units.as_ptr().addr(),
    };
    ((address as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - LITERAL_REGEXP_CACHE_BITS))
        as usize
}

#[inline]
fn with_literal_entry<R>(
    source: &JsString,
    flags_source: &JsString,
    f: impl FnOnce(&LiteralRegExp) -> R,
) -> Option<R> {
    LITERAL_REGEXP_CACHE.with_borrow(|cache| {
        let entry = cache[literal_regexp_slot(source)]
            .iter()
            .flatten()
            .find(|entry| {
                JsString::ptr_eq(&entry.source, source)
                    && JsString::ptr_eq(&entry.flags_source, flags_source)
            })?;
        Some(f(entry))
    })
}

#[inline]
fn cached_literal(source: &JsString, flags_source: &JsString) -> Option<RegExp> {
    with_literal_entry(source, flags_source, |entry| RegExp {
        matcher: Rc::clone(&entry.matcher),
        flags: entry.flags,
        original_source: entry.source.clone(),
        original_flags: entry.flags_source.clone(),
    })
}

#[cfg(all(feature = "jit", not(feature = "trace")))]
#[inline]
fn with_cached_literal<R>(
    source: &JsString,
    flags_source: &JsString,
    f: impl FnOnce(&Regex, RegExpFlags) -> R,
) -> Option<R> {
    with_literal_entry(source, flags_source, |entry| f(&entry.matcher, entry.flags))
}

fn cache_literal(regexp: &RegExp) {
    let slot = literal_regexp_slot(&regexp.original_source);
    LITERAL_REGEXP_CACHE.with_borrow_mut(|cache| {
        let [newest, previous] = &mut cache[slot];
        *previous = newest.replace(LiteralRegExp {
            source: regexp.original_source.clone(),
            flags_source: regexp.original_flags.clone(),
            flags: regexp.flags,
            matcher: Rc::clone(&regexp.matcher),
        });
    });
}

fn cached_matcher(source: &JsString, flags: RegExpFlags) -> Option<Rc<Regex>> {
    let flags_bits = flags.bits();
    let slot = fast_regexp_slot(source, flags_bits);
    if let Some(hit) = FAST_REGEXP_CACHE.with(|fast| {
        let fast = fast.borrow();
        if let Some((cached_src, cached_flags, matcher)) = &fast[slot]
            && *cached_flags == flags_bits
            && cached_src == source
        {
            return Some(Rc::clone(matcher));
        }
        None
    }) {
        return Some(hit);
    }
    let found = COMPILED_REGEXPS.with(|cache| {
        cache
            .borrow()
            .get(&(source.clone(), flags_bits))
            .map(Rc::clone)
    });
    if let Some(matcher) = &found {
        FAST_REGEXP_CACHE.with(|fast| {
            fast.borrow_mut()[slot] = Some((source.clone(), flags_bits, Rc::clone(matcher)));
        });
    }
    found
}

fn cache_matcher(source: &JsString, flags: RegExpFlags, matcher: &Rc<Regex>) {
    let flags_bits = flags.bits();
    let slot = fast_regexp_slot(source, flags_bits);
    FAST_REGEXP_CACHE.with(|fast| {
        fast.borrow_mut()[slot] = Some((source.clone(), flags_bits, Rc::clone(matcher)));
    });
    COMPILED_REGEXPS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() >= COMPILED_REGEXP_CACHE_CAP {
            cache.clear();
        }
        cache.insert((source.clone(), flags_bits), Rc::clone(matcher));
    });
}

impl RegExp {
    /// Returns the original source string of the regex (e.g. `"regex-test"`).
    pub(crate) fn original_source(&self) -> &JsString {
        &self.original_source
    }

    /// Returns the original flags string of the regex (e.g. `"gi"`).
    pub(crate) fn original_flags(&self) -> &JsString {
        &self.original_flags
    }
}

impl IntrinsicObject for RegExp {
    fn init(realm: &Realm) {
        let get_species = BuiltInBuilder::callable(realm, Self::get_species)
            .name(js_string!("get [Symbol.species]"))
            .build();

        let flag_attributes = Attribute::CONFIGURABLE | Attribute::NON_ENUMERABLE;

        let get_has_indices = BuiltInBuilder::callable(realm, Self::get_has_indices)
            .name(js_string!("get hasIndices"))
            .build();
        let get_global = BuiltInBuilder::callable(realm, Self::get_global)
            .name(js_string!("get global"))
            .build();
        let get_ignore_case = BuiltInBuilder::callable(realm, Self::get_ignore_case)
            .name(js_string!("get ignoreCase"))
            .build();
        let get_multiline = BuiltInBuilder::callable(realm, Self::get_multiline)
            .name(js_string!("get multiline"))
            .build();
        let get_dot_all = BuiltInBuilder::callable(realm, Self::get_dot_all)
            .name(js_string!("get dotAll"))
            .build();
        let get_unicode = BuiltInBuilder::callable(realm, Self::get_unicode)
            .name(js_string!("get unicode"))
            .build();
        let get_unicode_sets = BuiltInBuilder::callable(realm, Self::get_unicode_sets)
            .name(js_string!("get unicodeSets"))
            .build();
        let get_sticky = BuiltInBuilder::callable(realm, Self::get_sticky)
            .name(js_string!("get sticky"))
            .build();
        let get_flags = BuiltInBuilder::callable(realm, Self::get_flags)
            .name(js_string!("get flags"))
            .build();
        let get_source = BuiltInBuilder::callable(realm, Self::get_source)
            .name(js_string!("get source"))
            .build();
        let regexp = BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .static_method(Self::escape, js_string!("escape"), 1)
            .static_accessor(
                JsSymbol::species(),
                Some(get_species),
                None,
                Attribute::CONFIGURABLE,
            )
            .method(Self::test, js_string!("test"), 1)
            .method(Self::exec, js_string!("exec"), 1)
            .method(Self::to_string, js_string!("toString"), 0)
            .method(Self::r#match, JsSymbol::r#match(), 1)
            .method(Self::match_all, JsSymbol::match_all(), 1)
            .method(Self::replace, JsSymbol::replace(), 2)
            .method(Self::search, JsSymbol::search(), 1)
            .method(Self::split, JsSymbol::split(), 2)
            .accessor(
                js_string!("hasIndices"),
                Some(get_has_indices),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("global"),
                Some(get_global),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("ignoreCase"),
                Some(get_ignore_case),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("multiline"),
                Some(get_multiline),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("dotAll"),
                Some(get_dot_all),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("unicode"),
                Some(get_unicode),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("unicodeSets"),
                Some(get_unicode_sets),
                None,
                flag_attributes,
            )
            .accessor(
                js_string!("sticky"),
                Some(get_sticky),
                None,
                flag_attributes,
            )
            .accessor(js_string!("flags"), Some(get_flags), None, flag_attributes)
            .accessor(
                js_string!("source"),
                Some(get_source),
                None,
                flag_attributes,
            );

        #[cfg(feature = "annex-b")]
        let regexp = regexp.method(Self::compile, js_string!("compile"), 2);

        regexp.build();
        let intrinsics = realm.intrinsics();
        let prototype = intrinsics.constructors().regexp().prototype();
        let string_prototype = intrinsics.constructors().string().prototype();
        intrinsics
            .regexp_prototype_slots
            .set(RegExpPrototypeSlots::new(&prototype, &string_prototype))
            .expect("RegExp intrinsics must be initialized once");
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for RegExp {
    const NAME: JsString = StaticJsStrings::REG_EXP;
}

impl BuiltInConstructor for RegExp {
    const CONSTRUCTOR_ARGUMENTS: usize = 2;
    const PROTOTYPE_STORAGE_SLOTS: usize = 29;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 3;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::regexp;

    /// `22.2.3.1 RegExp ( pattern, flags )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp-pattern-flags
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let pattern = args.get_or_undefined(0);
        let flags = args.get_or_undefined(1);

        // 1. Let patternIsRegExp be ? IsRegExp(pattern).
        let pattern_is_regexp = Self::is_reg_exp(pattern, context)?;

        // 2. If NewTarget is undefined, then
        // 3. Else, let newTarget be NewTarget.
        if new_target.is_undefined() {
            // a. Let newTarget be the active function object.
            let new_target = context
                .active_function_object()
                .map_or(JsValue::undefined(), JsValue::new);

            // b. If patternIsRegExp is true and flags is undefined, then
            if let Some(pattern) = &pattern_is_regexp
                && flags.is_undefined()
            {
                // i. Let patternConstructor be ? Get(pattern, "constructor").
                let pattern_constructor = pattern.get(CONSTRUCTOR, context)?;

                // ii. If SameValue(newTarget, patternConstructor) is true, return pattern.
                if JsValue::same_value(&new_target, &pattern_constructor) {
                    return Ok(pattern.clone().into());
                }
            }
        }

        // 4. If pattern is an Object and pattern has a [[RegExpMatcher]] internal slot, then
        let object = pattern.clone().as_object();
        let (p, f) =
            if let Some(pattern) = object.as_ref().and_then(JsObject::downcast_ref::<RegExp>) {
                // a. Let P be pattern.[[OriginalSource]].
                let p = pattern.original_source.clone().into();

                // b. If flags is undefined, let F be pattern.[[OriginalFlags]].
                let f = if flags.is_undefined() {
                    pattern.original_flags.clone().into()
                // c. Else, let F be flags.
                } else {
                    flags.clone()
                };

                (p, f)
            } else if let Some(pattern) = &pattern_is_regexp {
                // a. Let P be ? Get(pattern, "source").
                let p = pattern.get(js_string!("source"), context)?;

                // b. If flags is undefined, then
                let f = if flags.is_undefined() {
                    // i. Let F be ? Get(pattern, "flags").
                    pattern.get(js_string!("flags"), context)?
                // c. Else,
                } else {
                    // i. Let F be flags.
                    flags.clone()
                };

                (p, f)
            // 6. Else,
            } else {
                // a. Let P be pattern.
                // b. Let F be flags.
                (pattern.clone(), flags.clone())
            };

        // 7. Let O be ? RegExpAlloc(newTarget).
        let proto =
            get_prototype_from_constructor(new_target, StandardConstructors::regexp, context)?;

        // 8.Return ? RegExpInitialize(O, P, F).
        Self::initialize(Some(proto), &p, &f, context)
    }
}

impl RegExp {
    /// `7.2.8 IsRegExp ( argument )`
    ///
    /// This modified to return the object if it's `true`, [`None`] otherwise.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-isregexp
    pub(crate) fn is_reg_exp(
        argument: &JsValue,
        context: &mut Context,
    ) -> JsResult<Option<JsObject>> {
        // 1. If argument is not an Object, return false.
        let Some(argument) = argument.as_object() else {
            return Ok(None);
        };

        // 2. Let matcher be ? Get(argument, @@match).
        let matcher = argument.get(JsSymbol::r#match(), context)?;

        // 3. If matcher is not undefined, return ToBoolean(matcher).
        if !matcher.is_undefined() {
            return Ok(matcher.to_boolean().then_some(argument));
        }

        // 4. If argument has a [[RegExpMatcher]] internal slot, return true.
        if argument.is::<RegExp>() {
            return Ok(Some(argument));
        }

        // 5. Return false.
        Ok(None)
    }

    /// Compiles a `RegExp` from the provided pattern and flags.
    ///
    /// Equivalent to the beginning of [`RegExpInitialize ( obj, pattern, flags )`][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexpinitialize
    fn compile_native_regexp(
        pattern: &JsValue,
        flags: &JsValue,
        context: &mut Context,
    ) -> JsResult<RegExp> {
        if let (Some(source), Some(flags_source)) =
            (pattern.as_string_borrowed(), flags.as_string_borrowed())
            && let Some(regexp) = cached_literal(&source, &flags_source)
        {
            return Ok(regexp);
        }

        // 1. If pattern is undefined, let P be the empty String.
        // 2. Else, let P be ? ToString(pattern).
        let p = if pattern.is_undefined() {
            js_string!()
        } else {
            pattern.to_string(context)?
        };

        // 3. If flags is undefined, let F be the empty String.
        // 4. Else, let F be ? ToString(flags).
        let f = if flags.is_undefined() {
            js_string!()
        } else {
            flags.to_string(context)?
        };

        // 5. If F contains any code unit other than "g", "i", "m", "s", "u", "v", or "y"
        //    or if it contains the same code unit more than once, throw a SyntaxError exception.
        let flags = match parse_regexp_flags(&f) {
            Err(msg) => return Err(JsNativeError::syntax().with_message(msg).into()),
            Ok(result) => result,
        };

        // 13. Let parseResult be ParsePattern(patternText, u, v).
        // 14. If parseResult is a non-empty List of SyntaxError objects, throw a SyntaxError exception.

        // If u or v flag is set, fullUnicode is true — compile as full codepoints.
        let full_unicode =
            flags.contains(RegExpFlags::UNICODE) || flags.contains(RegExpFlags::UNICODE_SETS);

        if let Some(matcher) = cached_matcher(&p, flags) {
            let regexp = RegExp {
                matcher,
                flags,
                original_source: p,
                original_flags: f,
            };
            cache_literal(&regexp);
            return Ok(regexp);
        }

        let matcher = if full_unicode {
            // Unicode mode (u/v flag) OR pattern has named groups:
            // compile as full Unicode codepoints.
            Regex::from_unicode(p.code_points().map(CodePoint::as_u32), Flags::from(flags))
                .map_err(|error| {
                    JsNativeError::syntax()
                        .with_message(format!("failed to create matcher: {}", error.text))
                })?
        } else {
            // Non-Unicode mode with no named groups:
            // compile as raw UTF-16 code units so that surrogate pairs
            // (e.g. 𠮷 = [0xD842, 0xDFB7]) are matched correctly by find_from_ucs2.
            let utf16_units = p.code_points().flat_map(|cp| {
                let mut buf = [0u16; 2];
                match cp {
                    CodePoint::Unicode(c) => c
                        .encode_utf16(&mut buf)
                        .iter()
                        .map(|&u| u32::from(u))
                        .collect::<Vec<_>>(),
                    CodePoint::UnpairedSurrogate(s) => vec![u32::from(s)],
                }
            });
            Regex::from_unicode(utf16_units, Flags::from(flags)).map_err(|error| {
                JsNativeError::syntax()
                    .with_message(format!("failed to create matcher: {}", error.text))
            })?
        };

        // 15. Assert: parseResult is a Pattern Parse Node.
        // 16. Set obj.[[OriginalSource]] to P.
        // 17. Set obj.[[OriginalFlags]] to F.
        // 18. Let capturingGroupsCount be CountLeftCapturingParensWithin(parseResult).
        // 19. Let rer be the RegExp Record { [[IgnoreCase]]: i, [[Multiline]]: m,
        //     [[DotAll]]: s, [[Unicode]]: u, [[UnicodeSets]]: v,
        //     [[CapturingGroupsCount]]: capturingGroupsCount }.
        // 20. Set obj.[[RegExpRecord]] to rer.
        // 21. Set obj.[[RegExpMatcher]] to CompilePattern of parseResult with argument rer.
        let matcher = Rc::new(matcher);
        cache_matcher(&p, flags, &matcher);
        let regexp = RegExp {
            matcher,
            flags,
            original_source: p,
            original_flags: f,
        };
        cache_literal(&regexp);
        Ok(regexp)
    }

    /// `RegExpInitialize ( obj, pattern, flags )`
    ///
    /// If prototype is `None`, initializes the prototype to `%RegExp%.prototype`.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexpinitialize
    pub(crate) fn initialize(
        prototype: Option<JsObject>,
        pattern: &JsValue,
        flags: &JsValue,
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // Has the steps  of `RegExpInitialize`.
        let regexp = Self::compile_native_regexp(pattern, flags, context)?;

        // 22. Perform ? Set(obj, "lastIndex", +0𝔽, true).
        let obj = if let Some(prototype) = prototype {
            let mut template = context
                .intrinsics()
                .templates()
                .regexp_without_proto()
                .clone();
            template.set_prototype(prototype);
            template.create(regexp, [0.into()])
        } else {
            context
                .intrinsics()
                .templates()
                .regexp()
                .create(regexp, [0.into()])
        };

        // 23. Return obj.
        Ok(obj.into())
    }

    /// `22.2.3.2.4 RegExpCreate ( P, F )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexpcreate
    pub(crate) fn create(p: &JsValue, f: &JsValue, context: &mut Context) -> JsResult<JsValue> {
        // 1. Let obj be ? RegExpAlloc(%RegExp%).
        // 2. Return ? RegExpInitialize(obj, P, F).
        Self::initialize(None, p, f, context)
    }

    /// `get RegExp [ @@species ]`
    ///
    /// The `RegExp [ @@species ]` accessor property returns the `RegExp` constructor.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp-@@species
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@species
    #[allow(clippy::unnecessary_wraps)]
    fn get_species(this: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        // 1. Return the this value.
        Ok(this.clone())
    }

    fn regexp_has_flag(this: &JsValue, flag: u8, context: &mut Context) -> JsResult<JsValue> {
        if let Some(object) = this.as_object() {
            if let Some(regexp) = object.downcast_ref::<RegExp>() {
                return Ok(JsValue::new(match flag {
                    b'd' => regexp.flags.contains(RegExpFlags::HAS_INDICES),
                    b'g' => regexp.flags.contains(RegExpFlags::GLOBAL),
                    b'm' => regexp.flags.contains(RegExpFlags::MULTILINE),
                    b's' => regexp.flags.contains(RegExpFlags::DOT_ALL),
                    b'i' => regexp.flags.contains(RegExpFlags::IGNORE_CASE),
                    b'u' => regexp.flags.contains(RegExpFlags::UNICODE),
                    b'v' => regexp.flags.contains(RegExpFlags::UNICODE_SETS),
                    b'y' => regexp.flags.contains(RegExpFlags::STICKY),
                    _ => unreachable!(),
                }));
            }

            if JsObject::equals(
                &object,
                &context.intrinsics().constructors().regexp().prototype(),
            ) {
                return Ok(JsValue::undefined());
            }
        }

        let name = match flag {
            b'd' => "hasIndices",
            b'g' => "global",
            b'm' => "multiline",
            b's' => "dotAll",
            b'i' => "ignoreCase",
            b'u' => "unicode",
            b'v' => "unicodeSets",
            b'y' => "sticky",
            _ => unreachable!(),
        };

        Err(JsNativeError::typ()
            .with_message(format!(
                "RegExp.prototype.{name} getter called on non-RegExp object",
            ))
            .into())
    }

    /// `get RegExp.prototype.hasIndices`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.hasindices
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/global
    pub(crate) fn get_has_indices(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'd', context)
    }

    /// `get RegExp.prototype.global`
    ///
    /// The `global` property indicates whether or not the "`g`" flag is used with the regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.global
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/global
    pub(crate) fn get_global(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'g', context)
    }

    /// `get RegExp.prototype.ignoreCase`
    ///
    /// The `ignoreCase` property indicates whether or not the "`i`" flag is used with the regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.ignorecase
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/ignoreCase
    pub(crate) fn get_ignore_case(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'i', context)
    }

    /// `get RegExp.prototype.multiline`
    ///
    /// The multiline property indicates whether or not the "m" flag is used with the regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.multiline
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/multiline
    pub(crate) fn get_multiline(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'm', context)
    }

    /// `get RegExp.prototype.dotAll`
    ///
    /// The `dotAll` property indicates whether or not the "`s`" flag is used with the regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.dotAll
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/dotAll
    pub(crate) fn get_dot_all(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b's', context)
    }

    /// `get RegExp.prototype.unicode`
    ///
    /// The unicode property indicates whether or not the "`u`" flag is used with a regular expression.
    /// unicode is a read-only property of an individual regular expression instance.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.unicode
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/unicode
    pub(crate) fn get_unicode(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'u', context)
    }

    /// `get RegExp.prototype.unicodeSets`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.unicodesets
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/unicodeSets
    pub(crate) fn get_unicode_sets(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'v', context)
    }

    /// `get RegExp.prototype.sticky`
    ///
    /// This flag indicates that it matches only from the index indicated by the `lastIndex` property
    /// of this regular expression in the target string (and does not attempt to match from any later indexes).
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.sticky
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/sticky
    pub(crate) fn get_sticky(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        Self::regexp_has_flag(this, b'y', context)
    }

    fn builtin_flag_bits(object: &JsObject, context: &Context) -> Option<RegExpFlags> {
        let flags = object.downcast_ref::<Self>()?.flags;
        let intrinsics = context.intrinsics();
        let shape = intrinsics.templates().regexp().shape();
        if object.borrow().shape().to_addr_usize() != shape.to_addr_usize() {
            return None;
        }
        intrinsics
            .regexp_prototype_slots
            .get()?
            .getters_are_original(|_| true)
            .then_some(flags)
    }

    /// `get RegExp.prototype.flags`
    ///
    /// The `flags` property returns a string consisting of the [`flags`][flags] of the current regular expression object.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.flags
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/flags
    /// [flags]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Regular_Expressions#Advanced_searching_with_flags_2
    pub(crate) fn get_flags(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. If R is not an Object, throw a TypeError exception.
        let Some(object) = this.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("RegExp.prototype.flags getter called on non-object")
                .into());
        };

        let native_flags = Self::builtin_flag_bits(&object, context);
        let mut code_units = [0; 8];
        let mut len = 0;
        for (name, ch, flag) in FLAG_PROPERTIES {
            let enabled = if let Some(flags) = native_flags {
                flags.contains(flag)
            } else {
                object.get(JsString::from(name), context)?.to_boolean()
            };
            if enabled {
                code_units[len] = ch;
                len += 1;
            }
        }
        Ok(JsString::from(JsStr::latin1(&code_units[..len])).into())
    }

    /// `get RegExp.prototype.source`
    ///
    /// The `source` property returns a `String` containing the source text of the regexp object,
    /// and it doesn't contain the two forward slashes on both sides and any flags.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-get-regexp.prototype.source
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/source
    pub(crate) fn get_source(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. If Type(R) is not Object, throw a TypeError exception.
        let Some(object) = this.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("RegExp.prototype.source method called on incompatible value")
                .into());
        };

        let casted = object.downcast_ref::<RegExp>();
        match casted {
            // 3. If R does not have an [[OriginalSource]] internal slot, then
            None => {
                // a. If SameValue(R, %RegExp.prototype%) is true, return "(?:)".
                // b. Otherwise, throw a TypeError exception.
                if JsValue::same_value(
                    this,
                    &JsValue::new(context.intrinsics().constructors().regexp().prototype()),
                ) {
                    Ok(JsValue::new(js_string!("(?:)")))
                } else {
                    Err(JsNativeError::typ()
                        .with_message("RegExp.prototype.source method called on incompatible value")
                        .into())
                }
            }
            // 4. Assert: R has an [[OriginalFlags]] internal slot.
            Some(re) => {
                // 5. Let src be R.[[OriginalSource]].
                // 6. Let flags be R.[[OriginalFlags]].
                // 7. Return EscapeRegExpPattern(src, flags).
                Ok(Self::escape_pattern(
                    &re.original_source,
                    &re.original_flags,
                ))
            }
        }
    }

    /// `22.2.3.2.5 EscapeRegExpPattern ( P, F )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-escaperegexppattern
    fn escape_pattern(src: &JsString, _flags: &JsString) -> JsValue {
        if src.is_empty() {
            js_string!("(?:)").into()
        } else {
            let mut s = Vec::with_capacity(src.len());
            let mut buf = [0; 2];
            let mut escaped = false;
            let mut in_class = false;
            for c in src.code_points() {
                if escaped {
                    escaped = false;
                    match c {
                        CodePoint::Unicode('\n') => s.push(u16::from(b'n')),
                        CodePoint::Unicode('\r') => s.push(u16::from(b'r')),
                        CodePoint::Unicode('\u{2028}') => s.extend_from_slice(utf16!("u2028")),
                        CodePoint::Unicode('\u{2029}') => s.extend_from_slice(utf16!("u2029")),
                        CodePoint::Unicode(c) => s.extend_from_slice(c.encode_utf16(&mut buf)),
                        CodePoint::UnpairedSurrogate(surr) => s.push(surr),
                    }
                    continue;
                }
                match c {
                    CodePoint::Unicode('\\') => {
                        escaped = true;
                        s.push(u16::from(b'\\'));
                    }
                    CodePoint::Unicode('[') => {
                        in_class = true;
                        s.push(u16::from(b'['));
                    }
                    CodePoint::Unicode(']') => {
                        in_class = false;
                        s.push(u16::from(b']'));
                    }
                    CodePoint::Unicode('/') if !in_class => s.extend_from_slice(utf16!(r"\/")),
                    CodePoint::Unicode('\n') => s.extend_from_slice(utf16!(r"\n")),
                    CodePoint::Unicode('\r') => s.extend_from_slice(utf16!(r"\r")),
                    CodePoint::Unicode('\u{2028}') => s.extend_from_slice(utf16!(r"\u2028")),
                    CodePoint::Unicode('\u{2029}') => s.extend_from_slice(utf16!(r"\u2029")),
                    CodePoint::Unicode(c) => s.extend_from_slice(c.encode_utf16(&mut buf)),
                    CodePoint::UnpairedSurrogate(surr) => s.push(surr),
                }
            }

            JsValue::new(js_string!(&s[..]))
        }
    }

    /// `RegExp.escape( string )`
    ///
    /// The `RegExp.escape()` static method escapes any potential regex syntax characters in a string,
    /// and returns a new string that can be safely used as a literal pattern for the `RegExp()` constructor.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/proposal-regex-escaping/#sec-regexp.escape
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/escape
    ///
    /// Helper function to check if a character is a `WhiteSpace` character
    fn is_whitespace(ch: char) -> bool {
        matches!(
            ch,
            '\u{0009}' | // <TAB>
            '\u{000B}' | // <VT>
            '\u{000C}' | // <FF>
            '\u{0020}' | // <SP>
            '\u{00A0}' | // <NBSP>
            '\u{FEFF}' | // <ZWNBSP>
            '\u{1680}' | // Ogham Space Mark
            '\u{2000}' | '\u{2001}' | '\u{2002}' | '\u{2003}' | '\u{2004}' |
            '\u{2005}' | '\u{2006}' | '\u{2007}' | '\u{2008}' | '\u{2009}' |
            '\u{200A}' | // Various space separators
            '\u{202F}' | // Narrow No-Break Space
            '\u{205F}' | // Medium Mathematical Space
            '\u{3000}' // Ideographic Space
        )
    }

    /// Helper function to check if a character is a `LineTerminator` character
    fn is_line_terminator(ch: char) -> bool {
        matches!(
            ch,
            '\u{000A}' | // <LF>
            '\u{000D}' | // <CR>
            '\u{2028}' | // <LS>
            '\u{2029}' // <PS>
        )
    }

    pub(crate) fn escape(_: &JsValue, args: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        let arg = args.get_or_undefined(0);

        // 1. If S is not a String, throw a TypeError exception.
        let Some(string) = arg.as_string() else {
            return Err(JsNativeError::typ()
                .with_message("RegExp.escape requires a string argument")
                .into());
        };

        // 2. Let escaped be the empty String.
        let mut escaped = CommonJsStringBuilder::new();

        // 3. Let cpList be StringToCodePoints(S).
        // 4. For each code point c of cpList, do
        for (index, c) in string.code_points().enumerate() {
            let code = c.as_u32();

            // 4.a. If escaped is the empty String and c is matched by either DecimalDigit or AsciiLetter, then
            if index == 0
                && let CodePoint::Unicode(ch) = c
                && (ch.is_ascii_digit() || ch.is_ascii_alphabetic())
            {
                // 4.a.ii-v. Escape using \xXX format
                let escape_seq = format!("\\x{code:02x}");
                escaped.push(escape_seq.as_str());
                continue;
            }

            // 4.b. Else, set escaped to the string-concatenation of escaped and EncodeForRegExpEscape(c).
            match c {
                CodePoint::Unicode(ch) => {
                    // EncodeForRegExpEscape step 1: SyntaxCharacter or U+002F (SOLIDUS)
                    if matches!(
                        ch,
                        '^' | '$'
                            | '\\'
                            | '.'
                            | '*'
                            | '+'
                            | '?'
                            | '('
                            | ')'
                            | '['
                            | ']'
                            | '{'
                            | '}'
                            | '|'
                            | '/'
                    ) {
                        escaped.push('\\');
                        escaped.push(ch);
                    }
                    // Step 2: ControlEscape characters (Table 64)
                    else if ch == '\x09' {
                        escaped.push("\\t");
                    } else if ch == '\x0A' {
                        escaped.push("\\n");
                    } else if ch == '\x0B' {
                        escaped.push("\\v");
                    } else if ch == '\x0C' {
                        escaped.push("\\f");
                    } else if ch == '\x0D' {
                        escaped.push("\\r");
                    }
                    // Step 3-5: otherPunctuators or WhiteSpace or LineTerminator
                    else if matches!(
                        ch,
                        ',' | '-'
                            | '='
                            | '<'
                            | '>'
                            | '#'
                            | '&'
                            | '!'
                            | '%'
                            | ':'
                            | ';'
                            | '@'
                            | '~'
                            | '\''
                            | '`'
                            | '"'
                    ) || Self::is_whitespace(ch)
                        || Self::is_line_terminator(ch)
                    {
                        let code = ch as u32;
                        if code <= 0xFF {
                            // Use \xXX format
                            let escape_seq = format!("\\x{code:02x}");
                            escaped.push(escape_seq.as_str());
                        } else {
                            // Use \uXXXX format
                            let escape_seq = format!("\\u{code:04x}");
                            escaped.push(escape_seq.as_str());
                        }
                    }
                    // Step 6: All other Unicode characters
                    else {
                        escaped.push(ch);
                    }
                }
                CodePoint::UnpairedSurrogate(surr) => {
                    // Escape unpaired surrogates using \uXXXX format
                    let escape_seq = format!("\\u{surr:04x}");
                    escaped.push(escape_seq.as_str());
                }
            }
        }

        // 5. Return escaped.
        Ok(JsValue::new(escaped.build()))
    }

    /// `RegExp.prototype.test( string )`
    ///
    /// The `test()` method executes a search for a match between a regular expression and a specified string.
    ///
    /// Returns `true` or `false`.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype.test
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/test
    pub(crate) fn test(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. If Type(R) is not Object, throw a TypeError exception.
        let this = this.as_object().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("RegExp.prototype.test method called on incompatible value")
        })?;

        // 3. Let string be ? ToString(S).
        let arg_str = args
            .first()
            .cloned()
            .unwrap_or_default()
            .to_string(context)?;

        if let Some(matched) = Self::try_fast_test(&this, &arg_str, context)? {
            return Ok(JsValue::new(matched));
        }

        // 4. Let match be ? RegExpExec(R, string).
        let m = Self::abstract_exec(&this, arg_str, context)?;

        // 5. If match is not null, return true; else return false.
        if m.is_some() {
            Ok(JsValue::new(true))
        } else {
            Ok(JsValue::new(false))
        }
    }

    fn try_fast_test(
        this: &JsObject,
        input: &JsString,
        context: &mut Context,
    ) -> JsResult<Option<bool>> {
        let Some(slots) = context.intrinsics().regexp_prototype_slots.get() else {
            return Ok(None);
        };
        if !slots.exec_is_original() {
            return Ok(None);
        }
        Self::try_range_exec_borrowed(this, input, context)
    }

    /// `RegExp.prototype.exec( string )`
    ///
    /// The `exec()` method executes a search for a match in a specified string.
    ///
    /// Returns a result array, or `null`.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype.exec
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/exec
    pub(crate) fn exec(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. Perform ? RequireInternalSlot(R, [[RegExpMatcher]]).
        let this = this.as_object();
        let obj = this
            .and_then(|o| o.downcast::<RegExp>().ok())
            .ok_or_else(|| {
                JsNativeError::typ().with_message("RegExp.prototype.exec called with invalid value")
            })?;

        // 3. Let S be ? ToString(string).
        let arg_str = args.get_or_undefined(0).to_string(context)?;

        // 4. Return ? RegExpBuiltinExec(R, S).
        (Self::abstract_builtin_exec(obj, &arg_str, context)?)
            .map_or_else(|| Ok(JsValue::null()), |v| Ok(v.into()))
    }

    /// `22.2.5.2.1 RegExpExec ( R, S )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexpexec
    pub(crate) fn abstract_exec(
        this: &JsObject,
        input: JsString,
        context: &mut Context,
    ) -> JsResult<Option<JsObject>> {
        // 1. Assert: Type(R) is Object.
        // 2. Assert: Type(S) is String.

        // 3. Let exec be ? Get(R, "exec").
        let exec = this.get(js_string!("exec"), context)?;

        // 4. If IsCallable(exec) is true, then
        if let Some(exec) = exec.as_callable() {
            // a. Let result be ? Call(exec, R, « S »).
            let result = exec.call(&this.clone().into(), &[input.into()], context)?;

            // b. If Type(result) is neither Object nor Null, throw a TypeError exception.
            if !result.is_object() && !result.is_null() {
                return Err(JsNativeError::typ()
                    .with_message("regexp exec returned neither object nor null")
                    .into());
            }

            // c. Return result.
            return Ok(result.as_object());
        }

        // 5. Perform ? RequireInternalSlot(R, [[RegExpMatcher]]).
        let Ok(this) = this.clone().downcast::<RegExp>() else {
            return Err(JsNativeError::typ()
                .with_message("RegExpExec called with invalid value")
                .into());
        };

        // 6. Return ? RegExpBuiltinExec(R, S).
        Self::abstract_builtin_exec(this, &input, context)
    }

    #[inline]
    fn matches_from_start_unchecked(matcher: &Regex, flags: RegExpFlags, input: &JsString) -> bool {
        if matcher.has_unconditional_match() {
            return true;
        }
        let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
        MatchInput::new(input, unicode)
            .find_first_range(matcher, 0, None)
            .is_some()
    }

    /// Execute a standard `RegExp` range match on a borrowed `JsObject` and `JsString`,
    /// updating `lastIndex` if global or sticky.
    ///
    /// Returns `Ok(None)` when the fast path does not apply, or `Ok(Some(matched))`.
    fn try_range_exec_borrowed(
        this: &JsObject,
        input: &JsString,
        context: &mut Context,
    ) -> JsResult<Option<bool>> {
        if !this.is::<Self>() {
            return Ok(None);
        }
        let Ok(borrowed) = this.try_borrow_mut() else {
            return Ok(None);
        };
        // SAFETY: Verified `this.is::<Self>()` above, so the object has layout `Object<Self>`.
        let mut object = unsafe { GcRefMut::cast::<Object<Self>>(borrowed) };
        let template = context.intrinsics().templates().regexp().shape();
        if object.shape().to_addr_usize() != template.to_addr_usize() {
            return Ok(None);
        }
        let Some(index) = object.properties().storage[0].as_number() else {
            return Ok(None);
        };

        let flags = object.data().flags;
        let sticky = flags.contains(RegExpFlags::STICKY);
        let update_last_index = flags.intersects(RegExpFlags::GLOBAL | RegExpFlags::STICKY);
        if !update_last_index && !context.requires_execution_checkpoints() {
            return Ok(Some(Self::matches_from_start_unchecked(
                &object.data().matcher,
                flags,
                input,
            )));
        }
        let start = if update_last_index {
            (index as u64).min(Number::MAX_SAFE_INTEGER as u64)
        } else {
            0
        };

        let range = if start <= input.len() as u64 {
            let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
            let haystack = MatchInput::new(input, unicode);
            let matcher = &object.data().matcher;
            limit_match!(context, |check| if sticky {
                haystack.find_range_at(matcher, start as usize, check)
            } else {
                haystack.find_first_range(matcher, start as usize, check)
            })
        } else {
            None
        };

        if update_last_index {
            object.properties_mut().storage[0] =
                JsValue::new(range.as_ref().map_or(0, |range| range.end));
        }
        Ok(Some(range.is_some()))
    }

    /// Execute a standard `RegExp` with primitive input when the caller discards the result
    /// and no execution checkpoints are active (zero-clone fast path).
    pub(crate) fn try_discarded_exec_unchecked(
        this: &JsObject,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        if !this.is::<Self>() {
            return false;
        }
        #[cfg(not(feature = "trace"))]
        let next_last_index = {
            // SAFETY: Caller holds a strong reference to `this` on the VM stack; only pure Rust
            // matching runs while `erased` is borrowed, with no JS or mutable borrows of `this`.
            let Some(erased) = (unsafe { this.try_borrow_unguarded() }) else {
                return false;
            };
            // SAFETY: Verified `this.is::<Self>()` above, so the object has layout `Object<Self>`.
            let object = unsafe { &*std::ptr::from_ref(erased).cast::<Object<Self>>() };
            let template = intrinsics.templates().regexp().shape();
            if object.shape().to_addr_usize() != template.to_addr_usize() {
                return false;
            }
            let Some(index) = object.properties().storage[0].as_number() else {
                return false;
            };

            let flags = object.data().flags;
            let sticky = flags.contains(RegExpFlags::STICKY);
            let update_last_index = flags.intersects(RegExpFlags::GLOBAL | RegExpFlags::STICKY);
            if !update_last_index {
                std::hint::black_box(Self::matches_from_start_unchecked(
                    &object.data().matcher,
                    flags,
                    input,
                ));
                return true;
            }
            let start = (index as u64).min(Number::MAX_SAFE_INTEGER as u64);

            let range = if start <= input.len() as u64 {
                let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
                let haystack = MatchInput::new(input, unicode);
                let matcher = &object.data().matcher;
                if sticky {
                    haystack.find_range_at(matcher, start as usize, None)
                } else {
                    haystack.find_first_range(matcher, start as usize, None)
                }
            } else {
                None
            };
            let next = range.map_or(0, |range| range.end);
            if object.properties().storage[0].as_i32() == i32::try_from(next).ok() {
                None
            } else {
                Some(next)
            }
        };
        #[cfg(not(feature = "trace"))]
        {
            if let Some(next_last_index) = next_last_index {
                let Ok(mut object) = this.try_borrow_mut() else {
                    return false;
                };
                object.properties_mut().storage[0] = JsValue::new(next_last_index);
            }
            true
        }
        #[cfg(feature = "trace")]
        {
            let Ok(borrowed) = this.try_borrow_mut() else {
                return false;
            };
            // SAFETY: Verified `this.is::<Self>()` above, so the object has layout `Object<Self>`.
            let mut object = unsafe { GcRefMut::cast::<Object<Self>>(borrowed) };
            let template = intrinsics.templates().regexp().shape();
            if object.shape().to_addr_usize() != template.to_addr_usize() {
                return false;
            }
            let Some(index) = object.properties().storage[0].as_number() else {
                return false;
            };

            let flags = object.data().flags;
            let sticky = flags.contains(RegExpFlags::STICKY);
            let update_last_index = flags.intersects(RegExpFlags::GLOBAL | RegExpFlags::STICKY);
            if !update_last_index {
                std::hint::black_box(Self::matches_from_start_unchecked(
                    &object.data().matcher,
                    flags,
                    input,
                ));
                return true;
            }
            let start = (index as u64).min(Number::MAX_SAFE_INTEGER as u64);

            let range = if start <= input.len() as u64 {
                let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
                let haystack = MatchInput::new(input, unicode);
                let matcher = &object.data().matcher;
                if sticky {
                    haystack.find_range_at(matcher, start as usize, None)
                } else {
                    haystack.find_first_range(matcher, start as usize, None)
                }
            } else {
                None
            };

            object.properties_mut().storage[0] = JsValue::new(range.map_or(0, |range| range.end));
            true
        }
    }

    /// Execute a fused `re.exec(str)` whose result is discarded when
    /// `RegExp.prototype.exec` is original and `re` has the standard shape.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn try_fused_discarded_exec_obj(
        this: &JsObject,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        if !slots.exec_is_original() {
            return false;
        }
        Self::try_discarded_exec_unchecked(this, input, intrinsics)
    }

    /// Execute a fused `/pattern/flags.exec(str)` whose result is discarded
    /// without allocating a temporary `RegExp` object when `RegExp.prototype.exec`
    /// is original and the compiled pattern is already in `LITERAL_REGEXP_CACHE`.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn try_fused_discarded_exec_literal(
        source: &JsString,
        flags_source: &JsString,
        input: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        if !slots.exec_is_original() {
            return false;
        }
        with_cached_literal(source, flags_source, |matcher, flags| {
            let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
            let sticky = flags.contains(RegExpFlags::STICKY);
            let haystack = MatchInput::new(input, unicode);
            let range = if sticky {
                haystack.find_range_at(matcher, 0, None)
            } else {
                haystack.find_first_range(matcher, 0, None)
            };
            std::hint::black_box(range);
        })
        .is_some()
    }

    /// Check whether `RegExp.prototype.exec` is unmodified for fused loop execution.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn fused_exec_prototypes_original(intrinsics: &Intrinsics) -> bool {
        intrinsics
            .regexp_prototype_slots
            .get()
            .is_some_and(RegExpPrototypeSlots::exec_is_original)
    }

    /// Check whether `String.prototype.replace` and `RegExp.prototype` methods/flag
    /// getters are unmodified for fused loop execution.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn fused_replace_prototypes_original(intrinsics: &Intrinsics) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        slots.string_replace_is_original()
            && slots.getters_are_original(|storage| {
                slots.replace.is_original(storage)
                    && slots.flags.is_original(storage)
                    && slots.exec.is_original(storage)
            })
    }

    /// Clone a cached literal pattern's compiled `Regex` and flags once before a loop.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn clone_cached_literal(
        source: &JsString,
        flags_source: &JsString,
    ) -> Option<(Rc<Regex>, RegExpFlags)> {
        with_literal_entry(source, flags_source, |entry| {
            (Rc::clone(&entry.matcher), entry.flags)
        })
    }

    /// Borrow a standard `RegExp` object's compiled matcher, flags, and numeric
    /// `lastIndex` without cloning or refcount traffic.
    ///
    /// # Safety
    /// Caller must keep `this` rooted and must not execute JavaScript, allocate on
    /// the GC heap, or mutably borrow `this` while the returned `&Regex` is live.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) unsafe fn borrow_standard_matcher<'a>(
        this: &'a JsObject,
        intrinsics: &Intrinsics,
    ) -> Option<(&'a Regex, RegExpFlags, u64, Option<i32>)> {
        if !this.is::<Self>() {
            return None;
        }
        // SAFETY: Guaranteed by caller's contract.
        let erased = unsafe { this.try_borrow_unguarded() }?;
        // SAFETY: Verified `this.is::<Self>()` above.
        let object = unsafe { &*std::ptr::from_ref(erased).cast::<Object<Self>>() };
        let template = intrinsics.templates().regexp().shape();
        if object.shape().to_addr_usize() != template.to_addr_usize() {
            return None;
        }
        let raw_last_index = &object.properties().storage[0];
        let index = raw_last_index.as_number()?;
        let flags = object.data().flags;
        let last_index = (index as u64).min(Number::MAX_SAFE_INTEGER as u64);
        Some((
            &object.data().matcher,
            flags,
            last_index,
            raw_last_index.as_i32(),
        ))
    }

    /// Run a single discarded `exec` match against a pre-validated matcher,
    /// updating `last_index` in place for global/sticky regexes.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn run_fused_exec_matcher(
        matcher: &Regex,
        flags: RegExpFlags,
        last_index: &mut u64,
        input: &JsString,
    ) {
        let sticky = flags.contains(RegExpFlags::STICKY);
        let update = flags.intersects(RegExpFlags::GLOBAL | RegExpFlags::STICKY);
        if !update {
            std::hint::black_box(Self::matches_from_start_unchecked(matcher, flags, input));
            return;
        }
        let range = usize::try_from(*last_index).ok().and_then(|start| {
            let unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
            let haystack = MatchInput::new(input, unicode);
            if sticky {
                haystack.find_range_at(matcher, start, None)
            } else {
                haystack.find_first_range(matcher, start, None)
            }
        });
        *last_index = range.map_or(0, |r| r.end) as u64;
    }

    /// Run a single discarded literal-replacement `replace` scan against a
    /// pre-validated non-sticky matcher, resetting `last_index` to 0 if global.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn run_fused_replace_matcher(
        matcher: &Regex,
        flags: RegExpFlags,
        last_index: &mut u64,
        input: &JsString,
    ) {
        Self::scan_literal_matches(matcher, flags, input);
        if flags.contains(RegExpFlags::GLOBAL) {
            *last_index = 0;
        }
    }

    /// Execute a standard `RegExp` with primitive input when the caller discards the result.
    ///
    /// Returns `Ok(false)` when the fast path does not apply.
    pub(crate) fn try_discarded_exec_borrowed(
        this: &JsObject,
        input: &JsString,
        context: &mut Context,
    ) -> JsResult<bool> {
        Ok(Self::try_range_exec_borrowed(this, input, context)?.is_some())
    }

    /// `22.2.7.2 RegExpBuiltinExec ( R, S )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexpbuiltinexec
    pub(crate) fn abstract_builtin_exec(
        this: JsObject<RegExp>,
        input: &JsString,
        context: &mut Context,
    ) -> JsResult<Option<JsObject>> {
        let (mut matcher, mut flags, numeric_last_index) = {
            let object = this.borrow();
            let template = context.intrinsics().templates().regexp().shape();
            // The standard RegExp template stores writable lastIndex in slot 0.
            let last_index = (object.shape().to_addr_usize() == template.to_addr_usize())
                .then(|| object.properties().storage[0].as_number())
                .flatten();
            (
                Rc::clone(&object.data().matcher),
                object.data().flags,
                last_index,
            )
        };

        // 1. Let length be the length of S.
        let length = input.len() as u64;

        // 2. Let lastIndex be ℝ(? ToLength(? Get(R, "lastIndex"))).
        let mut last_index = if let Some(index) = numeric_last_index {
            (index as u64).min(Number::MAX_SAFE_INTEGER as u64)
        } else {
            let this_obj = this.clone().upcast();
            let idx = this_obj
                .get(js_string!("lastIndex"), context)?
                .to_length(context)?;
            // `Get(R, "lastIndex")` or `ToLength` can invoke user code (e.g. `RegExp.prototype.compile`),
            // which may replace the internal matcher and flags.
            let object = this.borrow();
            matcher = Rc::clone(&object.data().matcher);
            flags = object.data().flags;
            idx
        };
        let this = this.upcast();
        let set_last_index = |index, context: &mut Context| -> JsResult<()> {
            // A number needs no user coercion, so the checked shape is still current.
            if numeric_last_index.is_some() {
                this.borrow_mut().properties_mut().storage[0] = JsValue::new(index);
            } else {
                this.set(js_string!("lastIndex"), index, true, context)?;
            }
            Ok(())
        };

        // 4. If flags contains "g", let global be true; else let global be false.
        let global = flags.contains(RegExpFlags::GLOBAL);

        // 5. If flags contains "y", let sticky be true; else let sticky be false.
        let sticky = flags.contains(RegExpFlags::STICKY);

        // 6. If flags contains "d", let hasIndices be true; else let hasIndices be false.
        let has_indices = flags.contains(RegExpFlags::HAS_INDICES);

        // 7. If global is false and sticky is false, set lastIndex to 0.
        if !global && !sticky {
            last_index = 0;
        }

        // 9. If flags contains "u" or flags contains "v", let fullUnicode be true; else let fullUnicode be false.
        let full_unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);

        // NOTE: The following steps are take care of by regress:
        //
        // SKIP: 10. Let matchSucceeded be false.
        // SKIP: 11. If fullUnicode is true, let input be StringToCodePoints(S). Otherwise, let input be a List whose elements are the code units that are the elements of S.
        // SKIP: 12. NOTE: Each element of input is considered to be a character.
        // SKIP: 13. Repeat, while matchSucceeded is false,

        // 13.a. If lastIndex > length, then
        if last_index > length {
            // i. If global is true or sticky is true, then
            if global || sticky {
                // 1. Perform ? Set(R, "lastIndex", +0𝔽, true).
                set_last_index(0, context)?;
            }

            // ii. Return null.
            return Ok(None);
        }

        // 13.b. Let inputIndex be the index into input of the character that was obtained from element lastIndex of S.
        // 13.c. Let r be matcher(input, inputIndex).
        let haystack = MatchInput::new(input, full_unicode);
        let start = last_index as usize;
        let r = limit_match!(context, |check| if sticky {
            haystack.find_at(&matcher, start, check)
        } else {
            haystack.find_first(&matcher, start, check)
        });

        let Some(match_value) = r else {
            // d. If r is failure, then
            //
            // NOTE: Merged the following steps (since we no longer have a loop):
            //       13.d.i. If sticky is true, then
            //       13.a.i. If global is true or sticky is true, then
            if global || sticky {
                // 1. Perform ? Set(R, "lastIndex", +0𝔽, true).
                set_last_index(0, context)?;
            }

            // NOTE: Merged  and  steps:
            //       13.a.ii.  Return null.
            //       13.d.i.2. Return null.
            return Ok(None);
        };

        // e. Else
        // SKIP: i. Assert: r is a MatchState.
        // SKIP: ii. Set matchSucceeded to true.

        // 13.d.ii. Set lastIndex to AdvanceStringIndex(S, lastIndex, fullUnicode).
        // NOTE: Calculation of last_index is done in regress.
        last_index = match_value.start() as u64;

        // 14. Let e be r's endIndex value.
        // 15. If fullUnicode is true, set e to GetStringIndex(S, e).
        // NOTE: Step 15 is already taken care of by regress.
        let e = match_value.end();

        // 16. If global is true or sticky is true, then
        if global || sticky {
            // a. Perform ? Set(R, "lastIndex", 𝔽(e), true).
            set_last_index(e, context)?;
        }

        // 17. Let n be the number of elements in r's captures List.
        let n = match_value.captures.len() as u64;
        // 18. Assert: n = R.[[RegExpRecord]].[[CapturingGroupsCount]].
        // 19. Assert: n < 232 - 1.
        debug_assert!(n < (1u64 << 32) - 1);

        if !has_indices && match_value.named_groups().next().is_none() {
            let whole_match = input.get_expect(match_value.range()).into();
            let captures = match_value.captures.into_iter().map(|capture| {
                capture.map_or_else(JsValue::undefined, |range| input.get_expect(range).into())
            });
            let elements: ThinVec<_> = std::iter::once(whole_match).chain(captures).collect();
            let result = context
                .intrinsics()
                .templates()
                .regexp_match_array()
                .create_with_indexed_properties(
                    Array,
                    [
                        JsValue::new(elements.len()),
                        JsValue::new(last_index),
                        input.clone().into(),
                        JsValue::undefined(),
                    ],
                    IndexedProperties::from_dense_js_value(elements),
                );
            return Ok(Some(result));
        }

        // 20. Let A be ! ArrayCreate(n + 1).
        // 21. Assert: The mathematical value of A's "length" property is n + 1.
        let a = Array::array_create(n + 1, None, context)?;

        // 22. Perform ! CreateDataPropertyOrThrow(A, "index", 𝔽(lastIndex)).
        a.create_data_property_or_throw(js_string!("index"), last_index, context)?;

        // 23. Perform ! CreateDataPropertyOrThrow(A, "input", S).
        a.create_data_property_or_throw(js_string!("input"), input.clone(), context)?;

        // 24. Let match be the Match Record { [[StartIndex]]: lastIndex, [[EndIndex]]: e }.
        // Immediately convert it to an array according to 22.2.7.7 GetMatchIndexPair(S, match)
        // 1. Assert: match.[[StartIndex]] ≤ match.[[EndIndex]] ≤ the length of S.
        // 2. Return CreateArrayFromList(« 𝔽(match.[[StartIndex]]), 𝔽(match.[[EndIndex]]) »).
        let match_record = Array::create_array_from_list(
            [match_value.start().into(), match_value.end().into()],
            context,
        );

        // 25. Let indices be a new empty List.
        let indices = Array::array_create(n + 1, None, context)?;

        // 27. Append match to indices.
        indices.create_data_property_or_throw(0, match_record, context)?;

        // 28. Let matchedSubstr be GetMatchString(S, match).
        let matched_substr = input.get_expect((last_index as usize)..(e));

        // 29. Perform ! CreateDataPropertyOrThrow(A, "0", matchedSubstr).
        a.create_data_property_or_throw(0, matched_substr, context)?;

        let named_groups = match_value
            .named_groups()
            .collect::<Vec<(&str, Option<Range>)>>();

        // Combines:
        // 26. Let groupNames be a new empty List.
        // 30. If R contains any GroupName, then
        // 31. Else,
        // 33. For each integer i such that 1 ≤ i ≤ n, in ascending order, do
        #[allow(clippy::if_not_else)]
        let (groups, group_names) = if !named_groups.clone().is_empty() {
            // a. Let groups be OrdinaryObjectCreate(null).
            let groups = JsObject::with_null_proto();
            let group_names = JsObject::with_null_proto();

            // e. If the ith capture of R was defined with a GroupName, then
            // i. Let s be the CapturingGroupName of that GroupName.
            // ii. Perform ! CreateDataPropertyOrThrow(groups, s, capturedValue).
            // iii. Append s to groupNames.
            for (name, range) in named_groups {
                let name = js_string!(name);
                if let Some(range) = range {
                    let value = input.get_expect(range.clone());

                    groups.create_data_property_or_throw(name.clone(), value, context)?;

                    // 22.2.7.8 MakeMatchIndicesIndexPairArray ( S, indices, groupNames, hasGroups )
                    // a. Let matchIndices be indices[i].
                    // b. If matchIndices is not undefined, then
                    // i. Let matchIndexPair be GetMatchIndexPair(S, matchIndices).
                    // d. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(i)), matchIndexPair).
                    group_names.create_data_property_or_throw(
                        name.clone(),
                        Array::create_array_from_list(
                            [range.start.into(), range.end.into()],
                            context,
                        ),
                        context,
                    )?;
                } else {
                    groups.create_data_property_or_throw(
                        name.clone(),
                        JsValue::undefined(),
                        context,
                    )?;

                    // 22.2.7.8 MakeMatchIndicesIndexPairArray ( S, indices, groupNames, hasGroups )
                    // c. Else,
                    // i. Let matchIndexPair be undefined.
                    // d. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(i)), matchIndexPair).
                    group_names.create_data_property_or_throw(
                        name,
                        JsValue::undefined(),
                        context,
                    )?;
                }
            }

            (groups.into(), group_names.into())
        } else {
            // a. Let groups be undefined.
            (JsValue::undefined(), JsValue::undefined())
        };

        // 22.2.7.8 MakeMatchIndicesIndexPairArray ( S, indices, groupNames, hasGroups )
        // 8. Perform ! CreateDataPropertyOrThrow(A, "groups", groups).
        indices.create_data_property_or_throw(js_string!("groups"), group_names, context)?;

        // 32. Perform ! CreateDataPropertyOrThrow(A, "groups", groups).
        a.create_data_property_or_throw(js_string!("groups"), groups, context)?;

        // 27. For each integer i such that i ≥ 1 and i ≤ n, in ascending order, do
        for i in 1..=n {
            // a. Let captureI be ith element of r's captures List.
            let capture = match_value.group(i as usize);

            // b. If captureI is undefined, let capturedValue be undefined.
            // c. Else if fullUnicode is true, then
            // d. Else,
            let captured_value = capture.clone().map_or_else(JsValue::undefined, |range| {
                js_string!(input.get_expect(range)).into()
            });

            // e. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(i)), capturedValue).
            a.create_data_property_or_throw(i, captured_value.clone(), context)?;

            // 22.2.7.8 MakeMatchIndicesIndexPairArray ( S, indices, groupNames, hasGroups )
            if has_indices {
                // b. If matchIndices is not undefined, then
                // i. Let matchIndexPair be GetMatchIndexPair(S, matchIndices).
                // c. Else,
                // i. Let matchIndexPair be undefined.
                let indices_range = capture.map_or_else(JsValue::undefined, |range| {
                    Array::create_array_from_list([range.start.into(), range.end.into()], context)
                        .into()
                });

                // d. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(i)), matchIndexPair).
                indices.create_data_property_or_throw(i, indices_range, context)?;
            }
        }

        // 34. If hasIndices is true, then
        // a. Let indicesArray be MakeMatchIndicesIndexPairArray(S, indices, groupNames, hasGroups).
        // b. Perform ! CreateDataPropertyOrThrow(A, "indices", indicesArray).
        if has_indices {
            a.create_data_property_or_throw(js_string!("indices"), indices, context)?;
        }

        // 35. Return A.
        Ok(Some(a))
    }

    /// Match with the intrinsic `RegExp` matcher when the observable properties are original.
    pub(crate) fn try_match_builtin(
        rx: &JsObject,
        input: &JsString,
        require_builtin_match: bool,
        context: &mut Context,
    ) -> Option<JsResult<JsValue>> {
        let intrinsics = context.intrinsics();
        let template = intrinsics.templates().regexp().shape();
        let slots = intrinsics.regexp_prototype_slots.get()?;
        if !slots.getters_are_original(|storage| {
            (!require_builtin_match || slots.match_method.is_original(storage))
                && slots.flags.is_original(storage)
                && slots.exec.is_original(storage)
        }) || context.check_runtime_limits().is_err()
        {
            return None;
        }

        if !rx.is::<Self>() {
            return None;
        }
        let flags = {
            let object = rx.try_borrow().ok()?;
            if object.shape().to_addr_usize() != template.to_addr_usize() {
                return None;
            }
            rx.downcast_ref::<Self>()?.flags
        };

        if !flags.contains(RegExpFlags::GLOBAL) {
            let rx = rx.clone().downcast::<Self>().ok()?;
            return Some(
                Self::abstract_builtin_exec(rx, input, context)
                    .map(|matched| matched.map_or_else(JsValue::null, Into::into)),
            );
        }

        if flags.contains(RegExpFlags::STICKY) {
            return None;
        }

        // Standard RegExp template has writable `lastIndex` in slot 0.
        // Global `@@match` resets `lastIndex` to 0 at start and leaves it at 0 when done.
        rx.try_borrow_mut().ok()?.properties_mut().storage[0] = JsValue::new(0);

        let full_unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
        let matches = if context.requires_execution_checkpoints() {
            let matcher = Rc::clone(&rx.downcast_ref::<Self>()?.matcher);
            match limit_match_with_checkpoints(context, |check| {
                let input_units = MatchInput::new(input, full_unicode);
                let mut ranges = input_units.find_ranges_from(&matcher, 0, check);
                let first = ranges.next()?;
                let mut elems = ThinVec::new();
                elems.push(input.get_expect(first).into());
                for range in ranges {
                    elems.push(input.get_expect(range).into());
                }
                Some(elems)
            }) {
                Ok(found) => found,
                Err(err) => return Some(Err(err)),
            }
        } else {
            let regexp = rx.downcast_ref::<Self>()?;
            let input_units = MatchInput::new(input, full_unicode);
            let mut ranges = input_units.find_ranges_from(&regexp.matcher, 0, None);
            if let Some(first) = ranges.next() {
                let mut elems = ThinVec::new();
                elems.push(input.get_expect(first).into());
                for range in ranges {
                    elems.push(input.get_expect(range).into());
                }
                Some(elems)
            } else {
                None
            }
        };

        Some(Ok(matches.map_or_else(JsValue::null, |elems| {
            Array::create_array_from_dense_elements(elems, context).into()
        })))
    }

    /// `RegExp.prototype[ @@match ]( string )`
    ///
    /// This method retrieves the matches when matching a string against a regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype-@@match
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@match
    pub(crate) fn r#match(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let rx be the this value.
        // 2. If rx is not an Object, throw a TypeError exception.
        let Some(rx) = this.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("RegExp.prototype.match method called on incompatible value")
                .into());
        };

        // 3. Let S be ? ToString(string).
        let arg_str = args.get_or_undefined(0).to_string(context)?;

        if let Some(result) = Self::try_match_builtin(&rx, &arg_str, false, context) {
            return result;
        }

        // 4. Let flags be ? ToString(? Get(rx, "flags")).
        let flags = rx.get(js_string!("flags"), context)?.to_string(context)?;

        // 5. If flags does not contain "g", then
        if !flags.contains(b'g') {
            // a. Return ? RegExpExec(rx, S).
            return (Self::abstract_exec(&rx, arg_str, context)?)
                .map_or_else(|| Ok(JsValue::null()), |v| Ok(v.into()));
        }

        // 6. Else,

        // a. If flags contains "u" or flags contains "v", let fullUnicode be true. Otherwise, let fullUnicode be false.
        let full_unicode = flags.contains(b'u') || flags.contains(b'v');

        // b. Perform ? Set(rx, "lastIndex", +0𝔽, true).
        rx.set(js_string!("lastIndex"), 0, true, context)?;

        // c. Let A be ! ArrayCreate(0).
        let a = Array::array_create(0, None, context)?;

        // d. Let n be 0.
        let mut n = 0;

        // e. Repeat,
        loop {
            // i. Let result be ? RegExpExec(rx, S).
            let result = Self::abstract_exec(&rx, arg_str.clone(), context)?;

            // ii. If result is null, then
            // iii. Else,
            if let Some(result) = result {
                // 1. Let matchStr be ? ToString(? Get(result, "0")).
                let match_str = result.get(0, context)?.to_string(context)?;

                // 2. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(n)), matchStr).
                a.create_data_property_or_throw(n, match_str.clone(), context)?;

                // 3. If matchStr is the empty String, then
                if match_str.is_empty() {
                    // a. Let thisIndex be ℝ(? ToLength(? Get(rx, "lastIndex"))).
                    let this_index = rx
                        .get(js_string!("lastIndex"), context)?
                        .to_length(context)?;

                    // b. Let nextIndex be AdvanceStringIndex(S, thisIndex, fullUnicode).
                    let next_index = advance_string_index(&arg_str, this_index, full_unicode);

                    // c. Perform ? Set(rx, "lastIndex", 𝔽(nextIndex), true).
                    rx.set(
                        js_string!("lastIndex"),
                        JsValue::new(next_index),
                        true,
                        context,
                    )?;
                }

                // 4. Set n to n + 1.
                n += 1;
            } else {
                // 1. If n = 0, return null.
                if n == 0 {
                    return Ok(JsValue::null());
                }
                // 2. Return A.
                return Ok(a.into());
            }
        }
    }

    /// `RegExp.prototype.toString()`
    ///
    /// Return a string representing the regular expression.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype.tostring
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/toString
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_string(
        this: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. If R is not an Object, throw a TypeError exception.
        let regexp = this.as_object().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("RegExp.prototype.toString method called on incompatible value")
        })?;

        // 3. Let pattern be ? ToString(? Get(R, "source")).
        let pattern = regexp
            .get(js_string!("source"), context)?
            .to_string(context)?;

        // 4. Let flags be ? ToString(? Get(R, "flags")).
        let flags = regexp
            .get(js_string!("flags"), context)?
            .to_string(context)?;

        // 5. Let result be the string-concatenation of "/", pattern, "/", and flags.
        // 6. Return result.
        Ok(js_string!(js_str!("/"), &pattern, js_str!("/"), &flags).into())
    }

    /// `RegExp.prototype[ @@matchAll ]( string )`
    ///
    /// The `[@@matchAll]` method returns all matches of the regular expression against a string.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp-prototype-matchall
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@matchAll
    pub(crate) fn match_all(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let R be the this value.
        // 2. If Type(R) is not Object, throw a TypeError exception.
        let regexp = this.as_object().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("RegExp.prototype.match_all method called on incompatible value")
        })?;

        // 3. Let S be ? ToString(string).
        let arg_str = args.get_or_undefined(0).to_string(context)?;

        // 4. Let C be ? SpeciesConstructor(R, %RegExp%).
        let c = regexp.species_constructor(StandardConstructors::regexp, context)?;

        // 5. Let flags be ? ToString(? Get(R, "flags")).
        let flags = regexp
            .get(js_string!("flags"), context)?
            .to_string(context)?;

        // 6. Let matcher be ? Construct(C, « R, flags »).
        let matcher = c.construct(&[this.clone(), flags.clone().into()], Some(&c), context)?;

        // 7. Let lastIndex be ? ToLength(? Get(R, "lastIndex")).
        let last_index = regexp
            .get(js_string!("lastIndex"), context)?
            .to_length(context)?;

        // 8. Perform ? Set(matcher, "lastIndex", lastIndex, true).
        matcher.set(js_string!("lastIndex"), last_index, true, context)?;

        // 9. If flags contains "g", let global be true.
        // 10. Else, let global be false.
        let global = flags.contains(b'g');

        // 11. If flags contains "u", let fullUnicode be true.
        // 12. Else, let fullUnicode be false.
        let unicode = flags.contains(b'u') || flags.contains(b'v');

        // 13. Return ! CreateRegExpStringIterator(matcher, S, global, fullUnicode).
        Ok(RegExpStringIterator::create_regexp_string_iterator(
            matcher.clone(),
            arg_str,
            global,
            unicode,
            context,
        ))
    }

    fn replace_literal(
        matcher: &Regex,
        flags: RegExpFlags,
        input: &JsString,
        replacement: &JsString,
        context: &mut Context,
    ) -> JsResult<JsString> {
        Ok(limit_match!(
            context,
            |check| Self::replace_literal_matches(matcher, flags, input, replacement, check)
        ))
    }

    fn replace_literal_matches(
        matcher: &Regex,
        flags: RegExpFlags,
        input: &JsString,
        replacement: &JsString,
        check: Option<StepCheck<'_>>,
    ) -> JsString {
        let full_unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
        let input_units = MatchInput::new(input, full_unicode);
        let global = flags.contains(RegExpFlags::GLOBAL);
        let input_str = input.as_str();
        let replacement_str = replacement.as_str();

        if !global {
            let Some(first) = input_units.find_first_range(matcher, 0, check) else {
                return input.clone();
            };
            if replacement_str.is_empty() && first.start == first.end {
                return input.clone();
            }
            if let (JsStrVariant::Latin1(in_bytes), JsStrVariant::Latin1(rep_bytes)) =
                (input_str.variant(), replacement_str.variant())
            {
                let out_len = in_bytes.len() - (first.end - first.start) + rep_bytes.len();
                let mut result = Latin1JsStringBuilder::with_capacity(out_len);
                if first.start != 0 {
                    result.extend_from_slice(&in_bytes[..first.start]);
                }
                if !rep_bytes.is_empty() {
                    result.extend_from_slice(rep_bytes);
                }
                if first.end != in_bytes.len() {
                    result.extend_from_slice(&in_bytes[first.end..]);
                }
                // SAFETY: The result consists entirely of slices of Latin-1 strings.
                return unsafe { result.build_as_latin1() };
            }
            let out_len = input_str.len() - (first.end - first.start) + replacement_str.len();
            let mut result = Utf16JsStringBuilder::with_capacity(out_len);
            let append_u16 = |result: &mut Utf16JsStringBuilder, part: JsStr<'_>| {
                if part.is_empty() {
                    return;
                }
                match part.variant() {
                    JsStrVariant::Latin1(bytes) => {
                        result.extend(bytes.iter().copied().map(u16::from));
                    }
                    JsStrVariant::Utf16(units) => result.extend_from_slice(units),
                }
            };
            append_u16(&mut result, input_str.get_expect(..first.start));
            append_u16(&mut result, replacement_str);
            append_u16(&mut result, input_str.get_expect(first.end..));
            return result.build();
        }

        if check.is_none()
            && matcher.is_plain_literal()
            && let (JsStrVariant::Latin1(in_bytes), JsStrVariant::Latin1(rep_bytes)) =
                (input_str.variant(), replacement_str.variant())
        {
            let mut result: Option<Latin1JsStringBuilder> = None;
            let mut end = 0;
            matcher.for_each_plain_literal_latin1(in_bytes, |range| {
                let builder = result
                    .get_or_insert_with(|| Latin1JsStringBuilder::with_capacity(in_bytes.len()));
                if range.start != end {
                    builder.extend_from_slice(&in_bytes[end..range.start]);
                }
                if !rep_bytes.is_empty() {
                    builder.extend_from_slice(rep_bytes);
                }
                end = range.end;
            });
            return if let Some(mut builder) = result {
                if end != in_bytes.len() {
                    builder.extend_from_slice(&in_bytes[end..]);
                }
                // SAFETY: The result consists entirely of slices of Latin-1 strings.
                unsafe { builder.build_as_latin1() }
            } else {
                input.clone()
            };
        }

        let mut ranges = input_units.find_ranges_from(matcher, 0, check);
        let first = if replacement.is_empty() {
            let Some(first) = ranges.find(|range| range.start != range.end) else {
                return input.clone();
            };
            first
        } else {
            let Some(first) = ranges.next() else {
                return input.clone();
            };
            first
        };

        let mut end = 0;
        let spans = std::iter::once(first).chain(ranges).map(|range| {
            let span = end..range.start;
            end = range.end;
            span
        });

        if let (JsStrVariant::Latin1(input), JsStrVariant::Latin1(replacement)) =
            (input_str.variant(), replacement_str.variant())
        {
            let mut result = Latin1JsStringBuilder::with_capacity(input.len());
            for span in spans {
                if !span.is_empty() {
                    result.extend_from_slice(&input[span]);
                }
                if !replacement.is_empty() {
                    result.extend_from_slice(replacement);
                }
            }
            if end != input.len() {
                result.extend_from_slice(&input[end..]);
            }
            // SAFETY: The result consists entirely of slices of Latin-1 strings.
            return unsafe { result.build_as_latin1() };
        }

        let input_len = input_str.len();
        let mut narrow = Latin1JsStringBuilder::new();
        let mut wide: Option<Utf16JsStringBuilder> = None;
        let mut append = |part: JsStr<'_>| {
            if part.is_empty() {
                return;
            }
            match part.variant() {
                JsStrVariant::Latin1(bytes) => {
                    if let Some(result) = &mut wide {
                        result.extend(bytes.iter().copied().map(u16::from));
                    } else {
                        narrow.extend_from_slice(bytes);
                    }
                }
                JsStrVariant::Utf16(units) => {
                    let result = wide.get_or_insert_with(|| {
                        let prefix = std::mem::take(&mut narrow);
                        let cap = input_len.max(prefix.len() + units.len());
                        let mut result = Utf16JsStringBuilder::with_capacity(cap);
                        result.extend(prefix.as_slice().iter().copied().map(u16::from));
                        result
                    });
                    result.extend_from_slice(units);
                }
            }
        };
        for span in spans {
            append(input_str.get_expect(span));
            append(replacement_str);
        }
        append(input_str.get_expect(end..));

        if let Some(result) = wide {
            result.build()
        } else {
            // SAFETY: The builder only received slices of Latin-1 strings.
            unsafe { narrow.build_as_latin1() }
        }
    }

    /// Runs a `replace` of a primitive string whose result the caller discards,
    /// with the same conditions as [`Self::try_replace_literal_unchecked`].
    ///
    /// A global pattern still scans every match and ends with `lastIndex` at 0.
    /// A non-global pattern needs only a boolean match.
    ///
    /// Returns `false` when the fast path does not apply.
    pub(crate) fn try_discarded_replace_unchecked(
        input: &JsValue,
        pattern: &JsValue,
        replacement: &JsValue,
        intrinsics: &Intrinsics,
    ) -> bool {
        Self::with_literal_replace_unchecked(
            input,
            pattern,
            replacement,
            intrinsics,
            |matcher, flags, input, _| Self::scan_literal_matches(matcher, flags, input),
        )
        .is_some()
    }

    /// Execute a fused `str.replace(re, 'lit')` whose result is discarded and
    /// whose literal replacement has already been verified to contain no `$`.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn try_fused_discarded_replace_obj(
        input: &JsString,
        pattern: &JsObject,
        intrinsics: &Intrinsics,
    ) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        if !slots.string_replace_is_original()
            || !slots.getters_are_original(|storage| {
                slots.replace.is_original(storage)
                    && slots.flags.is_original(storage)
                    && slots.exec.is_original(storage)
            })
        {
            return false;
        }
        if !pattern.is::<Self>() {
            return false;
        }
        let template = intrinsics.templates().regexp().shape();
        let needs_reset = {
            // SAFETY: Caller keeps `pattern` rooted; only pure Rust matching runs
            // while `erased` is borrowed.
            let Some(erased) = (unsafe { pattern.try_borrow_unguarded() }) else {
                return false;
            };
            // SAFETY: Verified `pattern.is::<Self>()` above, so layout is `Object<Self>`.
            let borrowed = unsafe { &*std::ptr::from_ref(erased).cast::<Object<Self>>() };
            if borrowed.shape().to_addr_usize() != template.to_addr_usize() {
                return false;
            }
            let flags = borrowed.data().flags;
            if flags.contains(RegExpFlags::STICKY) {
                return false;
            }
            let needs_reset = if flags.contains(RegExpFlags::GLOBAL) {
                borrowed.properties().storage[0].as_i32() != Some(0)
            } else {
                if borrowed.properties().storage[0].as_number().is_none() {
                    return false;
                }
                false
            };
            Self::scan_literal_matches(&borrowed.data().matcher, flags, input);
            needs_reset
        };
        if needs_reset {
            let Ok(mut mut_obj) = pattern.try_borrow_mut() else {
                return false;
            };
            mut_obj.properties_mut().storage[0] = JsValue::new(0);
        }
        true
    }

    /// Execute a fused `str.replace(/pattern/flags, 'lit')` whose result is
    /// discarded without allocating a temporary `RegExp` object when the
    /// compiled literal is already cached in `LITERAL_REGEXP_CACHE`.
    #[cfg(all(feature = "jit", not(feature = "trace")))]
    #[inline]
    pub(crate) fn try_fused_discarded_replace_literal(
        input: &JsString,
        source: &JsString,
        flags_source: &JsString,
        intrinsics: &Intrinsics,
    ) -> bool {
        let Some(slots) = intrinsics.regexp_prototype_slots.get() else {
            return false;
        };
        if !slots.string_replace_is_original()
            || !slots.getters_are_original(|storage| {
                slots.replace.is_original(storage)
                    && slots.flags.is_original(storage)
                    && slots.exec.is_original(storage)
            })
        {
            return false;
        }
        with_cached_literal(source, flags_source, |matcher, flags| {
            if flags.contains(RegExpFlags::STICKY) {
                return false;
            }
            Self::scan_literal_matches(matcher, flags, input);
            true
        })
        .unwrap_or(false)
    }

    /// Checks for a non-global match or counts the matches of a global replacement.
    fn scan_literal_matches(matcher: &Regex, flags: RegExpFlags, input: &JsString) {
        if !flags.contains(RegExpFlags::GLOBAL) {
            std::hint::black_box(Self::matches_from_start_unchecked(matcher, flags, input));
            return;
        }
        let full_unicode = flags.intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
        let found = match MatchInput::new(input, full_unicode) {
            MatchInput::Latin1(bytes) => matcher.count_ranges_latin1(bytes),
            MatchInput::Ucs2(units) => matcher.find_ranges_from_ucs2(units, 0).count(),
            MatchInput::Utf16(units) => matcher.find_ranges_from_utf16(units, 0).count(),
        };
        std::hint::black_box(found);
    }

    /// Replace a primitive string using the original `RegExp` methods and a literal replacement
    /// when no execution checkpoints are active (zero-clone fast path).
    pub(crate) fn try_replace_literal_unchecked(
        input: &JsValue,
        pattern: &JsValue,
        replacement: &JsValue,
        intrinsics: &Intrinsics,
    ) -> Option<JsString> {
        Self::with_literal_replace_unchecked(
            input,
            pattern,
            replacement,
            intrinsics,
            |matcher, flags, input, replacement| {
                Self::replace_literal_matches(matcher, flags, input, replacement, None)
            },
        )
    }

    /// Checks that a `replace` of a primitive string with a literal replacement
    /// has no observable steps, and runs `replace` on the pattern's matcher.
    /// A global pattern's `lastIndex` is set to 0, as the replace leaves it.
    fn with_literal_replace_unchecked<R>(
        input: &JsValue,
        pattern: &JsValue,
        replacement: &JsValue,
        intrinsics: &Intrinsics,
        replace: impl FnOnce(&Regex, RegExpFlags, &JsString, &JsString) -> R,
    ) -> Option<R> {
        let object = pattern.as_object_borrowed()?;
        let input = input.as_string_borrowed()?;
        let replacement = replacement.as_string_borrowed()?;
        if replacement.contains(b'$') {
            return None;
        }

        let template = intrinsics.templates().regexp().shape();
        let slots = intrinsics.regexp_prototype_slots.get()?;
        if !slots.getters_are_original(|storage| {
            slots.replace.is_original(storage)
                && slots.flags.is_original(storage)
                && slots.exec.is_original(storage)
        }) {
            return None;
        }

        if !object.is::<Self>() {
            return None;
        }
        #[cfg(not(feature = "trace"))]
        {
            // SAFETY: Caller holds a strong reference to `object` on the VM stack; only pure
            // Rust matching and string building run while `erased` is borrowed.
            let erased = unsafe { object.try_borrow_unguarded() }?;
            // SAFETY: Verified `object.is::<Self>()` above, so the object has layout `Object<Self>`.
            let borrowed = unsafe { &*std::ptr::from_ref(erased).cast::<Object<Self>>() };
            if borrowed.shape().to_addr_usize() != template.to_addr_usize() {
                return None;
            }
            let flags = borrowed.data().flags;
            if flags.contains(RegExpFlags::STICKY) {
                return None;
            }
            let needs_reset = if flags.contains(RegExpFlags::GLOBAL) {
                borrowed.properties().storage[0].as_i32() != Some(0)
            } else {
                borrowed.properties().storage[0].as_number()?;
                false
            };
            let result = replace(&borrowed.data().matcher, flags, &input, &replacement);
            if needs_reset {
                let Ok(mut mut_obj) = object.try_borrow_mut() else {
                    return None;
                };
                mut_obj.properties_mut().storage[0] = JsValue::new(0);
            }
            Some(result)
        }
        #[cfg(feature = "trace")]
        {
            let borrowed = object.try_borrow_mut().ok()?;
            // SAFETY: Verified `object.is::<Self>()` above, so the object has layout `Object<Self>`.
            let mut borrowed = unsafe { GcRefMut::cast::<Object<Self>>(borrowed) };
            if borrowed.shape().to_addr_usize() != template.to_addr_usize() {
                return None;
            }
            let flags = borrowed.data().flags;
            if flags.contains(RegExpFlags::STICKY) {
                return None;
            }
            if flags.contains(RegExpFlags::GLOBAL) {
                if borrowed.properties().storage[0].as_i32() != Some(0) {
                    borrowed.properties_mut().storage[0] = JsValue::new(0);
                }
            } else if borrowed.properties().storage[0].as_number().is_none() {
                return None;
            }
            Some(replace(
                &borrowed.data().matcher,
                flags,
                &input,
                &replacement,
            ))
        }
    }

    /// Replace a primitive string using the original `RegExp` methods and a literal replacement.
    ///
    /// Returns the replacement to run when the fast path applies.
    pub(crate) fn try_replace_literal(
        input: &JsValue,
        pattern: &JsValue,
        replacement: &JsValue,
        context: &Context,
    ) -> Option<LiteralReplace> {
        let object = pattern.as_object_borrowed()?;
        let regexp = object.downcast_ref::<Self>()?;
        let flags = regexp.flags;
        let replacement = replacement.as_string()?;
        let input = input.as_string()?;
        if flags.contains(RegExpFlags::STICKY) || replacement.contains(b'$') {
            return None;
        }

        let intrinsics = context.intrinsics();
        let template = intrinsics.templates().regexp().shape();
        let global = flags.contains(RegExpFlags::GLOBAL);
        {
            let object = object.try_borrow().ok()?;
            if object.shape().to_addr_usize() != template.to_addr_usize()
                || (!global && object.properties().storage[0].as_number().is_none())
            {
                return None;
            }
        }

        let slots = intrinsics.regexp_prototype_slots.get()?;
        if !slots.getters_are_original(|storage| {
            slots.replace.is_original(storage)
                && slots.flags.is_original(storage)
                && slots.exec.is_original(storage)
        }) || context.check_runtime_limits().is_err()
        {
            return None;
        }

        let matcher = Rc::clone(&regexp.matcher);
        drop(regexp);
        if global {
            object.try_borrow_mut().ok()?.properties_mut().storage[0] = JsValue::new(0);
        }
        Some(LiteralReplace {
            matcher,
            flags,
            input,
            replacement,
        })
    }

    /// `RegExp.prototype [ @@replace ] ( string, replaceValue )`
    ///
    /// The [@@replace]() method replaces some or all matches of a this pattern in a string by a replacement,
    /// and returns the result of the replacement as a new string.
    /// The replacement can be a string or a function to be called for each match.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype-@@replace
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@replace
    pub(crate) fn replace(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // Helper enum.
        enum CallableOrString {
            FunctionalReplace(JsObject),
            ReplaceValue(JsString),
        }

        // 1. Let rx be the this value.
        // 2. If rx is not an Object, throw a TypeError exception.
        let rx = this.as_object().ok_or_else(|| {
            JsNativeError::typ().with_message(
                "RegExp.prototype[Symbol.replace] method called on incompatible value",
            )
        })?;

        // 3. Let S be ? ToString(string).
        let s = args.get_or_undefined(0).to_string(context)?;

        // 4. Let lengthS be the length of S.
        let length_s = s.len();

        let replace_value = args.get_or_undefined(1);

        // 5. Let functionalReplace be IsCallable(replaceValue).
        let functional_replace = replace_value.as_callable();

        // 6. If functionalReplace is false, then
        let replace_value = if let Some(callable) = functional_replace {
            CallableOrString::FunctionalReplace(callable)
        } else {
            // a. Set replaceValue to ? ToString(replaceValue).
            CallableOrString::ReplaceValue(replace_value.to_string(context)?)
        };

        // 7. Let flags be ? ToString(? Get(rx, "flags")).
        let flags = rx.get(js_string!("flags"), context)?.to_string(context)?;

        // 8. If flags contains "g", let global be true. Otherwise, let global be false.
        let global = flags.contains(b'g');

        // 9. If global is true, then
        let full_unicode = if global {
            // a. If flags contains "u" or "v", let fullUnicode be true. Otherwise, let fullUnicode be false.
            let full_unicode = flags.contains(b'u') || flags.contains(b'v');

            // b. Perform ? Set(rx, "lastIndex", +0𝔽, true).
            rx.set(js_string!("lastIndex"), 0, true, context)?;

            full_unicode
        } else {
            false
        };

        if let CallableOrString::ReplaceValue(ref replacement) = replace_value
            && !replacement.contains(b'$')
            && let Some(regexp) = rx.downcast_ref::<Self>()
            && Self::has_builtin_exec(&rx, context)
            && !regexp.flags.contains(RegExpFlags::STICKY)
            && global == regexp.flags.contains(RegExpFlags::GLOBAL)
            && (!global
                || full_unicode
                    == regexp
                        .flags
                        .intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS))
            && rx
                .borrow()
                .properties()
                .get_own_named_data_property_value(&js_string!("lastIndex").into())
                .is_some_and(|value| value.as_number().is_some())
        {
            // Global matching leaves lastIndex at the zero written above.
            // Single matching coerces its numeric lastIndex without writing it.
            let (matcher, flags) = (Rc::clone(&regexp.matcher), regexp.flags);
            drop(regexp);
            return Ok(Self::replace_literal(&matcher, flags, &s, replacement, context)?.into());
        }

        // 10. Let results be a new empty List.
        let mut results = Vec::new();

        // SKIPPED: 11. Let done be false.
        //
        // NOTE(HalidOdat): We don't keep track of `done`, we just break when done is true.

        // 12. Repeat, while done is false,
        loop {
            // a. Let result be ? RegExpExec(rx, S).
            let result = Self::abstract_exec(&rx, s.clone(), context)?;

            // b. If result is null, set done to true.
            let Some(result) = result else {
                // SKIPPED: 1. Set done to true.
                break;
            };

            // c. Else,
            //  i. Append result to results.
            results.push(result.clone());

            //  ii. If global is false, then
            if !global {
                // SKIPPED: 1. Set done to true.
                break;
            }

            //  iii. Else,
            //    1. Let matchStr be ? ToString(? Get(result, "0")).
            let match_str = result.get(0, context)?.to_string(context)?;

            //    2. If matchStr is the empty String, then
            if match_str.is_empty() {
                // a. Let thisIndex be ℝ(? ToLength(? Get(rx, "lastIndex"))).
                let this_index = rx
                    .get(js_string!("lastIndex"), context)?
                    .to_length(context)?;

                // b. Let nextIndex be AdvanceStringIndex(S, thisIndex, fullUnicode).
                let next_index = advance_string_index(&s, this_index, full_unicode);

                // c. Perform ? Set(rx, "lastIndex", 𝔽(nextIndex), true).
                rx.set(
                    js_string!("lastIndex"),
                    JsValue::new(next_index),
                    true,
                    context,
                )?;
            }
        }

        // 16. If nextSourcePosition ≥ lengthS, return accumulatedResult.
        // 17. Return the string-concatenation of accumulatedResult and the substring of S from nextSourcePosition.

        // 13. Let accumulatedResult be the empty String.
        let mut accumulated_result = vec![];

        // 14. Let nextSourcePosition be 0.
        let mut next_source_position = 0;

        // 15. For each element result of results, do
        for result in results {
            // a. Let resultLength be ? LengthOfArrayLike(result).
            let result_length = result.length_of_array_like(context)? as i64;

            // b. Let nCaptures be max(resultLength - 1, 0).
            let n_captures = std::cmp::max(result_length - 1, 0);

            // c. Let matched be ? ToString(? Get(result, "0")).
            let matched = result.get(0, context)?.to_string(context)?;

            // d. Let matchLength be the length of matched.
            let match_length = matched.len();

            // e. Let position be ? ToIntegerOrInfinity(? Get(result, "index")).
            let position = result
                .get(js_string!("index"), context)?
                .to_integer_or_infinity(context)?;

            // f. Set position to the result of clamping position between 0 and lengthS.
            let position = position.clamp_finite(0, length_s as i64) as usize;

            // g. Let captures be a new empty List.
            let mut captures = Vec::new();

            // h. Let n be 1.
            // i. Repeat, while n ≤ nCaptures,
            for n in 1..=n_captures {
                // i. Let capN be ? Get(result, ! ToString(𝔽(n))).
                let mut cap_n = result.get(n, context)?;

                // ii. If capN is not undefined, then
                if !cap_n.is_undefined() {
                    // 1. Set capN to ? ToString(capN).
                    cap_n = cap_n.to_string(context)?.into();
                }

                // iii. Append capN to captures.
                captures.push(cap_n);

                // iv. NOTE: When n = 1, the preceding step puts the first element into captures (at index 0).
                //     More generally, the nth capture (the characters captured by the nth set of capturing parentheses)
                //     is at captures[n - 1].
                //
                // v. Set n to n + 1.
            }

            // j. Let namedCaptures be ? Get(result, "groups").
            let mut named_captures = result.get(js_string!("groups"), context)?;

            let replacement = match replace_value {
                // k. If functionalReplace is true, then
                CallableOrString::FunctionalReplace(ref replace_value) => {
                    // i. Let replacerArgs be the list-concatenation of « matched », captures, and « 𝔽(position), S ».
                    let mut replacer_args = vec![JsValue::new(matched)];
                    replacer_args.extend(captures);
                    replacer_args.push(position.into());
                    replacer_args.push(s.clone().into());

                    // ii. If namedCaptures is not undefined, then
                    if !named_captures.is_undefined() {
                        // 1. Append namedCaptures to replacerArgs.
                        replacer_args.push(named_captures);
                    }

                    // iii. Let replValue be ? Call(replaceValue, undefined, replacerArgs).
                    let repl_value =
                        replace_value.call(&JsValue::undefined(), &replacer_args, context)?;

                    // iv. Let replacement be ? ToString(replValue).
                    repl_value.to_string(context)?
                }
                // l. Else,
                CallableOrString::ReplaceValue(ref replace_value) => {
                    // i. If namedCaptures is not undefined, then
                    if !named_captures.is_undefined() {
                        // 1. Set namedCaptures to ? ToObject(namedCaptures).
                        named_captures = named_captures.to_object(context)?.into();
                    }

                    // ii. Let replacement be ? GetSubstitution(matched, S, position, captures, namedCaptures, replaceValue).
                    string::get_substitution(
                        &matched,
                        &s,
                        position,
                        &captures,
                        &named_captures,
                        replace_value,
                        context,
                    )?
                }
            };

            // m. If position ≥ nextSourcePosition, then
            if position >= next_source_position {
                // i. NOTE: position should not normally move backwards.
                //    If it does, it is an indication of an ill-behaving RegExp subclass or use of
                //    an access triggered side-effect to change the global flag or other characteristics of rx.
                //    In such cases, the corresponding substitution is ignored.

                // ii. Set accumulatedResult to the string-concatenation of accumulatedResult, the substring of S from nextSourcePosition to position, and replacement.
                accumulated_result.extend(s.get_expect(next_source_position..position).iter());
                accumulated_result.extend(replacement.iter());

                // iii. Set nextSourcePosition to position + matchLength.
                next_source_position = position + match_length;
            }
        }

        // 16. If nextSourcePosition ≥ lengthS, return accumulatedResult.
        if next_source_position >= length_s {
            return Ok(js_string!(&accumulated_result[..]).into());
        }

        // 17. Return the string-concatenation of accumulatedResult and the substring of S from nextSourcePosition.
        Ok(js_string!(
            &JsString::from(&accumulated_result[..]),
            &s.get_expect(next_source_position..)
        )
        .into())
    }

    /// `RegExp.prototype[ @@search ]( string )`
    ///
    /// This method executes a search for a match between a this regular expression and a string.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype-@@search
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@search
    pub(crate) fn search(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let rx be the this value.
        // 2. If Type(rx) is not Object, throw a TypeError exception.
        let rx = this.as_object().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("RegExp.prototype[Symbol.search] method called on incompatible value")
        })?;

        // 3. Let S be ? ToString(string).
        let arg_str = args.get_or_undefined(0).to_string(context)?;

        // 4. Let previousLastIndex be ? Get(rx, "lastIndex").
        let previous_last_index = rx.get(js_string!("lastIndex"), context)?;

        // 5. If SameValue(previousLastIndex, +0𝔽) is false, then
        if !JsValue::same_value(&previous_last_index, &JsValue::new(0)) {
            // a. Perform ? Set(rx, "lastIndex", +0𝔽, true).
            rx.set(js_string!("lastIndex"), 0, true, context)?;
        }

        // 6. Let result be ? RegExpExec(rx, S).
        let result = Self::abstract_exec(&rx, arg_str, context)?;

        // 7. Let currentLastIndex be ? Get(rx, "lastIndex").
        let current_last_index = rx.get(js_string!("lastIndex"), context)?;

        // 8. If SameValue(currentLastIndex, previousLastIndex) is false, then
        if !JsValue::same_value(&current_last_index, &previous_last_index) {
            // a. Perform ? Set(rx, "lastIndex", previousLastIndex, true).
            rx.set(js_string!("lastIndex"), previous_last_index, true, context)?;
        }

        // 9. If result is null, return -1𝔽.
        // 10. Return ? Get(result, "index").
        result.map_or_else(
            || Ok(JsValue::new(-1)),
            |result| result.get(js_string!("index"), context),
        )
    }

    /// Check for an ordinary lookup of this realm's built-in exec method.
    fn has_builtin_exec(rx: &JsObject, context: &Context) -> bool {
        let prototype = context.intrinsics().constructors().regexp().prototype();
        let key = js_string!("exec").into();
        let rx = rx.borrow();
        if rx.prototype().as_ref() != Some(&prototype) || rx.properties().contains_key(&key) {
            return false;
        }

        let prototype = prototype.borrow();
        let Some(exec) = prototype
            .properties()
            .get_own_named_data_property_value(&key)
            .and_then(JsValue::as_object)
        else {
            return false;
        };
        exec.downcast_ref::<NativeFunctionObject>()
            .is_some_and(|native| {
                native.f.is_pointer(Self::exec) && native.realm.as_ref() == Some(context.realm())
            })
    }

    fn split_builtin(
        splitter: &Self,
        input: &JsString,
        limit: u32,
        context: &mut Context,
    ) -> JsResult<JsObject> {
        let pieces = limit_match!(context, |check| Self::split_pieces(
            splitter, input, limit, check
        ));
        Ok(Array::create_array_from_dense_elements(pieces, context))
    }

    fn split_pieces(
        splitter: &Self,
        input: &JsString,
        limit: u32,
        check: Option<StepCheck<'_>>,
    ) -> ThinVec<JsValue> {
        let full_unicode = splitter
            .flags
            .intersects(RegExpFlags::UNICODE | RegExpFlags::UNICODE_SETS);
        let input_units = MatchInput::new(input, full_unicode);

        if input.is_empty() {
            return input_units
                .find_first_range(&splitter.matcher, 0, check)
                .is_none()
                .then(|| input.clone().into())
                .into_iter()
                .collect();
        }

        let limit = limit as usize;
        let mut pieces = ThinVec::new();
        let mut previous_end = 0;
        if splitter.matcher.captures_count() == 0 {
            for range in input_units.find_ranges_from(&splitter.matcher, 0, check) {
                if range.start == input.len() {
                    break;
                }
                if range.end == previous_end {
                    continue;
                }

                pieces.push(input.get_expect(previous_end..range.start).into());
                previous_end = range.end;
                if pieces.len() == limit {
                    break;
                }
            }
        } else {
            'matches: for matched in input_units.find_from(&splitter.matcher, 0, check) {
                if matched.start() == input.len() {
                    break;
                }
                if matched.end() == previous_end {
                    continue;
                }

                pieces.push(input.get_expect(previous_end..matched.start()).into());
                previous_end = matched.end();
                if pieces.len() == limit {
                    break;
                }

                for capture in matched.captures {
                    pieces.push(
                        capture.map_or_else(JsValue::undefined, |range| {
                            input.get_expect(range).into()
                        }),
                    );
                    if pieces.len() == limit {
                        break 'matches;
                    }
                }
            }
        }

        if pieces.len() < limit {
            pieces.push(input.get_expect(previous_end..).into());
        }
        pieces
    }

    /// Split with the intrinsic `RegExp` matcher when the observable properties are original.
    pub(crate) fn try_split_builtin(
        rx: &JsObject,
        input: &JsString,
        limit: &JsValue,
        require_builtin_split: bool,
        context: &mut Context,
    ) -> Option<JsResult<JsObject>> {
        let limit = if limit.is_undefined() {
            u32::MAX
        } else {
            f64_to_uint32(limit.as_number()?)
        };
        let intrinsics = context.intrinsics();
        let template = intrinsics.templates().regexp().shape();
        if rx.try_borrow().ok()?.shape().to_addr_usize() != template.to_addr_usize()
            || !intrinsics
                .regexp_prototype_slots
                .get()?
                .splitter_is_builtin(require_builtin_split)
        {
            return None;
        }

        // Construct checks the stack with this, the constructor, two arguments,
        // and newTarget still on it.
        let construct_stack = context
            .vm
            .stack
            .len()
            .saturating_add(Self::CONSTRUCTOR_ARGUMENTS + 3);
        if context.runtime_limits().stack_size_limit() <= construct_stack
            || context.check_runtime_limits().is_err()
        {
            return None;
        }

        let regexp = rx.downcast_ref::<Self>()?;
        // The sticky flag of the temporary splitter selects match positions.
        // The original compiled matcher can already search from each position.
        Some(if limit == 0 {
            Ok(Array::create_array_from_list([], context))
        } else {
            Self::split_builtin(&regexp, input, limit, context)
        })
    }

    /// `RegExp.prototype [ @@split ] ( string, limit )`
    ///
    /// The [@@split]() method splits a String object into an array of strings by separating the string into substrings.
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype-@@split
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/RegExp/@@split
    pub(crate) fn split(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let rx be the this value.
        // 2. If Type(rx) is not Object, throw a TypeError exception.
        let rx = this.as_object().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("RegExp.prototype.split method called on incompatible value")
        })?;

        // 3. Let S be ? ToString(string).
        let arg_str = args.get_or_undefined(0).to_string(context)?;
        let limit = args.get_or_undefined(1);
        if let Some(parts) = Self::try_split_builtin(&rx, &arg_str, limit, false, context) {
            return Ok(parts?.into());
        }

        // 4. Let C be ? SpeciesConstructor(rx, %RegExp%).
        let constructor = rx.species_constructor(StandardConstructors::regexp, context)?;

        // 5. Let flags be ? ToString(? Get(rx, "flags")).
        let flags = rx.get(js_string!("flags"), context)?.to_string(context)?;

        // 6. If flags contains "u" or "v", let unicodeMatching be true.
        // 7. Else, let unicodeMatching be false.
        let unicode = flags.contains(b'u') || flags.contains(b'v');

        // 8. If flags contains "y", let newFlags be flags.
        // 9. Else, let newFlags be the string-concatenation of flags and "y".
        let new_flags = if flags.contains(b'y') {
            flags
        } else {
            js_string!(&flags, js_str!("y"))
        };

        // 10. Let splitter be ? Construct(C, « rx, newFlags »).
        let splitter = constructor.construct(
            &[this.clone(), new_flags.into()],
            Some(&constructor),
            context,
        )?;

        // 13. If limit is undefined, let lim be 2^32 - 1; else let lim be ℝ(? ToUint32(limit)).
        let lim = if limit.is_undefined() {
            u32::MAX
        } else {
            limit.to_u32(context)?
        };

        // 14. If lim is 0, return A.
        if lim == 0 {
            return Ok(Array::array_create(0, None, context)?.into());
        }

        // The intrinsic constructor makes a fresh splitter. Its lastIndex
        // and results are private while exec is the built-in data property.
        if constructor == Self::get(context.intrinsics())
            && Self::has_builtin_exec(&splitter, context)
            && let Some(splitter) = splitter.downcast_ref::<Self>()
        {
            return Ok(Self::split_builtin(&splitter, &arg_str, lim, context)?.into());
        }

        // 11. Let A be ! ArrayCreate(0).
        let a = Array::array_create(0, None, context)?;

        // 12. Let lengthA be 0.
        let mut length_a = 0;

        // 15. Let size be the length of S.
        let size = arg_str.len() as u64;

        // 16. If size is 0, then
        if size == 0 {
            // a. Let z be ? RegExpExec(splitter, S).
            let result = Self::abstract_exec(&splitter, arg_str.clone(), context)?;

            // b. If z is not null, return A.
            if result.is_some() {
                return Ok(a.into());
            }

            // c. Perform ! CreateDataPropertyOrThrow(A, "0", S).
            a.create_data_property_or_throw(0, arg_str, context)?;

            // d. Return A.
            return Ok(a.into());
        }

        // 17. Let p be 0.
        // 18. Let q be p.
        let mut p = 0;
        let mut q = p;

        // 19. Repeat, while q < size,
        while q < size {
            // a. Perform ? Set(splitter, "lastIndex", 𝔽(q), true).
            splitter.set(js_string!("lastIndex"), JsValue::new(q), true, context)?;

            // b. Let z be ? RegExpExec(splitter, S).
            let result = Self::abstract_exec(&splitter, arg_str.clone(), context)?;

            // c. If z is null, set q to AdvanceStringIndex(S, q, unicodeMatching).
            // d. Else,
            if let Some(result) = result {
                // i. Let e be ℝ(? ToLength(? Get(splitter, "lastIndex"))).
                let mut e = splitter
                    .get(js_string!("lastIndex"), context)?
                    .to_length(context)?;

                // ii. Set e to min(e, size).
                e = std::cmp::min(e, size);

                // iii. If e = p, set q to AdvanceStringIndex(S, q, unicodeMatching).
                // iv. Else,
                if e == p {
                    q = advance_string_index(&arg_str, q, unicode);
                } else {
                    // 1. Let T be the substring of S from p to q.
                    let arg_str_substring = arg_str.get_expect(p as usize..q as usize);

                    // 2. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(lengthA)), T).
                    a.create_data_property_or_throw(length_a, arg_str_substring, context)?;

                    // 3. Set lengthA to lengthA + 1.
                    length_a += 1;

                    // 4. If lengthA = lim, return A.
                    if length_a == lim {
                        return Ok(a.into());
                    }

                    // 5. Set p to e.
                    p = e;

                    // 6. Let numberOfCaptures be ? LengthOfArrayLike(z).
                    let mut number_of_captures = result.length_of_array_like(context)? as isize;

                    // 7. Set numberOfCaptures to max(numberOfCaptures - 1, 0).
                    number_of_captures = std::cmp::max(number_of_captures - 1, 0);

                    // 8. Let i be 1.
                    // 9. Repeat, while i ≤ numberOfCaptures,
                    for i in 1..=number_of_captures {
                        // a. Let nextCapture be ? Get(z, ! ToString(𝔽(i))).
                        let next_capture = result.get(i, context)?;

                        // b. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(lengthA)), nextCapture).
                        a.create_data_property_or_throw(length_a, next_capture, context)?;

                        // d. Set lengthA to lengthA + 1.
                        length_a += 1;

                        // e. If lengthA = lim, return A.
                        if length_a == lim {
                            return Ok(a.into());
                        }
                    }

                    // 10. Set q to p.
                    q = p;
                }
            } else {
                q = advance_string_index(&arg_str, q, unicode);
            }
        }

        // 20. Let T be the substring of S from p to size.
        let arg_str_substring = arg_str.get_expect(p as usize..size as usize);

        // 21. Perform ! CreateDataPropertyOrThrow(A, ! ToString(𝔽(lengthA)), T).
        a.create_data_property_or_throw(length_a, arg_str_substring, context)?;

        // 22. Return A.
        Ok(a.into())
    }

    /// [`RegExp.prototype.compile ( pattern, flags )`][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-regexp.prototype.compile
    #[cfg(feature = "annex-b")]
    fn compile(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let O be the this value.
        // 2. Perform ? RequireInternalSlot(O, [[RegExpMatcher]]).

        let this = this
            .as_object()
            .filter(|o| o.is::<RegExp>())
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("`RegExp.prototype.compile` cannot be called for a non-object")
            })?;
        let pattern = args.get_or_undefined(0);
        let flags = args.get_or_undefined(1);
        // 3. If pattern is an Object and pattern has a [[RegExpMatcher]] internal slot, then
        let (pattern, flags) = if let Some((p, f)) = pattern.as_object().and_then(|o| {
            o.downcast_ref::<RegExp>()
                .map(|rx| (rx.original_source.clone(), rx.original_flags.clone()))
        }) {
            //     a. If flags is not undefined, throw a TypeError exception.
            if !flags.is_undefined() {
                return Err(JsNativeError::typ()
                    .with_message(
                        "`RegExp.prototype.compile` cannot be \
                called with both a RegExp initializer and new flags",
                    )
                    .into());
            }
            //     b. Let P be pattern.[[OriginalSource]].
            //     c. Let F be pattern.[[OriginalFlags]].
            (p.into(), f.into())
        } else {
            // 4. Else,
            //     a. Let P be pattern.
            //     b. Let F be flags.
            (pattern.clone(), flags.clone())
        };

        let regexp = Self::compile_native_regexp(&pattern, &flags, context)?;

        // 5. Return ? RegExpInitialize(O, P, F).
        {
            *this
                .downcast_mut::<RegExp>()
                .expect("already checked that the object was a RegExp") = regexp;
        }

        this.set(js_string!("lastIndex"), 0, true, context)?;

        Ok(this.into())
    }
}

/// `22.2.5.2.3 AdvanceStringIndex ( S, index, unicode )`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-advancestringindex
fn advance_string_index(s: &JsString, index: u64, unicode: bool) -> u64 {
    // Regress only works with utf8, so this function differs from the spec.

    // 1. Assert: index ≤ 2^53 - 1.

    // 2. If unicode is false, return index + 1.
    if !unicode {
        return index + 1;
    }

    // 3. Let length be the number of code units in S.
    let length = s.len() as u64;

    // 4. If index + 1 ≥ length, return index + 1.
    if index + 1 > length {
        return index + 1;
    }

    // 5. Let cp be ! CodePointAt(S, index).
    let code_point = s.code_point_at(index as usize);

    index + code_point.code_unit_count() as u64
}

//! A parser that turns JSON text into values without recursion.
//!
//! The parser keeps the arrays and objects that it has opened on a stack in
//! the heap, so a text that nests many levels deep needs no native stack.

use std::{
    cell::RefCell,
    hash::{Hash, Hasher},
};

use crate::{
    Context, JsError, JsString, JsValue,
    builtins::{Array, OrdinaryObject},
    object::{
        DenseElementVec, JsObject,
        shape::{Shape, slot::SlotAttributes},
    },
    property::PropertyKey,
    string::{JsStr, JsStrVariant, StaticJsStrings},
    vm::NATIVE_WORK_CHUNK,
};

use super::JsonNode;
use rustc_hash::{FxHashMap, FxHasher};

/// Why the parser stopped.
pub(super) enum Failure {
    /// The text is not valid JSON.
    Syntax,

    /// The context stopped the parser, for example because the instruction
    /// budget ran out.
    Engine(JsError),
}

impl From<JsError> for Failure {
    fn from(error: JsError) -> Self {
        Self::Engine(error)
    }
}

/// The value that the text describes, and the source text of its primitive
/// values if the caller asked for it.
pub(super) struct Parsed {
    pub(super) value: JsValue,
    pub(super) source: Option<JsonNode>,
}

/// How many values the parser reads between two charges to the instruction
/// budget.
const CHARGE_INTERVAL: usize = 128;

const KEY_CACHE_SIZE: usize = 64;
const MAX_CACHED_KEY_LEN: usize = 64;
const MIN_KEY_CACHE_TEXT_LEN: usize = 512;
const KEY_CACHE_RETRY_INTERVAL: usize = 4096;

const VALUE_CACHE_SIZE: usize = 64;
const MAX_CACHED_VALUE_LEN: usize = 24;
const MIN_VALUE_CACHE_TEXT_LEN: usize = 512;
const VALUE_CACHE_RETRY_INTERVAL: usize = 4096;
const SLOT_UNIQUE_MISS_THRESHOLD: u8 = 8;

const MAX_PREDICTED_SHAPES: usize = 32;
const NESTED_SHAPE_TABLE_SIZE: usize = 32;
const MAX_RETAINED_VALUES_STACK_CAP: usize = 4096;

/// Exact IEEE-754 powers of ten for short decimal fast-path scaling (`<= 15` total digits).
const POW10: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

thread_local! {
    /// Lazily populated single-byte ASCII static `JsString` table. Static strings
    /// avoid heap refcounting on clone and drop while keeping at most 128 entries.
    static ASCII_CHAR_STRINGS: RefCell<[Option<JsString>; 128]> =
        const { RefCell::new([const { None }; 128]) };
    /// Reusable empty value stack across `JSON.parse` calls. Always cleared on drop
    /// so no GC roots are retained between calls.
    static VALUES_STACK_SCRATCH: RefCell<Vec<JsValue>> = const { RefCell::new(Vec::new()) };
}

struct ValuesStack<'a> {
    owned: Vec<JsValue>,
    tls: Option<std::cell::RefMut<'a, Vec<JsValue>>>,
}

impl ValuesStack<'_> {
    #[inline]
    fn as_mut(&mut self) -> &mut Vec<JsValue> {
        self.tls.as_deref_mut().unwrap_or(&mut self.owned)
    }
}

impl Drop for ValuesStack<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.tls.as_deref_mut() {
            buf.clear();
            if buf.capacity() > MAX_RETAINED_VALUES_STACK_CAP {
                *buf = Vec::new();
            }
        }
    }
}

#[inline]
fn ascii_char_string_in(table: &mut [Option<JsString>; 128], byte: u8) -> JsString {
    let slot = &mut table[usize::from(byte)];
    if let Some(existing) = slot {
        return existing.clone();
    }
    let interned = StaticJsStrings::intern_or_clone(&JsString::from(JsStr::latin1(&[byte])));
    *slot = Some(interned.clone());
    interned
}

#[inline]
fn key_cache_index<T: Hash>(units: &[T], size: usize) -> usize {
    let mut hash = FxHasher::default();
    units.hash(&mut hash);
    let h = hash.finish();
    ((h ^ (h >> 32)) as usize) & (size - 1)
}

pub(super) const fn is_whitespace(unit: u32) -> bool {
    matches!(unit, 0x09 | 0x0A | 0x0D | 0x20)
}

/// A code unit of the text. The text is Latin1 or UTF-16.
trait Unit: Copy + Eq + Hash {
    fn get(self) -> u32;

    fn plain_prefix(units: &[Self]) -> usize;

    /// Fast inline hash for short unescaped string value caching (`len >= 2`).
    fn fast_short_hash(units: &[Self]) -> usize;

    /// Matches a preformatted plain ASCII `"key":` token directly against `slice`.
    fn starts_with_ascii_token(slice: &[Self], token: &[u8]) -> bool;

    /// Matches `expected` (known free of quotes, backslashes, and control code units)
    /// directly against raw input `units`.
    fn matches_plain(units: &[Self], expected: JsStr<'_>) -> bool;

    fn number(units: &[Self], buffer: &mut Vec<u8>) -> Result<f64, Failure>;

    fn view(units: &[Self]) -> JsStr<'_>;

    /// Makes a string from code units that need no unescaping.
    fn string(units: &[Self]) -> JsString {
        JsString::from(Self::view(units))
    }

    /// Appends code units to a UTF-16 buffer.
    fn append(units: &[Self], buffer: &mut Vec<u16>);
}

impl Unit for u8 {
    #[inline]
    fn plain_prefix(units: &[Self]) -> usize {
        super::plain_prefix(units)
    }

    #[inline]
    fn fast_short_hash(units: &[Self]) -> usize {
        let len = units.len();
        debug_assert!(len >= 2);
        let first = u64::from(units[0]);
        let second = u64::from(units[1]);
        let mid = u64::from(units[len >> 1]);
        let last = u64::from(units[len - 1]);
        let key = first | (second << 8) | (mid << 16) | (last << 24) | ((len as u64) << 32);
        (key.wrapping_mul(0x517c_c1b7_2722_0a95) >> 58) as usize
    }

    #[inline]
    fn starts_with_ascii_token(slice: &[Self], token: &[u8]) -> bool {
        slice.starts_with(token)
    }

    #[inline]
    fn matches_plain(units: &[Self], expected: JsStr<'_>) -> bool {
        expected.as_latin1().is_some_and(|bytes| units == bytes)
    }

    fn number(units: &[Self], _: &mut Vec<u8>) -> Result<f64, Failure> {
        fast_float2::parse(units).map_err(|_| Failure::Syntax)
    }

    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

    #[inline]
    fn view(units: &[Self]) -> JsStr<'_> {
        JsStr::latin1(units)
    }

    fn append(units: &[Self], buffer: &mut Vec<u16>) {
        buffer.extend(units.iter().map(|&unit| u16::from(unit)));
    }
}

impl Unit for u16 {
    #[inline]
    fn plain_prefix(units: &[Self]) -> usize {
        units
            .iter()
            .take_while(|&&c| !matches!(c, 0..=0x1f | 0x22 | 0x5c))
            .count()
    }

    #[inline]
    fn fast_short_hash(units: &[Self]) -> usize {
        let len = units.len();
        debug_assert!(len >= 2);
        let first = u64::from(units[0]);
        let mid = u64::from(units[len >> 1]);
        let last = u64::from(units[len - 1]);
        let key = first ^ (mid.rotate_left(16)) ^ (last.rotate_left(32)) ^ ((len as u64) << 48);
        (key.wrapping_mul(0x517c_c1b7_2722_0a95) >> 58) as usize
    }

    #[inline]
    fn starts_with_ascii_token(slice: &[Self], token: &[u8]) -> bool {
        slice.len() >= token.len()
            && slice[..token.len()]
                .iter()
                .zip(token)
                .all(|(&unit, &expected)| unit == u16::from(expected))
    }

    #[inline]
    fn matches_plain(units: &[Self], expected: JsStr<'_>) -> bool {
        expected == JsStr::utf16(units)
    }

    fn number(units: &[Self], buffer: &mut Vec<u8>) -> Result<f64, Failure> {
        buffer.clear();
        buffer.extend(units.iter().map(|&unit| unit as u8));
        fast_float2::parse(buffer.as_slice()).map_err(|_| Failure::Syntax)
    }

    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

    #[inline]
    fn view(units: &[Self]) -> JsStr<'_> {
        JsStr::utf16(units)
    }

    fn append(units: &[Self], buffer: &mut Vec<u16>) {
        buffer.extend_from_slice(units);
    }
}

/// Parses `text` as JSON.
///
/// With `want_source`, it also returns the source text of every primitive
/// value, which `JSON.parse` gives to a reviver.
pub(super) fn parse(
    text: JsStr<'_>,
    want_source: bool,
    context: &mut Context,
) -> Result<Parsed, Failure> {
    VALUES_STACK_SCRATCH.with(|cell| {
        let mut stack = match cell.try_borrow_mut() {
            Ok(mut tls) => {
                tls.clear();
                ValuesStack {
                    owned: Vec::new(),
                    tls: Some(tls),
                }
            }
            Err(_) => ValuesStack {
                owned: Vec::new(),
                tls: None,
            },
        };
        let values_stack = stack.as_mut();
        ASCII_CHAR_STRINGS.with(|ascii_cell| {
            let mut ascii_fallback;
            let mut ascii_guard = ascii_cell.try_borrow_mut().ok();
            let ascii_chars = if let Some(table) = ascii_guard.as_deref_mut() {
                table
            } else {
                ascii_fallback = [const { None }; 128];
                &mut ascii_fallback
            };
            match text.variant() {
                JsStrVariant::Latin1(units) => {
                    Parser::new(units, want_source, values_stack, ascii_chars, context).parse()
                }
                JsStrVariant::Utf16(units) => {
                    Parser::new(units, want_source, values_stack, ascii_chars, context).parse()
                }
            }
        })
    })
}

/// Cached layout for a shared ordinary extensible shape built by this parser.
/// No JS runs before parsing finishes, so every cached layout has sequential
/// default enumerable/writable/configurable named string data slots `0..keys.len()`
/// and empty indexed properties.
struct PredictedLayout {
    shape: Shape,
    shape_addr: usize,
    keys: Box<[JsString]>,
    /// Packed `"key":` ASCII tokens for every slot when `all_ascii_plain_keys` is true.
    raw_tokens: Box<[u8]>,
    /// `(offset, len)` inside `raw_tokens` for each slot.
    token_spans: Box<[(u16, u16)]>,
    /// True when every key is short (`<= MAX_CACHED_KEY_LEN`) and free of quotes,
    /// backslashes, and control code units, permitting raw in-place matching.
    all_plain_keys: bool,
    /// True when every key is also Latin1/ASCII so `raw_tokens` holds exact `"key":` bytes.
    all_ascii_plain_keys: bool,
    /// Bitmask of slots whose string values have repeatedly missed `value_cache`
    /// (unique fields like `name`, `email`, IDs), bypassing cache lookup & pollution.
    skip_value_cache: u64,
    /// Consecutive `value_cache` misses per slot (`len == keys.len()`).
    slot_misses: Box<[u8]>,
}

#[derive(Clone, Copy)]
struct NestedShapeEntry {
    parent_layout: u16,
    slot_idx: u16,
    child_layout: u16,
}

struct ShapeCache {
    layouts: Vec<PredictedLayout>,
    nested: [Option<NestedShapeEntry>; NESTED_SHAPE_TABLE_SIZE],
}

impl ShapeCache {
    fn new() -> Self {
        Self {
            layouts: Vec::new(),
            nested: [None; NESTED_SHAPE_TABLE_SIZE],
        }
    }

    #[inline]
    fn layout(&self, id: u16) -> &PredictedLayout {
        &self.layouts[usize::from(id)]
    }

    #[inline]
    fn layout_mut(&mut self, id: u16) -> &mut PredictedLayout {
        &mut self.layouts[usize::from(id)]
    }

    #[inline]
    fn nested_slot(parent_layout: u16, slot_idx: usize) -> usize {
        ((usize::from(parent_layout).wrapping_mul(31)) ^ slot_idx) & (NESTED_SHAPE_TABLE_SIZE - 1)
    }

    #[inline]
    fn lookup_nested(&self, parent_layout: u16, slot_idx: usize) -> Option<u16> {
        let slot = u16::try_from(slot_idx).ok()?;
        let entry = self.nested[Self::nested_slot(parent_layout, slot_idx)]?;
        (entry.parent_layout == parent_layout && entry.slot_idx == slot)
            .then_some(entry.child_layout)
    }

    #[inline]
    fn record_nested(&mut self, parent_layout: u16, slot_idx: usize, child_layout: u16) {
        if let Ok(slot) = u16::try_from(slot_idx) {
            self.nested[Self::nested_slot(parent_layout, slot_idx)] = Some(NestedShapeEntry {
                parent_layout,
                slot_idx: slot,
                child_layout,
            });
        }
    }

    fn register(&mut self, object: &JsObject) -> Option<u16> {
        if !object.is::<OrdinaryObject>() {
            return None;
        }
        let borrowed = object.borrow();
        if !borrowed.extensible() {
            return None;
        }
        let shape = borrowed.shape();
        if !shape.is_shared() {
            return None;
        }
        let properties = borrowed.properties();
        let len = properties.storage.len();
        if !properties.indexed_properties().is_known_empty() || !(1..=64).contains(&len) {
            return None;
        }
        let shape_addr = shape.to_addr_usize();
        if let Some(pos) = self
            .layouts
            .iter()
            .position(|layout| layout.shape_addr == shape_addr)
        {
            return Some(pos as u16);
        }
        if self.layouts.len() >= MAX_PREDICTED_SHAPES {
            return None;
        }
        let default_attrs =
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
        let (keys, all_plain_keys, all_ascii_plain_keys) = shape.with_named_slots(|slots| {
            let iter = slots.iter();
            if iter.len() != len {
                return None;
            }
            let mut keys = Vec::with_capacity(len);
            let mut all_plain = true;
            let mut all_ascii_plain = true;
            for (idx, (key, slot)) in iter.enumerate() {
                let PropertyKey::String(name) = key else {
                    return None;
                };
                if slot.index as usize != idx
                    || slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(default_attrs)
                {
                    return None;
                }
                if all_plain {
                    let s = name.as_str();
                    if s.len() > MAX_CACHED_KEY_LEN {
                        all_plain = false;
                        all_ascii_plain = false;
                    } else {
                        match s.variant() {
                            JsStrVariant::Latin1(bytes) => {
                                if super::plain_prefix(bytes) != bytes.len() {
                                    all_plain = false;
                                    all_ascii_plain = false;
                                } else if all_ascii_plain && !bytes.is_ascii() {
                                    all_ascii_plain = false;
                                }
                            }
                            JsStrVariant::Utf16(units) => {
                                all_ascii_plain = false;
                                if units.iter().any(|&c| matches!(c, 0..=0x1F | 0x22 | 0x5C)) {
                                    all_plain = false;
                                }
                            }
                        }
                    }
                }
                keys.push(name.clone());
            }
            Some((keys.into_boxed_slice(), all_plain, all_ascii_plain))
        })?;
        let (raw_tokens, token_spans) = if all_ascii_plain_keys {
            let total_bytes: usize = keys.iter().map(|k| k.len() + 3).sum();
            let mut buf = Vec::with_capacity(total_bytes);
            let mut spans = Vec::with_capacity(keys.len());
            for key in &keys {
                let start = buf.len() as u16;
                buf.push(b'"');
                buf.extend_from_slice(key.as_str().as_latin1().expect("ASCII key"));
                buf.push(b'"');
                buf.push(b':');
                spans.push((start, (buf.len() - usize::from(start)) as u16));
            }
            (buf.into_boxed_slice(), spans.into_boxed_slice())
        } else {
            (Box::default(), Box::default())
        };
        let slot_misses = vec![0u8; keys.len()].into_boxed_slice();
        let id = self.layouts.len() as u16;
        self.layouts.push(PredictedLayout {
            shape: shape.clone(),
            shape_addr,
            keys,
            raw_tokens,
            token_spans,
            all_plain_keys,
            all_ascii_plain_keys,
            skip_value_cache: 0,
            slot_misses,
        });
        Some(id)
    }
}

/// An array or object that is open, with its values stored on `Parser::values_stack`
/// starting at `base` (for arrays and predicted objects).
enum Open {
    Array {
        base: usize,
        last_layout: Option<u16>,
        #[allow(
            clippy::box_collection,
            reason = "keep Open enum small when reviver is absent"
        )]
        nodes: Option<Box<Vec<JsonNode>>>,
    },
    Object {
        object: ObjectBuilder,
        /// None when the input already matched the next predicted slot.
        key: Option<PropertyKey>,
        last_child_layout: Option<u16>,
        entries: Option<Box<FxHashMap<PropertyKey, JsonNode>>>,
    },
}

/// Only objects built by this parser can supply a shape. No JS runs before
/// parsing finishes, so cached shared slots are guaranteed to be default named
/// data properties in insertion order.
enum ObjectBuilder {
    Ordinary(JsObject),
    Predicted { layout: u16, base: usize },
}

impl ObjectBuilder {
    #[inline]
    fn new(
        open: &[Open],
        values_stack: &[JsValue],
        shape_cache: &ShapeCache,
        context: &Context,
    ) -> Self {
        let predicted = match open.last() {
            Some(Open::Array { last_layout, .. }) => *last_layout,
            Some(Open::Object {
                object: Self::Predicted { layout, base },
                ..
            }) => shape_cache.lookup_nested(*layout, values_stack.len() - *base),
            Some(Open::Object {
                object: Self::Ordinary(_),
                last_child_layout,
                ..
            }) => *last_child_layout,
            None => None,
        };
        if let Some(layout) = predicted {
            return Self::Predicted {
                layout,
                base: values_stack.len(),
            };
        }
        Self::Ordinary(
            context
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, []),
        )
    }

    #[inline]
    fn insert(
        &mut self,
        key: Option<&PropertyKey>,
        value: JsValue,
        values_stack: &mut Vec<JsValue>,
        shape_cache: &ShapeCache,
        context: &mut Context,
    ) -> Result<(), Failure> {
        if let Self::Predicted { layout, base } = *self {
            let layout = shape_cache.layout(layout);
            let slot_idx = values_stack.len() - base;
            let matches = match key {
                None => true,
                Some(PropertyKey::String(name)) => layout
                    .keys
                    .get(slot_idx)
                    .is_some_and(|expected| expected == name),
                Some(_) => false,
            };
            if matches {
                values_stack.push(value);
                return Ok(());
            }
            // Mismatch (including duplicates, extra keys and array indices).
            // Replay only the validated prefix before defining the new key.
            *self = Self::Ordinary(Self::replay(layout, values_stack, base, context));
        }
        let Self::Ordinary(object) = self else {
            unreachable!()
        };
        let key = key.expect("only predicted objects can omit the key");
        if !object
            .borrow_mut()
            .properties_mut()
            .try_insert_default_named(key, &value)
        {
            object.create_data_property_or_throw(key.clone(), value, context)?;
        }
        Ok(())
    }

    #[cold]
    fn replay(
        layout: &PredictedLayout,
        values_stack: &mut Vec<JsValue>,
        base: usize,
        context: &Context,
    ) -> JsObject {
        let object = context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, []);
        for (name, value) in layout.keys.iter().zip(values_stack.drain(base..)) {
            let key = PropertyKey::from(name.clone());
            let inserted = object
                .borrow_mut()
                .properties_mut()
                .try_insert_default_named(&key, &value);
            debug_assert!(inserted);
        }
        object
    }

    #[inline]
    fn finish(
        self,
        values_stack: &mut Vec<JsValue>,
        shape_cache: &mut ShapeCache,
        context: &Context,
    ) -> (JsObject, Option<u16>) {
        match self {
            Self::Ordinary(object) => {
                let layout = shape_cache.register(&object);
                (object, layout)
            }
            Self::Predicted { layout: id, base } => {
                let count = values_stack.len() - base;
                let expected_len = shape_cache.layout(id).keys.len();
                if count == expected_len {
                    let shape = shape_cache.layout(id).shape.clone();
                    let object = JsObject::from_shape_and_values(
                        shape,
                        values_stack.drain(base..),
                        OrdinaryObject,
                    );
                    (object, Some(id))
                } else {
                    let object = Self::replay(shape_cache.layout(id), values_stack, base, context);
                    let registered = shape_cache.register(&object);
                    (object, registered)
                }
            }
        }
    }
}

/// A finished value, and its source text.
struct Item {
    value: JsValue,
    node: Option<JsonNode>,
    /// Layout ID if this finished value is an object with a cacheable shared shape.
    object_layout: Option<u16>,
}

enum ParsedString<'a, T> {
    Unescaped(&'a [T]),
    Escaped(JsString),
}

impl<T: Unit> ParsedString<'_, T> {
    fn into_string(self) -> JsString {
        match self {
            Self::Unescaped(units) => T::string(units),
            Self::Escaped(string) => string,
        }
    }
}

struct CachedKey<'a, T> {
    units: &'a [T],
    property: PropertyKey,
}

struct KeyCache<'a, T> {
    entries: [Option<CachedKey<'a, T>>; KEY_CACHE_SIZE],
    consecutive_misses: usize,
    retry_at: usize,
}

struct CachedString<'a, T> {
    units: &'a [T],
    value: JsString,
    hits: u8,
}

struct StringValueCache<'a, T> {
    entries: [Option<CachedString<'a, T>>; VALUE_CACHE_SIZE],
    consecutive_misses: usize,
    retry_at: usize,
}

struct Parser<'a, 's, 'ctx, T> {
    text: &'a [T],
    position: usize,
    want_source: bool,
    requires_checkpoints: bool,
    context: &'ctx mut Context,
    /// Shared value stack for open arrays and predicted objects (strictly LIFO).
    values_stack: &'s mut Vec<JsValue>,
    /// Thread-local single-byte ASCII static string cache borrowed once per parse.
    ascii_chars: &'s mut [Option<JsString>; 128],
    /// Per-parse cache of reusable object shapes and nested `(parent, slot) -> child` edges.
    shape_cache: ShapeCache,
    /// Reused to unescape strings.
    buffer: Vec<u16>,
    /// Reused to read UTF-16 numbers into ASCII bytes for `fast_float2`.
    number: Vec<u8>,
    key_cache: Option<Box<KeyCache<'a, T>>>,
    value_cache: Option<Box<StringValueCache<'a, T>>>,
    unpredicted_keys_seen: usize,
    /// The values read since the last charge to the instruction budget.
    uncharged: usize,
    /// The position up to which the text is charged as native work.
    charged_position: usize,
}

impl<'a, 's, 'ctx, T: Unit> Parser<'a, 's, 'ctx, T> {
    fn new(
        text: &'a [T],
        want_source: bool,
        values_stack: &'s mut Vec<JsValue>,
        ascii_chars: &'s mut [Option<JsString>; 128],
        context: &'ctx mut Context,
    ) -> Self {
        let requires_checkpoints = context.requires_execution_checkpoints();
        Self {
            text,
            position: 0,
            want_source,
            requires_checkpoints,
            context,
            values_stack,
            ascii_chars,
            shape_cache: ShapeCache::new(),
            buffer: Vec::new(),
            number: Vec::new(),
            key_cache: None,
            value_cache: None,
            unpredicted_keys_seen: 0,
            uncharged: 0,
            charged_position: 0,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u32> {
        self.text.get(self.position).map(|unit| unit.get())
    }

    #[inline]
    fn skip_whitespace(&mut self) {
        let text = self.text;
        let mut pos = self.position;
        if let Some(unit) = text.get(pos)
            && unit.get() <= 0x20
            && is_whitespace(unit.get())
        {
            pos += 1;
            while let Some(unit) = text.get(pos)
                && is_whitespace(unit.get())
            {
                pos += 1;
            }
            self.position = pos;
        }
    }

    /// Charges the values read so far to the instruction budget and checks the
    /// deadline of the context.
    fn charge(&mut self, count: usize) -> Result<(), Failure> {
        if self.requires_checkpoints {
            self.context
                .consume_instruction_budget_batch(count)
                .map_err(|error| Failure::Engine(error.into()))?;
            self.charge_text()?;
        }
        Ok(())
    }

    /// Charges the text read since the last charge as native work, one unit
    /// for each code unit.
    #[cold]
    fn charge_text(&mut self) -> Result<(), Failure> {
        let units = self.position - self.charged_position;
        self.charged_position = self.position;
        self.context
            .charge_native_work(units as u64)
            .map_err(|error| Failure::Engine(error.into()))
    }

    /// Counts one more value, and charges the instruction budget now and then.
    #[inline]
    fn count_value(&mut self) -> Result<(), Failure> {
        if !self.requires_checkpoints {
            return Ok(());
        }
        self.uncharged += 1;
        if self.uncharged >= CHARGE_INTERVAL {
            let count = std::mem::take(&mut self.uncharged);
            self.charge(count)?;
        }
        Ok(())
    }

    fn parse(mut self) -> Result<Parsed, Failure> {
        // A text costs at least one instruction, like a script that creates the
        // value.
        self.charge(1)?;

        let mut open: Vec<Open> = Vec::with_capacity(8);
        let root = 'text: loop {
            // Read the start of a value.
            self.skip_whitespace();
            let mut item = match self.peek() {
                Some(0x7B) => {
                    // `{`
                    self.position += 1;
                    self.skip_whitespace();
                    if self.peek() == Some(0x7D) {
                        let object = self
                            .context
                            .intrinsics()
                            .templates()
                            .ordinary_object()
                            .create(OrdinaryObject, []);
                        self.position += 1;
                        self.count_value()?;
                        Item {
                            node: self
                                .want_source
                                .then(|| JsonNode::Object(object.clone(), FxHashMap::default())),
                            value: object.into(),
                            object_layout: None,
                        }
                    } else {
                        let object = ObjectBuilder::new(
                            &open,
                            self.values_stack,
                            &self.shape_cache,
                            self.context,
                        );
                        let key = self.read_key(&object)?;
                        open.push(Open::Object {
                            object,
                            key,
                            last_child_layout: None,
                            entries: self.want_source.then(|| Box::new(FxHashMap::default())),
                        });
                        continue;
                    }
                }
                Some(0x5B) => {
                    // `[`
                    self.position += 1;
                    self.skip_whitespace();
                    if self.peek() == Some(0x5D) {
                        self.position += 1;
                        self.count_value()?;
                        let array = Array::create_array_from_list(
                            std::iter::empty::<JsValue>(),
                            self.context,
                        );
                        Item {
                            node: self
                                .want_source
                                .then(|| JsonNode::Array(array.clone(), Vec::new())),
                            value: array.into(),
                            object_layout: None,
                        }
                    } else {
                        open.push(Open::Array {
                            base: self.values_stack.len(),
                            last_layout: None,
                            nodes: self.want_source.then(|| Box::new(Vec::new())),
                        });
                        continue;
                    }
                }
                Some(0x22) => {
                    let start = self.position;
                    let parsed = self.read_string()?;
                    let string = self.string_value(parsed, open.last());
                    self.count_value()?;
                    self.primitive(start, string.into())
                }
                Some(0x2D | 0x30..=0x39) => {
                    let start = self.position;
                    let number = self.read_number()?;
                    self.count_value()?;
                    self.primitive(start, number)
                }
                Some(0x74) => self.read_literal(b"true", JsValue::from(true))?,
                Some(0x66) => self.read_literal(b"false", JsValue::from(false))?,
                Some(0x6E) => self.read_literal(b"null", JsValue::null())?,
                _ => return Err(Failure::Syntax),
            };

            // Hand the finished value to the array or object that is open, and
            // close the ones that end here.
            loop {
                match open.last_mut() {
                    None => break 'text item,
                    Some(Open::Array {
                        last_layout, nodes, ..
                    }) => {
                        if item.object_layout.is_some() {
                            *last_layout = item.object_layout;
                        }
                        self.values_stack.push(item.value);
                        if let (Some(nodes), Some(node)) = (nodes, item.node) {
                            nodes.push(node);
                        }
                        self.skip_whitespace();
                        match self.peek() {
                            Some(0x2C) => {
                                // `,`
                                self.position += 1;
                                break;
                            }
                            Some(0x5D) => {
                                // `]`
                                self.position += 1;
                                let Some(Open::Array { base, nodes, .. }) = open.pop() else {
                                    unreachable!("the last open item is an array");
                                };
                                let count = self.values_stack.len() - base;
                                let mut values = DenseElementVec::with_capacity(count);
                                for value in self.values_stack.drain(base..) {
                                    values.push(value);
                                }
                                let array =
                                    Array::create_array_from_dense_elements(values, self.context);
                                self.count_value()?;
                                item = Item {
                                    node: nodes.map(|nodes| JsonNode::Array(array.clone(), *nodes)),
                                    value: array.into(),
                                    object_layout: None,
                                };
                            }
                            _ => return Err(Failure::Syntax),
                        }
                    }
                    Some(Open::Object {
                        object,
                        key,
                        last_child_layout,
                        entries,
                    }) => {
                        if let Some(child_layout) = item.object_layout {
                            match object {
                                ObjectBuilder::Predicted { layout, base } => {
                                    self.shape_cache.record_nested(
                                        *layout,
                                        self.values_stack.len() - *base,
                                        child_layout,
                                    );
                                }
                                ObjectBuilder::Ordinary(_) => {
                                    *last_child_layout = Some(child_layout);
                                }
                            }
                        }
                        if key.is_none() {
                            debug_assert!(matches!(object, ObjectBuilder::Predicted { .. }));
                            self.values_stack.push(item.value);
                        } else {
                            object.insert(
                                key.as_ref(),
                                item.value,
                                self.values_stack,
                                &self.shape_cache,
                                self.context,
                            )?;
                        }
                        if let (Some(entries), Some(node)) = (entries, item.node) {
                            // The last occurrence of a duplicate name supplies its source.
                            entries.insert(key.take().expect("a reviver requires keys"), node);
                        }
                        self.skip_whitespace();
                        match self.peek() {
                            Some(0x2C) => {
                                // `,`
                                self.position += 1;
                                self.skip_whitespace();
                                *key = self.read_key(object)?;
                                break;
                            }
                            Some(0x7D) => {
                                // `}`
                                self.position += 1;
                                let Some(Open::Object {
                                    object, entries, ..
                                }) = open.pop()
                                else {
                                    unreachable!("the last open item is an object");
                                };
                                self.count_value()?;
                                let (object, object_layout) = object.finish(
                                    self.values_stack,
                                    &mut self.shape_cache,
                                    self.context,
                                );
                                item = Item {
                                    node: entries
                                        .map(|entries| JsonNode::Object(object.clone(), *entries)),
                                    value: object.into(),
                                    object_layout,
                                };
                            }
                            _ => return Err(Failure::Syntax),
                        }
                    }
                }
            }
        };

        self.skip_whitespace();
        if self.position != self.text.len() {
            return Err(Failure::Syntax);
        }
        let uncharged = std::mem::take(&mut self.uncharged);
        self.charge(uncharged)?;

        Ok(Parsed {
            value: root.value,
            source: root.node,
        })
    }

    /// Preserve the exact code units, including escapes and lone surrogates.
    #[inline]
    fn primitive(&self, start: usize, value: JsValue) -> Item {
        let node = self.want_source.then(|| {
            JsonNode::Primitive(value.clone(), T::string(&self.text[start..self.position]))
        });
        Item {
            value,
            node,
            object_layout: None,
        }
    }

    #[inline]
    fn string_value(&mut self, parsed: ParsedString<'a, T>, parent: Option<&Open>) -> JsString {
        if let ParsedString::Unescaped(units) = &parsed {
            let units = *units;
            if units.is_empty() {
                return StaticJsStrings::EMPTY_STRING;
            }
            if units.len() == 1 {
                let code = units[0].get();
                if code < 128 {
                    return ascii_char_string_in(self.ascii_chars, code as u8);
                }
            }
            if units.len() >= 2
                && units.len() <= MAX_CACHED_VALUE_LEN
                && self.text.len() >= MIN_VALUE_CACHE_TEXT_LEN
            {
                let predicted_slot = match parent {
                    Some(Open::Object {
                        object: ObjectBuilder::Predicted { layout, base },
                        key: None,
                        ..
                    }) => {
                        let slot_idx = self.values_stack.len() - *base;
                        let layout_ref = self.shape_cache.layout(*layout);
                        if slot_idx < layout_ref.keys.len() {
                            if (layout_ref.skip_value_cache & (1u64 << slot_idx)) != 0 {
                                return T::string(units);
                            }
                            Some((*layout, slot_idx))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let cache = self.value_cache.get_or_insert_with(|| {
                    Box::new(StringValueCache {
                        entries: std::array::from_fn(|_| None),
                        consecutive_misses: 0,
                        retry_at: 0,
                    })
                });
                if self.position >= cache.retry_at {
                    let index = T::fast_short_hash(units) & (VALUE_CACHE_SIZE - 1);
                    let entry = &mut cache.entries[index];
                    if let Some(cached) = entry
                        && cached.units == units
                    {
                        cached.hits = cached.hits.saturating_add(1).min(3);
                        cache.consecutive_misses = 0;
                        if let Some((layout_id, slot_idx)) = predicted_slot {
                            self.shape_cache.layout_mut(layout_id).slot_misses[slot_idx] = 0;
                        }
                        return cached.value.clone();
                    }
                    let value = T::string(units);
                    // Second-chance protection prevents unique strings from evicting hot
                    // repeated strings (e.g. role/tag enums) on hash collisions.
                    if let Some(cached) = entry
                        && cached.hits > 0
                    {
                        cached.hits -= 1;
                    } else {
                        *entry = Some(CachedString {
                            units,
                            value: value.clone(),
                            hits: 0,
                        });
                    }
                    if let Some((layout_id, slot_idx)) = predicted_slot {
                        let layout_mut = self.shape_cache.layout_mut(layout_id);
                        let misses = layout_mut.slot_misses[slot_idx].saturating_add(1);
                        layout_mut.slot_misses[slot_idx] = misses;
                        if misses >= SLOT_UNIQUE_MISS_THRESHOLD {
                            layout_mut.skip_value_cache |= 1u64 << slot_idx;
                        }
                    }
                    cache.consecutive_misses += 1;
                    if cache.consecutive_misses == VALUE_CACHE_SIZE {
                        cache.retry_at = self.position.saturating_add(VALUE_CACHE_RETRY_INTERVAL);
                        cache.consecutive_misses = 0;
                    }
                    return value;
                }
            }
        }
        parsed.into_string()
    }

    /// Reads `"key":` and the white space after it.
    fn read_key(&mut self, object: &ObjectBuilder) -> Result<Option<PropertyKey>, Failure> {
        // Fast single-comparison match against preformatted `"key":` ASCII token.
        if !self.want_source
            && let ObjectBuilder::Predicted { layout, base } = *object
        {
            let layout = self.shape_cache.layout(layout);
            let slot_idx = self.values_stack.len() - base;
            if layout.all_ascii_plain_keys
                && let Some(&(offset, len)) = layout.token_spans.get(slot_idx)
            {
                let token = &layout.raw_tokens[usize::from(offset)..usize::from(offset + len)];
                if T::starts_with_ascii_token(&self.text[self.position..], token) {
                    self.position += usize::from(len);
                    return Ok(None);
                }
            }
        }
        if self.peek() != Some(0x22) {
            return Err(Failure::Syntax);
        }
        // Fallback in-place match for non-ASCII plain keys or whitespace before `:`.
        if !self.want_source
            && let ObjectBuilder::Predicted { layout, base } = *object
        {
            let layout = self.shape_cache.layout(layout);
            let slot_idx = self.values_stack.len() - base;
            if layout.all_plain_keys
                && let Some(expected) = layout.keys.get(slot_idx)
            {
                let expected = expected.as_str();
                let key_start = self.position + 1;
                let key_end = key_start + expected.len();
                if let Some(slice) = self.text.get(key_start..key_end)
                    && self.text.get(key_end).is_some_and(|u| u.get() == 0x22)
                    && T::matches_plain(slice, expected)
                {
                    let after_quote = key_end + 1;
                    if self.text.get(after_quote).is_some_and(|u| u.get() == 0x3A) {
                        self.position = after_quote + 1;
                        return Ok(None);
                    }
                    self.position = after_quote;
                    self.skip_whitespace();
                    if self.peek() != Some(0x3A) {
                        return Err(Failure::Syntax);
                    }
                    self.position += 1;
                    return Ok(None);
                }
            }
        }
        let key = self.read_string()?;
        self.skip_whitespace();
        if self.peek() != Some(0x3A) {
            return Err(Failure::Syntax);
        }
        self.position += 1;
        // Validate raw names before hashing or allocating anything. Escaped
        // keys and reviver source maps still go through full key conversion.
        if !self.want_source
            && let ObjectBuilder::Predicted { layout, base } = *object
            && let ParsedString::Unescaped(units) = &key
            && let Some(expected) = self
                .shape_cache
                .layout(layout)
                .keys
                .get(self.values_stack.len() - base)
            && expected.as_str() == T::view(units)
        {
            return Ok(None);
        }
        Ok(Some(self.property_key(key)))
    }

    fn property_key(&mut self, key: ParsedString<'a, T>) -> PropertyKey {
        if let ParsedString::Unescaped(units) = &key
            && units.len() <= MAX_CACHED_KEY_LEN
            && self.text.len() >= MIN_KEY_CACHE_TEXT_LEN
        {
            self.unpredicted_keys_seen += 1;
            if self.unpredicted_keys_seen >= 16 && self.key_cache.is_none() {
                self.key_cache = Some(Box::new(KeyCache {
                    entries: std::array::from_fn(|_| None),
                    consecutive_misses: 0,
                    retry_at: 0,
                }));
            }
            if let Some(cache) = self.key_cache.as_deref_mut()
                && self.position >= cache.retry_at
            {
                let units = *units;
                let index = key_cache_index(units, KEY_CACHE_SIZE);
                let entry = &mut cache.entries[index];
                // A collision replaces one entry. Code unit equality is required
                // before reusing the property key.
                if let Some(entry) = entry
                    && entry.units == units
                {
                    cache.consecutive_misses = 0;
                    return entry.property.clone();
                }

                let property = PropertyKey::from(T::string(units));
                *entry = Some(CachedKey {
                    units,
                    property: property.clone(),
                });
                cache.consecutive_misses += 1;
                if cache.consecutive_misses == KEY_CACHE_SIZE {
                    // A table's worth of misses indicates a stretch of unique keys.
                    // Try again after more text in case a repeated schema follows.
                    cache.retry_at = self.position.saturating_add(KEY_CACHE_RETRY_INTERVAL);
                    cache.consecutive_misses = 0;
                }
                return property;
            }
        }

        PropertyKey::from(key.into_string())
    }

    #[inline]
    fn read_literal(&mut self, word: &[u8], value: JsValue) -> Result<Item, Failure> {
        let end = self.position + word.len();
        let Some(units) = self.text.get(self.position..end) else {
            return Err(Failure::Syntax);
        };
        if units
            .iter()
            .zip(word)
            .any(|(unit, &expected)| unit.get() != u32::from(expected))
        {
            return Err(Failure::Syntax);
        }
        let start = self.position;
        self.position = end;
        self.count_value()?;
        Ok(self.primitive(start, value))
    }

    /// Reads a string, and the quotes around it. The position is at the
    /// opening quote.
    fn read_string(&mut self) -> Result<ParsedString<'a, T>, Failure> {
        self.position += 1;
        let start = self.position;
        let text = self.text;
        let mut next_charge = self.position + NATIVE_WORK_CHUNK;

        // Strings without escapes make up most of the text. They need no copy.
        if self.requires_checkpoints {
            // A long string is charged every `NATIVE_WORK_CHUNK` code units, so
            // the deadline can stop it.
            loop {
                if self.position == next_charge {
                    self.charge_text()?;
                    next_charge += NATIVE_WORK_CHUNK;
                }
                let end = next_charge.min(text.len());
                self.position += T::plain_prefix(&text[self.position..end]);
                if self.position == next_charge {
                    continue;
                }
                match self.peek() {
                    Some(0x22) => {
                        let units = &text[start..self.position];
                        self.position += 1;
                        return Ok(ParsedString::Unescaped(units));
                    }
                    Some(0x5C) => break,
                    Some(0x00..=0x1F) | None => return Err(Failure::Syntax),
                    Some(_) => unreachable!("plain prefix stopped at a special unit"),
                }
            }
        } else {
            self.position += T::plain_prefix(&text[self.position..]);
            match self.peek() {
                Some(0x22) => {
                    let units = &text[start..self.position];
                    self.position += 1;
                    return Ok(ParsedString::Unescaped(units));
                }
                Some(0x5C) => {}
                Some(0x00..=0x1F) | None => return Err(Failure::Syntax),
                Some(_) => unreachable!("plain prefix stopped at a special unit"),
            }
        }

        self.buffer.clear();
        T::append(&self.text[start..self.position], &mut self.buffer);
        loop {
            if self.requires_checkpoints && self.position >= next_charge {
                self.charge_text()?;
                next_charge = self.position + NATIVE_WORK_CHUNK;
            }
            let Some(unit) = self.peek() else {
                return Err(Failure::Syntax);
            };
            match unit {
                0x22 => {
                    self.position += 1;
                    return Ok(ParsedString::Escaped(JsString::from(
                        self.buffer.as_slice(),
                    )));
                }
                0x5C => {
                    self.position += 1;
                    let escaped = match self.peek() {
                        Some(0x22) => 0x22,
                        Some(0x5C) => 0x5C,
                        Some(0x2F) => 0x2F,
                        Some(0x62) => 0x08,
                        Some(0x66) => 0x0C,
                        Some(0x6E) => 0x0A,
                        Some(0x72) => 0x0D,
                        Some(0x74) => 0x09,
                        Some(0x75) => {
                            self.position += 1;
                            let mut code = 0_u16;
                            for _ in 0..4 {
                                let digit = self
                                    .peek()
                                    .and_then(char::from_u32)
                                    .and_then(|c| c.to_digit(16))
                                    .ok_or(Failure::Syntax)?;
                                // A hex digit is less than 16.
                                code = code << 4 | digit as u16;
                                self.position += 1;
                            }
                            self.buffer.push(code);
                            continue;
                        }
                        _ => return Err(Failure::Syntax),
                    };
                    self.position += 1;
                    self.buffer.push(escaped);
                }
                0x00..=0x1F => return Err(Failure::Syntax),
                _ => {
                    // A code unit of a Latin1 text is at most 0xFF, and one of a UTF-16
                    // text is at most 0xFFFF.
                    self.buffer.push(unit as u16);
                    self.position += 1;
                }
            }
        }
    }

    /// Reads a number. The position is at its first character.
    #[inline]
    fn read_number(&mut self) -> Result<JsValue, Failure> {
        let text = self.text;
        let start = self.position;
        let mut pos = start;
        let negative = text.get(pos).is_some_and(|u| u.get() == 0x2D);
        if negative {
            pos += 1;
        }

        // The integer part: `0`, or a digit from 1 to 9 and more digits.
        let digits_start = pos;
        // Only the <= 15 total digit cases use this accumulator. Longer decimal
        // tokens and exponents go through `fast_float2` with their original text.
        let mut magnitude = 0_u64;
        match text.get(pos).map(|u| u.get()) {
            Some(0x30) => pos += 1,
            Some(first @ 0x31..=0x39) => {
                magnitude = u64::from(first - 0x30);
                pos += 1;
                while let Some(unit) = text.get(pos) {
                    let digit = unit.get();
                    if !matches!(digit, 0x30..=0x39) {
                        break;
                    }
                    magnitude = magnitude
                        .wrapping_mul(10)
                        .wrapping_add(u64::from(digit - 0x30));
                    pos += 1;
                    if self.requires_checkpoints && pos - self.charged_position >= NATIVE_WORK_CHUNK
                    {
                        self.position = pos;
                        self.charge_text()?;
                    }
                }
            }
            _ => {
                self.position = pos;
                return Err(Failure::Syntax);
            }
        }
        let integer_digits = pos - digits_start;

        let next = text.get(pos).map(|u| u.get());
        // Fast exit for plain ASCII integers (no `.`, `e`, `E`).
        if !matches!(next, Some(0x2E | 0x45 | 0x65)) && integer_digits <= 15 {
            self.position = pos;
            if negative {
                if magnitude == 0 {
                    return Ok(JsValue::new(-0.0));
                }
                let value = -(magnitude as i64);
                return Ok(
                    i32::try_from(value).map_or_else(|_| JsValue::new(value as f64), JsValue::new)
                );
            }
            return Ok(i32::try_from(magnitude)
                .map_or_else(|_| JsValue::new(magnitude as f64), JsValue::new));
        }

        let mut has_fraction = false;
        let mut frac_digits = 0_usize;
        if next == Some(0x2E) {
            has_fraction = true;
            pos += 1;
            let frac_start = pos;
            while let Some(unit) = text.get(pos) {
                let digit = unit.get();
                if !matches!(digit, 0x30..=0x39) {
                    break;
                }
                magnitude = magnitude
                    .wrapping_mul(10)
                    .wrapping_add(u64::from(digit - 0x30));
                pos += 1;
                if self.requires_checkpoints && pos - self.charged_position >= NATIVE_WORK_CHUNK {
                    self.position = pos;
                    self.charge_text()?;
                }
            }
            frac_digits = pos - frac_start;
            if frac_digits == 0 {
                self.position = pos;
                return Err(Failure::Syntax);
            }
        }

        let mut has_exponent = false;
        if matches!(text.get(pos).map(|u| u.get()), Some(0x45 | 0x65)) {
            has_exponent = true;
            pos += 1;
            if matches!(text.get(pos).map(|u| u.get()), Some(0x2B | 0x2D)) {
                pos += 1;
            }
            self.position = pos;
            self.read_digits()?;
            pos = self.position;
        } else {
            self.position = pos;
        }

        // Up to 15 decimal digits fit exactly in `u64` and `f64`, and `POW10[0..=15]`
        // are exact in `f64`, so a single IEEE-754 division is correctly rounded.
        if !has_exponent && has_fraction && integer_digits + frac_digits <= 15 {
            if magnitude == 0 {
                return Ok(JsValue::new(if negative { -0.0 } else { 0.0 }));
            }
            let value = (magnitude as f64) / POW10[frac_digits];
            return Ok(JsValue::new(if negative { -value } else { value }));
        }

        let value = T::number(&text[start..pos], &mut self.number)?;
        Ok(JsValue::new(value))
    }

    /// Reads one or more digits.
    fn read_digits(&mut self) -> Result<(), Failure> {
        let start = self.position;
        while let Some(0x30..=0x39) = self.peek() {
            self.position += 1;
            if self.requires_checkpoints
                && self.position - self.charged_position >= NATIVE_WORK_CHUNK
            {
                self.charge_text()?;
            }
        }
        if self.position == start {
            Err(Failure::Syntax)
        } else {
            Ok(())
        }
    }
}

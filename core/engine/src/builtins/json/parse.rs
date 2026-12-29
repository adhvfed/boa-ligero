//! A parser that turns JSON text into values without recursion.
//!
//! The parser keeps the arrays and objects that it has opened on a stack in
//! the heap, so a text that nests many levels deep needs no native stack.

use std::hash::{Hash, Hasher};

use crate::{
    Context, JsError, JsString, JsValue,
    builtins::{Array, OrdinaryObject},
    object::{DenseElementVec, JsObject, shape::Shape},
    property::PropertyKey,
    string::{JsStr, JsStrVariant},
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

pub(super) const fn is_whitespace(unit: u32) -> bool {
    matches!(unit, 0x09 | 0x0A | 0x0D | 0x20)
}

/// A code unit of the text. The text is Latin1 or UTF-16.
trait Unit: Copy + Eq + Hash {
    fn get(self) -> u32;

    fn plain_prefix(units: &[Self]) -> usize;

    fn number(units: &[Self], buffer: &mut String) -> Result<f64, Failure>;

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

    fn number(units: &[Self], _: &mut String) -> Result<f64, Failure> {
        std::str::from_utf8(units)
            .map_err(|_| Failure::Syntax)?
            .parse()
            .map_err(|_| Failure::Syntax)
    }

    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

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

    fn number(units: &[Self], buffer: &mut String) -> Result<f64, Failure> {
        buffer.clear();
        buffer.extend(units.iter().map(|&unit| unit as u8 as char));
        buffer.parse().map_err(|_| Failure::Syntax)
    }

    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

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
    match text.variant() {
        JsStrVariant::Latin1(units) => Parser::new(units, want_source, context).parse(),
        JsStrVariant::Utf16(units) => Parser::new(units, want_source, context).parse(),
    }
}

/// An array or object that is open, with the values that it has so far.
enum Open {
    Array {
        values: DenseElementVec,
        nodes: Vec<JsonNode>,
    },
    Object {
        object: ObjectBuilder,
        /// None when the input already matched the next predicted slot.
        key: Option<PropertyKey>,
        entries: Option<FxHashMap<PropertyKey, JsonNode>>,
    },
}

/// Only a preceding array element built by this parser can supply a shape.
/// No JS runs before parsing finishes. Its shared slots are therefore exactly
/// the named data properties, in insertion order, with default attributes.
enum ObjectBuilder {
    Ordinary(JsObject),
    Predicted { shape: Shape, values: Vec<JsValue> },
}

impl ObjectBuilder {
    fn new(open: &[Open], context: &Context, scratch: &mut Vec<JsValue>) -> Self {
        if let Some(Open::Array { values, .. }) = open.last()
            && let Some(previous) = values
                .as_slice()
                .last()
                .and_then(JsValue::as_object_borrowed)
            && previous.is::<OrdinaryObject>()
        {
            let object = previous.borrow();
            let properties = object.properties();
            let len = properties.storage.len();
            if object.shape().is_shared()
                && properties.indexed_properties().is_known_empty()
                && (1..=64).contains(&len)
            {
                let mut values = std::mem::take(scratch);
                values.reserve(len);
                return Self::Predicted {
                    shape: object.shape().clone(),
                    values,
                };
            }
        }
        Self::Ordinary(
            context
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, []),
        )
    }

    fn insert(
        &mut self,
        key: Option<&PropertyKey>,
        value: JsValue,
        context: &mut Context,
    ) -> Result<(), Failure> {
        if let Self::Predicted { shape, values } = self {
            if key.is_none_or(|key| {
                shape.with_named_slots(|slots| {
                    slots
                        .iter()
                        .nth(values.len())
                        .is_some_and(|(expected, _)| expected == key)
                })
            }) {
                values.push(value);
                return Ok(());
            }
            // Mismatch (including duplicates, extra keys and array indices).
            // Replay only the validated prefix before defining the new key.
            *self = Self::Ordinary(Self::replay(shape, values, context));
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
    fn replay(shape: &Shape, values: &mut Vec<JsValue>, context: &Context) -> JsObject {
        let object = context
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, []);
        for (key, value) in shape.keys().iter().zip(values.drain(..)) {
            let inserted = object
                .borrow_mut()
                .properties_mut()
                .try_insert_default_named(key, &value);
            debug_assert!(inserted);
        }
        object
    }

    fn finish(self, context: &Context, scratch: &mut Vec<JsValue>) -> JsObject {
        match self {
            Self::Ordinary(object) => object,
            Self::Predicted { shape, mut values } => {
                let object = if shape.with_named_slots(|slots| slots.iter().len()) == values.len() {
                    JsObject::from_shape_and_values(shape, values.drain(..), OrdinaryObject)
                } else {
                    Self::replay(&shape, &mut values, context)
                };
                *scratch = values;
                object
            }
        }
    }
}

/// A finished value, and its source text.
struct Item {
    value: JsValue,
    node: Option<JsonNode>,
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

struct Parser<'a, 'ctx, T> {
    text: &'a [T],
    position: usize,
    want_source: bool,
    context: &'ctx mut Context,
    /// Reused to unescape strings.
    buffer: Vec<u16>,
    /// Reused to read numbers.
    number: String,
    key_cache: Option<Box<KeyCache<'a, T>>>,
    saw_object: bool,
    /// The values read since the last charge to the instruction budget.
    uncharged: usize,
    /// The position up to which the text is charged as native work.
    charged_position: usize,
}

impl<'a, 'ctx, T: Unit> Parser<'a, 'ctx, T> {
    fn new(text: &'a [T], want_source: bool, context: &'ctx mut Context) -> Self {
        Self {
            text,
            position: 0,
            want_source,
            context,
            buffer: Vec::new(),
            number: String::new(),
            key_cache: None,
            saw_object: false,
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
        while self.peek().is_some_and(is_whitespace) {
            self.position += 1;
        }
    }

    /// Charges the values read so far to the instruction budget and checks the
    /// deadline of the context.
    fn charge(&mut self, count: usize) -> Result<(), Failure> {
        if self.context.requires_execution_checkpoints() {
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

        // Only closed records release their buffer. A nested object can never
        // overwrite the pending fields of its parent.
        let mut scratch = Vec::new();
        let mut open: Vec<Open> = Vec::new();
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
                        }
                    } else {
                        if self.saw_object
                            && self.key_cache.is_none()
                            && self.text.len() >= MIN_KEY_CACHE_TEXT_LEN
                        {
                            self.key_cache = Some(Box::new(KeyCache {
                                entries: std::array::from_fn(|_| None),
                                consecutive_misses: 0,
                                retry_at: 0,
                            }));
                        }
                        self.saw_object = true;
                        let object = ObjectBuilder::new(&open, self.context, &mut scratch);
                        let key = self.read_key(&object)?;
                        open.push(Open::Object {
                            object,
                            key,
                            entries: self.want_source.then(FxHashMap::default),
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
                        }
                    } else {
                        open.push(Open::Array {
                            values: DenseElementVec::new(),
                            nodes: Vec::new(),
                        });
                        continue;
                    }
                }
                Some(0x22) => {
                    let start = self.position;
                    let string = self.read_string()?.into_string();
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
                    Some(Open::Array { values, nodes }) => {
                        values.push(item.value);
                        if let Some(node) = item.node {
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
                                let Some(Open::Array { values, nodes }) = open.pop() else {
                                    unreachable!("the last open item is an array");
                                };
                                let array =
                                    Array::create_array_from_dense_elements(values, self.context);
                                self.count_value()?;
                                item = Item {
                                    node: self
                                        .want_source
                                        .then(|| JsonNode::Array(array.clone(), nodes)),
                                    value: array.into(),
                                };
                            }
                            _ => return Err(Failure::Syntax),
                        }
                    }
                    Some(Open::Object {
                        object,
                        key,
                        entries,
                    }) => {
                        object.insert(key.as_ref(), item.value, self.context)?;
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
                                let object = object.finish(self.context, &mut scratch);
                                item = Item {
                                    node: entries
                                        .map(|entries| JsonNode::Object(object.clone(), entries)),
                                    value: object.into(),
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
    fn primitive(&self, start: usize, value: JsValue) -> Item {
        let node = self.want_source.then(|| {
            JsonNode::Primitive(value.clone(), T::string(&self.text[start..self.position]))
        });
        Item { value, node }
    }

    /// Reads `"key":` and the white space after it.
    fn read_key(&mut self, object: &ObjectBuilder) -> Result<Option<PropertyKey>, Failure> {
        if self.peek() != Some(0x22) {
            return Err(Failure::Syntax);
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
            && let ObjectBuilder::Predicted { shape, values } = object
            && let ParsedString::Unescaped(units) = &key
            && shape.with_named_slots(|slots| {
                matches!(slots.iter().nth(values.len()), Some((PropertyKey::String(name), _))
                    if name.as_str() == T::view(units))
            })
        {
            return Ok(None);
        }
        Ok(Some(self.property_key(key)))
    }

    fn property_key(&mut self, key: ParsedString<'a, T>) -> PropertyKey {
        if let ParsedString::Unescaped(units) = &key
            && units.len() <= MAX_CACHED_KEY_LEN
            && let Some(cache) = self.key_cache.as_deref_mut()
            && self.position >= cache.retry_at
        {
            let units = *units;
            let mut hash = FxHasher::default();
            units.hash(&mut hash);
            let index = usize::from(hash.finish().to_le_bytes()[0]) % KEY_CACHE_SIZE;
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

        PropertyKey::from(key.into_string())
    }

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
        // A long string is charged every `NATIVE_WORK_CHUNK` code units, so
        // the deadline can stop it.
        let mut next_charge = self.position + NATIVE_WORK_CHUNK;

        // Strings without escapes make up most of the text. They need no copy.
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

        self.buffer.clear();
        T::append(&self.text[start..self.position], &mut self.buffer);
        loop {
            if self.position >= next_charge {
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
    fn read_number(&mut self) -> Result<JsValue, Failure> {
        let start = self.position;
        let negative = self.peek() == Some(0x2D);
        if negative {
            self.position += 1;
        }

        // The integer part: `0`, or a digit from 1 to 9 and more digits.
        let digits_start = self.position;
        // Only the <= 15 digit case uses this accumulator. Longer decimal
        // tokens go through the full parser with their original text.
        let mut magnitude = 0_u64;
        match self.peek() {
            Some(0x30) => self.position += 1,
            Some(0x31..=0x39) => {
                while let Some(digit @ 0x30..=0x39) = self.peek() {
                    magnitude = magnitude
                        .wrapping_mul(10)
                        .wrapping_add(u64::from(digit - 0x30));
                    self.position += 1;
                    if self.position - self.charged_position >= NATIVE_WORK_CHUNK {
                        self.charge_text()?;
                    }
                }
            }
            _ => return Err(Failure::Syntax),
        }
        let integer_digits = self.position - digits_start;

        let mut is_integer = true;
        if self.peek() == Some(0x2E) {
            is_integer = false;
            self.position += 1;
            self.read_digits()?;
        }
        if let Some(0x45 | 0x65) = self.peek() {
            is_integer = false;
            self.position += 1;
            if let Some(0x2B | 0x2D) = self.peek() {
                self.position += 1;
            }
            self.read_digits()?;
        }

        // Up to 15 digits are exact in a `f64`, and in a `u64`.
        if is_integer && integer_digits <= 15 {
            if negative {
                if magnitude == 0 {
                    return Ok(JsValue::new(-0.0));
                }
                // The magnitude has at most 15 digits.
                let value = -(magnitude as i64);
                return Ok(
                    i32::try_from(value).map_or_else(|_| JsValue::new(value as f64), JsValue::new)
                );
            }
            return Ok(i32::try_from(magnitude)
                .map_or_else(|_| JsValue::new(magnitude as f64), JsValue::new));
        }

        let value = T::number(&self.text[start..self.position], &mut self.number)?;
        Ok(JsValue::new(value))
    }

    /// Reads one or more digits.
    fn read_digits(&mut self) -> Result<(), Failure> {
        let start = self.position;
        while let Some(0x30..=0x39) = self.peek() {
            self.position += 1;
            if self.position - self.charged_position >= NATIVE_WORK_CHUNK {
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

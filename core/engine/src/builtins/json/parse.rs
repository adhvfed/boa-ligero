//! A parser that turns JSON text into values without recursion.
//!
//! The parser keeps the arrays and objects that it has opened on a stack in
//! the heap, so a text that nests many levels deep needs no native stack.

use crate::{
    Context, JsError, JsString, JsValue,
    builtins::{Array, OrdinaryObject},
    object::JsObject,
    property::PropertyKey,
    string::{JsStr, JsStrVariant},
    vm::NATIVE_WORK_CHUNK,
};

use super::JsonNode;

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

/// A code unit of the text. The text is Latin1 or UTF-16.
trait Unit: Copy {
    fn get(self) -> u32;

    /// Makes a string from code units that need no unescaping.
    fn string(units: &[Self]) -> JsString;

    /// Appends code units to a UTF-16 buffer.
    fn append(units: &[Self], buffer: &mut Vec<u16>);
}

impl Unit for u8 {
    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

    fn string(units: &[Self]) -> JsString {
        JsString::from(JsStr::latin1(units))
    }

    fn append(units: &[Self], buffer: &mut Vec<u16>) {
        buffer.extend(units.iter().map(|&unit| u16::from(unit)));
    }
}

impl Unit for u16 {
    #[inline]
    fn get(self) -> u32 {
        u32::from(self)
    }

    fn string(units: &[Self]) -> JsString {
        JsString::from(JsStr::utf16(units))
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
        values: Vec<JsValue>,
        nodes: Vec<JsonNode>,
    },
    Object {
        object: JsObject,
        /// The key whose value is being read.
        key: PropertyKey,
        /// The key as the reviver sees it.
        key_text: String,
        entries: Vec<(String, JsonNode)>,
    },
}

/// A finished value, and its source text.
struct Item {
    value: JsValue,
    node: Option<JsonNode>,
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
        while let Some(0x09 | 0x0A | 0x0D | 0x20) = self.peek() {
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

        let mut open: Vec<Open> = Vec::new();
        let root = 'text: loop {
            // Read the start of a value.
            self.skip_whitespace();
            let mut item = match self.peek() {
                Some(0x7B) => {
                    // `{`
                    self.position += 1;
                    self.skip_whitespace();
                    let object = self
                        .context
                        .intrinsics()
                        .templates()
                        .ordinary_object()
                        .create(OrdinaryObject, []);
                    if self.peek() == Some(0x7D) {
                        self.position += 1;
                        self.count_value()?;
                        Item {
                            value: object.into(),
                            node: self.want_source.then(|| JsonNode::Object(Vec::new())),
                        }
                    } else {
                        let (key, key_text) = self.read_key()?;
                        open.push(Open::Object {
                            object,
                            key,
                            key_text,
                            entries: Vec::new(),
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
                            value: array.into(),
                            node: self.want_source.then(|| JsonNode::Array(Vec::new())),
                        }
                    } else {
                        open.push(Open::Array {
                            values: Vec::new(),
                            nodes: Vec::new(),
                        });
                        continue;
                    }
                }
                Some(0x22) => {
                    let start = self.position;
                    let string = self.read_string()?;
                    self.count_value()?;
                    Item {
                        value: string.into(),
                        node: self.source_of(start),
                    }
                }
                Some(0x2D | 0x30..=0x39) => {
                    let start = self.position;
                    let number = self.read_number()?;
                    self.count_value()?;
                    Item {
                        value: number,
                        node: self.source_of(start),
                    }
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
                                let array = Array::create_array_from_list(values, self.context);
                                self.count_value()?;
                                item = Item {
                                    value: array.into(),
                                    node: self.want_source.then_some(JsonNode::Array(nodes)),
                                };
                            }
                            _ => return Err(Failure::Syntax),
                        }
                    }
                    Some(Open::Object {
                        object,
                        key,
                        key_text,
                        entries,
                    }) => {
                        // A parsed object is an extensible ordinary object until the
                        // reviver runs. Use the literal path for new named properties,
                        // including "__proto__", and ordinary definition for duplicates
                        // and array indices.
                        if !object
                            .borrow_mut()
                            .properties_mut()
                            .try_insert_default_named(key, &item.value)
                        {
                            object.create_data_property_or_throw(
                                key.clone(),
                                item.value,
                                self.context,
                            )?;
                        }
                        if let Some(node) = item.node {
                            entries.push((std::mem::take(key_text), node));
                        }
                        self.skip_whitespace();
                        match self.peek() {
                            Some(0x2C) => {
                                // `,`
                                self.position += 1;
                                self.skip_whitespace();
                                let (next_key, next_text) = self.read_key()?;
                                let Some(Open::Object { key, key_text, .. }) = open.last_mut()
                                else {
                                    unreachable!("the last open item is an object");
                                };
                                *key = next_key;
                                *key_text = next_text;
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
                                item = Item {
                                    value: object.into(),
                                    node: self.want_source.then_some(JsonNode::Object(entries)),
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

    /// The source text of the primitive value that starts at `start` and ends
    /// at the position, if the caller wants it.
    fn source_of(&self, start: usize) -> Option<JsonNode> {
        self.want_source.then(|| {
            let mut text = Vec::with_capacity(self.position - start);
            T::append(&self.text[start..self.position], &mut text);
            JsonNode::Primitive(String::from_utf16_lossy(&text))
        })
    }

    /// Reads `"key":` and the white space after it.
    fn read_key(&mut self) -> Result<(PropertyKey, String), Failure> {
        if self.peek() != Some(0x22) {
            return Err(Failure::Syntax);
        }
        let key = self.read_string()?;
        self.skip_whitespace();
        if self.peek() != Some(0x3A) {
            return Err(Failure::Syntax);
        }
        self.position += 1;
        let key_text = if self.want_source {
            key.to_std_string_escaped()
        } else {
            String::new()
        };
        Ok((PropertyKey::from(key), key_text))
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
        Ok(Item {
            value,
            node: self.source_of(start),
        })
    }

    /// Reads a string, and the quotes around it. The position is at the
    /// opening quote.
    fn read_string(&mut self) -> Result<JsString, Failure> {
        self.position += 1;
        let start = self.position;
        // A long string is charged every `NATIVE_WORK_CHUNK` code units, so
        // the deadline can stop it.
        let mut next_charge = self.position + NATIVE_WORK_CHUNK;

        // Strings without escapes make up most of the text. They need no copy.
        loop {
            if self.position == next_charge {
                self.charge_text()?;
                next_charge += NATIVE_WORK_CHUNK;
            }
            match self.peek() {
                Some(0x22) => {
                    let string = T::string(&self.text[start..self.position]);
                    self.position += 1;
                    return Ok(string);
                }
                Some(0x5C) => break,
                Some(0x00..=0x1F) | None => return Err(Failure::Syntax),
                Some(_) => self.position += 1,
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
                    return Ok(JsString::from(self.buffer.as_slice()));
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
        match self.peek() {
            Some(0x30) => self.position += 1,
            Some(0x31..=0x39) => {
                while let Some(0x30..=0x39) = self.peek() {
                    self.position += 1;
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
            let mut magnitude = 0_u64;
            for unit in &self.text[digits_start..self.position] {
                magnitude = magnitude * 10 + u64::from(unit.get() - 0x30);
            }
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

        self.number.clear();
        for unit in &self.text[start..self.position] {
            // The characters of a number are ASCII.
            self.number.push(unit.get() as u8 as char);
        }
        let value: f64 = self.number.parse().map_err(|_| Failure::Syntax)?;
        Ok(JsValue::new(value))
    }

    /// Reads one or more digits.
    fn read_digits(&mut self) -> Result<(), Failure> {
        let start = self.position;
        while let Some(0x30..=0x39) = self.peek() {
            self.position += 1;
        }
        if self.position == start {
            Err(Failure::Syntax)
        } else {
            Ok(())
        }
    }
}

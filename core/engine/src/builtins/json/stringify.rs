pub(super) mod fast;

use std::rc::Rc;

use rustc_hash::FxHashSet;

use super::{Json, RawJson};
use crate::{
    Context, JsArgs, JsBigInt, JsExpect, JsResult, JsStr, JsString, JsValue,
    builtins::String as StringBuiltin,
    error::JsNativeError,
    js_string,
    object::JsObject,
    property::PropertyNameKind,
    string::{JsStrVariant, Latin1JsStringBuilder, Utf16JsStringBuilder},
    value::{IntegerOrInfinity, JsVariant},
    vm::NATIVE_WORK_CHUNK,
};

impl Json {
    /// Converts a JavaScript value to JSON according to
    /// [JSON.stringify](https://tc39.es/ecma262/#sec-json.stringify).
    pub(crate) fn stringify(
        _: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let mut property_list = None;
        let mut replacer_function = None;
        if let Some(replacer) = args.get_or_undefined(1).as_object() {
            if replacer.is_callable() {
                replacer_function = Some(replacer);
            } else if replacer.is_array_abstract()? {
                let len = replacer.length_of_array_like(context)?;
                let mut properties = indexmap::IndexSet::new();
                for index in 0..len {
                    context.consume_native_loop_iterations(1)?;
                    let value = replacer.get(index, context)?;
                    if let Some(string) = value.as_string() {
                        properties.insert(string);
                    } else if value.is_number()
                        || value
                            .as_object()
                            .is_some_and(|object| object.is::<JsString>() || object.is::<f64>())
                    {
                        properties.insert(value.to_string(context)?);
                    }
                }
                property_list = Some(properties.into_iter().map(JsValue::from).collect());
            }
        }

        let mut space = args.get_or_undefined(2).clone();
        if let Some(object) = space.as_object() {
            if object.is::<f64>() {
                space = space.to_number(context)?.into();
            } else if object.is::<JsString>() {
                space = space.to_string(context)?.into();
            }
        }
        let gap = if space.is_number() {
            let len = match space
                .to_integer_or_infinity(context)
                .js_expect("ToIntegerOrInfinity cannot fail on a number")?
            {
                IntegerOrInfinity::PositiveInfinity => 10,
                IntegerOrInfinity::NegativeInfinity => 0,
                IntegerOrInfinity::Integer(i) => i.clamp(0, 10) as usize,
            };
            JsString::from(JsStr::latin1(&b"          "[..len]))
        } else if let Some(string) = space.as_string() {
            string.get(..10).unwrap_or(string)
        } else {
            JsString::default()
        };

        if replacer_function.is_none()
            && property_list.is_none()
            && gap.is_empty()
            && let Some(output) = fast::stringify(args.get_or_undefined(0), context)?
        {
            return Ok(output.into());
        }

        let wrapper = JsObject::with_object_proto(context.intrinsics());
        let key = js_string!();
        wrapper
            .create_data_property_or_throw(key.clone(), args.get_or_undefined(0).clone(), context)
            .js_expect("CreateDataPropertyOrThrow should never fail here")?;
        let mut state = Serializer {
            output: Output::Latin1(Latin1JsStringBuilder::new()),
            replacer_function,
            stack: FxHashSet::default(),
            depth: 0,
            gap,
            property_list,
        };
        let Some(value) = state.prepare_property(&wrapper, Key::Named(&key), context)? else {
            return Ok(JsValue::undefined());
        };
        state.write_value(value, context)?;
        Ok(state.output.finish().into())
    }
}

#[derive(Clone, Copy)]
enum Key<'a> {
    Named(&'a JsString),
    Index(u64),
}

impl Key<'_> {
    fn get(self, holder: &JsObject, context: &mut Context) -> JsResult<JsValue> {
        match self {
            Self::Named(name) => holder.get(name.clone(), context),
            Self::Index(index) => holder.get(index, context),
        }
    }

    fn name(self) -> JsString {
        match self {
            Self::Named(name) => name.clone(),
            Self::Index(index) => index.into(),
        }
    }
}

enum Serializable {
    Null,
    Boolean(bool),
    String(JsString),
    Integer(i32),
    Float(f64),
    Raw(JsString),
    Array(JsObject),
    Object(JsObject),
}

struct Serializer {
    output: Output,
    replacer_function: Option<JsObject>,
    stack: FxHashSet<JsObject>,
    depth: usize,
    gap: JsString,
    property_list: Option<Rc<[JsValue]>>,
}

impl Serializer {
    /// Runs the observable steps of `SerializeJSONProperty` before deciding whether
    /// to emit the value. Array indices only need text when a callback receives one.
    fn prepare_property(
        &self,
        holder: &JsObject,
        key: Key<'_>,
        context: &mut Context,
    ) -> JsResult<Option<Serializable>> {
        let mut value = key.get(holder, context)?;
        let mut name = None;
        if value.is_object() || value.is_bigint() {
            let to_json = value.get_v(js_string!("toJSON"), context)?;
            if let Some(to_json) = to_json.as_callable() {
                let key_name = key.name();
                value = to_json.call(&value, &[key_name.clone().into()], context)?;
                name = Some(key_name);
            }
        }
        if let Some(replacer) = &self.replacer_function {
            let name = name.unwrap_or_else(|| key.name());
            value = replacer.call(&holder.clone().into(), &[name.into(), value], context)?;
        }
        if let Some(object) = value.as_object() {
            if object.is::<f64>() {
                value = value.to_number(context)?.into();
            } else if object.is::<JsString>() {
                value = value.to_string(context)?.into();
            } else if let Some(boolean) = object.downcast_ref::<bool>() {
                value = (*boolean).into();
            } else if let Some(bigint) = object.downcast_ref::<JsBigInt>() {
                value = bigint.clone().into();
            } else if object.is::<RawJson>() {
                return Ok(object
                    .get(js_string!("rawJSON"), context)?
                    .as_string()
                    .map(Serializable::Raw));
            }
        }

        let value = match value.variant() {
            JsVariant::Boolean(value) => Serializable::Boolean(value),
            JsVariant::String(value) => Serializable::String(value),
            JsVariant::Integer32(value) => Serializable::Integer(value),
            JsVariant::Float64(value) if value.is_finite() => Serializable::Float(value),
            JsVariant::Null | JsVariant::Float64(_) => Serializable::Null,
            JsVariant::BigInt(_) => {
                return Err(JsNativeError::typ()
                    .with_message("cannot serialize bigint to JSON")
                    .into());
            }
            JsVariant::Object(object) if !object.is_callable() => {
                if object.is_array_abstract()? {
                    Serializable::Array(object)
                } else {
                    Serializable::Object(object)
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(value))
    }

    fn write_value(&mut self, value: Serializable, context: &mut Context) -> JsResult<()> {
        match value {
            Serializable::Null => self.output.latin1(b"null", context),
            Serializable::Boolean(true) => self.output.latin1(b"true", context),
            Serializable::Boolean(false) => self.output.latin1(b"false", context),
            Serializable::String(value) => self.output.quote(value.as_str(), context),
            Serializable::Integer(value) => self
                .output
                .latin1(itoa::Buffer::new().format(value).as_bytes(), context),
            Serializable::Float(value) => self
                .output
                .latin1(ryu_js::Buffer::new().format(value).as_bytes(), context),
            Serializable::Raw(value) => self.output.append(value.as_str(), context),
            Serializable::Array(value) => {
                self.write_container(&value, b"]", Self::write_array, context)
            }
            Serializable::Object(value) => {
                self.write_container(&value, b"}", Self::write_object, context)
            }
        }
    }

    fn write_container(
        &mut self,
        value: &JsObject,
        closing: &[u8],
        write_entries: impl FnOnce(&mut Self, &JsObject, &mut Context) -> JsResult<bool>,
        context: &mut Context,
    ) -> JsResult<()> {
        context.nested_data(|context| {
            if !self.stack.insert(value.clone()) {
                return Err(JsNativeError::typ()
                    .with_message("cyclic object value")
                    .into());
            }
            self.depth += 1;
            let result = write_entries(self, value, context);
            self.depth -= 1;
            let removed = self.stack.remove(value);
            debug_assert!(removed);
            if result? && !self.gap.is_empty() {
                self.write_indent(context)?;
            }
            self.output.latin1(closing, context)
        })
    }

    fn write_array(&mut self, array: &JsObject, context: &mut Context) -> JsResult<bool> {
        let len = array.length_of_array_like(context)?;
        self.output.latin1(b"[", context)?;
        for index in 0..len {
            context.consume_native_loop_iterations(1)?;
            let value = self
                .prepare_property(array, Key::Index(index), context)?
                .unwrap_or(Serializable::Null);
            self.write_entry_prefix(index != 0, context)?;
            self.write_value(value, context)?;
        }
        Ok(len != 0)
    }

    fn write_object(&mut self, object: &JsObject, context: &mut Context) -> JsResult<bool> {
        let property_list = self.property_list.clone();
        let enumerable;
        let keys = if let Some(property_list) = &property_list {
            &**property_list
        } else {
            enumerable = object.enumerable_own_property_names(PropertyNameKind::Key, context)?;
            &enumerable
        };

        self.output.latin1(b"{", context)?;
        let mut has_member = false;
        for key in keys {
            context.consume_native_loop_iterations(1)?;
            let key = key
                .as_string_borrowed()
                .expect("the property list contains strings");
            let Some(value) = self.prepare_property(object, Key::Named(&key), context)? else {
                continue;
            };
            self.write_entry_prefix(has_member, context)?;
            self.output.quote(key.as_str(), context)?;
            let colon = if self.gap.is_empty() {
                b":".as_slice()
            } else {
                b": "
            };
            self.output.latin1(colon, context)?;
            self.write_value(value, context)?;
            has_member = true;
        }
        Ok(has_member)
    }

    fn write_entry_prefix(&mut self, has_entry: bool, context: &mut Context) -> JsResult<()> {
        if has_entry {
            self.output.latin1(b",", context)?;
        }
        if !self.gap.is_empty() {
            self.write_indent(context)?;
        }
        Ok(())
    }

    fn write_indent(&mut self, context: &mut Context) -> JsResult<()> {
        self.output.latin1(b"\n", context)?;
        self.output.indent(self.gap.as_str(), self.depth, context)
    }
}

/// Accumulates the entire result in one buffer. A wide span can widen the
/// buffer once, and the string is built only after all values are written.
enum Output {
    Latin1(Latin1JsStringBuilder),
    Utf16(Utf16JsStringBuilder),
}

impl Output {
    fn latin1(&mut self, bytes: &[u8], context: &mut Context) -> JsResult<()> {
        self.append(JsStr::latin1(bytes), context)
    }

    fn len(&self) -> usize {
        match self {
            Self::Latin1(builder) => builder.len(),
            Self::Utf16(builder) => builder.len(),
        }
    }

    fn checked_length(&self, additional: usize) -> JsResult<usize> {
        self.len()
            .checked_add(additional)
            .filter(|&len| len <= StringBuiltin::MAX_STRING_LENGTH)
            .ok_or_else(|| {
                JsNativeError::range()
                    .with_message("Invalid string length")
                    .into()
            })
    }

    fn append(&mut self, piece: JsStr<'_>, context: &mut Context) -> JsResult<()> {
        if piece.is_empty() {
            return Ok(());
        }
        let total = self.checked_length(piece.len())?;
        context.charge_native_work(piece.len() as u64)?;
        match (self, piece.variant()) {
            (Self::Latin1(builder), JsStrVariant::Latin1(bytes)) => {
                copy_chunks(bytes, context, |part| builder.extend_from_slice(part))?;
            }
            (Self::Utf16(builder), JsStrVariant::Latin1(bytes)) => {
                copy_chunks(bytes, context, |part| {
                    builder.extend(part.iter().copied().map(u16::from));
                })?;
            }
            (Self::Utf16(builder), JsStrVariant::Utf16(units)) => {
                copy_chunks(units, context, |part| builder.extend_from_slice(part))?;
            }
            (output @ Self::Latin1(_), JsStrVariant::Utf16(units)) => {
                let builder = output.widen(total, context)?;
                copy_chunks(units, context, |part| builder.extend_from_slice(part))?;
            }
        }
        Ok(())
    }

    fn widen(
        &mut self,
        total: usize,
        context: &mut Context,
    ) -> JsResult<&mut Utf16JsStringBuilder> {
        if let Self::Latin1(previous) = self {
            context.charge_native_work(previous.len() as u64)?;
            let mut builder = Utf16JsStringBuilder::with_capacity(total);
            copy_chunks(previous.as_slice(), context, |part| {
                builder.extend(part.iter().copied().map(u16::from));
            })?;
            *self = Self::Utf16(builder);
        }
        let Self::Utf16(builder) = self else {
            unreachable!()
        };
        Ok(builder)
    }

    /// Repeats the indentation unit in place. The gap is at most ten code
    /// units, and the container depth is bounded by the native nesting limit.
    fn indent(&mut self, gap: JsStr<'_>, depth: usize, context: &mut Context) -> JsResult<()> {
        if depth == 0 || gap.is_empty() {
            return Ok(());
        }
        let start = self.len();
        let units = gap.len().saturating_mul(depth);
        let end = self.checked_length(units)?;
        context.charge_native_work((units - gap.len()) as u64)?;
        self.append(gap, context)?;
        while self.len() < end {
            let count = (self.len() - start).min(end - self.len());
            let range = start..start + count;
            match self {
                Self::Latin1(builder) => builder.extend_from_within(range),
                Self::Utf16(builder) => builder.extend_from_within(range),
            }
        }
        Ok(())
    }

    fn finish(self) -> JsString {
        match self {
            // SAFETY: The narrow builder only accepts Latin-1 code units.
            Self::Latin1(builder) => unsafe { builder.build_as_latin1() },
            Self::Utf16(builder) => builder.build(),
        }
    }

    /// Quotes complete runs of code units and escapes the exceptional units.
    fn quote(&mut self, string: JsStr<'_>, context: &mut Context) -> JsResult<()> {
        // An escaped code unit can expand to six, and a block with escapes
        // is visited twice. Keep that work bounded between checkpoints.
        const QUOTE_CHUNK: usize = NATIVE_WORK_CHUNK / 8;
        self.latin1(b"\"", context)?;
        match string.variant() {
            JsStrVariant::Latin1(bytes) => {
                for block in bytes.chunks(QUOTE_CHUNK) {
                    let escapes = block.iter().copied().enumerate().filter_map(|(i, byte)| {
                        let code = LATIN1_ESCAPES[usize::from(byte)];
                        (code != 0).then_some((i, u16::from(byte), code))
                    });
                    self.quote_block(JsStr::latin1(block), escapes, context)?;
                }
            }
            JsStrVariant::Utf16(units) => {
                let mut i = 0;
                while i < units.len() {
                    let mut end = (i + QUOTE_CHUNK).min(units.len());
                    if end < units.len()
                        && is_high_surrogate(units[end - 1])
                        && is_low_surrogate(units[end])
                    {
                        end += 1;
                    }
                    let block = &units[i..end];
                    self.quote_block(JsStr::utf16(block), utf16_escapes(block), context)?;
                    i = end;
                }
            }
        }
        self.latin1(b"\"", context)
    }

    fn quote_block(
        &mut self,
        block: JsStr<'_>,
        escapes: impl Iterator<Item = (usize, u16, u8)> + Clone,
        context: &mut Context,
    ) -> JsResult<()> {
        let mut length = block.len();
        context.charge_native_work(length as u64)?;
        let inspect_width = matches!(self, Self::Latin1(_)) && !block.is_latin1();
        let mut wide = false;
        let mut start = 0;
        for (i, _, code) in escapes.clone() {
            length += if code == b'u' { 5 } else { 1 };
            if inspect_width && !wide {
                wide = block.get_expect(start..i).iter().any(|unit| unit > 0xFF);
            }
            start = i + 1;
        }
        if start == 0 {
            return self.append(block, context);
        }
        if inspect_width && !wide {
            wide = block.get_expect(start..).iter().any(|unit| unit > 0xFF);
        }

        let total = self.checked_length(length)?;
        let scan = if inspect_width {
            2 * block.len()
        } else {
            block.len()
        };
        context.charge_native_work((scan + length) as u64)?;
        if wide {
            self.widen(total, context)?;
        }
        match self {
            Self::Latin1(builder) => {
                builder.reserve(length);
                write_escapes(block, escapes, |piece| match piece.variant() {
                    JsStrVariant::Latin1(bytes) => builder.extend_from_slice(bytes),
                    // Width inspection confirmed that every unescaped unit fits.
                    JsStrVariant::Utf16(units) => builder.extend(units.iter().map(|&u| u as u8)),
                });
            }
            Self::Utf16(builder) => {
                builder.reserve(length);
                write_escapes(block, escapes, |piece| match piece.variant() {
                    JsStrVariant::Latin1(bytes) => {
                        builder.extend(bytes.iter().copied().map(u16::from));
                    }
                    JsStrVariant::Utf16(units) => builder.extend_from_slice(units),
                });
            }
        }
        Ok(())
    }
}

const LATIN1_ESCAPES: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 0x20 {
        table[i] = b'u';
        i += 1;
    }
    table[0x08] = b'b';
    table[0x09] = b't';
    table[0x0A] = b'n';
    table[0x0C] = b'f';
    table[0x0D] = b'r';
    table[0x22] = b'"';
    table[0x5C] = b'\\';
    table
};

fn utf16_escapes(units: &[u16]) -> impl Iterator<Item = (usize, u16, u8)> + Clone {
    let mut i = 0;
    std::iter::from_fn(move || {
        while let Some(&unit) = units.get(i) {
            let at = i;
            i += 1;
            if is_high_surrogate(unit) && units.get(i).is_some_and(|&next| is_low_surrogate(next)) {
                i += 1;
                continue;
            }
            let code = if unit <= 0xFF {
                LATIN1_ESCAPES[usize::from(unit)]
            } else if is_high_surrogate(unit) || is_low_surrogate(unit) {
                b'u'
            } else {
                0
            };
            if code != 0 {
                return Some((at, unit, code));
            }
        }
        None
    })
}

/// Writes spans after charging and reserving the output for the entire block.
fn write_escapes(
    block: JsStr<'_>,
    escapes: impl Iterator<Item = (usize, u16, u8)>,
    mut append: impl FnMut(JsStr<'_>),
) {
    let mut start = 0;
    for (i, unit, code) in escapes {
        if start != i {
            append(block.get_expect(start..i));
        }
        if code == b'u' {
            let digit = |offset: u32| b"0123456789abcdef"[usize::from((unit >> offset) & 0xF)];
            append(JsStr::latin1(&[
                b'\\',
                b'u',
                digit(12),
                digit(8),
                digit(4),
                digit(0),
            ]));
        } else {
            append(JsStr::latin1(&[b'\\', code]));
        }
        start = i + 1;
    }
    if start != block.len() {
        append(block.get_expect(start..));
    }
}

fn is_high_surrogate(unit: u16) -> bool {
    (0xD800..=0xDBFF).contains(&unit)
}

fn is_low_surrogate(unit: u16) -> bool {
    (0xDC00..=0xDFFF).contains(&unit)
}

/// Copies a span that has already been charged, polling during large copies.
fn copy_chunks<T>(data: &[T], context: &mut Context, mut copy: impl FnMut(&[T])) -> JsResult<()> {
    if data.len() <= NATIVE_WORK_CHUNK || !context.requires_execution_checkpoints() {
        copy(data);
    } else {
        for chunk in data.chunks(NATIVE_WORK_CHUNK) {
            context.check_deadline_and_interrupt()?;
            copy(chunk);
        }
    }
    Ok(())
}

//! Speculative serialization. Nothing here invokes JavaScript, so a failed
//! guard can discard the buffer and restart at the root exactly once.
use super::{LATIN1_ESCAPES, StringBuiltin, write_escapes};
use crate::{
    Context, JsResult, JsStr, JsString, JsValue,
    builtins::OrdinaryObject,
    js_string,
    object::{IndexedPropertiesRef, JsObject, shape::slot::SlotAttributes},
    property::PropertyKey,
    string::Latin1JsStringBuilder,
    vm::{MAX_NESTED_DATA_DEPTH, NATIVE_WORK_CHUNK},
};

const FAST_DEPTH: usize = 16;

pub(super) fn stringify(value: &JsValue, context: &mut Context) -> JsResult<Option<JsString>> {
    // A restart must not debit a finite instruction or iteration budget twice.
    if context.instruction_budget_remaining().is_some()
        || context.runtime_limits().loop_iteration_limit() != u64::MAX
        // A later toJSON may replace this subtree before the general
        // serializer visits it. Never raise a speculative depth error.
        || context.vm.nested_data_depth > MAX_NESTED_DATA_DEPTH - FAST_DEPTH
    {
        return Ok(None);
    }
    let constructors = context.intrinsics().constructors();
    let object = constructors.object().prototype_ref();
    let array = constructors.array().prototype_ref();
    let to_json = PropertyKey::from(js_string!("toJSON"));
    let (Ok(object_ref), Ok(array_ref)) = (object.try_borrow(), array.try_borrow()) else {
        return Ok(None);
    };
    if object_ref.prototype().is_some()
        || !array_ref.shape().has_prototype(object)
        || object_ref.shape().lookup(&to_json).is_some()
        || array_ref.shape().lookup(&to_json).is_some()
    {
        return Ok(None);
    }
    drop((object_ref, array_ref));
    let mut writer = Writer {
        output: Latin1JsStringBuilder::new(),
        ancestors: arrayvec::ArrayVec::new(),
        to_json,
        charged: 0,
        keys: Default::default(),
    };
    if !writer.value(value, context)? || writer.output.len() > StringBuiltin::MAX_STRING_LENGTH {
        return Ok(None);
    }
    writer.charge(context)?;
    // SAFETY: The writer only accepts Latin-1 strings and ASCII tokens.
    Ok(Some(unsafe { writer.output.build_as_latin1() }))
}

struct Writer {
    output: Latin1JsStringBuilder,
    ancestors: arrayvec::ArrayVec<usize, FAST_DEPTH>,
    to_json: PropertyKey,
    charged: usize,
    // Offsets in our own output remain valid across buffer growth. Only a
    // shared shape proves the same ordered data slots on another object.
    // Keep one reusable layout per nesting level. Nested records can reuse
    // their own keys without displacing a parent's layout. Only allocate a
    // field table when that depth first encounters a cacheable record.
    keys: [Option<Box<KeyLayout>>; FAST_DEPTH],
}

#[derive(Default)]
struct KeyLayout {
    shape: usize,
    fields: arrayvec::ArrayVec<(std::ops::Range<usize>, u32), 16>,
}

impl Writer {
    fn charge(&mut self, context: &mut Context) -> JsResult<()> {
        let pending = self.output.len() - self.charged;
        // Account for scanning as well as writing. The only active checkpoints
        // here are the deadline and interrupt flag.
        context.charge_native_work(2 * pending as u64)?;
        self.charged += pending;
        Ok(())
    }

    #[inline]
    fn checkpoint(&mut self, context: &mut Context) -> JsResult<bool> {
        if self.output.len() - self.charged >= NATIVE_WORK_CHUNK / 8 {
            self.charge(context)?;
        }
        Ok(self.output.len() <= StringBuiltin::MAX_STRING_LENGTH)
    }

    fn quote(&mut self, string: &JsString, context: &mut Context) -> JsResult<bool> {
        let string = string.as_str();
        let Some(bytes) = string.as_latin1() else {
            return Ok(false);
        };
        self.output.push(b'"');
        for block in bytes.chunks(NATIVE_WORK_CHUNK / 16) {
            let first = super::super::plain_prefix(block);
            self.output.extend_from_slice(&block[..first]);
            if first != block.len() {
                let tail = &block[first..];
                let escapes = tail.iter().copied().enumerate().filter_map(|(i, byte)| {
                    let code = LATIN1_ESCAPES[usize::from(byte)];
                    (code != 0).then_some((i, u16::from(byte), code))
                });
                write_escapes(JsStr::latin1(tail), escapes, |piece| {
                    self.output
                        .extend_from_slice(piece.as_latin1().expect("Latin-1 escape"));
                });
            }
            if !self.checkpoint(context)? {
                return Ok(false);
            }
        }
        self.output.push(b'"');
        Ok(true)
    }

    #[inline]
    fn integer(&mut self, n: i32) {
        self.output
            .extend_from_slice(itoa::Buffer::new().format(n).as_bytes());
    }

    #[inline]
    fn number(&mut self, n: f64) {
        if n.is_finite() {
            self.output
                .extend_from_slice(ryu_js::Buffer::new().format(n).as_bytes());
        } else {
            self.output.extend_from_slice(b"null");
        }
    }

    fn value(&mut self, value: &JsValue, context: &mut Context) -> JsResult<bool> {
        if let Some(n) = value.as_i32() {
            self.integer(n);
        } else if let Some(n) = value.as_number() {
            self.number(n);
        } else if let Some(s) = value.as_string_borrowed() {
            return self.quote(&s, context);
        } else if let Some(b) = value.as_boolean() {
            self.output
                .extend_from_slice(if b { b"true" } else { b"false" });
        } else if value.is_null() {
            self.output.extend_from_slice(b"null");
        } else if let Some(object) = value.as_object_borrowed() {
            let addr = object.addr();
            if self.ancestors.contains(&addr) || self.ancestors.try_push(addr).is_err() {
                return Ok(false);
            }
            let result = context.nested_data(|context| self.container(&object, context));
            self.ancestors.pop();
            return result;
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    fn container(&mut self, object: &JsObject, context: &mut Context) -> JsResult<bool> {
        let Ok(borrowed) = object.try_borrow() else {
            return Ok(false);
        };
        let properties = borrowed.properties();
        let indexed = properties.indexed_properties();
        if object.is_array()
            && context
                .intrinsics()
                .templates()
                .array()
                .has_shape(borrowed.shape())
        {
            let Some(len) = indexed.dense_len() else {
                return Ok(false);
            };
            if properties.storage[0].as_number() != Some(len as f64) {
                return Ok(false);
            }
            self.output.push(b'[');
            match indexed.as_ref() {
                IndexedPropertiesRef::DenseI32(values) => {
                    for (i, &n) in values.as_slice().iter().enumerate() {
                        if !self.separator(i, context)? {
                            return Ok(false);
                        }
                        self.integer(n);
                    }
                }
                IndexedPropertiesRef::DenseF64(values) => {
                    for (i, &n) in values.iter().enumerate() {
                        if !self.separator(i, context)? {
                            return Ok(false);
                        }
                        self.number(n);
                    }
                }
                IndexedPropertiesRef::DenseElement(values) => {
                    for (i, value) in values.iter().enumerate() {
                        if !self.separator(i, context)? || !self.value(value, context)? {
                            return Ok(false);
                        }
                    }
                }
                _ => return Ok(false),
            }
            self.output.push(b']');
            return Ok(true);
        }
        if !object.has_ordinary_internal_methods()
            || !object.is::<OrdinaryObject>()
            || !indexed.is_known_empty()
        {
            return Ok(false);
        }
        // A shared shape also fixes the prototype and the absence of an
        // own toJSON. No user code can change either during this traversal.
        let shape = borrowed.shape();
        // value() has already pushed this object onto the bounded stack.
        let depth = self.ancestors.len() - 1;
        let cached = shape.is_shared()
            && self.keys[depth]
                .as_ref()
                .is_some_and(|layout| layout.shape == shape.to_addr_usize());
        if !cached
            && (!shape.has_prototype(context.intrinsics().constructors().object().prototype_ref())
                || shape.lookup(&self.to_json).is_some())
        {
            return Ok(false);
        }
        self.output.push(b'{');
        if cached {
            // Only move the pointer while recursively writing the values.
            let layout = self.keys[depth].take().expect("matched layout");
            for (i, (prefix, slot)) in layout.fields.iter().enumerate() {
                if !self.separator(i, context)? {
                    return Ok(false);
                }
                self.output.extend_from_within(prefix.clone());
                if !self.value(&properties.storage[*slot as usize], context)? {
                    return Ok(false);
                }
            }
            self.keys[depth] = Some(layout);
            self.output.push(b'}');
            return Ok(true);
        }
        shape.with_named_slots(|slots| {
            // The root has no siblings that could reuse its keys.
            let mut layout = (depth != 0
                && shape.is_shared()
                && (1..=16).contains(&slots.iter().len()))
            .then(|| {
                let mut layout = self.keys[depth].take().unwrap_or_default();
                layout.shape = shape.to_addr_usize();
                layout.fields.clear();
                layout
            });
            for (i, (key, slot)) in slots.iter().enumerate() {
                let PropertyKey::String(key) = key else {
                    return Ok(false);
                };
                if slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::ENUMERABLE)
                    || !self.separator(i, context)?
                {
                    return Ok(false);
                }
                let start = self.output.len();
                if !self.quote(key, context)? {
                    return Ok(false);
                }
                self.output.push(b':');
                if self.output.len() - start > NATIVE_WORK_CHUNK / 16 {
                    layout = None;
                } else if let Some(layout) = &mut layout {
                    layout.fields.push((start..self.output.len(), slot.index));
                }
                if !self.value(&properties.storage[slot.index as usize], context)? {
                    return Ok(false);
                }
            }
            if layout.is_some() {
                self.keys[depth] = layout;
            }
            self.output.push(b'}');
            Ok(true)
        })
    }

    #[inline]
    fn separator(&mut self, index: usize, context: &mut Context) -> JsResult<bool> {
        if index != 0 {
            self.output.push(b',');
        }
        self.checkpoint(context)
    }
}

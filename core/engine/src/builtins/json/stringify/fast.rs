//! Speculative serialization. Nothing here invokes JavaScript, so a failed
//! guard can discard the buffer and restart at the root exactly once.
use std::cell::RefCell;

use super::{LATIN1_ESCAPES, StringBuiltin, write_escapes};
use crate::{
    Context, JsResult, JsStr, JsString, JsValue,
    builtins::OrdinaryObject,
    js_string,
    object::{IndexedPropertiesRef, JsObject, shape::slot::SlotAttributes},
    property::PropertyKey,
    vm::{MAX_NESTED_DATA_DEPTH, NATIVE_WORK_CHUNK},
};

const FAST_DEPTH: usize = 16;
const SHORT_STRING_LIMIT: usize = 256;
const MAX_PRESIZE_BYTES: usize = 256 * 1024;
const MAX_RETAINED_SCRATCH_BYTES: usize = 256 * 1024;
const ARRAY_CHECKPOINT_STRIDE: usize = 256;

thread_local! {
    static OUTPUT_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct ScratchBuffer<'a> {
    owned: Vec<u8>,
    tls: Option<std::cell::RefMut<'a, Vec<u8>>>,
}

impl ScratchBuffer<'_> {
    #[inline]
    fn as_mut(&mut self) -> &mut Vec<u8> {
        self.tls.as_deref_mut().unwrap_or(&mut self.owned)
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.tls
            .as_deref()
            .map_or(self.owned.as_slice(), Vec::as_slice)
    }
}

impl Drop for ScratchBuffer<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.tls.as_deref_mut() {
            if buf.capacity() > MAX_RETAINED_SCRATCH_BYTES {
                *buf = Vec::new();
            } else {
                buf.clear();
            }
        }
    }
}

pub(in crate::builtins::json) fn stringify(
    value: &JsValue,
    context: &mut Context,
) -> JsResult<Option<JsString>> {
    // A restart must not debit a finite instruction budget twice, and exact
    // instruction budgets rely on per-step accounting in the general serializer.
    if context.instruction_budget_remaining().is_some()
        // A later toJSON may replace this subtree before the general
        // serializer visits it. Never raise a speculative depth error.
        || context.vm.nested_data_depth > MAX_NESTED_DATA_DEPTH - FAST_DEPTH
        // Fast traversal uses unguarded object reads after verifying no borrows are live.
        || boa_gc::jit::has_active_borrows()
    {
        return Ok(None);
    }
    let constructors = context.intrinsics().constructors();
    let object_proto = constructors.object().prototype_ref();
    let array_proto = constructors.array().prototype_ref();
    let to_json = PropertyKey::from(js_string!("toJSON"));
    let (object_proto_ok, array_proto_ok) = {
        let Some(object_ref) = borrow_object(object_proto) else {
            return Ok(None);
        };
        let Some(array_ref) = borrow_object(array_proto) else {
            return Ok(None);
        };
        (
            object_ref.prototype().is_none() && object_ref.shape().lookup(&to_json).is_none(),
            array_ref.shape().has_prototype(object_proto)
                && array_ref.shape().lookup(&to_json).is_none(),
        )
    };
    if !object_proto_ok || !array_proto_ok {
        return Ok(None);
    }

    let array_shape_addr = context
        .intrinsics()
        .templates()
        .array()
        .shape()
        .to_addr_usize();
    let loop_limit = context.runtime_limits().loop_iteration_limit();
    let loop_budget = if loop_limit == u64::MAX {
        u64::MAX
    } else {
        loop_limit.saturating_sub(context.vm.frame().loop_iteration_count)
    };
    let requires_checkpoints = context.requires_execution_checkpoints();
    let estimated_cap = estimate_capacity(value, array_shape_addr);

    OUTPUT_SCRATCH.with(|cell| {
        let mut scratch = match cell.try_borrow_mut() {
            Ok(mut tls) => {
                tls.clear();
                if tls.capacity() < estimated_cap {
                    tls.reserve(estimated_cap);
                }
                ScratchBuffer {
                    owned: Vec::new(),
                    tls: Some(tls),
                }
            }
            Err(_) => ScratchBuffer {
                owned: Vec::with_capacity(estimated_cap),
                tls: None,
            },
        };

        let mut keys: [Option<Box<KeyLayout>>; FAST_DEPTH] = Default::default();
        let next_checkpoint = if requires_checkpoints {
            NATIVE_WORK_CHUNK / 8
        } else {
            StringBuiltin::MAX_STRING_LENGTH + 1
        };
        let mut writer = Writer {
            output: scratch.as_mut(),
            ancestors: arrayvec::ArrayVec::new(),
            to_json,
            array_shape_addr,
            requires_checkpoints,
            charged: 0,
            next_checkpoint,
            loop_remaining: loop_budget,
        };
        if !writer.value(value, &mut keys, context)?
            || writer.output.len() > StringBuiltin::MAX_STRING_LENGTH
        {
            return Ok(None);
        }
        writer.charge(context)?;
        let consumed_iters = loop_budget - writer.loop_remaining;
        if consumed_iters != 0 {
            context.consume_loop_iterations(consumed_iters)?;
        }
        Ok(Some(JsString::from(JsStr::latin1(scratch.as_slice()))))
    })
}

#[cfg(not(feature = "trace"))]
#[inline]
fn borrow_object(object: &JsObject) -> Option<&crate::object::ErasedObject> {
    // SAFETY: `fast::stringify` checks `!boa_gc::jit::has_active_borrows()` at entry,
    // never invokes JavaScript, never allocates GC objects, and never mutably borrows
    // any `JsObject`. All visited objects stay rooted through the root `value` argument.
    unsafe { object.try_borrow_unguarded() }
}

#[cfg(feature = "trace")]
#[inline]
fn borrow_object(object: &JsObject) -> Option<boa_gc::GcRef<'_, crate::object::ErasedObject>> {
    object.try_borrow().ok()
}

fn estimate_capacity(value: &JsValue, array_shape_addr: usize) -> usize {
    let Some(object) = value.as_object_borrowed() else {
        return 64;
    };
    let Some(borrowed) = borrow_object(&object) else {
        return 64;
    };
    let properties = borrowed.properties();
    if object.is_array()
        && borrowed.shape().is_shared()
        && borrowed.shape().to_addr_usize() == array_shape_addr
        && let Some(len) = properties.indexed_properties().dense_len()
    {
        return len.saturating_mul(64).clamp(64, MAX_PRESIZE_BYTES);
    }
    let prop_len = properties.storage.len();
    // Common envelope shape `{ items: [...] }`: peek one level for a tighter estimate.
    if prop_len == 1
        && let Some(first) = properties.storage[0].as_object_borrowed()
        && first.is_array()
        && let Some(inner) = borrow_object(&first)
        && let Some(len) = inner.properties().indexed_properties().dense_len()
    {
        return len.saturating_mul(128).clamp(64, MAX_PRESIZE_BYTES);
    }
    prop_len.saturating_mul(32).clamp(64, MAX_PRESIZE_BYTES)
}

struct Writer<'a> {
    output: &'a mut Vec<u8>,
    ancestors: arrayvec::ArrayVec<usize, FAST_DEPTH>,
    to_json: PropertyKey,
    array_shape_addr: usize,
    requires_checkpoints: bool,
    charged: usize,
    next_checkpoint: usize,
    loop_remaining: u64,
}

#[derive(Clone, Copy)]
struct FieldPrefix {
    start: u32,
    end: u32,
    slot: u32,
}

#[derive(Default)]
struct KeyLayout {
    shape: usize,
    // Offsets in our own output remain valid across buffer growth. Entry 0
    // includes the opening `{` (`{"key":`), and entries >= 1 include the
    // leading comma (`,"key":`).
    fields: arrayvec::ArrayVec<FieldPrefix, 16>,
}

impl Writer<'_> {
    #[inline]
    fn consume_iters(&mut self, count: u64) -> bool {
        let Some(next) = self.loop_remaining.checked_sub(count) else {
            return false;
        };
        self.loop_remaining = next;
        true
    }

    fn charge(&mut self, context: &mut Context) -> JsResult<()> {
        if !self.requires_checkpoints {
            return Ok(());
        }
        let pending = self.output.len() - self.charged;
        // Account for scanning as well as writing. The only active checkpoints
        // here are the deadline and interrupt flag.
        context.charge_native_work(2 * pending as u64)?;
        self.charged += pending;
        Ok(())
    }

    #[inline]
    fn checkpoint(&mut self, context: &mut Context) -> JsResult<bool> {
        if self.output.len() >= self.next_checkpoint {
            return self.checkpoint_slow(context);
        }
        Ok(true)
    }

    #[cold]
    fn checkpoint_slow(&mut self, context: &mut Context) -> JsResult<bool> {
        self.charge(context)?;
        if self.output.len() > StringBuiltin::MAX_STRING_LENGTH {
            return Ok(false);
        }
        self.next_checkpoint = if self.requires_checkpoints {
            self.charged
                .saturating_add(NATIVE_WORK_CHUNK / 8)
                .min(StringBuiltin::MAX_STRING_LENGTH + 1)
        } else {
            StringBuiltin::MAX_STRING_LENGTH + 1
        };
        Ok(true)
    }

    #[inline]
    fn quote(&mut self, string: &JsString, context: &mut Context) -> JsResult<bool> {
        let string = string.as_str();
        let Some(bytes) = string.as_latin1() else {
            return Ok(false);
        };
        if bytes.len() <= SHORT_STRING_LIMIT {
            let first = super::super::plain_prefix(bytes);
            if first == bytes.len() {
                let len = bytes.len();
                self.output.reserve(len + 2);
                let out_len = self.output.len();
                // SAFETY: `reserve(len + 2)` guarantees space for `b'"'`, `bytes`, and `b'"'`.
                unsafe {
                    let dst = self.output.as_mut_ptr().add(out_len);
                    *dst = b'"';
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(1), len);
                    *dst.add(len + 1) = b'"';
                    self.output.set_len(out_len + len + 2);
                }
                return Ok(true);
            }
            self.output.push(b'"');
            self.output.extend_from_slice(&bytes[..first]);
            self.write_escaped_tail(&bytes[first..]);
            self.output.push(b'"');
            return Ok(true);
        }
        self.quote_long(bytes, context)
    }

    #[cold]
    fn write_escaped_tail(&mut self, tail: &[u8]) {
        let escapes = tail.iter().copied().enumerate().filter_map(|(i, byte)| {
            let code = LATIN1_ESCAPES[usize::from(byte)];
            (code != 0).then_some((i, u16::from(byte), code))
        });
        write_escapes(JsStr::latin1(tail), escapes, |piece| {
            self.output
                .extend_from_slice(piece.as_latin1().expect("Latin-1 escape"));
        });
    }

    #[cold]
    fn quote_long(&mut self, bytes: &[u8], context: &mut Context) -> JsResult<bool> {
        self.output.push(b'"');
        for block in bytes.chunks(NATIVE_WORK_CHUNK / 16) {
            let first = super::super::plain_prefix(block);
            self.output.extend_from_slice(&block[..first]);
            if first != block.len() {
                self.write_escaped_tail(&block[first..]);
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
        if (0..1000).contains(&n) {
            let n = n as u32;
            self.output.reserve(3);
            let out_len = self.output.len();
            // SAFETY: `reserve(3)` guarantees at least 3 writable bytes.
            unsafe {
                let dst = self.output.as_mut_ptr().add(out_len);
                if n < 10 {
                    *dst = b'0' + n as u8;
                    self.output.set_len(out_len + 1);
                } else if n < 100 {
                    *dst = b'0' + (n / 10) as u8;
                    *dst.add(1) = b'0' + (n % 10) as u8;
                    self.output.set_len(out_len + 2);
                } else {
                    *dst = b'0' + (n / 100) as u8;
                    let rem = n % 100;
                    *dst.add(1) = b'0' + (rem / 10) as u8;
                    *dst.add(2) = b'0' + (rem % 10) as u8;
                    self.output.set_len(out_len + 3);
                }
            }
            return;
        }
        self.output
            .extend_from_slice(itoa::Buffer::new().format(n).as_bytes());
    }

    #[inline]
    fn number(&mut self, n: f64) {
        if n.is_finite() {
            let i = n as i32;
            if n.to_bits() == f64::from(i).to_bits() {
                self.integer(i);
            } else {
                self.output
                    .extend_from_slice(ryu_js::Buffer::new().format(n).as_bytes());
            }
        } else {
            self.output.extend_from_slice(b"null");
        }
    }

    #[inline]
    fn value(
        &mut self,
        value: &JsValue,
        keys: &mut [Option<Box<KeyLayout>>],
        context: &mut Context,
    ) -> JsResult<bool> {
        if let Some(n) = value.as_i32() {
            self.integer(n);
        } else if let Some(s) = value.as_string_borrowed() {
            return self.quote(&s, context);
        } else if let Some(object) = value.as_object_borrowed() {
            let addr = object.addr();
            if self.ancestors.contains(&addr) || self.ancestors.try_push(addr).is_err() {
                return Ok(false);
            }
            let result = self.container(&object, keys, context);
            self.ancestors.pop();
            return result;
        } else if let Some(b) = value.as_boolean() {
            self.output
                .extend_from_slice(if b { b"true" } else { b"false" });
        } else if let Some(n) = value.as_number() {
            self.number(n);
        } else if value.is_null() {
            self.output.extend_from_slice(b"null");
        } else {
            return Ok(false);
        }
        Ok(true)
    }

    fn container(
        &mut self,
        object: &JsObject,
        keys: &mut [Option<Box<KeyLayout>>],
        context: &mut Context,
    ) -> JsResult<bool> {
        let Some((slot_key, child_keys)) = keys.split_first_mut() else {
            return Ok(false);
        };
        if !self.checkpoint(context)? {
            return Ok(false);
        }
        let Some(borrowed) = borrow_object(object) else {
            return Ok(false);
        };
        let properties = borrowed.properties();
        let indexed = properties.indexed_properties();
        let shape = borrowed.shape();
        if object.is_array() && shape.is_shared() && shape.to_addr_usize() == self.array_shape_addr
        {
            let Some(len) = indexed.dense_len() else {
                return Ok(false);
            };
            if properties.storage[0].as_number() != Some(len as f64) {
                return Ok(false);
            }
            if !self.consume_iters(len as u64) {
                return Ok(false);
            }
            self.output.push(b'[');
            match indexed.as_ref() {
                IndexedPropertiesRef::DenseI32(values) => {
                    for (i, &n) in values.as_slice().iter().enumerate() {
                        if i != 0 {
                            self.output.push(b',');
                            if (i & (ARRAY_CHECKPOINT_STRIDE - 1)) == 0
                                && !self.checkpoint(context)?
                            {
                                return Ok(false);
                            }
                        }
                        self.integer(n);
                    }
                }
                IndexedPropertiesRef::DenseF64(values) => {
                    for (i, &n) in values.iter().enumerate() {
                        if i != 0 {
                            self.output.push(b',');
                            if (i & (ARRAY_CHECKPOINT_STRIDE - 1)) == 0
                                && !self.checkpoint(context)?
                            {
                                return Ok(false);
                            }
                        }
                        self.number(n);
                    }
                }
                IndexedPropertiesRef::DenseElement(values) => {
                    for (i, value) in values.iter().enumerate() {
                        if i != 0 {
                            self.output.push(b',');
                            if (i & (ARRAY_CHECKPOINT_STRIDE - 1)) == 0
                                && !self.checkpoint(context)?
                            {
                                return Ok(false);
                            }
                        }
                        if !self.value(value, child_keys, context)? {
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
        let is_shared = shape.is_shared();
        let shape_addr = if is_shared { shape.to_addr_usize() } else { 0 };
        if is_shared
            && let Some(layout) = slot_key.as_deref()
            && layout.shape == shape_addr
        {
            if !self.consume_iters(layout.fields.len() as u64) {
                return Ok(false);
            }
            for &field in &layout.fields {
                let start = field.start as usize;
                let count = (field.end - field.start) as usize;
                debug_assert!(start + count <= self.output.len());
                self.output.reserve(count);
                let out_len = self.output.len();
                // SAFETY: `field` ranges are recorded from earlier bytes of `self.output`,
                // so `start + count <= out_len` (disjoint from `out_len..out_len + count`),
                // and `reserve(count)` guarantees capacity for `count` bytes.
                unsafe {
                    let base = self.output.as_mut_ptr();
                    std::ptr::copy_nonoverlapping(base.add(start), base.add(out_len), count);
                    self.output.set_len(out_len + count);
                }
                if !self.value(
                    &properties.storage[field.slot as usize],
                    child_keys,
                    context,
                )? {
                    return Ok(false);
                }
            }
            self.output.push(b'}');
            return Ok(true);
        }
        if !shape.has_prototype(context.intrinsics().constructors().object().prototype_ref())
            || shape.lookup(&self.to_json).is_some()
        {
            return Ok(false);
        }
        let is_root = child_keys.len() == FAST_DEPTH - 1;
        shape.with_named_slots(|slots| {
            let slot_count = slots.iter().len();
            if !self.consume_iters(slot_count as u64) {
                return Ok(false);
            }
            // The root has no siblings that could reuse its keys.
            let mut layout = (!is_root && is_shared && (1..=16).contains(&slot_count)).then(|| {
                let mut layout = slot_key.take().unwrap_or_default();
                layout.shape = shape_addr;
                layout.fields.clear();
                layout
            });
            if slot_count == 0 {
                self.output.extend_from_slice(b"{}");
                return Ok(true);
            }
            for (i, (key, slot)) in slots.iter().enumerate() {
                if i != 0
                    && (i & (ARRAY_CHECKPOINT_STRIDE - 1)) == 0
                    && !self.checkpoint(context)?
                {
                    return Ok(false);
                }
                let PropertyKey::String(key) = key else {
                    return Ok(false);
                };
                if slot.attributes.is_accessor_descriptor()
                    || !slot.attributes.contains(SlotAttributes::ENUMERABLE)
                {
                    return Ok(false);
                }
                let start = self.output.len();
                self.output.push(if i == 0 { b'{' } else { b',' });
                if !self.quote(key, context)? {
                    return Ok(false);
                }
                self.output.push(b':');
                let end = self.output.len();
                if end - start > NATIVE_WORK_CHUNK / 16 || end > u32::MAX as usize {
                    layout = None;
                } else if let Some(layout) = &mut layout {
                    layout.fields.push(FieldPrefix {
                        start: start as u32,
                        end: end as u32,
                        slot: slot.index,
                    });
                }
                if !self.value(
                    &properties.storage[slot.index as usize],
                    child_keys,
                    context,
                )? {
                    return Ok(false);
                }
            }
            if layout.is_some() {
                *slot_key = layout;
            }
            self.output.push(b'}');
            Ok(true)
        })
    }
}

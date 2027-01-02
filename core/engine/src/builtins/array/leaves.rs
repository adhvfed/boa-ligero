//! Leaf functions of `Array.prototype`. See [`crate::native_function::leaf`].
//!
//! A leaf works on an array that is as plain as a new one. It has the shape of an array literal
//! in this realm, so its prototype is `Array.prototype` and its `length` is writable. Its
//! elements are in dense storage, and no object on its prototype chain has elements. The array
//! also is extensible. With that, no step of the built-in can run user code or throw. The tests
//! compare each leaf with its built-in.

use super::Array;
use crate::{
    Context, JsValue,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
    object::{
        DenseI32Vec, ErasedObject, IndexedProperties, IndexedPropertiesMut, IndexedPropertiesRef,
    },
};

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
#[derive(Clone, Copy)]
pub(super) enum Iteration {
    Map,
    Filter,
    ForEach,
}

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(any(feature = "trace", feature = "jsvalue-enum"))
))]
impl Array {
    /// Map and filter callers have already established pristine species.
    /// Packed own data properties shadow the entire prototype chain. Only a
    /// pure arithmetic callback may run with this borrow held.
    pub(super) fn iterate_integers(
        operation: Iteration,
        object: &crate::JsObject,
        length: u64,
        callback: &crate::JsObject,
        context: &mut Context,
    ) -> Option<JsValue> {
        if length < 256 || !object.is_array() || boa_gc::jit::has_active_borrows() {
            return None;
        }
        let array = object.try_borrow().ok()?;
        let len = plain_dense_length(&array, context)?;
        if len as u64 != length {
            return None;
        }
        let IndexedPropertiesRef::DenseI32(values) =
            array.properties().indexed_properties().as_ref()
        else {
            return None;
        };
        let output = context.with_integer_callback(callback, |call, boolean| {
            if boolean && matches!(operation, Iteration::Map) {
                return None;
            }
            let mut output = if matches!(operation, Iteration::ForEach) {
                DenseI32Vec::new()
            } else {
                DenseI32Vec::with_capacity(len)
            };
            for (index, &value) in values.as_slice().iter().enumerate() {
                let result = call(value, index as i32)?;
                match operation {
                    Iteration::Map => output.push(result),
                    Iteration::Filter if result != 0 => output.push(value),
                    _ => {}
                }
            }
            if matches!(operation, Iteration::Filter) && output.len() * 2 < len {
                output.shrink_to_fit();
            }
            Some(output)
        })?;
        drop(array);
        if matches!(operation, Iteration::ForEach) {
            return Some(JsValue::undefined());
        }
        Some(
            context
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(
                    Array,
                    [JsValue::new(output.len())],
                    IndexedProperties::dense_i32(output),
                )
                .into(),
        )
    }

    /// Pure arithmetic comparator sort on a packed `DenseI32` array.
    ///
    /// Copies the packed `i32` elements out, sorts them with the compiled
    /// integer callback kernel (zero JS frames or boxing), and writes them back
    /// only if every comparison succeeded without overflow or preemption.
    pub(super) fn sort_integers(
        object: &crate::JsObject,
        length: u64,
        callback: &crate::JsObject,
        in_place: bool,
        context: &mut Context,
    ) -> Option<JsValue> {
        if length < 16 || !object.is_array() || boa_gc::jit::has_active_borrows() {
            return None;
        }
        let loop_limit = context.runtime_limits().loop_iteration_limit();
        if loop_limit != u64::MAX
            && length > loop_limit.saturating_sub(context.vm.frame().loop_iteration_count)
        {
            return None;
        }
        let mut sorted: Vec<i32> = {
            let array = object.try_borrow().ok()?;
            let len = plain_dense_length(&array, context)?;
            if len as u64 != length {
                return None;
            }
            let IndexedPropertiesRef::DenseI32(values) =
                array.properties().indexed_properties().as_ref()
            else {
                return None;
            };
            values.as_slice().to_vec()
        };
        let ok = context.with_integer_callback(callback, |call, _boolean| {
            super::stable_sort::stable_sort_by(&mut sorted, |&x, &y| {
                call(x, y).map(|diff| diff.cmp(&0)).ok_or(())
            })
            .ok()
        })?;
        let () = ok;
        if in_place {
            let mut array = object.try_borrow_mut().ok()?;
            let IndexedPropertiesMut::DenseI32(values) =
                array.properties_mut().indexed_properties_mut().as_mut()
            else {
                return None;
            };
            if values.len() != sorted.len() {
                return None;
            }
            values.as_mut_slice().copy_from_slice(&sorted);
            drop(array);
            Some(object.clone().into())
        } else {
            let mut dense = DenseI32Vec::with_capacity(sorted.len());
            for v in sorted {
                dense.push(v);
            }
            Some(
                context
                    .intrinsics()
                    .templates()
                    .array()
                    .create_with_indexed_properties(
                        Array,
                        [JsValue::new(dense.len())],
                        IndexedProperties::dense_i32(dense),
                    )
                    .into(),
            )
        }
    }
}

/// How far a prototype chain goes before a leaf gives up on it.
const MAX_CHAIN: usize = 4;

/// Whether no object in the prototype chain can supply an element or run a setter for one.
fn chain_has_no_elements(array: &ErasedObject) -> bool {
    let mut next = array.shape().prototype();
    for _ in 0..MAX_CHAIN {
        let Some(prototype) = next else {
            return true;
        };
        // A proxy or an exotic object could answer for any index.
        if !prototype.uses_ordinary_property_reads() {
            return false;
        }
        let Ok(borrowed) = prototype.try_borrow() else {
            return false;
        };
        if !borrowed.properties().indexed_properties().is_known_empty() {
            return false;
        }
        next = borrowed.shape().prototype();
    }
    false
}

/// Whether `array` has the shape of a new array in the current realm, and elements that its
/// `length` counts exactly. Returns that length.
#[inline]
fn plain_dense_length(array: &ErasedObject, context: &Context) -> Option<usize> {
    if array.properties().shape.to_addr_usize()
        != context
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize()
    {
        return None;
    }
    let length = usize::try_from(array.properties().storage[0].as_i32()?).ok()?;
    (array.properties().indexed_properties().dense_len()? == length).then_some(length)
}

fn push(this: &JsValue, args: &[JsValue], context: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    if !object.is_array() {
        return None;
    }
    let mut array = object.try_borrow_mut().ok()?;
    let length = plain_dense_length(&array, context)?;
    // The new length must stay a valid `i32`.
    let new_length = i32::try_from(length.checked_add(args.len())?).ok()?;
    if !array.extensible() || !chain_has_no_elements(&array) {
        return None;
    }
    let properties = array.properties_mut();
    for value in args {
        let pushed = properties.push_dense_indexed(value);
        debug_assert!(pushed, "dense storage always accepts a push");
    }
    properties.write_slot(0, JsValue::new(new_length));
    Some(JsValue::new(new_length))
}

fn pop(this: &JsValue, _: &[JsValue], context: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    if !object.is_array() {
        return None;
    }
    let mut array = object.try_borrow_mut().ok()?;
    let length = plain_dense_length(&array, context)?;
    if length == 0 {
        return Some(JsValue::undefined());
    }
    let properties = array.properties_mut();
    let element = properties.pop_dense_indexed()?;
    properties.write_slot(0, JsValue::new(length as i32 - 1));
    Some(element)
}

fn is_array(_: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let Some(object) = args.first().and_then(JsValue::as_object_borrowed) else {
        return Some(false.into());
    };
    if object.is_array() {
        return Some(true.into());
    }
    // A proxy answers for its target, which can fail if the proxy was revoked.
    if object.is::<crate::builtins::Proxy>() {
        return None;
    }
    Some(false.into())
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] = &[
    (Array::push, push),
    (Array::pop, pop),
    (Array::is_array, is_array),
];

impl Array {
    /// Non-reentrant slice/splice for packed integers. The caller must run
    /// in the callee's realm, since the result inherits its Array.prototype.
    /// Check every fallible condition before changing the receiver.
    pub(crate) fn dense_i32_range<const SPLICE: bool, const DISCARD: bool>(
        this: &JsValue,
        args: &[JsValue],
        context: &Context,
    ) -> Option<JsValue> {
        if context.requires_execution_checkpoints()
            || context.runtime_limits().loop_iteration_limit() != u64::MAX
        {
            return None;
        }
        let object = this.as_object_borrowed()?;
        if !object.is_array() {
            return None;
        }
        let array = object.try_borrow().ok()?;
        let len = plain_dense_length(&array, context)?;
        let IndexedPropertiesRef::DenseI32(values) =
            array.properties().indexed_properties().as_ref()
        else {
            return None;
        };
        let clamp = |n: i32| {
            if n < 0 {
                len.saturating_sub(n.unsigned_abs() as usize)
            } else {
                len.min(n as usize)
            }
        };
        let start = args.first().map_or(Some(0), JsValue::as_i32).map(clamp)?;
        let end = if SPLICE {
            match args.get(1) {
                Some(count) => start + (count.as_i32()?.max(0) as usize).min(len - start),
                None if args.is_empty() => 0,
                None => len,
            }
        } else {
            match args.get(1) {
                Some(end) if !end.is_undefined() => clamp(end.as_i32()?).max(start),
                _ => len,
            }
        };
        let items = args.get(2..).unwrap_or_default();
        let count = end - start;
        let new_len = i32::try_from((len - count).checked_add(items.len())?).ok()?;
        if SPLICE
            && (!array.extensible()
                || items.iter().any(|v| v.as_i32().is_none())
                || (items.len() > count
                    && !Self::has_index_free_array_prototypes(&object, context)))
        {
            return None;
        }
        if !Self::has_pristine_species(&object, context) {
            return None;
        }
        // If most elements are removed, keep the large allocation for
        // the result. Only the much smaller surviving array needs new space.
        let transfer = SPLICE && !DISCARD && count > new_len as usize;
        let mut removed = (!DISCARD && !transfer)
            .then(|| DenseI32Vec::from_slice(&values.as_slice()[start..end]));
        drop(array);
        if SPLICE {
            let mut array = object.try_borrow_mut().ok()?;
            let props = array.properties_mut();
            // as_mut also detaches a shared integer literal before writing.
            let IndexedPropertiesMut::DenseI32(values) = props.indexed_properties_mut().as_mut()
            else {
                unreachable!("validated packed integer storage")
            };
            let to = start + items.len();
            if transfer {
                let mut kept = DenseI32Vec::with_capacity(new_len as usize);
                kept.extend_from_slice(&values[..start]);
                kept.resize(to, 0);
                kept.extend_from_slice(&values[end..]);
                values.copy_within(start..end, 0);
                values.truncate(count);
                removed = Some(std::mem::replace(values, kept));
            } else {
                if to > end {
                    values.resize(new_len as usize, 0);
                }
                if to != end {
                    values.copy_within(end..len, to);
                }
                values.truncate(new_len as usize);
            }
            for (dst, src) in values[start..to].iter_mut().zip(items) {
                *dst = src.as_i32().expect("checked integer item");
            }
            props.sync_clean_indexed_raw_class();
            props.write_slot(0, JsValue::new(new_len));
        }
        // Object allocation can collect. No receiver borrow crosses it.
        Some(removed.map_or_else(JsValue::undefined, |removed| {
            context
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(
                    Array,
                    [JsValue::new(count)],
                    IndexedProperties::dense_i32(removed),
                )
                .into()
        }))
    }

    /// Register the leaf functions of `Array.prototype`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        TestAction, js_string, native_function::leaf::run_with_and_without_leaves, run_test_actions,
    };

    #[test]
    fn packed_i32_ranges_mutate_only_after_guards_and_skip_discarded_results() {
        use crate::{Context, JsValue, Source, builtins::Array, object::IndexedPropertiesRef};

        let mut ctx = Context::default();
        let input = ctx
            .eval(Source::from_bytes("Array.from({length:16}, (_,i)=>i)"))
            .unwrap();
        let slice =
            Array::dense_i32_range::<false, false>(&input, &[3.into(), (-8).into()], &ctx).unwrap();
        let assert_packed = |value: &JsValue, expected: &[i32]| {
            let object = value.as_object_borrowed().unwrap();
            let array = object.borrow();
            let IndexedPropertiesRef::DenseI32(values) =
                array.properties().indexed_properties().as_ref()
            else {
                panic!("range must stay unboxed")
            };
            assert_eq!(values.as_slice(), expected);
            assert_eq!(
                array.properties().storage[0].as_i32(),
                Some(expected.len() as i32)
            );
        };
        assert_packed(&slice, &[3, 4, 5, 6, 7]);
        let edit = |args: &[JsValue]| Array::dense_i32_range::<true, true>(&slice, args, &ctx);
        assert!(edit(&[0.into(), 1.into(), 1.5.into()]).is_none());
        assert_packed(&slice, &[3, 4, 5, 6, 7]);
        assert!(
            edit(&[(-4).into(), 0.into(), 8.into(), 9.into()])
                .unwrap()
                .is_undefined()
        );
        assert_packed(&slice, &[3, 8, 9, 4, 5, 6, 7]);
        let removed =
            Array::dense_i32_range::<true, false>(&slice, &[1.into(), 4.into(), 11.into()], &ctx)
                .unwrap();
        assert_packed(&removed, &[8, 9, 4, 5]);
        assert_packed(&slice, &[3, 11, 6, 7]);
        assert_packed(&input, &(0..16).collect::<Vec<_>>());
    }

    /// Each case reports what it saw, or the name of the error that it threw.
    const CASES: &str = r#"
(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name); }
  }
  // Warm each path so that a leaf can serve it.
  t("push-ints", function () { var a = [1, 2]; a.push(3); a.push(4, 5); return [a, a.length]; });
  t("push-returns", function () { var a = []; return [a.push(1), a.push(2, 3), a.push()]; });
  t("push-types", function () { var a = [1]; a.push(1.5); a.push("x"); a.push(null, undefined, -0, NaN); return [a, Object.is(a[4 + 1], undefined)]; });
  t("push-minus-zero", function () { var a = []; a.push(-0); return Object.is(a[0], -0); });
  t("pop-types", function () { var a = [1, 1.5, "x", {}]; return [a.pop(), a.pop(), a.pop(), a.pop(), a.pop(), a.length]; });
  t("pop-empty", function () { var a = []; return [a.pop(), a.length]; });
  t("pop-minus-zero", function () { var a = [1, -0]; return Object.is(a.pop(), -0); });
  t("holey-push", function () { var a = [1, , 3]; a.push(4); return [a.length, 1 in a, a[3]]; });
  t("holey-pop", function () { var a = [1, , 3]; a.pop(); a.pop(); return [a.length, a.pop(), a.length]; });
  t("length-gap", function () { var a = [1]; a.length = 3; a.push(9); return [a.length, a[3], 1 in a]; });
  t("frozen-push", function () { var a = Object.freeze([1]); a.push(2); });
  t("frozen-pop", function () { var a = Object.freeze([1]); a.pop(); });
  t("sealed-push", function () { var a = Object.seal([1]); a.push(2); });
  t("sealed-pop", function () { var a = Object.seal([1]); a.pop(); });
  t("nonext-push", function () { var a = Object.preventExtensions([1]); a.push(2); });
  t("nonext-pop", function () { var a = Object.preventExtensions([1, 2]); return [a.pop(), a.length]; });
  t("length-readonly-push", function () { var a = [1]; Object.defineProperty(a, "length", { writable: false }); a.push(2); });
  t("length-readonly-pop", function () { var a = [1]; Object.defineProperty(a, "length", { writable: false }); a.pop(); });
  t("array-proto-setter", function () {
    var seen = [];
    Object.defineProperty(Array.prototype, "2", { configurable: true, set: function (v) { seen.push(v); } });
    try { var a = [1, 2]; var n = a.push(7); return [n, seen, a.length, 2 in a]; } finally { delete Array.prototype[2]; }
  });
  t("array-proto-element", function () {
    Array.prototype[2] = "proto";
    try { var a = [1, 2]; a.push(7); return [a.length, a[2], Object.keys(a)]; } finally { delete Array.prototype[2]; }
  });
  t("object-proto-setter", function () {
    var seen = [];
    Object.defineProperty(Object.prototype, "1", { configurable: true, set: function (v) { seen.push(v); } });
    try { var a = [0]; var n = a.push(7); return [n, seen, a.length, 1 in a]; } finally { delete Object.prototype[1]; }
  });
  t("object-proto-readonly", function () {
    Object.defineProperty(Object.prototype, "1", { configurable: true, value: "ro", writable: false });
    try { var a = [0]; a.push(7); } finally { delete Object.prototype[1]; }
  });
  t("proxy-proto", function () {
    var seen = [];
    var a = [0];
    Object.setPrototypeOf(a, new Proxy({}, { set: function (t, k, v, r) { seen.push(k); return Reflect.set(t, k, v, r); } }));
    a.push(5);
    return [seen, a.length, a[1]];
  });
  (function () {
    // Pushing into a log array here would enter the same trap recursively.
    var seen = "";
    var saved = Object.getPrototypeOf(Array.prototype);
    Object.setPrototypeOf(Array.prototype, new Proxy(saved, { set: function (t, k, v, r) { seen += k; return Reflect.set(t, k, v, r); } }));
    try {
      var a = [0];
      a.push(5);
      if (seen !== "1" || a.length !== 2 || a[1] !== 5) throw Error("proxy-array-proto");
    } finally { Object.setPrototypeOf(Array.prototype, saved); }
  })();
  t("subclass", function () { class A extends Array {} var a = new A(); a.push(1, 2); return [a.length, a.pop(), a instanceof A]; });
  t("array-like", function () { var o = { length: 1, 0: "a" }; Array.prototype.push.call(o, "b"); return [o, Array.prototype.pop.call(o), o.length]; });
  t("big-length", function () { var a = []; a.length = 4294967295; a.push(1); });
  t("big-length-pop", function () { var a = []; a.length = 4294967295; return [a.pop(), a.length]; });
  t("replaced-push", function () { var saved = Array.prototype.push; Array.prototype.push = function () { return "replaced"; }; try { return [1].push(2); } finally { Array.prototype.push = saved; } });
  t("sparse-then-push", function () { var a = []; a[1000000] = 1; a.push(2); return [a.length, a[1000001]]; });
  t("accessor-element", function () { var a = [1, 2]; Object.defineProperty(a, 1, { get: function () { return "g"; }, configurable: true }); return [a.pop(), a.length]; });
  t("accessor-element-nonconf", function () { var a = [1, 2]; Object.defineProperty(a, 1, { get: function () { return "g"; } }); a.pop(); });
  t("push-in-loop", function () { var a = []; for (var i = 0; i < 100; i++) a.push(i); var s = 0; while (a.length) s += a.pop(); return s; });
  t("is-array", function () { var p = new Proxy([], {}); var r = Proxy.revocable([], {}); r.revoke(); var out = []; for (var i = 0; i < 3; i++) out.push(Array.isArray([]), Array.isArray({}), Array.isArray(1), Array.isArray(), Array.isArray(p), Array.isArray(new Uint8Array(1)), Array.isArray(Array.prototype), Array.isArray((function () { return arguments; })())); return out; });
  t("is-array-revoked", function () { var r = Proxy.revocable([], {}); r.revoke(); return Array.isArray(r.proxy); });
  t("push-self", function () { var a = [1]; a.push(a); return [a.length, a[1] === a]; });
  return out.join("\n");
})()
"#;

    #[test]
    fn push_and_pop_behave_as_the_builtins() {
        let reached = run_with_and_without_leaves(CASES);
        assert!(reached > 100, "only {reached} calls reached a leaf");
    }

    #[test]
    fn a_call_reaches_the_leaf() {
        run_test_actions([
            TestAction::run("var a = [1, 2]; var n = a.push(3, 4); var p = a.pop();"),
            TestAction::assert_eq("n", 4),
            TestAction::assert_eq("p", 4),
            TestAction::assert_eq("a.length", 3),
            TestAction::assert_context(|context| context.vm.native_builtin_fast_calls == 2),
        ]);
    }

    #[test]
    fn an_array_of_another_realm_uses_the_builtin() {
        let mut context = crate::Context::default();
        let other = context.create_realm().expect("create a realm");
        let previous = context.enter_realm(other);
        let array = context
            .eval(crate::Source::from_bytes("[1, 2]"))
            .expect("make an array");
        context.enter_realm(previous);
        context
            .global_object()
            .set(js_string!("a"), array, true, &mut context)
            .expect("set a global");
        let before = context.vm.native_builtin_fast_calls;
        let length = context
            .eval(crate::Source::from_bytes("a.push(3)"))
            .expect("push");
        assert_eq!(length.as_i32(), Some(3));
        assert_eq!(context.vm.native_builtin_fast_calls, before);
        let popped = context
            .eval(crate::Source::from_bytes("a.pop()"))
            .expect("pop");
        assert_eq!(popped.as_i32(), Some(3));
        assert_eq!(context.vm.native_builtin_fast_calls, before);
    }
}

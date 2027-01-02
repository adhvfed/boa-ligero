//! Leaf functions of `Map.prototype`. See [`crate::native_function::leaf`].
//!
//! The receiver must be a map, and then no step can run user code or throw. A key is hashed
//! and compared by its value, whatever it is. The tests compare each leaf with its built-in.

use super::{Map, OrderedMap};
use crate::{
    Context, JsValue,
    builtins::canonicalize_keyed_collection_key_ref,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
};

fn get(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let map = object.downcast_ref::<OrderedMap<JsValue>>()?;
    let undef = JsValue::undefined();
    let zero = JsValue::integer_zero();
    let key = canonicalize_keyed_collection_key_ref(args.first().unwrap_or(&undef), &zero);
    Some(map.get(key).cloned().unwrap_or_default())
}

fn has(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let map = object.downcast_ref::<OrderedMap<JsValue>>()?;
    let undef = JsValue::undefined();
    let zero = JsValue::integer_zero();
    let key = canonicalize_keyed_collection_key_ref(args.first().unwrap_or(&undef), &zero);
    Some(map.contains_key(key).into())
}

fn set(this: &JsValue, args: &[JsValue], context: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let mut map = object.downcast_mut::<OrderedMap<JsValue>>()?;
    if context.requires_execution_checkpoints() && map.will_compact() {
        return None;
    }
    let undef = JsValue::undefined();
    let zero = JsValue::integer_zero();
    let key = canonicalize_keyed_collection_key_ref(args.first().unwrap_or(&undef), &zero);
    let value = args.get(1).cloned().unwrap_or_default();
    map.insert_or_update(key, value);
    drop(map);
    Some(this.clone())
}

fn delete(this: &JsValue, args: &[JsValue], context: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let mut map = object.downcast_mut::<OrderedMap<JsValue>>()?;
    if context.requires_execution_checkpoints() && map.will_compact() {
        return None;
    }
    let undef = JsValue::undefined();
    let zero = JsValue::integer_zero();
    let key = canonicalize_keyed_collection_key_ref(args.first().unwrap_or(&undef), &zero);
    Some(map.remove(key).is_some().into())
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] = &[
    (Map::get, get),
    (Map::has, has),
    (Map::set, set),
    (Map::delete, delete),
];

impl Map {
    /// Register the leaf functions of `Map.prototype`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{TestAction, native_function::leaf::run_with_and_without_leaves, run_test_actions};

    /// Each case reports what it saw, or the name of the error that it threw.
    const CASES: &str = r#"
(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name); }
  }
  t("basic", function () { var m = new Map(); m.set(1, "a").set("k", "b"); return [m.get(1), m.get("k"), m.get(2), m.has(1), m.has(3), m.size, m.delete(1), m.delete(1), m.size]; });
  t("zero", function () { var m = new Map(); m.set(-0, "z"); return [m.get(0), m.get(-0), [...m.keys()].map(function (k) { return Object.is(k, -0); })]; });
  t("nan", function () { var m = new Map(); m.set(NaN, 1); return [m.get(NaN), m.has(NaN)]; });
  t("int-float", function () { var m = new Map(); m.set(1, "a"); m.set(2.5, "b"); return [m.get(1.0), m.get(2.5), m.get("1")]; });
  t("objects", function () { var k = {}; var m = new Map(); m.set(k, 1); return [m.get(k), m.get({}), m.has(k)]; });
  t("strings", function () { var m = new Map(); m.set("ab", 1); return [m.get("a" + "b"), m.get("ba")]; });
  t("undefined-key", function () { var m = new Map(); m.set(); m.set(undefined, 2); return [m.get(), m.size]; });
  t("missing-args", function () { var m = new Map([[1, 2]]); return [m.get(), m.has(), m.delete(), m.size]; });
  t("set-returns-this", function () { var m = new Map(); return m.set(1, 2) === m; });
  t("replace-value", function () { var m = new Map([[1, "a"]]); m.set(1, "b"); return [m.get(1), m.size]; });
  t("delete-while-iterating", function () {
    var m = new Map([[1, 1], [2, 2], [3, 3]]); var seen = [];
    for (var [k] of m) { seen.push(k); if (k === 1) { m.delete(2); m.set(4, 4); } }
    return seen;
  });
  t("clear-while-iterating", function () {
    var m = new Map([[1, 1], [2, 2]]); var seen = [];
    for (var [k] of m) { seen.push(k); m.delete(k); m.set(k + 10, 0); if (seen.length > 5) break; }
    return seen;
  });
  t("incompatible", function () { Map.prototype.get.call({}, 1); });
  t("incompatible-set", function () { Map.prototype.set.call(new Set(), 1, 2); });
  t("subclass", function () { class M extends Map {} var m = new M(); m.set(1, 2); return [m.get(1), m.size]; });
  t("replaced", function () { var s = Map.prototype.get; Map.prototype.get = function () { return "r"; }; try { return new Map().get(1); } finally { Map.prototype.get = s; } });
  t("forEach-sets", function () { var m = new Map([[1, 1]]); var n = 0; m.forEach(function (v, k) { if (n++ < 3) m.set(k + 1, 0); }); return [n, m.size]; });
  t("set-basic", function () { var s = new Set(); return [s.add(1) === s, s.add(1).size, s.has(1), s.has(2), s.delete(1), s.delete(1), s.size]; });
  t("set-zero", function () { var s = new Set(); s.add(-0); return [s.has(0), Object.is([...s][0], -0)]; });
  t("set-nan", function () { var s = new Set(); s.add(NaN); s.add(NaN); return [s.size, s.has(NaN)]; });
  t("set-objects", function () { var k = {}; var s = new Set([k]); return [s.has(k), s.has({})]; });
  t("set-iterating", function () { var s = new Set([1, 2, 3]); var seen = []; for (var v of s) { seen.push(v); if (v === 1) { s.delete(2); s.add(4); } } return seen; });
  t("set-incompatible", function () { Set.prototype.add.call(new Map(), 1); });
  t("set-missing-args", function () { var s = new Set(); s.add(); return [s.has(), s.has(undefined), s.size]; });
  t("many", function () { var m = new Map(); for (var i = 0; i < 200; i++) m.set(i, i * 2); var sum = 0; for (var i = 0; i < 200; i++) sum += m.get(i); for (var i = 0; i < 200; i += 2) m.delete(i); return [sum, m.size, m.get(3), m.get(4)]; });
  return out.join("\n");
})()
"#;

    #[test]
    fn calls_behave_as_the_builtins() {
        let reached = run_with_and_without_leaves(CASES);
        assert!(reached > 150, "only {reached} calls reached a leaf");
    }

    #[test]
    fn a_call_reaches_the_leaf() {
        run_test_actions([
            TestAction::run("var c = new Map(); c.set(1, 2); c.set(1, 3); c.get(1); c.has(1);"),
            TestAction::assert_context(|context| context.vm.native_builtin_fast_calls == 4),
        ]);
    }
}

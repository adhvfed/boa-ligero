//! Leaf functions of `WeakMap.prototype`. See [`crate::native_function::leaf`].
//!
//! The receiver must be a weak map, and then `get` and `has` cannot run user code or throw.
//! `set` throws when its key is not an object, so its leaf takes only object keys. A leaf looks
//! the key up by its address, as the built-in does, and keeps no reference to it.

use super::{NativeWeakMap, WeakMap};
use crate::{
    Context, JsValue,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
};

fn get(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let map = object.downcast_ref::<NativeWeakMap>()?;
    let Some(arg) = args.first() else {
        return Some(JsValue::undefined());
    };
    if let Some(key) = arg.as_object_borrowed() {
        return Some(map.get_object(key.inner()).unwrap_or_default());
    }
    if let Some(sym) = arg.as_symbol() {
        return Some(map.get_symbol(&sym).unwrap_or_default());
    }
    Some(JsValue::undefined())
}

fn has(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let object = this.as_object_borrowed()?;
    let map = object.downcast_ref::<NativeWeakMap>()?;
    let Some(arg) = args.first() else {
        return Some(false.into());
    };
    if let Some(key) = arg.as_object_borrowed() {
        return Some(map.contains_object(key.inner()).into());
    }
    if let Some(sym) = arg.as_symbol() {
        return Some(map.contains_symbol(&sym).into());
    }
    Some(false.into())
}

fn set(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let key = args.first()?.as_object_borrowed()?;
    let object = this.as_object_borrowed()?;
    let mut map = object.downcast_mut::<NativeWeakMap>()?;
    map.insert_object(key.inner(), args.get(1).cloned().unwrap_or_default());
    drop(map);
    Some(this.clone())
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] = &[
    (WeakMap::get, get),
    (WeakMap::has, has),
    (WeakMap::set, set),
];

impl WeakMap {
    /// Register the leaf functions of `WeakMap.prototype`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Context, JsObject, Source, TestAction, js_string,
        native_function::leaf::run_with_and_without_leaves, property::Attribute, run_test_actions,
    };

    /// Each case reports what it saw, or the name of the error that it threw.
    const CASES: &str = r#"
(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name + " " + e.message); }
  }
  t("basic", function () {
    var a = {}, b = function () {}, m = new WeakMap();
    return [m.set(a, 1) === m, m.set(b, 2) === m, m.get(a), m.get(b), m.get({}), m.has(a), m.has({}), m.set(a, 3).get(a)];
  });
  t("primitive-keys", function () {
    var m = new WeakMap();
    return [m.get(1), m.get("a"), m.get(null), m.get(), m.has(1), m.has(undefined), m.has(), typeof m.get(Symbol())];
  });
  t("set-number", function () { new WeakMap().set(1, 2); });
  t("set-string", function () { new WeakMap().set("k", 2); });
  t("set-missing", function () { new WeakMap().set(); });
  t("set-symbol", function () {
    var s = Symbol("s"), m = new WeakMap();
    return [m.set(s, 2) === m, m.has(s), m.get(s), m.has(Symbol("s")), m.get(Symbol.for("s"))];
  });
  t("set-registered-symbol", function () { new WeakMap().set(Symbol.for("s"), 2); });
  t("set-no-value", function () { var k = {}, m = new WeakMap(); m.set(k); return [m.has(k), m.get(k)]; });
  t("this-plain", function () { WeakMap.prototype.get.call({}, {}); });
  t("this-map", function () { WeakMap.prototype.has.call(new Map(), {}); });
  t("this-weakset", function () { WeakMap.prototype.set.call(new WeakSet(), {}, 1); });
  t("this-undefined", function () { WeakMap.prototype.get.call(undefined, {}); });
  t("this-other-map", function () {
    var k = {}, a = new WeakMap(), b = new WeakMap(); a.set(k, "a"); b.set(k, "b");
    return [WeakMap.prototype.get.call(b, k), WeakMap.prototype.has.call(a, k)];
  });
  t("subclass", function () {
    class M extends WeakMap { get(k) { return ["sub", super.get(k)]; } }
    var k = {}, m = new M(); m.set(k, 5);
    return [m.get(k), m.has(k), m instanceof WeakMap];
  });
  t("replaced", function () {
    var saved = WeakMap.prototype.get;
    WeakMap.prototype.get = function () { return "replaced"; };
    try { return new WeakMap().get({}); } finally { WeakMap.prototype.get = saved; }
  });
  t("own-property", function () {
    var m = new WeakMap(), k = {}; m.set(k, 1);
    m.get = function () { return "own"; };
    return [m.get(k), WeakMap.prototype.get.call(m, k)];
  });
  t("proxy-key", function () {
    var target = {}, p = new Proxy(target, {}), m = new WeakMap(); m.set(p, 1);
    return [m.get(p), m.get(target), m.has(p), m.has(target)];
  });
  t("proxy-receiver", function () { var m = new WeakMap(); new Proxy(m, {}).get({}); });
  t("frozen-key", function () { var k = Object.freeze({}), m = new WeakMap(); m.set(k, 1); return m.get(k); });
  t("many", function () {
    var keys = [], m = new WeakMap(), sum = 0;
    for (var i = 0; i < 300; i++) { keys.push({ i: i }); m.set(keys[i], i * 2); }
    for (var i = 0; i < 300; i++) sum += m.get(keys[i]);
    for (var i = 0; i < 300; i += 2) m.delete(keys[i]);
    return [sum, m.has(keys[0]), m.has(keys[1]), m.get(keys[3])];
  });
  t("extra-arguments", function () { var k = {}, m = new WeakMap(); m.set(k, 1, 2); return [m.get(k, 9), m.has(k, 9)]; });
  return out.join("\n");
})()
"#;

    #[test]
    fn calls_behave_as_the_builtins() {
        let reached = run_with_and_without_leaves(CASES);
        assert!(reached > 900, "only {reached} calls reached a leaf");
    }

    #[test]
    fn a_call_reaches_the_leaf() {
        run_test_actions([
            TestAction::run(
                "var c = new WeakMap(), k = {}; c.set(k, 2); c.set(k, 3); c.get(k); c.has(k);",
            ),
            TestAction::assert_context(|context| context.vm.native_builtin_fast_calls == 4),
            TestAction::assert_eq("c.get(k)", 3),
        ]);
    }

    /// The leaves keep no reference to a key: once the program drops it, the collector frees it.
    #[test]
    fn a_key_lives_as_long_as_before() {
        let mut context = Context::default();
        let key = JsObject::with_null_proto();
        let weak_key = key.downgrade();
        let value = JsObject::with_null_proto();
        let weak_value = value.downgrade();
        context
            .register_global_property(js_string!("key"), key, Attribute::all())
            .expect("the key is a new global");
        context
            .register_global_property(js_string!("value"), value, Attribute::all())
            .expect("the value is a new global");
        context
            .eval(Source::from_bytes(
                "var m = new WeakMap(); m.set(key, value); m.get(key); m.has(key); value = null;",
            ))
            .expect("the script runs");
        assert_eq!(context.vm.native_builtin_fast_calls, 3);

        // The map holds the value for as long as the key lives.
        boa_gc::force_collect();
        assert!(weak_key.upgrade().is_some());
        assert!(weak_value.upgrade().is_some());

        context
            .eval(Source::from_bytes("key = null;"))
            .expect("the script runs");
        boa_gc::force_collect();
        assert!(weak_key.upgrade().is_none());
        assert!(weak_value.upgrade().is_none());
        assert_eq!(
            context
                .eval(Source::from_bytes("typeof m.get"))
                .expect("the map is still there"),
            js_string!("function").into()
        );
    }
}

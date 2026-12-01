//! Leaf functions of `Object.prototype`. See [`crate::native_function::leaf`].
//!
//! The receiver must be an object that answers `[[GetOwnProperty]]` like an ordinary one, and the
//! key must be a string or a number, so that no conversion can run user code. The tests compare
//! each leaf with its built-in.

use super::OrdinaryObject;
use crate::{
    Context, JsValue,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
    property::PropertyKey,
};

fn has_own_property(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let key = args.first()?;
    let key = if let Some(string) = key.as_string_borrowed() {
        PropertyKey::from((*string).clone())
    } else {
        PropertyKey::from(u32::try_from(key.as_i32()?).ok()?)
    };
    let object = this.as_object_borrowed()?;
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    let found = object.try_borrow().ok()?.properties().get(&key).is_some();
    Some(found.into())
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] =
    &[(OrdinaryObject::has_own_property, has_own_property)];

impl OrdinaryObject {
    /// Register the leaf functions of `Object.prototype`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::native_function::leaf::run_with_and_without_leaves;

    const CASES: &str = r#"
(function () {
  var out = [];
  function t(name, f) {
    try { out.push(name + ":" + JSON.stringify(f())); }
    catch (e) { out.push(name + ":throws " + e.name); }
  }
  var has = Object.prototype.hasOwnProperty;
  t("plain", function () { var o = { a: 1, 2: 3 }; return [o.hasOwnProperty("a"), o.hasOwnProperty("b"), o.hasOwnProperty(2), o.hasOwnProperty("2"), o.hasOwnProperty(3), o.hasOwnProperty("toString")]; });
  t("inherited", function () { var o = Object.create({ p: 1 }); o.q = 2; return [o.hasOwnProperty("p"), o.hasOwnProperty("q")]; });
  t("array", function () { var a = [1, , 3]; return [a.hasOwnProperty(0), a.hasOwnProperty(1), a.hasOwnProperty(2), a.hasOwnProperty("length"), a.hasOwnProperty(-1), a.hasOwnProperty(3)]; });
  t("string-object", function () { var s = new String("ab"); return [s.hasOwnProperty(0), s.hasOwnProperty(2), s.hasOwnProperty("length")]; });
  t("string-primitive", function () { return [has.call("ab", 0), has.call("ab", "length"), has.call("ab", 5)]; });
  t("number-primitive", function () { return [has.call(5, "x"), has.call(5, 0)]; });
  t("function", function () { function f(a) {} return [f.hasOwnProperty("name"), f.hasOwnProperty("length"), f.hasOwnProperty("prototype"), f.hasOwnProperty("caller")]; });
  t("arguments", function () { return (function () { return [has.call(arguments, 0), has.call(arguments, 1), has.call(arguments, "length")]; })(1); });
  t("typed-array", function () { var u = new Uint8Array(2); return [has.call(u, 0), has.call(u, 2), has.call(u, "length")]; });
  t("proxy", function () { var seen = []; var p = new Proxy({}, { getOwnPropertyDescriptor: function (t, k) { seen.push(k); return undefined; } }); return [has.call(p, "x"), seen]; });
  t("symbol-key", function () { var s = Symbol("s"); var o = { [s]: 1 }; return [has.call(o, s), has.call(o, Symbol("s"))]; });
  t("key-coerces", function () { var n = 0; var k = { toString: function () { n++; return "a"; } }; return [has.call({ a: 1 }, k), n]; });
  t("this-coerces", function () { return [has.call(undefined, "a")]; });
  t("undefined-key", function () { return [has.call({ undefined: 1 }), has.call({})]; });
  t("negative-and-large", function () { var o = { "-1": 1, 4294967295: 2, 4294967294: 3 }; return [has.call(o, -1), has.call(o, 4294967295), has.call(o, 4294967294), has.call(o, 2147483648)]; });
  t("deleted-and-added", function () { var o = { a: 1 }; var r = []; for (var i = 0; i < 3; i++) r.push(has.call(o, "a")); delete o.a; for (var i = 0; i < 3; i++) r.push(has.call(o, "a")); o.a = 2; r.push(has.call(o, "a")); return r; });
  t("getter-property", function () { var o = {}; Object.defineProperty(o, "g", { get: function () { throw new Error("x"); }, enumerable: true }); return [has.call(o, "g")]; });
  t("replaced", function () { var saved = Object.prototype.hasOwnProperty; Object.prototype.hasOwnProperty = function () { return "r"; }; try { return [{}.hasOwnProperty("a")]; } finally { Object.prototype.hasOwnProperty = saved; } });
  t("loop", function () { var o = { a: 1, b: 2 }; var n = 0; for (var i = 0; i < 100; i++) { if (o.hasOwnProperty("a")) n++; if (o.hasOwnProperty("c")) n += 10; } return n; });
  return out.join("\n");
})()
"#;

    #[test]
    fn calls_behave_as_the_builtin() {
        let reached = run_with_and_without_leaves(CASES);
        assert!(reached > 150, "only {reached} calls reached a leaf");
    }
}

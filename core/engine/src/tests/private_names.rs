//! Private names: brands, the cache of each name in a code block, and the elements that the
//! return override adds to any object. The expected results come from Node, except where the
//! test262 version of this repository expects a `TypeError` for an object that is not
//! extensible.

use crate::{TestAction, js_string, run_test_actions};

/// Run `body` after a helper `t(name, f)` that records what `f` returns or which error it
/// throws, and compare the record with `expected`, one line per case.
fn check(body: &str, expected: &str) {
    let script = format!(
        r#"(function () {{
            var out = [];
            function t(name, f) {{
                var r;
                try {{ r = JSON.stringify(f()); }}
                catch (e) {{ r = "throws " + (e && e.constructor && e.constructor.name); }}
                out.push(name + ": " + r);
            }}
            {body}
            return out.join("\n");
        }})()"#
    );
    run_test_actions([TestAction::assert_eq(script, js_string!(expected.trim()))]);
}

#[test]
fn fields_methods_and_accessors() {
    check(
        r#"
        class A {
            #x = 1; #y;
            #m() { return "m" + this.#x; }
            get #g() { return "g" + this.#x; }
            set #s(v) { this.#x = v; }
            get #gs() { return this.#x * 10; }
            set #gs(v) { this.#x = v + 1; }
            static read(o) { return [o.#x, o.#y, o.#m(), o.#g]; }
            static has(o) { return [#x in o, #y in o, #m in o, #g in o, #s in o, #gs in o]; }
            static getS(o) { return o.#s; }
            static setG(o) { o.#g = 1; }
            static setM(o) { o.#m = 1; }
            static gs(o) { o.#gs = 4; var a = o.#gs; o.#gs += 1; return [a, o.#gs]; }
            static compound(o) { o.#x = 1; o.#x += 2; o.#x *= 3; ++o.#x; o.#x++; [o.#x] = [o.#x + 100]; ({ a: o.#x } = { a: o.#x + 1000 }); return o.#x; }
            static evalRead(o) { return eval("o.#x + o.#m()"); }
        }
        t("read", () => A.read(new A()));
        t("has", () => A.has(new A()));
        t("has-plain", () => A.has({}));
        t("has-proxy", () => A.has(new Proxy(new A(), {})));
        t("read-proxy", () => A.read(new Proxy(new A(), {})));
        t("in-primitive", () => A.has(1));
        t("setter-only-get", () => A.getS(new A()));
        t("getter-only-set", () => A.setG(new A()));
        t("method-write", () => A.setM(new A()));
        t("getter-setter", () => A.gs(new A()));
        t("compound", () => A.compound(new A()));
        t("eval", () => A.evalRead(new A()));
        "#,
        r#"
read: [1,null,"m1","g1"]
has: [true,true,true,true,true,true]
has-plain: [false,false,false,false,false,false]
has-proxy: [false,false,false,false,false,false]
read-proxy: throws TypeError
in-primitive: throws TypeError
setter-only-get: throws TypeError
getter-only-set: throws TypeError
method-write: throws TypeError
getter-setter: [50,520]
compound: 1111
eval: "1m1"
"#,
    );
}

#[test]
fn static_members_need_the_class_itself() {
    check(
        r#"
        class A {
            static #sx = "static";
            static #sm() { return "sm"; }
            static get #sg() { return "sg"; }
            static set #ss(v) { A.#sx = v; }
            static all() { return [A.#sx, A.#sm(), A.#sg, (A.#ss = "changed", A.#sx)]; }
            static field(o) { return o.#sx; }
            static method(o) { return o.#sm(); }
            static has(o) { return [#sx in o, #sm in o, #sg in o, #ss in o]; }
        }
        class S extends A {}
        t("all", () => A.all());
        t("field-of-instance", () => A.field(new A()));
        t("method-of-instance", () => A.method(new A()));
        t("field-of-subclass", () => A.field(S));
        t("method-of-subclass", () => A.method(S));
        t("has", () => [A.has(A), A.has(S), A.has(new A())]);
        "#,
        r#"
all: ["static","sm","sg","changed"]
field-of-instance: throws TypeError
method-of-instance: throws TypeError
field-of-subclass: throws TypeError
method-of-subclass: throws TypeError
has: [[true,true,true,true],[false,false,false,false],[false,false,false,false]]
"#,
    );
}

/// Each evaluation of a class has its own names, and one code block alternates between them,
/// so its cache changes on every call.
#[test]
fn each_class_evaluation_has_its_own_names() {
    check(
        r#"
        class B { #x = "B"; static read(o) { return o.#x; } #m() {} static callM(o) { return o.#m(); } }
        class C { #x = "C"; #m() {} static has(o) { return [#x in o, #m in o]; } }
        t("other-class", () => B.read(new C()));
        t("other-class-method", () => B.callM(new C()));
        t("other-class-in", () => [C.has(new B()), C.has(new C())]);
        function make(v) { return class { #x = v; #m() { return v; } static read(o) { return o.#x; } static call(o) { return o.#m(); } static has(o) { return #x in o; } }; }
        t("evaluations", () => {
            var C1 = make(1), C2 = make(2), a = new C1(), b = new C2(), r = [];
            for (var i = 0; i < 5; i++) {
                r.push(C1.read(a), C2.read(b), C1.call(a), C2.call(b), C1.has(b), C2.has(a));
                try { C1.read(b); r.push("no"); } catch (e) { r.push(e.constructor.name); }
                try { C2.call(a); r.push("no"); } catch (e) { r.push(e.constructor.name); }
            }
            return r.join();
        });
        "#,
        r#"
other-class: throws TypeError
other-class-method: throws TypeError
other-class-in: [[false,false],[true,true]]
evaluations: "1,2,1,2,false,false,TypeError,TypeError,1,2,1,2,false,false,TypeError,TypeError,1,2,1,2,false,false,TypeError,TypeError,1,2,1,2,false,false,TypeError,TypeError,1,2,1,2,false,false,TypeError,TypeError"
"#,
    );
}

/// An inner class can declare the same name. Its computed keys see its own names, so one code
/// block resolves `#x` in two different environments.
#[test]
fn nested_classes_and_computed_keys() {
    check(
        r#"
        class Outer {
            #x = "outer";
            static test(o) {
                class Inner { #x = "inner"; static read(i) { return i.#x; } }
                class Uses { static readOuter(oo) { return oo.#x; } }
                var r = [Inner.read(new Inner()), Uses.readOuter(o)];
                try { Inner.read(o); r.push("no"); } catch (e) { r.push(e.constructor.name); }
                return r;
            }
            static computed(o) {
                var r = [];
                for (var i = 0; i < 3; i++) {
                    class K { [o.#x] = 1; }
                    r.push(Object.keys(new K()));
                    try { class L { #x = 2; [o.#x] = 1; } r.push("no"); } catch (e) { r.push(e.constructor.name); }
                }
                return r;
            }
        }
        t("nested", () => Outer.test(new Outer()));
        t("computed", () => Outer.computed(new Outer()));
        "#,
        r#"
nested: ["inner","outer","TypeError"]
computed: [["outer"],"TypeError",["outer"],"TypeError",["outer"],"TypeError"]
"#,
    );
}

/// The return override adds private elements to any object. Test262 expects a `TypeError` for
/// an object that is not extensible.
#[test]
fn return_override_adds_elements_to_any_object() {
    check(
        r#"
        class Base { constructor(o) { return o; } }
        class Stamp extends Base {
            #f = "f"; #m() { return "m"; } get #a() { return "a"; }
            static read(o) { return [o.#f, o.#m(), o.#a]; }
            static has(o) { return [#f in o, #m in o, #a in o]; }
        }
        t("plain", () => { var o = { k: 1 }; new Stamp(o); return [Stamp.read(o), Object.keys(o), Reflect.ownKeys(o), JSON.stringify(o)]; });
        t("twice", () => { var o = {}; new Stamp(o); new Stamp(o); });
        t("frozen", () => { new Stamp(Object.freeze({})); });
        t("not-extensible", () => { var o = Object.preventExtensions({}); try { new Stamp(o); } catch (e) { return [e.constructor.name, Stamp.has(o)]; } });
        t("array", () => { var o = [1, 2]; new Stamp(o); return [Stamp.read(o), o.length, JSON.stringify(o)]; });
        t("function", () => { var o = function f() {}; new Stamp(o); return [Stamp.read(o), Object.getOwnPropertyNames(o).sort()]; });
        t("proxy", () => {
            var log = [], target = {};
            var p = new Proxy(target, new Proxy({}, { get(_, k) { log.push(k); return undefined; } }));
            new Stamp(p);
            return [Stamp.read(p), Stamp.has(p), Stamp.has(target), log];
        });
        t("proxy-trap-calls", () => {
            var calls = 0, p = new Proxy({}, { isExtensible(t) { calls++; return Reflect.isExtensible(t); } });
            class M extends Base { #a = 1; #b = 2; #m1() {} #m2() {} get #g() { return 1; } set #g(v) {} static has(o) { return [#a in o, #m2 in o, #g in o]; } }
            new M(p);
            return [calls, M.has(p)];
        });
        t("two-classes", () => {
            class S2 extends Base { #f = "f2"; #m() { return "m2"; } static read(o) { return [o.#f, o.#m()]; } }
            var o = {}; new Stamp(o); new S2(o);
            return [Stamp.read(o), S2.read(o)];
        });
        t("the-class-itself", () => { new Stamp(Stamp); return Stamp.read(Stamp); });
        t("initializer-throws", () => {
            class G extends Base { #a = 1; #b = (() => { throw new RangeError("x"); })(); static has(o) { return [#a in o, #b in o]; } }
            var o = {}; try { new G(o); } catch (e) { return [e.constructor.name, G.has(o)]; }
        });
        "#,
        r#"
plain: [["f","m","a"],["k"],["k"],"{\"k\":1}"]
twice: throws TypeError
frozen: throws TypeError
not-extensible: ["TypeError",[false,false,false]]
array: [["f","m","a"],2,"[1,2]"]
function: [["f","m","a"],["length","name","prototype"]]
proxy: [["f","m","a"],[true,true,true],[false,false,false],["isExtensible","isExtensible","isExtensible"]]
proxy-trap-calls: [5,[true,true,true]]
two-classes: [["f","m","a"],["f2","m2"]]
the-class-itself: ["f","m","a"]
initializer-throws: ["RangeError",[true,false]]
"#,
    );
}

#[test]
fn private_fields_stay_invisible() {
    check(
        r#"
        class V { #p = 1; q = 2; static get(o) { return o.#p; } static set(o, v) { o.#p = v; return o.#p; } }
        t("listed", () => {
            var v = new V(), keys = [];
            for (var k in v) keys.push(k);
            return [Object.keys(v), Reflect.ownKeys(v), JSON.stringify(v), keys, Object.entries(v), Object.assign({}, v), { ...v }, Object.getOwnPropertySymbols(v)];
        });
        t("frozen", () => { var v = Object.freeze(new V()); return [V.set(v, 5), Object.isFrozen(v)]; });
        t("proxy", () => {
            var log = [], v = new V();
            var p = new Proxy(v, { get(t, k, r) { log.push("get"); return Reflect.get(t, k, r); }, has() { log.push("has"); return true; } });
            try { V.get(p); } catch (e) { log.push(e.constructor.name); }
            return log;
        });
        "#,
        r#"
listed: [["q"],["q"],"{\"q\":2}",["q"],[["q",2]],{"q":2},{"q":2},[]]
frozen: [5,true]
proxy: ["TypeError"]
"#,
    );
}

/// A class whose definition throws leaves its private environment. Later classes in the same
/// function then resolve names past it, as in Node.
#[test]
fn a_class_that_throws_leaves_its_private_environment() {
    check(
        r#"
        class Outer {
            #x = "outer";
            static run(o) {
                var r = [];
                try { class L { #x = 1; static { throw new RangeError("block"); } } } catch (e) { r.push(e.constructor.name); }
                try { class L { #x = 1; static f = (() => { throw new SyntaxError("field"); })(); } } catch (e) { r.push(e.constructor.name); }
                try { class L { #x = 1; [(() => { throw new EvalError("key"); })()] = 1; } } catch (e) { r.push(e.constructor.name); }
                class K { [o.#x] = 1; static read(p) { return p.#x; } }
                r.push(Object.keys(new K()), K.read(o), #x in o);
                return r;
            }
        }
        t("run", () => Outer.run(new Outer()));
        "#,
        r#"
run: ["RangeError","SyntaxError","EvalError",["outer"],"outer",true]
"#,
    );
}

/// Fields with a literal or no initializer keep their value in the class, and run in order with
/// the fields that have an initializer function.
#[test]
fn literal_initializers_need_no_function() {
    check(
        r#"
        var log = [];
        class L {
            a = 1; #b = "two"; c; #d; e = null; #f = 10n; g = true; #h = -0; i = 1.5;
            j = (log.push("j"), this.#b + "!");
            ["k" + "ey"] = 3;
            #l = (log.push("l"), this.a + 1);
            static read(o) { return [o.#b, o.#d, typeof o.#f, String(o.#f), Object.is(o.#h, -0), o.#l]; }
        }
        t("values", () => { var o = new L(); return [Object.entries(o), L.read(o), log]; });
        t("own-values", () => { var x = new L(), y = new L(); x.a = 5; return [x.a, y.a, L.read(y)]; });
        class Base { constructor(o) { return o; } }
        class S extends Base { #p = 1; q = 2; static read(o) { return [o.#p, o.q]; } }
        t("override", () => { var o = {}; new S(o); return [S.read(o), Object.keys(o)]; });
        t("override-frozen", () => { new S(Object.freeze({})); });
        t("override-twice", () => { var o = {}; new S(o); new S(o); });
        t("non-writable-on-prototype", () => {
            class P { constructor() { return Object.defineProperty({}, "q", { value: 0, writable: false, configurable: false }); } }
            class Q extends P { q = 1; }
            new Q();
        });
        "#,
        r#"
values: [[["a",1],["c",null],["e",null],["g",true],["i",1.5],["j","two!"],["key",3]],["two",null,"bigint","10",true,2],["j","l"]]
own-values: [5,1,["two",null,"bigint","10",true,2]]
override: [[1,2],["q"]]
override-frozen: throws TypeError
override-twice: throws TypeError
non-writable-on-prototype: throws TypeError
"#,
    );
}

/// The class keeps the values of literal initializers, and one function for the run of
/// fields from the first that needs a function to the last.
#[test]
fn a_class_keeps_literal_values() {
    use crate::{
        Context, Source,
        builtins::function::{ClassFieldDefinition, FieldInitializer, OrdinaryFunction},
    };

    let mut context = Context::default();
    let class = context
        .eval(Source::from_bytes(
            "(class { a = 1; #b = 'b'; c; #d = this.a; e = () => 1; })",
        ))
        .expect("the class is defined");
    let class = class.as_object().expect("a class is an object");
    let function = class
        .downcast_ref::<OrdinaryFunction>()
        .expect("a class is an ordinary function");
    let kinds: Vec<_> = function
        .get_fields()
        .iter()
        .map(|field| match field {
            ClassFieldDefinition::Public(_, FieldInitializer::Value(_), _)
            | ClassFieldDefinition::Private(_, FieldInitializer::Value(_)) => "value",
            ClassFieldDefinition::Public(_, FieldInitializer::Function(_), _)
            | ClassFieldDefinition::Private(_, FieldInitializer::Function(_)) => "function",
            ClassFieldDefinition::Initializer(_) => "run",
        })
        .collect();
    assert_eq!(kinds, ["value", "value", "value", "run"]);
}

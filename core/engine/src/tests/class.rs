use crate::{TestAction, run_test_actions};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn class_field_initializer_name_static() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                static a = function() {};
                static ["b"] = function() {};
                static #c = function() {};
                static c = this.#c
            }
        "#}),
        TestAction::assert_eq("C.a.name", js_str!("a")),
        TestAction::assert_eq("C.b.name", js_str!("b")),
        TestAction::assert_eq("C.c.name", js_str!("#c")),
    ]);
}

#[test]
fn class_field_initializer_name() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                a = function() {};
                ["b"] = function() {};
                #c = function() {};
                c = this.#c
            }
            let c = new C();
        "#}),
        TestAction::assert_eq("c.a.name", js_str!("a")),
        TestAction::assert_eq("c.b.name", js_str!("b")),
        TestAction::assert_eq("c.c.name", js_str!("#c")),
    ]);
}

#[test]
fn class_superclass_from_regex_error() {
    run_test_actions([TestAction::assert_native_error(
        "class A extends /=/ {}",
        crate::JsNativeErrorKind::Type,
        "superclass must be a constructor",
    )]);
}

// https://github.com/boa-dev/boa/issues/3055
#[test]
fn class_can_access_super_from_static_initializer() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class a {
                static field = "super field";
            }

            class b extends a {
                static #field = super.field;
                static get field() {
                    return this.#field;
                }
            }

            class c extends a {
                static field = super.field;
            }

        "#}),
        TestAction::assert_eq("a.field", js_str!("super field")),
        TestAction::assert_eq("b.field", js_str!("super field")),
        TestAction::assert_eq("c.field", js_str!("super field")),
    ]);
}

// https://github.com/boa-dev/boa/issues/4400
#[test]
fn class_in_constructor() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                constructor() {
                    class D {}
                    this.v = D.name.toString()
                }
            }
            let c = new C()

        "#}),
        TestAction::assert_eq("c.v", js_str!("D")),
    ]);
}

// https://github.com/boa-dev/boa/issues/4555
#[test]
fn nested_class_in_class_expression_constructor() {
    run_test_actions([TestAction::run(
        "new (class { constructor() { class D {} } })();",
    )]);
}

// https://github.com/boa-dev/boa/issues/4555
#[test]
fn nested_class_in_static_block() {
    run_test_actions([TestAction::run("(class { static { class D {} } });")]);
}

#[test]
fn property_initializer_reference_escaped_variable() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function run() {
                const x = "D";
                class C {
                    a = x;
                    static b = x;
                    #c = x;
                    static #d = x;

                    getC() { return this.#c }
                    static getD() { return C.#d }
                }
                return C
            }
            var Z = run();
            var z = new Z();
        "#}),
        TestAction::assert_eq("z.a", js_str!("D")),
        TestAction::assert_eq("Z.b", js_str!("D")),
        TestAction::assert_eq("z.getC()", js_str!("D")),
        TestAction::assert_eq("Z.getD()", js_str!("D")),
    ]);
}

#[test]
fn private_field_initializer_reference_non_escaped_variable() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            function outer() {
                let x = 1;
                class C {
                    #p = x;
                    m() { return this.#p; }
                }
                return new C().m();
            }
        "#}),
        TestAction::assert_eq("outer()", 1),
    ]);
}

// https://github.com/boa-dev/boa/issues/4605
#[test]
fn class_boolean_literal_method_names() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class A {
                true() { return 1; }
                false() { return 2; }
                null() { return 3; }
            }
            var a = new A();
        "#}),
        TestAction::assert_eq("a.true()", 1),
        TestAction::assert_eq("a.false()", 2),
        TestAction::assert_eq("a.null()", 3),
    ]);
}

// https://github.com/boa-dev/boa/issues/4605
#[test]
fn class_boolean_literal_static_method_names() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class B {
                static true() { return 10; }
                static false() { return 20; }
            }
        "#}),
        TestAction::assert_eq("B.true()", 10),
        TestAction::assert_eq("B.false()", 20),
    ]);
}

#[test]
fn class_computed_method_name_containing_function_with_var() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class A {
                [function() { var v = "m"; return v; }()]() { return 42; }
                static [(function() { var w; }, "s")]() { return 7; }
            }
            var a = new A();
        "#}),
        TestAction::assert_eq("a.m()", 42),
        TestAction::assert_eq("A.s()", 7),
    ]);
}

#[test]
fn class_expression_computed_method_name_containing_function_with_var() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            var B = class {
                [(function() { var v; }, "n")]() { return 1; }
            };
        "#}),
        TestAction::assert_eq("new B().n()", 1),
    ]);
}

// https://github.com/boa-dev/boa/issues/4605
#[test]
fn class_boolean_literal_getter_setter_names() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                get true() { return this._true; }
                set true(v) { this._true = v; }
                get false() { return this._false; }
                set false(v) { this._false = v; }
            }
            var c = new C();
            c.true = 42;
            c.false = 84;
        "#}),
        TestAction::assert_eq("c.true", 42),
        TestAction::assert_eq("c.false", 84),
    ]);
}

/// A field initializer can write a property of its own class, and a base class constructor can
/// return the class itself, so that the class gets its own fields and methods. Neither may find
/// the class borrowed while its elements are added.
#[test]
fn initializing_an_instance_does_not_borrow_the_class() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C { x = (C.y = 1); #z = (C.w = 2); static z(o) { return o.#z; } }
            var c = new C();

            class Base { constructor(o) { return o; } }
            class S extends Base {
                #f = 1;
                q = 2;
                #m() { return 3; }
                static read(o) { return [o.#f, o.q, o.#m()].join(); }
            }
            new S(S);
        "#}),
        TestAction::assert_eq("[C.y, C.w, C.z(c), c.x].join()", js_str!("1,2,2,1")),
        TestAction::assert_eq("S.read(S)", js_str!("1,2,3")),
    ]);
}

/// Public fields with a literal value take the cached layout change of their last definition,
/// and define the property as `CreateDataPropertyOrThrow` does on every kind of receiver.
#[test]
fn public_literal_fields_define_through_the_cached_layout_change() {
    use crate::{Context, JsValue, Source, vm::CACHED_FIELD_DEFINITIONS};

    let mut context = Context::default();
    let before = CACHED_FIELD_DEFINITIONS.with(std::cell::Cell::get);
    let result = context
        .eval(Source::from_bytes(indoc! {r#"
            const out = [];
            const run = (name, f) => {
                for (let k = 0; k < 3; k++) {
                    try { const r = f(); if (k === 2) out.push(name + " " + JSON.stringify(r)); }
                    catch (e) { if (k === 2) out.push(name + " threw " + e.constructor.name); }
                }
            };
            class Plain { a = 1; b = "s"; c; #d = 4; e = null; get d() { return this.#d; } }
            let total = 0;
            for (let i = 0; i < 20; i++) { const o = new Plain(); total += o.a + o.d; }
            out.push("plain " + total + " " + Object.keys(new Plain()).join());
            run("setter on prototype", () => {
                let called = 0;
                class S { set x(v) { called++; } x = 1; y = 2; }
                const o = new S();
                return [called, Object.getOwnPropertyDescriptor(o, "x").value];
            });
            run("read-only on prototype", () => {
                class R { x = 1; }
                Object.defineProperty(R.prototype, "x", { value: 0, writable: false });
                return new R().x;
            });
            class Frozen extends class { constructor() { return Object.freeze({}); } } { a = 1; }
            run("frozen", () => new Frozen());
            class NonExtensible extends class { constructor() { return Object.preventExtensions({ q: 1 }); } } { a = 1; }
            run("non-extensible", () => new NonExtensible());
            class Fixed extends class {
                constructor() { const o = {}; Object.defineProperty(o, "a", { value: 0, writable: true }); return o; }
            } { a = 1; }
            run("non-configurable", () => new Fixed());
            class Accessor extends class {
                constructor() { const o = {}; Object.defineProperty(o, "a", { get() { return 5; }, configurable: true }); return o; }
            } { a = 1; b = 2; }
            run("configurable accessor", () => { const o = new Accessor(); return [o.a, o.b]; });
            const traps = [];
            class OnProxy extends class {
                constructor() { return new Proxy({}, { defineProperty(t, k, d) { traps.push(k); return Reflect.defineProperty(t, k, d); } }); }
            } { a = 1; b = 2; }
            run("proxy", () => { traps.length = 0; const o = new OnProxy(); return [traps, o.a, o.b]; });
            class Refused extends class { constructor() { return new Proxy({}, { defineProperty() { return false; } }); } } { a = 1; }
            run("refusing proxy", () => new Refused());
            class Itself extends class { constructor() { return Itself; } } { a = 1; }
            run("the class itself", () => { const o = new Itself(); return [o === Itself, Itself.a]; });
            run("changed prototype", () => {
                class C { a = 1; b = 2; }
                const first = new C();
                Object.defineProperty(C.prototype, "b", { set(v) { throw 1; }, configurable: true });
                const second = new C();
                return [first.b, second.b, Object.keys(second)];
            });
            out.join("\n");
        "#}))
        .unwrap();
    let cached = CACHED_FIELD_DEFINITIONS.with(std::cell::Cell::get) - before;
    assert_eq!(
        result,
        JsValue::from(crate::js_string!(indoc! {r#"
            plain 100 a,b,c,e
            setter on prototype [0,1]
            read-only on prototype 1
            frozen threw TypeError
            non-extensible threw TypeError
            non-configurable threw TypeError
            configurable accessor [1,2]
            proxy [["a","b"],1,2]
            refusing proxy threw TypeError
            the class itself [true,1]
            changed prototype [2,2,["a","b"]]"#}))
    );
    // Plain has four public fields, and 21 objects. All but the first object take the cache.
    assert!(cached >= 80, "{cached} cached definitions");
}

/// Fields whose initializers need no environment share one function, which defines them in
/// the order of the source. Fields with a computed name or an initializer that needs an
/// environment (an arrow that captures `this`, `super`, `new.target`) keep their own.
#[test]
fn fields_without_an_environment_share_one_initializer() {
    use crate::{
        Context, JsValue, Source,
        builtins::function::{ClassFieldDefinition, FieldInitializer, OrdinaryFunction},
    };

    let mut context = Context::default();
    let result = context
        .eval(Source::from_bytes(indoc! {r##"
            const out = [];
            const order = [];
            const t = (s) => (order.push(s), s);
            class Base { m() { return "base m"; } }
            class Mixed extends Base {
                a = t("a");
                #b = t("#b");
                c = 3;
                [t("key") + "d"] = t("d");
                e = this.#b + this.c;
                f = () => this.a;
                g = super.m();
                h = function () {};
                #i = class {};
                j = new.target;
                k = Mixed.s;
                static s = t("static");
                get b() { return this.#b; }
                get i() { return this.#i; }
            }
            order.push("defined");
            const o = new Mixed();
            out.push(order.join(","));
            out.push(Object.keys(o).join(","));
            out.push([o.a, o.b, o.c, o.keyd, o.e, o.f(), o.g, o.h.name, o.i.name, o.j, o.k].join(","));
            let seen;
            class Throws {
                a = 1;
                #b = 2;
                c = (seen = this, null).x;
                d = 4;
                #e = 5;
                static has(x) { return [#b in x, #e in x].join(","); }
            }
            try { new Throws(); } catch (e) { out.push(e.constructor.name + " " + Object.keys(seen).join(",") + " " + Throws.has(seen)); }
            let n = 0;
            for (let i = 0; i < 30; i++) { const x = new Mixed(); n += x.e === "#b3" ? 1 : 0; }
            out.push(n);
            out.join("\n");
        "##}))
        .unwrap();
    assert_eq!(
        result,
        JsValue::from(crate::js_string!(indoc! {r#"
            key,static,defined,a,#b,d
            a,c,keyd,e,f,g,h,j,k
            a,#b,3,d,#b3,a,base m,h,#i,,static
            TypeError a true,false
            30"#}))
    );

    let class = context.eval(Source::from_bytes("Mixed")).unwrap();
    let class = class.as_object().unwrap();
    let function = class.downcast_ref::<OrdinaryFunction>().unwrap();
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
    // a and #b; c; [key]d; e; f; g; h and #i; j; k.
    assert_eq!(
        kinds,
        [
            "run", "value", "function", "run", "function", "function", "run", "function", "run"
        ]
    );
}

/// `super` in the initializer of an instance field reads the prototype of the class's
/// prototype, as in its methods.
#[test]
fn super_in_an_instance_field_initializer_reads_the_parent_prototype() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class P { m() { return "parent"; } get g() { return 7; } }
            class C extends P {
                a = super.m();
                #b = (() => super.g)();
                c = eval("super.m()");
                get b() { return this.#b; }
            }
            class Base { x = super.toString === Object.prototype.toString; }
            const c = new C();
        "#}),
        TestAction::assert_eq("c.a", js_str!("parent")),
        TestAction::assert_eq("c.b", 7),
        TestAction::assert_eq("c.c", js_str!("parent")),
        TestAction::assert("new Base().x"),
    ]);
}

#[test]
fn class_fields_with_escaped_modifier_names() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                g\u0065t /*
                */ value = 1
                s\u0065t
                *items() { yield this.value }
                static \u0061sync
                ["next"] = 2
                stati\u{63}
                #private = 3
                read() { return this.#private }
            }
            const c = new C();
        "#}),
        TestAction::assert_eq(
            "Object.keys(c).join()",
            js_str!("get,value,set,next,static"),
        ),
        TestAction::assert_eq("Object.keys(C).join()", js_str!("async")),
        TestAction::assert_eq("c.items().next().value + c.next + c.read()", 6),
    ]);
}

#[test]
fn class_method_modifier_line_breaks() {
    run_test_actions([
        TestAction::run(indoc! {r#"
            class C {
                async
                *items() { yield 1 }
                static async
                () { return 2 }
                get
                value() { return 3 }
            }
            const c = new C();
        "#}),
        TestAction::assert_eq("Object.keys(c).join()", js_str!("async")),
        TestAction::assert_eq("c.items().next().value + C.async() + c.value", 6),
    ]);
}

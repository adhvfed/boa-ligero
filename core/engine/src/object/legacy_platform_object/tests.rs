//! Tests of legacy platform objects, run in every execution mode of the engine.

// The functions of a legacy platform object return a `JsResult`, whatever they do.
#![allow(clippy::unnecessary_wraps)]

use std::cell::Cell;

use boa_gc::{Finalize, Trace};

use crate::{
    Context, JsData, JsObject, JsResult, JsValue, NativeFunction, Source, interpreter, js_string,
    object::LegacyPlatformObjectType,
};

thread_local! {
    /// How often a named getter ran.
    static NAMED_CALLS: Cell<usize> = const { Cell::new(0) };
    /// How often the indexed setter ran.
    static SET_CALLS: Cell<usize> = const { Cell::new(0) };
    /// How often a lookup of an own property fell back to the ordinary operation.
    pub(super) static ORDINARY_LOOKUPS: Cell<usize> = const { Cell::new(0) };
    /// How often the indexed getter ran.
    static ITEM_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// A list of numbers, like a `NodeList` that has only indexed properties.
#[derive(Trace, Finalize)]
struct Items {
    #[unsafe_ignore_trace]
    items: Vec<i32>,
    writable: bool,
}

impl JsData for Items {
    fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
        Some(if self.writable { &CELLS } else { &ITEMS })
    }
}

/// Like [`Items`], but the getter runs a script function, which can read the list again.
#[derive(Trace, Finalize)]
struct Reentrant;

impl JsData for Reentrant {
    fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
        static REENTRANT: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
            .indexed(reentrant_item, |_, _| Ok(1))
            .indexed_setter(|this, _, _, context| {
                let function = context
                    .global_object()
                    .get(js_string!("reenterSet"), context)?;
                function
                    .as_callable()
                    .expect("a function")
                    .call(&this.clone().into(), &[], context)
                    .map(drop)
            });
        Some(&REENTRANT)
    }
}

/// A list with no items, whose getter first runs the script function `onget(index)` on the list.
#[derive(Trace, Finalize)]
struct Mutating;

impl JsData for Mutating {
    fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
        static MUTATING: LegacyPlatformObjectType = LegacyPlatformObjectType::new().indexed(
            |this, index, context| {
                ITEM_CALLS.with(|calls| calls.set(calls.get() + 1));
                let onget = context.global_object().get(js_string!("onget"), context)?;
                if let Some(onget) = onget.as_callable() {
                    onget.call(&this.clone().into(), &[index.into()], context)?;
                }
                Ok(None)
            },
            |_, _| Ok(0),
        );
        Some(&MUTATING)
    }
}

fn reentrant_item(this: &JsObject, _: u32, context: &mut Context) -> JsResult<Option<JsValue>> {
    let function = context
        .global_object()
        .get(js_string!("reenter"), context)?;
    function
        .as_callable()
        .expect("a function")
        .call(&this.clone().into(), &[], context)
        .map(Some)
}

fn item(this: &JsObject, index: u32, _: &mut Context) -> JsResult<Option<JsValue>> {
    ITEM_CALLS.with(|calls| calls.set(calls.get() + 1));
    let items = this.downcast_ref::<Items>().expect("an `Items` object");
    Ok(items.items.get(index as usize).map(|&n| JsValue::from(n)))
}

fn length(this: &JsObject, _: &mut Context) -> JsResult<u32> {
    let items = this.downcast_ref::<Items>().expect("an `Items` object");
    Ok(items.items.len() as u32)
}

static ITEMS: LegacyPlatformObjectType = LegacyPlatformObjectType::new().indexed(item, length);

/// Like [`ITEMS`], and a script can write the items.
static CELLS: LegacyPlatformObjectType = ITEMS.indexed_setter(set_item);

/// Stores a number. A missing item before `index` becomes 0. Then the function calls the script
/// function `onset(index, value)` if there is one, like an operation with `[CEReactions]` does.
fn set_item(this: &JsObject, index: u32, value: &JsValue, context: &mut Context) -> JsResult<()> {
    SET_CALLS.with(|calls| calls.set(calls.get() + 1));
    let number = value.to_i32(context)?;
    {
        let mut items = this.downcast_mut::<Items>().expect("an `Items` object");
        let index = index as usize;
        if items.items.len() <= index {
            items.items.resize(index + 1, 0);
        }
        items.items[index] = number;
    }
    let onset = context.global_object().get(js_string!("onset"), context)?;
    if let Some(onset) = onset.as_callable() {
        onset.call(
            &this.clone().into(),
            &[index.into(), value.clone()],
            context,
        )?;
    }
    Ok(())
}

fn numbers(value: &JsValue, context: &mut Context) -> JsResult<Vec<i32>> {
    let array = value.as_object().expect("an array");
    let len = array.length_of_array_like(context)?;
    (0..len)
        .map(|i| array.get(i, context)?.to_i32(context))
        .collect()
}

/// The functions that the test scripts use to make and change lists.
fn install(context: &mut Context) {
    let make = NativeFunction::from_fn_ptr(|_, args, context| {
        let prototype = args[0].as_object().expect("a prototype");
        let items = numbers(&args[1], context)?;
        let writable = args[2].to_boolean();
        let list = JsObject::new(context.root_shape(), prototype, Items { items, writable });
        Ok(list.upcast().into())
    });
    let set = NativeFunction::from_fn_ptr(|_, args, context| {
        let list = args[0].as_object().expect("a list");
        let items = numbers(&args[1], context)?;
        list.downcast_mut::<Items>().expect("an `Items`").items = items;
        Ok(JsValue::undefined())
    });
    let sets = NativeFunction::from_fn_ptr(|_, _, _| Ok(SET_CALLS.with(Cell::get).into()));
    context
        .register_global_callable(js_string!("__sets"), 0, sets)
        .unwrap();
    let calls = NativeFunction::from_fn_ptr(|_, _, _| Ok(ITEM_CALLS.with(Cell::get).into()));
    let len = NativeFunction::from_fn_ptr(|_, args, context| {
        let Some(list) = args[0].as_object().filter(|list| list.is::<Items>()) else {
            return Err(crate::JsNativeError::typ()
                .with_message("not a list")
                .into());
        };
        Ok(length(&list, context)?.into())
    });
    let mutating = NativeFunction::from_fn_ptr(|_, args, context| {
        let prototype = args[0].as_object().expect("a prototype");
        Ok(JsObject::new(context.root_shape(), prototype, Mutating)
            .upcast()
            .into())
    });
    context
        .register_global_callable(js_string!("__mutating"), 1, mutating)
        .unwrap();
    let reentrant = NativeFunction::from_fn_ptr(|_, args, context| {
        let prototype = args[0].as_object().expect("a prototype");
        let list = JsObject::new(context.root_shape(), prototype, Reentrant);
        Ok(list.upcast().into())
    });
    context
        .register_global_callable(js_string!("__reentrant"), 1, reentrant)
        .unwrap();
    context
        .register_global_callable(js_string!("__make"), 3, make)
        .unwrap();
    context
        .register_global_callable(js_string!("__set"), 2, set)
        .unwrap();
    context
        .register_global_callable(js_string!("__calls"), 0, calls)
        .unwrap();
    context
        .register_global_callable(js_string!("__length"), 1, len)
        .unwrap();
    install_bags(context);
    context
        .eval(Source::from_bytes(
            r#"
            var proto = {};
            Object.defineProperty(proto, 'length', {
                get() { return __length(this); }, configurable: true,
            });
            proto.item = function (i) { return this[i]; };
            proto[Symbol.iterator] = Array.prototype.values;
            function makeList() { return __make(proto, Array.prototype.slice.call(arguments), false); }
            function makeCells() { return __make(proto, Array.prototype.slice.call(arguments), true); }
            var $ = String;
            function row() { return Array.prototype.map.call(arguments, $).join(); }
            "#,
        ))
        .unwrap();
}

/// A context for each way of running code: the interpreter, the metered interpreter, and the
/// two tiers of the JIT, when it is built in.
fn contexts() -> Vec<(&'static str, Context)> {
    let mut all = Vec::new();
    let mut plain = interpreter();
    install(&mut plain);
    all.push(("interpreter", plain));

    let mut metered = interpreter();
    metered.set_instruction_budget(usize::MAX / 2);
    install(&mut metered);
    all.push(("metered", metered));

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    for (name, optimizing) in [("baseline", false), ("optimizing", true)] {
        let mut context = Context::builder().jit(true).build().unwrap();
        crate::jit::configure_for_tests(&mut context, optimizing);
        install(&mut context);
        all.push((name, context));
    }
    all
}

/// Runs `source` in every mode. It must evaluate to the string `expected` in all of them.
#[track_caller]
fn check(source: &str, expected: &str) {
    for (mode, mut context) in contexts() {
        let result = context
            .eval(Source::from_bytes(source))
            .unwrap_or_else(|error| panic!("{mode}: {error}"));
        let result = result
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped();
        assert_eq!(result, expected, "{mode}");
    }
}

#[test]
fn indexed_reads_in_warm_sites() {
    check(
        r#"
        var out = [];
        var list = makeList(10, 20, 30);
        function byIndex(l, i) { return l[i]; }
        function first(l) { return l[0]; }
        function size(l) { return l.length; }
        function method(l) { return l.item(1); }
        function missing(l) { return l.nothing; }
        for (var round = 0; round < 300; round++) {
            var a = first(list), b = byIndex(list, round % 4), c = size(list);
            var d = method(list), e = byIndex(list, '2'), f = byIndex(list, 1.0);
            var g = byIndex(list, -1), h = missing(list), j = byIndex(list, 'x');
            if (round == 299) out.push([a, b, c, d, e, f, g, h, j].map($).join());
        }
        out.join(';');
        "#,
        "10,undefined,3,20,30,20,undefined,undefined,undefined",
    );
}

#[test]
fn items_change_between_reads_of_a_warm_site() {
    check(
        r#"
        var out = [];
        var list = makeList(1, 2, 3);
        function first(l) { return l[0]; }
        for (var i = 0; i < 300; i++) first(list);
        __set(list, [7]);
        out.push($(first(list)));
        __set(list, []);
        out.push($(first(list)));
        proto[0] = 'P';
        out.push($(first(list)));
        __set(list, [9]);
        out.push($(first(list)));
        delete proto[0];
        __set(list, []);
        out.push($(first(list)));
        // An ordinary object and a list share the shape of the receiver.
        var plain = Object.create(proto);
        plain[0] = 'own';
        for (var i = 0; i < 300; i++) first(plain);
        __set(list, [5]);
        out.push(row(first(list), first(plain), first(makeList(6))));
        out.join(';');
        "#,
        "7;undefined;P;9;undefined;5,own,6",
    );
}

#[test]
fn a_string_key_never_runs_the_indexed_getter() {
    check(
        r#"
        var list = makeList(1, 2, 3);
        list.expando = 1;
        function read(l) { return l.expando + l.item.length + l.length; }
        var before = __calls();
        for (var i = 0; i < 300; i++) read(list);
        var out = [read(list), list.hasOwnProperty('expando'), 'expando' in list];
        out.push(__calls() - before);
        out.join();
        "#,
        "5,true,true,0",
    );
}

#[test]
fn descriptors_define_delete_and_set() {
    check(
        r#"
        'use strict';
        var out = [];
        var list = makeList(10, 20);
        var d = Object.getOwnPropertyDescriptor(list, 1);
        out.push(row(d.value, d.writable, d.enumerable, d.configurable));
        out.push(row(Object.getOwnPropertyDescriptor(list, 2)));
        function threw(f) { try { f(); return 'ok'; } catch (e) { return e.constructor.name; } }
        out.push(threw(() => Object.defineProperty(list, 0, { value: 1 })));
        out.push(row(Reflect.defineProperty(list, 0, { value: 1 }),
                     Reflect.defineProperty(list, 5, { value: 1 }),
                     Reflect.defineProperty(list, 0, { get() {} })));
        out.push(threw(() => { list[0] = 5; }));
        out.push(threw(() => { list[5] = 5; }));
        out.push(row(Reflect.set(list, 0, 5), Reflect.set(list, 7, 5)));
        out.push(threw(() => { delete list[0]; }));
        out.push(row(delete list[7], Reflect.deleteProperty(list, 1)));
        out.push(row(Reflect.preventExtensions(list), Object.isExtensible(list)));
        out.push(threw(() => Object.preventExtensions(list)));
        out.push(threw(() => Object.freeze(list)));
        out.push(threw(() => Object.seal(list)));
        out.push(row(list[0], list[1]));
        out.join(';');
        "#,
        "20,false,true,true;undefined;TypeError;false,false,false;TypeError;TypeError;false,false;TypeError;true,false;false,true;TypeError;TypeError;TypeError;10,20",
    );
}

#[test]
fn own_keys_are_indices_then_strings_then_symbols() {
    check(
        r#"
        var list = makeList(5, 6, 7);
        var sym = Symbol('s');
        list.b = 1;
        list[sym] = 2;
        list.a = 3;
        var keys = Reflect.ownKeys(list).map($);
        keys.push(Object.keys(list).join('|'));
        keys.push(JSON.stringify(list));
        keys.push(JSON.stringify(Object.assign({}, list)));
        var spread = { ...list };
        keys.push(Object.keys(spread).join('|'));
        var seen = [];
        for (var k in list) seen.push(k);
        keys.push(seen.join('|'));
        keys.push(Object.entries(list).join('|'));
        keys.join(' ');
        "#,
        "0 1 2 b a Symbol(s) 0|1|2|b|a {\"0\":5,\"1\":6,\"2\":7,\"b\":1,\"a\":3} {\"0\":5,\"1\":6,\"2\":7,\"b\":1,\"a\":3} 0|1|2|b|a 0|1|2|b|a|item 0,5|1,6|2,7|b,1|a,3",
    );
}

#[test]
fn array_helpers_and_iteration() {
    check(
        r#"
        var list = makeList(3, 1, 2);
        var out = [];
        out.push(Array.from(list).join());
        out.push([...list].join());
        var sum = 0;
        for (var v of list) sum += v;
        out.push(sum);
        out.push(Array.prototype.map.call(list, x => x * 2).join());
        out.push(row(Array.prototype.indexOf.call(list, 2), Array.prototype.includes.call(list, 1)));
        out.push(Array.prototype.slice.call(list, 1).join());
        out.push(row(0 in list, 3 in list, '1' in list, -1 in list));
        out.push(row(list.hasOwnProperty(0), list.hasOwnProperty(3), Object.hasOwn(list, 2)));
        out.push(Object.prototype.propertyIsEnumerable.call(list, 1));
        out.join(';');
        "#,
        "3,1,2;3,1,2;6;6,2,4;2,true;1,2;true,false,true,false;true,false,true;true",
    );
}

#[test]
fn a_list_as_prototype_target_and_with_reflect() {
    check(
        r#"
        var list = makeList(4, 5);
        var child = Object.create(list);
        var out = [row(child[0], child[1], child[2], 0 in child, child.hasOwnProperty(0))];
        child[0] = 'shadow';
        out.push(row(child[0], list[0], child.hasOwnProperty(0)));
        out.push(row(Reflect.get(list, 1, { other: true }), Reflect.has(list, 0)));
        var proxy = new Proxy(list, {});
        out.push(row(proxy[0], proxy[1], proxy.item(1), 1 in proxy, Object.keys(proxy).join('|')));
        var logged = [];
        var traced = new Proxy(list, {
            get(t, k, r) { logged.push(String(k)); return Reflect.get(t, k, r); },
        });
        out.push(row(traced[1], logged.join('/')));
        var getter = { get x() { return this[0]; } };
        Object.setPrototypeOf(getter, list);
        out.push(getter.x);
        out.join(';');
        "#,
        "4,5,undefined,true,false;4,4,false;5,true;4,5,5,true,0|1;5,1;4",
    );
}

#[test]
fn a_getter_that_runs_script_can_change_the_list() {
    check(
        r#"
        var list = makeList(1, 2, 3);
        var other = makeList(8, 9);
        Object.defineProperty(list, 'x', {
            get() { __set(list, [100]); Object.setPrototypeOf(list, null); return 'x'; },
            configurable: true,
        });
        var out = [list[1], list.x, list[0], list[1], list.length, list.item];
        out.map($).join();
        "#,
        "2,x,100,undefined,undefined,undefined",
    );
}

#[test]
fn deep_recursion_through_the_getter_is_a_range_error() {
    check(
        r#"
        var list = __reentrant(proto);
        function reenter() { return this[0]; }
        var result = 'no error';
        try { list[0]; } catch (e) { result = e.constructor.name; }
        result;
        "#,
        "RangeError",
    );
}

#[test]
fn replacing_the_prototype_of_a_warm_receiver() {
    check(
        r#"
        var list = makeList(1, 2);
        var other = { length: 'other', item: 'x' };
        function read(l) { return row(l.length, typeof l.item, l[0]); }
        var out = [];
        for (var i = 0; i < 300; i++) read(list);
        out.push(read(list));
        Object.setPrototypeOf(list, other);
        out.push(read(list));
        Object.setPrototypeOf(list, proto);
        out.push(read(list));
        proto.item = 5;
        out.push(read(list));
        out.join(';');
        "#,
        "2,function,1;other,string,1;2,function,1;2,number,1",
    );
}

#[test]
fn warm_reads_of_names_skip_the_internal_methods() {
    for (mode, mut context) in contexts() {
        let result = context
            .eval(Source::from_bytes(
                r#"
                var list = makeList(1, 2, 3);
                list.expando = 7;
                function own(l) { return l.expando; }
                function inherited(l) { return l.item; }
                function call(l) { return l.item(1); }
                var sum = 0;
                for (var i = 0; i < 20; i++) { own(list); inherited(list); call(list); }
                "#,
            ))
            .map(|_| ORDINARY_LOOKUPS.with(Cell::get));
        let warm = result.unwrap_or_else(|error| panic!("{mode}: {error}"));
        context
            .eval(Source::from_bytes(
                r#"for (var i = 0; i < 1000; i++) { own(list); inherited(list); call(list); }"#,
            ))
            .unwrap();
        let after = ORDINARY_LOOKUPS.with(Cell::get);
        assert_eq!(
            after, warm,
            "{mode}: warm reads called the ordinary operation"
        );
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if let Some(stats) = context.jit_stats() {
            assert!(stats.native_entries > 0, "{mode}: no native code ran");
            assert!(
                mode != "optimizing" || stats.optimizing.entries > 0,
                "{mode}: the optimizing tier did not run"
            );
        }
    }
}

#[test]
fn indexed_writes_reach_the_setter() {
    check(
        r#"
        var out = [];
        var cells = makeCells(1, 2, 3);
        function write(l, i, v) { l[i] = v; return v; }
        for (var i = 0; i < 300; i++) write(cells, i % 3, i);
        out.push(row(cells[0], cells[1], cells[2]));
        write(cells, 5, 50);
        out.push(row(cells[3], cells[4], cells[5], cells.length));
        write(cells, '1', '77');
        write(cells, 2.0, 88);
        write(cells, 0, 99.7);
        out.push(row(cells[0], cells[1], cells[2]));
        out.push(cells.item(5));
        var d = Object.getOwnPropertyDescriptor(cells, 0);
        out.push(row(d.value, d.writable, d.enumerable, d.configurable));
        out.join(';');
        "#,
        "297,298,299;0,0,50,6;99,77,88;50;99,true,true,true",
    );
}

#[test]
fn write_sites_that_saw_plain_objects_still_reach_the_setter() {
    check(
        r#"
        var out = [];
        function write(l, i, v) { l[i] = v; }
        function readBack(l) { return l[0]; }
        var plain = Object.create(proto);
        for (var i = 0; i < 300; i++) { write(plain, 0, i); readBack(plain); }
        var cells = makeCells(1);
        var before = __sets();
        write(cells, 0, 5);
        out.push(row(readBack(cells), readBack(plain), __sets() - before));
        for (var i = 0; i < 300; i++) { write(cells, 0, i); write(plain, 0, -i); }
        out.push(row(readBack(cells), readBack(plain), __sets() - before));
        out.join(';');
        "#,
        "5,299,1;299,-299,301",
    );
}

#[test]
fn define_and_set_with_other_receivers() {
    check(
        r#"
        var out = [];
        var cells = makeCells(1, 2);
        function threw(f) { try { f(); return 'ok'; } catch (e) { return e.constructor.name; } }
        out.push(row(Reflect.defineProperty(cells, 0, { value: 10 }),
                     Reflect.defineProperty(cells, 4, { value: 40 }),
                     Reflect.defineProperty(cells, 1, { value: 20, writable: false })));
        out.push(row(cells[0], cells[1], cells[4], cells.length));
        out.push(row(Reflect.defineProperty(cells, 0, { get() {} }),
                     Reflect.defineProperty(cells, 0, { enumerable: true }),
                     Reflect.defineProperty(cells, 0, {})));
        out.push(threw(() => Object.defineProperty(cells, 0, { get() {} })));
        var other = {};
        out.push(row(Reflect.set(cells, 0, 5, other), other[0], cells[0]));
        var frozen = Object.freeze({});
        out.push(row(Reflect.set(cells, 0, 5, frozen), frozen[0]));
        out.push(row(Reflect.set(cells, 0, 5, 1), Reflect.set(cells, 0, 6, cells), cells[0]));
        var child = Object.create(cells);
        child[1] = 'x';
        out.push(row(child.hasOwnProperty(1), cells[1]));
        out.push(row(Object.assign(cells, [7, 8, 9]) === cells, cells[0], cells[1], cells[2]));
        out.push(row(delete cells[0], Reflect.deleteProperty(cells, 99)));
        out.join(';');
        "#,
        "true,true,true;10,20,40,5;false,false,false;TypeError;true,5,10;false,undefined;false,true,6;true,20;true,7,8,9;false,true",
    );
}

#[test]
fn the_setter_can_run_script_that_changes_the_object() {
    check(
        r#"
        var out = [];
        var cells = makeCells(1, 2, 3);
        function write(l, i, v) { l[i] = v; }
        var calls = [];
        // The value conversion changes the list and the prototype before the item is stored.
        write(cells, 0, { valueOf() { __set(cells, [9, 9, 9, 9, 9]); Object.setPrototypeOf(cells, null); return 42; } });
        out.push(row(cells[0], cells[4], cells.length, cells.item));
        // A callback after the store replaces the prototype and the items.
        var cells2 = makeCells(1);
        for (var i = 0; i < 200; i++) write(cells2, 0, i);
        var proto2 = { length: 'p2', item: 'p2item' };
        onset = function (index, value) {
            Object.setPrototypeOf(this, proto2);
            __set(this, [value + 1000]);
            calls.push(index);
        };
        write(cells2, 0, 5);
        out.push(row(cells2[0], cells2.length, cells2.item, calls.join('/')));
        write(cells2, 3, 6);
        out.push(row(cells2[0], cells2[3], calls.join('/')));
        // The callback throws: the exception reaches the writer, and the item is stored.
        onset = function () { throw new RangeError('from the callback'); };
        var err;
        try { write(cells2, 1, 77); } catch (e) { err = e.message; }
        out.push(row(err, cells2[1]));
        // The value conversion throws before anything is stored.
        onset = undefined;
        try { write(cells2, 1, { valueOf() { throw new TypeError('conv'); } }); } catch (e) { err = e.message; }
        out.push(row(err, cells2[1]));
        out.join(';');
        "#,
        "42,9,undefined,undefined;1005,p2,p2item,0;1006,undefined,0/3;from the callback,77;conv,77",
    );
}

#[test]
fn deep_recursion_through_the_setter_is_a_range_error() {
    check(
        r#"
        var list = __reentrant(proto);
        function reenterSet() { this[0] = 1; }
        var result = 'no error';
        try { list[0] = 1; } catch (e) { result = e.constructor.name; }
        result;
        "#,
        "RangeError",
    );
}

#[test]
#[should_panic(expected = "an indexed setter needs an indexed getter")]
fn a_setter_without_a_getter_does_not_compile_in_a_static() {
    let _ = LegacyPlatformObjectType::new().indexed_setter(|_, _, _, _| Ok(()));
}

// ---------------------------------------------------------------------------------------------
// Named properties
// ---------------------------------------------------------------------------------------------

/// Which interface a [`Bag`] stands for.
#[derive(Clone, Copy)]
enum Kind {
    /// `DOMStringMap`: named getter, setter and deleter, `[LegacyOverrideBuiltIns]`.
    Dataset,
    /// `Storage`: named getter, setter and deleter.
    Storage,
    /// `HTMLFormElement`: indexed and named getters, both flags, an unforgeable name.
    Form,
    /// `HTMLCollection`: indexed and named getters, unenumerable names.
    Collection,
    /// `HTMLOptionsCollection`: a collection with an indexed setter.
    Options,
    /// `HTMLFormControlsCollection`: a collection whose named getter is another one.
    Controls,
    /// `HTMLAllCollection`: a collection with `[[IsHTMLDDA]]`.
    All,
    /// A `Dataset` whose type was made at run time and leaked, not a `static`.
    Leaked,
    /// An indexed getter, a named setter, and no indexed setter.
    IndexedReadNamedWrite,
    /// `Document`: named getter, `[LegacyOverrideBuiltIns]`, an unforgeable name.
    Document,
}

/// An object with named properties, and indexed ones for some kinds.
#[derive(Trace, Finalize)]
struct Bag {
    #[unsafe_ignore_trace]
    kind: Kind,
    #[unsafe_ignore_trace]
    indexed: Vec<i32>,
    #[unsafe_ignore_trace]
    named: Vec<(String, i32)>,
}

static DATASET: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .named(bag_get, bag_names)
    .named_setter(bag_set)
    .named_deleter(bag_delete)
    .legacy_override_builtins();

static STORAGE: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .named(bag_get, bag_names)
    .named_setter(bag_set)
    .named_deleter(bag_delete);

static FORM: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .indexed(bag_item, bag_length)
    .named(bag_get, bag_names)
    .legacy_override_builtins()
    .legacy_unenumerable_named_properties()
    .unforgeable_names(&["location"]);

static COLLECTION: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .indexed(bag_item, bag_length)
    .named(bag_get, bag_names)
    .legacy_unenumerable_named_properties();

static OPTIONS: LegacyPlatformObjectType = COLLECTION.indexed_setter(bag_set_item);

static CONTROLS: LegacyPlatformObjectType = COLLECTION.named(bag_get_prefixed, bag_names);

static ALL: LegacyPlatformObjectType = COLLECTION.html_dda();

static INDEXED_READ_NAMED_WRITE: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .indexed(bag_item, bag_length)
    .named(bag_get, bag_names)
    .named_setter(bag_set);

/// A copy of [`DATASET`] in memory from `Box::leak`.
fn leaked_dataset() -> &'static LegacyPlatformObjectType {
    static LEAKED: std::sync::OnceLock<&'static LegacyPlatformObjectType> =
        std::sync::OnceLock::new();
    LEAKED.get_or_init(|| Box::leak(Box::new(DATASET)))
}

static DOCUMENT: LegacyPlatformObjectType = LegacyPlatformObjectType::new()
    .named(bag_get, bag_names)
    .legacy_override_builtins()
    .unforgeable_names(&["location"]);

impl JsData for Bag {
    fn legacy_platform_object_type(&self) -> Option<&'static LegacyPlatformObjectType> {
        Some(match self.kind {
            Kind::Dataset => &DATASET,
            Kind::Storage => &STORAGE,
            Kind::Form => &FORM,
            Kind::Collection => &COLLECTION,
            Kind::Options => &OPTIONS,
            Kind::Controls => &CONTROLS,
            Kind::All => &ALL,
            Kind::Leaked => leaked_dataset(),
            Kind::IndexedReadNamedWrite => &INDEXED_READ_NAMED_WRITE,
            Kind::Document => &DOCUMENT,
        })
    }
}

fn bag(this: &JsObject) -> crate::object::Ref<'_, Bag> {
    this.downcast_ref::<Bag>().expect("a `Bag` object")
}

fn bag_get(this: &JsObject, name: &crate::JsString, _: &mut Context) -> JsResult<Option<JsValue>> {
    NAMED_CALLS.with(|calls| calls.set(calls.get() + 1));
    let name = name.to_std_string_escaped();
    Ok(bag(this)
        .named
        .iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|&(_, value)| JsValue::from(value)))
}

/// The named getter of [`Kind::Controls`]: values are one more than the stored number.
fn bag_get_prefixed(
    this: &JsObject,
    name: &crate::JsString,
    context: &mut Context,
) -> JsResult<Option<JsValue>> {
    Ok(bag_get(this, name, context)?.map(|value| JsValue::from(value.as_i32().unwrap_or(0) + 1)))
}

fn bag_names(this: &JsObject, _: &mut Context) -> JsResult<Vec<crate::JsString>> {
    Ok(bag(this)
        .named
        .iter()
        .map(|(name, _)| crate::JsString::from(name.as_str()))
        .collect())
}

fn bag_set(
    this: &JsObject,
    name: &crate::JsString,
    value: &JsValue,
    context: &mut Context,
) -> JsResult<()> {
    let number = value.to_i32(context)?;
    let name = name.to_std_string_escaped();
    {
        let mut bag = this.downcast_mut::<Bag>().expect("a `Bag` object");
        match bag
            .named
            .iter_mut()
            .find(|(candidate, _)| *candidate == name)
        {
            Some(entry) => entry.1 = number,
            None => bag.named.push((name, number)),
        }
    }
    // The embedder says that the object may have names, before any script can see it.
    this.set_may_have_named_properties(true);
    Ok(())
}

fn bag_delete(this: &JsObject, name: &crate::JsString, _: &mut Context) -> JsResult<bool> {
    let name = name.to_std_string_escaped();
    if name.starts_with("locked") {
        return Ok(false);
    }
    let empty = {
        let mut bag = this.downcast_mut::<Bag>().expect("a `Bag` object");
        bag.named.retain(|(candidate, _)| *candidate != name);
        bag.named.is_empty()
    };
    this.set_may_have_named_properties(!empty);
    Ok(true)
}

fn bag_item(this: &JsObject, index: u32, _: &mut Context) -> JsResult<Option<JsValue>> {
    Ok(bag(this)
        .indexed
        .get(index as usize)
        .map(|&value| JsValue::from(value)))
}

fn bag_length(this: &JsObject, _: &mut Context) -> JsResult<u32> {
    Ok(bag(this).indexed.len() as u32)
}

fn bag_set_item(
    this: &JsObject,
    index: u32,
    value: &JsValue,
    context: &mut Context,
) -> JsResult<()> {
    let number = value.to_i32(context)?;
    let mut bag = this.downcast_mut::<Bag>().expect("a `Bag` object");
    let index = index as usize;
    if bag.indexed.len() <= index {
        bag.indexed.resize(index + 1, 0);
    }
    bag.indexed[index] = number;
    Ok(())
}

/// Natives that make bags and change them the way the embedder does, with no script write.
fn install_bags(context: &mut Context) {
    let make = NativeFunction::from_fn_ptr(|_, args, context| {
        let kind = match args[0].to_string(context)?.to_std_string_escaped().as_str() {
            "dataset" => Kind::Dataset,
            "storage" => Kind::Storage,
            "form" => Kind::Form,
            "collection" => Kind::Collection,
            "options" => Kind::Options,
            "controls" => Kind::Controls,
            "all" => Kind::All,
            "leaked" => Kind::Leaked,
            "weird" => Kind::IndexedReadNamedWrite,
            "document" => Kind::Document,
            other => panic!("unknown kind {other}"),
        };
        let prototype = args[1].as_object().expect("a prototype");
        let indexed = numbers(&args[2], context)?;
        let bag = Bag {
            kind,
            indexed,
            named: Vec::new(),
        };
        Ok(JsObject::new(context.root_shape(), prototype, bag)
            .upcast()
            .into())
    });
    let put = NativeFunction::from_fn_ptr(|_, args, context| {
        let object = args[0].as_object().expect("a bag");
        let name = args[1].to_string(context)?.to_std_string_escaped();
        let value = args[2].to_i32(context)?;
        let mut bag = object.downcast_mut::<Bag>().expect("a `Bag`");
        match bag
            .named
            .iter_mut()
            .find(|(candidate, _)| *candidate == name)
        {
            Some(entry) => entry.1 = value,
            None => bag.named.push((name, value)),
        }
        Ok(JsValue::undefined())
    });
    let drop_name = NativeFunction::from_fn_ptr(|_, args, context| {
        let object = args[0].as_object().expect("a bag");
        let name = args[1].to_string(context)?.to_std_string_escaped();
        object
            .downcast_mut::<Bag>()
            .expect("a `Bag`")
            .named
            .retain(|(candidate, _)| *candidate != name);
        Ok(JsValue::undefined())
    });
    let named_calls = NativeFunction::from_fn_ptr(|_, _, _| Ok(NAMED_CALLS.with(Cell::get).into()));
    // Like `__put` and `__drop`, and the embedder's duty about the claim is done.
    let model_put = NativeFunction::from_fn_ptr(|_, args, context| {
        let object = args[0].as_object().expect("a bag");
        let name = args[1].to_string(context)?.to_std_string_escaped();
        let value = args[2].to_i32(context)?;
        {
            let mut bag = object.downcast_mut::<Bag>().expect("a `Bag`");
            match bag
                .named
                .iter_mut()
                .find(|(candidate, _)| *candidate == name)
            {
                Some(entry) => entry.1 = value,
                None => bag.named.push((name, value)),
            }
        }
        object.set_may_have_named_properties(true);
        Ok(JsValue::undefined())
    });
    let model_drop = NativeFunction::from_fn_ptr(|_, args, context| {
        let object = args[0].as_object().expect("a bag");
        let name = args[1].to_string(context)?.to_std_string_escaped();
        let empty = {
            let mut bag = object.downcast_mut::<Bag>().expect("a `Bag`");
            bag.named.retain(|(candidate, _)| *candidate != name);
            bag.named.is_empty()
        };
        object.set_may_have_named_properties(!empty);
        Ok(JsValue::undefined())
    });
    let set_items = NativeFunction::from_fn_ptr(|_, args, context| {
        let object = args[0].as_object().expect("a bag");
        let items = numbers(&args[1], context)?;
        object.downcast_mut::<Bag>().expect("a `Bag`").indexed = items;
        Ok(JsValue::undefined())
    });
    let collect = NativeFunction::from_fn_ptr(|_, _, _| {
        boa_gc::force_collect();
        Ok(JsValue::undefined())
    });
    let claim = NativeFunction::from_fn_ptr(|_, args, _| {
        args[0]
            .as_object()
            .expect("a bag")
            .set_may_have_named_properties(args[1].to_boolean());
        Ok(JsValue::undefined())
    });
    for (name, length, function) in [
        ("__collect", 0, collect),
        ("__claim", 2, claim),
        ("__mput", 3, model_put),
        ("__mdrop", 2, model_drop),
        ("__bagItems", 2, set_items),
        ("__bag", 3, make),
        ("__put", 3, put),
        ("__drop", 2, drop_name),
        ("__namedCalls", 0, named_calls),
    ] {
        context
            .register_global_callable(crate::JsString::from(name), length, function)
            .unwrap();
    }
    context
        .eval(Source::from_bytes(
            r#"
            var bproto = {};
            Object.defineProperty(bproto, 'title', { get() { return 'proto title'; }, configurable: true });
            bproto.action = 'proto action';
            bproto.method = function () { return 'proto method'; };
            function makeBag(kind) { return __bag(kind, bproto, Array.prototype.slice.call(arguments, 1)); }
            "#,
        ))
        .unwrap();
}

#[test]
fn names_that_appear_and_disappear_at_a_warm_site_with_override_builtins() {
    check(
        r#"
        var out = [];
        function threw(f) { try { return String(f()); } catch (e) { return e.constructor.name; } }
        var ds = makeBag('dataset');
        function readFoo(d) { return d.foo; }
        function readAction(d) { return d.action; }
        function readTitle(d) { return d.title; }
        function callMethod(d) { return d.method(); }
        for (var i = 0; i < 300; i++) { readFoo(ds); readAction(ds); readTitle(ds); callMethod(ds); }
        out.push(row(readFoo(ds), readAction(ds), readTitle(ds), callMethod(ds)));
        __put(ds, 'foo', 1); __put(ds, 'action', 9); __put(ds, 'title', 7); __put(ds, 'method', 5);
        out.push(row(readFoo(ds), readAction(ds), readTitle(ds), threw(() => callMethod(ds))));
        for (var n of ['foo', 'action', 'title', 'method']) __drop(ds, n);
        out.push(row(readFoo(ds), readAction(ds), readTitle(ds), callMethod(ds)));
        // An own property is visible before a name of the same text, and the name shows after it goes.
        // A type with a named setter cannot get such an own property, but a document can.
        var doc = makeBag('document');
        for (var i = 0; i < 300; i++) readAction(doc);
        Object.defineProperty(doc, 'action', { value: 'own', configurable: true });
        __put(doc, 'action', 9);
        var before = readAction(doc);
        out.push(row(before, delete doc.action, readAction(doc)));
        out.join(';');
        "#,
        "undefined,proto action,proto title,proto method;1,9,7,TypeError;undefined,proto action,proto title,proto method;own,true,9",
    );
}

#[test]
fn names_that_appear_and_disappear_at_a_warm_site_without_override_builtins() {
    check(
        r#"
        var out = [];
        var st = makeBag('storage');
        function readZ(s) { return s.zzz; }
        function readAction(s) { return s.action; }
        function callMethod(s) { return s.method(); }
        for (var i = 0; i < 300; i++) { readZ(st); readAction(st); callMethod(st); }
        out.push(row(readZ(st), readAction(st), callMethod(st)));
        __put(st, 'zzz', 1); __put(st, 'action', 2); __put(st, 'method', 3);
        // The prototype chain wins over a name, so `action` and `method` still come from it.
        out.push(row(readZ(st), readAction(st), callMethod(st)));
        bproto.zzz = 'P';
        out.push(readZ(st));
        delete bproto.zzz;
        out.push(readZ(st));
        __drop(st, 'zzz');
        out.push($(readZ(st)));
        // A child object has the same lookups through the prototype.
        var child = Object.create(st);
        __put(st, 'zzz', 4);
        out.push(row(readZ(child), readAction(child)));
        out.join(';');
        "#,
        "undefined,proto action,proto method;1,proto action,proto method;P;1;undefined;4,proto action",
    );
}

#[test]
fn descriptors_of_named_properties_follow_the_declaration() {
    check(
        r#"
        var out = [];
        function desc(o, k) {
            var d = Object.getOwnPropertyDescriptor(o, k);
            return d ? row(d.value, d.writable, d.enumerable, d.configurable) : 'none';
        }
        for (var kind of ['dataset', 'storage', 'form', 'collection', 'document']) {
            var o = makeBag(kind);
            __put(o, 'n', 2);
            out.push(kind + ':' + desc(o, 'n') + '/' + desc(o, 'missing'));
        }
        out.join(';');
        "#,
        "dataset:2,true,true,true/none;storage:2,true,true,true/none;form:2,false,false,true/none;collection:2,false,false,true/none;document:2,false,true,true/none",
    );
}

#[test]
fn defining_and_setting_named_properties() {
    check(
        r#"
        var out = [];
        var ds = makeBag('dataset');
        out.push(row(Reflect.defineProperty(ds, 'b', { value: 5 }),
                     Reflect.defineProperty(ds, 'b', { get() {} }),
                     Reflect.defineProperty(ds, 'c', {}),
                     ds.b, ds.hasOwnProperty('b')));
        ds.d = '12';
        ds['e'] = 3.9;
        out.push(row(ds.d, ds.e, Object.keys(ds).join('|')));
        out.push(row(Reflect.set(ds, 'f', 1), Reflect.set(ds, 'f', 2, {}), ds.f));
        // A document has a named getter only: a supported name cannot be defined, any other can.
        var doc = makeBag('document');
        __put(doc, 'n', 2);
        out.push(row(Reflect.defineProperty(doc, 'n', { value: 5 }),
                     Reflect.defineProperty(doc, 'fresh', { value: 1 }),
                     doc.n, doc.fresh, Reflect.set(doc, 'n', 7), doc.n));
        // The unforgeable name never answers for a named property.
        __put(doc, 'location', 3);
        var named = doc.location;
        out.push(row(named, Reflect.defineProperty(doc, 'location', { value: 'L', configurable: true }), doc.location));
        // A collection: no setter, so a supported name is read-only and other names are ordinary.
        var col = makeBag('collection');
        __put(col, 'n', 2);
        out.push(row(Reflect.defineProperty(col, 'n', { value: 1 }), Reflect.set(col, 'n', 5), col.n,
                     Reflect.set(col, 'fresh', 5), col.fresh));
        out.join(';');
        "#,
        "true,false,false,5,true;12,3,b|d|e;true,true,1;false,true,2,1,false,2;3,true,L;false,false,2,true,5",
    );
}

#[test]
fn deleting_named_properties() {
    check(
        r#"
        var out = [];
        var ds = makeBag('dataset');
        __put(ds, 'a', 1); __put(ds, 'locked1', 2);
        out.push(row(delete ds.a, ds.a, Reflect.deleteProperty(ds, 'locked1'), ds.locked1, delete ds.nothing));
        var col = makeBag('collection', 1);
        __put(col, 'n', 2);
        col.exp = 1;
        out.push(row(Reflect.deleteProperty(col, 'n'), col.n, delete col.exp, col.exp, delete col[0], delete col[5]));
        // An own property of the same name goes first.
        var doc = makeBag('document');
        doc.myown = 1;
        __put(doc, 'myown', 5);
        out.push(row(doc.myown, delete doc.myown, doc.myown));
        var ds2 = makeBag('dataset');
        __put(ds2, '7', 1);
        out.push(row(ds2[7], ds2['7'], 7 in ds2, Object.keys(ds2).join('|'), delete ds2[7], ds2[7]));
        ds2[3] = 4;
        out.push(row(ds2[3], '3' in ds2));
        out.join(';');
        "#,
        "true,undefined,false,2,true;false,2,true,undefined,false,true;1,true,5;1,1,true,7,true,undefined;4,true",
    );
}

#[test]
fn own_keys_list_indices_names_strings_and_symbols() {
    check(
        r#"
        var out = [];
        var sym = Symbol('s');
        var col = makeBag('collection', 5, 6);
        __put(col, 'n', 1); __put(col, 'action', 2); __put(col, 'm', 3); __put(col, '7', 4);
        col.e = 1; col[sym] = 1;
        out.push(Reflect.ownKeys(col).map($).join(','));
        out.push(Object.keys(col).join(','));
        out.push(Object.getOwnPropertyNames(col).join(','));
        out.push(row(col[7], '7' in col, col.hasOwnProperty('7'), col.action, col.hasOwnProperty('action')));
        out.push(JSON.stringify(col));
        var seen = [];
        for (var k in col) seen.push(k);
        out.push(seen.join(','));
        var ds = makeBag('dataset');
        __put(ds, 'x', 1); __put(ds, 'action', 2);
        ds.own = 1;
        out.push(Reflect.ownKeys(ds).join(','));
        out.join(';');
        "#,
        "0,1,n,m,e,Symbol(s);0,1,e;0,1,n,m,e;undefined,false,false,proto action,false;{\"0\":5,\"1\":6,\"e\":1};0,1,e,action,method;x,action,own",
    );
}

#[test]
fn a_prototype_that_is_a_proxy_sees_the_visibility_lookups() {
    check(
        r#"
        var log = [];
        var traced = new Proxy(bproto, {
            getOwnPropertyDescriptor(t, k) { log.push('gopd ' + String(k)); return Reflect.getOwnPropertyDescriptor(t, k); },
            getPrototypeOf(t) { log.push('gpo'); return Reflect.getPrototypeOf(t); },
        });
        var st = makeBag('storage');
        Object.setPrototypeOf(st, traced);
        __put(st, 'q', 1);
        log.length = 0;
        var value = st.q;
        row(value, log.join('/'));
        "#,
        "1,gopd q/gpo",
    );
}

#[test]
fn a_child_sets_and_reads_through_a_bag_prototype() {
    check(
        r#"
        var ds = makeBag('dataset');
        __put(ds, 'foo', 1);
        var child = Object.create(ds);
        var out = [row(child.foo, child.hasOwnProperty('foo'))];
        child.foo = 5;
        out.push(row(child.foo, child.hasOwnProperty('foo'), ds.foo));
        out.join(';');
        "#,
        "1,false;5,true,1",
    );
}

#[test]
fn a_setter_that_converts_with_script_can_change_the_object() {
    check(
        r#"
        var ds = makeBag('dataset');
        ds.x = { valueOf() { __put(ds, 'y', 2); __drop(ds, 'x'); Object.setPrototypeOf(ds, null); return 9; } };
        row(ds.x, ds.y, ds.title, ds.action);
        "#,
        "9,2,undefined,undefined",
    );
}

#[test]
fn symbols_and_string_keys_of_indexed_types_do_not_call_the_named_getter() {
    check(
        r#"
        var ds = makeBag('dataset');
        var list = makeList(1);
        var before = __namedCalls();
        var sym = Symbol('s');
        ds[sym] = 1;
        var read = ds[sym];
        var has = sym in ds;
        var del = delete ds[sym];
        list.name = 1;
        row(read, has, del, __namedCalls() - before);
        "#,
        "1,true,true,0",
    );
}

#[test]
fn the_declared_reads_decide_what_the_caches_may_serve() {
    use std::cell::Cell;
    for (mode, mut context) in contexts() {
        let run = |context: &mut Context, source: &str| {
            context
                .eval(Source::from_bytes(source))
                .unwrap_or_else(|error| panic!("{mode}: {error}"))
        };
        run(
            &mut context,
            r#"
            var st = makeBag('storage');
            var ds = makeBag('dataset');
            function inheritedStorage(s) { return s.action; }
            function inheritedDataset(d) { return d.action; }
            for (var i = 0; i < 30; i++) { inheritedStorage(st); inheritedDataset(ds); }
            "#,
        );
        // Without `[LegacyOverrideBuiltIns]` the prototype chain wins over names, so the cache may
        // answer. With it, a name could hide the property, so every read asks the embedder.
        let calls = NAMED_CALLS.with(Cell::get);
        run(
            &mut context,
            "for (var i = 0; i < 100; i++) inheritedStorage(st);",
        );
        assert_eq!(NAMED_CALLS.with(Cell::get), calls, "{mode}: Storage");
        run(
            &mut context,
            "for (var i = 0; i < 100; i++) inheritedDataset(ds);",
        );
        assert_eq!(NAMED_CALLS.with(Cell::get), calls + 100, "{mode}: dataset");
    }
}

#[test]
fn a_type_that_inherits_operations_and_replaces_some() {
    check(
        r#"
        var out = [];
        var col = makeBag('collection', 1, 2);
        var opts = makeBag('options', 1, 2);
        var ctl = makeBag('controls', 1, 2);
        for (var o of [col, opts, ctl]) __put(o, 'n', 3);
        function desc(o, k) {
            var d = Object.getOwnPropertyDescriptor(o, k);
            return row(d.value, d.writable, d.enumerable, d.configurable);
        }
        // The parent has no indexed setter, the child adds one and keeps the rest.
        out.push(row(desc(col, 1), '|', desc(opts, 1), '|', desc(ctl, 1)));
        col[1] = 9; opts[1] = 9; ctl[1] = 9;
        out.push(row(col[1], opts[1], ctl[1]));
        opts[4] = 5;
        out.push(row(opts[3], opts[4], Object.keys(opts).join('|')));
        // The named properties and their flags are inherited. The controls replace the getter.
        out.push(row(desc(col, 'n'), '|', desc(opts, 'n'), '|', desc(ctl, 'n')));
        out.push(row(col.n, opts.n, ctl.n));
        out.push(row(Object.keys(col).join('|'), Object.keys(ctl).join('|'),
                     Reflect.ownKeys(opts).join('|')));
        out.join(';');
        "#,
        "2,false,true,true,|,2,true,true,true,|,2,false,true,true;2,9,2;0,5,0|1|2|3|4;3,false,false,true,|,3,false,false,true,|,4,false,false,true;3,3,4;0|1,0|1,0|1|2|3|4|n",
    );
}

#[test]
#[cfg(not(feature = "annex-b"))]
fn objects_with_is_html_dda_behave_like_ordinary_objects_without_annex_b() {
    check(
        "var all = makeBag('all', 7); row(typeof all, !!all, all == null, undefined == all, all[0]);",
        "object,true,false,false,7",
    );
}

#[test]
#[cfg(feature = "annex-b")]
fn objects_with_is_html_dda_behave_like_document_all() {
    check(
        r#"
        var all = makeBag('all', 7, 8);
        __put(all, 'n', 1);
        var plain = makeBag('collection', 7);
        function test(x) {
            return row(typeof x, !x, x == null, x == undefined, x === undefined, x == 0, x ? 'truthy' : 'falsy',
                       x || 'fallback', (x ?? 'nullish') === x, x && 'and');
        }
        // Warm every site with ordinary objects first.
        for (var i = 0; i < 300; i++) test(i % 2 ? plain : {});
        var out = [test(all), test(plain), test(null)];
        out.push(row(all[0], all.n, Array.isArray(all), Object.prototype.toString.call(all),
                     typeof Object.getOwnPropertyDescriptor(all, 0)));
        function branch(x) { if (x) return 'yes'; return 'no'; }
        for (var i = 0; i < 300; i++) branch(plain);
        out.push(row(branch(all), branch(plain), String(all == null), String(null == all)));
        out.join(';');
        "#,
        "undefined,true,true,true,false,false,falsy,fallback,true,[object Object];object,false,false,false,false,false,truthy,[object Object],true,and;object,true,true,true,false,false,falsy,fallback,false,null;7,1,false,[object Object],object;no,yes,true,true",
    );
}

#[test]
fn a_claim_of_no_names_lets_reads_use_the_caches_until_a_name_appears() {
    for (mode, mut context) in contexts() {
        let mut run = |source: &str| {
            context
                .eval(Source::from_bytes(source))
                .unwrap_or_else(|error| panic!("{mode}: {error}"))
        };
        run(r#"
            var ds = makeBag('dataset');
            function readAction(d) { return d.action; }
            function callMethod(d) { return d.method(); }
            for (var i = 0; i < 50; i++) { readAction(ds); callMethod(ds); }
            "#);
        // Without the claim, each read asks the embedder whether a name hides the property.
        let before = NAMED_CALLS.with(Cell::get);
        run("for (var i = 0; i < 100; i++) { readAction(ds); callMethod(ds); }");
        assert_eq!(
            NAMED_CALLS.with(Cell::get) - before,
            200,
            "{mode}: no claim"
        );

        // With it, the caches answer.
        run("__claim(ds, false); for (var i = 0; i < 50; i++) { readAction(ds); callMethod(ds); }");
        let before = NAMED_CALLS.with(Cell::get);
        run("for (var i = 0; i < 100; i++) { readAction(ds); callMethod(ds); }");
        assert_eq!(
            NAMED_CALLS.with(Cell::get),
            before,
            "{mode}: claim of no names"
        );

        // A name that appears, with the claim withdrawn first, is seen at once, by the warm sites.
        let result = run(r#"
            var out = [readAction(ds), callMethod(ds)];
            __put(ds, 'action', 9);
            __claim(ds, true);
            out.push(readAction(ds));
            __drop(ds, 'action');
            __claim(ds, false);
            out.push(readAction(ds));
            // The claim was not withdrawn: no read sees the name.
            __put(ds, 'action', 9);
            out.push(readAction(ds), Reflect.get(ds, 'action'), 'action' in ds,
                     Object.getOwnPropertyDescriptor(ds, 'action') === undefined);
            __claim(ds, true);
            out.push(readAction(ds));
            out.map(String).join();
            "#);
        assert_eq!(
            result
                .to_string(&mut context)
                .unwrap()
                .to_std_string_escaped(),
            "proto action,proto method,9,proto action,proto action,proto action,true,true,9",
            "{mode}"
        );
    }
}

#[test]
fn a_claim_of_no_names_invalidates_method_call_operands() {
    for (mode, mut context) in contexts() {
        let mut run = |source: &str| {
            context
                .eval(Source::from_bytes(source))
                .unwrap_or_else(|error| panic!("{mode}: {error}"))
        };
        run(r#"
            var ds = makeBag('dataset');
            function callLocal(d) { return d.method(); }
            var callCaptured = (function () {
                var target = ds;
                return function () { return target.method(); };
            })();
            __claim(ds, false);
            for (var i = 0; i < 50; i++) {
                callLocal(ds);
                callCaptured();
            }
            "#);
        let before = NAMED_CALLS.with(Cell::get);
        run("for (var i = 0; i < 50; i++) { callLocal(ds); callCaptured(); }");
        assert_eq!(
            NAMED_CALLS.with(Cell::get),
            before,
            "{mode}: warmed method-call sites should hit the IC while the claim stands"
        );

        let result = run(r#"
            var out = [callLocal(ds), callCaptured()];
            __put(ds, 'method', 9);
            __claim(ds, true);
            try { out.push(callLocal(ds)); } catch (e) { out.push(e.name); }
            try { out.push(callCaptured()); } catch (e) { out.push(e.name); }
            __drop(ds, 'method');
            __claim(ds, false);
            out.push(callLocal(ds), callCaptured());
            out.join();
            "#);
        assert_eq!(
            result
                .to_string(&mut context)
                .unwrap()
                .to_std_string_escaped(),
            "proto method,proto method,TypeError,TypeError,proto method,proto method",
            "{mode}"
        );
    }
}

#[test]
fn a_claim_of_no_names_does_not_serve_a_second_prototype_after_a_name_appears() {
    check(
        r#"
        var ds = makeBag('dataset');
        __claim(ds, false);
        var child = Object.create(ds);
        function read(c) { return c.action; }
        for (var i = 0; i < 300; i++) read(child);
        var out = [read(child)];
        __put(ds, 'action', 9);
        __claim(ds, true);
        out.push(read(child));
        __drop(ds, 'action');
        out.push(read(child));
        out.join();
        "#,
        "proto action,9,proto action",
    );
}

#[test]
fn a_missing_name_is_never_cached_for_a_chain_with_names() {
    // A name can appear on a legacy platform object with no change of its layout. A cache that
    // answered "no such property" for a chain that holds one would hide the name.
    check(
        r#"
        var st = makeBag('storage');
        var ds = makeBag('dataset');
        __claim(ds, false);
        var viaStorage = Object.create(Object.create(st));
        var viaDataset = Object.create(Object.create(ds));
        var below = Object.create(viaStorage);
        function miss(o) { return o.zzz; }
        for (var i = 0; i < 300; i++) { miss(viaStorage); miss(viaDataset); miss(st); miss(below); }
        var out = [miss(viaStorage), miss(viaDataset), miss(st), miss(below)];
        __put(st, 'zzz', 3);
        out.push(miss(viaStorage), miss(st), miss(below));
        __put(ds, 'zzz', 4);
        __claim(ds, true);
        out.push(miss(viaDataset));
        __drop(st, 'zzz');
        __drop(ds, 'zzz');
        out.push(miss(viaStorage), miss(viaDataset), miss(st), miss(below));
        __put(st, 'zzz', 5);
        out.push(miss(below), miss(viaStorage));
        out.join();
        "#,
        ",,,,3,3,3,4,,,,,5,5",
    );
}

#[test]
fn prototype_properties_above_a_legacy_object_follow_its_names() {
    // A Storage-like object does not hide the properties of its prototypes, so a read through it
    // can be cached. A claim of no names can be withdrawn at any time, so a read through a
    // dataset-like object is not cached past it.
    check(
        r#"
        var st = makeBag('storage');
        var ds = makeBag('dataset');
        __claim(ds, false);
        var viaStorage = Object.create(Object.create(st));
        var viaDataset = Object.create(Object.create(ds));
        function read(o) { return o.action; }
        function title(o) { return o.title; }
        for (var i = 0; i < 300; i++) { read(viaStorage); read(viaDataset); title(viaStorage); title(viaDataset); }
        var out = [read(viaStorage), read(viaDataset), title(viaStorage), title(viaDataset)];
        __put(st, 'action', 1);
        __put(st, 'title', 2);
        out.push(read(viaStorage), title(viaStorage));
        __put(ds, 'action', 3);
        __put(ds, 'title', 4);
        __claim(ds, true);
        out.push(read(viaDataset), title(viaDataset));
        __drop(ds, 'action');
        out.push(read(viaDataset), title(viaDataset));
        bproto.action = 'changed';
        out.push(read(viaStorage), read(viaDataset));
        delete bproto.action;
        out.push(read(viaStorage), read(viaDataset));
        out.join();
        "#,
        "proto action,proto action,proto title,proto title,proto action,proto title,3,4,proto action,4,changed,changed,1,",
    );
}

#[test]
fn a_claim_changes_nothing_for_a_type_without_override_builtins() {
    check(
        r#"
        var st = makeBag('storage');
        __claim(st, false);
        function readZ(s) { return s.zzz; }
        for (var i = 0; i < 100; i++) readZ(st);
        __put(st, 'zzz', 3);
        var out = [readZ(st)];
        __claim(st, true);
        out.push(readZ(st));
        out.join();
        "#,
        "3,3",
    );
}

/// A model of the Web IDL steps, written as the traps of a `Proxy`, and the random operations
/// that run on it and on a legacy platform object.
const MODEL: &str = r#"
var KINDS = {
    dataset:    { named: 'rwd', override: true },
    storage:    { named: 'rwd' },
    form:       { indexed: 'ro', named: 'ro', override: true, unen: true, unforgeable: ['location'] },
    collection: { indexed: 'ro', named: 'ro', unen: true },
    options:    { indexed: 'rw', named: 'ro', unen: true },
    document:   { named: 'ro', override: true, unforgeable: ['location'] },
};
var hasOwn = Object.prototype.hasOwnProperty;
function isIndex(k) { return typeof k === 'string' && /^(0|[1-9][0-9]*)$/.test(k) && Number(k) < 4294967295; }

function makeModel(kind, items) {
    var cfg = KINDS[kind];
    var host = { items: items.slice(), names: new Map() };
    var target = Object.create(bproto);
    var proxy;
    function indexedKey(k) { return cfg.indexed && isIndex(k); }
    function namedKey(k) { return cfg.named && typeof k === 'string' && !indexedKey(k); }
    function visibleNamed(k) {
        if (!host.names.has(k) || hasOwn.call(target, k)) return null;
        if (!cfg.override) {
            for (var p = Object.getPrototypeOf(target); p !== null; p = Object.getPrototypeOf(p)) {
                if (hasOwn.call(p, k)) return null;
            }
        }
        return [host.names.get(k)];
    }
    function setIndexed(i, v) {
        v = v | 0;
        while (host.items.length <= i) host.items.push(0);
        host.items[i] = v;
    }
    function gopd(k, ignoreNamed) {
        if (indexedKey(k)) {
            if (Number(k) < host.items.length) {
                return { value: host.items[k], writable: cfg.indexed === 'rw', enumerable: true, configurable: true };
            }
            ignoreNamed = true;
        }
        if (!ignoreNamed && namedKey(k)) {
            var v = visibleNamed(k);
            if (v) return { value: v[0], writable: cfg.named !== 'ro', enumerable: !cfg.unen, configurable: true };
        }
        return Reflect.getOwnPropertyDescriptor(target, k);
    }
    function isData(d) { return 'value' in d || 'writable' in d; }
    function setWith(k, v, r, own) {
        if (!own) {
            var parent = Object.getPrototypeOf(target);
            if (parent !== null) return Reflect.set(parent, k, v, r);
            own = { value: undefined, writable: true, enumerable: true, configurable: true };
        }
        if ('value' in own) {
            if (!own.writable) return false;
            if (r === null || (typeof r !== 'object' && typeof r !== 'function')) return false;
            var existing = Reflect.getOwnPropertyDescriptor(r, k);
            if (existing) {
                if ('get' in existing || 'set' in existing) return false;
                if (!existing.writable) return false;
                return Reflect.defineProperty(r, k, { value: v });
            }
            return Reflect.defineProperty(r, k, { value: v, writable: true, enumerable: true, configurable: true });
        }
        if (own.set === undefined) return false;
        own.set.call(r, v);
        return true;
    }
    var handler = {
        getOwnPropertyDescriptor(t, k) { return gopd(k, false); },
        defineProperty(t, k, desc) {
            if (indexedKey(k)) {
                if (!isData(desc) || cfg.indexed !== 'rw') return false;
                setIndexed(Number(k), desc.value);
                return true;
            }
            if (namedKey(k) && !(cfg.unforgeable || []).includes(k)) {
                var creating = !host.names.has(k);
                if (cfg.override || !hasOwn.call(target, k)) {
                    if (!creating && cfg.named === 'ro') return false;
                    if (cfg.named !== 'ro') {
                        if (!isData(desc)) return false;
                        host.names.set(k, desc.value | 0);
                        return true;
                    }
                }
            }
            return Reflect.defineProperty(target, k, desc);
        },
        has(t, k) {
            if (gopd(k, false)) return true;
            var parent = Object.getPrototypeOf(target);
            return parent === null ? false : Reflect.has(parent, k);
        },
        get(t, k, r) {
            var own = gopd(k, false);
            if (own) return 'value' in own ? own.value : (own.get === undefined ? undefined : own.get.call(r));
            var parent = Object.getPrototypeOf(target);
            return parent === null ? undefined : Reflect.get(parent, k, r);
        },
        set(t, k, v, r) {
            if (r === proxy) {
                if (indexedKey(k) && cfg.indexed === 'rw') { setIndexed(Number(k), v); return true; }
                if (namedKey(k) && cfg.named !== undefined && cfg.named !== 'ro') { host.names.set(k, v | 0); return true; }
            }
            return setWith(k, v, r, gopd(k, true));
        },
        deleteProperty(t, k) {
            if (indexedKey(k)) return !(Number(k) < host.items.length);
            if (namedKey(k) && visibleNamed(k)) {
                if (cfg.named !== 'rwd' || k.startsWith('locked')) return false;
                host.names.delete(k);
                return true;
            }
            return Reflect.deleteProperty(target, k);
        },
        ownKeys(t) {
            var keys = [];
            if (cfg.indexed) for (var i = 0; i < host.items.length; i++) keys.push(String(i));
            if (cfg.named) {
                for (var k of host.names.keys()) {
                    if (cfg.indexed && isIndex(k)) continue;
                    if (visibleNamed(k)) keys.push(k);
                }
            }
            return keys.concat(Reflect.ownKeys(target));
        },
        preventExtensions(t) { return false; },
    };
    proxy = new Proxy(target, handler);
    // Like a real object, one that has unforgeable members has them as own properties from the start.
    for (var name of cfg.unforgeable || []) Reflect.defineProperty(proxy, name, { value: 'own ' + name });
    return {
        object: proxy,
        put(k, v) { host.names.set(k, v | 0); },
        drop(k) { host.names.delete(k); },
        items(a) { host.items = a.slice(); },
    };
}

function makeLegacy(kind, items) {
    var o = __bag(kind, bproto, items);
    var cfg = KINDS[kind];
    for (var name of cfg.unforgeable || []) Reflect.defineProperty(o, name, { value: 'own ' + name });
    if (cfg.override) __claim(o, false);
    return {
        object: o,
        put(k, v) { __mput(o, k, v); },
        drop(k) { __mdrop(o, k); },
        items(a) { if (cfg.indexed) __bagItems(o, a); },
    };
}

function show(d) {
    if (!d) return 'none';
    return ['value' in d ? d.value : 'accessor', d.writable, d.enumerable, d.configurable].map(String).join(',');
}

function step(h, op, k, v) {
    'use strict';
    var o = h.object;
    try {
        switch (op) {
            case 0: return String(o[k]);
            case 1: return String(o.a);
            case 2: return String(o.action);
            case 3: return String(o.title);
            case 4: o[k] = v; return 'set';
            case 5: o.a = v; return 'set';
            case 6: return String(Reflect.set(o, k, v));
            case 7: return String(Reflect.defineProperty(o, k, { value: v }));
            case 8: return String(Reflect.defineProperty(o, k, { get() { return 1; } }));
            case 9: return String(delete o[k]);
            case 10: return String(delete o.a);
            case 11: return String(k in o);
            case 12: return show(Object.getOwnPropertyDescriptor(o, k));
            case 13: return Reflect.ownKeys(o).map(String).join('|');
            case 14: return Object.keys(o).join('|');
            case 15: return String(o.method());
            case 16: h.put(k, v); return 'put';
            case 17: h.drop(k); return 'drop';
            case 18: h.items([v, v + 1, v + 2].slice(0, v % 4)); return 'items';
            case 19: bproto[k] = 'P'; return 'proto';
            case 20: delete bproto[k]; return 'unproto';
            case 21: return String(Reflect.get(o, k));
            case 22: return String(hasOwn.call(o, k));
            case 23: return String(Reflect.preventExtensions(o));
            case 24: return JSON.stringify(o);
            case 25: return String(o.action) + String(o.a) + String(o[k]);
        }
    } catch (e) {
        return 'E:' + e.constructor.name;
    }
}

var KEYS = ['0', '1', '2', '5', 'a', 'b', 'action', 'method', 'own', 'locked1', 'location', '7'];

function sequence(kind, seed, steps) {
    var state = seed;
    function random(n) { state = (state * 1103515245 + 12345) & 0x7fffffff; return (state >> 8) % n; }
    var legacy = makeLegacy(kind, [10, 20, 30]);
    var model = makeModel(kind, [10, 20, 30]);
    for (var i = 0; i < steps; i++) {
        var op = random(26), k = KEYS[random(KEYS.length)], v = random(50);
        var a = step(legacy, op, k, v);
        var b = step(model, op, k, v);
        if (a !== b) return kind + ' seed ' + seed + ' step ' + i + ' op ' + op + ' key ' + k + ' value ' + v + ': legacy ' + a + ' model ' + b;
    }
    var finalA = step(legacy, 13, 0, 0) + '/' + step(legacy, 24, 0, 0);
    var finalB = step(model, 13, 0, 0) + '/' + step(model, 24, 0, 0);
    return finalA === finalB ? '' : kind + ' seed ' + seed + ' final: legacy ' + finalA + ' model ' + finalB;
}
"#;

#[test]
fn random_operations_agree_with_a_model_of_the_web_idl_steps() {
    // A collection at every allocation makes each sequence slow, so there are fewer of them.
    let seeds = if cfg!(feature = "gc-stress") {
        "4"
    } else {
        "40"
    };
    for (mode, mut context) in contexts() {
        context
            .eval(Source::from_bytes(MODEL))
            .unwrap_or_else(|error| panic!("{mode}: {error}"));
        let result = context
            .eval(Source::from_bytes(
                &(format!("var SEEDS = {seeds};")
                    + r#"
                var failures = [];
                for (var kind of Object.keys(KINDS)) {
                    for (var seed = 1; seed <= SEEDS && failures.length < 3; seed++) {
                        var failure = sequence(kind, seed * 7919, 80);
                        if (failure) failures.push(failure);
                    }
                }
                failures.join('\n');
                "#),
            ))
            .unwrap_or_else(|error| panic!("{mode}: {error}"));
        let result = result
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped();
        assert_eq!(result, "", "{mode}");
    }
}

#[test]
fn a_collection_during_a_hook_keeps_everything_alive() {
    check(
        r#"
        var out = [];
        var cells = makeCells(1, 2, 3);
        var made = [];
        onset = function (i, v) { __collect(); made.push({ i: i }); };
        cells[1] = { valueOf() { __collect(); return 5; } };
        Reflect.defineProperty(cells, 2, { value: { valueOf() { __collect(); return 6; } } });
        var ds = makeBag('dataset');
        ds.name = { valueOf() { __collect(); return 7; } };
        var list = makeList(4, 5, 6);
        for (var i = 0; i < 20; i++) { __collect(); list[i % 3]; Reflect.ownKeys(ds); Reflect.ownKeys(cells); }
        out.push(row(cells[1], cells[2], ds.name, made.length, list[2]));
        out.push(Reflect.ownKeys(ds).join('|'));
        out.join(';');
        "#,
        "5,6,7,2,6;name",
    );
}

#[test]
fn a_long_prototype_chain_of_legacy_platform_objects_does_not_overflow_the_stack() {
    // With a collection at every allocation, a long chain takes very long. A chain that is a few
    // times longer than the call depth limit still shows that the nesting is counted.
    let (lists, stores) = if cfg!(feature = "gc-stress") {
        ("3000", "1000")
    } else {
        ("100000", "20000")
    };
    check(
        &(format!("var LISTS = {lists}, STORES = {stores};")
            + r#"
        function outcome(f) { try { return String(f()); } catch (e) { return e.constructor.name; } }
        function longChain(make, length) {
            var current = bproto;
            for (var i = 0; i < length; i++) current = make(current);
            return current;
        }
        var out = [];
        // Lists whose indices are not supported: every level asks the getter.
        var lists = longChain((p) => __make(p, [], true), LISTS);
        out.push(outcome(() => lists[5]));
        out.push(outcome(() => 5 in lists));
        out.push(outcome(() => lists.nothing));
        out.push(outcome(() => { lists.nothing = 1; return 'set'; }));
        out.push(outcome(() => { lists[5] = 1; return 'set'; }));
        out.push(outcome(() => Reflect.get(lists, 7)));
        // Storage-like objects that all have the same name: every level looks at the next one.
        var stores = longChain((p) => { var o = __bag('storage', p, []); __put(o, 'q', 1); return o; }, STORES);
        out.push(outcome(() => stores.q));
        out.push(outcome(() => Reflect.ownKeys(stores).length));
        out.push(outcome(() => delete stores.q));
        out.push(outcome(() => { stores.z = 1; return 'set'; }));
        out.join(';');
        "#),
        // The reads and `in` loop over the chain. The writes and the lookups of names nest, and reach
        // the call depth limit, which is a `RangeError` and not a crash. A write to the first object
        // of the chain is the object's own setter.
        "undefined;false;undefined;RangeError;set;undefined;RangeError;RangeError;RangeError;set",
    );
}

#[test]
fn the_claim_switches_back_and_forth_for_a_static_type_and_a_leaked_one() {
    for kind in ["dataset", "leaked"] {
        check(
            &format!(
                r#"
                var ds = makeBag('{kind}');
                var seen = [];
                function readAction(d) {{ return d.action; }}
                __put(ds, 'action', 9);
                for (var i = 0; i < 100; i++) {{
                    // With the claim of no names, the property of the prototype answers.
                    __claim(ds, false);
                    var without = readAction(ds);
                    __claim(ds, true);
                    var withNames = readAction(ds);
                    if (without !== 'proto action' || withNames !== 9) seen.push(i + ':' + without + ',' + withNames);
                }}
                __claim(ds, true);
                __claim(ds, true);
                seen.push(readAction(ds));
                seen.join(';');
                "#
            ),
            "9",
        );
    }
}

#[test]
fn a_miss_is_never_served_for_a_type_that_has_names() {
    // Each function reads a property that does not exist at first. Its caches warm up with the
    // miss. Then the name appears, and every kind of fast path must ask the embedder again.
    check(
        r#"
        var out = [];
        var storage = makeBag('storage');
        var child = Object.create(storage);
        var collection = makeBag('collection', 1);
        bproto.readZ = function () { return this.zzz; };
        bproto.addZ = function (n) { return this.zzz + n; };
        function plain(o) { return o.zzz; }
        function viaLocal(o) { var a = o.zzz; return a; }
        function sum(o) { return o.zzz + 1; }
        function asInt(o) { return o.zzz | 0; }
        function method(o) { return o.readZ(); }
        function methodWithArgument(o) { return o.addZ(1); }
        function forwarded(o) { return Math.abs(o.zzz); }
        function loop(o) { var s = 0; for (var i = 0; i < 4; i++) s += o.zzz | 0; return s; }
        var shapes = [plain, viaLocal, sum, asInt, method, methodWithArgument, forwarded, loop];
        for (var o of [storage, child, collection]) {
            for (var f of shapes) for (var i = 0; i < 300; i++) f(o);
        }
        var before = [];
        for (var o of [storage, child, collection]) before.push(shapes.map(f => String(f(o))).join('/'));
        __put(storage, 'zzz', 3);
        __put(collection, 'zzz', 3);
        var after = [];
        for (var o of [storage, child, collection]) after.push(shapes.map(f => String(f(o))).join('/'));
        __drop(storage, 'zzz');
        __drop(collection, 'zzz');
        var gone = [];
        for (var o of [storage, child, collection]) gone.push(shapes.map(f => String(f(o))).join('/'));
        out.push(before.join(';'), after.join(';'), gone.join(';'));
        out.join('|');
        "#,
        &{
            let missing = "undefined/undefined/NaN/0/undefined/NaN/NaN/0";
            let present = "3/3/4/3/3/4/3/12";
            format!(
                "{missing};{missing};{missing}|{present};{present};{present}|{missing};{missing};{missing}"
            )
        },
    );
}

#[test]
fn a_named_setter_takes_an_index_when_there_is_no_indexed_setter() {
    // Web IDL asks for the named setter when the key is a String, and an index is one.
    check(
        r#"
        var o = makeBag('weird', 10, 20);
        var out = [];
        o[1] = 7;
        o.a = 8;
        out.push(row(o[1], o['1'], Reflect.set(o, 0, 5), o[0]));
        out.push(Reflect.ownKeys(o).join('|'));
        out.push(row(Reflect.defineProperty(o, 1, { value: 1 }), Reflect.defineProperty(o, 'a', { value: 2 })));
        out.join(';');
        "#,
        // The indexed items are not changed, the names "1", "0" and "a" are. A name that is an index
        // is not visible on an object that has indexed properties. The indexed definition fails.
        "20,20,true,10;0|1|a;false,true",
    );
}

#[test]
fn an_unsupported_index_calls_the_getter_once_and_goes_on_with_the_prototype() {
    check(
        r#"
        var list = makeList(1, 2);
        var out = [];
        proto[99] = 'from proto';
        var before = __calls();
        out.push(list[99]);
        out.push(__calls() - before);
        before = __calls();
        out.push(Object.create(list)[98], __calls() - before);
        // The getter runs script, and the lookup uses the prototype that the object has afterwards.
        var m = __mutating({});
        onget = function (i) { Object.setPrototypeOf(this, { [i]: 'new prototype ' + i }); };
        before = __calls();
        out.push(m[5], __calls() - before, m[5]);
        out.push(Reflect.get(m, 6, { receiver: 1 }));
        out.map(String).join(';');
        "#,
        "from proto;1;undefined;1;new prototype 5;1;new prototype 5;new prototype 6",
    );
}

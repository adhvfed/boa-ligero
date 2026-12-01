//! Tests of legacy platform objects, run in every execution mode of the engine.

use std::cell::Cell;

use boa_gc::{Finalize, Trace};

use crate::{
    Context, JsData, JsObject, JsResult, JsValue, NativeFunction, Source, js_string,
    object::LegacyPlatformObjectType,
};

thread_local! {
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
    let sets =
        NativeFunction::from_fn_ptr(|_, _, _| Ok(SET_CALLS.with(|calls| calls.get()).into()));
    context
        .register_global_callable(js_string!("__sets"), 0, sets)
        .unwrap();
    let calls =
        NativeFunction::from_fn_ptr(|_, _, _| Ok(ITEM_CALLS.with(|calls| calls.get()).into()));
    let len = NativeFunction::from_fn_ptr(|_, args, context| {
        let Some(list) = args[0].as_object().filter(|list| list.is::<Items>()) else {
            return Err(crate::JsNativeError::typ()
                .with_message("not a list")
                .into());
        };
        Ok(length(&list, context)?.into())
    });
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

fn interpreter() -> Context {
    #[allow(unused_mut)]
    let mut context = Context::default();
    #[cfg(feature = "jit")]
    context.disable_jit();
    context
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

    #[cfg(feature = "jit")]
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
            .and_then(|_| Ok(ORDINARY_LOOKUPS.with(Cell::get)));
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
        #[cfg(feature = "jit")]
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

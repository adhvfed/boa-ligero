//! Tests of calls to native functions, from bytecode and from native code.

use std::{cell::Cell, rc::Rc, time::Instant};

use indoc::indoc;

use crate::{
    Context, JsArgs, JsNativeError, JsObject, JsResult, JsString, JsValue, NativeFunction, Source,
    js_str, js_string, object::FunctionObjectBuilder, property::Attribute, realm::Realm,
};

/// Describe the receiver and the arguments of a call.
fn describe(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let mut text = this.to_string(context)?.to_std_string_escaped();
    for argument in args {
        text.push(',');
        text.push_str(&argument.to_string(context)?.to_std_string_escaped());
    }
    Ok(JsString::from(text.as_str()).into())
}

fn register(context: &mut Context, name: JsString, length: usize, function: NativeFunction) {
    context
        .register_global_builtin_callable(name, length, function)
        .expect("register a native function");
}

/// Whether the context is back in its state before any native function ran.
#[track_caller]
fn assert_no_native_runs(context: &Context, realm: &Realm) {
    assert!(!context.vm.shadow_stack.runs_native_function());
    assert!(context.native_caller_realm().is_none());
    assert_eq!(context.vm.host_call_depth, 0);
    assert_eq!(context.realm(), realm);
}

#[test]
fn calls_from_bytecode_pass_the_receiver_and_the_arguments() {
    let mut context = Context::default();
    let counter = Rc::new(Cell::new(0u32));
    let captured = JsObject::with_null_proto();
    captured
        .set(
            js_string!("tag"),
            js_string!("captured"),
            false,
            &mut context,
        )
        .unwrap();
    register(
        &mut context,
        js_string!("pointer"),
        0,
        NativeFunction::from_fn_ptr(describe),
    );
    register(
        &mut context,
        js_string!("copyClosure"),
        0,
        NativeFunction::from_copy_closure(describe),
    );
    register(
        &mut context,
        js_string!("captures"),
        0,
        NativeFunction::from_copy_closure_with_captures(
            |this, args, captured: &JsObject, context| {
                let tag = captured.get(js_string!("tag"), context)?;
                let text = describe(this, args, context)?;
                Ok(js_string!(
                    &tag.to_string(context)?,
                    js_str!(":"),
                    &text.to_string(context)?
                )
                .into())
            },
            captured,
        ),
    );
    let calls = counter.clone();
    register(
        &mut context,
        js_string!("closure"),
        0,
        // SAFETY: The closure captures an `Rc` of a `Cell`, which holds no traced values.
        unsafe {
            NativeFunction::from_closure(move |this, args, context| {
                calls.set(calls.get() + 1);
                describe(this, args, context)
            })
        },
    );
    let script = indoc! {r#"
        const results = [];
        const receiver = { toString() { return "receiver"; }, pointer, captures };
        const argument = { toString() { return "object"; } };
        for (const f of [pointer, copyClosure, captures, closure]) {
            results.push(f());
            results.push(f(1));
            results.push(f(1, "two"));
            results.push(f(1, "two", argument));
            results.push(f(1, "two", argument, -0));
            results.push(f(1, "two", argument, -0, NaN));
            results.push(f(1, 2, 3, 4, 5, 6, 7, 8));
        }
        results.push(receiver.pointer(1, 2), receiver.captures(3));
        results.push(pointer.call(receiver, 1), pointer.apply(receiver, [1, 2]));
        results.push(Reflect.apply(captures, receiver, [4]));
        results.push(pointer.bind(receiver, 1)(2));
        results.push(new Proxy(pointer, {})(5));
        results.push(new Proxy(pointer, { apply(t, r, a) { return "trap:" + a; } })(6));
        results.push([7, 8].map(pointer).join("|"));
        results.push(`${pointer(...[1, 2, 3, 4, 5])}`);
        results.join("\n")
    "#};
    let result = context.eval(Source::from_bytes(script)).unwrap();
    let mut expected = Vec::new();
    for prefix in ["", "", "captured:", ""] {
        for args in [
            "",
            ",1",
            ",1,two",
            ",1,two,object",
            ",1,two,object,0",
            ",1,two,object,0,NaN",
            ",1,2,3,4,5,6,7,8",
        ] {
            expected.push(format!("{prefix}undefined{args}"));
        }
    }
    expected.extend(
        [
            "receiver,1,2",
            "captured:receiver,3",
            "receiver,1",
            "receiver,1,2",
            "captured:receiver,4",
            "receiver,1,2",
            "undefined,5",
            "trap:6",
            "undefined,7,0,7,8|undefined,8,1,7,8",
            "undefined,1,2,3,4,5",
        ]
        .map(String::from),
    );
    assert_eq!(
        result
            .to_string(&mut context)
            .unwrap()
            .to_std_string_escaped(),
        expected.join("\n")
    );
    assert_eq!(counter.get(), 7);
    // The calls with at most four arguments, of the functions themselves and of
    // `receiver.pointer` and `receiver.captures`, and the calls with more.
    assert!(
        context.vm.direct_native_calls >= 30,
        "{} calls ran directly",
        context.vm.direct_native_calls
    );
    let realm = context.realm().clone();
    assert_no_native_runs(&context, &realm);
}

/// A native function that calls its first argument with the rest, and checks that it is the
/// active function before and after the call.
fn reenter(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let active = context
        .active_function_object()
        .expect("a native function is active");
    let caller_realm = context.native_caller_realm().cloned();
    let callback = args.get_or_undefined(0).as_callable();
    let result = match callback {
        Some(callback) => {
            callback.call(&JsValue::undefined(), args.get(1..).unwrap_or(&[]), context)
        }
        None => Ok(JsValue::undefined()),
    };
    assert_eq!(context.active_function_object().as_ref(), Some(&active));
    assert_eq!(context.native_caller_realm().cloned(), caller_realm);
    let name = active.get(js_string!("name"), context)?;
    assert_eq!(name, js_string!("reenter").into());
    result
}

#[test]
fn a_native_function_stays_active_across_calls_of_itself() {
    let mut context = Context::default();
    let realm = context.realm().clone();
    register(
        &mut context,
        js_string!("reenter"),
        1,
        NativeFunction::from_fn_ptr(reenter),
    );
    let script = indoc! {r#"
        const results = [];
        function down(n) { return n === 0 ? "bottom" : reenter(down, n - 1); }
        results.push(reenter(down, 5));
        function fails(n) { if (n === 0) throw new Error("deep"); return reenter(fails, n - 1); }
        try { reenter(fails, 5); } catch (e) { results.push(e.message); }
        results.push(reenter(reenter, reenter, reenter, () => "direct"));
        function forever() { return reenter(forever); }
        try { reenter(forever); } catch (e) { results.push(e instanceof RangeError); }
        try { new reenter(); } catch (e) { results.push(e instanceof TypeError); }
        results.join()
    "#};
    let result = context.eval(Source::from_bytes(script)).unwrap();
    assert_eq!(result, js_string!("bottom,deep,direct,true,true").into());
    assert!(context.vm.direct_native_calls > 10);
    assert_no_native_runs(&context, &realm);
}

#[test]
fn native_only_recursion_is_bounded_even_when_host_frames_have_zero_weight() {
    let mut context = Context::default();
    let realm = context.realm().clone();
    register(
        &mut context,
        js_string!("reenter"),
        1,
        NativeFunction::from_fn_ptr(reenter),
    );
    context.runtime_limits_mut().set_recursion_limit(16);
    context.runtime_limits_mut().set_host_frame_cost(0);
    let result = context
        .eval(Source::from_bytes(
            r#"
        let caught = false;
        try { reenter(...Array(40).fill(reenter)); }
        catch (e) { caught = e instanceof RangeError; }
        caught && reenter(reenter, () => true)
    "#,
        ))
        .unwrap();
    assert_eq!(result, JsValue::from(true));
    assert_no_native_runs(&context, &realm);
}

#[test]
fn a_native_function_ends_its_call_when_the_script_runs_out_of_time() {
    let mut context = Context::default();
    let realm = context.realm().clone();
    register(
        &mut context,
        js_string!("reenter"),
        1,
        NativeFunction::from_fn_ptr(reenter),
    );
    let script = "reenter(reenter, function loop() { while (true) {} })";

    context.set_instruction_budget(10_000);
    assert!(context.eval(Source::from_bytes(script)).is_err());
    assert_no_native_runs(&context, &realm);
    context.clear_instruction_budget();

    context.replace_execution_deadline(Some(Instant::now()));
    assert!(context.eval(Source::from_bytes(script)).is_err());
    assert_no_native_runs(&context, &realm);
    context.replace_execution_deadline(None);

    let interrupt = context.interrupt_handle();
    interrupt.interrupt();
    assert!(context.eval(Source::from_bytes(script)).is_err());
    assert_no_native_runs(&context, &realm);
    interrupt.clear();
    assert_eq!(
        context
            .eval(Source::from_bytes("reenter(() => 1)"))
            .unwrap(),
        JsValue::new(1)
    );
}

/// The call holds the function object while it runs, so the function keeps its captures
/// when it removes the last reference that the script has to it.
#[test]
fn a_native_function_that_drops_its_last_reference_keeps_its_captures() {
    let mut context = Context::default();
    let captured = JsObject::with_null_proto();
    captured
        .set(js_string!("value"), 42, false, &mut context)
        .unwrap();
    let function = NativeFunction::from_copy_closure_with_captures(
        |_, args, captured: &JsObject, context| {
            if let Some(callback) = args.get_or_undefined(0).as_callable() {
                callback.call(&JsValue::undefined(), &[], context)?;
            }
            boa_gc::force_collect();
            // Objects that would take the memory of the function, had the collection freed it.
            let fillers: Vec<_> = (0..64).map(|_| JsObject::with_null_proto()).collect();
            drop(fillers);
            let active = context.active_function_object().expect("the function runs");
            let name = active.get(js_string!("name"), context)?;
            let value = captured.get(js_string!("value"), context)?;
            Ok(js_string!(
                &name.to_string(context)?,
                js_str!(":"),
                &value.to_string(context)?
            )
            .into())
        },
        captured,
    );
    let function = FunctionObjectBuilder::new(context.realm(), function)
        .name(js_string!("dropsItself"))
        .build();
    context
        .register_global_property(js_string!("dropsItself"), function, Attribute::all())
        .unwrap();
    let script = indoc! {r#"
        const holder = { f: dropsItself };
        delete globalThis.dropsItself;
        const results = [];
        results.push(holder.f(() => { holder.f = null; }));
        results.push(typeof holder.f);
        results.join()
    "#};
    let result = context.eval(Source::from_bytes(script)).unwrap();
    assert_eq!(result, js_string!("dropsItself:42,object").into());
}

#[test]
fn a_native_function_runs_in_its_own_realm() {
    let mut context = Context::default();
    let origin = context.realm().clone();
    let other = context.create_realm().unwrap();
    let throw = |_: &JsValue, _: &[JsValue], _: &mut Context| -> JsResult<JsValue> {
        Err(JsNativeError::typ().with_message("native failure").into())
    };
    let realm_check = NativeFunction::from_copy_closure_with_captures(
        |_, _, (origin, other), context| {
            assert_eq!(context.realm(), other);
            assert_eq!(context.native_caller_realm(), Some(origin));
            Ok(JsValue::undefined())
        },
        (origin.clone(), other.clone()),
    );
    let functions: [(&str, JsObject); 4] = [
        (
            "otherThrows",
            FunctionObjectBuilder::new(&other, NativeFunction::from_fn_ptr(throw))
                .build()
                .into(),
        ),
        (
            "thisThrows",
            FunctionObjectBuilder::new(&origin, NativeFunction::from_fn_ptr(throw))
                .build()
                .into(),
        ),
        (
            "otherChecks",
            FunctionObjectBuilder::new(&other, realm_check)
                .build()
                .into(),
        ),
        (
            "OtherTypeError",
            other.intrinsics().constructors().type_error().constructor(),
        ),
    ];
    for (name, function) in functions {
        context
            .register_global_property(JsString::from(name), function, Attribute::all())
            .unwrap();
    }
    let script = indoc! {r#"
        const results = [];
        const o = { otherThrows, thisThrows, otherChecks };
        for (const call of [
            () => otherThrows(), () => o.otherThrows(), () => otherThrows.call(o),
            () => thisThrows(), () => o.thisThrows(1, 2, 3, 4, 5),
        ]) {
            try { call(); } catch (e) {
                results.push(e instanceof OtherTypeError ? "other" : e instanceof TypeError ? "this" : "none");
            }
        }
        otherChecks(); o.otherChecks(1); Function.prototype.apply.call(otherChecks, o, [1, 2]);
        Object.defineProperty(o, "getter", { get: otherChecks });
        o.getter;
        results.join()
    "#};
    let result = context.eval(Source::from_bytes(script)).unwrap();
    assert_eq!(result, js_string!("other,other,other,this,this").into());
    assert_no_native_runs(&context, &origin);
}

/// The backtrace of an error, as the command line tool prints it.
fn uncaught(script: &str) -> String {
    let mut context = Context::default();
    register(
        &mut context,
        js_string!("reenter"),
        1,
        NativeFunction::from_fn_ptr(reenter),
    );
    let error = context
        .eval(Source::from_bytes(script))
        .expect_err("the script throws");
    format!("{error}")
}

#[test]
fn errors_through_native_functions_keep_their_backtraces() {
    // The text shows the innermost JavaScript position, and the backtrace has a frame for
    // each native function that runs, also for the one that threw.
    let cases = [
        (
            "function f() { return Object.keys(null); }\nf();",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:34)\n    at keys (native)\n    at f (unknown at :1:34)\n    at <main> (unknown at :2:2)",
        ),
        (
            "[1, 2].map(function g(x) {\n  throw new RangeError(\"in map \" + x);\n});",
            "RangeError: in map 1 (unknown at :2:9)\n    at g (unknown at :2:9)\n    at map (native)\n    at <main> (unknown at :1:11)",
        ),
        (
            "Object.keys.call(undefined, null);",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:17)\n    at keys (native)\n    at call (native)\n    at <main> (unknown at :1:17)",
        ),
        (
            "Object.keys.apply(undefined, [null]);",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:18)\n    at keys (native)\n    at apply (native)\n    at <main> (unknown at :1:18)",
        ),
        (
            "var o = { m: Object.keys };\nfunction f() {\n  return [0].map(() => o.m(null));\n}\nf();",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :3:27)\n    at keys (native)\n    at <anonymous> (unknown at :3:27)\n    at map (native)\n    at f (unknown at :3:17)\n    at <main> (unknown at :5:2)",
        ),
        (
            "Reflect.apply(Object.keys, undefined, [null]);",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:14)\n    at keys (native)\n    at apply (native)\n    at <main> (unknown at :1:14)",
        ),
        (
            "Object.defineProperty(globalThis, 'g', { get: Object.keys });\ng;",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :2:1)\n    at keys (native)\n    at <main> (unknown at :2:1)",
        ),
        (
            "new Proxy(Object.keys, {})(null);",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:27)\n    at keys (native)\n    at <main> (unknown at :1:27)",
        ),
        (
            "Object.keys.bind(null, null)();",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:29)\n    at keys (native)\n    at <main> (unknown at :1:29)",
        ),
        (
            "JSON.parse('[1]', function r(k, v) { if (k === '0') null.x; return v; });",
            "TypeError: cannot convert 'null' or 'undefined' to object (unknown at :1:58)\n    at r (unknown at :1:58)\n    at parse (native)\n    at <main> (unknown at :1:11)",
        ),
        (
            "function h() { throw new Error(\"deep\"); }\nreenter(reenter, h);",
            "Error: deep (unknown at :1:22)\n    at h (unknown at :1:22)\n    at reenter (native)\n    at reenter (native)\n    at <main> (unknown at :2:8)",
        ),
    ];
    for (script, expected) in cases {
        assert_eq!(
            crate::error::stack_tests::stack_without_rust_positions(&uncaught(script)),
            expected,
            "{script}"
        );
    }
}

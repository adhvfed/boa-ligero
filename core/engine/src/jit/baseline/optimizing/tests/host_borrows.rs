use crate::{Context, JsValue, NativeFunction, Source, jit::JitThresholds, js_string};

#[test]
fn active_borrow_gates_baseline_leaf_osr_and_nested_calls() {
    use crate::object::builtins::JsFunction;

    fn get_fn(ctx: &mut Context, name: crate::JsString) -> JsFunction {
        let obj = ctx
            .global_object()
            .get(name, ctx)
            .expect("global function")
            .as_object()
            .expect("function object");
        JsFunction::from_object(obj).expect("JsFunction")
    }

    let mut ctx = Context::builder().jit(true).build().expect("JIT context");
    ctx.with_jit_backend_mut(|backend| backend.optimizing = None)
        .expect("baseline");
    ctx.set_jit_thresholds(JitThresholds {
        function_entries: 4,
        loop_backedges: 2,
    });

    let host_reenter = NativeFunction::from_fn_ptr(|_this, args, ctx| {
        let obj = args[0].as_object().expect("borrowed target");
        let callee =
            JsFunction::from_object(args[1].as_object().expect("callee")).expect("JsFunction");
        let hold_borrow = args[2].as_boolean().unwrap_or(false);
        let _shared = hold_borrow.then(|| obj.borrow());
        assert_eq!(boa_gc::jit::has_active_borrows(), hold_borrow);
        callee.call(
            &JsValue::undefined(),
            &[obj.clone().into(), JsValue::from(1)],
            ctx,
        )
    });
    ctx.register_global_builtin_callable(js_string!("hostBorrowAndCall"), 3, host_reenter)
        .expect("register hostBorrowAndCall");

    ctx.eval(Source::from_bytes(
        r#"
        var arr = [10, 20, 30];
        function readLeaf(a, i) { return a[i]; }
        function relayLeaf(a, i) { return readLeaf(a, i); }
        function sumLoop(limit) {
            let total = 0;
            for (let i = 0; i < limit; i++) {
                total = (total + i) | 0;
            }
            return total;
        }
        function outerHost(a, hold) {
            return hostBorrowAndCall(a, relayLeaf, hold);
        }
        for (let i = 0; i < 16; i++) {
            if (relayLeaf(arr, 1) !== 20 || outerHost(arr, false) !== 20) {
                throw Error("baseline warmup");
            }
        }
        if (sumLoop(64) !== 2016) {
            throw Error("osr warmup");
        }
        "#,
    ))
    .expect("baseline warmup");

    let arr = ctx
        .global_object()
        .get(js_string!("arr"), &mut ctx)
        .expect("arr")
        .as_object()
        .expect("array object");
    let relay_fn = get_fn(&mut ctx, js_string!("relayLeaf"));
    let loop_fn = get_fn(&mut ctx, js_string!("sumLoop"));
    let outer_fn = get_fn(&mut ctx, js_string!("outerHost"));

    let warm = ctx.jit_stats().expect("JIT counters");
    assert!(
        warm.native_entries > 0 && warm.native_leaf_entries > 0 && warm.osr.entries > 0,
        "{warm:?}"
    );

    {
        let _shared = arr.borrow();
        assert!(boa_gc::jit::has_active_borrows());
        assert_eq!(
            relay_fn
                .call(
                    &JsValue::undefined(),
                    &[arr.clone().into(), JsValue::from(1)],
                    &mut ctx,
                )
                .expect("shared borrow relayLeaf"),
            JsValue::from(20)
        );
        assert_eq!(
            loop_fn
                .call(&JsValue::undefined(), &[JsValue::from(64)], &mut ctx)
                .expect("shared borrow sumLoop"),
            JsValue::from(2016)
        );
        let during = ctx.jit_stats().expect("JIT counters");
        assert_eq!(during.native_entries, warm.native_entries);
        assert_eq!(during.native_leaf_entries, warm.native_leaf_entries);
        assert_eq!(during.osr.entries, warm.osr.entries);
    }
    assert!(!boa_gc::jit::has_active_borrows());

    let leaf_before_nested = ctx.jit_stats().expect("JIT counters").native_leaf_entries;
    assert_eq!(
        outer_fn
            .call(
                &JsValue::undefined(),
                &[arr.clone().into(), JsValue::from(true)],
                &mut ctx,
            )
            .expect("nested host borrow call"),
        JsValue::from(20)
    );
    assert!(!boa_gc::jit::has_active_borrows());
    assert_eq!(
        ctx.jit_stats().expect("JIT counters").native_leaf_entries,
        leaf_before_nested,
        "nested call under active host borrow must not enter prepared native leaf"
    );

    let before_resume = ctx.jit_stats().expect("JIT counters");
    assert_eq!(
        outer_fn
            .call(
                &JsValue::undefined(),
                &[arr.clone().into(), JsValue::from(false)],
                &mut ctx,
            )
            .expect("resumed nested call"),
        JsValue::from(20)
    );
    assert_eq!(
        loop_fn
            .call(&JsValue::undefined(), &[JsValue::from(64)], &mut ctx)
            .expect("resumed sumLoop"),
        JsValue::from(2016)
    );
    let after = ctx.jit_stats().expect("JIT counters");
    assert!(
        after.native_entries > before_resume.native_entries,
        "{after:?}"
    );
    assert!(
        after.native_leaf_entries > before_resume.native_leaf_entries,
        "{after:?}"
    );
    assert!(after.osr.entries > before_resume.osr.entries, "{after:?}");
}

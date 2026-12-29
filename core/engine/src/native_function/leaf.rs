//! Leaf functions: shortcuts for built-ins that need no engine state.
//!
//! A leaf takes the same `this` and arguments as its built-in. It handles only the inputs for
//! which the built-in cannot run user code, throw, or change the realm, such as numbers for
//! `Math.floor`. For any other input it returns `None` before it changes anything, and the call
//! runs the built-in as usual.
//!
//! The call checks the leaf before it saves the realm, the active function and the native
//! backtrace entry. None of the three can be observed from a leaf.

use std::sync::OnceLock;

use super::NativeFunctionPointer;
use crate::{
    Context, JsValue,
    builtins::{
        Array, Map, OrdinaryObject, Set, math::Math, string::String as JsStringBuiltin,
        weak_map::WeakMap,
    },
};

/// The shortcut of a built-in. It receives the `this` value and the arguments of the call.
pub(crate) type LeafFunction = fn(&JsValue, &[JsValue], &Context) -> Option<JsValue>;

/// Find the leaf of a built-in, by the address of its function.
pub(super) fn leaf_for(function: NativeFunctionPointer) -> Option<LeafFunction> {
    static TABLE: OnceLock<Box<[(usize, LeafFunction)]>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table: Vec<(usize, LeafFunction)> = Vec::new();
        let mut register = |function: NativeFunctionPointer, leaf: LeafFunction| {
            table.push((function as usize, leaf));
        };
        Math::register_leaves(&mut register);
        JsStringBuiltin::register_leaves(&mut register);
        Array::register_leaves(&mut register);
        Map::register_leaves(&mut register);
        Set::register_leaves(&mut register);
        WeakMap::register_leaves(&mut register);
        OrdinaryObject::register_leaves(&mut register);
        table.sort_by_key(|(address, _)| *address);
        table.dedup_by_key(|(address, _)| *address);
        table.into_boxed_slice()
    });
    let address = function as usize;
    table
        .binary_search_by_key(&address, |(address, _)| *address)
        .ok()
        .map(|index| table[index].1)
}

/// Compare the string returned by `script` with and without leaves in the
/// interpreter and, when available, the JIT. Count interpreter leaf calls.
#[cfg(test)]
pub(crate) fn run_with_and_without_leaves(script: &str) -> u64 {
    use crate::Source;

    // Count VM leaves in the interpreter. Once a recursive function gets
    // hot, JIT intrinsics can replace most of these calls without entering
    // the VM leaf path at all. Check the JIT result independently below.
    let mut with = Context::default();
    #[cfg(feature = "jit")]
    with.disable_jit();
    let expected = with
        .eval(Source::from_bytes(script))
        .expect("the script must not throw");
    let mut without = Context::default();
    #[cfg(feature = "jit")]
    without.disable_jit();
    without.vm.disabled.leaves = true;
    let actual = without
        .eval(Source::from_bytes(script))
        .expect("the script must not throw");
    assert!(
        JsValue::strict_equals(&expected, &actual),
        "with leaves: {expected:?}\nwithout leaves: {actual:?}"
    );
    assert_eq!(without.vm.native_builtin_fast_calls, 0);
    #[cfg(feature = "jit")]
    for disabled in [false, true] {
        let mut optimized = Context::default();
        optimized.vm.disabled.leaves = disabled;
        let result = optimized
            .eval(Source::from_bytes(script))
            .expect("JIT program");
        assert_eq!(result, expected, "JIT with leaves disabled = {disabled}");
        if disabled {
            assert_eq!(optimized.vm.native_builtin_fast_calls, 0);
        }
    }
    with.vm.native_builtin_fast_calls
}

/// A leaf needs as much room under the call depth limit as the call that it replaces.
#[test]
fn leaves_stop_at_the_call_depth_limit() {
    let completed = run_with_and_without_leaves(
        r#"
        const results = [];
        const list = [];
        const calls = {
            sqrt() { return Math.sqrt(4); },
            push() { return list.push(1); },
            char() { return "abc".charCodeAt(1); },
        };
        for (const name in calls) {
            let entered = 0, finished = 0;
            const run = name === "sqrt" ? () => { entered++; Math.sqrt(4); finished++; run(); }
                : name === "push" ? () => { entered++; list.push(1); finished++; run(); }
                : () => { entered++; "abc".charCodeAt(1); finished++; run(); };
            for (let i = 0; i < 3; i++) calls[name]();
            (function () { try { run(); } catch (e) { results.push(name, e.name); } })();
            // The deepest frame calls the built-in and gets the error from that call.
            results.push(entered - finished);
        }
        results.join()
        "#,
    );
    assert!(completed > 300, "{completed} calls ran as leaves");
}

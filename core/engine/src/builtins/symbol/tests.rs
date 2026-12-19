use crate::{JsValue, TestAction, run_test_actions};
use boa_macros::js_str;
use indoc::indoc;

#[test]
fn call_symbol_and_check_return_type() {
    run_test_actions([TestAction::assert_with_op("Symbol()", |val, _| {
        val.is_symbol()
    })]);
}

#[test]
fn print_symbol_expect_description() {
    run_test_actions([TestAction::assert_eq(
        "String(Symbol('Hello'))",
        js_str!("Symbol(Hello)"),
    )]);
}

#[test]
fn symbol_access() {
    run_test_actions([
        TestAction::run(indoc! {r#"
                var x = {};
                var sym1 = Symbol("Hello");
                var sym2 = Symbol("Hello");
                x[sym1] = 10;
                x[sym2] = 20;
            "#}),
        TestAction::assert_eq("x[sym1]", 10),
        TestAction::assert_eq("x[sym2]", 20),
        TestAction::assert_eq("x['Symbol(Hello)']", JsValue::undefined()),
    ]);
}

#[test]
fn concurrent_first_use_publishes_one_symbol_with_its_key() {
    use std::{sync::Barrier, thread};

    const THREADS: usize = 8;
    const KEYS: usize = 128;
    let registry = super::GlobalSymbolRegistry::new();
    let start = Barrier::new(THREADS);
    let batches = thread::scope(|scope| {
        let workers: [_; THREADS] = std::array::from_fn(|_| {
            scope.spawn(|| {
                let mut batch = Vec::with_capacity(KEYS);
                for i in 0..KEYS {
                    let key = crate::JsString::from(format!("shared key {i}"));
                    start.wait();
                    let symbol = registry.get_or_create_symbol(&key).unwrap();
                    let published = registry.get_key(&symbol).as_ref() == Some(&key);
                    batch.push((symbol, published));
                }
                batch
            })
        });
        workers.map(|worker| worker.join().unwrap())
    });

    for batch in &batches {
        for ((symbol, published), (first, _)) in batch.iter().zip(&batches[0]) {
            assert!(
                *published,
                "Symbol.keyFor must work immediately after Symbol.for"
            );
            assert_eq!(symbol, first);
        }
    }
    assert_eq!(registry.keys.len(), KEYS);
    assert_eq!(registry.symbols.len(), KEYS);
}

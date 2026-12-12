#![allow(unused_crate_dependencies)]

//! A thread can keep a `Context` and its objects in a thread-local that is destroyed after the
//! collector's own thread-local. Dropping them then must not touch the collector's memory.

use std::cell::RefCell;

use boa_engine::{Context, JsValue, Source};

thread_local! {
    static KEPT: RefCell<Option<(Context, JsValue)>> = const { RefCell::new(None) };
}

#[test]
fn a_context_kept_in_a_thread_local_outlives_the_collector() {
    std::thread::spawn(|| {
        // KEPT is registered before the collector's thread-local, so it is destroyed after it.
        KEPT.with(|kept| {
            let mut context = Context::default();
            let value = context
                .eval(Source::from_bytes(
                    "var keep = []; for (var i = 0; i < 1000; i++) keep.push({ k: i, r: [i] }); \
                     ({ a: 1, b: 2, c: 3, d: 4, e: 5, list: keep })",
                ))
                .expect("the script runs");
            *kept.borrow_mut() = Some((context, value));
        });
    })
    .join()
    .expect("the thread exits without a panic");
}

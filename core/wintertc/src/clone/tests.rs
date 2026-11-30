use boa_engine::{Context, Source};
use std::thread;

/// Runs `script` with `structuredClone` on a thread with a small native stack.
fn run(script: &'static str) -> String {
    thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let mut context = Context::default();
            super::register(None, &mut context).expect("structuredClone should register");
            context
                .eval(Source::from_bytes(script))
                .expect("the script should run")
                .to_string(&mut context)
                .expect("the result should convert")
                .to_std_string_escaped()
        })
        .expect("the thread should start")
        .join()
        .expect("the thread should not panic")
}

#[test]
fn deeply_nested_values_clone_or_throw_a_range_error() {
    let script = "
        var r = [];
        for (var n of [10, 500, 100000]) {
            var a = []; for (var i = 0; i < n; i++) a = [a];
            var o = {}; for (var i = 0; i < n; i++) o = {o: o};
            for (var v of [a, o]) {
                try {
                    var copy = structuredClone(v), depth = 0;
                    while (copy !== undefined && (Array.isArray(copy) ? copy.length : copy.o)) { copy = Array.isArray(copy) ? copy[0] : copy.o; depth++; }
                    r.push(depth);
                } catch (e) { r.push(e.name); }
            }
        }
        r.join()
    ";
    assert_eq!(run(script), "10,10,500,500,RangeError,RangeError");
}

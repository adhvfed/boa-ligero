//! The frames of errors: the position in the text of an error, the native function that
//! threw, and the frames as data.

use std::path::Path;

use crate::{
    Context, JsError, JsValue, Source, builtins::promise::PromiseState, js_string, module::Module,
    vm::SourcePath,
};
use indoc::indoc;

/// Keep JavaScript positions exact. With native backtraces, validate the Rust
/// source positions without tying these tests to particular lines of Rust.
pub(crate) fn stack_without_rust_positions(stack: &str) -> String {
    if !cfg!(feature = "native-backtrace") {
        return stack.to_owned();
    }
    let mut result = String::with_capacity(stack.len());
    for line in stack.split_inclusive('\n') {
        assert!(!line.trim_end().ends_with(" (native)"), "{line}");
        if let Some((name, location)) = line.split_once(" (native at ") {
            let location = location.trim_end().strip_suffix(')').expect("native frame");
            let mut parts = location.rsplitn(3, ':');
            for part in ["column", "line"] {
                let number = parts.next().expect(part).parse::<u32>().expect(part);
                assert!(number > 0, "{line}");
            }
            assert!(
                parts
                    .next()
                    .and_then(|path| Path::new(path).extension())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("rs")),
                "{line}"
            );
            result.push_str(name);
            result.push_str(" (native)");
            if line.ends_with('\n') {
                result.push('\n');
            }
        } else {
            result.push_str(line);
        }
    }
    result
}

/// Run each `(path, code)` in order in one context. Returns the error that the last one
/// throws, or else the value that it stores in `caught` once the jobs have run.
fn thrown(sources: &[(&str, &str)]) -> JsError {
    let context = &mut Context::default();
    let ((path, code), setup) = sources.split_last().expect("at least one source");
    for (path, code) in setup {
        context
            .eval(Source::from_bytes(code).with_path(Path::new(path)))
            .expect("the setup runs");
    }
    let result = context.eval(Source::from_bytes(code).with_path(Path::new(path)));
    context.run_jobs().expect("the jobs run");
    if let Err(error) = result {
        return error;
    }
    let caught = context
        .global_object()
        .get(js_string!("caught"), context)
        .expect("read `caught`");
    assert!(
        !caught.is_undefined(),
        "the script stores an error in `caught`"
    );
    JsError::from_opaque(caught)
}

/// Each frame as `name path:line:col`, or `name native`, from the innermost.
fn frames(error: &JsError) -> Vec<String> {
    error
        .stack_frames()
        .iter()
        .map(|frame| {
            let name = frame.function_name.to_std_string_escaped();
            if frame.is_native {
                return format!("{name} native");
            }
            let path = match &frame.path {
                SourcePath::Path(path) => path.display().to_string(),
                SourcePath::Eval => "eval".to_owned(),
                SourcePath::Json => "json".to_owned(),
                SourcePath::None => "none".to_owned(),
            };
            match frame.position {
                Some(position) => format!(
                    "{name} {path}:{}:{}",
                    position.line_number(),
                    position.column_number()
                ),
                None => format!("{name} {path}:?:?"),
            }
        })
        .collect()
}

/// The first line of the text of the error, which ends with the position of the error.
fn first_line(error: &JsError) -> String {
    error
        .to_string()
        .lines()
        .next()
        .expect("the text has a line")
        .to_owned()
}

#[test]
fn an_error_in_a_callback_shows_the_callback() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            [1].map(function cb() {
              return null.x;
            });
        "#},
    )]);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (app.js:2:15)"
    );
    assert_eq!(
        frames(&error),
        ["cb app.js:2:15", "map native", "<main> app.js:1:8"]
    );
}

#[test]
fn an_error_in_a_callback_from_another_script_shows_the_callback() {
    // `lib.js` calls the callback that `app.js` gave it, from its own top-level code. The
    // text shows the line in `app.js` where the error is, not the call in `lib.js`.
    let error = thrown(&[
        (
            "app.js",
            indoc! {r#"
                function onReady() {
                  return null.y;
                }
            "#},
        ),
        (
            "lib.js",
            indoc! {r#"
                function run(callback) {
                  return callback();
                }
                run(onReady);
            "#},
        ),
    ]);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (app.js:2:15)"
    );
    assert_eq!(
        frames(&error),
        [
            "onReady app.js:2:15",
            "run lib.js:2:18",
            "<main> lib.js:4:4"
        ]
    );
}

#[test]
fn an_error_in_a_getter_shows_the_getter() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            const o = {
              get g() {
                throw new RangeError("getter");
              },
            };
            try { o.g; } catch (e) { caught = e; }
        "#},
    )]);
    assert_eq!(first_line(&error), "RangeError: getter (app.js:3:11)");
    assert_eq!(frames(&error), ["get g app.js:3:11", "<main> app.js:6:9"]);
}

#[test]
fn an_error_in_a_function_that_apply_calls_shows_the_function() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            function f() {
              return undefined.z;
            }
            f.apply(null, []);
        "#},
    )]);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (app.js:2:20)"
    );
    assert_eq!(frames(&error)[0], "f app.js:2:20");
}

#[test]
fn an_error_in_a_promise_job_shows_the_job() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            Promise.resolve().then(function job() {
              return null.p;
            }).catch((e) => { caught = e; });
        "#},
    )]);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (app.js:2:15)"
    );
    assert_eq!(frames(&error)[0], "job app.js:2:15");
}

#[test]
fn an_error_in_eval_code_shows_the_eval_code() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            function caller() {
              return eval("function inEval() {\n  return null.e;\n}\ninEval()");
            }
            caller();
        "#},
    )]);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (eval at :2:15)"
    );
    assert_eq!(
        frames(&error),
        [
            "inEval eval:2:15",
            "<eval> eval:4:7",
            "caller app.js:2:14",
            "<main> app.js:4:7"
        ]
    );
}

#[test]
fn an_error_in_a_module_shows_the_module() {
    let context = &mut Context::default();
    let source = Source::from_bytes(indoc! {r#"
        function inModule() {
          return null.m;
        }
        inModule();
    "#})
    .with_path(Path::new("mod.js"));
    let module = Module::parse(source, None, context).expect("the module parses");
    let promise = module.load_link_evaluate(context);
    context.run_jobs().expect("the jobs run");
    let PromiseState::Rejected(reason) = promise.state() else {
        panic!("the module throws");
    };
    let error = JsError::from_opaque(reason);
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (mod.js:2:15)"
    );
    assert_eq!(
        frames(&error)[..2],
        ["inModule mod.js:2:15", "<main> mod.js:4:9"]
    );
}

#[test]
fn a_native_function_that_throws_has_its_own_frame() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            function f() {
              return Object.keys(null);
            }
            f();
        "#},
    )]);
    // The text shows the call in `f`, and the stack names the built-in above it.
    assert_eq!(
        first_line(&error),
        "TypeError: cannot convert 'null' or 'undefined' to object (app.js:2:21)"
    );
    assert_eq!(
        frames(&error),
        ["keys native", "f app.js:2:21", "<main> app.js:4:2"]
    );
}

#[test]
fn the_stack_property_names_the_native_function_that_threw() {
    let context = &mut Context::default();
    let stack = context
        .eval(
            Source::from_bytes(indoc! {r#"
                function f() {
                  try { Object.keys(null); } catch (e) { return e.stack; }
                }
                f();
            "#})
            .with_path(Path::new("app.js")),
        )
        .expect("the script runs");
    assert_eq!(
        stack_without_rust_positions(
            &stack
                .as_string()
                .expect("stack string")
                .to_std_string_escaped()
        ),
        "    at keys (native)\n    at f (app.js:2:20)\n    at <main> (app.js:4:2)\n"
    );
}

#[test]
fn a_native_function_that_a_native_function_calls_is_the_innermost_frame() {
    // `Reflect.apply` calls `Object.keys` without bytecode between them.
    let error = thrown(&[("app.js", "Reflect.apply(Object.keys, undefined, [null]);")]);
    assert_eq!(
        frames(&error),
        ["keys native", "apply native", "<main> app.js:1:14"]
    );
}

#[test]
fn a_native_constructor_that_throws_has_its_own_frame() {
    let error = thrown(&[("app.js", "new ArrayBuffer(-1);")]);
    assert_eq!(frames(&error), ["ArrayBuffer native", "<main> app.js:1:1"]);
}

#[test]
fn an_error_from_javascript_through_a_native_function_keeps_its_frames() {
    // The error of `cb` already has its frames when it leaves `map`.
    let error = thrown(&[(
        "app.js",
        "[1].map(function cb() { throw new Error('x'); });",
    )]);
    assert_eq!(
        frames(&error),
        ["cb app.js:1:31", "map native", "<main> app.js:1:8"]
    );
}

#[test]
fn an_anonymous_function_is_not_top_level_code_in_the_text() {
    let error = thrown(&[("app.js", "[1].map(() => null.x);")]);
    let text = error.to_string();
    assert!(text.contains("\n    at <anonymous> (app.js:1:"), "{text}");
}

#[test]
fn an_error_that_never_ran_has_no_frames() {
    let error = JsError::from_opaque(js_string!("x").into());
    assert_eq!(error.stack_frames(), Vec::new());
}

#[test]
fn the_frames_of_the_running_code_include_native_functions() {
    let context = &mut Context::default();
    context
        .register_global_callable(
            js_string!("frames"),
            0,
            crate::NativeFunction::from_fn_ptr(|_, _, context| {
                let names = context
                    .stack_frames()
                    .iter()
                    .map(|frame| frame.function_name.to_std_string_escaped())
                    .collect::<Vec<_>>()
                    .join(",");
                Ok(js_string!(names).into())
            }),
        )
        .expect("register `frames`");
    let names = context
        .eval(Source::from_bytes(
            "function f() { return [0].map(function g() { return frames(); })[0]; } f()",
        ))
        .expect("the script runs");
    assert_eq!(names, JsValue::from(js_string!("frames,g,map,f,<main>")));
}

#[test]
fn a_native_function_in_a_callback_of_a_native_function_has_its_own_frame() {
    let error = thrown(&[(
        "app.js",
        indoc! {r#"
            function f() {
              return [1].map((x) => JSON.parse("{"));
            }
            f();
        "#},
    )]);
    assert_eq!(
        frames(&error),
        [
            "parse native",
            " app.js:2:35",
            "map native",
            "f app.js:2:17",
            "<main> app.js:4:2"
        ]
    );
    let text = stack_without_rust_positions(&error.to_string());
    assert!(
        text.ends_with(
            "(app.js:2:35)\n    at parse (native)\n    at <anonymous> (app.js:2:35)\n    \
             at map (native)\n    at f (app.js:2:17)\n    at <main> (app.js:4:2)"
        ),
        "{text}"
    );
}

#[test]
fn a_native_function_without_a_name_is_anonymous_in_the_text() {
    // Module code runs from a promise job, whose function has no name.
    let context = &mut Context::default();
    let source = Source::from_bytes("null.m;").with_path(Path::new("mod.js"));
    let module = Module::parse(source, None, context).expect("the module parses");
    let promise = module.load_link_evaluate(context);
    context.run_jobs().expect("the jobs run");
    let PromiseState::Rejected(reason) = promise.state() else {
        panic!("the module throws");
    };
    let text = stack_without_rust_positions(&JsError::from_opaque(reason).to_string());
    assert!(text.ends_with("\n    at <anonymous> (native)"), "{text}");
}

/// The frames of the error that `f` in `code` throws. The script calls `f` 200 times, so the
/// JIT compiles it in builds with the JIT, and keeps the last error. Also returns whether the
/// JIT compiled a function.
fn frames_of_f(code: &str) -> (Vec<String>, bool) {
    let context = &mut Context::default();
    let source = format!(
        "{code}\nvar caught;\nfor (var i = 0; i < 200; i++) {{ try {{ f(); }} catch (e) {{ caught = e; }} }}"
    );
    context
        .eval(Source::from_bytes(&source).with_path(Path::new("case.js")))
        .expect("the script runs");
    context.run_jobs().expect("the jobs run");
    let caught = context
        .global_object()
        .get(js_string!("caught"), context)
        .expect("read `caught`");
    assert!(!caught.is_undefined(), "`f` throws:\n{code}");
    #[cfg(feature = "jit")]
    let compiled = context
        .jit_stats()
        .is_some_and(|stats| stats.native_compilations > 0);
    #[cfg(not(feature = "jit"))]
    let compiled = false;
    (frames(&JsError::from_opaque(caught)), compiled)
}

#[test]
fn an_error_from_a_name_shows_the_name() {
    // Each case is the code and the frame that shows the error: the innermost one, or for a
    // getter, the one that reads the name. The column is that of the name.
    let cases = [
        // A read of an undeclared name.
        ("function f() {\n  return 1 + nope;\n}", "f case.js:2:14"),
        (
            "function f() {\n  'use strict';\n  return 1 + nope;\n}",
            "f case.js:3:14",
        ),
        // Before the declaration: in a register, in an environment, of the script.
        (
            "function f() {\n  var a = 1 + x;\n  let x = 2;\n}",
            "f case.js:2:15",
        ),
        (
            "function f() {\n  function g() { return 1 + y; }\n  g();\n  let y;\n}",
            "g case.js:2:29",
        ),
        ("function f(a = b, b) {\n  return a;\n}", "f case.js:1:16"),
        (
            "function f(a = () => b, b = a()) {\n  return b;\n}",
            "a case.js:1:22",
        ),
        // `typeof` throws only for a name before its declaration.
        (
            "function f() {\n  var t = typeof z;\n  let z;\n}",
            "f case.js:2:11",
        ),
        // A write: of an undeclared name in strict code, before the declaration.
        (
            "function f() {\n  'use strict';\n  [nope] = [1];\n}",
            "f case.js:3:4",
        ),
        (
            "function f() {\n  'use strict';\n  for (nope of [1]) {}\n}",
            "f case.js:3:8",
        ),
        (
            "function f() {\n  var v = 1;\n  w = v;\n  let w;\n}",
            "f case.js:3:3",
        ),
        // `with`, and a name in a closure.
        (
            "function f() {\n  with ({}) {\n    return 1 + nope;\n  }\n}",
            "f case.js:3:16",
        ),
        (
            "function f() {\n  var k = 1;\n  return (function () {\n    return k + nope;\n  })();\n}",
            " case.js:4:16",
        ),
        // In the run of call operands: the function, an argument, a method's argument.
        (
            "function c() {}\nfunction f() {\n  return c(1) + nope();\n}",
            "f case.js:3:17",
        ),
        (
            "function c() {}\nfunction f() {\n  return c(1, 2, nope);\n}",
            "f case.js:3:18",
        ),
        (
            "var o = { m() {} };\nfunction f() {\n  return o.m(1, nope);\n}",
            "f case.js:3:17",
        ),
        (
            "function c() {}\nfunction f() {\n  function g() { return c(1, w); }\n  g();\n  let w;\n}",
            "g case.js:3:30",
        ),
        // A generator after `yield`.
        (
            "function* gen() {\n  yield 1;\n  yield 1 + nope;\n}\nfunction f() {\n  var it = gen();\n  it.next();\n  it.next();\n}",
            "gen case.js:3:13",
        ),
        // `eval` code.
        (
            "function f() {\n  eval('1;\\n  1 + nope');\n}",
            "<eval> eval:2:7",
        ),
    ];
    let mut compiled_any = false;
    for (code, expected) in cases {
        let (frames, compiled) = frames_of_f(code);
        compiled_any |= compiled;
        assert_eq!(frames[0], expected, "{code}");
    }
    // In builds with the JIT, the cases also ran as compiled code.
    assert_eq!(compiled_any, cfg!(feature = "jit"));
}

#[test]
fn an_error_from_a_getter_of_a_name_shows_the_name_in_the_reader() {
    let setup = "Object.defineProperty(globalThis, 'boom', {\n  get() { throw new Error('get'); },\n  configurable: true,\n});\n";
    let cases = [
        ("function f() {\n  return 1 + boom;\n}", "f case.js:6:14"),
        ("function f() {\n  return typeof boom;\n}", "f case.js:6:10"),
        (
            "function c() {}\nfunction f() {\n  return c(1, boom);\n}",
            "f case.js:7:15",
        ),
        (
            "var w = { get boom() { throw new Error('with'); } };\nfunction f() {\n  with (w) {\n    return 1 + boom;\n  }\n}",
            "f case.js:8:16",
        ),
        (
            "var p = new Proxy({}, { has(t, k) { if (k === 'q') throw new Error('has'); return false; } });\nfunction f() {\n  with (p) {\n    return q;\n  }\n}",
            "f case.js:8:12",
        ),
    ];
    for (code, expected) in cases {
        let code = format!("{setup}{code}");
        let (frames, _) = frames_of_f(&code);
        assert_eq!(frames[1], expected, "{code}");
    }
}

#[test]
fn an_error_from_a_name_in_global_code_or_a_module_shows_the_name() {
    let error = thrown(&[("app.js", "var a = 1;\nlet b = a + nope;")]);
    assert_eq!(frames(&error), ["<main> app.js:2:13"]);
    let error = thrown(&[("app.js", "var a = 1;\na + late;\nlet late;")]);
    assert_eq!(frames(&error), ["<main> app.js:2:5"]);

    let context = &mut Context::default();
    let source = Source::from_bytes("const a = 1;\nexport const b = a + nope;")
        .with_path(Path::new("module.js"));
    let module = Module::parse(source, None, context).expect("the module parses");
    let promise = module.load_link_evaluate(context);
    context.run_jobs().expect("the jobs run");
    let PromiseState::Rejected(reason) = promise.state() else {
        panic!("the module throws");
    };
    assert_eq!(
        frames(&JsError::from_opaque(reason))[0],
        "<main> module.js:2:22"
    );
}

#[test]
fn an_async_function_shows_the_name_after_await() {
    let error = thrown(&[(
        "app.js",
        "var caught;\nasync function f() {\n  await null;\n  return 1 + nope;\n}\nf().catch((e) => { caught = e; });",
    )]);
    assert_eq!(frames(&error)[0], "f app.js:4:14");
}

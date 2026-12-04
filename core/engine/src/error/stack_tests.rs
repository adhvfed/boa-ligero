//! The frames of errors: the position in the text of an error, the native function that
//! threw, and the frames as data.

use std::path::Path;

use crate::{
    Context, JsError, JsValue, Source, builtins::promise::PromiseState, js_string, module::Module,
    vm::SourcePath,
};
use indoc::indoc;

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
        stack,
        JsValue::from(js_string!(
            "    at keys (native)\n    at f (app.js:2:20)\n    at <main> (app.js:4:2)\n"
        ))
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
    let text = error.to_string();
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
    let text = JsError::from_opaque(reason).to_string();
    assert!(text.ends_with("\n    at <anonymous> (native)"), "{text}");
}

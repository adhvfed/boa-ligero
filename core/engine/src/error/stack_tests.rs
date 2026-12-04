//! The frames of errors: the position in the text of an error, the native function that
//! threw, and the frames as data.

use std::path::Path;

use crate::{Context, JsError, JsValue, Source, js_string, vm::SourcePath};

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

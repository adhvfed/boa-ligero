//! The frames of a stack trace, as data.

use boa_ast::Position;

use crate::{JsString, vm::SourcePath};

/// One frame of a stack trace: a call of a function, or the top-level code of a script,
/// a module or an `eval` that runs.
///
/// [`JsError::stack_frames`][crate::JsError::stack_frames] returns the frames of an error,
/// and [`Context::stack_frames`][crate::Context::stack_frames] the frames that run now.
/// The `stack` property of an `Error` object is a text made from the same frames, one
/// `at <function> (<path>:<line>:<column>)` line for each of them.
///
/// # Examples
///
/// ```
/// # use boa_engine::{Context, Source};
/// # use boa_engine::vm::SourcePath;
/// # use std::path::Path;
/// let context = &mut Context::default();
/// let code = "function f() {\n  return [1].map((x) => {\n    throw new Error('x');\n  });\n}\nf();";
/// let source = Source::from_bytes(code).with_path(Path::new("https://example.com/app.js"));
/// let error = context.eval(source).unwrap_err();
/// let frames = error.stack_frames();
///
/// // The innermost frame comes first: the arrow function, which has no name, where it
/// // makes the error on line 3.
/// assert!(frames[0].function_name.is_empty());
/// assert!(!frames[0].is_native);
/// let SourcePath::Path(path) = &frames[0].path else { unreachable!() };
/// assert_eq!(path.to_str(), Some("https://example.com/app.js"));
/// let position = frames[0].position.unwrap();
/// assert_eq!((position.line_number(), position.column_number()), (3, 11));
///
/// // Below it, the built-in that called the arrow function, then the call of `map` in `f`.
/// assert!(frames[1].is_native);
/// assert_eq!(frames[1].function_name.to_std_string_escaped(), "map");
/// assert_eq!(frames[2].function_name.to_std_string_escaped(), "f");
/// assert_eq!(frames[2].position.unwrap().line_number(), 2);
///
/// // Last, the top-level code of the script, where it calls `f`.
/// assert_eq!(frames[3].function_name.to_std_string_escaped(), "<main>");
/// assert_eq!(frames[3].position.unwrap().line_number(), 6);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StackFrame {
    /// The name of the function.
    ///
    /// The top-level code of a script or a module has the name `<main>`, and the code
    /// that `eval` runs has the name `<eval>`. A function without a name, such as an
    /// arrow function that is passed as an argument, has an empty name.
    pub function_name: JsString,

    /// The source of the code:
    ///
    /// - A classic script or a module, and the functions in it: [`SourcePath::Path`] with
    ///   the path that the embedder gave its source with
    ///   [`Source::with_path`][crate::Source::with_path], unchanged. An embedder that
    ///   passes the URL of the script, as in `Path::new(url)`, gets that URL back, and
    ///   `path.to_str()` returns its text. A source without a path has
    ///   [`SourcePath::None`].
    /// - Code that `eval` runs, and the functions in it: [`SourcePath::Eval`].
    /// - The body of a function that `new Function` or `Function()` makes:
    ///   [`SourcePath::None`].
    /// - A native function: [`SourcePath::None`].
    pub path: SourcePath,

    /// The line and column in the source, both counted from 1. For a frame below the
    /// innermost one, this is the position of the call to the frame above it. It is
    /// `None` for a native function, and for code that has no position for the
    /// instruction that runs.
    pub position: Option<Position>,

    /// Whether the frame is a function that the engine or the embedder implements in Rust,
    /// such as `Object.keys`, rather than JavaScript code.
    pub is_native: bool,
}

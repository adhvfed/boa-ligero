//! Prints the compiled bytecode of each script, nested functions included.
//!
//! A parser, optimizer or compiler change that should not change behaviour
//! must leave this output identical on a corpus of real scripts.
//!
//! Run with:
//! `cargo run --release -p boa_examples --bin bytecode_dump -- out_dir file.js...`
//!
//! Each `file.js` gets `out_dir/<n>.txt`: the bytecode, or the parse or
//! compile error. A file that fails to parse as a script is retried as a
//! module. Files are numbered in the order given.

use std::{env, fs, path::PathBuf};

use boa_engine::{Context, Source, module::Module, script::Script};

fn main() {
    let mut args = env::args_os().skip(1);
    let Some(out_dir) = args.next().map(PathBuf::from) else {
        eprintln!("usage: bytecode_dump <out_dir> <file.js>...");
        return;
    };
    fs::create_dir_all(&out_dir).expect("failed to create the output directory");

    for (index, path) in args.map(PathBuf::from).enumerate() {
        let source = fs::read(&path).expect("failed to read script");
        let mut context = Context::default();
        let text = match Script::parse(Source::from_bytes(&source), None, &mut context) {
            // Scripts with `import` or `export` are ES modules. Their bytecode
            // only exists after linking, so record whether they parse.
            Err(error) => match Module::parse(Source::from_bytes(&source), None, &mut context) {
                Ok(_) => "module: parsed\n".to_owned(),
                Err(module_error) => {
                    format!("parse error: {error}\nmodule parse error: {module_error}\n")
                }
            },
            Ok(script) => match script.codeblock(&mut context) {
                Err(error) => format!("compile error: {error}\n"),
                Ok(code) => {
                    code.compile_lazy_functions(&mut context);
                    code.display_tree()
                }
            },
        };
        let out = out_dir.join(format!("{index:04}.txt"));
        fs::write(&out, format!("{}\n{text}", path.display())).expect("failed to write dump");
    }
}

//! Measures repeated parse and compile time for a local JavaScript bundle.
//!
//! Run with:
//! `cargo run --release -p boa_examples --bin bundle_bench -- path/to/bundle.js [iterations] [--eager]`
//!
//! `--eager` turns lazy parsing and compiling off. On macOS, the output also
//! has the instructions the main thread retired for parse and compile, in the
//! median iteration. Worker threads that validate skipped function bodies are
//! not counted there; `/usr/bin/time -l` counts the whole process.

use std::{
    env, fs,
    path::PathBuf,
    time::{Duration, Instant},
};

use boa_engine::{Context, Source, script::Script};

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() {
    let eager = env::args_os().any(|arg| arg == "--eager");
    let mut args = env::args_os().skip(1).filter(|arg| arg != "--eager");
    let Some(path) = args.next().map(PathBuf::from) else {
        eprintln!("usage: bundle_bench <bundle.js> [iterations]");
        return;
    };
    let iterations = args
        .next()
        .map(|value| {
            value
                .to_string_lossy()
                .parse::<usize>()
                .expect("iterations must be a positive integer")
        })
        .unwrap_or(15);
    assert!(iterations > 0, "iterations must be positive");

    let source = fs::read(&path).expect("failed to read bundle");
    let mut context_samples = Vec::with_capacity(iterations);
    let mut parse_samples = Vec::with_capacity(iterations);
    let mut compile_samples = Vec::with_capacity(iterations);
    let mut total_samples = Vec::with_capacity(iterations);
    let mut parse_instructions = Vec::with_capacity(iterations);
    let mut compile_instructions = Vec::with_capacity(iterations);

    for _ in 0..iterations {
        // A browser document starts with a fresh realm and interner. Reusing
        // one here would make later iterations unrealistically benefit from
        // all strings interned by the first parse.
        let total_start = Instant::now();
        let start = Instant::now();
        let mut context = Context::default();
        context.set_lazy_functions(!eager);
        context_samples.push(start.elapsed());
        let start = Instant::now();
        let before = thread_instructions();
        let script = Script::parse(Source::from_bytes(&source), None, &mut context)
            .expect("failed to parse bundle");
        let after = thread_instructions();
        parse_samples.push(start.elapsed());
        parse_instructions.push(after.saturating_sub(before));

        let start = Instant::now();
        let before = thread_instructions();
        script
            .codeblock(&mut context)
            .expect("failed to compile bundle");
        let after = thread_instructions();
        compile_samples.push(start.elapsed());
        compile_instructions.push(after.saturating_sub(before));
        total_samples.push(total_start.elapsed());
    }

    let context = median(&mut context_samples);
    let parse = median(&mut parse_samples);
    let compile = median(&mut compile_samples);
    let total = median(&mut total_samples);
    parse_instructions.sort_unstable();
    compile_instructions.sort_unstable();
    println!(
        "{} bytes: context={context:.2?}, parse={parse:.2?}, compile={compile:.2?}, total={total:.2?}",
        source.len(),
    );
    if cfg!(target_os = "macos") {
        println!(
            "main thread instructions: parse={}, compile={}",
            parse_instructions[iterations / 2],
            compile_instructions[iterations / 2],
        );
    }
}

/// Returns the instructions the current thread retired so far, or 0 where
/// this is not known.
fn thread_instructions() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            /// Reads the performance counters of the current thread. With
            /// kind 1, `counts` receives the instructions and the cycles.
            fn thread_selfcounts(kind: i32, counts: *mut u64, size: usize) -> i32;
        }
        let mut counts = [0_u64; 2];
        // SAFETY: `counts` has room for the two counters that kind 1 writes.
        let status = unsafe { thread_selfcounts(1, counts.as_mut_ptr(), size_of_val(&counts)) };
        if status == 0 {
            return counts[0];
        }
    }
    0
}

//! Measures module parse time for a local JavaScript file, read from a
//! byte slice and from a reader.
//!
//! Run with:
//! `cargo run --release -p boa_examples --bin module_bench -- path/to/module.js [iterations]`

use std::{
    env, fs,
    path::PathBuf,
    time::{Duration, Instant},
};

use boa_engine::{Context, Module, Source};

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn main() {
    let mut args = env::args_os().skip(1);
    let Some(path) = args.next().map(PathBuf::from) else {
        eprintln!("usage: module_bench <module.js> [iterations]");
        return;
    };
    let iterations = args
        .next()
        .and_then(|value| value.to_string_lossy().parse::<usize>().ok())
        .unwrap_or(15);
    let source = fs::read(&path).expect("failed to read module");

    let mut slice = Vec::with_capacity(iterations);
    let mut reader = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut context = Context::default();
        let start = Instant::now();
        Module::parse(
            Source::from_bytes(&source).with_path(&path),
            None,
            &mut context,
        )
        .expect("failed to parse module");
        slice.push(start.elapsed());

        let mut context = Context::default();
        let start = Instant::now();
        Module::parse(
            Source::from_reader(source.as_slice(), Some(&path)),
            None,
            &mut context,
        )
        .expect("failed to parse module");
        reader.push(start.elapsed());
    }
    println!(
        "{} bytes: from_bytes={:.2?}, from_reader={:.2?}",
        source.len(),
        median(&mut slice),
        median(&mut reader),
    );
}

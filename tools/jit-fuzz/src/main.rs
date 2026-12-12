//! Runs generated programs in Boa's interpreter and in its JIT.
//!
//! ```text
//! boa_jit_fuzz [--seed N] [--count N] [--keep-going]
//! boa_jit_fuzz [--seed N] --print
//! boa_jit_fuzz [--seed N | --file PATH] --time [--mode NAME]
//! ```
//!
//! `--seed` is the first seed (default 0) and `--count` the number of seeds
//! (default 1000). `--print` writes the program of the first seed and stops.
//! `--time` runs the first seed in every configuration and says how long each
//! took and how much of the JIT it used. With `--file PATH` it runs that
//! program instead, and with `--mode NAME` only the configuration with that
//! name.
//! For a seed whose program the JIT runs differently, the tool writes a
//! reduced program to `jit-fuzz-<seed>.js` and exits with status 1.
//! `--keep-going` reports every such seed instead.
//!
//! Before each program runs, its seed goes to `jit-fuzz-running.txt`. When
//! compiled code crashes the process, that file holds the seed to look at.

#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::{env, fs, process::ExitCode};

use boa_engine as _; // Used by the library target.
use boa_jit_fuzz::{check, program, reduce};

fn main() -> ExitCode {
    let mut seed = 0_u64;
    let mut count = 1000_u64;
    let mut print = false;
    let mut file = None;
    let mut only_mode: Option<String> = None;
    let mut time = false;
    let mut keep_going = false;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let mut number = |name: &str| -> u64 {
            arguments
                .next()
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("{name} needs a number"))
        };
        match argument.as_str() {
            "--seed" => seed = number("--seed"),
            "--count" => count = number("--count"),
            "--file" => file = arguments.next(),
            "--mode" => only_mode = arguments.next(),
            "--print" => print = true,
            "--time" => time = true,
            "--keep-going" => keep_going = true,
            other => {
                eprintln!("boa_jit_fuzz does not know the argument {other}");
                return ExitCode::from(2);
            }
        }
    }
    if print {
        println!("{}", program(seed));
        return ExitCode::SUCCESS;
    }

    if time {
        let file_given = file.is_some();
        let source = file.map_or_else(
            || program(seed),
            |path| fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}")),
        );
        for mode in std::iter::once(boa_jit_fuzz::INTERPRETER).chain(boa_jit_fuzz::JIT_MODES) {
            if only_mode.as_deref().is_some_and(|name| name != mode.name) {
                continue;
            }
            let started = std::time::Instant::now();
            let (printed, jit_use) = boa_jit_fuzz::run_with_use(&source, mode);
            println!(
                "{}: {:?}, {} bytes printed, {jit_use:?}",
                mode.name,
                started.elapsed(),
                printed.len()
            );
            if file_given {
                println!("    {printed}");
            }
        }
        return ExitCode::SUCCESS;
    }

    // A program that runs for minutes is a fault of its own: a generated
    // program does a bounded amount of work.
    let running = std::sync::Arc::new(std::sync::Mutex::new((seed, std::time::Instant::now())));
    {
        let running = std::sync::Arc::clone(&running);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(5));
                let (seed, started) = *running.lock().expect("no panic holds the lock");
                if started.elapsed() > std::time::Duration::from_secs(300) {
                    eprintln!("seed {seed} has run for five minutes. Stopping.");
                    std::process::exit(3);
                }
            }
        });
    }

    let mut differences = 0_u64;
    for seed in seed..seed.saturating_add(count) {
        *running.lock().expect("no panic holds the lock") = (seed, std::time::Instant::now());
        drop(fs::write("jit-fuzz-running.txt", seed.to_string()));
        let source = program(seed);
        let Some(difference) = check(&source) else {
            continue;
        };
        differences += 1;
        let reduced = reduce(&source, difference.mode);
        let file = format!("jit-fuzz-{seed}.js");
        drop(fs::write(&file, &reduced));
        eprintln!(
            "seed {seed}: \"{}\" differs from the interpreter at {}\n  reduced program: {file}",
            difference.mode.name,
            difference.first_line()
        );
        if !keep_going {
            break;
        }
    }
    drop(fs::remove_file("jit-fuzz-running.txt"));
    if differences == 0 {
        println!("{count} programs from seed {seed}: the JIT agrees with the interpreter.");
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

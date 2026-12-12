//! Runs a fixed set of generated programs in the interpreter and the JIT.

use boa_engine as _; // Used by the library target.
use boa_jit_fuzz::{INTERPRETER, JIT_MODES, check, program, run, run_with_use};

#[test]
fn the_jit_agrees_with_the_interpreter_on_generated_programs() {
    for seed in 0..40 {
        let source = program(seed);
        if let Some(difference) = check(&source) {
            panic!(
                "seed {seed}: \"{}\" differs from the interpreter at {}",
                difference.mode.name,
                difference.first_line()
            );
        }
    }
}

#[test]
fn a_generated_program_parses_and_prints() {
    for seed in 0..40 {
        let printed = run(&program(seed), INTERPRETER);
        let ended_early = ["does not parse", "uncaught", "the engine panicked"]
            .iter()
            .any(|start| printed.starts_with(start));
        assert!(!ended_early, "seed {seed} printed: {printed}");
        // A program can throw a `TypeError`. A `ReferenceError` is a fault
        // of the generator, such as two uses of one name, and it skips the
        // rest of the program.
        assert!(
            !printed.contains("ReferenceError"),
            "seed {seed} printed: {printed}"
        );
        assert!(
            printed.contains("number "),
            "seed {seed} printed: {printed}"
        );
    }
}

#[test]
fn a_seed_always_gives_the_same_program() {
    assert_eq!(program(7), program(7));
    assert_ne!(program(7), program(8));
}

/// A change of the generator or of the JIT can keep the programs out of a
/// part of the JIT without a failure anywhere else.
#[test]
fn the_generated_programs_use_each_part_of_the_jit() {
    let mut compilations = 0;
    let mut entries = 0;
    let mut loop_compilations = 0;
    let mut loop_entries = 0;
    let mut deopts = 0;
    for seed in 0..40 {
        let (_, jit_use) = run_with_use(&program(seed), JIT_MODES[0]);
        compilations += jit_use.compilations;
        entries += jit_use.entries;
        loop_compilations += jit_use.loop_compilations;
        loop_entries += jit_use.loop_entries;
        deopts += jit_use.deopts;
    }
    assert!(compilations > 0, "no function was compiled");
    assert!(entries > 0, "no compiled function ran");
    assert!(loop_compilations > 0, "no typed loop was compiled");
    assert!(loop_entries > 0, "no compiled loop ran");
    assert!(deopts > 0, "compiled code never left for the interpreter");
}

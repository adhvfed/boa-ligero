# 11 — Toward V8 on real programs

The goal is Boa with its JIT at V8's speed on the V8 benchmark suite
(`benches/scripts/v8-benches`: crypto, deltablue, earley-boyer, navier-stokes,
raytrace, regexp, richards, splay). These are whole programs, so they measure
property access, calls, allocation and regular expressions together. The
microbenchmarks in `benches/scripts/microbench` are not a target: Boa
recognises several of their loops and computes the result without running
them, so they measure that recognition and nothing else.

## The scorecard

```sh
cargo build --release -p boa_benches --bin bench-compare-runner
node tools/bench-compare/v8-suite.mjs --rounds 3
```

`v8-suite.mjs` runs each benchmark on Boa's interpreter, Boa's JIT, V8
without its JIT (`node --jitless`) and full V8, and prints the median score
and the geometric means.

The scores are timed, so other work on the machine lowers them, and on this
shared machine they can move by a factor of three. To compare two builds,
count instructions instead:

```sh
node tools/bench-compare/v8-suite.mjs --instructions            # all four engines
BOA_RUNNER=<other build>/bench-compare-runner \
  node tools/bench-compare/v8-suite.mjs --instructions --boa-only
```

This runs each benchmark's `run()` a fixed number of times and prints the
instructions retired per iteration, which load barely changes. A change
lands only when it lowers this count. At the start, the counts in millions
per iteration were:

| benchmark | boa | boa-jit | v8-jitless | v8 |
|---|---:|---:|---:|---:|
| crypto | 6,116 | 6,358 | 1,382 | 48 |
| deltablue | 397 | 412 | 54 | 3 |
| earley-boyer | 6,671 | 7,158 | 612 | 60 |
| navier-stokes | 3,795 | 3,896 | 1,246 | 41 |
| raytrace | 1,936 | 1,976 | 215 | 19 |
| regexp | 18,828 | 18,772 | 336 | 110 |
| richards | 190 | 198 | 30 | 3 |
| splay | 81 | 84 | 15 | 2 |

Boa's interpreter does 8.1 times the work of V8's interpreter, and its JIT
does more work than the interpreter on every benchmark but regexp. Each stage below has a target on that output. A
stage is done when the target holds on a quiet machine, test262 has no new
failures with the JIT on and off, and the JIT's differential tests pass.

## Where the time goes

Profile of Boa's interpreter (`release-dbg` runner, macOS `sample`):

| Cost | Richards | DeltaBlue | Functions |
|---|---|---|---|
| Property reads through the inline cache | ~25% | ~15% | `InlineCache::get`, `try_ic_read_no_getter`, `handle_get_property_by_name` |
| Calls and returns | ~20% | ~25% | `push_frame`, `handle_return`, `function_call`, `handle_call`, `handle_this` |
| Instruction dispatch | 15% | 12% | `run_interpreter` |
| Thread-local lookups | 3% | 4% | `_tlv_get_addr`, spread over pointer copies and drops |

On earley-boyer, property writes without a cache (`ordinary_set`, 6%),
objects held as hash maps (`hashbrown`) and `malloc` add about 15%. The
regexp benchmark is 47 times slower than V8 without its JIT, against about 9
times for the others.

The JIT compiles a function only when it can lower every instruction itself,
and a loop only when every instruction in it is on a short list. Common
instructions (`x--`, `a.b`, `true`, `null`, calls) are not on it, so on six
of the eight benchmarks the JIT never runs native code. Where it does
(Richards, 2.1 million native entries), native code calls the same property
and call helpers as the interpreter and runs no faster.

So a JIT that covers every instruction but calls the interpreter's helpers
removes only dispatch, about 15%. The large factors come from native code
that does the common case itself: a shape check and a slot load for a
property read, a lean frame for a call, and numbers kept unboxed in machine
registers.

## Stages

Ratios are geometric means from `v8-suite.mjs`, written as how many times
faster V8 is. The starting point, Boa `82cb93ff` against Node 26.13 on an
M4 MacBook Air:

| benchmark | boa | boa-jit | v8-jitless | v8 |
|---|---:|---:|---:|---:|
| crypto | 385 | 438 | 2,252 | 79,333 |
| deltablue | 340 | 331 | 2,490 | 176,753 |
| earley-boyer | 823 | 809 | 10,830 | 125,450 |
| navier-stokes | 1,158 | 1,121 | 3,493 | 68,492 |
| raytrace | 737 | 391 | 7,187 | 124,466 |
| regexp | 106 | 110 | 5,102 | 20,841 |
| richards | 422 | 416 | 2,408 | 65,697 |
| splay | 1,365 | 1,327 | 11,645 | 68,868 |

`v8-jitless / boa` is 8.9, `v8-jitless / boa-jit` 9.6 and `v8 / boa-jit`
161. The JIT is slower than the interpreter on raytrace.

1. **Shared fast paths in the runtime.** The interpreter and every JIT helper
   use these, and Ligero runs the interpreter.
   - The inline cache hit for a property read: a shape compare and a slot
     load, with no hashing or generic lookup.
   - An inline cache for property writes, including adding a property along
     a known shape transition.
   - Calls: frame push and return without per-call allocation, `this`
     binding without a generic path.
   - No thread-local access on the hot path.

   Target: `v8-jitless / boa` at or below 5.

2. **A JIT that compiles every hot function.** Each instruction the native
   lowering does not handle becomes a call to its interpreter handler in
   place, with native control flow around it: jumps and loops stay in native
   code. Calls run the callee to completion through a helper, natively when
   the callee is compiled. Values the native code holds in machine registers
   are written back to the VM registers before such a call.

   Target: no benchmark with zero native entries, `boa-jit / boa` at or
   above 1.3.

3. **Native fast paths in JIT code.** Property reads and writes by name check
   the shape recorded by the inline cache inline and load or store the slot
   directly. Native code calls compiled callees directly with a lean frame.
   Integer and double arithmetic stays unboxed behind type checks.
   A failed check leaves native code at that exact instruction and resumes
   the interpreter.

   Target: `v8-jitless / boa-jit` at or below 1.0.

4. **An optimizing tier.** For the hottest functions: type feedback from the
   inline caches, inlining of small callees, values kept in registers across
   a function, removal of repeated checks, and on-stack replacement for hot
   loops. Leaving optimized code rebuilds interpreter frames, including the
   frames of inlined callees.

   Target: `v8 / boa-jit` at or below 10.

5. **The rest of the distance.** Escape analysis, hoisting of loop-invariant
   loads, removal of array bounds checks, a young-generation garbage
   collector, and a faster regular expression engine.

   Target: `v8 / boa-jit` at or below 2.

The regular expression work is independent of the JIT and can run beside
any stage. Its target is regexp at or above the V8-without-JIT score.

## Progress

Millions of instructions per iteration (`--instructions`), Boa `e7938232c`.
`boa-jit` is the default JIT with the optimizing tier on.

| benchmark | boa | boa-jit | v8-jitless | v8 |
|---|---:|---:|---:|---:|
| crypto | 1,690.9 | 846.3 | 1,383.3 | 47.4 |
| deltablue | 215.2 | 198.5 | 54.8 | 3.3 |
| earley-boyer | 2,728.2 | 2,758.3 | 611.0 | 59.1 |
| navier-stokes | 1,475.5 | 54.4 | 1,245.3 | 42.4 |
| raytrace | 654.0 | 624.9 | 215.5 | 19.6 |
| regexp | 484.0 | 465.8 | 335.8 | 110.4 |
| richards | 110.2 | 24.3 | 31.0 | 3.0 |
| splay | 57.5 | 56.8 | 15.4 | 1.7 |

Each ratio is the geometric mean of the instruction counts relative to the second engine.

| ratio | start | `40455c9f` | `783d66b49` | `1d49c9b89` | `58435d167` | `e7938232c` |
|---|---:|---:|---:|---:|---:|---:|
| boa / v8-jitless | 8.1 | 4.38 | 3.55 | 2.89 | 2.66 | 2.49 |
| boa-jit / v8-jitless | 8.5 | 4.05 | 3.34 | 2.18 | 1.28 | 1.22 |
| boa-jit / boa | 1.04 | 0.93 | 0.94 | 0.76 | 0.48 | 0.49 |
| boa-jit / v8 | 161 | 51 | 51 | 26 | 16.2 | 14.9 |

Against `58435d167`, the interpreter drops 5.96% geomean and the JIT drops
3.96% geomean, with every benchmark faster in both modes (RayTrace −17.6%
interpreter / −20.1% JIT, Earley-Boyer −9.8% / −3.4%, Richards −6.6% / −0.2%,
Splay −5.5% / −3.7%, DeltaBlue −4.4% / −1.2%). Across the seven benchmarks
besides RegExp, the interpreter uses 2.69 times V8 jitless's instructions.
In Ligero's metered execution mode (instruction budget + execution deadline),
the eight-benchmark geometric mean drops 14.2% against `1d49c9b89`
(Crypto −35.1%, RayTrace −15.6%, Earley-Boyer −14.5%, Richards −14.1%,
DeltaBlue −13.0%, Splay −10.9%, RegExp −4.9%).

At `b993804d4`, the JIT counts are 14.3 times V8's geometric mean, against
14.9 for `98bd6cfee` on the same machine with `--release` builds. The interpreter
goes from 30.5 to 30.0, and the metered mode Ligero uses from 35.9 to 35.3.
DeltaBlue falls 12.4% in the interpreter, 11.0% metered and 24.1% in the JIT.
Every other benchmark stays within 0.4% of its old count in all three modes.
`12-optimizing-tier.md` lists the profile of the four object-heavy programs
and the causes that remain.

The first round of `13-closing-the-gap.md` ends at `ce2f4fea8`. Against
`204b95238`, the interpreter drops 3.2%, metered mode 2.9% and the JIT 15.2%.
With the same V8 counts for both builds, `boa-jit / v8` goes from 13.6 to 11.5
and `boa / v8-jitless` from 2.49 to 2.41. That document has the full table.

V8's own counts move between runs by up to a factor of two on the small
benchmarks (richards, splay), so the `boa-jit / v8` ratio is the least
precise line. Compare Boa builds with each other by their raw counts.

Where the time goes at `b564ddbcb` (self time by category, macOS `sample`):
property reads and writes 13-35%, frames and calls 9-20%, `JsValue` drop
glue 7-14%, dispatch 6-13% in the interpreter and 1-9% in the JIT,
`malloc`/`free` up to 10% on raytrace and earley-boyer. Clones are inlined
into the handlers, so drop and clone together are probably 10-20%. That is
not enough to justify changing how values are kept alive, so the work stays
on property access and calls, which the optimizing tier
(`12-optimizing-tier.md`) removes.

What made the difference:

- **Regular expressions**, 18,828 to 676: `split` with a sticky
  separator searched the whole rest of the string at every position and
  dropped matches that started later. Literal replacements, `exec` results
  and `lastIndex` took generic paths. `regress` is now bundled in
  `third_party/regress` so the matcher can be changed with the engine.
- **Interpreter**: a property read cache that compares the shape and loads
  the slot under one borrow, a write cache including additions along a
  known transition, frames retired in place, register overwrites of plain
  numbers without drop glue, and no thread-local access on drops outside
  a collection.
- **Calls and initializers**: compiler-planned calls deliver results straight
  into registers, discard, or accumulator and evaluate consecutive call
  operands and method lookups in one dispatch with exact instruction/deadline
  metering. Short native argument lists stay on the stack, forwarded receiver
  methods resolve directly, and guarded forwarded initializers stage own
  data-property writes before committing once all shape guards pass.
- **JIT**: every hot function and loop compiles, with instructions the
  native lowering does not cover calling their interpreter handler in
  place, and native control flow around them. Compiles are budgeted in
  generated IR instructions, so which functions compile does not depend on
  machine load.
- **Numeric loops**: on-stack entry runs loops over bounded dense arrays
  with unboxed values. Contiguous storage for arrays with small gaps and
  integer results from integral `Math` operations also speed up Crypto
  with the JIT off.
- **Compiler**: fewer `Move`s, by reusing local operands for computed reads
  and writing `var` initializers straight into their locals (navier-stokes
  -22%). Binary operators snapshot a register operand when the right side
  can write that binding, so `a + (a = 2)` evaluates in order.
- **Garbage collector**: a young generation. Young-only collections skip old
  objects, and an untraced old-to-young edge keeps the young object alive,
  because the collector finds roots by reference counts.
- **Upstream Boa**: 30 fixes ported from `boa-dev/boa` (187 more test262
  passes).

## Interpreter round: metered mode

Ligero runs scripts with an instruction budget and an execution deadline
(metered mode). `v8-suite.mjs --instructions` now adds a `boa-metered` column
for it: the runner's `interp-metered` mode sets a budget that no run can
exhaust and a deadline a day away. `--no-metered` skips the column. The runner
also prints `instructions=`, the bytecode instructions the script ran. A change
that fuses instructions must leave that number unchanged, because metered
execution must stop at the same instruction as one dispatch per instruction.

Millions of instructions per iteration, `release-fast`, before this round
(`2709e234f`) and after it:

| benchmark | boa before | boa after | metered before | metered after | boa-jit before | boa-jit after | v8-jitless |
|---|---:|---:|---:|---:|---:|---:|---:|
| crypto | 1,887.5 | 1,891.4 | 3,245.0 | 2,430.3 | 899.6 | 899.9 | 1,384.0 |
| deltablue | 234.6 | 218.0 | 320.7 | 247.9 | 218.7 | 201.3 | 54.9 |
| earley-boyer | 2,991.3 | 3,003.1 | 3,636.4 | 3,558.4 | 3,077.3 | 3,087.7 | 611.7 |
| navier-stokes | 1,591.2 | 1,595.2 | 2,355.5 | 1,862.9 | 54.6 | 54.7 | 1,246.8 |
| raytrace | 721.8 | 725.5 | 1,261.7 | 875.6 | 709.6 | 714.2 | 216.5 |
| regexp | 503.8 | 504.3 | 542.2 | 539.2 | 491.4 | 493.7 | 336.5 |
| richards | 117.3 | 116.9 | 146.9 | 136.9 | 24.5 | 24.6 | 30.4 |
| splay | 63.4 | 61.5 | 69.9 | 69.2 | 62.4 | 62.7 | 14.9 |
| geomean change | | −1.2% | | −14.5% | | −0.7% | |

Metered mode did 1.35 times the work of the normal interpreter before, and
1.17 times after. The normal interpreter is 2.69 times V8 jitless, and the JIT
1.31 times.

### What the profile showed

macOS `sample` on deltablue, earley-boyer, raytrace, richards and splay, in
both modes. In metered mode the interpreter loop itself (`run_interpreter`,
which holds the per-instruction budget and deadline check) was 9-18% of
samples against 4-7% in normal mode. The rest of the gap came from fast paths
that need `!requires_execution_checkpoints()`. Without them, Ligero built a
callee frame for every short method, an arguments object for every forwarding
wrapper, and ran every leaf instruction through its own dispatch.

Causes of the metered gap, ranked by the instructions saved (geometric mean
over the eight benchmarks, metered mode):

| rank | cause | saved | where |
|---:|---|---:|---|
| 1 | register blocks never installed or entered, and the register transfers (`take`, `pop to accumulator`, `checked return`), measured together | 8.1% (crypto −25%, navier-stokes −21%) | `register_blocks.rs`, `transfers.rs` |
| 2 | forwarded `apply` wrappers and initializers | 4.0% (raytrace −30%) | `apply_forward.rs`, `initializer.rs` |
| 3 | short method bodies and forwarders, which also lost direct entry | 2.1% (deltablue −17%, richards −6%) | `short_methods.rs`, `forward_calls.rs` |

In both modes, deltablue's method reads missed the four-entry inline cache
for every receiver and built property descriptors on each prototype level
(about 12% of its samples). Reading the ordinary data property directly
removes −7% there, in the interpreter and the JIT.

Not done, in order of size:

- The per-instruction budget and deadline check. `richards` spends 17.7% of
  its metered samples in `run_interpreter`, against 6.9% in normal mode.
  Folding both counters into one needs `instruction_budget_remaining` to stay
  exact for the JIT, which decrements it directly (`jit/native.rs`).
- Argument-slot reuse (`reuse_arguments`) needs the count of prologue
  instructions it skips, which the code block does not record.
- Normal mode. The largest self times in the profile are
  `get_property_by_name` (5-15%), frame setup and return (`handle_return`,
  `push_direct_frame`, 5-10%) and `JsValue` drop glue (4-10%).

### How a fused path stays exact

Each fused path asks `try_charge_fused_instructions` (or the allowance check)
before it commits. The charge fails when the instructions would cross the
instruction budget or the next deadline check. The path then does not run, and
the canonical instructions run one at a time. `metering_tests.rs` sweeps every
instruction budget and every deadline countdown for a call, with warm and cold
code, and compares the budget left, the countdown and the result with canonical
dispatch. Each fused path has a call in that sweep.

## Rules for every stage

- Correctness first. A wrong result from native code is worse than a slow
  one. Every new native path needs a differential test against the
  interpreter, including the cases its checks send back (`-0`, `NaN`, int32
  overflow, a changed shape, a getter, a proxy).
- test262 runs with the JIT forced on (`boa_tester run --jit`) and off,
  compared with the baseline. No new failures.
- After changing GC or allocation lifetimes, run engine tests and all three
  test262 modes with `--features gc-stress` and a small `BOA_GC_STRESS`
  interval. `BOA_GC_STRESS=1000` collects barely more often than a normal
  run, so use 128 or less, and 1 (a collection on every allocation, about
  ten times slower) before a collector change reaches Ligero.
- No benchmark-specific shortcuts: no matching of benchmark source, function
  names or loop shapes taken from these programs.
- Builds use at most 4 parallel jobs (`-j 4` or `CARGO_BUILD_JOBS=4`) and the
  `release-fast` profile while iterating. The machine has 24 GB, and parallel
  fat-LTO builds have made it hang.

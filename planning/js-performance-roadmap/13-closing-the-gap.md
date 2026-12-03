# 13 — Closing the gap to V8

`11-v8-parity.md` has the goal, the scorecard and the rules. They still
apply. This document plans the work from what each basic operation costs.
Profiles of whole programs show where time goes, but not how far each
operation is from V8. Several changes that looked promising in those
profiles did not lower the counts.

## Cost of each operation

`tools/bench-compare/unit-costs.mjs` measures instructions for each
operation, without the cost of the loop around it. The loop is in a function
that the script calls four times, so every tier can compile it. The baseline
loop does work that no tier removes, and its cost is subtracted.
(`--host-loop` measures in the old way. That made the JIT look slower,
because it removes an empty loop but not the loop around real work, and a
function that the host calls never reached the optimizing tier.)

`metered` is the interpreter with an instruction budget and a deadline, as
in Ligero. The last column is Boa's interpreter divided by V8 without its
JIT (`v8-jitless`). Measured at `3300b729c` with a `--release` build. Full V8
can remove much of the work in such small loops, so use its column only as
a rough guide.

| operation | boa | metered | jit | v8-jitless | v8 | boa / jitless |
|---|---:|---:|---:|---:|---:|---:|
| baseline loop | 615 | 783 | 23 | 296 | 4.7 | 2.1 |
| property read | 555 | 632 | 11 | 217 | 2.0 | 2.6 |
| property read, 4 shapes | 759 | 853 | 788 | 351 | 21 | 2.2 |
| property write | 550 | 631 | 202 | 205 | 3.3 | 2.7 |
| inherited read | 616 | 690 | 12 | 243 | 1.9 | 2.5 |
| function call | 1,360 | 1,879 | 158 | 369 | 2.6 | 3.7 |
| method call | 1,937 | 2,399 | 291 | 568 | 2.8 | 3.4 |
| recursive call | 3,666 | 4,582 | 3,792 | 973 | 82 | 3.8 |
| new with 2 fields | 3,671 | 4,235 | 4,447 | 844 | 2.0 | 4.3 |
| new, kept | 4,374 | 5,031 | 4,950 | 1,221 | 103 | 3.6 |
| class with super | 8,384 | 9,053 | 8,924 | 1,255 | 0.7 | 6.7 |
| object literal | 1,985 | 2,104 | 2,100 | 539 | 1.6 | 3.7 |
| array literal | 2,218 | 2,346 | 2,425 | 814 | 1.5 | 2.7 |
| array read and write | 1,141 | 1,320 | 33 | 545 | 12 | 2.1 |
| push and pop | 2,119 | 2,440 | 2,223 | 719 | 39 | 2.9 |
| create and call closure | 4,764 | 5,162 | 5,189 | 508 | 24 | 9.4 |
| captured variable | 2,219 | 2,651 | 2,470 | 433 | 7.3 | 5.1 |
| Math.sqrt | 1,260 | 1,482 | 443 | 456 | 6.6 | 2.8 |
| Math.floor | 1,277 | 1,564 | 415 | 437 | 6.0 | 2.9 |
| charCodeAt | 1,542 | 1,813 | 1,336 | 431 | 11 | 3.6 |
| string concat | 2,274 | 2,459 | 2,491 | 561 | 212 | 4.1 |
| typeof and === | 1,393 | 1,607 | 682 | 314 | 20 | 4.4 |
| instanceof | 1,523 | 1,719 | 1,237 | 575 | 43 | 2.6 |
| forEach callback | 14,330 | 15,490 | 15,241 | 1,772 | 186 | 8.1 |
| apply with arguments | 7,082 | 7,869 | 8,272 | 913 | 1.1 | 7.8 |
| Map get and set | 3,105 | 3,665 | 2,774 | 864 | 157 | 3.6 |
| try and catch, no throw | 256 | 319 | 306 | 112 | 1.0 | 2.3 |

Three patterns stand out:

- **Creating things costs the most, compared with V8 without its JIT.**
  Closures are at 9.4 times, `class` with `super` at 6.7, `new` at 4.3 for a
  short-lived object and 3.6 for one that is kept, and object literals at 3.7.
  `forEach` (8.1) and `apply` (7.8) are high as well, and the cause is not
  known yet.
- **Most simple operations are between 2 and 4 times.** Captured variables
  (5.1) and `typeof` (4.4) are higher. Better paths alone probably cannot
  close that gap. Each operation also has to find its operands, count
  references and dispatch the next instruction.
- **In the JIT, plain reads, array access, writes, ordinary calls, `Math`
  functions and `typeof` are now much cheaper than in the interpreter.**
  Operations that create objects, recursive calls, `apply` and code with
  `try` still cost as much as in the interpreter, or more.

Why the operations with the highest ratios cost so much. Except where the
table says otherwise, the causes come from profiles of the interpreter and
from the code:

| operation | cause | status |
|---|---|---|
| closure | Each ordinary `function` creates its `prototype` object immediately. A throwaway build without that object made closures 26% cheaper. To create it only when needed, the function's property methods must be able to change later. | stage 2 |
| class with `super` | A derived constructor allocates an environment, about 15% of the samples. | open |
| `new`, literals | Each object needs a cell and a separate allocation for its property values. | stage 2 |
| object literal | Each property looked up its shape transition in a map. | fixed in stage 1 |
| `charCodeAt` | Method reads on primitives skipped the inline cache, and each one added a cache entry that was never used. | fixed in stage 1 |
| `push`, `pop` | Dense arrays used generic reads, writes and property descriptors. | fixed in stage 1 |
| `forEach`, `apply` | Barely changed in stage 1. | not explained |

## Stages

Each stage lowers the counts for whole programs (`v8-suite.mjs`). The
operations above help to find causes and check changes, but they are not
the goal. Ratios are geometric means over the eight programs. The results of
stage 1 are below.

1. **Remove slow general paths.** These changes do not change how objects or
   frames are stored, so three areas can progress in parallel:
   - **Creating things:** caches for literals, a `prototype` object made
     only when needed, a cached first shape for each constructor, class
     construction, and object creation without temporary lists.
   - **Built-ins:** inline caches for primitive receivers, a cheaper native
     call, fast paths for dense arrays and strings, cheaper callbacks
     (`forEach`, `map`, `sort`), `apply` with `arguments`, and `Map` and
     `Set`.
   - **JIT coverage:** hot code that makes ordinary calls, writes
     properties, reads several shapes or uses common operators stays in
     optimized code.

   Target: interpreter at or below 2.0 and metered at or below 2.4 times V8
   without its JIT. JIT at or below 10 times full V8. No operation is slower
   with the JIT than without it.

2. **Smaller objects and frames.** Both change the memory layout that JIT
   code relies on, so they follow stage 1 and land one at a time.
   - The first properties live inside the object, next to a small header.
     An ordinary object then needs one allocation. Rare fields, such as
     private elements, move out of the common object.
   - A frame holds what most calls need. The realm, the environments and the
     active script or module come from the callee's function when needed.
   - First, limit experiments measure the largest possible gain, for example
     with throwaway builds that never free memory, or that do not count
     references held in registers. A redesign of how values are kept alive
     starts only if its experiment shows a large gain in whole programs.

   Target: interpreter at or below 1.5 and metered at or below 1.8 times V8
   without its JIT.

3. **Optimized code for objects**, on the stage 2 layouts. It allocates
   objects and runs constructors, calls compiled functions with a small
   frame, and calls common built-ins (`Math`, array and string methods)
   without leaving optimized code. It inlines more functions, guided by what
   the inline caches recorded. Code is compiled and kept for each function's
   code, not for each closure. Objects that never leave the optimized code
   are removed.

   Target: JIT at or below 5 times full V8.

4. **The rest of the distance.** Better register allocation and instruction
   selection, hoisting and removal of repeated checks, cheaper collection of
   young objects, and the remaining gaps that new profiles show.

   Target: JIT at or below 2 times full V8.

### Stage 1: first round

`--release` builds of `204b95238` (before) and `ce2f4fea8` (after). `after`
and V8 are medians of three runs, and `before` is one run. Millions of
instructions per iteration:

| program | boa before | after | metered before | after | JIT before | after | v8-jitless | v8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| crypto | 1,755.2 | 1,750.6 | 2,315.7 | 2,313.6 | 849.3 | 489.8 | 1,386.3 | 49.4 |
| deltablue | 177.9 | 172.9 | 207.8 | 202.4 | 140.2 | 89.4 | 54.9 | 4.6 |
| earley-boyer | 2,785.9 | 2,698.3 | 3,326.3 | 3,240.3 | 2,805.8 | 2,724.5 | 613.2 | 66.1 |
| navier-stokes | 1,512.0 | 1,513.6 | 1,783.8 | 1,784.8 | 54.6 | 54.6 | 1,247.5 | 43.9 |
| raytrace | 667.0 | 648.6 | 814.3 | 795.0 | 636.2 | 599.9 | 215.5 | 20.3 |
| regexp | 491.9 | 445.1 | 525.4 | 479.1 | 474.3 | 427.4 | 336.2 | 109.9 |
| richards | 111.3 | 111.2 | 131.1 | 130.8 | 24.5 | 23.3 | 29.8 | 3.0 |
| splay | 59.4 | 55.6 | 65.9 | 61.6 | 60.1 | 55.7 | 15.4 | 1.6 |
| geomean change | | −3.2% | | −2.9% | | −15.2% | | |

| ratio, with the same V8 counts for both | before | after | target |
|---|---:|---:|---:|
| interpreter / V8 without its JIT | 2.49 | 2.41 | 2.0 |
| metered / V8 without its JIT | 2.93 | 2.85 | 2.4 |
| JIT / V8 without its JIT | 1.20 | 1.01 | |
| JIT / full V8 | 13.6 | 11.5 | 10 |

Full V8's counts vary between runs (splay from 1.1 to 3.0), so JIT / full
V8 was 10.6, 11.2 and 12.4 in the three runs. Boa's JIT counts stayed within
2.2%. Compare two Boa builds with the same V8 counts, or by their own counts.

**Every target was missed.** The round helped the JIT most, and gave the
interpreter only 3%. The likely reason, not yet measured, is that the common
operations already had short paths. Most of their cost would then be in
objects, frames and reference counts, which is why stage 2 starts with
experiments that measure those.

- **Operations:** object literals cost 27% less, `new` 8%, `push` and `pop`
  59%, `charCodeAt` 49% and `Math.sqrt` 23%. Closures and array literals did
  not change. These come from `release-fast` builds of the separate branches.
- **JIT:** it keeps writes, reads with several shapes, `typeof`, captured
  variables, int32 remainders, small `Math` functions and loops that borrow
  many objects in optimized code.
- **Correctness:** the round also changed how `eval` works. Before its first
  instruction, a sloppy function with a direct `eval` marks its environment as
  one whose variables can change. In one test of such a function, this cost 47%
  more instructions in the interpreter, 43% more in metered mode and 61%
  more with the JIT. Code without `eval` did not become measurably slower.

What is left, in the order to try it:

1. **The limit experiments of stage 2.** They decide what to build next for
   the interpreter, which is what Ligero uses.
2. **JIT:** enter optimized code from a hot loop (probably the largest item),
   cache the target of a call that leaves optimized code, write captured
   variables, and keep `instanceof`, global read-modify-write and `try` in
   optimized code. Keep compiled code for each code block, not each closure.
   `new`, `apply`, `try`, captured variables and string concatenation
   must not cost more than in the interpreter.
3. **`forEach` and `apply`:** find the cause first.

### Stage 1: second round

`--release` builds of `ce2f4fea8` (the end of the first round) and `8f8e821bb`,
one run each. The V8 columns are the ones above. Millions of instructions per
iteration:

| program | boa before | after | metered before | after | JIT before | after |
|---|---:|---:|---:|---:|---:|---:|
| crypto | 1,748.3 | 1,654.8 | 2,309.3 | 1,850.3 | 489.1 | 488.8 |
| deltablue | 173.3 | 164.8 | 202.7 | 185.9 | 89.1 | 85.3 |
| earley-boyer | 2,699.5 | 2,509.2 | 3,236.5 | 2,786.9 | 2,721.1 | 2,689.0 |
| navier-stokes | 1,512.0 | 1,452.1 | 1,782.6 | 1,603.4 | 54.4 | 54.5 |
| raytrace | 649.2 | 614.0 | 794.2 | 679.7 | 598.1 | 595.1 |
| regexp | 445.4 | 443.0 | 479.6 | 475.4 | 426.7 | 429.3 |
| richards | 111.3 | 98.4 | 131.1 | 111.0 | 23.3 | 23.2 |
| splay | 55.7 | 55.2 | 60.7 | 58.0 | 57.0 | 56.1 |
| geomean change | | −5.0% | | −11.1% | | −0.9% |

| ratio | before | after | target |
|---|---:|---:|---:|
| interpreter / V8 without its JIT | 2.41 | 2.29 | 2.0 |
| metered / V8 without its JIT | 2.84 | 2.52 | 2.4 |
| JIT / full V8 | 11.5 | 11.4 | 10 |

The round had six parts. Each has its own measurements in its commits.

- **Metering:** the clock is read at most every 191 instructions, and
  instructions are charged in advance. Most of the metered gain is here.
  Metered mode is now 1.10 times the plain interpreter, against 1.18 before.
- **Lean handlers:** the 50 most common instructions run in handlers without
  a frame of their own.
- **Cheaper calls:** frames are built in place, arguments move in one pass,
  `return` of a register is one instruction, `new` and calls from native code
  enter a frame directly, and native code calls native functions without
  staging the arguments. `f()` went from 889 to 775 instructions.
- **Getters through the inline cache:** a native getter costs about 40% less,
  and a JavaScript getter on the prototype about 40% less.
- **Cached reads at any depth:** one check per read, against a flag that any
  change to the prototype chain clears (as V8's validity cells). A read five
  prototypes up went from 1,779 to 834 instructions, and a missing property
  from 2,293 to 1,054.
- **Legacy platform objects and `this` in `eval`:** a new API for embedders
  and a correctness fix, with no measurable cost.

The interpreter is still 2.29 times V8 without its JIT, against a target of
2.0. Most of the gap is in calls (about 775 instructions per call and
return, V8 about 370) and in the cost of each instruction.

Ligero uses the metered interpreter, so stages 1 and 2 are the ones that
help it. Using the JIT in Ligero would also require the same instruction
and deadline checks in all native code, unused Realms to be freed with the
JIT on, and a decision about running generated code in the browser. It is
not part of these stages.

## Ideas from other engines

Use them for ideas, not for code. Their licences differ, and Boa's
constraints are different. Check each idea against Boa's collector, which
does not move objects and finds roots from reference counts.

- **JavaScriptCore** also has a collector that does not move objects. Its
  inline property storage, allocation from free lists by size, and object
  allocation profiles for constructors are the closest match for stage 2.
- **SpiderMonkey** records its inline caches as CacheIR and builds optimized
  code from them, so a fast path is written once for several tiers. This is
  relevant to JIT coverage and stage 3.
- **V8** makes `prototype` objects only when needed, caches a constructor's
  initial map, uses boilerplate objects for literals, and has fast paths for
  array built-ins. Maglev shows how a quick optimizing tier can use
  recorded feedback.

## Working rules

- Profile before a change. Afterwards, measure the operation, then the whole
  suite. Keep a change only if it helps the suite or clearly helps common
  code, and nothing in the suite is more than 1% worse in any mode.
- Measure with `bench-compare-runner`, never with a `trace` build. `trace`
  turns off most fast paths. The command line tool leaves it out unless it
  is built with `--features trace`.
- A test of behaviour has to reach the new path. Count its uses in the test,
  or check that the test fails when the path is made wrong on purpose.
- Test combinations, not only single cases. Vary the position of the code,
  what inner functions capture, and how many calls of a function share its
  data. Compare random sequences with Node or a simple model. test262 and
  every fixed test passed while a property delete removed the protection of
  another property, and while `eval` could crash the process.
- Anything the compiler shares between the calls of a function, such as a
  scope, must not say what one call has. Keep that in the call.
- Test without the JIT using Ligero's features. `boa_engine` turns the JIT
  on by default, so leaving out `--features jit` does not turn it off.
- Caches and fast paths must notice changes: getters, setters, proxies,
  changed prototypes, replaced built-ins, frozen objects, other Realms and
  subclasses.

# 13 — Closing the gap to V8

`11-v8-parity.md` has the goal, the scorecard and the rules. They still
apply. This document plans the work from what each basic operation costs.
Profiles of whole programs show where time goes, but not how far each
operation is from V8. Several changes that looked promising in those
profiles did not lower the counts.

## Cost of each operation

`tools/bench-compare/unit-costs.mjs` measures instructions for each
operation, without the cost of the loop around it. `metered` is the
interpreter with an instruction budget and a deadline, as in Ligero. The
last column is Boa's interpreter divided by V8 without its JIT
(`v8-jitless`). Measured at `72e79aa1d` with a `release-fast` build. Full V8
can remove much of the work in such small loops, so use its column only as
a rough guide.

| operation | boa | metered | jit | v8-jitless | v8 | boa / jitless |
|---|---:|---:|---:|---:|---:|---:|
| empty loop | 539 | 680 | 14 | 234 | 4.7 | 2.3 |
| property read | 321 | 347 | 8.4 | 120 | 0.8 | 2.7 |
| property read, 4 shapes | 542 | 588 | 655 | 283 | 20 | 1.9 |
| property write | 327 | 364 | 402 | 88 | 2.3 | 3.7 |
| inherited read | 386 | 408 | 9.0 | 147 | 0.3 | 2.6 |
| function call | 1,156 | 1,622 | 1,307 | 278 | 2.4 | 4.2 |
| method call | 1,742 | 2,153 | 1,537 | 469 | 2.3 | 3.7 |
| recursive call | 3,568 | 4,454 | 3,920 | 880 | 80 | 4.1 |
| new with 2 fields | 4,127 | 4,643 | 5,131 | 736 | 1.8 | 5.6 |
| new, kept | 4,884 | 5,463 | 5,650 | 1,137 | 102 | 4.3 |
| class with super | 9,243 | 9,889 | 10,135 | 1,170 | 1.4 | 7.9 |
| object literal | 2,710 | 2,777 | 2,881 | 459 | 1.9 | 5.9 |
| array literal | 2,182 | 2,251 | 2,461 | 689 | 7.0 | 3.2 |
| array read and write | 927 | 1,048 | 31 | 437 | 11 | 2.1 |
| push and pop | 4,644 | 4,915 | 4,895 | 611 | 35 | 7.6 |
| create and call closure | 4,947 | 5,283 | 5,542 | 420 | 22 | 11.8 |
| captured variable | 2,081 | 2,452 | 2,506 | 335 | 6.2 | 6.2 |
| Math.sqrt | 1,359 | 1,539 | 1,563 | 378 | 5.3 | 3.6 |
| Math.floor | 1,378 | 1,607 | 1,498 | 343 | 4.0 | 4.0 |
| charCodeAt | 2,583 | 2,812 | 2,608 | 352 | 11 | 7.3 |
| string concat | 2,715 | 2,841 | 3,017 | 457 | 209 | 5.9 |
| typeof and === | 1,203 | 1,354 | 1,115 | 223 | 19 | 5.4 |
| instanceof | 1,354 | 1,495 | 1,154 | 489 | 41 | 2.8 |
| forEach callback | 16,017 | 17,143 | 17,323 | 1,696 | 180 | 9.4 |
| apply with arguments | 7,409 | 8,138 | 8,920 | 825 | 0.0 | 9.0 |
| Map get and set | 3,761 | 4,264 | 3,610 | 766 | 154 | 4.9 |

Two patterns stand out:

- **Creating things and calling built-ins have the largest ratios.**
  Closures, `class` with `super`, `new`, literals, `push` and `pop`,
  `charCodeAt`, `forEach` and `apply` cost 4 to 12 times what V8 without
  its JIT needs. Simple operations, property reads and calls are between 2
  and 4 times.
- **The JIT barely changes most operations.** A numeric loop, an own or
  inherited read with one shape, and an array access become 30 to 40 times
  cheaper. Calls, writes, reads with several shapes, `new`, closures and
  built-ins cost about as much as in the interpreter, or more.

Causes, from profiles of the interpreter (macOS `sample`) and the code:

| operation | cause | status |
|---|---|---|
| closure | An ordinary `function` creates its `prototype` object immediately, and each object is created through a temporary `Vec`. Collection, `malloc`, `free` and drop glue use much of the time. | in the code |
| object literal | `DefineOwnPropertyByName` has no inline cache. Each property finds its shape transition in a map and compares names (`memcmp`). | in the code |
| `charCodeAt` | A read from a primitive never uses the inline cache. It goes through the generic read, including `string_exotic_get_own_property`. | in the code |
| `charCodeAt` | Allocation and collection also appear in the profile. | not explained |
| `push`, `pop` | Generic `Get`, `Set` and property descriptors, with no path for dense arrays. | profile only |
| `new` | Reads `prototype` from the constructor every time, compares names, and builds a full frame. | profile only |
| `forEach`, `apply`, `Map` | not profiled | open |

## Stages

Each stage lowers the counts for whole programs (`v8-suite.mjs`). The
operations above help to find causes and check changes, but they are not
the goal. Ratios are geometric means over the eight programs. At
`b993804d4` they are about 2.5 (interpreter) and 2.9 (metered) times V8
without its JIT, and the JIT is at about 14 times full V8.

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
- Test without the JIT using Ligero's features. `boa_engine` turns the JIT
  on by default, so leaving out `--features jit` does not turn it off.
- Caches and fast paths must notice changes: getters, setters, proxies,
  changed prototypes, replaced built-ins, frozen objects, other Realms and
  subclasses.

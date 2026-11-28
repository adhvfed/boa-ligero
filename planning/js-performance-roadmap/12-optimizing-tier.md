# 12 — An optimizing tier for Boa

At `4beb836f0`, Boa's JIT retires 3.72 times as many instructions as
V8 jitless on the V8 suite, by geometric mean. Richards takes about 131
million instructions per iteration against 31 million for V8 jitless and
3 million for V8. The baseline JIT already avoids bytecode dispatch and
handles common property accesses inline. Its unit of work is still a
bytecode instruction that reads or updates a boxed VM register window.
Even a ready native callee normally needs a full VM frame. The optimizing
tier should eliminate work across instructions and across calls.

## From bytecode to SSA

Decode a `CodeBlock` once, using the baseline planner's instruction
boundaries and branch targets. Split blocks at branch targets, exits and
exception edges. Build a control flow graph and compute live-in registers,
operand stack depth and live return values. Model `Move`, stack pushes and
pops as names for existing values. Each write defines a new value. At a
join, pass the live values as block parameters, including from a loop
backedge. Emit explicit guards and an ordered effect chain for heap writes,
calls and other operations that can throw or re-enter JavaScript. Attach
the bytecode PC and interpreter state to any operation that can exit.

Start with `This`, `GetArgument`, constants, `Move`, `SetAccumulator`,
ordinary returns, jumps and truthiness, null and numeric branches. Cover
`Add`, `Sub`, `Mul`, `Div`, `Inc`, `Dec`, `ToInt32` and the bitwise and
comparison opcodes on guarded numbers. For objects, start with own
`GetPropertyByName` and `GetPropertyByNameWithThis` loads, then existing
writable data-slot stores. Add `Call` with known arity and conventional
receiver setup. Keep generators, async functions, direct eval, `with`,
mapped `arguments`, spread, constructors, and functions with handlers or
unmodeled environment changes on the baseline until they have frame maps
and differential coverage. A region can end before an unhandled opcode.
The baseline still covers cold paths and the rest of the function.

Collect bounded feedback per bytecode site after promotion to baseline.
Use the existing named IC to record receiver shapes and data-slot
descriptors. Add a small observed-kind mask for numeric inputs and results,
and ordinary callee identity plus arity for calls. Start with monomorphic
sites and distinguish int32, double and other values. Stop sampling stable
sites until a miss. Snapshot the feedback for compilation. Keep strong
owners for embedded shape identities, or use generation-checked cells.
Use the feedback to choose guards, even at sites that have only observed a
single kind. A successful guard establishes a fact for the graph.

## Values and memory

Select a representation for every SSA value. Use Cranelift `I32` for
int32, `F64` for doubles, a pointer-sized integer for a proven `JsObject`,
and an `I64` for a boxed NaN representation on supported 64-bit targets.
An int32 can widen exactly to a double. Preserve negative zero, NaN and
infinity, and guard overflow or widen where the language returns a Number.
At a join use the narrowest representation all incoming values can supply
without a lossy conversion. Keep the register window out of property
access and arithmetic. Load entry inputs once, read a guarded slot into an
SSA value, and box at a boundary that requires a `JsValue`.

A slot load proves ordinary object behavior and an initialized slot of a
guarded shape. An own-slot store also proves writability and preserves the
existing `JsValue` ownership rules. Start with non-owning stores. Reload
storage pointers after any operation that can move the storage. A shared
shape proves layout, and a unique shape or dictionary object takes the slow
path. Keep shape facts across pure code. A store may invalidate a value
fact on any alias, and a call invalidates mutable heap facts unless it has
a proven narrower effect. Lower the resulting graph to Cranelift using
block parameters for joins. Let its register allocator spill SSA values to
native stack slots.

## Checks and resuming the interpreter

Before each potentially failing operation, record a compact frame map.
The map names the next interpreter PC, each live register and operand
stack value, the return value, the active function and realm, the
environment chain and depth, and the receiver, arguments and frame flags.
A value recipe is an SSA location, a constant, or a value held by a stable
entry owner. A guard after an effect uses a map after that effect. For
example, a failed value check following a store resumes after the store
and before the operation that needed the checked value.

On a failing edge, generated code spills the map's live values to a
native stack area and passes the map ID and spill area to one Rust exit
routine. That routine boxes all live values and acquires their ownership
before dropping existing VM roots. It reuses the entry frame or rebuilds
the omitted frames outermost first, restores the environments by handles,
sets each saved caller PC to its call continuation, and sets the innermost
PC to the failing bytecode. It then returns to the normal interpreter
scheduler. A throwing runtime operation records its exception and uses the
existing exception transfer from the materialized frame at the throwing
PC. It must never execute the throwing operation a second time.

Count exits by guard and version using saturating counters. Start by
retiring a version after eight misses and a miss rate over 1 in 16
entries, or after eight consecutive misses. Keep running baseline code and
refreshing feedback. Recompile at most once after another hotness interval,
using widened types or excluding the failing region. Repeated failures
disable that specialization for the lifetime of the backend. A prototype
region with no observable effects can restart at its entry if its checks
fail. That requires no per-instruction frame maps.

## Calls and roots

Give optimized callees an internal signature with the context, callee and
receiver, a few typed arguments in machine registers, and a pointer to a
native activation record. Pass extra arguments in a native argument area.
Use a typed return value on success and an exit discriminator for deopt
or throw. Guard the actual ordinary function and entry version before
using this convention. Preserve JS call-depth limits, receiver semantics,
the callee's realm and its environment. A miss uses the normal call path.
Within this convention the usual VM register window is needed only for
materialization. Legacy frame inspection or a runtime operation that needs
VM frames materializes the active chain before it runs.

Inline a small monomorphic ordinary callee by substituting its receiver
and arguments into a copy of its SSA graph. Start with at most 24 callee
bytecodes, two inlining levels, no recursive inlining and a total graph
size cap. Guard function identity at the call, including when an inherited
property supplied that value. Retain an inlined frame descriptor for the
callee's code and actual environment. Keep the caller's continuation and
all live caller values in its frame map. Calls that can expose their
environment or stack remain on the ordinary path until that state can be
recreated.

Boa's collector in `core/gc/src/lib.rs` discovers roots when a `Gc`'s
reference count exceeds its computed heap-edge count. A raw pointer or a
copy of a boxed word in a machine register contributes nothing to that
count. At a safepoint, every live owning value must therefore have an
owning `JsValue` or equivalent `Gc` outside the traced heap:

- An unchanged input may borrow its owner in an entry frame or caller
  activation that stays live for the whole borrow. A copy from an object
  slot may remain borrowed only while there is no call, collection, or
  write that can release that owner.
- Before a call or allocation, spill live pointer and possibly-owning
  boxed values to dedicated native activation slots. Publish ownership by
  cloning each value with its established tag-specific Rust clone routine.
  Never infer rooting from a raw stack word. Include values used only by
  a deopt map, and function and environment handles. Deduplicate identical
  SSA values within an activation. Keep these owners live throughout the
  safepoint and nested calls. A helper receiving a borrowed argument may
  use the caller's retained owner. A helper that produces a new owning
  value returns it through an initialized owning result slot.
- Drop these slots with ordinary Rust destruction when their values die
  or when the activation returns, deopts or throws. Transfer or clone any
  result before releasing its owner. No heap write barrier is needed with
  the current nursery collector, which counts strong references from old
  objects as roots in a minor collection. Stores still clone or transfer
  the new owner and drop the previous one.

The first slice can keep a live VM entry frame and operate in a region
without safepoints or heap writes. It can borrow from rooted inputs and
unchanged slots, and materialize only at the boundary. This tests the
representation and lowering before adding a new root lifetime protocol.

## Tiering and OSR

Keep baseline admission and execution. Count baseline entries and loop
backedges in the active context, with saturating counters; the optimizer
reads feedback only after a second, higher threshold. Start with 256
baseline entries or 4,096 backedges at a single loop header. Compile on a
scheduler boundary, retain a baseline entry if compilation fails, and
install the optimizer entry only after validation. The prototype uses a
default-off flag and a small subset of each admitted baseline function.

An OSR entry identifies an exact loop header and carries a map of its
live-in operands, frame state and loop-iteration counter. Load and check
those inputs before changing the frame. Then pass them to the same SSA
loop header as the ordinary entry. A failed entry resumes the existing
tier at that header. A failed check inside the loop uses its own PC and
preserves loop charges. Backedge polls and ordinary call-depth checks
continue to enforce execution limits. Delay optimized OSR in metered
contexts until all charged operations have exact accounting.

Charge decoded instructions, SSA nodes created (including inlined nodes),
generated Cranelift IR instructions and retained code bytes against
separate per-compilation and per-context ceilings. Build graphs in bytecode
order and reject over-budget work before installing any entry. Start with
512 bytecodes, 4,096 SSA nodes and 8,192 Cranelift instructions per attempt,
and 100,000 generated IR instructions per context for this tier. These are
initial tuning values. The existing compile-time safety limit can stop a
broken compiler run. Normal tier-up and admission depend on work counts.

## Milestones

Use `v8-suite.mjs --instructions` with matched builds. Check raw Boa counts
and the V8 columns. Keep the prototype default-off. Run interpreter
differential tests including failed checks, `cargo make run-ci`, and
Test262 with JIT on, threshold 1 and JIT off at every milestone.

| Milestone | Increment | Retired instruction target |
|---|---|---|
| Prototype | SSA values across guarded own-slot loads, moves and arithmetic in a region. Existing frames and exact boundary fallback. | Richards at most 87M vs. 131M on `4beb836f0` (at least 1.5×). Measure hot-region coverage if it misses. |
| Calls | Common receiver and argument setup, small monomorphic inlining, and frame materialization for exits. | Richards at most 31M and DeltaBlue at most 110M. |
| Loops | Type-specialized loop bodies, OSR, and redundant-check removal without heap-effect changes. | Crypto, Navier-Stokes and Raytrace each at most 1.5× V8 jitless. |
| Stage 4 | Extend coverage to the hot code that remains on baseline and address the measured slow paths. | Geomean Boa JIT / V8 at or below 10× with every benchmark at or below baseline JIT instructions. |

The main risks are incorrect resumptions after side effects, missed
ownership at safepoints, and loss of feedback when baseline bypasses
handlers. Measure the fraction of execution that actually reaches the
optimized tier. Clean code generation for a small fraction of instructions
only has a small whole-program effect. If the first slice misses its
target, report its coverage and the costs that remain before widening it.

## Prototype result

An opt-in Cranelift lowering in `core/engine/src/jit/baseline/ssa.rs` emits
read-only regions of up to 12 bytecodes inside the existing boxed
baseline. It keeps unboxed int32 results and borrowed boxed values in SSA,
shares receiver checks, and commits the changed registers at a region
exit. A failed guard enters the original baseline lowering with the
registers untouched. The experiment uses existing named own-slot feedback
and guards for int32 inputs. Enable it with `BOA_JIT_SSA_PROTOTYPE=1`.
Set the variable to `profile` to count executions and writebacks in
`bench-compare-runner` outside instruction measurements.

```sh
cargo build --profile release-fast -j 4 -p boa_benches --bin bench-compare-runner
export BOA_RUNNER=target/release-fast/bench-compare-runner
node tools/bench-compare/v8-suite.mjs richards --instructions
BOA_JIT_SSA_PROTOTYPE=1 node tools/bench-compare/v8-suite.mjs richards --instructions
```

On the same runner, Richards went from 131.98M to 132.88M retired JIT
instructions per iteration, a 0.68% increase across three paired runs. In
the separate 40-iteration warm profile, nine regions ran successfully
374,734 times with zero guard misses. They averaged 3.4 bytecodes per hit.
Every hit used reference-counted writeback to the VM frame. Each function
call still paid for an ordinary frame. The result misses the 1.5× target.
The next factor to test is a window-free optimized callee or an inlined
callee, where successful execution can keep values in SSA across the call
and materialize frames only at exits and runtime boundaries.

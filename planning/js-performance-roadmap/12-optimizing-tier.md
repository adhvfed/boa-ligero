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
mapped `arguments`, spread, and functions with handlers or unmodeled
environment changes on the baseline until they have frame maps and
differential coverage. A region can end before an unhandled opcode.
The baseline still covers cold paths and the rest of the function.

Collect bounded feedback per bytecode site after promotion to baseline.
Use the existing named IC to record receiver shapes and data-slot
descriptors. For an inherited data load, also check the immediate
prototype holder's shape and read its current slot. Verify ordinary
lookup and use the cache's rules for rejecting accessors, intermediate
prototypes and dictionary receivers. Add a small observed-kind mask for
numeric inputs and results, and ordinary callee identity plus arity for
calls. Record up to four targets at a call site and distinguish int32,
double and other values. Stop sampling stable sites until a miss.
Snapshot the feedback for compilation.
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
existing `JsValue` ownership rules. A generated store can write a primitive
word directly. If either value owns a reference, use the typed source and
update ownership in Rust. Reload storage pointers after any operation that
can move the storage. A shared shape proves layout. A fixed holder such as
the immediate prototype or realm global object can also use a unique shape
if the guard checks its layout revision. Other unique receivers use the
cache helper. Keep shape facts across pure code. A store may invalidate a value
fact on any alias, and a call invalidates mutable heap facts unless it has
a proven narrower effect. An allocation can collect and run Map and Set
iterator finalizers, which change iterator data and invalidate facts about
it. Lower the resulting graph to Cranelift using
block parameters for joins. Let its register allocator spill SSA values to
native stack slots.

## Checks and resuming the interpreter

Before each potentially failing operation, record a compact frame map.
The map names each live register, operand stack value and return value.
It carries the callee, realm, active runnable, environment handles and
`env_fp`, receiver, argument count and arguments, `THIS_VALUE_CACHED`,
loop-iteration count, binding stack, iterators and disposable resources.
Rebuild frames through ordinary call preparation and its shadow-stack
push. Restore inherited active runnables, the coerced receiver and its
cached flag, and mark `JIT_ENTRY_ATTEMPTED` and `JIT_OSR_CLOSED` before
resuming the interpreter. The first slice admits ordinary nonlexical
calls whose receiver is already normalized, and bytecode that cannot
create binding-stack entries, iterators, disposable resources or local
environments. It can reconstruct those empty components and a zero loop
count from the function plan.

A value recipe is an SSA location, a constant, an owning activation slot,
or a VM frame and slot index. VM stack growth can move every slot. Resolve
an indexed owner before rebuilding any frames and publish an owning copy
in the activation if it must survive the boundary. An effectful operation
ends at a bytecode boundary. A check on its result uses the next-PC map
with the boxed result already in the destination. A guard before an
effect uses the start PC of the bytecode that still has to run.

On a failing edge, generated code spills the map's live values and passes
its frame description to the Rust exit routine. The routine boxes those
values and acquires their ownership before the machine frame returns.
Each lean caller appends its own frame and its inlined callers when the
callee returns an exit status. The entry bridge rebuilds the accumulated
chain outermost first, restores the environment handles and sets each
caller's PC to the call continuation. The innermost PC is the start of
the pending bytecode for a deopt. A runtime operation
that has already thrown uses the post-fetch PC because `handle_error`
selects a handler at `pc - 1`. This preserves the exception without
executing the throwing operation twice.

Machine callers capture their exit state before propagating the status
to the entry bridge. Materialization clones each owning value
into the VM before the activation's usual destruction. A slot transferred
by move must instead be cleared in the activation at transfer. One owner
must be released exactly once. After the outermost machine call returns,
the interpreter continues at the materialized PC.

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
using this convention. Select callees whose realm and `script_or_module`
match the caller's. Check these when selecting or inlining a target, and
at the bridge from a materialized VM caller. Decline cross-realm or
cross-module calls at the call boundary. Runtime helpers that inspect
`Context::realm`, intrinsics, the active script or module, or the active
function need the actual callee frame even in a single realm. Treat every
call to a native function and every VM-visible or allocating helper as a
materialization boundary. Restore the active frame and its fetch or
continuation PC before running the helper so that shadow-stack callers,
errors and `Context::stack_trace()` see the same state as in the
interpreter. Count these boundaries separately. Leaf Rust helpers on
explicit values or metadata may run without VM frames when they cannot
allocate on the managed heap, inspect the VM or run JavaScript.

An optimized entry can execute `New` for an ordinary ECMAScript constructor.
It checks the constructor and result-slot capacity before any effect,
materializes the caller, and uses the VM constructor and return paths.
The scheduler can enter baseline code for the constructor body. After a
successful return the bridge removes the temporary frame and restores the
entry call record, then optimized code resumes with the constructed
object in an owning activation slot. A throw uses the VM's post-fetch PC
and unwinds the materialized frame. The root area is registered for the
whole operation. Functions that contain this boundary are selected as
entry functions so the enclosing frames are already materialized.

Each lean entry increments a logical depth counter against the remaining
VM recursion limit and checks its stack address against the native stack
limit with space reserved for the exit helper. Inlined calls count toward
the same JS limit. Include the register and operand footprint of omitted
frames in the value-stack check. At a limit, materialize the caller chain
and let the ordinary call path throw its catchable RangeError. Bound native
recursion independently. The first slice selects acyclic optimized body
chains and can also check their maximum possible footprint at entry.

Inline a small monomorphic ordinary callee by substituting its receiver
and arguments into a copy of its SSA graph. Start with at most 24 callee
bytecodes, two inlining levels, no recursive inlining and a total graph
size cap. Guard function identity at the call, including when an inherited
property supplied that value. A site with two to four targets can dispatch
among the observed entries after validating the receiver shape or the
resolved function identity. Richards' `this.task.run(packet)` has four
targets, so measure coverage there as well as the number of hot callees
that fit the inlining cap. Retain an inlined frame descriptor for the
callee's code and actual environment. Keep the caller's continuation and
all live caller values in its frame map. An embedded function, prototype
holder, shape or code-block identity must have an owner or a generation
check. Prefer weak owners where the artifact can check that they are live.
Use bounded strong owners for the initial embedded call targets and
release them with their backend. An address alone can match a later
allocation.

Boa's collector in `core/gc/src/lib.rs` discovers roots when a `Gc`'s
reference count exceeds its computed heap-edge count. A raw pointer or a
copy of a boxed word in a machine register contributes nothing to that
count. At a safepoint, every live object must have an owning handle
outside the traced heap or an entry in an active collector root area.

- The VM entry call record owns its operands by stack index. The bridge
  copies borrowed typed values into fixed native slots. At an exit, it
  acquires owners for the whole frame chain before resizing the VM stack.
  Cloning from a borrowed entry value uses the ordinary value clone.
- Copy a directly loaded object into an activation slot and publish that
  slot in the initialized prefix. The collector can reclaim an object
  only during collection, so the slot still refers to a live object
  after an aliasing store releases the heap owner. Register the area with
  `boa_gc::with_roots` at every operation that may collect while those
  slots remain in use. This includes the explicit GC poll in differential
  tests and frame reconstruction. The collector traces registered areas
  in minor and full collections and during the post-finalization mark.
  The generated slot copy does not change the reference count.
- Strings, symbols and BigInts are freed on their final reference, even
  between safepoints. Clone from the actual property slot before a
  possible aliasing store releases one of these values. Helpers that
  produce owning values still return them through owned result slots.
  Keep values used only by deopt maps live under the same rules as
  other values. Embedded function and environment handles have owners.
- Drop these slots with ordinary Rust destruction when their values die
  or when the activation returns, deopts or throws. Transfer or clone any
  result before releasing its owner. No heap write barrier is needed with
  the current nursery collector, which counts strong references from old
  objects as roots in a minor collection. Stores still clone or transfer
  the new owner and drop the previous one. Activation roots feed the same
  tracing and ephemeron marking as other roots. The collector does not
  run JavaScript while these roots are live.

The current activation uses a bounded append-only area. A lean call
shares it with its caller. When the area fills, optimized code exits at
the pending bytecode before publishing a new slot. Successful return
clones the result before the activation ends. Tighter liveness can reuse
slots once all users of a borrowed value, including exit maps, are dead.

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
continue to enforce execution limits. Refuse every optimized entry,
including prepared function entries and OSR, while execution checkpoints
are required or the loop limit is finite. Metered entry needs exact
accounting for charged operations.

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
For Calls, include exits from inlined frames after committed stores.
Repeat the engine and Test262 runs with the optimizer forced on and
`gc-stress` built in, using `BOA_GC_STRESS=1`. Report optimized entries,
inlined and lean calls, misses, and the runtime boundaries that required
frames. Count how many hot methods fit 24 bytecodes. Measure DeltaBlue
separately since constructors and native `Function.prototype.call`
transfer to the VM in this slice.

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

## Calls experiment

The call tier compiles small acyclic ordinary functions entered from the
boxed or numeric baseline. It uses Cranelift SSA for registers and
operands and guard-selected call targets. The receiver and the first two
argument words travel in machine registers. Owning inputs and pointer
loads have stable native owner slots. A successful out-of-line call
passes its inputs through those slots and returns a native result.
The exit path captures the live continuation state before returning to
each machine caller. The entry bridge reconstructs the complete chain,
then the interpreter runs the VM-visible operation at its bytecode PC.

The artifact limits are 96 bytecodes per function, 24 for an inline
target, and two inline levels. Keep up to four observed targets by actual
callee identity. Named loads use native own-slot guards and the existing
receiver and holder shape guards for inherited slots. Indexed accesses
cover plain array data and stores into compatible existing dense slots.
The compiler counts candidate functions, installed versions and calls at
each boundary in profile mode.

```sh
cargo build --profile release-fast -j 4 -p boa_benches --bin bench-compare-runner
export BOA_RUNNER=target/release-fast/bench-compare-runner
BOA_JIT_OPTIMIZING=0 node tools/bench-compare/v8-suite.mjs richards deltablue --instructions
BOA_JIT_OPTIMIZING=1 node tools/bench-compare/v8-suite.mjs richards deltablue --instructions
BOA_GC_STRESS=1 BOA_JIT_OPTIMIZING=force cargo test -j 4 -p boa_engine --features gc-stress
```

`BOA_JIT_OPTIMIZING=profile` records call coverage at the normal optimizer
threshold. `force` lowers the optimizing threshold to two observed calls
for correctness testing. The optimizing tier runs by default in supported
JIT builds. Set `BOA_JIT_OPTIMIZING=0` to use the baseline tier.

Three paired instruction runs on `7039a067c` with this experiment gave
the following medians, in millions per iteration.

| Benchmark | Baseline JIT | Optimizing enabled | Change | V8 jitless | V8 |
|---|---:|---:|---:|---:|---:|
| Richards | 130.79 | 125.58 | −3.99% | 30.64 | 2.89 |
| DeltaBlue | 319.90 | 285.26 | −10.83% | 54.96 | 3.85 |

The Richards result remains above the 87M and 31M gates, and DeltaBlue
remains above 110M. In a separate 40-iteration warm Richards profile, 11
function and arity pairs reached the optimizing threshold and five fit
the inline limit. There were 228,047 optimized entries, 169,118 inlined
calls, 39,453 lean calls and 130 exits. The baseline still saw 1,180,920
native entries. Four-way dispatch works in a differential test. The
Richards profile recorded zero optimized polymorphic calls. DeltaBlue
recorded 96 native-function boundaries and 517,753 inlined calls.

Calls entering from the baseline still construct a VM argument record
and go through the Rust entry bridge. Pointer loads still acquire owners,
and inherited reads still use the Rust inline cache. Out-of-line lean
calls spill the caller's continuation before transferring control. The
measurements leave these costs and wider call-site coverage as the next
places to investigate.

### Receiver-shape dispatch

For a named load followed by operand pushes and a call, record the
connection if no branch enters the sequence between the load and call.
Use the named inline cache to select up to four receiver and prototype
layout guards. Read the current method slot and verify the actual
function identity because replacing a method can leave both shapes
unchanged. A successful load supplies a call-arm index and borrows the
compiled target's retained function value. Other loads and calls follow
the ordinary guards and exact bytecode exits.

Compile observed out-of-line targets before a polymorphic caller.
Traverse at most three levels of dependencies and charge generated IR
to the existing context budget. Keep the 24-bytecode, two-level inline
limits. Whole-function plans can cover up to 512 bytecodes, subject to
per-function and per-context IR limits. Large bodies exhaust the inline
expansion budget and can still call already compiled lean callees.
Local loops carry an SSA iteration counter that the exit helper
restores. An exit at an unresolved call can supply another ordinary
target to the next version within the two-version limit.

## Loops result

At `58435d167`, the boxed baseline can enter a numeric kernel at a hot
loop header. The kernel keeps values unboxed across branches and inner
loops. It can write only existing elements of numeric arrays. Failed
checks restore the live registers and resume at the pending bytecode.

Crypto and Navier-Stokes use 0.61 and 0.044 times V8 jitless's instruction
count. Raytrace still uses 3.63 times V8 jitless's count. Its profile over
200 iterations recorded zero kernel entries, about 51,000 constructor
boundaries and about 56,000 materialized calls per iteration. That points
to reducing call and constructor costs for object-heavy workloads.

The kernels run only when the loop iteration limit and execution
checkpoints are disabled. Ligero's author scripts keep both active.
The standalone JIT results measure throughput with those limits disabled.

## Calls and initializers result

At `e7938232c`, short native argument lists stay on the stack, forwarded
receiver methods resolve directly, guarded forwarded initializers stage
their own data-property additions before committing, and compiler-planned
call operands and result delivery run in both unmetered and metered modes.
Raytrace drops from 3.63 to 2.90 times V8 jitless's count in the JIT
(782.0M to 624.9M) and from 794.0M to 654.0M in the interpreter; Earley-Boyer
drops 9.8% in the interpreter (3,025.2M to 2,728.2M) and 3.4% in the JIT.
In Ligero's metered execution mode (instruction budget + deadline), the
eight-benchmark geomean drops 14.2% against `1d49c9b89`.

## Object-heavy code at `2709e234f`

The next milestone targets DeltaBlue, Earley-Boyer, Raytrace and Splay. To
find where their instructions go, a throwaway counter recorded for each
function when the tier planned it, why it refused it, how often optimized
code entered and exited it, and when it retired the version. MacOS
`sample` gave the self time of the Rust helpers. Both ran the JIT for 40
iterations. The counter is not part of the tree.

| Cause | Evidence | Status |
|---|---|---|
| Constructor calls, `new C(...)`, and the `function () { this.initialize.apply(this, arguments); }` wrapper. They never reach the tier as entries, and a `new` inside optimized code leaves through a frame-materializing boundary. | Raytrace: 2.7 million VM frames per context for the wrappers, and about a quarter of the samples in `Initializer::apply`, `native_function_call`, `function_construct`, `install_frame` and the boundary helpers. Earley-Boyer: 10.6 million `new sc_Pair` frames. | Open. The largest item. |
| Hot functions the tier refuses, or that exit and retire. | Earley-Boyer's `one_way_unify1` (8.1 million frames) holds `instanceof`, a global read-modify-write (`GetNameGlobalAndLocator`) and `new`. `typeof` blocks `sc_isNumber`. The 96-entry function table fills with one-use closures and refused 604,000 calls. | Tried: `instanceof` through a leaf helper, a call from a function to itself, a larger table with eviction. The counts stayed equal or rose (Earley-Boyer +7.5% once more functions were admitted and still left at `new`). Not kept. |
| A call to a native function (`Math.sqrt`, `Array.prototype.push`) leaves optimized code. Eight exits retire the version. | Raytrace `magnitude`, 259,000 calls per context. DeltaBlue `OrderedCollection` `add` and `remove`, about 140,000. | Open. |
| A property read served by the second prototype. | DeltaBlue: 2.3 million generic lookups of `output` and `input`, and the optimized `execute` methods left at the load until they retired. | Fixed. |
| `int32 / int32` always left optimized code. | DeltaBlue's scale and offset constraints. | Fixed. |
| Each optimized entry copied a 4 KB activation record with `memmove`. | About one in eight instructions in DeltaBlue's profile. | Fixed. |
| Allocation and collection. | Splay: `malloc` and `free` 24%, collection 13%, drop glue 7% of the samples. | Open, outside `jit/`. |
| A property addition uses a one-entry transition cache per site. | Splay: 12,500 generic additions of `left` and `right` per context. | Open. |

A larger polymorphic cache is not a remedy. With eight entries instead of
four, Raytrace and Splay stayed within 0.1% of the old counts.

### Result at `b993804d4`

Millions of instructions per iteration, `--release` builds of `98bd6cfee`
(the base, with the metered mode) and `b993804d4`. The metered column is the
interpreter under an instruction budget and a deadline, which Ligero uses.

| benchmark | boa before | boa after | metered before | metered after | JIT before | JIT after | v8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| crypto | 1,755.4 | 1,754.0 | 2,316.7 | 2,313.4 | 849.1 | 848.0 | 47.4 |
| deltablue | 202.8 | 177.7 | 233.0 | 207.3 | 183.9 | 139.7 | 3.3 |
| earley-boyer | 2,779.8 | 2,780.9 | 3,319.6 | 3,319.4 | 2,806.9 | 2,802.2 | 59.1 |
| navier-stokes | 1,512.4 | 1,511.1 | 1,782.0 | 1,781.3 | 54.3 | 54.5 | 42.4 |
| raytrace | 664.6 | 666.8 | 809.3 | 810.0 | 633.6 | 636.1 | 19.6 |
| regexp | 490.6 | 489.9 | 525.9 | 523.7 | 472.9 | 472.1 | 110.4 |
| richards | 111.1 | 111.1 | 130.7 | 130.7 | 24.4 | 24.3 | 3.0 |
| splay | 60.0 | 59.9 | 66.5 | 65.9 | 59.0 | 58.9 | 1.7 |

Geometric mean against V8's count: interpreter 30.5 to 30.0, metered
35.9 to 35.3, JIT 14.9 to 14.3. The target is 10. Only DeltaBlue
moves by more than 1% (interpreter −12.4%, metered −11.0%, JIT −24.1%), and
no benchmark is more than 0.4% worse in any mode. Four commits made the
change:

- The inline cache serves a property that the second prototype owns. On the
  same tree without this commit, DeltaBlue falls from 218.4 to 195.2 in the
  interpreter, from 248.2 to 224.9 metered and from 200.8 to 151.2 in the JIT
  (`release-fast` builds). The cache is filled from the uncached read, which
  finds data properties at any depth. Its entries live in their own list, so a
  full list does not turn the site megamorphic. A first version added the
  lookup to `read_data` itself and cost the interpreter up to 1.4% on code
  that never meets a second prototype.
- `0 / -N` on int32 values gives `-0`. This is a correctness fix with no
  performance effect.
- The tier divides `int32` values (DeltaBlue JIT −2%).
- The activation record is built in place (DeltaBlue JIT −17% and Raytrace JIT
  −4% in `release-fast` builds). Whether the compiler copies the record
  depends on its inlining choices, and the attribute fixes the choice.

### Negative zero

`JsValue::div` and `div_fast` kept an exact int32 quotient even for a zero
dividend with a negative divisor, so `(0 | 0) / ~4` gave `0` instead of `-0`.
A sweep of 14 int32 values on each side (3,900 cases, plus loops, literals
and forwarded calls) was compared with Node through `Object.is`, in the
interpreter, the baseline tier and the optimizing tier (default, forced and
off), and in the numeric loop kernels. It found no other wrong result: `*`,
`%`, unary minus, compound assignment, `**`, `Math.floor`, `ceil`, `round`,
`trunc`, `abs`, `sign`, `sqrt`, `min`, `max`, `imul`, `clz32`, constant
expressions, `call`, `apply`, register blocks, short methods and pure
loops are correct. Test operands must come from `| 0`, `~` or an
`Int32Array`, because a negative literal can be a double.

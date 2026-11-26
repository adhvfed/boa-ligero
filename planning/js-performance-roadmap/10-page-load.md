# 10 — Page load: parse less, compile less

On script-heavy pages in Ligero, most of Boa's time goes to getting code ready
(parsing, scope analysis, compiling), not to running it. Execution matters more
once a page is interactive. This plan is about the load.

## What a page load does with its code

Ligero counted, for each mirrored page in `tools/demo-gate/mirrors`, the
functions Boa compiled and the ones that were called before the load ended:

| Page | Functions compiled | Called during load | Bytecode called |
|---|---|---|---|
| github-repo | 22,647 | 14% | 20% |
| react-dev | 6,917 | 29% | 45% |
| vg-no | 6,755 | 21% | 33% |
| skeidar-no | 15,755 | 23% | 37% |
| hacker-news | 1,177 | 8% | 29% |

So 55-80% of the bytecode Boa builds during a load never runs, and neither does
the AST it was built from.

Two more facts decide the plan:

- **Parsing costs about 2.7 times compiling.** On the react-dev bundle, parse
  takes 37 ms and compile 13 ms (`examples/src/bin/bundle_bench.rs`).
- **The AST takes about 2.5 times the memory of the code.** The react-dev
  bundle holds 29 MB after parsing and 11.6 MB once compiled
  (`examples/src/bin/ast_memory.rs`).

## Why lazy compilation alone is not enough

Ligero measured each way to compile later, on the same pages:

- **Compiling when a function object is first created** saves almost nothing.
  73-78% of nested functions are created during a load, though only about 20%
  are called: module-level declarations, object literal methods and class
  methods are all created as their enclosing code runs. Compile time did not
  change measurably, and peak memory rose by up to 4% for the stubs and the
  kept ASTs. The attempt is on the `experiment/lazy-function-objects` branch.
- **Compiling on the first call and keeping the AST** would skip about 80% of
  nested compiles, about a sixth of parse+compile, but keeps the AST of every
  function created and not called. The AST takes 2.5 times the memory of the
  code it compiles to.
- **Keeping only the source span and parsing again on the first call** costs
  more than it saves. The functions that are called cover 50-65% of the
  nested source text, because a function's span includes its nested
  functions, and parsing costs about 3 times compiling.

Compiling is about a quarter of the time a load spends getting code ready.
Parsing is the rest, so the work has to remove parsing.

## What lazy parsing did on real pages

The `lazy-parse` branch skips nested function bodies with the scanner,
validates them fully on worker threads before the script runs, and parses
each body again on its first call. Against fully eager Boa, in Ligero:

| Page | JS thread instructions | Process instructions | JS heap |
|---|---|---|---|
| github-repo | -6.6% | +14.8% | -24% |
| react-dev | -1.6% | +10.3% | -29% |
| vg-no | -9.1% | +5.4% | -3% |
| wikipedia-norway | +0.9% | +1.2% | -20% |

`main` already compiles on the first call, which alone saves 4.6% on
github-repo, so the parsing part adds about 2% there. A main-thread profile
of github-repo shows why:

- The parse itself shrinks by 59%, but the script then waits for the
  validation workers for more than half of the eager parse time.
- The code that runs during a load is 50-65% of the source text, not the
  19-44% its bytecode share suggests, because a module factory runs while
  its nested helpers do not. That code is lexed twice: once by the scanner
  and again by the late parse.

The branch is kept, not merged. Lazy parsing would pay only with a scanner
that finds early errors itself, so no workers are needed, and with less of
the loaded code being called. The memory saving is real and can be revisited
for memory-constrained use.

Inside the eager parse on github-repo's main thread, the lexer is 30%,
`malloc` and `free` 20%, scope analysis 15%, the interner 8% and the
early-error walks over the AST 8%.

## Parser constant factors, measured

Parse+compile of the bundle corpus, in retired instructions per run:

| Change | Instructions |
|---|---|
| Fewer whole-AST walks: `super` and `eval` searches, escape analysis merged into binding collection | -1.8% to -3.6% |
| Constant folding per function at its first compile | -1.9% to -2.8% |
| Lexer and interner: common strings matched without hashing, token ring writes in place, inlined character checks | -10.3% to -11.5% |
| Expression parser: levels skipped for operands, `ast::Expression` shrunk from 168 to 56 bytes | -18.2% to -19.7% |
| Scope analysis: no scope for empty blocks, one name hash per lookup, linear search in small scopes, scopes numbered without a second walk | -5.2% to -7.0% |

Each step kept the bytecode of the 423 page scripts identical and test262
unchanged. Shrinking the expression node paid more than any parser logic
change, because every operand is moved and copied through the precedence
levels.

A release Ligero then spends, on the main thread of github-repo, 18% in JS
parsing, 3% in compiling, 6% in garbage collection, 21% running JavaScript
and 29% in CSS style. On react-dev, running JavaScript is 52%. Interpreter
time is spread over many functions, none above 1% of the main thread.
`malloc` and `free` are 16-17% of both parsing and the whole main thread.

## The plan

1. **Keep cutting the parser's constant factors.** Each round so far took
   7-28% off parse time: byte-level lexing, fewer whole-AST walks, one
   `JsString` per name. What remains: about 18% of parse+compile is `malloc`
   and `free` for AST nodes (an arena would remove most of it), and several
   early-error checks still walk the AST separately.
2. **Parse function bodies lazily.** For a function that is not invoked right
   away, the main thread scans its body with the lexer instead of parsing it:
   - The scan finds the end of the body. A stack of open brackets tells a
     regular expression from a division after `)` and `}`.
   - Every identifier token in the body counts as a use of an outer binding.
     That marks more outer bindings as escaping than a full parse would, which
     costs some speed in the outer function but stays correct. A use of
     `eval`, `arguments`, `this`, `super` or `new.target` is noted the same
     way.
   - The early errors in the body are still found before the script runs: a
     worker thread parses each skipped body with its own interner, and the
     script waits for those results before it starts.

   The function keeps its source span and its outer scopes. On the first call,
   Boa parses the body from the source text it already keeps for
   `Function.prototype.toString`, analyses it against the stored scopes and
   compiles it. A function wrapped in parentheses is parsed eagerly, since it
   is usually invoked at once.

   This removes the main thread's parse, scope analysis and compile for the
   code that is never called, and memory goes down instead of up.

   The scanner is on the `lazy-scan` branch
   (`Parser::scan_function_body`). On 143,420 function bodies from the page
   corpus it ends where the parser ends and finds every outer name the
   parsed body uses. It retires 53-59% of the instructions a full parse of
   the same bodies does, almost all of it in the lexer. Skipping a body
   therefore saves about 60% of its parse+compile, and since 56-81% of the
   bytecode never runs, lazy parsing should cut roughly 30% of parse+compile
   after the cost of scanning nested bodies again when their outer function
   is called. On github-repo that is about 11% of the load. Not decoding and
   interning the values of string literals during the scan is the next
   saving.
3. **Cache compiled code across loads**, keyed by a hash of the source, so a
   revisit or a second page of the same site skips the work entirely.

## How to know a change is right

These checks are cheap, so run them on every change:

- `examples/src/bin/bytecode_dump.rs` prints the bytecode of every function
  in a script. The bytecode must stay identical on a corpus of real page
  scripts. For lazy parsing, force every lazy function to compile first.
- test262 with `-O --no-jit`, compared with `boa_tester compare`.
- `bundle_bench`, `module_bench` and `ast_memory` on
  `tools/bench-compare/bundle-corpus`, alternating the old and new build.

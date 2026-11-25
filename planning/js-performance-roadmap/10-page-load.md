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

   The scan is cheap enough. Running the lexer over a whole bundle, with the
   bracket stack deciding between a regular expression and a division and
   continuing template literals after `}`, retires 23-27% of the instructions
   that parsing and compiling the bundle does. It lexed all four bundles of
   the corpus without an error.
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

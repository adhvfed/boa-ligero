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

Compiling a function on its first call can keep either the function's AST or
only its source span.

- **Keeping the AST** saves the compile of the functions that never run, about
  a sixth of parse+compile. The stored ASTs roughly double the memory a script
  holds, since the AST is 2.5 times the code.
- **Keeping the source span** and parsing the function again on its first call
  costs more than it saves. The functions that do run hold about 40% of the
  bytecode, and parsing them again costs 2.7 times what compiling them did.

## The plan

1. **Keep cutting the parser's constant factors.** Each round so far took
   7-28% off parse time: byte-level lexing, fewer whole-AST walks, one
   `JsString` per name. What remains: about 18% of parse+compile is `malloc`
   and `free` for AST nodes (an arena would remove most of it), and several
   early-error checks still walk the AST separately.
2. **Parse function bodies lazily.** For a function that is not invoked right
   away, scan its body without building an AST. The scan must still:
   - report every early error the specification requires at load,
   - find the identifiers the body uses from outer scopes, so scope analysis
     can still tell which outer bindings escape,
   - note uses of `arguments`, `eval`, `this`, `super` and `new.target`.

   The function keeps its source span and its outer scopes. On the first call,
   Boa parses the body from the source text it already keeps for
   `Function.prototype.toString`, analyses it against the stored scopes and
   compiles it. A function wrapped in parentheses is compiled eagerly, since
   it is usually invoked at once.

   This removes the AST, the scope analysis and the compile for the 55-80% of
   code that never runs, and memory goes down instead of up.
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

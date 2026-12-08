# boa-ligero

**A high-performance fork of [Boa](https://github.com/boa-dev/boa) featuring a Cranelift-backed tiered JIT, inline object storage, compact strings, and GC/RegExp optimizations — targeting V8-class performance in pure Rust while preserving ECMAScript `test262` conformance.**

> [!NOTE]
> `boa-ligero` is an active performance fork of [boa-dev/boa](https://github.com/boa-dev/boa), developed for Ligero. All upstream ECMAScript conformance work, crates, and dual `Unlicense OR MIT` licensing belong to the Boa project and its contributors.

---

## What's Different from Upstream Boa

- **Tiered Cranelift JIT (`jit`, enabled by default)**
  - **Baseline JIT** for fast tier-up out of the bytecode interpreter.
  - **Optimizing SSA JIT** with speculative polymorphic inline caches, cross-call cache/shape validation, function inlining, escape/virtual-object scalar replacement, fast call paths, dense & typed-array specializations, and inline builtin lowering.
  - **Loop-kernel optimizer** compiling hot numeric, array, and inner-callee loops directly into tight native kernels with hoisted guards and OSR-style deoptimization back to the interpreter.
- **Object, String, and Value Representation**
  - **Inline object storage** keeping small objects' property slots contiguous inside the object allocation to avoid extra heap indirections.
  - **Compact tagged `JsString`** replacing heap vtables with compact tagged headers and fast Latin-1/UTF-16 concatenation paths.
  - **NaN-boxed `JsValue`** by default (with `--features jsvalue-enum` preserved as a portable fallback).
- **Garbage Collector & RegExp**
  - **Alternating 2-bit mark epochs**, zero-RC reclamation fast paths, and packed resurrection/trace flags in `boa_gc`.
  - **Specialized RegExp fast paths** for fixed-width, literal, and boolean matching.
- **Zero-Compromise Conformance**
  - Every JIT tier and runtime optimization is validated against the full `test262` suite across `jit`, `jit1` (immediate tier-up), and `nojit` — in both normal and GC-stress modes — matching interpreter pass/fail results with zero panics or crashes.

---

## Performance (V8 Benchmark Suite)

Measured on **Apple M4 (macOS arm64)** with `--release` at commit `8f993365a` against **V8 `14.6.202.34-node.40`** (both full V8 and `node --jitless` Ignition).

### CPU Instructions Retired (Millions / iter — lower is faster)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `boa-jit / v8` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 1,575.7 | **34.1** | 1,383.0 | 48.0 | **0.71×** |
| `deltablue` | 148.1 | 14.5 | 54.7 | 4.0 | 3.63× |
| `earley-boyer` | 1,787.0 | 289.0 | 611.1 | 58.4 | 4.95× |
| `navier-stokes` | 1,390.9 | **23.9** | 1,244.7 | 43.0 | **0.56×** |
| `raytrace` | 404.8 | 34.6 | 215.0 | 19.9 | 1.74× |
| `regexp` | 224.1 | **79.0** | 336.2 | 110.6 | **0.71×** |
| `richards` | 86.1 | 5.7 | 30.7 | 2.9 | 1.97× |
| `splay` | 32.2 | 8.4 | 16.1 | 2.0 | 4.20× |
| **Geomean** | — | — | — | — | **1.72×** |

- **`boa-jit` vs `boa` interpreter:** **0.09×** instructions (~11× fewer instructions retired)
- **`boa-jit` vs `v8-jitless` (Ignition):** **0.15×** instructions (~6.7× fewer instructions retired)
- **`boa-jit` vs full `v8`:** **1.72×** geomean — retiring fewer instructions than full V8 on `crypto`, `navier-stokes`, and `regexp`.

### Wall-Clock Score (Higher is faster, 2-round median)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `v8 / boa-jit` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 1,771 | **146,431** | 2,571 | 87,546 | **0.60×** |
| `deltablue` | 1,083 | 17,422 | 2,788 | 198,804 | 11.41× |
| `earley-boyer` | 2,987 | 12,615 | 11,812 | 143,816 | 11.40× |
| `navier-stokes` | 2,595 | **68,715** | 3,461 | 68,190 | **0.99×** |
| `raytrace` | 3,916 | 49,875 | 6,932 | 112,664 | 2.26× |
| `regexp` | 8,484 | **21,695** | 4,726 | 19,020 | **0.88×** |
| `richards` | 827 | 19,840 | 2,231 | 59,542 | 3.00× |
| `splay` | 3,573 | 9,172 | 12,603 | 74,613 | 8.14× |
| **Geomean** | — | **11.47× vs interp** | — | — | **2.80×** |

- **`boa-jit` vs `boa` interpreter:** **11.47×** faster wall-clock geomean
- **`boa-jit` vs `v8-jitless` (Ignition):** **5.9×** faster wall-clock geomean (`v8-jitless / boa-jit = 0.17×`), ahead of Ignition on **7 of 8** benchmarks
- **Ahead of full V8 on wall-clock in 3 of 8 benchmarks:** `crypto` (`1.67×` faster), `regexp` (`1.14×` faster), and `navier-stokes` (`1.01×` faster).

### Reproducing Benchmarks

Build the release comparison runner and invoke [`tools/bench-compare/v8-suite.mjs`](./tools/bench-compare/v8-suite.mjs):

```bash
cargo build --release -p boa_benches --bin bench-compare-runner

# Wall-clock scores across all 8 V8 benchmarks (3 rounds median)
node tools/bench-compare/v8-suite.mjs --rounds 3

# Retired CPU instruction counts (macOS /usr/bin/time -l; load-insensitive)
node tools/bench-compare/v8-suite.mjs --instructions

# Run a single benchmark
node tools/bench-compare/v8-suite.mjs crypto --rounds 3
```

---

## ECMAScript Conformance (`test262`)

Verified on commit `ff76f1d6f` across all 6 execution modes:

| Mode | Passed | Ignored | Failed | Panics / Segfaults |
| :--- | ---: | ---: | ---: | ---: |
| `nojit` (interpreter) | 51,999 | 761 | 365 | 0 |
| `jit` (default tier-up) | 51,999 | 761 | 365 | 0 |
| `jit1` (threshold = 1) | 51,999 | 761 | 365 | 0 |
| `nojit` + `GC_STRESS` | 51,999 | 761 | 365 | 0 |
| `jit` + `GC_STRESS` | 51,999 | 761 | 365 | 0 |
| `jit1` + `GC_STRESS` | 51,999 | 761 | 365 | 0 |

---

## Quick Start

Requires Rust **1.91.0+** (Rust 2024 edition). The Cranelift JIT targets native `aarch64` and `x86_64` hosts.

### Running JavaScript via the CLI

The JIT and fast allocator (`mimalloc` on macOS/Windows, `jemalloc` on Linux) are enabled in the default `boa_cli` build:

```bash
# Run a script with the tiered JIT enabled
cargo run --release -p boa_cli -- script.js

# Run interpreter-only (disables JIT backend creation)
cargo run --release -p boa_cli -- --no-jit script.js

# Start the interactive REPL
cargo run --release -p boa_cli
```

Common CLI flags:
- `--no-jit` — run on the bytecode interpreter without initializing a JIT backend
- `--strict` — evaluate in strict mode
- `-m, --module` — evaluate input files as ES modules
- `-O, --optimize` — enable bytecode optimizer passes
- `-a, --dump-ast [<FORMAT>]` — dump AST (`debug`, `json`, `json-pretty`)
- `-t, --trace` — print each bytecode instruction (requires `--features trace`)
- `--debug-object` / `--test262-object` — expose `$boa` or `$262` host helpers

### Embedding `boa_engine` in Rust

Add `boa_engine` from this repository in your `Cargo.toml` (`jit` is enabled by default):

```toml
[dependencies]
boa_engine = { git = "https://github.com/adhvfed/boa-ligero.git" }
```

```rust
use boa_engine::{Context, JsResult, Source};

fn main() -> JsResult<()> {
    let mut context = Context::default();
    let result = context.eval(Source::from_bytes(
        r#"
        let sum = 0;
        for (let i = 0; i < 100_000; i++) sum += i;
        sum
        "#,
    ))?;

    println!("{}", result.display());
    Ok(())
}
```

### Notable `boa_engine` Feature Flags

- `jit` *(default)* — enables the Cranelift baseline, optimizing, and loop-kernel JIT tiers. Omit defaults (`default-features = false`) for portable or interpreter-only builds.
- `float16`, `temporal`, `xsum` *(defaults)* — Float16 typed arrays, Temporal API, `Math.sumPrecise`.
- `intl` / `intl_bundled` — `Intl` builtin support (with optional bundled ICU4X data).
- `jsvalue-enum` — replaces NaN-boxed `JsValue` with an enum representation for platforms with incompatible pointer tagging.
- `trace` — enables VM instruction tracing (disables most fast paths).
- `gc-stress` — enables `BOA_GC_STRESS` support for GC/rooting tests.

#### WebAssembly (`wasm32-unknown-unknown`)

For `wasm32-unknown-unknown`, build without the `jit` feature, enable `js`, and configure `getrandom`:

```toml
[target.wasm32-unknown-unknown]
rustflags = '--cfg getrandom_backend="wasm_js"'
```

---

## Workspace Crates

| Crate | Description |
| :--- | :--- |
| **`boa_engine`** | ECMAScript VM, builtins, inline storage, and tiered Cranelift JIT |
| **`boa_jit`** | Cranelift JIT backend plumbing and native code emission support |
| **`boa_gc`** | Tracing garbage collector with alternating mark epochs and zero-RC paths |
| **`boa_string`** | Compact tagged ECMAScript string representation |
| **`boa_parser`** | ECMAScript lexer and parser |
| **`boa_ast`** | ECMAScript Abstract Syntax Tree |
| **`boa_interner`** | String interner |
| **`boa_runtime`** | WebAPI / host runtime features (`console`, `fetch`, `test262` helpers) |
| **`boa_cli`** | Command-line runner and interactive REPL (`boa`) |
| **`boa_icu_data` / `boa_icu_provider`** | ICU4X locale data and provider |
| **`boa_macros` / `boa_wintertc`** | Procedural macros and WinterTC runtime bindings |
| **`tag_ptr` / `small_btree`** | Low-level pointer tagging and compact B-tree utilities |

---

## Documentation & Debugging

- [Debugging guide](./docs/debugging.md)
- [Profiling guide](./docs/profiling.md)
- [Upstream Boa API docs](https://docs.rs/boa_engine/latest/boa_engine/)

---

## License

Dual-licensed under the [Unlicense](./LICENSE-UNLICENSE) or [MIT](./LICENSE-MIT) license, at your option — matching upstream [Boa](https://github.com/boa-dev/boa).

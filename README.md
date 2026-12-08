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

Measured on **Apple M4 (macOS arm64)** with `--release` at commit `6d5c23ad8` against **V8 `14.6.202.34-node.40`** (both full V8 and `node --jitless` Ignition).

### CPU Instructions Retired (Millions / iter — lower is faster)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `boa-jit / v8` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 1,576.2 | **28.0** | 1,383.5 | 48.8 | **0.57×** |
| `deltablue` | 148.2 | 15.8 | 55.6 | 3.7 | 4.27× |
| `earley-boyer` | 1,789.8 | 335.8 | 612.7 | 58.7 | 5.72× |
| `navier-stokes` | 1,392.2 | **23.6** | 1,246.1 | 41.5 | **0.57×** |
| `raytrace` | 404.5 | 36.0 | 218.2 | 20.0 | 1.80× |
| `regexp` | 224.9 | **79.6** | 336.4 | 110.3 | **0.72×** |
| `richards` | 86.3 | 6.0 | 30.7 | 1.9 | 3.16× |
| `splay` | 33.8 | 9.7 | 16.0 | 2.4 | 4.04× |
| **Geomean** | — | — | — | — | **1.84×** |

- **`boa-jit` vs `boa` interpreter:** **0.09×** instructions (~11× fewer instructions retired)
- **`boa-jit` vs `v8-jitless` (Ignition):** **0.15×** instructions (~6.7× fewer instructions retired)
- **`boa-jit` vs full `v8`:** **1.84×** geomean — already retiring fewer instructions than full V8 on `crypto`, `navier-stokes`, and `regexp`.

### Wall-Clock Score (Higher is faster)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `v8 / boa-jit` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 689 | 46,196 | 1,245 | 48,674 | 1.05× |
| `deltablue` | 213 | 1,997 | 253 | 19,888 | 9.96× |
| `earley-boyer` | 287 | 1,082 | 1,342 | 16,098 | 14.88× |
| `navier-stokes` | 339 | **9,211** | 439 | 8,105 | **0.88×** |
| `raytrace` | 374 | 5,078 | 1,064 | 14,785 | 2.91× |
| `regexp` | 1,097 | 2,242 | 659 | 2,862 | 1.28× |
| `richards` | 151 | 3,474 | 410 | 7,968 | 2.29× |
| `splay` | 582 | 2,152 | 1,962 | 10,324 | 4.80× |
| **Geomean** | — | **10.54× vs interp** | — | — | **2.94×** |

- **`boa-jit` vs `boa` interpreter:** **10.54×** faster wall-clock geomean
- **`boa-jit` vs `v8-jitless` (Ignition):** **5.6×** faster wall-clock geomean (`v8-jitless / boa-jit = 0.18×`)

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

Verified on commit `6d5c23ad8` across all 6 execution modes:

| Mode | Passed | Ignored | Failed | Panics / Segfaults |
| :--- | ---: | ---: | ---: | ---: |
| `nojit` (interpreter) | 51,998 | 761 | 366 | 0 |
| `jit` (default tier-up) | 51,998 | 761 | 366 | 0 |
| `jit1` (threshold = 1) | 51,998 | 761 | 366 | 0 |
| `nojit` + `GC_STRESS` | 51,998 | 761 | 366 | 0 |
| `jit` + `GC_STRESS` | 51,998 | 761 | 366 | 0 |
| `jit1` + `GC_STRESS` | 51,998 | 761 | 366 | 0 |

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

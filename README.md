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
- **ECMAScript conformance**
  - The [Test262 runner](#ecmascript-conformance-test262) supports the interpreter, both JIT thresholds and optional GC stress testing.

---

## Performance (V8 Benchmark Suite)

Measured on **Apple M4 (macOS arm64)** with `--release` at commit `492766112` against **V8 `14.6.202.34-node.40`** (both full V8 and `node --jitless` Ignition).

### CPU Instructions Retired (Millions / iter — lower is faster)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `boa-jit / v8` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 1,578.2 | **34.8** | 1,383.5 | 46.1 | **0.75×** |
| `deltablue` | 149.1 | 13.2 | 55.4 | 3.4 | 3.88× |
| `earley-boyer` | 1,790.2 | 262.4 | 611.1 | 57.9 | 4.53× |
| `navier-stokes` | 1,388.0 | **23.9** | 1,244.9 | 43.7 | **0.55×** |
| `raytrace` | 405.8 | 24.7 | 215.6 | 19.9 | 1.24× |
| `regexp` | 226.6 | **76.5** | 334.5 | 110.3 | **0.69×** |
| `richards` | 86.1 | 5.2 | 30.7 | 2.7 | 1.93× |
| `splay` | 31.3 | 7.4 | 15.2 | 1.5 | 4.93× |
| **Geomean** | — | — | — | — | **1.67×** |

- **`boa-jit` vs `boa` interpreter:** **0.08×** instructions (~12.5× fewer instructions retired)
- **`boa-jit` vs `v8-jitless` (Ignition):** **0.13×** instructions (~7.7× fewer instructions retired)
- **`boa-jit` vs full `v8`:** **1.67×** geomean — retiring fewer instructions than full V8 on `crypto`, `navier-stokes`, and `regexp`, and within `1.24×` on `raytrace`.

### Wall-Clock Score (Higher is faster, 2-round median)

| Benchmark | `boa` (interp) | `boa-jit` | `v8-jitless` | `v8` | `v8 / boa-jit` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `crypto` | 1,764 | **158,138** | 2,544 | 87,223 | **0.55×** |
| `deltablue` | 1,042 | 19,803 | 2,781 | 195,551 | 9.88× |
| `earley-boyer` | 2,984 | 23,842 | 12,280 | 146,103 | 6.13× |
| `navier-stokes` | 2,694 | **68,635** | 3,579 | 69,268 | **1.01×** |
| `raytrace` | 4,026 | 63,972 | 8,309 | 145,371 | 2.27× |
| `regexp` | 9,921 | **25,717** | 5,450 | 22,457 | **0.87×** |
| `richards` | 925 | 28,547 | 2,617 | 73,632 | 2.58× |
| `splay` | 4,378 | 12,412 | 13,719 | 82,380 | 6.64× |
| **Geomean** | — | **13.71× vs interp** | — | — | **2.41×** |

- **`boa-jit` vs `boa` interpreter:** **13.71×** faster wall-clock geomean
- **`boa-jit` vs `v8-jitless` (Ignition):** **7.1×** faster wall-clock geomean (`v8-jitless / boa-jit = 0.14×`), ahead of Ignition on **7 of 8** benchmarks
- **Matching or beating full V8 on wall-clock in 3 of 8 benchmarks:** `crypto` (`1.81×` faster), `regexp` (`1.15×` faster), and `navier-stokes` (`1.01×` parity).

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

On Linux x86-64 with Rust 1.100, the interpreter, default JIT and immediate JIT each passed **54,118 of 54,118** tests with zero ignored tests and zero panics.

The [suite configuration](test262_config.toml) combines [Test262 `2d7b22ad52`](https://github.com/tc39/test262/commit/2d7b22ad527737bf5017469aacffb5fa7ba19c60) with the [upstream Unicode 18 tests](https://github.com/tc39/test262/pull/5141) at `f4b28e1194`. The update refreshes case mappings, regular expressions and identifiers, and adds eight tests. The runner verifies the combined Git tree and records both revisions in its JSON output.

Running the base revision alone gives 54,109 passes out of 54,110. Its `string-upper-lower-mapping.js` still expects Unicode 17. See [running Test262](CONTRIBUTING.md) for commands to reproduce either run.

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

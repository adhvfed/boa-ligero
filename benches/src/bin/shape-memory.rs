//! Memory and instructions of property attribute changes, measured over many realms.
//!
//! Each realm runs the same short script, which keeps its result alive on the realm's global
//! object. Run it under `/usr/bin/time -l` to read the peak memory footprint and the
//! instructions retired, and compare a case with its plain counterpart:
//!
//! - `plain`: a 40-property object, built by assignment.
//! - `frozen`: the same object, then `Object.freeze`.
//! - `sealed`: the same object, then `Object.seal`.
//! - `added`: 10 objects with 400 properties each.
//! - `hidden`: the same objects, then one `Object.defineProperty(o, key, { enumerable: false })`
//!   for each property.
//! - `realms`: only the realms.
//!
//! After a full collection, it also prints the bytes that stay allocated: the collector's live
//! allocations and, on macOS, the bytes allocated with `malloc`. They leave out the garbage that
//! the peak includes.
//!
//! usage: `shape-memory <case> [realms] [interp|interp-metered|jit]`

#![allow(clippy::print_stdout, clippy::unwrap_used)]

use std::{
    env, process,
    time::{Duration, Instant},
};

use boa_engine::{Context, Source};

const BUILD_40: &str = "
var o = {};
for (var i = 0; i < 40; i++) o['p' + i] = i;
";

const BUILD_400: &str = "
var os = [];
for (var k = 0; k < 10; k++) {
  var o = {};
  for (var i = 0; i < 400; i++) o['p' + i] = i;
  os.push(o);
}
";

const HIDE_400: &str = "
for (var k = 0; k < os.length; k++) {
  for (var i = 0; i < 400; i++) Object.defineProperty(os[k], 'p' + i, { enumerable: false });
}
";

fn script(case: &str) -> Option<String> {
    Some(match case {
        "plain" => format!("{BUILD_40} globalThis.kept = o;"),
        "frozen" => format!("{BUILD_40} Object.freeze(o); globalThis.kept = o;"),
        "sealed" => format!("{BUILD_40} Object.seal(o); globalThis.kept = o;"),
        "added" => format!("{BUILD_400} globalThis.kept = os;"),
        "hidden" => format!("{BUILD_400} {HIDE_400} globalThis.kept = os;"),
        "realms" => String::new(),
        _ => return None,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(code) = args.get(1).and_then(|case| script(case)) else {
        eprintln!(
            "usage: shape-memory <plain|frozen|sealed|added|hidden|realms> [realms] \
             [interp|interp-metered|jit]"
        );
        process::exit(2);
    };
    let realms: usize = args.get(2).and_then(|n| n.parse().ok()).unwrap_or(64);
    let mode = args.get(3).map_or("interp", String::as_str);

    let builder = Context::builder();
    #[cfg(feature = "jit")]
    let builder = builder.jit(false);
    let context = &mut builder.build().unwrap();
    match mode {
        "interp" => {}
        "interp-metered" => {
            context.set_instruction_budget(usize::MAX);
            context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(86_400)));
        }
        #[cfg(feature = "jit")]
        "jit" => context.enable_jit(),
        _ => {
            eprintln!("unknown mode `{mode}`");
            process::exit(2);
        }
    }

    let mut kept = Vec::with_capacity(realms);
    for _ in 0..realms {
        let realm = context.create_realm().unwrap();
        let previous = context.enter_realm(realm.clone());
        context.eval(Source::from_bytes(&code)).unwrap();
        context.enter_realm(previous);
        kept.push(realm);
    }
    boa_gc::force_collect();
    println!(
        "realms={} mode={mode} kept_bytes={}",
        kept.len(),
        boa_gc::stats().bytes_allocated + bytes_in_use()
    );
}

/// The bytes that the process has allocated with `malloc` and not freed.
#[cfg(target_os = "macos")]
fn bytes_in_use() -> usize {
    #[repr(C)]
    #[derive(Default)]
    struct MallocStatistics {
        blocks_in_use: u32,
        size_in_use: usize,
        max_size_in_use: usize,
        size_allocated: usize,
    }
    unsafe extern "C" {
        fn malloc_zone_statistics(zone: *mut std::ffi::c_void, stats: *mut MallocStatistics);
    }
    let mut stats = MallocStatistics::default();
    // SAFETY: A null zone asks for the sum over all zones, and `stats` has the layout of
    // `malloc_statistics_t` and outlives the call.
    unsafe { malloc_zone_statistics(std::ptr::null_mut(), &raw mut stats) };
    stats.size_in_use
}

#[cfg(not(target_os = "macos"))]
fn bytes_in_use() -> usize {
    0
}

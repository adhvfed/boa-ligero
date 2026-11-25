//! Measures the heap held by a parsed script's AST and by its compiled code.
//!
//! Run with:
//! `cargo run --release -p boa_examples --bin ast_memory -- path/to/bundle.js`

use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    path::PathBuf,
    sync::atomic::{AtomicIsize, Ordering::Relaxed},
};

use boa_engine::{Context, Source, script::Script};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: forwards to the system allocator and only counts bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn mb(bytes: isize) -> f64 {
    bytes as f64 / 1_000_000.0
}

fn main() {
    let path = PathBuf::from(
        env::args_os()
            .nth(1)
            .expect("usage: ast_memory <bundle.js>"),
    );
    let source = fs::read(&path).expect("failed to read bundle");
    let mut context = Context::default();
    let before_parse = LIVE.load(Relaxed);
    let script = Script::parse(Source::from_bytes(&source), None, &mut context)
        .expect("failed to parse bundle");
    let after_parse = LIVE.load(Relaxed);
    let code = script
        .codeblock(&mut context)
        .expect("failed to compile bundle");
    let after_compile = LIVE.load(Relaxed);
    drop(script);
    let after_drop = LIVE.load(Relaxed);
    println!(
        "{} bytes of source: parse holds {:.1} MB, compile adds {:.1} MB, dropping the script frees {:.1} MB, code alone holds {:.1} MB",
        source.len(),
        mb(after_parse - before_parse),
        mb(after_compile - after_parse),
        mb(after_compile - after_drop),
        mb(after_drop - before_parse),
    );
    drop(code);
}

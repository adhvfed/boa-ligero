#![allow(unused_crate_dependencies, missing_docs)]
use boa_engine::{
    Context, JsObject, JsValue, Source, js_string, optimizer::OptimizerOptions, script::Script,
};
use criterion::{Criterion, criterion_group, criterion_main};
use std::{path::Path, time::Duration};

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
#[global_allocator]
static ALLOC: jemallocator::Jemalloc = jemallocator::Jemalloc;

#[cfg(target_os = "macos")]
#[global_allocator]
static ALLOC: mimalloc_safe::MiMalloc = mimalloc_safe::MiMalloc;

fn bench_scripts(c: &mut Criterion) {
    let scripts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts");

    let scripts: Vec<_> = walkdir::WalkDir::new(&scripts_dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let path = e.path();
            path.extension().is_some_and(|ext| ext == "js")
                && path
                    .file_name()
                    .is_some_and(|base| !base.display().to_string().starts_with("_"))
        })
        .collect();

    for entry in scripts {
        let path = entry.path();
        let code = std::fs::read_to_string(path).unwrap();

        // Create a nice benchmark name from the relative path
        let rel_path = path.strip_prefix(&scripts_dir).unwrap().with_extension("");
        let name = rel_path.display().to_string();

        let mut group = c.benchmark_group(&name);
        // Use reduced sample size for slow benchmarks (e.g., v8-benches)
        if rel_path.starts_with("v8-benches") {
            group.sample_size(10);
            group.measurement_time(Duration::from_secs(5));
        }

        // Each script runs on the interpreter alone and, when the `jit`
        // feature is built, again with the Cranelift tier, each in its own
        // context so compiled code from one run cannot reach the other.
        let (context, function) = &mut prepare(&code, path, false);
        group.bench_function("Execution", |b| {
            b.iter(|| function.call(&JsValue::undefined(), &[], context));
        });

        #[cfg(feature = "jit")]
        {
            let (context, function) = &mut prepare(&code, path, true);
            group.bench_function("Execution (JIT)", |b| {
                b.iter(|| function.call(&JsValue::undefined(), &[], context));
            });
        }
        group.finish();
    }
}

/// Builds a context, runs the script's top level once, and returns its
/// `main` function. Parsing, compiling and the top level stay outside the
/// timed loop.
fn prepare(code: &str, path: &Path, jit: bool) -> (Context, JsObject) {
    let builder = Context::builder();
    #[cfg(feature = "jit")]
    let builder = builder.jit(jit);
    #[cfg(not(feature = "jit"))]
    let _ = jit;
    let mut context = builder.build().expect("Building the context failed");
    let context_ref = &mut context;

    // Disable optimizations
    context_ref.set_optimizer_options(OptimizerOptions::empty());

    // Register runtime for console.log support
    boa_runtime::register(
        boa_runtime::extensions::ConsoleExtension(boa_runtime::NullLogger),
        None,
        context_ref,
    )
    .expect("Runtime registration failed");

    let script = Script::parse(Source::from_bytes(code), None, context_ref).unwrap();
    script.codeblock(context_ref).unwrap();
    script.evaluate(context_ref).unwrap();

    let function = context_ref
        .global_object()
        .get(js_string!("main"), context_ref)
        .unwrap_or_else(|_| panic!("No main function defined in script: {}", path.display()))
        .as_callable()
        .unwrap_or_else(|| panic!("'main' is not a function in script: {}", path.display()))
        .clone();
    (context, function)
}

criterion_group!(benches, bench_scripts);
criterion_main!(benches);

//! Embedder startup, fresh-realm job, and parser throughput benchmark.
//!
//! Measures the phases that dominate real browser page loads (Ligero) and
//! short-lived PDF/document jobs (Charta):
//!
//! - `context`: cold `Context::builder().build()` latency (p50/p95) and kept memory.
//! - `realm`: fresh `Context::create_realm()` latency (p50/p95) and per-realm memory.
//! - `parse`: cold `Script::parse` + `Script::codeblock` throughput across the
//!   ~494 KiB V8 benchmark corpus (`benches/scripts/v8-benches/*.js`).
//! - `invoice`: short fresh-realm invoice & analytics job exercising `Array.from`,
//!   `String.prototype.padStart`, string concatenation, `Array.prototype.join`,
//!   `Intl.NumberFormat('nb-NO', { style: 'currency', currency: 'NOK' })`, row
//!   calculations, and microtask draining — reporting `context_create`,
//!   `parse_compile`, `first_exec`, `drain_jobs`, and `cleanup` separately.
//!
//! usage: `embedder-bench [all|context|realm|parse|invoice] [iterations]`

#![allow(clippy::print_stdout, clippy::unwrap_used)]

use std::{
    env, fs,
    path::Path,
    time::{Duration, Instant},
};

use boa_engine::{CompiledScript, Context, Script, Source};

const INVOICE_SCRIPT: &str = r#"
(function () {
    const fmt = new Intl.NumberFormat('nb-NO', {
        style: 'currency',
        currency: 'NOK',
        minimumFractionDigits: 2,
    });
    const rows = Array.from({ length: 40 }, (_, i) => {
        const qty = (i % 7) + 1;
        const unit = 125.5 + i * 37.25;
        const total = qty * unit;
        const sku = 'INV-' + String(i + 1).padStart(4, '0');
        return '<tr><td>' + sku + '</td><td>Item ' + (i + 1) +
            '</td><td>' + qty + '</td><td>' + fmt.format(total) + '</td></tr>';
    });
    const grand = rows.length > 0 ? fmt.format(14500.25) : '';
    let settled = '';
    Promise.resolve('<table>' + rows.join('') + '</table>' + grand).then((html) => {
        settled = html.length + ':' + grand;
    });
    globalThis.__invoiceLen = rows.join('').length;
    globalThis.__invoiceFormatted = grand;
    return globalThis.__invoiceLen;
})();
"#;

fn percentile(sorted: &[Duration], pct: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn format_stats(label: &str, samples: &mut [Duration]) {
    samples.sort_unstable();
    let p50 = percentile(samples, 0.50).as_secs_f64() * 1000.0;
    let p95 = percentile(samples, 0.95).as_secs_f64() * 1000.0;
    let mean =
        samples.iter().map(Duration::as_secs_f64).sum::<f64>() / samples.len() as f64 * 1000.0;
    println!("{label:<18} p50={p50:7.3}ms  p95={p95:7.3}ms  mean={mean:7.3}ms");
}

fn bench_context(iters: usize) {
    println!("=== context ({iters} fresh Context::default()) ===");
    let mut create_times = Vec::with_capacity(iters);
    let mut drop_times = Vec::with_capacity(iters);

    for _ in 0..iters {
        let t0 = Instant::now();
        let ctx = Context::default();
        create_times.push(t0.elapsed());
        let t1 = Instant::now();
        drop(ctx);
        drop_times.push(t1.elapsed());
    }
    boa_gc::force_collect();
    let after_drop_gc = boa_gc::stats().bytes_allocated;
    let after_drop_malloc = bytes_in_use();

    // Measure live footprint of one freshly built Context.
    let live = Context::default();
    boa_gc::force_collect();
    let one_ctx_gc = boa_gc::stats()
        .bytes_allocated
        .saturating_sub(after_drop_gc);
    let one_ctx_malloc = bytes_in_use().saturating_sub(after_drop_malloc);
    drop(live);
    boa_gc::force_collect();

    format_stats("context_create", &mut create_times);
    format_stats("context_drop", &mut drop_times);
    println!(
        "context_live_mem   gc={:.1} KiB  malloc={:.1} KiB  post_repeat_gc={:.1} KiB  post_repeat_malloc={:.1} KiB",
        one_ctx_gc as f64 / 1024.0,
        one_ctx_malloc as f64 / 1024.0,
        after_drop_gc as f64 / 1024.0,
        after_drop_malloc as f64 / 1024.0,
    );
}

fn bench_realm(iters: usize) {
    println!("=== realm ({iters} fresh Context::create_realm()) ===");
    let mut ctx = Context::default();
    boa_gc::force_collect();
    let base_gc = boa_gc::stats().bytes_allocated;
    let base_malloc = bytes_in_use();

    let mut create_times = Vec::with_capacity(iters);
    let mut kept = Vec::with_capacity(16);
    for i in 0..iters {
        let t0 = Instant::now();
        let realm = ctx.create_realm().unwrap();
        create_times.push(t0.elapsed());
        if i < 16 {
            kept.push(realm);
        }
    }
    boa_gc::force_collect();
    let delta_gc = boa_gc::stats().bytes_allocated.saturating_sub(base_gc);
    let delta_malloc = bytes_in_use().saturating_sub(base_malloc);
    let kept_count = kept.len().max(1);
    drop(kept);
    boa_gc::force_collect();

    format_stats("realm_create", &mut create_times);
    println!(
        "realm_per_live     gc={:.1} KiB  malloc={:.1} KiB  (averaged over {kept_count} realms)",
        delta_gc as f64 / kept_count as f64 / 1024.0,
        delta_malloc as f64 / kept_count as f64 / 1024.0,
    );
}

fn bench_parse(iters: usize) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/v8-benches");
    let mut files: Vec<(String, Vec<u8>)> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "js"))
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let bytes = fs::read(e.path()).unwrap();
            (name, bytes)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let total_bytes: usize = files.iter().map(|(_, b)| b.len()).sum();

    println!(
        "=== parse ({iters} rounds x {} files, {:.1} KiB total) ===",
        files.len(),
        total_bytes as f64 / 1024.0
    );

    let mut ctx = Context::default();
    let mut parse_times = Vec::with_capacity(iters);
    let mut compile_times = Vec::with_capacity(iters);
    let mut total_times = Vec::with_capacity(iters);

    for _ in 0..iters {
        let mut p_sum = Duration::ZERO;
        let mut c_sum = Duration::ZERO;
        for (_, bytes) in &files {
            let t0 = Instant::now();
            let script =
                Script::parse(Source::from_bytes(bytes.as_slice()), None, &mut ctx).unwrap();
            p_sum += t0.elapsed();
            let t1 = Instant::now();
            let _cb = script.codeblock(&mut ctx).unwrap();
            c_sum += t1.elapsed();
        }
        parse_times.push(p_sum);
        compile_times.push(c_sum);
        total_times.push(p_sum + c_sum);
    }

    format_stats("parse_only", &mut parse_times);
    format_stats("compile_only", &mut compile_times);
    format_stats("parse+compile", &mut total_times);
    let p50_secs = percentile(&total_times, 0.50).as_secs_f64();
    let parse_p50_secs = percentile(&parse_times, 0.50).as_secs_f64();
    println!(
        "throughput         parse={:.1} MiB/s  parse+compile={:.1} MiB/s",
        (total_bytes as f64 / (1024.0 * 1024.0)) / parse_p50_secs,
        (total_bytes as f64 / (1024.0 * 1024.0)) / p50_secs,
    );
}

fn bench_invoice(iters: usize) {
    println!("=== invoice ({iters} fresh-realm jobs) ===");
    let mut create_times = Vec::with_capacity(iters);
    let mut parse_times = Vec::with_capacity(iters);
    let mut exec_times = Vec::with_capacity(iters);
    let mut drain_times = Vec::with_capacity(iters);
    let mut cleanup_times = Vec::with_capacity(iters);

    for _ in 0..iters {
        let t0 = Instant::now();
        let mut ctx = Context::default();
        create_times.push(t0.elapsed());

        let t1 = Instant::now();
        let script = Script::parse(Source::from_bytes(INVOICE_SCRIPT), None, &mut ctx).unwrap();
        let _ = script.codeblock(&mut ctx).unwrap();
        parse_times.push(t1.elapsed());

        let t2 = Instant::now();
        let len = script.evaluate(&mut ctx).unwrap();
        assert!(len.as_number().unwrap() > 1000.0);
        exec_times.push(t2.elapsed());

        let t3 = Instant::now();
        ctx.run_jobs().unwrap();
        drain_times.push(t3.elapsed());

        let t4 = Instant::now();
        drop(script);
        drop(ctx);
        cleanup_times.push(t4.elapsed());
    }
    boa_gc::force_collect();
    let post_gc = boa_gc::stats().bytes_allocated;
    let post_malloc = bytes_in_use();

    format_stats("context_create", &mut create_times);
    format_stats("parse_compile", &mut parse_times);
    format_stats("first_exec", &mut exec_times);
    format_stats("drain_jobs", &mut drain_times);
    format_stats("cleanup", &mut cleanup_times);
    println!(
        "post_repeat_mem    gc={:.1} KiB  malloc={:.1} KiB",
        post_gc as f64 / 1024.0,
        post_malloc as f64 / 1024.0,
    );
}

fn bench_invoice_compiled(iters: usize) {
    // Measure the same fresh-realm job using a pre-compiled `CompiledScript`
    // shared across all fresh `Context`s.
    println!("=== invoice_compiled ({iters} fresh-realm jobs with shared CompiledScript) ===");
    let compiled = CompiledScript::parse(Source::from_bytes(INVOICE_SCRIPT)).unwrap();
    let mut c_create = Vec::with_capacity(iters);
    let mut c_inst = Vec::with_capacity(iters);
    let mut c_exec = Vec::with_capacity(iters);
    let mut c_drain = Vec::with_capacity(iters);
    let mut c_clean = Vec::with_capacity(iters);

    for _ in 0..iters {
        let t0 = Instant::now();
        let mut ctx = Context::default();
        c_create.push(t0.elapsed());

        let t1 = Instant::now();
        let script = compiled.instantiate(&ctx);
        c_inst.push(t1.elapsed());

        let t2 = Instant::now();
        let len = script.evaluate(&mut ctx).unwrap();
        assert!(len.as_number().unwrap() > 1000.0);
        c_exec.push(t2.elapsed());

        let t3 = Instant::now();
        ctx.run_jobs().unwrap();
        c_drain.push(t3.elapsed());

        let t4 = Instant::now();
        drop(script);
        drop(ctx);
        c_clean.push(t4.elapsed());
    }
    boa_gc::force_collect();
    let c_post_gc = boa_gc::stats().bytes_allocated;
    let c_post_malloc = bytes_in_use();

    format_stats("context_create", &mut c_create);
    format_stats("instantiate", &mut c_inst);
    format_stats("first_exec", &mut c_exec);
    format_stats("drain_jobs", &mut c_drain);
    format_stats("cleanup", &mut c_clean);
    println!(
        "post_repeat_mem    gc={:.1} KiB  malloc={:.1} KiB",
        c_post_gc as f64 / 1024.0,
        c_post_malloc as f64 / 1024.0,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map_or("all", String::as_str);
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);

    match mode {
        "all" => {
            bench_context(iters);
            bench_realm(iters);
            bench_parse(iters);
            bench_invoice(iters);
            bench_invoice_compiled(iters);
        }
        "context" => bench_context(iters),
        "realm" => bench_realm(iters),
        "parse" => bench_parse(iters),
        "invoice" => bench_invoice(iters),
        "invoice-compiled" => bench_invoice_compiled(iters),
        _ => {
            eprintln!(
                "usage: embedder-bench [all|context|realm|parse|invoice|invoice-compiled] [iterations]"
            );
            std::process::exit(2);
        }
    }
}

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
    unsafe { malloc_zone_statistics(std::ptr::null_mut(), &mut stats) };
    stats.size_in_use
}

#[cfg(not(target_os = "macos"))]
const fn bytes_in_use() -> usize {
    0
}

#!/usr/bin/env node
// Instructions that a loop of 400,000 small allocations costs in Boa, while a
// number of other objects stay alive and each hold one weak entry. The rows
// differ only in what holds the live objects: a `WeakMap`, a `WeakSet`,
// `WeakRef`s, a `FinalizationRegistry`, or a plain array. With a collector
// whose cost does not grow with live weak entries, every row costs about the
// same as the row with no live objects.
//
//   cargo build --profile release-fast -p boa_benches --bin bench-compare-runner
//   node tools/bench-compare/weak-entries.mjs [--live 0,20000,80000] [--modes interp,interp-metered,jit] [--json PATH]
//
// BOA_RUNNER selects another runner. macOS only: it reads `/usr/bin/time -l`.
// The setup runs once at the top of the program. Two run counts of `main`
// cancel out the setup, startup and compiling.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const boa = process.env.BOA_RUNNER ?? join(root, "target/release/bench-compare-runner");
let live = [0, 20000, 80000];
let modes = ["interp", "interp-metered", "jit"];
let json = null;
for (let i = 2; i < process.argv.length; i++) {
  const arg = process.argv[i];
  if (arg === "--live") live = process.argv[++i].split(",").map(Number);
  else if (arg === "--modes") modes = process.argv[++i].split(",");
  else if (arg === "--json") json = process.argv[++i];
  else throw new Error(`unknown argument ${arg}`);
}

// Each holder keeps `n` live objects. Every object is a key or target of one weak entry, apart
// from the array row, which only keeps them alive.
const holders = {
  "array": "var keep = []; for (var k = 0; k < N; k++) keep.push({k: k});",
  "WeakMap": "var keep = [], wm = new WeakMap(); for (var k = 0; k < N; k++) { var o = {k: k}; keep.push(o); wm.set(o, k); }",
  "WeakSet": "var keep = [], ws = new WeakSet(); for (var k = 0; k < N; k++) { var o = {k: k}; keep.push(o); ws.add(o); }",
  "WeakRef": "var keep = [], refs = []; for (var k = 0; k < N; k++) { var o = {k: k}; keep.push(o); refs.push(new WeakRef(o)); }",
  "FinalizationRegistry": "var keep = [], fr = new FinalizationRegistry(function () {}); for (var k = 0; k < N; k++) { var o = {k: k}; keep.push(o); fr.register(o, k); }",
};

// One call of `main` allocates `PER_CALL` small objects that die at once. Four calls make the loop.
const PER_CALL = 100000, CALLS_PER_LOOP = 4, RUNS = 2;
function program(setup, n) {
  return `${setup.replaceAll("N", String(n))}\n` +
    `var main = function () { var s = 0; for (var i = 0; i < ${PER_CALL}; i++) { var p = {x: i, y: s}; s = (s + p.x) | 0; } return s; };\n`;
}
function count(args) {
  const r = spawnSync("/usr/bin/time", ["-l", ...args], { encoding: "utf8", timeout: 600000 });
  const m = r.stderr.match(/(\d+)\s+instructions retired/);
  if (!m || r.status !== 0) throw new Error(`${args.join(" ")} failed: ${r.error ?? r.stderr.slice(0, 400)}`);
  return Number(m[1]);
}
const dir = mkdtempSync(join(tmpdir(), "boa-weak-entries-"));
const results = {};
const show = x => (x / 1e6).toFixed(1).padStart(12);
try {
  for (const mode of modes) {
    console.log(`\n${mode}: millions of instructions for ${CALLS_PER_LOOP * PER_CALL} allocations`);
    console.log("holder".padEnd(22) + live.map(n => `${n} live`.padStart(12)).join(""));
    for (const [name, setup] of Object.entries(holders)) {
      const row = (results[`${mode} ${name}`] = {});
      for (const n of live) {
        const file = `${dir}/weak.js`;
        writeFileSync(file, program(setup, n));
        // Runs of `main` beyond the first `RUNS` calls cost `CALLS_PER_LOOP * RUNS` calls.
        const [a, b] = [RUNS, RUNS + CALLS_PER_LOOP * RUNS].map(runs =>
          Math.min(...[0, 1].map(() => count([boa, file, String(runs), "0", mode]))));
        row[n] = (b - a) / RUNS;
      }
      console.log(name.padEnd(22) + live.map(n => show(row[n])).join(""));
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
if (json) writeFileSync(json, JSON.stringify(results, null, 1) + "\n");

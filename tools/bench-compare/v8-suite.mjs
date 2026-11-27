#!/usr/bin/env node
// Scores the V8 benchmark suite (benches/scripts/v8-benches) on Boa's
// interpreter, Boa's JIT, V8 without its JIT (`node --jitless`) and full V8.
//
// Each benchmark's harness reports a score: higher is faster, and a score is
// comparable across engines. Every engine runs the suite once to warm up and
// once for the score, in a fresh process per benchmark. Rounds run every
// engine on one benchmark before the next, so background load hits all
// engines alike. The table shows the median of the rounds.
//
// usage: node tools/bench-compare/v8-suite.mjs [names...] [--rounds N] [--json PATH]

import { spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, writeFileSync, accessSync, constants } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "../..");
const SUITE = join(REPO, "benches/scripts/v8-benches");
const RUNNER = process.env.BOA_RUNNER ?? join(REPO, "target/release/bench-compare-runner");

const options = { rounds: 3, json: null, names: [] };
for (let index = 2; index < process.argv.length; index++) {
  const argument = process.argv[index];
  if (argument === "--rounds") options.rounds = Number(process.argv[++index]);
  else if (argument === "--json") options.json = process.argv[++index];
  else if (argument === "--help" || argument === "-h") {
    console.log("usage: node tools/bench-compare/v8-suite.mjs [names...] [--rounds N] [--json PATH]");
    console.log("BOA_RUNNER overrides the Boa runner (default target/release/bench-compare-runner).");
    process.exit(0);
  } else if (argument.startsWith("--")) throw new Error(`unknown option: ${argument}`);
  else options.names.push(argument.replace(/\.js$/, ""));
}
if (!Number.isInteger(options.rounds) || options.rounds < 1) throw new Error("--rounds needs a positive integer");
try {
  accessSync(RUNNER, constants.X_OK);
} catch {
  throw new Error(`missing Boa runner ${RUNNER}; run \`cargo build --release -p boa_benches --bin bench-compare-runner\``);
}

const work = mkdtempSync(join(tmpdir(), "boa-v8-suite-"));
const benchmarks = readdirSync(SUITE)
  .filter((file) => file.endsWith(".js"))
  .map((file) => basename(file, ".js"))
  .filter((name) => options.names.length === 0 || options.names.includes(name))
  .sort();
if (benchmarks.length === 0) throw new Error("no benchmark matches the names given");

// The Boa runner calls `main()` and prints its integer result as `acc`, so the
// Boa copy returns the score. The node copy prints it through the harness.
function prepare(name) {
  const source = readFileSync(join(SUITE, `${name}.js`), "utf8");
  const boa = join(work, `${name}.boa.js`);
  const node = join(work, `${name}.node.js`);
  writeFileSync(
    boa,
    `var print = function () {};\n${source}\n` +
      "var __score = 0;\nfunction AddScore(score) { __score = score; }\n" +
      "function main() { Run(); return harnessErrorCount ? -1 : Math.round(__score); }\n",
  );
  writeFileSync(node, `var print = console.log;\n${source}\nmain();\nmain();\n`);
  return { boa, node };
}

function run(command, args) {
  const result = spawnSync(command, args, { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  if (result.status !== 0) throw new Error(`${command} ${args.join(" ")} failed:\n${result.stderr}`);
  return result.stdout;
}

const engines = {
  "boa": (files) => ({ score: boaScore(run(RUNNER, [files.boa, "1", "1", "interp"])) }),
  "boa-jit": (files) => {
    const out = run(RUNNER, [files.boa, "1", "1", "jit"]);
    const stat = (key) => Number(out.match(new RegExp(`(?:^| )${key}=(\\d+)`))?.[1] ?? NaN);
    return {
      score: boaScore(out),
      native_compilations: stat("native_compilations"),
      native_entries: stat("native_entries"),
      deopts: stat("deopts"),
      admission_denials: stat("admission_denials"),
    };
  },
  "v8-jitless": (files) => ({ score: nodeScore(run(process.execPath, ["--jitless", files.node])) }),
  "v8": (files) => ({ score: nodeScore(run(process.execPath, [files.node])) }),
};

function boaScore(out) {
  const score = Number(out.match(/(?:^| )acc=(-?\d+)/)?.[1]);
  if (!(score > 0)) throw new Error(`Boa reported no score or a harness error:\n${out}`);
  return score;
}

function nodeScore(out) {
  const scores = [...out.matchAll(/^SCORE (\S+)$/gm)].map((match) => Number(match[1]));
  if (scores.length === 0 || out.includes("ERROR")) throw new Error(`V8 reported no score:\n${out}`);
  return scores.at(-1);
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const geomean = (values) => Math.exp(values.reduce((sum, value) => sum + Math.log(value), 0) / values.length);

const samples = Object.fromEntries(benchmarks.map((name) => [name, Object.fromEntries(Object.keys(engines).map((engine) => [engine, []]))]));
for (let round = 1; round <= options.rounds; round++) {
  for (const name of benchmarks) {
    const files = prepare(name);
    for (const [engine, measure] of Object.entries(engines)) samples[name][engine].push(measure(files));
    process.stderr.write(`round ${round}/${options.rounds} ${name} done\n`);
  }
}

const rows = benchmarks.map((name) => {
  const score = (engine) => median(samples[name][engine].map((sample) => sample.score));
  const last = samples[name]["boa-jit"].at(-1);
  return {
    name,
    boa: score("boa"),
    boa_jit: score("boa-jit"),
    v8_jitless: score("v8-jitless"),
    v8: score("v8"),
    jit_native_entries: last.native_entries,
    jit_deopts: last.deopts,
    jit_admission_denials: last.admission_denials,
  };
});
const summary = {
  // Each ratio is "how many times faster the second engine is"; 1.0 is parity.
  jitless_over_boa: geomean(rows.map((row) => row.v8_jitless / row.boa)),
  jitless_over_boa_jit: geomean(rows.map((row) => row.v8_jitless / row.boa_jit)),
  v8_over_boa_jit: geomean(rows.map((row) => row.v8 / row.boa_jit)),
  boa_jit_over_boa: geomean(rows.map((row) => row.boa_jit / row.boa)),
};

const pad = (value, width) => String(value).padStart(width);
const times = (value) => `${value.toFixed(2)}x`;
console.log(
  ["benchmark".padEnd(14), pad("boa", 8), pad("boa-jit", 8), pad("v8-jitless", 11), pad("v8", 9),
    pad("jitless/jit", 12), pad("v8/jit", 9), pad("native entries", 15)].join(" "),
);
for (const row of rows) {
  console.log(
    [row.name.padEnd(14), pad(row.boa, 8), pad(row.boa_jit, 8), pad(row.v8_jitless, 11), pad(row.v8, 9),
      pad(times(row.v8_jitless / row.boa_jit), 12), pad(times(row.v8 / row.boa_jit), 9),
      pad(row.jit_native_entries, 15)].join(" "),
  );
}
console.log(`\nScores: higher is faster. Ratios: how many times faster V8 is than Boa's JIT.`);
console.log(`geomean  v8-jitless / boa      ${times(summary.jitless_over_boa)}`);
console.log(`geomean  v8-jitless / boa-jit  ${times(summary.jitless_over_boa_jit)}`);
console.log(`geomean  v8 / boa-jit          ${times(summary.v8_over_boa_jit)}`);
console.log(`geomean  boa-jit / boa         ${times(summary.boa_jit_over_boa)}`);

if (options.json) writeFileSync(options.json, JSON.stringify({ rounds: options.rounds, rows, summary, samples }, null, 2));

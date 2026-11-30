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

const USAGE = `usage: node tools/bench-compare/v8-suite.mjs [names...] [--rounds N] [--json PATH]
       node tools/bench-compare/v8-suite.mjs [names...] --instructions [--boa-only] [--json PATH]

--instructions  count CPU instructions retired per benchmark iteration instead of
                timing (macOS /usr/bin/time -l). Machine load barely changes the
                count, so use it to compare two builds on a busy machine.
--boa-only      with --instructions, skip the two V8 engines.
--no-metered    with --instructions, skip the boa-metered column: the interpreter
                with an instruction budget and an execution deadline set, as an
                embedder that bounds untrusted scripts runs it.
BOA_RUNNER overrides the Boa runner (default target/release/bench-compare-runner).`;

const options = { rounds: 3, json: null, names: [], instructions: false, boaOnly: false, metered: true };
for (let index = 2; index < process.argv.length; index++) {
  const argument = process.argv[index];
  if (argument === "--rounds") options.rounds = Number(process.argv[++index]);
  else if (argument === "--json") options.json = process.argv[++index];
  else if (argument === "--instructions") options.instructions = true;
  else if (argument === "--boa-only") options.boaOnly = true;
  else if (argument === "--no-metered") options.metered = false;
  else if (argument === "--help" || argument === "-h") {
    console.log(USAGE);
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

const geomean = (values) => Math.exp(values.reduce((sum, value) => sum + Math.log(value), 0) / values.length);

if (options.instructions) {
  countInstructions();
  process.exit(0);
}

// Each benchmark's run() is called a fixed number of times, without the
// harness's timing loop, at two counts. The difference between the two counts
// is the cost of the extra iterations alone: parsing, setup and the first
// iterations, where the JIT compiles, fall out.
function countInstructions() {
  const [few, many] = [10, 40];
  const fixed = (name, iterations, node) => {
    const source = readFileSync(join(SUITE, `${name}.js`), "utf8");
    const path = join(work, `${name}.${iterations}${node ? ".node" : ""}.js`);
    writeFileSync(
      path,
      `var print = function () {};\n${source}\n` +
        "function main() {\n  var suites = BenchmarkSuite.suites;\n" +
        "  for (var s = 0; s < suites.length; s++) {\n    var benchmarks = suites[s].benchmarks;\n" +
        "    for (var b = 0; b < benchmarks.length; b++) {\n      benchmarks[b].Setup();\n" +
        `      for (var i = 0; i < ${iterations}; i++) benchmarks[b].run();\n` +
        "      benchmarks[b].TearDown();\n    }\n  }\n  return 1;\n}\n" +
        (node ? "main();\n" : ""),
    );
    return path;
  };
  const retired = (command, args) => {
    const result = spawnSync("/usr/bin/time", ["-l", command, ...args], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
    const count = Number(result.stderr.match(/(\d+)\s+instructions retired/)?.[1]);
    if (result.status !== 0 || !(count > 0)) throw new Error(`${command} ${args.join(" ")} failed:\n${result.stderr}`);
    return count;
  };
  // The runner's JIT mode calls main() twice, once in a context that compiles
  // on the first call and once with the normal thresholds.
  const counters = {
    "boa": (file) => retired(RUNNER, [file, "1", "0", "interp"]),
    ...(options.metered ? { "boa-metered": (file) => retired(RUNNER, [file, "1", "0", "interp-metered"]) } : {}),
    "boa-jit": (file) => retired(RUNNER, [file, "1", "0", "jit"]) / 2,
  };
  if (!options.boaOnly) {
    counters["v8-jitless"] = (_, nodeFile) => retired(process.execPath, ["--jitless", nodeFile]);
    counters["v8"] = (_, nodeFile) => retired(process.execPath, [nodeFile]);
  }
  const rows = [];
  for (const name of benchmarks) {
    const row = { name };
    const files = [few, many].map((iterations) => [fixed(name, iterations, false), fixed(name, iterations, true)]);
    for (const [engine, count] of Object.entries(counters)) {
      const [low, high] = files.map(([boa, node]) => count(boa, node));
      row[engine] = (high - low) / (many - few) / 1e6;
    }
    rows.push(row);
    process.stderr.write(`${name} done\n`);
  }
  const engines = Object.keys(counters);
  console.log(["benchmark".padEnd(14), ...engines.map((engine) => engine.padStart(11))].join(" "));
  for (const row of rows) console.log([row.name.padEnd(14), ...engines.map((engine) => row[engine].toFixed(1).padStart(11))].join(" "));
  console.log("\nMillions of instructions per iteration: lower is faster.");
  console.log(`geomean  boa-jit / boa         ${geomean(rows.map((row) => row["boa-jit"] / row.boa)).toFixed(2)}x`);
  if (options.metered) console.log(`geomean  boa-metered / boa     ${geomean(rows.map((row) => row["boa-metered"] / row.boa)).toFixed(2)}x`);
  if (!options.boaOnly) {
    console.log(`geomean  boa / v8-jitless      ${geomean(rows.map((row) => row.boa / row["v8-jitless"])).toFixed(2)}x`);
    console.log(`geomean  boa-jit / v8-jitless  ${geomean(rows.map((row) => row["boa-jit"] / row["v8-jitless"])).toFixed(2)}x`);
    console.log(`geomean  boa-jit / v8          ${geomean(rows.map((row) => row["boa-jit"] / row.v8)).toFixed(2)}x`);
  }
  if (options.json) writeFileSync(options.json, JSON.stringify({ unit: "million instructions per iteration", rows }, null, 2));
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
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

#!/usr/bin/env node
// Instructions retired per operation (call, `new`, closure, array push, ...),
// for Boa's interpreter, its metered interpreter (Ligero's mode), its JIT, V8
// without its JIT, and full V8. Each cost excludes the loop around it.
//
//   cargo build --release -p boa_benches --bin bench-compare-runner
//   node tools/bench-compare/unit-costs.mjs [names...] [--boa-only] [--host-loop] [--json PATH]
//
// BOA_RUNNER selects another runner. macOS only: it reads `/usr/bin/time -l`.
// Use it to find what is slow and to check a change to one operation.
// `v8-suite.mjs` decides whether whole programs got faster.
//
// Where the loop runs matters for Boa's JIT. Its optimizing tier only compiles
// a function that JavaScript calls, so a loop in a function that the host
// calls (the runner's `main`) never gets it. By default the loop is in a
// function that `main` calls four times, which is how real code runs.
// `--host-loop` puts the loop in `main` itself instead.
//
// Every row subtracts the loop around the operation. A loop with an empty
// body, or one that only adds `i`, collapses to a few instructions in some
// tiers, so the operation would pay for the loop that it prevents from
// collapsing. The baseline loop here updates a second variable with a shift and an
// exclusive or, which no tier folds into a closed form or removes, because the result
// is returned. Each operation runs in that same loop. With `--host-loop` the baseline is the
// old empty loop (`s = (s + i) | 0`) and the operations do not carry the
// second variable, as before.

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const boa = process.env.BOA_RUNNER ?? join(root, "target/release/bench-compare-runner");
const only = [];
let json = null;
let boaOnly = false;
let hostLoop = false;
for (let i = 2; i < process.argv.length; i++) {
  const arg = process.argv[i];
  if (arg === "--json") json = process.argv[++i];
  else if (arg === "--boa-only") boaOnly = true;
  else if (arg === "--host-loop") hostLoop = true;
  else only.push(arg);
}
const dir = mkdtempSync(join(tmpdir(), "boa-units-"));

// Each operation is [setup, body, tail]. The setup runs once. The body runs in each iteration, and must use `i` and `s`.
// The tail is optional. It follows the function with the loop, so that the setup can open a class whose static method
// returns that function, and the loop can use the class's private names.
const ops = {
  "property read": ["var o = {w: 1, x: 2, y: 3};", "s = (s + o.x + i) | 0;"],
  "property read, 4 shapes": ["var os = [{x: 1}, {a: 1, x: 2}, {b: 1, c: 1, x: 3}, {d: 1, e: 1, f: 1, x: 4}];", "s = (s + os[i & 3].x + i) | 0;"],
  "property write": ["var o = {w: 1, x: 2, y: 3};", "o.x = i; s = (s + i) | 0;"],
  "property add": ["", "var p = {}; p.x = i; p.y = s; s = (s + p.x + p.y) | 0;"],
  "property write, 4 shapes": ["var os = [{x: 1}, {a: 1, x: 2}, {b: 1, c: 1, x: 3}, {d: 1, e: 1, f: 1, x: 4}];", "os[i & 3].x = i; s = (s + i) | 0;"],
  "inherited read": ["function P() { this.a = 1; } P.prototype.x = 2; var o = new P();", "s = (s + o.x + i) | 0;"],
  "function call": ["function f(a, b) { var t = a + b; if (t < 0) t = t + 1; return t | 0; }", "s = f(s, i);"],
  "method call": ["function P(k) { this.k = k; } P.prototype.m = function (a) { var t = this.k + a; if (t < 0) this.k = 1; return t | 0; }; var o = new P(3);", "s = o.m(s ^ i);"],
  "recursive call": ["function r(n) { return n < 2 ? n : r(n - 1) + r(n - 2); }", "s = (s + r(i & 3) + i) | 0;"],
  "new with 2 fields": ["function P(x, y) { this.x = x; this.y = y; }", "var p = new P(i, s); s = (s + p.x + p.y) | 0;"],
  "new, kept": ["function P(x, y) { this.x = x; this.y = y; } var keep = new Array(64).fill(null);", "keep[i & 63] = new P(i, s); s = (s + keep[(i + 1) & 63 & i].x) | 0;"],
  "new, empty": ["function P() {}", "var p = new P(); s = (s + i) | 0;"],
  "new, 4 fields and a method": ["function P(x, y) { this.x = x; this.y = y; this.z = 0; this.w = 1; } P.prototype.m = function () { return this.x; };", "var p = new P(i, s); s = (s + p.m() + p.y) | 0;"],
  "new, forwarding with apply": ["var P = function () { this.initialize.apply(this, arguments); }; P.prototype = { initialize: function (x, y) { this.x = x; this.y = y; } };", "var p = new P(i, s); s = (s + p.x + p.y) | 0;"],
  "new, forwarding with apply, 8 classes": ["function create() { return function () { this.initialize.apply(this, arguments); }; } var cs = []; for (var k = 0; k < 8; k++) { var C = create(); C.prototype = { initialize: function (x, y) { this.x = x; this.y = y; } }; cs.push(C); } var C0 = cs[0]; for (var k = 1; k < 8; k++) new cs[k](1, 2);", "var p = new C0(i, s); s = (s + p.x + p.y) | 0;"],
  "new, class with 2 fields": ["class P { constructor(x, y) { this.x = x; this.y = y; } }", "var p = new P(i, s); s = (s + p.x + p.y) | 0;"],
  "class with super": ["class A { constructor(x) { this.x = x; } } class B extends A { constructor(x, y) { super(x); this.y = y; } }", "var p = new B(i, s); s = (s + p.x + p.y) | 0;"],
  "object literal": ["", "var p = {x: i, y: s}; s = (s + p.x + p.y) | 0;"],
  "array literal": ["", "var p = [i, s]; s = (s + p[0] + p[1]) | 0;"],
  "array read and write": ["var a = []; for (var k = 0; k < 16; k++) a.push(k);", "a[i & 15] = s; s = (s + a[(i + 1) & 15] + i) | 0;"],
  "push and pop": ["var a = [1, 2, 3];", "a.push(i); s = (s + a.pop() + i) | 0;"],
  "create and call closure": ["", "var g = function (a) { return (a + i) | 0; }; s = g(s);"],
  "captured variable": ["var c = (function () { var n = 0; return function (a) { n = (n + a) | 0; return n; }; })();", "s = (c(i) + i) | 0;"],
  "Math.sqrt": ["", "s = (s + Math.sqrt(i) + i) | 0;"],
  "Math.floor": ["", "s = (s + Math.floor(i / 3) + i) | 0;"],
  "charCodeAt": ["var t = 'hello world, this is text';", "s = (s + t.charCodeAt(i & 15) + i) | 0;"],
  "string concat": ["var t = '';", "t = 'ab' + (i & 7); s = (s + t.length + i) | 0;"],
  "typeof and ===": ["var v = [1, 'a', null, {}];", "if (typeof v[i & 3] === 'object') s = (s + 1) | 0; s = (s + i) | 0;"],
  "instanceof": ["function P() {} function Q() {} var v = [new P(), new Q()];", "if (v[i & 1] instanceof P) s = (s + 1) | 0; s = (s + i) | 0;"],
  "instanceof, 3 deep": ["function A() {} function B() {} B.prototype = new A(); function C() {} C.prototype = new B(); var v = [new C(), {}];", "if (v[i & 1] instanceof A) s = (s + 1) | 0; s = (s + i) | 0;"],
  "forEach callback": ["var a = [1, 2, 3, 4];", "a.forEach(function (x) { s = (s + x) | 0; }); s = (s + i) | 0;"],
  "apply with arguments": ["function f(a, b) { return (a + b) | 0; } function w() { return f.apply(this, arguments); }", "s = w(s, i);"],
  "Map get and set": ["var m = new Map(); for (var k = 0; k < 16; k++) m.set(k, k);", "m.set(i & 15, s); s = (s + m.get((i + 1) & 15) + i) | 0;"],
  "try and catch, no throw": ["", "try { s = (s + i) | 0; } catch (e) { s = 0; }"],
  "private read": ["class K { #w = 1; #x = 2; #y = 3; static loop() { var o = new K();", "s = (s + o.#x + i) | 0;", "} } return K.loop();"],
  "private read, 8 methods": ["class K { #w = 1; #x = 2; #y = 3; #m1() {} #m2() {} #m3() {} #m4() {} #m5() {} #m6() {} #m7() {} #m8() {} static loop() { var o = new K();", "s = (s + o.#x + i) | 0;", "} } return K.loop();"],
  "private write": ["class K { #w = 1; #x = 2; #y = 3; static loop() { var o = new K();", "o.#x = i; s = (s + i) | 0;", "} } return K.loop();"],
  "private method call": ["class K { #k = 3; #m(a) { var t = this.#k + a; if (t < 0) this.#k = 1; return t | 0; } static loop() { var o = new K();", "s = o.#m(s ^ i);", "} } return K.loop();"],
  "in": ["var o = {w: 1, x: 2, y: 3};", "s = (s + ('x' in o ? 1 : 0) + i) | 0;"],
  "private in": ["class K { #w = 1; #x = 2; #y = 3; static loop() { var o = new K();", "s = (s + (#x in o ? 1 : 0) + i) | 0;", "} } return K.loop();"],
  "private in, other object": ["class K { #x = 2; static loop() { var o = {};", "s = (s + (#x in o ? 1 : 0) + i) | 0;", "} } return K.loop();"],
  "new, 10 private fields": ["class K { #a = 1; #b = 2; #c = 3; #d = 4; #e = 5; #f = 6; #g = 7; #h = 8; #i = 9; #j = 10; static loop() {", "var p = new K(); s = (s + p.#a + i) | 0;", "} } return K.loop();"],
  "new, 10 public fields": ["class K { a = 1; b = 2; c = 3; d = 4; e = 5; f = 6; g = 7; h = 8; i = 9; j = 10; }", "var p = new K(); s = (s + p.a + i) | 0;"],
  "new, 10 properties": ["function P() { this.a = 1; this.b = 2; this.c = 3; this.d = 4; this.e = 5; this.f = 6; this.g = 7; this.h = 8; this.i = 9; this.j = 10; }", "var p = new P(); s = (s + p.a + i) | 0;"],
  "new, 10 private Map fields": ["class K { #a = new Map(); #b = new Map(); #c = new Map(); #d = new Map(); #e = new Map(); #f = new Map(); #g = new Map(); #h = new Map(); #i = new Map(); #j = new Map(); static loop() {", "var p = new K(); s = (s + (#a in p ? 1 : 0) + i) | 0;", "} } return K.loop();"],
  "new, 10 Map properties": ["function P() { this.a = new Map(); this.b = new Map(); this.c = new Map(); this.d = new Map(); this.e = new Map(); this.f = new Map(); this.g = new Map(); this.h = new Map(); this.i = new Map(); this.j = new Map(); }", "var p = new P(); s = (s + (p.a ? 1 : 0) + i) | 0;"],
  "new, class with 2 public fields": ["class P { x = 0; y = 0; constructor(x, y) { this.x = x; this.y = y; } }", "var p = new P(i, s); s = (s + p.x + p.y) | 0;"],
  "WeakMap get": ["var m = new WeakMap(); var k = {}; m.set(k, 3); m.set({}, 4);", "s = (s + m.get(k) + i) | 0;"],
  "WeakMap has": ["var m = new WeakMap(); var k = {}; m.set(k, 3); m.set({}, 4);", "if (m.has(k)) s = (s + 1) | 0; s = (s + i) | 0;"],
  // The statement that the call rows below run before their call. Subtract it to get the call alone.
  "statement of the call rows": ["", "s = (s + i) | 0;"],
  "JavaScript call, 0 args": ["function jsNoop() {}", "s = (s + i) | 0; jsNoop();"],
  "JavaScript call, 1 arg": ["function jsNoop(a) {}", "s = (s + i) | 0; jsNoop(s);"],
  "JavaScript call, 2 args": ["function jsNoop(a, b) {}", "s = (s + i) | 0; jsNoop(s, i);"],
  "JavaScript method, 1 arg": ["var o = { m: function (a) {} };", "s = (s + i) | 0; o.m(s);"],
  "JavaScript method, inherited": ["function P() {} P.prototype.m = function (a) {}; var o = new P();", "s = (s + i) | 0; o.m(s);"],
  "JavaScript method, 3 deep": ["function A() {} A.prototype.m = function (a) {}; function B() {} B.prototype = new A(); function C() {} C.prototype = new B(); var o = new C();", "s = (s + i) | 0; o.m(s);"],
  "JavaScript method, 6 shapes": ["function m(a) {} var os = [{m: m}, {a: 1, m: m}, {b: 1, m: m}, {c: 1, m: m}, {d: 1, m: m}, {e: 1, m: m}];", "s = (s + i) | 0; os[i % 6].m(s);"],
  "JavaScript global call, 0 args": ["globalThis.globalNoop = function () {};", "s = (s + i) | 0; globalNoop();"],
  "array push, method": ["var a = [];", "s = (s + i) | 0; a.push(i); if (a.length > 63) a.length = 0;"],
  "Map get, method": ["var m = new Map(); for (var k = 0; k < 16; k++) m.set(k, k);", "s = (s + i) | 0; m.get(i & 15);"],
  "native call, read only": ["", "s = (s + i) | 0; nativeNoop;"],
  "native method, read only": ["var o = nativeObject;", "s = (s + i) | 0; o.m;"],
  "native call, 0 args": ["", "s = (s + i) | 0; nativeNoop();"],
  "native call, 1 arg": ["", "s = (s + i) | 0; nativeNoop(s);"],
  "native call, 2 args": ["", "s = (s + i) | 0; nativeNoop(s, i);"],
  "native call, 4 args": ["", "s = (s + i) | 0; nativeNoop(s, i, s, i);"],
  "native call, copy closure": ["", "s = (s + i) | 0; copyClosureNoop(s);"],
  "native call, captures": ["", "s = (s + i) | 0; capturesNoop(s);"],
  "native call, closure": ["", "s = (s + i) | 0; closureNoop(s);"],
  "native method o.m(x)": ["var o = nativeObject;", "s = (s + i) | 0; o.m(s);"],
  "native getter o.g": ["var o = nativeObject;", "s = (s + o.g + i) | 0;"],
  "WeakMap set": ["var m = new WeakMap(); var k = {}; m.set(k, 3);", "m.set(k, i); s = (s + i) | 0;"],
};
// Each run of main() does 1,000 iterations. Two run counts cancel out startup and compiling.
// In the default layout `main` calls the function with the loop four times, so the function
// runs often enough for every tier (Boa's optimizing tier starts at 256 calls, in warm-up).
const LOOP = 1000, WARM = 300, CALLS = 4;
const BASELINE = "baseline loop";
const baselineBody = hostLoop ? "s = (s + i) | 0;" : "";
const MIX = "mix_ = ((mix_ << 1) ^ i) | 0;";
const engines = [["boa", "interp", 400], ["metered", "interp-metered", 400], ["jit", "jit", 1000], ["v8-jitless", "node", 400], ["v8", "node", 20000]].filter(e => !boaOnly || e[1] !== "node");
function count(args) {
  // The runner registers the native functions that the `native` rows call.
  const env = { ...process.env, BOA_BENCH_NATIVES: "1" };
  const r = spawnSync("/usr/bin/time", ["-l", ...args], { encoding: "utf8", timeout: 300000, env });
  const m = r.stderr.match(/(\d+)\s+instructions retired/);
  if (!m || r.status !== 0) throw new Error(`${args.join(" ")} failed: ${r.error ?? r.stderr.slice(0, 400)}`);
  return Number(m[1]);
}
function program(name) {
  const [setup, body, tail = ""] = name === BASELINE ? ["", baselineBody] : ops[name];
  if (hostLoop) {
    return `var main = (function () {\n${setup}\nreturn function () { var s = 1; for (var i = 0; i < ${LOOP}; i++) { ${body} } return s; };\n${tail}})();\n`;
  }
  return `var run = (function () {\n${setup}\nreturn function () { var s = 1, mix_ = 1; for (var i = 0; i < ${LOOP / CALLS}; i++) { ${MIX} ${body} } return s ^ mix_; };\n${tail}})();\n` +
    `var main = function () { var t = 0; for (var k = 0; k < ${CALLS}; k++) t = (t + run()) | 0; return t; };\n`;
}
function cost(name, [label, mode, runs]) {
  const file = `${dir}/unit.js`, nodeFile = `${dir}/unit-node.js`;
  const main = program(name);
  const totals = [runs, 3 * runs].map(n => {
    if (mode !== "node") { writeFileSync(file, main); return Math.min(...[0, 1].map(() => count([boa, file, String(n), String(WARM), mode]))); }
    // Node has no native test functions, so its `native` rows call JavaScript functions.
    const shims = "var nativeNoop = function () {}, copyClosureNoop = nativeNoop, capturesNoop = nativeNoop, closureNoop = nativeNoop;\n" +
      "var nativeObject = { m: nativeNoop, get g() { return 1; } };\n";
    writeFileSync(nodeFile, `${shims}${main}var r; for (var k = 0; k < ${n + WARM}; k++) r = main(); if (r === 0.5) console.log(r);\n`);
    return Math.min(...[0, 1].map(() => count(["node", ...(label === "v8-jitless" ? ["--jitless"] : []), nodeFile])));
  });
  return (totals[1] - totals[0]) / (2 * runs * LOOP);
}
for (const name of only) {
  if (!(name in ops)) throw new Error(`no operation called "${name}". Operations: ${Object.keys(ops).join(", ")}`);
}
const names = [BASELINE, ...Object.keys(ops).filter(n => !only.length || only.includes(n))];
const results = {};
const show = x => x.toFixed(Math.abs(x) < 10 ? 1 : 0).padStart(11);
console.log("operation".padEnd(25) + engines.map(e => e[0].padStart(11)).join(""));
try {
  for (const name of names) {
    const row = (results[name] = {});
    for (const engine of engines) {
      const base = name === BASELINE ? 0 : results[BASELINE][engine[0]];
      row[engine[0]] = cost(name, engine) - base;
    }
    console.log(name.padEnd(25) + engines.map(e => show(row[e[0]])).join(""));
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
if (json) writeFileSync(json, JSON.stringify(results, null, 1) + "\n");

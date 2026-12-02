// Expected output: `chain_reads.expected`, from Node (see `chain_reads_match_node` in `tests.rs`).
// Reads through prototype chains, at several depths, while the chain changes.
// Each read site runs several times, so the caches fill before the change.
const out = [];
const log = (...a) => out.push(a.map(String).join(" "));

function make(depth, unique) {
  let proto = null;
  const protos = [];
  for (let k = depth; k >= 1; k--) {
    const p = Object.create(proto ?? Object.prototype);
    for (let j = 0; j < 12; j++) p["m" + k + "_" + j] = j;
    p["v" + k] = k * 10;
    if (unique) Object.defineProperty(p, "tmp", { value: 1, configurable: true }), delete p.tmp;
    protos.unshift(p);
    proto = p;
  }
  return { o: Object.create(proto), protos };
}
function read(o, name) { return o[name]; }
const readV = [o => o.v1, o => o.v2, o => o.v3, o => o.v4, o => o.v5, o => o.v6];
function readMiss(o) { return o.nothing; }
function readG(o) { return o.g; }

for (const unique of [false, true]) {
  for (let depth = 2; depth <= 6; depth++) {
    const tag = `${unique ? "u" : "s"}${depth}`;
    const r = readV[depth - 1];
    // add a shadowing property on each level in turn
    for (let level = 0; level < depth; level++) {
      const { o, protos } = make(depth, unique);
      const seen = [];
      for (let i = 0; i < 4; i++) seen.push(r(o));
      const target = level === 0 ? o : protos[level - 1];
      target["v" + depth] = "shadow" + level;
      for (let i = 0; i < 3; i++) seen.push(r(o));
      delete target["v" + depth];
      for (let i = 0; i < 3; i++) seen.push(r(o));
      log(tag, "shadow", level, seen.join(","));
    }
    // miss, then the name appears on each level, then goes away
    for (let level = 0; level <= depth; level++) {
      const { o, protos } = make(depth, unique);
      const seen = [];
      for (let i = 0; i < 4; i++) seen.push(readMiss(o));
      const target = level === 0 ? o : protos[level - 1];
      target.nothing = "found" + level;
      for (let i = 0; i < 3; i++) seen.push(readMiss(o));
      delete target.nothing;
      for (let i = 0; i < 3; i++) seen.push(readMiss(o));
      Object.defineProperty(target, "nothing", { get() { return "getter" + level; }, configurable: true });
      for (let i = 0; i < 3; i++) seen.push(readMiss(o));
      delete target.nothing;
      seen.push(readMiss(o));
      log(tag, "miss", level, seen.join(","));
    }
    // the holder's value, attributes and kind change
    {
      const { o, protos } = make(depth, unique);
      const holder = protos[depth - 1];
      const seen = [];
      for (let i = 0; i < 3; i++) seen.push(r(o));
      holder["v" + depth] = "changed";
      seen.push(r(o), r(o));
      Object.defineProperty(holder, "v" + depth, { writable: false });
      seen.push(r(o), r(o));
      Object.defineProperty(holder, "v" + depth, { get() { return "acc"; }, configurable: true });
      seen.push(r(o), r(o));
      Object.defineProperty(holder, "v" + depth, { get() { return "acc2"; }, configurable: true });
      seen.push(r(o), r(o));
      Object.defineProperty(holder, "v" + depth, { value: "data again", writable: true, configurable: true });
      seen.push(r(o), r(o));
      Object.freeze(holder);
      seen.push(r(o), r(o));
      log(tag, "holder", seen.join(","));
    }
    // prototypes change on each level
    for (let level = 0; level < depth; level++) {
      const { o, protos } = make(depth, unique);
      const seen = [];
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      const target = level === 0 ? o : protos[level - 1];
      const other = { ["v" + depth]: "other", nothing: "other miss" };
      Object.setPrototypeOf(target, other);
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      target.__proto__ = level === 0 ? protos[0] : (protos[level] ?? Object.prototype);
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      Object.setPrototypeOf(target, null);
      for (let i = 0; i < 2; i++) seen.push(r(o), readMiss(o));
      log(tag, "proto", level, seen.join(","));
    }
    // a proxy and an exotic object on the chain
    {
      const { o, protos } = make(depth, unique);
      const seen = [];
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      const top = protos[depth - 1];
      Object.setPrototypeOf(top, new Proxy({}, { get(t, k) { return typeof k === "string" ? "proxy:" + k : undefined; } }));
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      Object.setPrototypeOf(top, new String("abc"));
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o), read(o, "length"));
      Object.setPrototypeOf(top, Object.prototype);
      for (let i = 0; i < 3; i++) seen.push(r(o), readMiss(o));
      log(tag, "exotic", seen.join(","));
    }
    // getters at the top, replaced and removed
    {
      const { o, protos } = make(depth, unique);
      const top = protos[depth - 1];
      let calls = 0;
      Object.defineProperty(top, "g", { get() { calls++; return this === o ? "this ok" : "this wrong"; }, configurable: true });
      const seen = [];
      for (let i = 0; i < 3; i++) seen.push(readG(o));
      Object.defineProperty(top, "g", { get() { calls++; return "second"; }, configurable: true });
      for (let i = 0; i < 2; i++) seen.push(readG(o));
      Object.defineProperty(top, "g", { set(v) {}, configurable: true });
      for (let i = 0; i < 2; i++) seen.push(readG(o));
      Object.defineProperty(top, "g", { get() { calls++; delete top.g; top.g = "self removed"; return "once"; }, configurable: true });
      for (let i = 0; i < 3; i++) seen.push(readG(o));
      protos[0].g = "shadow";
      seen.push(readG(o), readG(o));
      log(tag, "getter", calls, seen.join(","));
    }
  }
}

// Several receivers share one site: different depths, and the same prototypes in other orders.
{
  const a = make(3, false), b = make(5, true), c = make(4, false);
  const objs = [a.o, b.o, c.o, {}, Object.create(null), [], new Map()];
  const seen = [];
  for (let round = 0; round < 3; round++) {
    for (const o of objs) seen.push(read(o, "v3"), read(o, "nothing"), read(o, "size"));
    if (round === 1) { b.protos[2].v3 = "b changed"; c.protos[1].v3 = "c shadow"; }
  }
  log("poly", seen.join(","));
}

// A receiver that is itself a prototype, and a prototype read as a receiver.
{
  const { o, protos } = make(4, false);
  const child = Object.create(o);
  const seen = [];
  for (let i = 0; i < 3; i++) seen.push(readV[3](child), readV[3](protos[0]), readMiss(child), readMiss(protos[1]));
  o.v4 = "o own";
  protos[1].nothing = "p2 miss";
  for (let i = 0; i < 3; i++) seen.push(readV[3](child), readV[3](protos[0]), readMiss(child), readMiss(protos[1]));
  log("nested", seen.join(","));
}

// Built-in chains: arrays, functions, maps, class instances, primitives, null prototypes.
{
  class A { constructor() { this.x = 1; } a() { return "a"; } get ga() { return "ga" + this.x; } }
  class B extends A { b() { return "b"; } }
  class C extends B { c() { return "c"; } }
  class M extends Map { m() { return "m"; } }
  const seen = [];
  const sites = [o => typeof o.hasOwnProperty, o => o.nope, o => o.ga, o => typeof o.a];
  const objs = [new C(), new M(), [], function () {}, Object.create(null), new B()];
  for (let i = 0; i < 3; i++) for (const s of sites) for (const o of objs) seen.push(s(o));
  A.prototype.nope = "now A";
  Object.prototype.nope = "now Object";
  for (let i = 0; i < 2; i++) for (const s of sites) for (const o of objs) seen.push(s(o));
  delete Object.prototype.nope;
  delete A.prototype.nope;
  Object.defineProperty(A.prototype, "ga", { get() { return "ga2"; }, configurable: true });
  for (let i = 0; i < 2; i++) for (const s of sites) for (const o of objs) seen.push(s(o));
  const strs = ["x", 1, true];
  for (let i = 0; i < 3; i++) for (const p of strs) seen.push(typeof p.hasOwnProperty, p.nope, typeof p.toString);
  Object.prototype.nope = "prim";
  for (let i = 0; i < 2; i++) for (const p of strs) seen.push(p.nope);
  delete Object.prototype.nope;
  for (let i = 0; i < 2; i++) for (const p of strs) seen.push(p.nope);
  log("builtin", seen.join(","));
}

// Objects made in a loop: a new prototype each time, and class hierarchies built in a loop.
{
  let sum = 0, misses = 0;
  for (let i = 0; i < 300; i++) {
    const p = { a: i };
    const q = Object.create(p);
    const o = Object.create(q);
    sum += o.a;
    if (o.missing === undefined) misses++;
    if (i % 50 === 0) { p.missing = 1; if (o.missing !== 1) misses += 1000; }
    class X { x() { return i; } }
    class Y extends X {}
    class Z extends Y {}
    sum += new Z().x();
  }
  log("loops", sum, misses);
}

// Undefined, null and getters that throw.
{
  const { o, protos } = make(3, true);
  Object.defineProperty(protos[2], "boom", { get() { throw new Error("boom " + (this === o)); }, configurable: true });
  const seen = [];
  for (let i = 0; i < 3; i++) { try { seen.push(o.boom); } catch (e) { seen.push(e.message); } }
  protos[2].undef = undefined;
  for (let i = 0; i < 3; i++) seen.push(o.undef, "undef" in o);
  log("throw", seen.join(","));
}

out.join("\n");

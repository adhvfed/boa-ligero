// Object.freeze, Object.seal and Object.preventExtensions, with the results that Node gives in `integrity_expected.txt`.
var out = [];
function log(s) { out.push(s); }
function show(o) {
  return Reflect.ownKeys(o).map((key) => {
    var d = Reflect.getOwnPropertyDescriptor(o, key);
    var v = d.get || d.set ? "accessor" : typeof d.value === "function" ? "function" : typeof d.value === "symbol" ? String(d.value) : JSON.stringify(d.value);
    return String(key) + ":" + v + ":" + (d.writable === undefined ? "." : d.writable ? "w" : "-") + (d.enumerable ? "e" : "-") + (d.configurable ? "c" : "-");
  }).join(" ");
}
function t(name, f) { var r; try { r = f(); } catch (e) { r = "threw " + e.name; } log(name + ": " + r); }
function state(o) {
  return [Object.isExtensible(o), Object.isSealed(o), Object.isFrozen(o)].map((b) => (b ? 1 : 0)).join("") + " " + show(o);
}
var sym = Symbol("s");
var makers = {
  plain: () => ({ a: 1, b: "x", [sym]: 3, c: { d: 1 } }),
  accessor: () => { var v = 0; return { a: 1, get g() { return v; }, set g(x) { v = x; }, get onlyGet() { return 5; }, b: 2 }; },
  indexed: () => ({ 0: "zero", 1: "one", a: 1, 10: "ten" }),
  array: () => [1, 2, 3],
  arrayExtra: () => { var a = [1, , 3]; a.extra = 1; return a; },
  function: () => { var f = function named(x, y) {}; f.extra = 1; return f; },
  arrow: () => { var f = (x) => x; f.p = 2; return f; },
  class: () => { class C { constructor() { this.x = 1; } m() {} static s() {} } return C; },
  instance: () => { class C { #p = 1; q = 2; getP() { return this.#p; } setP(v) { this.#p = v; } } return new C(); },
  nullProto: () => { var o = Object.create(null); o.a = 1; o.b = 2; return o; },
  empty: () => ({}),
  big: () => { var o = {}; for (var i = 0; i < 40; i++) o["p" + i] = i; return o; },
  deleted: () => { var o = { a: 1, b: 2, c: 3 }; delete o.b; return o; },
  defined: () => { var o = { a: 1, b: 2 }; Object.defineProperty(o, "b", { enumerable: false }); Object.defineProperty(o, "h", { value: 9, writable: true }); return o; },
  unique: () => { var o = {}; for (var i = 0; i < 1100; i++) { o["k" + i] = i; delete o["k" + i]; } o.a = 1; o.b = 2; return o; },
  args: function () { return (function () { return arguments; })(1, 2); },
  strictArgs: function () { return (function () { "use strict"; return arguments; })(1, 2); },
  string: () => new String("ab"),
  date: () => { var d = new Date(0); d.x = 1; return d; },
  map: () => { var m = new Map([[1, 2]]); m.x = 1; return m; },
  regexp: () => { var r = /a/g; r.x = 1; return r; },
  typedEmpty: () => new Uint8Array(0),
};
var levels = ["freeze", "seal", "preventExtensions"];
function sloppyWrite(o, k, v) { o[k] = v; return o[k]; }
function strictWrite(o, k, v) { "use strict"; o[k] = v; return o[k]; }
function sloppyAdd(o) { o.added = 1; return o.added; }
function strictAdd(o) { "use strict"; o.added = 1; return o.added; }
function sloppyDelete(o, k) { return delete o[k]; }
function strictDelete(o, k) { "use strict"; return delete o[k]; }
for (var name in makers) {
  for (var level of levels) {
    var label = name + " " + level;
    t(label, () => { var o = makers[name](); var r = Object[level](o); return (r === o) + " " + state(o); });
    t(label + " keys", () => { var o = makers[name](); Object[level](o); return Reflect.ownKeys(o).map(String).join() + " | " + Object.keys(o).join() + " | " + JSON.stringify(Object.getOwnPropertyNames(o)); });
    t(label + " sloppy write", () => { var o = makers[name](); Object[level](o); return sloppyWrite(o, "a", 42) + " " + sloppyWrite(o, "g", 7) + " " + sloppyWrite(o, 0, "w") + " " + sloppyWrite(o, sym, 8); });
    t(label + " strict write a", () => { var o = makers[name](); Object[level](o); return strictWrite(o, "a", 42); });
    t(label + " strict write g", () => { var o = makers[name](); Object[level](o); return strictWrite(o, "g", 7) + " " + o.g; });
    t(label + " strict write onlyGet", () => { var o = makers[name](); Object[level](o); return strictWrite(o, "onlyGet", 7); });
    t(label + " strict write 0", () => { var o = makers[name](); Object[level](o); return strictWrite(o, 0, "w"); });
    t(label + " strict write sym", () => { var o = makers[name](); Object[level](o); return strictWrite(o, sym, 8); });
    t(label + " sloppy add", () => { var o = makers[name](); Object[level](o); return sloppyAdd(o) + " " + ("added" in o); });
    t(label + " strict add", () => { var o = makers[name](); Object[level](o); return strictAdd(o); });
    t(label + " strict add index", () => { var o = makers[name](); Object[level](o); "use strict"; o[99] = 1; return o[99]; });
    t(label + " sloppy delete", () => { var o = makers[name](); Object[level](o); return sloppyDelete(o, "a") + " " + sloppyDelete(o, 0) + " " + sloppyDelete(o, sym) + " " + state(o); });
    t(label + " strict delete", () => { var o = makers[name](); Object[level](o); return strictDelete(o, "a"); });
    t(label + " define", () => { var o = makers[name](); Object[level](o); return Reflect.defineProperty(o, "a", { value: 5 }) + " " + Reflect.defineProperty(o, "a", { enumerable: false }) + " " + Reflect.defineProperty(o, "a", { writable: false }) + " " + Reflect.defineProperty(o, "new", { value: 1 }) + " " + state(o); });
    t(label + " define accessor", () => { var o = makers[name](); Object[level](o); return Reflect.defineProperty(o, "a", { get() { return 1; } }) + " " + Reflect.defineProperty(o, "g", { value: 1 }) + " " + state(o); });
    t(label + " twice", () => { var o = makers[name](); Object[level](o); Object.freeze(o); Object.seal(o); return state(o); });
    t(label + " descriptors", () => { var o = makers[name](); Object[level](o); var d = Object.getOwnPropertyDescriptors(o); return Reflect.ownKeys(d).map((k) => String(k) + "=" + JSON.stringify(d[k])).join(";"); });
    t(label + " setPrototypeOf", () => { var o = makers[name](); Object[level](o); return Reflect.setPrototypeOf(o, {}) + " " + Reflect.setPrototypeOf(o, Object.getPrototypeOf(o)); });
  }
}
// Private fields stay writable on frozen instances. Adding private fields to a frozen object is allowed.
t("private field write", () => { class C { #p = 1; get() { return this.#p; } set(v) { this.#p = v; } } var c = new C(); Object.freeze(c); c.set(5); return c.get() + " " + state(c); });
t("public field on frozen base", () => { class B { constructor() { return Object.freeze({ a: 1 }); } } class D extends B { x = 1; } return state(new D()); });
t("public field on sealed base", () => { class B { constructor() { return Object.seal({ x: 0 }); } } class D extends B { x = 1; } return state(new D()); });
t("public field on frozen existing", () => { class B { constructor() { return Object.freeze({ x: 0 }); } } class D extends B { x = 1; } return state(new D()); });
// Frozen prototypes block writes and adds through the chain.
t("frozen proto write", () => { var p = { a: 1 }; var o = Object.create(p); Object.freeze(p); o.a = 2; return o.a + " " + Object.hasOwn(o, "a"); });
t("frozen proto strict write", () => { "use strict"; var p = { a: 1 }; var o = Object.create(p); Object.freeze(p); o.a = 2; return o.a; });
t("sealed proto write", () => { var p = { a: 1 }; var o = Object.create(p); Object.seal(p); o.a = 2; return o.a + " " + Object.hasOwn(o, "a"); });
t("frozen proto accessor", () => { var v = 0; var p = { set a(x) { v = x; }, get a() { return v; } }; var o = Object.create(p); Object.freeze(p); o.a = 3; return v + " " + o.a; });
// Freezing one property at a time and in one step give the same answers.
function byHand(o, frozen) {
  Object.preventExtensions(o);
  for (var k of Reflect.ownKeys(o)) {
    var d = Object.getOwnPropertyDescriptor(o, k);
    Object.defineProperty(o, k, frozen && !("get" in d) ? { configurable: false, writable: false } : { configurable: false });
  }
  return o;
}
for (var name in makers) {
  t(name + " by hand frozen", () => { var a = byHand(makers[name](), true), b = Object.freeze(makers[name]()); return (state(a) === state(b)) + " " + state(a); });
  t(name + " by hand sealed", () => { var a = byHand(makers[name](), false), b = Object.seal(makers[name]()); return (state(a) === state(b)) + " " + state(a); });
  t(name + " by hand then freeze", () => { var a = byHand(makers[name](), false); Object.freeze(a); return state(a); });
}
// Many objects from one shape, frozen, then written through one site.
t("shared shape writes", () => {
  var r = [];
  for (var i = 0; i < 30; i++) {
    var o = { x: i, y: i };
    if (i % 3 === 0) Object.freeze(o); else if (i % 3 === 1) Object.seal(o);
    o.x = 100; o.z = 1; delete o.y;
    r.push(o.x + ":" + o.z + ":" + ("y" in o));
  }
  return r.join(",");
});
t("shared shape strict writes", () => {
  "use strict";
  var r = [];
  for (var i = 0; i < 30; i++) {
    var o = { x: i, y: i };
    if (i % 3 === 0) Object.freeze(o); else if (i % 3 === 1) Object.preventExtensions(o);
    try { o.x = 100; r.push("w"); } catch (e) { r.push("W"); }
    try { o.z = 1; r.push("a"); } catch (e) { r.push("A"); }
    try { delete o.y; r.push("d"); } catch (e) { r.push("D"); }
  }
  return r.join("");
});
// Megamorphic writes and adds: many shapes at one site.
t("megamorphic", () => {
  var objs = [];
  for (var i = 0; i < 40; i++) { var o = {}; o["k" + i] = 1; o.x = 0; objs.push(o); }
  function w(o) { o.x = 5; o.n = 1; return o.x + "" + o.n; }
  for (var j = 0; j < 3; j++) objs.forEach(w);
  objs.forEach((o, i) => { if (i % 2) Object.freeze(o); });
  objs.forEach((o, i) => { if (i % 2) { o.x = 0; } });
  var fresh = objs.map((o, i) => { var p = {}; p["k" + i] = 1; p.x = 0; if (i % 2) Object.freeze(p); return w(p); });
  return fresh.join(",");
});
// instanceof with Symbol.hasInstance after freezing Function.prototype-like objects.
t("instanceof", () => { function F() {} var o = new F(); var r = [o instanceof F]; Object.freeze(F.prototype); r.push(o instanceof F); Object.freeze(F); r.push(o instanceof F); return r.join(); });
t("hasInstance", () => { var C = { [Symbol.hasInstance](x) { return x === 1; } }; var r = [1 instanceof C]; Object.freeze(C); r.push(1 instanceof C, 2 instanceof C); return r.join(); });
// Freeze while a read cache on the prototype chain is warm.
t("chain cache", () => {
  var base = { m: 1 }; var mid = Object.create(base); var leaf = Object.create(mid);
  function r(o) { return o.m; }
  var s = 0; for (var i = 0; i < 50; i++) s += r(leaf);
  Object.freeze(mid); s += r(leaf);
  Object.defineProperty(base, "m", { get() { return 100; } }); s += r(leaf);
  Object.freeze(base); s += r(leaf);
  return s;
});
t("isFrozen empty", () => [Object.isFrozen(Object.preventExtensions({})), Object.isSealed(Object.preventExtensions({ a: 1 })), Object.isFrozen(Object.seal({ a: 1 })), Object.isFrozen(Object.seal({ get a() { return 1; } }))].join());
t("freeze primitives", () => [Object.freeze(1), Object.seal("s"), Object.preventExtensions(true), String(Object.freeze(sym))].join());
t("freeze global", () => { var r = Object.isFrozen(globalThis); return r; });
t("freeze Math", () => { Object.freeze(Math); Math.abs = 1; return typeof Math.abs + " " + Object.isFrozen(Math); });
t("JSON and spread", () => { var o = Object.freeze({ a: 1, [sym]: 2, b: { c: 3 } }); Object.defineProperty(o.b, "c", { enumerable: false }); return JSON.stringify(o) + " " + JSON.stringify({ ...o }) + " " + Object.keys(Object.assign({}, o)).join() + " " + (function () { var k = []; for (var x in o) k.push(x); return k.join(); })(); });
t("defineProperty then freeze", () => { var o = { a: 1, b: 2, c: 3 }; Object.defineProperty(o, "b", { enumerable: false }); Object.freeze(o); o.d = 1; return state(o); });
t("freeze then add to sibling", () => { var a = { x: 1 }, b = { x: 2 }; Object.freeze(a); b.y = 3; Object.defineProperty(b, "x", { enumerable: false }); return state(a) + " / " + state(b); });
t("realm-like repeat", () => { var s = []; for (var i = 0; i < 5; i++) { var o = {}; for (var k = 0; k < 40; k++) o["p" + k] = k; Object.freeze(o); s.push(Object.isFrozen(o)); } return s.join(); });
globalThis.RESULT = out.join("\n");

// Changes to the flags of one property must survive changes to the other properties of the object.
var out = [];
function show(o) {
  return Reflect.ownKeys(o).map((key) => {
    var d = Reflect.getOwnPropertyDescriptor(o, key);
    return String(key) + (d.get || d.set ? " accessor " : " " + String(typeof d.value === "function" ? "function" : d.value) + " ")
      + (d.writable ? "w" : "-") + (d.enumerable ? "e" : "-") + (d.configurable ? "c" : "-");
  }).join(", ");
}
function t(name, f) { var r; try { r = f(); } catch (e) { r = e.name; } out.push(name + ": " + r); }
function define(o, key, flags) { return Object.defineProperty(o, key, flags); }
var getter = { get() { return 7; } };
var flags = [];
for (var i = 0; i < 8; i++) flags.push({ writable: !!(i & 1), enumerable: !!(i & 2), configurable: !!(i & 4) });
function cases(name, make) {
  flags.forEach((f, i) => {
    t(name + " later " + i, () => { var o = make(); define(o, "a", f); delete o.c; return show(o) + "; " + Reflect.set(o, "a", 5) + " " + Reflect.deleteProperty(o, "a") + "; " + show(o); });
    t(name + " middle " + i, () => { var o = make(); define(o, "a", f); delete o.b; return show(o) + "; " + Reflect.set(o, "a", 5) + " " + Reflect.deleteProperty(o, "a") + "; " + show(o); });
    t(name + " earlier " + i, () => { var o = make(); define(o, "b", f); delete o.a; return show(o); });
    t(name + " last " + i, () => { var o = make(); define(o, "c", f); delete o.a; delete o.b; return show(o); });
    t(name + " several " + i, () => { var o = make(); define(o, "a", f); define(o, "b", f); delete o.c; o.d = 4; o.e = 5; delete o.d; return show(o) + "; " + Reflect.deleteProperty(o, "b") + "; " + show(o); });
    t(name + " then added " + i, () => { var o = make(); define(o, "b", f); o.d = 4; define(o, "a", f); delete o.d; delete o.c; return show(o); });
    t(name + " prototype " + i, () => { var o = make(); define(o, "a", f); Object.setPrototypeOf(o, { p: 1 }); define(o, "b", f); delete o.c; return show(o) + "; " + o.p; });
    t(name + " prototype first " + i, () => { var o = make(); Object.setPrototypeOf(o, null); define(o, "a", f); delete o.c; return show(o) + "; " + Object.getPrototypeOf(o); });
    t(name + " to accessor " + i, () => { var o = make(); define(o, "a", f); define(o, "b", getter); return show(o) + "; " + o.b + " " + o.c; });
    t(name + " to accessor and delete " + i, () => { var o = make(); define(o, "a", f); define(o, "b", getter); delete o.c; return show(o) + "; " + o.b; });
    t(name + " to data " + i, () => { var o = make(); define(o, "b", getter); define(o, "a", f); define(o, "b", { value: 8 }); return show(o) + "; " + o.c; });
    t(name + " accessor flags " + i, () => { var o = make(); define(o, "a", { get() { return 1; }, enumerable: f.enumerable, configurable: f.configurable }); define(o, "a", { enumerable: f.enumerable }); delete o.c; return show(o) + "; " + o.a + " " + o.b; });
  });
}
cases("object", () => ({ a: 1, b: 2, c: 3 }));
cases("class", () => { class C {} C.prototype.a = 1; C.prototype.b = 2; C.prototype.c = 3; return C.prototype; });
cases("function", () => { var f = function () {}; f.a = 1; f.b = 2; f.c = 3; return f; });
cases("array", () => { var f = [9]; f.a = 1; f.b = 2; f.c = 3; return f; });
cases("constructed", (() => { function P() { this.a = 1; this.b = 2; this.c = 3; } return () => new P(); })());
t("class method", () => { class C { m() {} n() {} } define(C.prototype, "m", { writable: false, configurable: false }); delete C.prototype.n; C.prototype.m = 1; return show(C.prototype); });
t("global", () => {
  globalThis.flagA = 1; globalThis.flagB = 2;
  define(globalThis, "flagA", { writable: false, enumerable: false });
  delete globalThis.flagB;
  flagA = 5;
  var d = Object.getOwnPropertyDescriptor(globalThis, "flagA");
  return [d.value, d.writable, d.enumerable, delete globalThis.flagA, typeof flagA].join();
});
t("symbol", () => { var s = Symbol("s"); var o = { [s]: 1, b: 2 }; define(o, s, { writable: false }); delete o.b; o[s] = 2; return show(o); });
t("name of a function", () => { function f() {} define(f, "name", { writable: true }); f.x = 1; delete f.x; f.name = "g"; return show(f).includes("name g w"); });
// Stores that ran many times on objects with the same properties before.
t("warm stores", () => {
  function store(o, v) { o.a = v; return o.a; }
  function strictStore(o, v) { "use strict"; try { o.a = v; return o.a; } catch (e) { return e.name; } }
  var r = [];
  for (var i = 0; i < 3000; i++) {
    var warm = { a: i, b: 2 }; store(warm, 1); strictStore(warm, 2);
    var deleted = { a: i, b: 2 }; delete deleted.b; store(deleted, 1); strictStore(deleted, 2);
  }
  for (var i = 0; i < 3; i++) {
    var o = { a: 1, b: 2 }; define(o, "a", { writable: false }); delete o.b;
    r.push(store(o, 5), strictStore(o, 6), o.a);
    var later = { a: 1, b: 2 }; define(later, "a", { writable: false }); define(later, "b", getter);
    r.push(store(later, 5), strictStore(later, 6), later.a);
  }
  return r.join();
});
t("many properties", () => {
  var o = {};
  for (var i = 0; i < 40; i++) o["k" + i] = i;
  for (var i = 0; i < 40; i += 2) define(o, "k" + i, flags[(i / 2) % 8]);
  for (var i = 1; i < 40; i += 4) delete o["k" + i];
  return show(o);
});
globalThis.RESULT = out.join("\n");

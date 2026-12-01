// An error can leave behind values on the stack of the VM: those of the calls that it unwinds, and the operands of
// the expressions that it interrupts. A `try` statement that catches it has to remove them, and nothing else.
var out = [];
function t(name, f) { var r; try { r = f(); } catch (e) { r = e.name + " " + e.message; } out.push(name + ": " + r); }
function fail() { throw "failed"; }
function use(...args) { return args.join(); }
// Calls a native function and another function, which need space on the stack.
function works() { return Math.max(1, use(2).length) + use(1, 2, 3); }
var many = 20000;
t("call", () => { for (var i = 0; i < many; i++) { try { fail(); } catch (e) {} } return works(); });
t("argument", () => { for (var i = 0; i < many; i++) { try { use(1, 2, fail()); } catch (e) {} } return works(); });
t("same frame", () => { for (var i = 0; i < many; i++) { try { use(1, 2, null.x); } catch (e) {} } return works(); });
t("nested calls", () => { for (var i = 0; i < many; i++) { try { use(1, use(2, use(3, (() => use(4, fail()))()))); } catch (e) {} } return works(); });
t("new", () => { class C { constructor(a, b) {} } for (var i = 0; i < many; i++) { try { new C(1, fail()); } catch (e) {} } return works(); });
t("method and spread", () => { var o = { m() {} }; for (var i = 0; i < many; i++) { try { o.m(1, ...[2, 3], fail()); } catch (e) {} } return works(); });
t("native callback", () => { for (var i = 0; i < many; i++) { try { use(1, [1].map(fail)); } catch (e) {} } return works(); });
t("getter", () => { var o = { get g() { return use(1, fail()); } }; for (var i = 0; i < many; i++) { try { use(1, o.g); } catch (e) {} } return works(); });
t("finally", () => { for (var i = 0; i < many; i++) { l: try { use(1, fail()); } finally { break l; } } return works(); });
t("catch and finally", () => { var n = 0; for (var i = 0; i < many; i++) { try { try { use(1, fail()); } catch (e) { use(2, fail()); } finally { n++; } } catch (e) {} } return works() + n; });
t("rethrow", () => { for (var i = 0; i < many; i++) { try { try { use(1, fail()); } catch (e) { throw e; } } catch (e) {} } return works(); });
t("generator", () => { var g = (function* () { for (var i = 0; i < many; i++) { try { use(1, fail()); } catch (e) { if (i % 5000 === 0) yield i; } } yield works(); })(); return [...g].join(); });
t("yield as an argument", () => { var r = []; var g = (function* () { for (var i = 0; i < many; i++) { try { use(1, 2, yield); } catch (e) { r[0] = e; } } return works(); })(); g.next(); var last; for (var i = 0; i < many; i++) last = g.throw(i); return last.value + "," + last.done + "," + r[0]; });
t("destructuring", () => { var closed = 0; var it = { [Symbol.iterator]() { return { next() { return { value: undefined, done: false }; }, return() { closed++; return {}; } }; } }; for (var i = 0; i < 5000; i++) { try { use(1, (([a = fail()]) => a)(it)); } catch (e) {} } return works() + closed; });
t("for of", () => { var closed = 0; function* items() { try { yield 1; } finally { closed++; } } for (var i = 0; i < 5000; i++) { try { for (var x of items()) use(x, fail()); } catch (e) {} } return works() + closed; });
t("overflow", () => { var r = []; function deep() { return use(1, deep()); } for (var i = 0; i < 3; i++) { try { deep(); } catch (e) { r.push(e.name, works()); } } return r.join(); });
t("receiver and arguments", () => {
  function f(a, b, c) { for (var i = 0; i < 3000; i++) { try { use(a, this.x, fail()); } catch (e) { a++; } } return [this.x, a, b, c, arguments.length, typeof f].join(); }
  function g(a, b) { try { use(a, fail()); } catch (e) { return this.x + a + b + g.name; } }
  var strict = function (a) { "use strict"; try { fail(a); } catch (e) { return String(this) + a + e; } };
  var r = []; for (var i = 0; i < 300; i++) r = [f.call({ x: "x" }, 1, 2), g.call({ x: "y" }, 1, 2, 3), g.call({ x: "z" }, 1), strict.call(7, 1), strict()];
  return r.join(";");
});
t("constructor", () => { class A { constructor(a) { this.a = a; } } class B extends A { constructor(a) { try { use(1, fail()); } catch (e) {} super(a); try { use(1, fail()); } catch (e) { this.b = e + new.target.name; } } } var b; for (var i = 0; i < 2000; i++) b = new B(i); return b.a + b.b; });
// The operands of an outer expression belong to another frame, or to a later use in this frame.
t("outer operands", () => use(1, (() => { try { use(2, fail()); } catch (e) { return e; } })(), 3, (() => { try { fail(); } catch { return 4; } })()));
t("pattern in an argument", () => { var caught = 0; var it = { [Symbol.iterator]() { return { next() { return { done: false, value: 5 }; }, return() { caught++; return {}; } }; } }; var a; return use(1, ([a] = it, a), 2) + caught; });
t("return through finally", () => { function f() { try { return "kept"; } finally { try { use(1, fail()); } catch (e) {} } } var r; for (var i = 0; i < 500; i++) r = f(); return use(1, f(), 2) + r; });
t("return in a loop through finally", () => { function f() { for (var x of [1, 2]) { try { return use("kept", x); } finally { for (var y of [1]) { try { fail(); } catch (e) {} } } } } return use(1, f(), 2); });
t("return and a throwing return method", () => { function f() { try { for (var x of { [Symbol.iterator]() { return { next() { return { value: 1, done: false }; }, return: fail }; } }) return use("value"); } catch (e) { return "caught " + e; } } for (var i = 0; i < many; i++) f(); return f() + works(); });
t("yield star and return", () => { function* inner() { try { yield 1; } finally { try { fail(); } catch (e) {} } } function* outer() { try { use(1, yield* inner()); } finally { try { use(1, fail()); } catch (e) {} } } var r; for (var i = 0; i < 500; i++) { var g = outer(); g.next(); r = g.return("kept"); } return r.value + r.done; });
t("yield star, return and a loop", () => { function* outer() { for (var x of [1]) { try { yield* [1, 2]; } finally { for (var i = 0; i < 2; i++) { try { fail(); } catch (e) {} } } } } var g = outer(); g.next(); var r = g.return("kept"); return r.value + r.done; });
t("yield star, return and break", () => { function* outer() { l: try { yield* [1, 2]; } finally { try { fail(); } catch (e) { break l; } } return "after"; } var g = outer(); g.next(); var r = g.return("dropped"); return r.value + r.done; });
t("yield and return", () => { function* outer() { try { use(1, yield 1); } finally { try { use(1, fail()); } catch (e) {} } } var g = outer(); g.next(); var r = g.return("kept"); return r.value + r.done; });
t("yield in finally", () => { function* outer() { try { return "kept"; } finally { try { yield use(1, fail()); } catch (e) { yield e; } } } var g = outer(); return [g.next().value, g.next().value].join(); });
t("switch, with and labels", () => { var r = []; for (var i = 0; i < 3; i++) { switch (i) { case 1: with ({ w: "w" }) { try { use(w, fail()); } catch (e) { r.push(w, e); continue; } } default: r.push(i); } } return r.join(); });
var pending = [];
function asyncCase(name, f) { pending.push(f().then((r) => name + ": " + r, (e) => name + ": rejected " + e)); }
asyncCase("async", async () => { for (var i = 0; i < 3000; i++) { try { use(1, await Promise.reject(i)); } catch (e) {} } return works(); });
asyncCase("async return through finally", async () => { async function f() { try { return "kept"; } finally { try { use(1, await Promise.reject(1)); } catch (e) {} } } return use(1, await f(), 2); });
asyncCase("async generator and return", async () => { async function* inner() { yield 1; } async function* outer() { try { use(1, yield* inner()); } finally { try { use(1, await Promise.reject(1)); } catch (e) {} } } var r; for (var i = 0; i < 20; i++) { var g = outer(); await g.next(); r = await g.return("kept"); } return r.value + r.done; });
asyncCase("async return in a generator", async () => { async function* outer() { try { return "kept"; } finally { try { use(1, fail()); } catch (e) {} } } var r = await outer().next(); return r.value + r.done; });
Promise.all(pending).then((all) => { globalThis.RESULT = out.concat(all).join("\n"); });

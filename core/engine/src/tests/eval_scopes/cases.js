// A direct `eval` in a sloppy function declares variables in that function, and the closures that the
// function made before the `eval` see them. Each closure runs many times before and after the `eval`,
// so that every tier and cache has seen it.
var cases = {};
function run(f) { var r; for (var i = 0; i < 400; i++) r = f(); return r; }
cases.shadow = function () { let inner; { let b = 10; inner = () => typeof hidden + b; } let pre = run(inner); eval("var hidden = 'now here'"); return pre + '|' + inner() + '|' + run(inner); };
cases.shadowsOuterFunction = function () { var x = 'outer'; function g() { let inner; { let b = 1; inner = () => x + b; } let pre = run(inner); eval("var x = 'shadow'"); return pre + '|' + inner() + '|' + run(inner); } return g() + ',' + x; };
cases.assignsToDeclared = function () { let inner; { let b = 1; inner = function () { hidden = 7 + b; return hidden; }; } let pre = run(inner); eval("var hidden = 1"); return pre + '|' + inner() + ',' + hidden + ',' + typeof globalThis.hidden; };
cases.arrowEval = function () { let inner; { let b = 3; inner = () => { let probe; { let c = 4; probe = () => typeof late + b + c; } let pre = run(probe); eval("var late = 1"); return pre + '|' + probe() + '|' + run(probe); }; } return inner() + ',' + typeof late; };
cases.defaultParameter = function (v = (() => { let inner; { let b = 2; inner = () => typeof made + b; } let pre = run(inner); eval("var made = 1"); return pre + '|' + inner() + '|' + run(inner); })()) { return v; };
cases.nestedClosures = function () { var r; { let a = 1; (function () { let b = 2; r = function () { return function () { return typeof seen + a + b; }; }; })(); } let pre = run(() => r()()); eval("var seen = 1"); return pre + '|' + r()() + '|' + run(() => r()()); };
cases.strictEval = function () { "use strict"; let inner; { let b = 10; inner = () => typeof hidden + b; } let pre = run(inner); eval("var hidden = 'not here'"); return pre + '|' + inner() + ',' + typeof hidden; };
cases.withStatement = function () { let o = { w: 1 }; let inner; with (o) { let b = 5; inner = () => typeof hidden + b + w; } let pre = run(inner); eval("var hidden = 1"); return pre + '|' + inner() + '|' + run(inner); };
cases.staticBlock = function () { let out; class C { static { let b = 1; out = () => typeof hid + b; let pre = run(out); eval("var hid = 1"); out.pre = pre; } } return out.pre + '|' + out() + '|' + run(out); };
cases.fieldInitializer = function () { class C { f = (() => { let inner; { let b = 1; inner = () => typeof fld + b; } let pre = run(inner); eval("var fld = 1"); return pre + '|' + inner() + '|' + run(inner); })(); } return new C().f; };
cases.methodAndGetter = function () { let o = { get g() { let inner; { let b = 1; inner = () => typeof gv + b; } let pre = run(inner); eval("var gv = 1"); return pre + '|' + run(inner); }, m() { let inner; { let b = 2; inner = () => typeof mv + b; } let pre = run(inner); eval("var mv = 1"); return pre + '|' + run(inner); } }; return o.g + ',' + o.m(); };
cases.generator = function () { function* gen() { let inner; { let b = 1; inner = () => typeof gvar + b; } yield run(inner); eval("var gvar = 1"); yield run(inner); yield inner(); } return [...gen()].join(); };
cases.asyncResume = async function () { let log = []; await (async function () { let inner; { let b = 1; inner = () => typeof avar + b; } log.push(run(inner)); await null; eval("var avar = 1"); log.push(run(inner)); })(); return log.join(); };
cases.annexBFunction = function () { let inner; { let b = 1; inner = () => typeof fh === 'function' ? fh() + b : 'none' + b; } let pre = run(inner); eval("function fh() { return 40; }"); return pre + '|' + inner() + '|' + run(inner); };
cases.deleteAfter = function () { let inner; { let b = 1; inner = () => typeof dv + b; } let pre = run(inner); eval("var dv = 'v'"); let a = run(inner); eval("delete dv"); return pre + '|' + a + '|' + run(inner); };
cases.recursion = function () { function F(d) { if (d == 0) { eval("var hidden = 'in'"); return typeof hidden; } var inner = F(d - 1); return inner + ',' + typeof hidden; } return F(2); };
cases.recursionPoisoned = function () { eval("var q = 1"); function F(d) { if (d == 0) { eval("var hidden = 'in'"); return typeof hidden; } var inner = F(d - 1); return inner + ',' + typeof hidden; } return F(1); };
cases.secondCall = function () { function F(c) { let inner; { let b = 1; inner = () => typeof late + b; } let pre = run(inner); if (c) eval("var late = 1"); return pre + '|' + run(inner); } return F(1) + ',' + F(0) + ',' + F(1); };
cases.parameterShadow = function (a) { let inner; { let b = 1; inner = () => a + b; } let pre = run(inner); eval("var a = 'eval'"); return pre + '|' + inner() + '|' + run(inner); };
cases.newFunction = function () { let f = new Function("run", "let inner; { let b = 1; inner = () => typeof nf + b; } let pre = run(inner); eval('var nf = 1'); return pre + '|' + run(inner);"); return f(run); };
cases.indirect = function () { let inner; { let b = 1; inner = () => typeof ind + b; } let pre = run(inner); (0, eval)("var ind = 1"); let r = run(inner); delete globalThis.ind; return pre + '|' + r + '|' + run(inner); };
cases.callFromOutside = function () { let inner; function make() { let b = 1; { let c = 2; inner = () => typeof outside + b + c; } let pre = run(inner); eval("var outside = 1"); return pre; } let pre = make(); return pre + '|' + run(inner); };
cases.loopClosures = function () { let fs = []; for (let i = 0; i < 3; i++) { let b = i; fs.push(() => typeof lv + b); } let pre = run(fs[1]); eval("var lv = 1"); return pre + '|' + fs.map((f) => run(f)).join(); };
cases.reassigned = function () { let a = 1, inner; { let b = 10; inner = () => a + b; } let pre = run(inner); eval("var z1=1,z2=2,z3=3,z4=4,z5=5,z6=6,z7=7,z8=8,z9=9,z10=10,z11=11,z12=12,z13=13,z14=14,z15=15,z16=16,z17=17,z18=18,z19=19,z20=20"); a = 500; return pre + '|' + inner() + '|' + run(inner); };
var pending = [];
for (var name in cases) { pending.push((async (name) => { var r; try { r = await cases[name](); } catch (e) { r = 'throw ' + e.name + ' ' + e.message; } return name + ': ' + r; })(name)); }
Promise.all(pending).then((all) => { globalThis.RESULT = all.join('\n'); });

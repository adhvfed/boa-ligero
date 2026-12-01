// All calls of a function share one compile time scope, which keeps the variables that any `eval` in any
// call has declared. A call must only see the ones that its own `eval` declared.
var out = [];
function t(name, f) { var r; try { r = String(f()); } catch (e) { r = e.name; } out.push(name + ': ' + r); }
var x = 'outer';
function read(code) { eval(code); return typeof x + ':' + x; }
t('A1', () => read("var x = 'in'"));
t('A2', () => read("var y = 1"));
t('A3', () => read(""));
t('A4', () => read("var x = 'in2'"));
function write(code) { eval(code); z = 'w'; return z; }
var z = 'global z';
t('B1', () => write("var z = 1"));
t('B2', () => write("var q = 1") + ',' + z);
function fnread(code) { eval(code); return (() => typeof h)() ; }
function h() { return 'outer h'; }
t('C1', () => fnread("function h(){}; var h = 3"));
t('C2', () => fnread("var other = 3"));
function call(code) { eval(code); return callee(); }
function callee() { return 'outer callee'; }
t('D1', () => call("function callee(){ return 'inner' }"));
t('D2', () => call("var unrelated"));
function tof(code) { eval(code); return typeof nowhere; }
t('E1', () => tof("var nowhere = 1"));
t('E2', () => tof("var somewhere = 1"));
function undef(code) { eval(code); return nowhere2; }
t('F1', () => undef("var nowhere2 = 1"));
t('F2', () => undef("var somewhere2 = 1"));
function rec(n) { if (n === 0) { eval("var d0 = 'zero'"); return typeof d0 + typeof d1 + typeof d2; } eval("var d" + n + " = " + n); return rec(n - 1) + '|' + typeof d0 + typeof d1 + typeof d2; }
t('G', () => rec(2));
t('G2', () => rec(1));
function del(code) { eval(code); var r = delete x; return r + ':' + x; }
t('H1', () => del("var x = 5"));
t('H2', () => del("var k = 5"));
function redeclare(code) { eval(code); eval("var x"); return String(x); }
t('I1', () => redeclare("var x = 7"));
t('I2', () => redeclare("var m = 7"));
function* gen(code) { eval(code); yield typeof x + x; yield x; }
t('J1', () => [...gen("var x = 'g'")].join());
t('J2', () => [...gen("var other = 'g'")].join());
function par(a = eval("var x = 'param'"), b = x) { return b; }
t('K', () => par() + par(1, 2) + x);
function par2(code, a = eval(code), b = typeof x + x) { return b; }
t('L1', () => par2("var x = 'p'"));
t('L2', () => par2("var pq = 'p'"));
// names resolved inside the eval code itself
function ev(code) { return eval(code); }
t('AA1', () => ev("var x = 'in'; x"));
t('AA2', () => ev("x"));
t('AA3', () => ev("typeof nope"));
t('AA4', () => ev("var nope = 1; typeof nope"));
t('AA5', () => ev("typeof nope"));
t('AA6', () => ev("nope"));
t('AA7', () => ev("delete nope") + ev("delete x") + x);
t('AA8', () => { var r = ev("x = 'changed'"); return r + x; });
x = 'outer';
// lexical scope between functions
function outerf() { var n = 'fn'; { let n = 'block'; return function (code) { eval(code); return n; }; } }
var g = outerf();
t('CC1', () => g("var n = 'mine'"));
t('CC2', () => g("var other = 1"));
t('CC3', () => g(""));
function outer3() { var n = 'fn'; function mid(c) { eval(c); let r; { let q = 1; r = function (code) { eval(code); return n + q; }; } return r; } return mid; }
var m = outer3();
t('DD1', () => m("var n = 'mid'")("var n = 'in'"));
t('DD2', () => m("")("var n = 'in'"));
t('DD3', () => m("")(""));
t('DD4', () => m("var n = 'mid'")(""));
t('DD5', () => m("var z1")("var z2"));
// name scope of a named function expression
var nf = function self(code) { eval(code); return typeof self; };
t('EE1', () => nf("var self = 1"));
t('EE2', () => nf("var u = 1"));
// with
function w(o, code) { with (o) { eval(code); return (() => x)(); } }
t('FF1', () => w({}, "var x = 'w'"));
t('FF2', () => w({}, "var k"));
t('FF3', () => w({ x: 'obj' }, "var k"));
function w2(o, code) { with (o) { return (function (c) { eval(c); return x; })(code); } }
var keep = { x: 'obj' };
t('FF4', () => w2(keep, "var x = 'in'") + keep.x);
t('FF5', () => { with (keep) { } return w2({ x: 'obj' }, "var l"); });
function w3(o) { return function (c) { with (o) { eval(c); return x; } }; }
t('FF6', () => { var f = w3({}); return f("var x = 1") + f("var b = 1") + f(""); });
function between(o) { with (o) { return function (c) { eval(c); return x; }; } }
t('FF7', () => { var o = {}; var f = between(o); var a = f("var x = 1"); o.x = 'late'; return a + f("var b"); });
// closures from an earlier call, let in the outer scope
let lexical = 'top let';
function lx(c) { eval(c); return () => lexical; }
t('GG1', () => lx("var lexical = 'in'")() + lx("")() + lx("var v")());
t('GG2', () => { let a = lx("var v2"), b = lx("var lexical = 2"); return a() + b() + a(); });
// assignment and compound assignment, increment, call with this
var count = 0;
function inc(c) { eval(c); count++; count += 2; return count; }
t('HH1', () => inc("var count = 10"));
t('HH2', () => inc("var zz") + ',' + count);
t('HH3', () => inc("") + ',' + count);
function asg(c) { "sloppy"; eval(c); created = 1; return typeof created; }
t('HH4', () => asg("var created") + typeof globalThis.created);
t('HH5', () => asg("") + typeof globalThis.created); delete globalThis.created;
function strictInner(c) { eval(c); return (function () { "use strict"; try { made = 1; return 'ok'; } catch (e) { return e.name; } })(); }
t('HH6', () => strictInner("var made"));
t('HH7', () => strictInner(""));
// delete, then declare again, then another call
function dd(c) { eval("var d = 1"); eval("delete d"); eval(c); return typeof d; }
t('II1', () => dd(""));
t('II2', () => dd("var d"));
t('II3', () => dd("var e1"));
t('II4', () => dd("d = 3") + typeof globalThis.d); delete globalThis.d;
// delete during assignment
function da() { eval("var y = 1"); var r = (y = (eval("delete y"), 2)); return r + typeof y + typeof globalThis.y; }
t('JJ1', da); delete globalThis.y;
function fa(c, p) { eval(c); return typeof p + typeof arguments + p; }
t('KK1', () => fa("var p = 9", 1));
t('KK2', () => fa("var arguments = 9", 1));
t('KK3', () => fa("", 1));
class C { m(c) { eval(c); return (() => x)(); } static s(c) { return ((d) => { eval(d); return x; })(c); } }
t('LL1', () => new C().m("var x = 1") + C.s("var x = 1"));
var arrow = (c) => { eval(c); return x; };
t('MM1', () => arrow("var x = 'ar'"));
t('MM2', () => arrow("var nn"));
t('MM3', () => arrow(""));
function fdecl(c) { eval(c); return callme(); }
function callme() { return 'global fn'; }
t('NN1', () => fdecl("function callme() { return 'local' }"));
t('NN2', () => fdecl("function other() { return 'local' }"));
t('NN3', () => fdecl("function callme() { return 'again' }") + callme());
t('OO1', () => { let fs = []; for (let i = 0; i < 3; i++) fs.push((function (c) { eval(c); return () => typeof per + typeof x; })(i == 1 ? "var per = 1" : "var x = " + i)); return fs.map((f) => f()).join(); });
globalThis.RESULT = out.join('\n');

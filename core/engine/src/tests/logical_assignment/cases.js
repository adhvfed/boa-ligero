// Logical assignments whose value an enclosing assignment uses. Each case
// runs once with a target value that makes the operator short-circuit and
// once with one that does not, in global code, in a function with a direct
// eval, and in a `with` block whose object is a Proxy that logs its traps.
// expected.txt is Node's output, except for the trap order in the `with` cases.
// There it follows the spec: the enclosing assignment resolves `z` first, and an
// object environment calls `has` again before it reads or writes `w`. Node
// resolves `z` last and calls `has` fewer times.
var log = [];
function show(v) { return v === undefined ? 'undefined' : v === null ? 'null' : String(v); }
var g1 = 0;
var g1a = g1 &&= 2;
log.push('global var and short: ' + show(g1a) + ' ' + show(g1));
var g1b; g1b = (g1 = 0, g1 &&= 3);
log.push('global assign and short: ' + show(g1b) + ' ' + show(g1));
let g1l = 0; var g1c = g1l &&= 4;
log.push('global let and short: ' + show(g1c) + ' ' + show(g1l));
var g1o = { p: 0 }; var g1d = g1o.p &&= 5;
log.push('global property and short: ' + show(g1d) + ' ' + show(g1o.p));
(function () {
  var ov = 0; let ol = 0;
  function inner(i) { eval(''); ov = 0; ol = 0; var x = ov &&= 6; var y; y = ol &&= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval and short: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: 0 };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w &&= 8; }
  log.push('with proxy and short: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
var g2 = 1;
var g2a = g2 &&= 2;
log.push('global var and assign: ' + show(g2a) + ' ' + show(g2));
var g2b; g2b = (g2 = 1, g2 &&= 3);
log.push('global assign and assign: ' + show(g2b) + ' ' + show(g2));
let g2l = 1; var g2c = g2l &&= 4;
log.push('global let and assign: ' + show(g2c) + ' ' + show(g2l));
var g2o = { p: 1 }; var g2d = g2o.p &&= 5;
log.push('global property and assign: ' + show(g2d) + ' ' + show(g2o.p));
(function () {
  var ov = 1; let ol = 1;
  function inner(i) { eval(''); ov = 1; ol = 1; var x = ov &&= 6; var y; y = ol &&= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval and assign: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: 1 };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w &&= 8; }
  log.push('with proxy and assign: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
var g3 = 1;
var g3a = g3 ||= 2;
log.push('global var or short: ' + show(g3a) + ' ' + show(g3));
var g3b; g3b = (g3 = 1, g3 ||= 3);
log.push('global assign or short: ' + show(g3b) + ' ' + show(g3));
let g3l = 1; var g3c = g3l ||= 4;
log.push('global let or short: ' + show(g3c) + ' ' + show(g3l));
var g3o = { p: 1 }; var g3d = g3o.p ||= 5;
log.push('global property or short: ' + show(g3d) + ' ' + show(g3o.p));
(function () {
  var ov = 1; let ol = 1;
  function inner(i) { eval(''); ov = 1; ol = 1; var x = ov ||= 6; var y; y = ol ||= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval or short: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: 1 };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w ||= 8; }
  log.push('with proxy or short: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
var g4 = 0;
var g4a = g4 ||= 2;
log.push('global var or assign: ' + show(g4a) + ' ' + show(g4));
var g4b; g4b = (g4 = 0, g4 ||= 3);
log.push('global assign or assign: ' + show(g4b) + ' ' + show(g4));
let g4l = 0; var g4c = g4l ||= 4;
log.push('global let or assign: ' + show(g4c) + ' ' + show(g4l));
var g4o = { p: 0 }; var g4d = g4o.p ||= 5;
log.push('global property or assign: ' + show(g4d) + ' ' + show(g4o.p));
(function () {
  var ov = 0; let ol = 0;
  function inner(i) { eval(''); ov = 0; ol = 0; var x = ov ||= 6; var y; y = ol ||= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval or assign: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: 0 };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w ||= 8; }
  log.push('with proxy or assign: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
var g5 = 1;
var g5a = g5 ??= 2;
log.push('global var nullish short: ' + show(g5a) + ' ' + show(g5));
var g5b; g5b = (g5 = 1, g5 ??= 3);
log.push('global assign nullish short: ' + show(g5b) + ' ' + show(g5));
let g5l = 1; var g5c = g5l ??= 4;
log.push('global let nullish short: ' + show(g5c) + ' ' + show(g5l));
var g5o = { p: 1 }; var g5d = g5o.p ??= 5;
log.push('global property nullish short: ' + show(g5d) + ' ' + show(g5o.p));
(function () {
  var ov = 1; let ol = 1;
  function inner(i) { eval(''); ov = 1; ol = 1; var x = ov ??= 6; var y; y = ol ??= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval nullish short: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: 1 };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w ??= 8; }
  log.push('with proxy nullish short: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
var g6 = null;
var g6a = g6 ??= 2;
log.push('global var nullish assign: ' + show(g6a) + ' ' + show(g6));
var g6b; g6b = (g6 = null, g6 ??= 3);
log.push('global assign nullish assign: ' + show(g6b) + ' ' + show(g6));
let g6l = null; var g6c = g6l ??= 4;
log.push('global let nullish assign: ' + show(g6c) + ' ' + show(g6l));
var g6o = { p: null }; var g6d = g6o.p ??= 5;
log.push('global property nullish assign: ' + show(g6d) + ' ' + show(g6o.p));
(function () {
  var ov = null; let ol = null;
  function inner(i) { eval(''); ov = null; ol = null; var x = ov ??= 6; var y; y = ol ??= 7; return show(x) + ' ' + show(ov) + ' ' + show(y) + ' ' + show(ol); }
  var r; for (var i = 0; i < 50; i++) r = inner(i);
  log.push('outer function with eval nullish assign: ' + r);
})();
(function () {
  var traps = [];
  var target = { w: null };
  var proxy = new Proxy(target, {
    has(t, k) { if (typeof k === 'string') traps.push('has ' + k); return k in t; },
    get(t, k) { if (typeof k === 'string') traps.push('get ' + k); return t[k]; },
    set(t, k, v) { traps.push('set ' + k); t[k] = v; return true; },
  });
  var z;
  with (proxy) { z = w ??= 8; }
  log.push('with proxy nullish assign: ' + show(z) + ' ' + show(target.w) + ' [' + traps.join(', ') + ']');
})();
// Many short-circuits in a row must not leave references behind for later assignments.
var many = 1, after;
for (var k = 0; k < 1000; k++) { var m = many ??= 2; }
after = 5;
log.push('after many: ' + show(m) + ' ' + show(many) + ' ' + show(after));
log.join('\n');

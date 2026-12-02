// `this` in the code of a direct `eval` is the `this` of the code that calls it. Indirect `eval` and the global code have the global object.
var out = [];
function t(name, f) { var r; try { r = f(); } catch (e) { r = e.name; } out.push(name + ': ' + r); }
var o = { name: 'o' };
function show(v) { return v === globalThis ? 'global' : v === undefined ? 'undefined' : v === null ? 'null' : typeof v === 'object' || typeof v === 'function' ? (v.name || 'object') : typeof v + ':' + String(v); }
t('sloppy', () => show((function () { return eval('this'); }).call(o)));
t('strict', () => show((function () { 'use strict'; return eval('this'); }).call(o)));
t('strict eval code', () => show((function () { return eval('"use strict"; this'); }).call(o)));
t('primitive sloppy', () => show((function () { return eval('this'); }).call(5)));
t('primitive strict', () => show((function () { 'use strict'; return eval('this'); }).call(5)));
t('undefined strict', () => show((function () { 'use strict'; return eval('this'); }).call(undefined)));
t('plain call', () => show((function () { return eval('this'); })()));
t('arrow', () => show((function () { return (() => eval('this'))(); }).call(o)));
t('arrow in eval', () => show((function () { return eval('(() => this)()'); }).call(o)));
t('function in eval', () => show((function () { return eval('(function () { return this; })')(); }).call(o)));
t('nested eval', () => show((function () { return eval('eval("this")'); }).call(o)));
t('method', () => show({ name: 'm', f() { return eval('this'); } }.f()));
t('getter', () => show({ name: 'g', get f() { return eval('this'); } }.f));
t('class method', () => { class C { constructor() { this.name = 'c'; } m() { return eval('this'); } } return show(new C().m()); });
t('static block', () => { let r; class S { static { r = eval('this'); } } return r === S; });
t('field initializer', () => { class F { name = 'f'; x = eval('this'); } const f = new F(); return f.x === f; });
t('derived before super', () => { class A {} class B extends A { constructor() { eval('this'); super(); } } new B(); return 'no error'; });
t('derived after super', () => { class A {} class B extends A { constructor() { super(); this.name = 'b'; this.r = eval('this'); } } const b = new B(); return b.r === b; });
t('derived arrow before super', () => { class A {} class B extends A { constructor() { const f = () => eval('this'); super(); this.r = f(); } } const b = new B(); return b.r === b; });
t('generator', () => show((function* () { yield eval('this'); }).call(o).next().value));
t('constructor', () => { function K() { this.name = 'k'; this.r = eval('this'); } const k = new K(); return k.r === k; });
t('with', () => show((function () { with ({ x: 1 }) { return eval('this'); } }).call(o)));
t('indirect sloppy', () => show((function () { return (0, eval)('this'); }).call(o)));
t('indirect strict code', () => show((function () { return (0, eval)('"use strict"; this'); }).call(o)));
t('indirect in strict function', () => show((function () { 'use strict'; return (0, eval)('this'); }).call(o)));
t('global eval', () => show(eval('this')));
t('global strict eval code', () => show(eval('"use strict"; this')));
t('new.target', () => { function N() { return eval('new.target') === N; } return new N() instanceof N || N.call(o); });
t('bound', () => show((function () { return eval('this'); }).bind(o)()));
t('call twice', () => { function f() { return eval('this'); } return show(f.call(o)) + ',' + show(f.call({ name: 'p' })) + ',' + show(f()); });
var pending = (async function () { return show(await (async function () { return eval('this'); }).call(o)); })().then((r) => out.push('async: ' + r));
pending.then(() => { globalThis.RESULT = out.join('\n'); });

// A direct `eval` can be in any part of a function. Each position runs an `eval` that reads a variable of the
// enclosing function, one that writes it, and one that declares a variable.
var out = [];
// `E` stands for the `eval`. Positions with `r =` store the result themselves. The others are expressions.
var positions = {
  plain: "E",
  nestedFunction: "(function () { return E; })()",
  arrow: "(() => E)()",
  arrowInArrow: "(() => () => E)()()",
  functionDefault: "(function (a = E) { return a; })()",
  arrowDefault: "((a = E) => a)()",
  generator: "(function* () { yield E; })().next().value",
  generatorDefault: "(function* (a = E) { yield a; })().next().value",
  asyncFunction: "r = undefined; (async function () { r = E; })()",
  asyncArrow: "r = undefined; (async () => { r = E; })()",
  asyncGenerator: "r = undefined; (async function* () { r = E; })().next()",
  objectMethod: "({ m() { return E; } }).m()",
  objectMethodDefault: "({ m(a = E) { return a; } }).m()",
  objectGetter: "({ get g() { return E; } }).g",
  objectSetter: "r = undefined; ({ set s(v) { r = E; } }).s = 1",
  objectGenerator: "({ *m() { yield E; } }).m().next().value",
  objectAsyncMethod: "r = undefined; ({ async m() { r = E; } }).m()",
  objectAsyncGenerator: "r = undefined; ({ async *m() { r = E; } }).m().next()",
  objectArrowInMethod: "({ m() { return (() => E)(); } }).m()",
  objectMethodInMethod: "({ m() { return { n() { return E; } }.n(); } }).m()",
  objectKey: "Object.values({ [String(E)]: 'v' }).join()",
  objectMethodKey: "Object.keys({ [String(E)]() {} }).join()",
  objectGetterKey: "Object.keys({ get [String(E)]() {} }).join()",
  objectSetterKey: "Object.keys({ set [String(E)](v) {} }).join()",
  objectGeneratorKey: "Object.keys({ *[String(E)]() {} }).join()",
  objectAsyncKey: "Object.keys({ async [String(E)]() {} }).join()",
  objectValue: "({ k: E }).k",
  objectSpread: "String({ ...{ k: E } }.k)",
  classMethod: "new (class { m() { return E; } })().m()",
  classMethodDefault: "new (class { m(a = E) { return a; } })().m()",
  classStaticMethod: "(class { static m() { return E; } }).m()",
  classPrivateMethod: "new (class { #m() { return E; } n() { return this.#m(); } })().n()",
  classStaticPrivateMethod: "(class { static #m() { return E; } static n() { return this.#m(); } }).n()",
  classGetter: "new (class { get g() { return E; } })().g",
  classSetter: "r = undefined; new (class { set s(v) { r = E; } })().s = 1",
  classGenerator: "new (class { *m() { yield E; } })().m().next().value",
  classAsyncMethod: "r = undefined; new (class { async m() { r = E; } })().m()",
  classField: "new (class { f = E; })().f",
  classArrowInField: "new (class { f = () => E; })().f()",
  classMethodInField: "new (class { f = { m() { return E; } }; })().f.m()",
  classStaticField: "(class { static f = E; }).f",
  classPrivateField: "new (class { #f = E; g() { return this.#f; } })().g()",
  classStaticPrivateField: "(class { static #f = E; static g() { return this.#f; } }).g()",
  classStaticBlock: "r = undefined; (class { static { r = E; } })",
  classArrowInStaticBlock: "r = undefined; (class { static { r = (() => E)(); } })",
  classStaticBlockInStaticBlock: "r = undefined; (class { static { (class { static { r = E; } }); } })",
  classConstructor: "new (class { constructor() { this.v = E; } })().v",
  classDerivedConstructor: "new (class extends Object { constructor() { super(); this.v = E; } })().v",
  classNamed: "new (class Named { m() { return typeof Named + E; } })().m()",
  classDeclaration: "r = undefined; class D { m() { return E; } } r = new D().m()",
  callArgument: "String(E)",
  spreadArgument: "String(...[E])",
  newArgument: "String(new String(E))",
  template: "`${E}`",
  taggedTemplate: "((s, v) => v)`${E}`",
  arrayElement: "[E][0]",
  arraySpread: "[...[E]][0]",
  conditional: "true ? E : 0",
  logical: "1 && E",
  nullish: "null ?? E",
  comma: "(0, E)",
  computedRead: "String({}[E])",
  optionalCall: "String?.(E)",
  optionalRead: "String({}?.[E])",
  unary: "typeof E",
  binary: "'' + E",
  destructuringDefault: "r = undefined; { let { q = E } = {}; r = q; }",
  destructuringKey: "r = undefined; { let { [String(E)]: q } = {}; r = String(q); }",
  destructuringAssignment: "r = undefined; [r = E] = []",
  arrayDestructuring: "r = undefined; { const [q = E] = []; r = q; }",
  parameterPattern: "(({ q = E }) => q)({})",
  restPattern: "((...[q = E]) => q)()",
  ifTest: "r = undefined; if (r = E) {}",
  block: "r = undefined; { let q = 1; { r = E; } }",
  forInit: "r = undefined; for (let q = E; ;) { r = q; break; }",
  forTest: "r = undefined; for (let q = 0; r = E, q < 1; q++) {}",
  forUpdate: "r = undefined; for (let q = 0; q < 1; q++, r = E) {}",
  forBody: "r = undefined; for (let q = 0; q < 1; q++) { r = E; }",
  forIn: "r = undefined; for (let q in { [E]: 1 }) { r = q; }",
  forInBody: "r = undefined; for (let q in { k: 1 }) { r = E; }",
  forOf: "r = undefined; for (let q of [E]) { r = q; }",
  forOfPattern: "r = undefined; for (let [q = E] of [[]]) { r = q; }",
  forOfBody: "r = undefined; for (let q of [1]) { r = E; }",
  whileTest: "r = undefined; while (r = E) { break; }",
  doWhile: "r = undefined; do { r = E; } while (0)",
  switchValue: "r = undefined; switch (E) { default: r = 'd'; }",
  switchCase: "r = undefined; switch (1) { case E: break; default: r = 'd'; }",
  switchBody: "r = undefined; switch (1) { case 1: let q; r = E; }",
  tryBlock: "r = undefined; try { r = E; } catch {}",
  catchBlock: "r = undefined; try { throw 1; } catch (e) { r = E; }",
  catchPattern: "r = undefined; try { throw {}; } catch ({ q = E }) { r = q; }",
  finallyBlock: "r = undefined; try {} finally { r = E; }",
  throwValue: "r = undefined; try { throw E; } catch (e) { r = e; }",
  labelled: "r = undefined; l: { r = E; break l; }",
  withObject: "r = undefined; with ({ k: E }) { r = k; }",
  withBody: "r = undefined; with ({ k: 1 }) { r = E; }",
  parenthesized: "((E))",
};
var evals = {
  read: "eval(\"x\")",
  write: "eval(\"x = 'written'\")",
};
// What an inner function captures decides which variables are in registers, and the positions of the others.
var captures = { none: "''", other: "other", both: "other + '/' + x" };
for (var name in positions) {
  for (var kind in evals) for (var captured in captures) {
    var text = positions[name].split("E").length === 2 ? positions[name].replace("E", () => evals[kind]) : "bad position";
    var body = text.startsWith("r = ") ? text : "r = " + text;
    // Closures read the variables before and after the `eval`, and the function runs twice.
    var source = "var x = 'x-value', other = 'other-value', r; var peek = () => " + captures[captured] + "; var before = peek(); "
      + body + "; return [before, r, x, other, peek()].join();";
    var result;
    try {
      var f = new Function(source);
      var first = f();
      result = first + (f() === first ? "" : " then " + f());
    } catch (e) {
      result = e.name;
    }
    out.push(name + " " + kind + " " + captured + ": " + result);
  }
}
// An `eval` in a class is strict, so it cannot declare variables outside of itself.
for (var name in positions) {
  if (/class/.test(positions[name])) continue;
  var body = positions[name].replace("E", () => "eval(\"var made = 1; 'k'\")");
  body = body.startsWith("r = ") ? body : "r = " + body;
  var source = "return function F(c) { var b = 1, r; var h = function () { return typeof made + b; }; if (c) { "
    + body + "; } return h; };";
  var result;
  try {
    var F = new Function(source)();
    result = F(1)() + "," + F(0)() + "," + F(1)() + "," + F(0)();
  } catch (e) {
    result = e.name;
  }
  out.push(name + " declare: " + result);
}
globalThis.RESULT = out.join("\n");

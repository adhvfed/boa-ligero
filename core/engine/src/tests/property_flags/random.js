// Runs random changes on objects and compares the objects with a list of what each property has to be.
var seed = 12345;
function random(n) { seed = (Math.imul(seed, 1103515245) + 12345) & 0x7fffffff; return (seed >> 8) % n; }
var names = ["a", "b", "c", "d", "e", "f", "g"];
// Each name has its own code for loads and stores, which many different objects reach.
var load = {}, store = {};
names.forEach((n) => {
  load[n] = new Function("o", "return o." + n + ";");
  store[n] = new Function("o", "v", "'use strict'; try { o." + n + " = v; return true; } catch (e) { return e instanceof TypeError ? false : e.name; }");
});
var getters = [0, 1, 2].map((i) => function () { return "got " + i; });
var prototypes = [Object.prototype, null, { p: 1 }, { p: 2 }];
var problems = [];
function check(o, model, prototype, extensible, what) {
  var sealed = !extensible && model.every((m) => !m.configurable), frozen = sealed && model.every((m) => m.get || !m.writable);
  if (Object.isExtensible(o) !== extensible || Object.isSealed(o) !== sealed || Object.isFrozen(o) !== frozen) problems.push(what + ": integrity");
  var keys = Reflect.ownKeys(o).join(), expected = model.map((m) => m.key).join();
  if (keys !== expected) problems.push(what + ": keys " + keys + ", expected " + expected);
  if (Object.keys(o).join() !== model.filter((m) => m.enumerable).map((m) => m.key).join()) problems.push(what + ": enumerable keys");
  if (Object.getPrototypeOf(o) !== prototype) problems.push(what + ": prototype");
  for (var m of model) {
    var d = Object.getOwnPropertyDescriptor(o, m.key) || {};
    if (d.enumerable !== m.enumerable || d.configurable !== m.configurable || d.get !== m.get || d.writable !== m.writable || d.value !== m.value)
      problems.push(what + ": " + m.key + " is " + JSON.stringify(d) + ", expected " + JSON.stringify(m));
    if (load[m.key](o) !== (m.get ? m.get() : m.value)) problems.push(what + ": load of " + m.key);
  }
}
function run(round, steps) {
  var o = {}, model = [], prototype = Object.prototype, extensible = true, history = [];
  for (var step = 0; step < steps && problems.length < 3; step++) {
    var key = names[random(names.length)], at = model.findIndex((m) => m.key === key), m = model[at];
    var value = random(1000), enumerable = !random(2), configurable = !!random(5), writable = !!random(3);
    switch (random(10)) {
      case 0: case 1:
        history.push("store " + key);
        var stored = store[key](o, value), allowed = m ? !m.get && m.writable : extensible;
        if (stored !== allowed) problems.push(history.join("; ") + ": store returned " + stored);
        if (!m && allowed) model.push({ key, value, writable: true, enumerable: true, configurable: true, get: undefined });
        else if (allowed) m.value = value;
        break;
      case 2: case 3:
        history.push("delete " + key);
        var deleted = Reflect.deleteProperty(o, key);
        if (deleted !== (!m || m.configurable)) problems.push(history.join("; ") + ": delete returned " + deleted);
        if (m && m.configurable) model.splice(at, 1);
        break;
      case 4: case 5:
        if (m ? !m.configurable : !extensible) break;
        history.push("data " + key + " " + writable + enumerable + configurable);
        Object.defineProperty(o, key, { value, writable, enumerable, configurable });
        if (!m) model.push(m = { key });
        Object.assign(m, { value, writable, enumerable, configurable, get: undefined });
        break;
      case 6:
        if (m ? !m.configurable : !extensible) break;
        history.push("accessor " + key + " " + enumerable + configurable);
        var get = getters[random(3)];
        Object.defineProperty(o, key, { get, enumerable, configurable });
        if (!m) model.push(m = { key });
        Object.assign(m, { value: undefined, writable: undefined, enumerable, configurable, get });
        break;
      case 7:
        if (random(3)) break;
        var next = prototypes[random(prototypes.length)];
        history.push("prototype");
        var changed = Reflect.setPrototypeOf(o, next);
        if (changed !== (extensible || next === prototype)) problems.push(history.join("; ") + ": setPrototypeOf returned " + changed);
        if (changed) prototype = next;
        break;
      case 8:
        // Rare, so that most rounds keep changing the object afterwards.
        if (random(steps < 100 ? 3 : 400)) break;
        var level = ["freeze", "seal", "preventExtensions"][random(3)];
        history.push(level);
        Object[level](o);
        extensible = false;
        if (level !== "preventExtensions") for (var each of model) {
          each.configurable = false;
          if (level === "freeze" && !each.get) each.writable = false;
        }
        break;
      case 9:
        if (!m || !m.configurable || m.get || random(2)) break;
        // A change of one flag of a data property, through a descriptor that names only that flag.
        var flag = ["writable", "enumerable", "configurable"][random(3)];
        history.push("flag " + key + " " + flag);
        Object.defineProperty(o, key, { [flag]: !m[flag] });
        m[flag] = !m[flag];
        break;
    }
    if (steps < 100 || step % 50 === 0) check(o, model, prototype, extensible, "round " + round + " after " + history.slice(-12).join("; "));
  }
  check(o, model, prototype, extensible, "end of round " + round);
}
for (var round = 0; round < ROUNDS; round++) run(round, 25);
// Long enough for the object to get a shape of its own.
for (var round = 0; round < 3; round++) run("long " + round, 4000);
globalThis.RESULT = problems.length ? problems.slice(0, 3).join("\n") : "no problems";

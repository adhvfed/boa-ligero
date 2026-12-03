// Additions of new properties through the cached layout change of a write site, while the
// prototype chain of the receivers gains setters and read-only properties at each depth.
// Each line is compared with what Node prints.
var out = [];
function line() {
  out.push(Array.prototype.join.call(arguments, " "));
}
function describe(o) {
  var own = Object.getOwnPropertyNames(o).map(function (key) {
    return key + "=" + String(o[key]);
  });
  return "{" + own.join(";") + "}";
}

// Constructors at three depths of prototypes. Each adds `a` and `b`.
function Base() {}
function Middle() {}
Middle.prototype = new Base();
function Leaf(a, b) {
  this.a = a;
  this.b = b;
}
Leaf.prototype = new Middle();
function addStrict(o, v) {
  "use strict";
  o.a = v;
  o.b = v + 1;
  return o;
}
function addSloppy(o, v) {
  o.a = v;
  o.b = v + 1;
  return o;
}
function run(name) {
  var results = [];
  for (var round = 0; round < 3; round++) {
    var made;
    try {
      made = describe(new Leaf(round, "b" + round));
    } catch (error) {
      made = error.constructor.name;
    }
    var strict;
    try {
      strict = describe(addStrict(Object.create(Leaf.prototype), round));
    } catch (error) {
      strict = error.constructor.name;
    }
    var sloppy = describe(addSloppy(Object.create(Leaf.prototype), round));
    results.push([made, strict, sloppy].join(" "));
  }
  line(name, results.join(" | "));
}
run("plain");

var seen = [];
Object.defineProperty(Base.prototype, "a", {
  set: function (v) {
    seen.push("base setter " + v);
  },
  configurable: true,
});
run("setter on the third prototype");
line("setter saw", seen.join(","));
delete Base.prototype.a;
run("setter removed");

Object.defineProperty(Object.prototype, "b", {
  value: "read-only",
  writable: false,
  configurable: true,
});
run("read-only on Object.prototype");
delete Object.prototype.b;
run("read-only removed");

Object.defineProperty(Middle.prototype, "a", {
  get: function () {
    return "getter only";
  },
  configurable: true,
});
run("getter without setter on the second prototype");
delete Middle.prototype.a;

Object.defineProperty(Leaf.prototype, "b", { value: "data", writable: true, configurable: true });
run("writable data on the first prototype");
Object.defineProperty(Leaf.prototype, "b", { writable: false });
run("then read-only");
delete Leaf.prototype.b;

// The prototype of a prototype is replaced, first by a proxy and then by an ordinary object.
var traps = [];
var proxy = new Proxy(
  {},
  {
    set: function (target, key, value, receiver) {
      traps.push("set " + String(key));
      return Reflect.set(target, key, value, receiver);
    },
    getOwnPropertyDescriptor: function (target, key) {
      traps.push("own " + String(key));
      return Reflect.getOwnPropertyDescriptor(target, key);
    },
  },
);
Object.setPrototypeOf(Base.prototype, proxy);
run("proxy above the chain");
line("traps", traps.length > 0);
Object.setPrototypeOf(Base.prototype, {
  set b(v) {
    traps.push("late setter " + v);
  },
});
run("setter above the chain");
Object.setPrototypeOf(Base.prototype, Object.prototype);
run("chain restored");

// Receivers that cannot gain properties.
function addTo(o) {
  o.added = 1;
  return Object.isFrozen(o) + ":" + String(o.added);
}
function addToStrict(o) {
  "use strict";
  o.added = 1;
  return String(o.added);
}
var receivers = [];
for (var k = 0; k < 6; k++) receivers.push({ k: k });
for (var k = 0; k < 3; k++) receivers.map(function (o) {
  return addTo({ k: o.k });
});
Object.freeze(receivers[1]);
Object.preventExtensions(receivers[2]);
Object.seal(receivers[3]);
line("receivers", receivers.map(addTo).join(","));
line(
  "strict receivers",
  receivers
    .map(function (o) {
      try {
        return addToStrict(o);
      } catch (error) {
        return error.constructor.name;
      }
    })
    .join(","),
);

// The global object and arrays as receivers.
function addLength(o) {
  o.length = 2;
  o.extra = 3;
  return [o.length, o.extra].join(":");
}
line("arrays", [addLength([1, 2, 3]), addLength({}), addLength([1, 2, 3]), addLength({})].join(","));
function addGlobal(o, v) {
  o.someGlobal = v;
  return typeof someGlobal;
}
line("global", addGlobal({}, 1), addGlobal(globalThis, 2), addGlobal({}, 3), globalThis.someGlobal);

out.join("\n");

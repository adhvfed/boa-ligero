// `instanceof` with constructors whose `prototype`, own `Symbol.hasInstance` and own prototype
// change after warm-up, and with operands that are not ordinary. Each line is compared with
// what Node prints. Every check runs several times, so that later runs use the caches.
var out = [];
function line() {
  out.push(Array.prototype.join.call(arguments, " "));
}
function check(name, value, target) {
  var results = [];
  for (var round = 0; round < 3; round++) {
    try {
      results.push(String(value instanceof target));
    } catch (error) {
      results.push(error.constructor.name);
    }
  }
  line(name, results.join(","));
}

function A() {}
function B() {}
B.prototype = new A();
function C() {}
C.prototype = new B();
var a = new A(),
  b = new B(),
  c = new C(),
  plain = {};
function all(label) {
  check(label + " c/A", c, A);
  check(label + " c/B", c, B);
  check(label + " c/C", c, C);
  check(label + " a/C", a, C);
  check(label + " plain/A", plain, A);
  check(label + " number/A", 1, A);
  check(label + " null/A", null, A);
}
all("start");

// The `prototype` property is replaced, by an object and by a primitive.
var oldPrototype = B.prototype;
B.prototype = {};
all("B.prototype replaced");
B.prototype = 5;
all("B.prototype primitive");
B.prototype = oldPrototype;
all("B.prototype restored");

// The prototype of an instance changes.
Object.setPrototypeOf(c, Object.prototype);
all("c detached");
Object.setPrototypeOf(c, C.prototype);

// `Symbol.hasInstance` appears on a constructor, on the prototype of a constructor, and on a
// class that another class extends.
Object.defineProperty(A, Symbol.hasInstance, {
  value: function (v) {
    return v === plain;
  },
  configurable: true,
});
all("own hasInstance on A");
delete A[Symbol.hasInstance];
all("own hasInstance removed");
var withHasInstance = Object.create(Function.prototype, {
  [Symbol.hasInstance]: {
    value: function () {
      return "truthy";
    },
  },
});
Object.setPrototypeOf(C, withHasInstance);
all("C with another prototype");
Object.setPrototypeOf(C, Function.prototype);
all("C prototype restored");
// The built-in is neither writable nor configurable, so these change nothing.
Function.prototype[Symbol.hasInstance] = function () {
  return true;
};
try {
  Object.defineProperty(Function.prototype, Symbol.hasInstance, { value: function () {} });
} catch (error) {
  line("redefine built-in", error.constructor.name);
}
all("after writing the built-in");

class Base {}
class Derived extends Base {}
var derived = new Derived();
check("class", derived, Base);
check("subclass", derived, Derived);
Object.defineProperty(Base, Symbol.hasInstance, {
  value: function () {
    return false;
  },
});
check("subclass, static hasInstance on base", derived, Derived);
check("class, static hasInstance", derived, Base);

// Operands that are not ordinary functions or objects.
var Bound = C.bind(null);
check("bound", c, Bound);
check("bound of bound", c, Bound.bind(null));
var proxyTarget = new Proxy(C, {});
check("proxy constructor", c, proxyTarget);
var trapped = new Proxy(C, {
  get: function (target, key) {
    if (key === "prototype") return A.prototype;
    return target[key];
  },
});
check("proxy with prototype trap", a, trapped);
check("proxy instance", new Proxy(c, {}), C);
check(
  "proxy instance with getPrototypeOf",
  new Proxy(
    {},
    {
      getPrototypeOf: function () {
        return C.prototype;
      },
    },
  ),
  C,
);
check("arrow", c, () => {});
check("plain object", c, {});
check("number", c, 1);
check("Math.max", c, Math.max);
check("Object", c, Object);
check("Function", C, Function);
check("string", "text", String);
check("String object", new String("text"), String);

// Many constructors at one site.
var constructors = [];
var instances = [];
for (var k = 0; k < 12; k++) {
  var F = function () {};
  F.prototype = { k: k };
  constructors.push(F);
  instances.push(new F());
}
var matrix = [];
for (var round = 0; round < 3; round++) {
  var row = 0;
  for (var i = 0; i < 12; i++) {
    for (var j = 0; j < 12; j++) {
      if (instances[i] instanceof constructors[j]) row += i == j ? 1 : 100;
    }
  }
  matrix.push(row);
}
line("many constructors", matrix.join(","));

out.join("\n");

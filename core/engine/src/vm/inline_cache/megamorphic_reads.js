// Reads and writes at sites that see more layouts than the inline cache holds, while the
// layouts, the prototypes and the attributes of the properties change. Each line is compared
// with what Node prints.
var out = [];
function line() {
  out.push(Array.prototype.join.call(arguments, " "));
}

// Classes as the Prototype library makes them: one factory, so every constructor shares one code
// block, and its `this.initialize` site sees one layout per class.
var Class = {
  create: function () {
    return function () {
      this.initialize.apply(this, arguments);
    };
  },
};
var classes = [];
for (var k = 0; k < 14; k++) {
  var C = Class.create();
  C.prototype = {
    initialize: function (a, b) {
      this.a = a;
      this.b = b;
    },
    kind: "class" + k,
  };
  C.prototype["only" + k] = k;
  classes.push(C);
}
function build(round) {
  var parts = [];
  for (var k = 0; k < classes.length; k++) {
    var o = new classes[k](k, round);
    parts.push(o.a + "/" + o.b + "/" + o.kind);
  }
  return parts.join(",");
}
for (var round = 0; round < 3; round++) line("build", build(round));

// A class gets a new `initialize` in place, then a getter in place of the data property.
classes[3].prototype.initialize = function (a) {
  this.a = "replaced" + a;
};
line("replaced", build(3));
Object.defineProperty(classes[4].prototype, "initialize", {
  get: function () {
    return function (a, b) {
      this.a = "getter" + a;
      this.b = b;
    };
  },
  configurable: true,
});
line("getter", build(4));
// The prototype of a class is replaced, and another one changes its prototype.
classes[5].prototype = {
  initialize: function (a) {
    this.a = "new prototype " + a;
  },
  kind: "five",
};
Object.setPrototypeOf(classes[6].prototype, {
  get kind() {
    return "inherited getter";
  },
});
delete classes[6].prototype.kind;
line("prototypes", build(5));
// `initialize` is deleted from one class, so its constructor throws.
delete classes[7].prototype.initialize;
try {
  build(6);
} catch (error) {
  line("deleted", error instanceof TypeError);
}
classes[7].prototype.initialize = function () {};
line("restored", build(7));

// Function.prototype.apply is replaced, and restored.
var apply = Function.prototype.apply;
Function.prototype.apply = function (receiver, list) {
  receiver.a = "own apply " + list.length;
};
line("own apply", build(8));
Function.prototype.apply = apply;
line("apply restored", build(9));

// A read site with many layouts.
function readX(o) {
  return o.x;
}
var objects = [];
for (var k = 0; k < 20; k++) {
  var o = k % 3 == 0 ? Object.create({ x: "proto" + k }) : { x: k };
  o["key" + k] = k;
  objects.push(o);
}
function readAll() {
  return objects.map(readX).join(",");
}
line("reads", readAll(), readAll());
// Shadow an inherited property, delete an own one, and turn one into a getter.
objects[0].x = "shadow";
delete objects[1].x;
Object.defineProperty(objects[2], "x", {
  get: function () {
    return "getter";
  },
});
Object.getPrototypeOf(objects[3]).x = "changed";
line("changed", readAll(), readAll());
Object.setPrototypeOf(objects[6], { x: "swapped" });
Object.setPrototypeOf(objects[9], null);
line("swapped", readAll(), readAll());

// A write site with many layouts.
function writeX(o, v) {
  o.x = v;
}
function writeAll(v) {
  for (var k = 0; k < objects.length; k++) {
    try {
      writeX(objects[k], v + k);
    } catch (error) {
      line("write threw", k, error.constructor.name);
    }
  }
  return readAll();
}
line("writes", writeAll("w"), writeAll("v"));
Object.freeze(objects[4]);
Object.defineProperty(objects[5], "x", { writable: false });
Object.defineProperty(objects[7], "x", {
  set: function (v) {
    this.y = "set " + v;
  },
  get: function () {
    return this.y;
  },
});
line("locked", writeAll("u"), writeAll("t"));
function writeStrict(o, v) {
  "use strict";
  o.x = v;
}
for (var k = 8; k < objects.length; k++) writeStrict(objects[k], "s" + k);
[4, 5, 7, 8].forEach(function (k) {
  try {
    writeStrict(objects[k], "strict");
    line("strict write", k, "did not throw", String(objects[k].x));
  } catch (error) {
    line("strict write", k, error.constructor.name);
  }
});
// A setter on the prototype of objects that do not have `x` yet.
var setterProto = {
  set x(v) {
    this.seen = "proto setter " + v;
  },
};
var fresh = [];
for (var k = 0; k < 8; k++) {
  var o = Object.create(k % 2 ? setterProto : {});
  o["fresh" + k] = k;
  fresh.push(o);
}
for (var k = 0; k < fresh.length; k++) writeX(fresh[k], k);
line(
  "setter",
  fresh
    .map(function (o) {
      return String(o.x) + ":" + String(o.seen);
    })
    .join(","),
);

out.join("\n");

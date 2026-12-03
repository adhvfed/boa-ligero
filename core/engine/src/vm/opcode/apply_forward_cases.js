// Wrappers that forward their `arguments` with `apply`, to many kinds of targets. Each line is
// compared with what Node prints. Every case runs several times, so that the wrappers install
// their plans and later calls take the fast paths.
var out = [];
function line() {
  out.push(Array.prototype.join.call(arguments, " "));
}
function repeat(name, run) {
  var results = [];
  for (var round = 0; round < 4; round++) {
    try {
      results.push(String(run(round)));
    } catch (error) {
      results.push(error.constructor.name);
    }
  }
  line(name, results.join(" | "));
}

function sloppyTarget() {
  return [this === globalThis, typeof this, arguments.length, arguments[0], arguments[2]].join(",");
}
function strictTarget() {
  "use strict";
  return [this === undefined, typeof this, arguments.length, arguments[1]].join(",");
}
function forwardSloppy() {
  return sloppyTarget.apply(this, arguments);
}
function forwardStrict() {
  return strictTarget.apply(this, arguments);
}
function forwardStrictWrapper() {
  "use strict";
  return strictTarget.apply(this, arguments);
}
repeat("sloppy, no arguments", function () {
  return forwardSloppy();
});
repeat("sloppy, more arguments", function (round) {
  return forwardSloppy(round, 2, 3, 4, 5);
});
repeat("strict, as a method", function (round) {
  return forwardStrict.call({ round: round }, round, "b");
});
repeat("strict wrapper, primitive receiver", function (round) {
  return forwardStrictWrapper.call(round, "x", "y");
});
repeat("sloppy wrapper, primitive receiver", function (round) {
  return forwardSloppy.call(round, "x");
});

// The callee changes its own arguments object and its parameters.
function changes(a, b) {
  arguments[0] = "changed";
  b = "param";
  return [a, arguments[1], arguments.length].join(",");
}
function forwardChanges() {
  var result = changes.apply(this, arguments);
  return result;
}
repeat("callee changes arguments", function (round) {
  return forwardChanges(round, round + 1, round + 2);
});

// Targets that are not plain functions.
function forwardTo(target) {
  return function () {
    return target.apply(this, arguments);
  };
}
var bound = forwardTo(
  function (a, b) {
    return [this.tag, a, b].join(",");
  }.bind({ tag: "bound" }, "first"),
);
repeat("bound target", function (round) {
  return bound(round);
});
var native = forwardTo(Math.max);
repeat("native target", function (round) {
  return native(round, 7, -1);
});
var proxied = forwardTo(
  new Proxy(
    function () {
      return arguments.length;
    },
    {
      apply: function (target, receiver, list) {
        return "proxy " + list.join("+");
      },
    },
  ),
);
repeat("proxy target", function (round) {
  return proxied(round, round);
});
var arrow = forwardTo(function () {
  return (() => typeof this + arguments.length)();
});
repeat("arrow inside target", function (round) {
  return arrow.call({}, round);
});
var generator = forwardTo(function* () {
  yield arguments.length;
  yield this.tag;
});
repeat("generator target", function (round) {
  return Array.from(generator.call({ tag: "gen" }, round, round)).join(",");
});
var asyncTarget = forwardTo(async function () {
  return arguments.length;
});
repeat("async target", function (round) {
  return asyncTarget(round) instanceof Promise;
});
class Shape {
  constructor() {
    this.made = true;
  }
}
var classTarget = forwardTo(Shape);
repeat("class constructor target", function (round) {
  return classTarget(round);
});
var thrower = forwardTo(function (a) {
  if (a % 2) throw new RangeError("odd");
  return "even " + a;
});
repeat("throwing target", function (round) {
  return thrower(round);
});
var newTarget = forwardTo(function () {
  return String(new.target);
});
repeat("new.target in the target", function (round) {
  return newTarget(round);
});

// `Function.prototype.apply` is replaced, and later restored.
var apply = Function.prototype.apply;
repeat("replaced apply", function (round) {
  if (round == 1) {
    Function.prototype.apply = function (receiver, list) {
      return "own apply " + list.length + " " + Object.prototype.toString.call(list);
    };
  }
  if (round == 3) Function.prototype.apply = apply;
  return forwardSloppy(round, round);
});
// `apply` is shadowed on one target.
function shadowed() {
  return "shadowed target";
}
var shadowedForward = forwardTo(shadowed);
repeat("shadowed apply", function (round) {
  if (round == 2) shadowed.apply = function () {
    return "own property";
  };
  return shadowedForward(round);
});

// Constructors as the Prototype library makes them.
var Class = {
  create: function () {
    return function () {
      this.initialize.apply(this, arguments);
    };
  },
};
var Point = Class.create();
Point.prototype = {
  initialize: function (x, y) {
    this.x = x ? x : 0;
    this.y = y;
    this.target = String(new.target);
    this.count = arguments.length;
  },
};
var Returns = Class.create();
Returns.prototype = {
  initialize: function (x) {
    this.x = x;
    return { other: true };
  },
};
var Throws = Class.create();
Throws.prototype = {
  initialize: function (x) {
    if (x > 1) throw new TypeError("too big");
    this.x = x;
  },
};
var Getter = Class.create();
Object.defineProperty(Getter.prototype, "initialize", {
  get: function () {
    return function (x) {
      this.fromGetter = x;
    };
  },
});
repeat("Prototype classes", function (round) {
  var p = new Point(round, round + 1, "extra");
  var r = new Returns(round);
  var g = new Getter(round);
  var result = [p.x, p.y, p.target, p.count, r.x, r.other, g.fromGetter];
  try {
    result.push(new Throws(round).x);
  } catch (error) {
    result.push(error.constructor.name);
  }
  return result.join(",");
});
// A class changes its `initialize`, its prototype and its layout after warm-up.
repeat("changed classes", function (round) {
  if (round == 1) Point.prototype.initialize = function (x) {
    this.x = "replaced " + x;
  };
  if (round == 2) Point.prototype = { initialize: function () { this.x = "new prototype"; } };
  if (round == 3) Object.freeze(Point.prototype);
  var p = new Point(round);
  return [p.x, Object.getPrototypeOf(p) === Point.prototype].join(",");
});

// Targets in a variable of an enclosing function.
var captured = (function () {
  var target = function () {
    return "first " + arguments.length;
  };
  function forward() {
    return target.apply(this, arguments);
  }
  return {
    forward: forward,
    set: function (f) {
      target = f;
    },
  };
})();
repeat("captured target", function (round) {
  if (round == 2) captured.set(function (a) {
    return "second " + a;
  });
  return captured.forward(round, round);
});
repeat("binding before its declaration", function (round) {
  function forward() {
    return target.apply(this, arguments);
  }
  var result = [];
  for (var i = 0; i < 3; i++) {
    try {
      result.push(forward(i));
    } catch (error) {
      result.push(error.constructor.name);
    }
  }
  let target = function (a) {
    return "late " + a + " " + round;
  };
  for (var i = 0; i < 3; i++) result.push(forward(i));
  return result.join(",");
});
repeat("target inside with", function (round) {
  var target = function () {
    return "outer";
  };
  var scope = {
    target: function () {
      return "with " + arguments.length;
    },
  };
  with (scope) {
    var forward = function () {
      return target.apply(this, arguments);
    };
  }
  var result = [forward(1), forward(1, 2)];
  delete scope.target;
  result.push(forward(1), forward(1, 2, 3));
  return result.join(",");
});
repeat("target shadowed by eval", function (round) {
  var target = function () {
    return "outer";
  };
  function middle(code) {
    eval(code);
    return function () {
      return target.apply(this, arguments);
    };
  }
  var plain = middle("");
  var shadowed = middle("var target = function () { return 'from eval ' + arguments.length; }");
  return [plain(), plain(1), shadowed(), shadowed(1, 2)].join(",");
});

// Wrappers that call each other.
function even(n) {
  return n == 0 ? "even" : oddForward(n - 1);
}
function odd(n) {
  return n == 0 ? "odd" : evenForward(n - 1);
}
function evenForward() {
  return even.apply(this, arguments);
}
function oddForward() {
  return odd.apply(this, arguments);
}
repeat("mutual recursion", function (round) {
  return evenForward(200 + round);
});

out.join("\n");

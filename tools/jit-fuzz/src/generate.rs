//! Writes one JavaScript program for a seed.
//!
//! A program has helper functions, a class, functions with a loop of
//! arithmetic alone, and a `main` with hot loops. Every loop has a fixed count
//! and no statement writes a loop counter, so every program ends. Functions
//! call only functions written before them.
//!
//! The program prints through `log`, and its value is everything it printed.
//! That text is what the two engines must agree on.
//!
//! Number variables, the fields `a`, `b` and `c`, and array elements never
//! hold a string or an object. With one of those, `x = x + x` in a loop
//! doubles a string on every pass and the program does not end in useful
//! time. They do change between integers, doubles, `undefined`, `null` and
//! booleans, which is what makes compiled code leave for the interpreter.
//! Strings and objects go to `mix`, `typeof`, comparisons and `log`.

#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    reason = "each arm of a match is one kind of program text, and the arms read best side by side"
)]

use std::fmt::Write as _;

/// A small random number generator with a fixed sequence per seed.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// A number below `bound`.
    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % bound as u64).expect("the bound is a usize")
    }

    /// True `percent` times in a hundred.
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<'a>(&mut self, choices: &[&'a str]) -> &'a str {
        choices[self.below(choices.len())]
    }
}

/// The names a function body can read and write.
#[derive(Clone)]
struct Scope {
    /// Variables that mostly hold numbers.
    numbers: Vec<String>,
    /// Variables that hold objects with the fields `a`, `b` and `c`.
    objects: Vec<String>,
    /// Variables that hold arrays.
    arrays: Vec<String>,
    /// Variables that hold strings.
    strings: Vec<String>,
    /// Loop counters. Statements read them and never write them.
    counters: Vec<String>,
    /// How many helper functions the body can call.
    callable: usize,
    /// Whether `break` and `continue` have a loop to act on.
    in_loop: bool,
}

/// The prelude every program starts with.
const PRELUDE: &str = r#"var out = [];
function show(v) {
  if (typeof v === "number") return Object.is(v, -0) ? "-0" : String(v);
  if (typeof v === "string") return JSON.stringify(v);
  if (typeof v === "function") return "function";
  if (typeof v === "object" && v !== null) {
    try { return JSON.stringify(v); } catch (e) { return "object"; }
  }
  return String(v);
}
function log(v) { out.push(typeof v + " " + show(v)); }
function mix(h, v) {
  h = (h * 31) | 0;
  if (typeof v === "number") {
    if (v !== v) return (h + 7) | 0;
    if (v === 0) return (h + (1 / v < 0 ? 3 : 5)) | 0;
    return (h + (v | 0) + ((v * 1000) | 0)) | 0;
  }
  if (typeof v === "string") return (h + v.length * 37 + (v.length ? v.charCodeAt(0) : 0)) | 0;
  if (typeof v === "boolean") return (h + (v ? 11 : 13)) | 0;
  if (v === undefined) return (h + 17) | 0;
  if (v === null) return (h + 19) | 0;
  if (typeof v === "function") return (h + 23) | 0;
  if (Array.isArray(v)) return (h + 29 + v.length) | 0;
  return (h + 31) | 0;
}
class Point {
  constructor(a, b) { this.a = a; this.b = b; this.c = 0; }
  get sum() { return this.a + this.b; }
  set first(v) { this.a = v; }
  scale(k) { this.a = this.a * k; this.b = this.b * k; return this; }
  dot(other) { return this.a * other.a + this.b * other.b; }
  static of(a) { return new Point(a, a); }
}
class Point3 extends Point {
  constructor(a, b, c) { super(a, b); this.c = c; }
  get sum() { return super.sum + this.c; }
  dot(other) { return super.dot(other) + this.c * (other.c | 0); }
}
"#;

const INTEGERS: &[&str] = &[
    "0",
    "1",
    "2",
    "3",
    "7",
    "-1",
    "-7",
    "16",
    "31",
    "32",
    "255",
    "256",
    "1000",
    "65535",
    "65536",
    "1073741823",
    "1073741824",
    "2147483647",
    "-2147483648",
    "2147483648",
    "4294967295",
];
const DOUBLES: &[&str] = &[
    "0.5",
    "-0.5",
    "1.5",
    "-0",
    "0.1",
    "1e21",
    "1e-7",
    "NaN",
    "Infinity",
    "-Infinity",
    "9007199254740991",
    "4294967296.5",
    "2147483647.5",
    "-2147483648.5",
];
const STRINGS: &[&str] = &[
    "\"\"",
    "\"a\"",
    "\"ab\"",
    "\"12\"",
    "\"-3\"",
    "\"x1\"",
    "\"length\"",
    "\"\\u00e5\"",
    "\"0x10\"",
];
const FIELDS: &[&str] = &["a", "b", "c"];

pub(crate) struct Generator {
    random: Random,
    text: String,
    indent: usize,
    /// How many nested expressions an expression can still hold.
    depth: usize,
    fresh: usize,
    /// How many calls of helper functions the current body can still hold.
    /// The limit keeps the work of one program small: a helper calls helpers
    /// that call helpers.
    calls_left: usize,
}

impl Generator {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            random: Random(seed),
            text: String::new(),
            indent: 0,
            depth: 0,
            fresh: 0,
            calls_left: 0,
        }
    }

    fn line(&mut self, text: &str) {
        for _ in 0..self.indent {
            self.text.push_str("  ");
        }
        self.text.push_str(text);
        self.text.push('\n');
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.fresh += 1;
        format!("{prefix}{}", self.fresh)
    }

    fn number_literal(&mut self) -> String {
        if self.random.chance(75) {
            self.random.pick(INTEGERS).to_owned()
        } else {
            self.random.pick(DOUBLES).to_owned()
        }
    }

    fn small_integer(&mut self) -> String {
        self.random.below(40).to_string()
    }

    /// An expression that is a number most of the time.
    fn number(&mut self, scope: &Scope) -> String {
        if self.depth >= 3 {
            return self.number_leaf(scope);
        }
        self.depth += 1;
        let text = match self.random.below(30) {
            0..=6 => self.number_leaf(scope),
            7..=13 => {
                let operator = self.random.pick(&[
                    "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", ">>>", "+", "-", "*",
                ]);
                let left = self.number(scope);
                let right = self.number(scope);
                format!("({left} {operator} {right})")
            }
            14 => format!("({} | 0)", self.number(scope)),
            15 => format!("({} >>> 0)", self.number(scope)),
            16 => {
                let operator = self.random.pick(&["-", "~", "+"]);
                format!("({operator}{})", self.number(scope))
            }
            17 => {
                let function = self.random.pick(&[
                    "Math.abs",
                    "Math.floor",
                    "Math.ceil",
                    "Math.sqrt",
                    "Math.trunc",
                    "Math.round",
                    "Math.sign",
                    "Math.fround",
                    "Math.clz32",
                ]);
                format!("{function}({})", self.number(scope))
            }
            18 => {
                let function = self
                    .random
                    .pick(&["Math.min", "Math.max", "Math.imul", "Math.pow"]);
                let left = self.number(scope);
                let right = self.number(scope);
                format!("{function}({left}, {right})")
            }
            19 => {
                let condition = self.condition(scope);
                let left = self.number(scope);
                let right = self.number(scope);
                format!("({condition} ? {left} : {right})")
            }
            20 | 21 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let field = self.random.pick(FIELDS);
                if self.random.chance(15) {
                    format!("{object}.sum")
                } else {
                    format!("{object}.{field}")
                }
            }
            22 | 23 if !scope.arrays.is_empty() => {
                let array = self.pick_name(&scope.arrays);
                if self.random.chance(25) {
                    format!("{array}.length")
                } else {
                    let index = self.index(scope);
                    format!("{array}[{index}]")
                }
            }
            24 if !scope.strings.is_empty() => {
                let string = self.pick_name(&scope.strings);
                if self.random.chance(50) {
                    format!("{string}.length")
                } else {
                    let index = self.index(scope);
                    format!("{string}.charCodeAt({index})")
                }
            }
            25 | 26 if scope.callable > 0 && self.calls_left > 0 => self.call(scope),
            27 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let other = self.pick_name(&scope.objects);
                if self.random.chance(90) {
                    format!("({object} instanceof Point ? {object}.dot({other}) : 0)")
                } else {
                    format!("{object}.dot({other})")
                }
            }
            28 if !scope.numbers.is_empty() => {
                let name = self.pick_name(&scope.numbers);
                let operator = self.random.pick(&["++", "--"]);
                if self.random.chance(50) {
                    format!("({name}{operator})")
                } else {
                    format!("({operator}{name})")
                }
            }
            29 => match self.random.below(3) {
                0 => format!("Number({})", self.any(scope)),
                1 => {
                    let string = self.random.pick(STRINGS);
                    let operator = self.random.pick(&["-", "*", "/", "%", "&", "<<"]);
                    format!("({string} {operator} {})", self.number(scope))
                }
                _ => format!("({} + {}).length", self.string(scope), self.number(scope)),
            },
            _ => self.number_leaf(scope),
        };
        self.depth -= 1;
        text
    }

    /// A value that is not a number, a string or an object.
    fn other_primitive(&mut self) -> String {
        self.random
            .pick(&["undefined", "null", "true", "false", "NaN", "0.5", "-0"])
            .to_owned()
    }

    fn number_leaf(&mut self, scope: &Scope) -> String {
        let names = scope.numbers.len() + scope.counters.len();
        if names > 0 && self.random.chance(70) {
            let index = self.random.below(names);
            if index < scope.numbers.len() {
                scope.numbers[index].clone()
            } else {
                scope.counters[index - scope.numbers.len()].clone()
            }
        } else {
            self.number_literal()
        }
    }

    fn pick_name(&mut self, names: &[String]) -> String {
        names[self.random.below(names.len())].clone()
    }

    /// An array or string index. Most are in range.
    fn index(&mut self, scope: &Scope) -> String {
        match self.random.below(10) {
            0..=4 if !scope.counters.is_empty() => {
                let counter = self.pick_name(&scope.counters);
                format!("{counter} & 7")
            }
            5 | 6 => self.small_integer(),
            7 => "-1".to_owned(),
            8 => format!("({}) & 63", self.number(scope)),
            _ => self.random.below(4).to_string(),
        }
    }

    /// An expression used as a condition.
    fn condition(&mut self, scope: &Scope) -> String {
        if self.depth >= 3 {
            return format!("{} < {}", self.number_leaf(scope), self.number_leaf(scope));
        }
        self.depth += 1;
        let text = match self.random.below(14) {
            0..=6 => {
                let operator = self
                    .random
                    .pick(&["<", "<=", ">", ">=", "===", "!==", "==", "!=", "<", ">"]);
                let left = self.number(scope);
                let right = self.number(scope);
                format!("{left} {operator} {right}")
            }
            7 => {
                let operator = self.random.pick(&["&&", "||"]);
                let left = self.condition(scope);
                let right = self.condition(scope);
                format!("({left} {operator} {right})")
            }
            8 => format!("!({})", self.condition(scope)),
            9 => {
                let value = self.any(scope);
                let kind = self.random.pick(&[
                    "\"number\"",
                    "\"string\"",
                    "\"object\"",
                    "\"undefined\"",
                    "\"function\"",
                ]);
                format!("typeof {value} === {kind}")
            }
            10 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let class = self.random.pick(&["Point", "Point3", "Object", "Array"]);
                format!("{object} instanceof {class}")
            }
            11 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let field = self.random.pick(&["\"a\"", "\"c\"", "\"d\"", "\"sum\""]);
                format!("{field} in {object}")
            }
            12 if !scope.counters.is_empty() => {
                let counter = self.pick_name(&scope.counters);
                let modulus = self.random.pick(&["2", "3", "5", "16", "97"]);
                format!("{counter} % {modulus} === 0")
            }
            _ => self.any(scope),
        };
        self.depth -= 1;
        text
    }

    /// An expression of any type.
    fn any(&mut self, scope: &Scope) -> String {
        if self.depth >= 3 {
            return self.number_leaf(scope);
        }
        self.depth += 1;
        let text = match self.random.below(16) {
            0..=5 => self.number(scope),
            6 => self.string(scope),
            7 if !scope.objects.is_empty() => self.pick_name(&scope.objects),
            8 if !scope.arrays.is_empty() => self.pick_name(&scope.arrays),
            9 => self
                .random
                .pick(&["undefined", "null", "true", "false"])
                .to_owned(),
            10 => self.condition(scope),
            11 => self.object(scope),
            12 if !scope.arrays.is_empty() => {
                let array = self.pick_name(&scope.arrays);
                let index = self.index(scope);
                format!("{array}[{index}]")
            }
            13 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let key = self
                    .random
                    .pick(&["\"a\"", "\"b\"", "\"d\"", "\"sum\"", "\"scale\""]);
                format!("{object}[{key}]")
            }
            14 => {
                let left = self.any(scope);
                let right = self.any(scope);
                let operator = self.random.pick(&["??", "||", "&&", "+"]);
                format!("({left} {operator} {right})")
            }
            _ => self.number(scope),
        };
        self.depth -= 1;
        text
    }

    fn string(&mut self, scope: &Scope) -> String {
        if self.depth >= 3 {
            return self.random.pick(STRINGS).to_owned();
        }
        self.depth += 1;
        let text = match self.random.below(8) {
            0 | 1 => self.random.pick(STRINGS).to_owned(),
            2 | 3 if !scope.strings.is_empty() => self.pick_name(&scope.strings),
            4 => {
                let left = self.string(scope);
                let right = self.any(scope);
                format!("({left} + {right})")
            }
            5 => format!("String({})", self.number(scope)),
            6 => format!("`n${{{}}}`", self.number(scope)),
            7 if !scope.strings.is_empty() => {
                let string = self.pick_name(&scope.strings);
                let index = self.index(scope);
                if self.random.chance(50) {
                    format!("{string}.slice({index})")
                } else {
                    format!("{string}.charAt({index})")
                }
            }
            _ => self.random.pick(STRINGS).to_owned(),
        };
        self.depth -= 1;
        text
    }

    /// An expression that makes an object with the fields `a` and `b`.
    fn object(&mut self, scope: &Scope) -> String {
        let a = self.number(scope);
        let b = self.number(scope);
        match self.random.below(6) {
            0 | 1 => format!("{{ a: {a}, b: {b} }}"),
            2 => format!("{{ b: {b}, a: {a}, c: 1 }}"),
            3 => format!("new Point({a}, {b})"),
            4 => format!("new Point3({a}, {b}, 2)"),
            _ => format!("Point.of({a})"),
        }
    }

    /// A call of one helper function, with too few or too many arguments at
    /// times.
    fn call(&mut self, scope: &Scope) -> String {
        self.calls_left -= 1;
        let function = self.random.below(scope.callable);
        let count = match self.random.below(10) {
            0 => 0,
            1 => 1,
            2 => 4,
            _ => 3,
        };
        let mut arguments = Vec::new();
        for position in 0..count {
            let argument = match (position, self.random.below(10)) {
                (2, 0..=6) if !scope.objects.is_empty() => self.pick_name(&scope.objects),
                (2.., 9) => self.any(scope),
                (_, 8) => self.other_primitive(),
                _ => self.number(scope),
            };
            arguments.push(argument);
        }
        format!("f{function}({})", arguments.join(", "))
    }

    fn block(&mut self, scope: &Scope, statements: usize, nesting: usize) {
        for _ in 0..statements {
            self.statement(scope, nesting);
        }
    }

    fn statement(&mut self, scope: &Scope, nesting: usize) {
        self.depth = 0;
        match self.random.below(40) {
            0..=7 if !scope.numbers.is_empty() => {
                let name = self.pick_name(&scope.numbers);
                let operator = self.random.pick(&[
                    "=", "=", "=", "+=", "-=", "*=", "|=", "&=", "^=", "<<=", ">>=", ">>>=", "%=",
                ]);
                let value = self.number(scope);
                self.line(&format!("{name} {operator} {value};"));
            }
            8..=10 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let field = self.random.pick(FIELDS);
                let operator = self.random.pick(&["=", "=", "+=", "-=", "|="]);
                let value = self.number(scope);
                self.line(&format!("{object}.{field} {operator} {value};"));
            }
            11 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let value = self.object(scope);
                self.line(&format!("{object} = {value};"));
            }
            12 if !scope.objects.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let text = match self.random.below(5) {
                    0 => format!("{object}.d = {};", self.any(scope)),
                    1 => format!("delete {object}.b;"),
                    2 => format!("{object}.first = {};", self.number(scope)),
                    3 => format!(
                        "if ({object} instanceof Point) {object}.scale({});",
                        self.number(scope)
                    ),
                    _ => format!("{object}[{}] = {};", self.string(scope), self.number(scope)),
                };
                self.line(&text);
            }
            13..=15 if !scope.arrays.is_empty() => {
                let array = self.pick_name(&scope.arrays);
                // A number variable for the result of a callback, when the
                // scope has one.
                let result = (!scope.numbers.is_empty()).then(|| self.pick_name(&scope.numbers));
                let text = match (self.random.below(14), result) {
                    (8, _) => format!(
                        "{array} = {array}.map((x) => (x | 0) + {});",
                        self.number(scope)
                    ),
                    (9, _) => format!("{array}.sort((p, q) => p - q);"),
                    (10, Some(name)) => format!(
                        "{name} = {array}.filter((x) => x > {}).length;",
                        self.number(scope)
                    ),
                    (11, Some(name)) => {
                        format!("{array}.forEach((x) => {{ {name} = mix({name} | 0, x); }});")
                    }
                    (12, Some(name)) => format!(
                        "{name} = {array}.some((x) => x === {}) ? 1 : 2;",
                        self.number(scope)
                    ),
                    (13, Some(name)) => format!(
                        "try {{ {array}.forEach((x, at) => {{ if (at === {}) throw x; }}); }} catch (thrown) {{ {name} = mix({name} | 0, thrown); }}",
                        self.random.below(6)
                    ),
                    (0 | 1, _) => {
                        format!("{array}[{}] = {};", self.index(scope), self.number(scope))
                    }
                    (2, _) => format!(
                        "if ({array}.length < 64) {array}.push({});",
                        self.number(scope)
                    ),
                    (3, _) => format!("{array}.pop();"),
                    (4, _) => format!(
                        "{array} = [{}, {}, {}];",
                        self.number(scope),
                        self.number(scope),
                        self.other_primitive()
                    ),
                    (5, _) => format!(
                        "if ({array}.length < 64) {array}.length = {};",
                        self.random.below(12)
                    ),
                    (6, _) => format!("{array} = {array}.map((x) => {});", self.number(scope)),
                    _ => format!("{array}.reverse();"),
                };
                self.line(&text);
            }
            16 if !scope.strings.is_empty() => {
                let string = self.pick_name(&scope.strings);
                let value = self.string(scope);
                self.line(&format!(
                    "if ({string}.length < 40) {string} = {value}; else {string} = \"\";"
                ));
            }
            17..=20 => {
                let condition = self.condition(scope);
                self.line(&format!("if ({condition}) {{"));
                self.indent += 1;
                let count = 1 + self.random.below(2);
                self.block(scope, count, nesting);
                self.indent -= 1;
                if self.random.chance(40) {
                    self.line("} else {");
                    self.indent += 1;
                    self.block(scope, 1, nesting);
                    self.indent -= 1;
                }
                self.line("}");
            }
            21 | 22 if nesting > 0 => {
                let calls_left = self.calls_left.min(1);
                self.inner_loop(scope, nesting - 1);
                self.calls_left = self.calls_left.min(calls_left);
            }
            23 if nesting > 0 => {
                // A value that changes type on one iteration makes compiled
                // code leave for the interpreter.
                if let (Some(counter), false) =
                    (scope.counters.last().cloned(), scope.numbers.is_empty())
                {
                    let name = self.pick_name(&scope.numbers);
                    let at = self.random.pick(&["3", "70", "200", "300", "600"]);
                    let value = self.other_primitive();
                    self.line(&format!("if ({counter} === {at}) {name} = {value};"));
                }
            }
            24 | 25 => {
                let error = self.fresh("e");
                self.line("try {");
                self.indent += 1;
                let count = 1 + self.random.below(2);
                self.block(scope, count, nesting);
                if self.random.chance(50) {
                    let condition = self.condition(scope);
                    let value = self.any(scope);
                    self.line(&format!("if ({condition}) throw {value};"));
                }
                if self.random.chance(15) {
                    self.line("null.x;");
                }
                self.indent -= 1;
                self.line(&format!("}} catch ({error}) {{"));
                self.indent += 1;
                if !scope.numbers.is_empty() {
                    let name = self.pick_name(&scope.numbers);
                    self.line(&format!("{name} = mix({name} | 0, {error} instanceof Error ? {error}.name : {error});"));
                }
                self.indent -= 1;
                if self.random.chance(30) {
                    self.line("} finally {");
                    self.indent += 1;
                    self.block(scope, 1, nesting);
                    self.indent -= 1;
                }
                self.line("}");
            }
            26 if scope.in_loop => {
                let condition = self.condition(scope);
                let jump = self.random.pick(&["continue", "continue", "break"]);
                self.line(&format!("if ({condition}) {jump};"));
            }
            27 => {
                let value = self.number(scope);
                self.line(&format!("switch (({value}) & 3) {{"));
                self.indent += 1;
                for case in 0..3 {
                    self.line(&format!("case {case}:"));
                    self.indent += 1;
                    self.block(scope, 1, 0);
                    if self.random.chance(70) {
                        self.line("break;");
                    }
                    self.indent -= 1;
                }
                self.line("default:");
                self.indent += 1;
                self.block(scope, 1, 0);
                self.indent -= 1;
                self.indent -= 1;
                self.line("}");
            }
            28 | 29 if scope.callable > 0 && self.calls_left > 0 && !scope.numbers.is_empty() => {
                let name = self.pick_name(&scope.numbers);
                let call = self.call(scope);
                self.line(&format!("{name} = {call};"));
            }
            30 if !scope.arrays.is_empty() && !scope.numbers.is_empty() => {
                let array = self.pick_name(&scope.arrays);
                let name = self.pick_name(&scope.numbers);
                let item = self.fresh("x");
                let mut inner = scope.clone();
                inner.numbers.push(item.clone());
                inner.in_loop = true;
                self.line(&format!("for (let {item} of {array}) {{"));
                self.indent += 1;
                let value = self.number(&inner);
                self.line(&format!("{name} = mix({name} | 0, {value});"));
                self.indent -= 1;
                self.line("}");
            }
            31 if !scope.objects.is_empty() && !scope.numbers.is_empty() => {
                let object = self.pick_name(&scope.objects);
                let name = self.pick_name(&scope.numbers);
                let key = self.fresh("k");
                self.line(&format!(
                    "for (const {key} in {object}) {name} = mix({name} | 0, {key});"
                ));
            }
            32 if !scope.arrays.is_empty() && !scope.numbers.is_empty() => {
                let array = self.pick_name(&scope.arrays);
                let name = self.pick_name(&scope.numbers);
                let mut inner = scope.clone();
                inner.numbers = vec!["s".to_owned(), "x".to_owned()];
                let value = self.number(&inner);
                self.line(&format!("{name} = {array}.reduce((s, x) => {value}, 0);"));
            }
            33 if !scope.numbers.is_empty() => {
                // A closure that reads and writes a variable of this function.
                let name = self.pick_name(&scope.numbers);
                let closure = self.fresh("g");
                let value = self.number(scope);
                self.line(&format!(
                    "const {closure} = (v) => {{ {name} = ({name} | 0) + v; return {value}; }};"
                ));
                let argument = self.number(scope);
                self.line(&format!("{name} = mix({name} | 0, {closure}({argument}));"));
            }
            34 if !scope.numbers.is_empty() => {
                let name = self.pick_name(&scope.numbers);
                let a = self.number(scope);
                let b = self.any(scope);
                let left = self.fresh("d");
                let right = self.fresh("d");
                self.line(&format!("{{ const [{left}, {right} = 4] = [{a}, {b}]; {name} = mix({name} | 0, {left} + {right}); }}"));
            }
            _ => {
                if scope.numbers.is_empty() {
                    let value = self.any(scope);
                    self.line(&format!("log({value});"));
                } else {
                    let name = self.pick_name(&scope.numbers);
                    let value = self.any(scope);
                    self.line(&format!("{name} = mix({name} | 0, {value});"));
                }
            }
        }
    }

    /// A short loop inside a function body.
    fn inner_loop(&mut self, scope: &Scope, nesting: usize) {
        let counter = self.fresh("j");
        let count = 1 + self.random.below(8);
        let mut inner = scope.clone();
        inner.counters.push(counter.clone());
        inner.in_loop = true;
        // A call in a short loop runs up to eight times, so it goes to the
        // first helper, which calls nothing. A loop in a loop calls nothing.
        inner.callable = if scope.counters.len() <= 1 {
            scope.callable.min(1)
        } else {
            0
        };
        match self.random.below(3) {
            0 => self.line(&format!(
                "for (let {counter} = 0; {counter} < {count}; {counter}++) {{"
            )),
            1 => self.line(&format!(
                "for (let {counter} = {count}; {counter} > 0; {counter} -= 1) {{"
            )),
            _ => {
                self.line(&format!("let {counter} = -1;"));
                self.line(&format!("while (++{counter} < {count}) {{"));
            }
        }
        self.indent += 1;
        let statements = 1 + self.random.below(3);
        self.block(&inner, statements, nesting);
        self.indent -= 1;
        self.line("}");
    }

    fn declare_locals(&mut self, scope: &mut Scope) {
        for index in 0..2 + self.random.below(2) {
            let name = format!("n{index}");
            let value = self.number_literal();
            self.line(&format!("let {name} = {value};"));
            scope.numbers.push(name);
        }
        if self.random.chance(60) {
            let empty = Scope {
                numbers: scope.numbers.clone(),
                ..scope.clone()
            };
            let value = self.object(&empty);
            self.line(&format!("let o0 = {value};"));
            scope.objects.push("o0".to_owned());
        }
        if self.random.chance(50) {
            let value = match self.random.below(4) {
                0 => "[1, 2, 3, 4, 5, 6, 7, 8]".to_owned(),
                1 => "[0.5, 1.5, 2.5, -0]".to_owned(),
                2 => "[1, 2.5, null, , 5]".to_owned(),
                _ => "[]".to_owned(),
            };
            self.line(&format!("let a0 = {value};"));
            scope.arrays.push("a0".to_owned());
        }
        if self.random.chance(30) {
            let value = self.random.pick(STRINGS);
            self.line(&format!("let s0 = {value};"));
            scope.strings.push("s0".to_owned());
        }
    }

    /// A helper function with three parameters. It can call the helpers
    /// before it.
    fn helper(&mut self, index: usize) {
        self.depth = 0;
        let default = self.number_literal();
        let header = match self.random.below(6) {
            0 => format!("function f{index}(p0, p1 = {default}, p2) {{"),
            1 => format!("function f{index}(p0, ...rest) {{"),
            _ => format!("function f{index}(p0, p1, p2) {{"),
        };
        let uses_rest = header.contains("...rest");
        // A function with a default value or a rest parameter cannot have
        // the directive.
        let simple_parameters = header.ends_with("(p0, p1, p2) {");
        self.line(&header);
        self.indent += 1;
        if simple_parameters && self.random.chance(25) {
            self.line("\"use strict\";");
        }
        if uses_rest {
            self.line("let p1 = rest[0], p2 = rest[1];");
        }
        let mut scope = Scope {
            numbers: vec!["p0".to_owned(), "p1".to_owned()],
            objects: Vec::new(),
            arrays: Vec::new(),
            strings: Vec::new(),
            counters: Vec::new(),
            callable: index,
            in_loop: false,
        };
        if self.random.chance(50) {
            // The third argument is an object in most calls.
            self.line("if (typeof p2 !== \"object\" || p2 === null) p2 = { a: 1, b: 2 };");
            scope.objects.push("p2".to_owned());
        }
        self.declare_locals(&mut scope);
        if self.random.chance(15) {
            // A function that calls itself a fixed number of times.
            self.line(&format!(
                "if ((p0 | 0) > 0 && (p0 | 0) < 6) return f{index}((p0 | 0) - 1, p1, p2) + 1;"
            ));
        }
        let count = 2 + self.random.below(5);
        self.calls_left = 1 + usize::from(self.random.chance(30));
        self.block(&scope, count, 1);
        let value = self.number(&scope);
        self.line(&format!("return {value};"));
        self.indent -= 1;
        self.line("}");
    }

    /// One hot loop of `main`. Its count is above Boa's default hotness
    /// thresholds, so the code it runs reaches every tier.
    fn hot_loop(&mut self, scope: &Scope, index: usize) {
        let counter = format!("i{index}");
        let count = *[70, 300, 700, 1500]
            .get(self.random.below(4))
            .expect("in range");
        let mut inner = scope.clone();
        inner.counters.push(counter.clone());
        inner.in_loop = true;
        let closing = match self.random.below(4) {
            0 | 1 => {
                self.line(&format!(
                    "for (let {counter} = 0; {counter} < {count}; {counter}++) {{"
                ));
                "}".to_owned()
            }
            2 => {
                self.line(&format!("let {counter} = {count};"));
                self.line(&format!("while ({counter}-- > 0) {{"));
                "}".to_owned()
            }
            _ => {
                self.line(&format!("let {counter} = 0;"));
                self.line("do {");
                format!("}} while (++{counter} < {count});")
            }
        };
        self.indent += 1;
        // Most loops go on after an iteration throws.
        let catches = self.random.chance(70);
        if catches {
            self.line("try {");
            self.indent += 1;
        }
        let statements = 2 + self.random.below(5);
        self.calls_left = 3;
        self.block(&inner, statements, 2);
        if catches {
            self.indent -= 1;
            self.line("} catch (e) {");
            self.line("  acc = mix(acc, e instanceof Error ? e.name : e);");
            self.line("}");
        }
        self.depth = 0;
        let value = self.any(&inner);
        self.line(&format!("acc = mix(acc, {value});"));
        if self.random.chance(40) {
            self.line(&format!("if ({counter} % 97 === 0) log(acc);"));
        }
        self.indent -= 1;
        self.line(&closing);
    }

    /// An expression of numbers, loop counters and arithmetic alone. Boa
    /// compiles a loop of such expressions with unboxed integers or doubles.
    fn pure(&mut self, names: &[&str]) -> String {
        if self.depth >= 3 || self.random.chance(30) {
            return if self.random.chance(65) {
                self.random.pick(names).to_owned()
            } else {
                self.number_literal()
            };
        }
        self.depth += 1;
        let text = match self.random.below(12) {
            0..=6 => {
                let operator = self.random.pick(&[
                    "+", "-", "*", "+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", ">>>",
                ]);
                let left = self.pure(names);
                let right = self.pure(names);
                format!("({left} {operator} {right})")
            }
            7 => format!("({} | 0)", self.pure(names)),
            8 => {
                let operator = self.random.pick(&["-", "~"]);
                format!("({operator}{})", self.pure(names))
            }
            9 => {
                let function = self.random.pick(&[
                    "Math.abs",
                    "Math.floor",
                    "Math.sqrt",
                    "Math.trunc",
                    "Math.fround",
                    "Math.clz32",
                ]);
                format!("{function}({})", self.pure(names))
            }
            10 => {
                let function = self.random.pick(&["Math.imul", "Math.min", "Math.max"]);
                let left = self.pure(names);
                let right = self.pure(names);
                format!("{function}({left}, {right})")
            }
            _ => {
                let condition = self.pure_condition(names);
                let left = self.pure(names);
                let right = self.pure(names);
                format!("({condition} ? {left} : {right})")
            }
        };
        self.depth -= 1;
        text
    }

    fn pure_condition(&mut self, names: &[&str]) -> String {
        let operator = self
            .random
            .pick(&["<", "<=", ">", ">=", "===", "!==", "==", "!="]);
        let left = self.pure(names);
        let right = self.pure(names);
        format!("{left} {operator} {right}")
    }

    /// A function whose loop holds arithmetic alone. `main` calls it with
    /// integers, with doubles, and with values that are not numbers.
    fn kernel(&mut self, index: usize) {
        self.depth = 0;
        self.line(&format!("function k{index}(a, b, n) {{"));
        self.indent += 1;
        self.line("let x = a, y = b, t = 0;");
        let names: &[&str] = &["x", "y", "t", "i", "a", "b"];
        let closing = match self.random.below(3) {
            0 | 1 => {
                self.line("for (let i = 0; i < n; i++) {");
                "}"
            }
            _ => {
                self.line("let i = -1;");
                self.line("while (++i < n) {");
                "}"
            }
        };
        self.indent += 1;
        for _ in 0..=self.random.below(3) {
            self.depth = 0;
            let target = self.random.pick(&["x", "y", "t"]);
            let value = self.pure(names);
            if self.random.chance(30) {
                let condition = self.pure_condition(names);
                self.line(&format!("if ({condition}) {target} = {value};"));
            } else {
                self.line(&format!("{target} = {value};"));
            }
        }
        if self.random.chance(40) {
            // One pass gives a variable another type, after the loop is hot.
            let target = self.random.pick(&["x", "y", "t"]);
            let at = self.random.pick(&["2", "200", "257", "300", "500"]);
            let value = self.other_primitive();
            self.line(&format!("if (i === {at}) {target} = {value};"));
        }
        if self.random.chance(25) {
            let inner: &[&str] = &["x", "y", "t", "i", "j"];
            let count = 2 + self.random.below(6);
            self.depth = 0;
            let value = self.pure(inner);
            self.line(&format!("for (let j = 0; j < {count}; j++) t = {value};"));
        }
        if self.random.chance(25) {
            self.depth = 0;
            let condition = self.pure_condition(names);
            let jump = self.random.pick(&["break", "continue"]);
            self.line(&format!("if ({condition}) {jump};"));
        }
        self.depth = 0;
        match self.random.below(3) {
            0 => self.line("t = (t + x) | 0;"),
            1 => self.line("t = t + y;"),
            _ => self.line("t = (t ^ x) + i;"),
        }
        self.indent -= 1;
        self.line(closing);
        self.depth = 0;
        let value = self.pure(&["x", "y", "t"]);
        self.line(&format!("return {value};"));
        self.indent -= 1;
        self.line("}");
    }

    /// A function with one loop that has no branch in its body and uses only
    /// `+`, `-` and `*`. When every variable of the function holds a number,
    /// Boa compiles such a loop to arithmetic on plain integers or doubles,
    /// and leaves that code when a value gets another type. The arguments of
    /// the calls give the values their types.
    ///
    /// Three functions in four use numbers alone. The others also read an
    /// array and a field, which another part of the JIT compiles.
    fn straight_kernel(&mut self, index: usize) {
        let statements = if self.random.chance(75) { 16 } else { 22 };
        // An array or an object in a parameter keeps Boa from that code, and
        // a call can pass more arguments than the function has parameters.
        let parameters = if statements == 16 {
            "n, x, y"
        } else {
            "n, x, y, values, object"
        };
        self.line(&format!("function straight{index}({parameters}) {{"));
        self.indent += 1;
        if self.random.chance(30) {
            self.line("Math.abs(n);");
        }
        let total = self.random.pick(&["0", "0", "0.5", "1", "x"]);
        let other = self.random.pick(&["1", "0.25", "y"]);
        self.line(&format!("let t = {total}, u = {other};"));
        // `to_end` is zero in the last pass of the loop.
        let (opening, step, closing, to_end) = match self.random.below(6) {
            0 | 1 => ("for (let i = 0; i < n; i++) {", "", "}", "(i + 1 - n)"),
            2 => ("for (let i = 0; i <= n; i = i + 2) {", "", "}", "(i - n)"),
            3 => ("for (let i = n; i > 0; i = i - 1) {", "", "}", "(i - 1)"),
            4 => (
                "let i = 0; while (i < n) {",
                "i = i + 1;",
                "}",
                "(i + 1 - n)",
            ),
            _ => (
                "let i = 0; do {",
                "i += 1;",
                "} while (i < n);",
                "(i + 1 - n)",
            ),
        };
        let mut last_written = "t";
        self.line(opening);
        self.indent += 1;
        for _ in 0..=self.random.below(3) {
            let constant = self
                .random
                .pick(&["1", "3", "7", "0.5", "1.5", "-2", "1000003"]);
            let statement = match self.random.below(statements) {
                0 | 1 => "t = t + i;".to_owned(),
                2 => "t += i;".to_owned(),
                3 => "t = t - i;".to_owned(),
                4 => format!("t = t * {constant} + i;"),
                5 => "t = t + u * x;".to_owned(),
                6 => "u = u + y;".to_owned(),
                7 => "u = t * 0.5;".to_owned(),
                8 => format!("t = t + {constant};"),
                9 => "t = t + x * y - i;".to_owned(),
                // A product, a difference and a sum that nothing is added
                // to, so that the result shows a negative zero and an
                // overflow of the integers.
                10 => format!("u = {to_end} * x;"),
                11 => "t = t * x;".to_owned(),
                12 => "u = i * y;".to_owned(),
                13 => "t = u * y;".to_owned(),
                14 => format!("t = {to_end} * y;"),
                15 => "t = x + y;".to_owned(),
                16 => "t = t + values[i];".to_owned(),
                17 => "t = t + values.length;".to_owned(),
                18 => "t = t + object.a;".to_owned(),
                19 => "u = object.a;".to_owned(),
                20 => "t = (t + i) | 0;".to_owned(),
                _ => "object.a = (object.a + i) | 0;".to_owned(),
            };
            if statement.starts_with('u') {
                last_written = "u";
            } else if statement.starts_with('t') {
                last_written = "t";
            }
            self.line(&statement);
        }
        if !step.is_empty() {
            self.line(step);
        }
        self.indent -= 1;
        self.line(closing);
        // Arithmetic after the loop keeps Boa from the unboxed code.
        let result = if self.random.chance(70) {
            last_written
        } else {
            self.random.pick(&["t", "u", "t + u"])
        };
        self.line(&format!("return {result};"));
        self.indent -= 1;
        self.line("}");
    }

    /// Calls of every straight kernel: long runs, and many short runs.
    fn straight_kernel_calls(&mut self, kernels: usize) {
        for index in 0..kernels {
            for _ in 0..2 + self.random.below(4) {
                let x = if self.random.chance(80) {
                    self.number_literal()
                } else {
                    self.other_primitive()
                };
                let y = if self.random.chance(80) {
                    self.number_literal()
                } else {
                    self.other_primitive()
                };
                let values = self.random.pick(&[
                    "[1, 2, 3]",
                    "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]",
                    "[1.25, 2.5, 3.75]",
                    "[1, 2.5, undefined, 4]",
                    "[1, , 3]",
                    "[2147483647, 1, 1]",
                ]);
                let object = self.random.pick(&[
                    "{ a: 3 }",
                    "{ a: 1.25 }",
                    "{ b: 1, a: 4 }",
                    "{ a: 2147483647 }",
                    "{ a: undefined }",
                    "{ }",
                ]);
                if self.random.chance(40) {
                    let count = self.random.pick(&["2", "3", "10", "12"]);
                    self.line("{");
                    self.indent += 1;
                    self.line(&format!("const values = {values}, object = {object};"));
                    self.line("let result;");
                    self.line(&format!(
                        "for (let call = 0; call < 90; call++) result = straight{index}({count}, {x}, {y}, values, object);"
                    ));
                    self.line("log(result);");
                    self.line("log(object.a);");
                    self.indent -= 1;
                    self.line("}");
                } else {
                    let count = self
                        .random
                        .pick(&["0", "1", "3", "300", "300", "700", "2000", "20000"]);
                    self.line(&format!(
                        "log(straight{index}({count}, {x}, {y}, {values}, {object}));"
                    ));
                }
            }
        }
    }

    /// Calls of every kernel with integers, doubles and other values.
    fn kernel_calls(&mut self, kernels: usize) {
        for index in 0..kernels {
            for _ in 0..2 + self.random.below(3) {
                let a = if self.random.chance(85) {
                    self.number_literal()
                } else {
                    self.other_primitive()
                };
                let b = if self.random.chance(85) {
                    self.number_literal()
                } else {
                    self.other_primitive()
                };
                let count = self.random.pick(&["0", "1", "40", "300", "700", "2000"]);
                self.line(&format!("log(k{index}({a}, {b}, {count}));"));
            }
        }
    }

    /// Generates targeted stress tests for recent optimizing JIT and GC paths:
    /// peeled canonical `for` loops with polymorphic method mutations,
    /// `DenseI32Vec` slab-to-heap transitions and adversarial indices,
    /// fast-path template object/array literals, and strict-mode proper tail calls.
    fn modern_jit_stress(&mut self) {
        let mut_at = self.random.pick(&["12", "48", "96", "140"]);
        let variant = self.random.below(4);
        match variant {
            0 => {
                // Peeled canonical for-loop + polymorphic prototype dispatch + mid-loop mutation.
                let mutation = match self.random.below(4) {
                    0 => "PolyB.prototype.step = function (x) { return (x + this.v * 3) | 0; };",
                    1 => "Object.setPrototypeOf(items[1], PolyC.prototype);",
                    2 => {
                        "Object.defineProperty(items[0], \"v\", { get() { return 77; }, configurable: true });"
                    }
                    _ => {
                        "items[2] = new Proxy(items[2], { get(t, k, r) { return k === \"v\" ? 55 : Reflect.get(t, k, r); } });"
                    }
                };
                self.line("function PolyA(v) { this.v = v; }");
                self.line("PolyA.prototype.step = function (x) { return (x + this.v) | 0; };");
                self.line("function PolyB(v) { this.v = v; }");
                self.line("PolyB.prototype.step = function (x) { return (x + this.v * 2) | 0; };");
                self.line("function PolyC(v) { this.v = v; }");
                self.line("PolyC.prototype.step = function (x) { return (x - this.v) | 0; };");
                self.line("function runPoly(list, limit, mutateAt) {");
                self.line("  let s = 0;");
                self.line("  for (let i = 0; i < limit; i++) {");
                self.line("    if (i === mutateAt) {");
                self.line(&format!("      {mutation}"));
                self.line("    }");
                self.line("    const item = list[i & 3];");
                self.line("    s = mix(s, item.step(i));");
                self.line("  }");
                self.line("  return s;");
                self.line("}");
                self.line(
                    "const items = [new PolyA(3), new PolyB(5), new PolyC(7), new PolyA(11)];",
                );
                self.line("log(runPoly(items, 0, -1));");
                self.line(&format!("log(runPoly(items, 180, {mut_at}));"));
                self.line("log(runPoly(items, 120, -1));");
            }
            1 => {
                // DenseI32Vec slab boundary (<= 124 -> heap) + truncation + adversarial indices.
                let widen_val = self.random.pick(&["1.5", "undefined", "null", "\"x\""]);
                let start_len = self.random.pick(&["8", "64", "120", "124"]);
                self.line("function runDenseArena(n, widenAt) {");
                self.line("  const arr = [];");
                self.line("  let s = 0;");
                self.line("  for (let i = 0; i < n; i++) {");
                self.line("    arr.push((i * 3 - 7) | 0);");
                self.line("    if (i === widenAt) arr.push(arr.length);");
                self.line("    s = (s + (arr[i] | 0)) | 0;");
                self.line("  }");
                self.line("  s = mix(s, arr[-1]);");
                self.line("  s = mix(s, arr[-0]);");
                self.line("  s = mix(s, arr[2147483647]);");
                self.line("  s = mix(s, arr[4294967295]);");
                self.line("  s = mix(s, arr[NaN]);");
                self.line("  arr.length = 40;");
                self.line(&format!("  arr[10] = {widen_val};"));
                self.line("  for (let i = 0; i < arr.length; i++) s = mix(s, arr[i]);");
                self.line("  return s;");
                self.line("}");
                self.line(&format!("log(runDenseArena({start_len}, 20));"));
                self.line(&format!("log(runDenseArena(140, {mut_at}));"));
                self.line("log(runDenseArena(130, 124));");
            }
            2 => {
                // Fast-path template object + dense i32 array + concat3 literals & conditional escape.
                self.line("function makeLeaf(tag, keep) {");
                self.line("  const obj = { array: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], string: \"k:\" + tag + \":v\" };");
                self.line("  const pair = { left: obj.array[tag & 7], right: obj.string.length };");
                self.line("  if (keep) return obj;");
                self.line("  return pair.left + pair.right;");
                self.line("}");
                self.line("function runTemplates(n) {");
                self.line("  let s = 0, escaped = [];");
                self.line("  for (let i = 0; i < n; i++) {");
                self.line("    const keep = (i & 15) === 0;");
                self.line("    const v = makeLeaf(String(i), keep);");
                self.line("    if (keep) { escaped.push(v); s = mix(s, v.array[9]); } else { s = mix(s, v); }");
                self.line("  }");
                self.line("  if (escaped.length > 0) { delete escaped[0].string; s = mix(s, escaped[0].string); }");
                self.line("  return s;");
                self.line("}");
                self.line("log(runTemplates(220));");
            }
            _ => {
                // Strict-mode ES6 proper tail calls (mutual recursion + non-tail try/finally).
                let depth = self.random.pick(&["120", "400", "900"]);
                self.line("const ptcA = (function () {");
                self.line("  \"use strict\";");
                self.line("  function even(n, acc) {");
                self.line("    if (n <= 0) return acc;");
                self.line("    return odd(n - 1, (acc + n) | 0);");
                self.line("  }");
                self.line("  function odd(n, acc) {");
                self.line("    if (n <= 0) return (acc ^ 1) | 0;");
                self.line("    return even(n - 1, (acc - n) | 0);");
                self.line("  }");
                self.line("  function withFinally(n, acc) {");
                self.line("    try { return even(n, acc); } finally { acc = (acc + 1) | 0; }");
                self.line("  }");
                self.line("  return { even, withFinally };");
                self.line("})();");
                self.line(&format!("log(ptcA.even({depth}, 7));"));
                self.line("log(ptcA.withFinally(25, 3));");
            }
        }
    }

    pub(crate) fn program(mut self) -> String {
        self.text.push_str(PRELUDE);
        let helpers = 2 + self.random.below(4);
        for index in 0..helpers {
            self.helper(index);
        }
        let kernels = self.random.below(3);
        for index in 0..kernels {
            self.kernel(index);
        }
        let straight_kernels = 1 + self.random.below(3);
        for index in 0..straight_kernels {
            self.straight_kernel(index);
        }
        self.line("function main() {");
        self.indent += 1;
        self.line("let acc = 0;");
        self.kernel_calls(kernels);
        self.straight_kernel_calls(straight_kernels);
        self.modern_jit_stress();
        let mut scope = Scope {
            numbers: Vec::new(),
            objects: Vec::new(),
            arrays: Vec::new(),
            strings: Vec::new(),
            counters: Vec::new(),
            callable: helpers,
            in_loop: false,
        };
        self.declare_locals(&mut scope);
        let loops = 1 + self.random.below(3);
        for index in 0..loops {
            self.hot_loop(&scope, index);
            self.line("log(acc);");
            for name in scope.numbers.clone() {
                self.line(&format!("log({name});"));
            }
        }
        for name in scope
            .objects
            .iter()
            .chain(&scope.arrays)
            .chain(&scope.strings)
            .cloned()
            .collect::<Vec<_>>()
        {
            self.line(&format!("log({name});"));
        }
        self.indent -= 1;
        self.line("}");
        let _ = writeln!(
            self.text,
            "try {{ main(); }} catch (e) {{ log(\"main threw \" + (e instanceof Error ? e.name + \": \" + e.message : show(e))); }}\nout.join(\"\\n\")"
        );
        self.text
    }
}

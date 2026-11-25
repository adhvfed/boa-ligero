use crate::{Parser, Source, parser::parse_skipped_function_body};
use boa_ast::{
    Position, Spanned,
    function::FunctionBody,
    scope::Scope,
    visitor::{VisitWith, Visitor},
};
use boa_interner::{Interner, ToIndentedString};
use std::{collections::BTreeMap, ops::ControlFlow};

fn parse_lazily(source: &str) -> Result<(boa_ast::Script, Vec<u16>, Interner), String> {
    let mut interner = Interner::default();
    let mut parser = Parser::new(Source::from_bytes(source));
    parser.set_lazy_functions(true);
    let script = parser
        .parse_script(&Scope::new_global(), &mut interner)
        .map_err(|error| error.to_string())?;
    Ok((script, source.encode_utf16().collect(), interner))
}

/// Puts `source` in a block. The functions a script declares in its own
/// statement list are parsed with it, and the ones in a block are skipped.
fn in_block(source: &str) -> String {
    format!("{{ {source} }}")
}

#[track_caller]
fn assert_syntax_error(source: &str) {
    for source in [source.to_owned(), in_block(source)] {
        let eager = Parser::new(Source::from_bytes(&source))
            .parse_script(&Scope::new_global(), &mut Interner::default());
        assert!(eager.is_err(), "the full parser accepts {source:?}");
        assert!(
            parse_lazily(&source).is_err(),
            "lazy parsing accepts {source:?}"
        );
    }
}

#[track_caller]
fn assert_parses(source: &str) {
    for source in [source.to_owned(), in_block(source)] {
        if let Err(error) = parse_lazily(&source) {
            panic!("lazy parsing rejects {source:?}: {error}");
        }
    }
}

/// Collects every function body by the position of its `{`.
#[derive(Default)]
struct Bodies<'a> {
    found: BTreeMap<(u32, u32), &'a FunctionBody>,
}

impl<'a> Visitor<'a> for Bodies<'a> {
    type BreakTy = ();

    fn visit_function_body(&mut self, node: &'a FunctionBody) -> ControlFlow<()> {
        let start = node.span().start();
        self.found
            .insert((start.line_number(), start.column_number()), node);
        node.visit_with(self)
    }
}

#[test]
fn errors_in_skipped_bodies_fail_the_parse() {
    // Syntax errors the scan cannot see.
    assert_syntax_error("function f() { a b }");
    assert_syntax_error("var o = { m() { return 1 +; } };");
    // Early errors inside the body.
    assert_syntax_error("function f() { { let a; let a; } }");
    assert_syntax_error("function f() { break; }");
    assert_syntax_error("function f() { x: x: ; }");
    // Early errors of the function that need its body.
    assert_syntax_error("function f(a) { let a; }");
    assert_syntax_error("var g = (a) => { const a = 1; };");
    assert_syntax_error("function f() { super.x; }");
    assert_syntax_error("var o = { m() { super(); } };");
    assert_syntax_error("class A { m() { super(); } }");
    assert_syntax_error("class A { static m() { super(); } }");
    // Early errors of the code around the function that look into it.
    assert_syntax_error("var g = () => { new.target; };");
    assert_syntax_error("class A { x = () => { arguments; }; }");
    assert_syntax_error("class A { m() { this.#x; } }");
    assert_syntax_error("function f() { 'use strict'; with (a) {} }");
}

#[test]
fn valid_bodies_still_parse() {
    assert_parses("var o = { m() { super.x; } };");
    assert_parses("class A extends B { m() { super.x(); } }");
    assert_parses("class A { #x; m() { this.#x; } }");
    assert_parses("class A { #x; m() { class B { #y; n() { this.#y; } } } }");
    assert_parses("function f() { new.target; }");
    assert_parses("class A { x = () => { this; }; }");
    assert_parses("function f() { var o = { arguments: 1 }; }");
    assert_parses("var g = () => { var o = { class: 1, super: 2 }; };");
    assert_parses("(function () { function g() {} })();");
    assert_parses("!function () { var a = () => { return /re}/g; }; }();");
}

#[test]
fn skipped_bodies_parse_like_the_full_parser() {
    let source = "\
function outer(a, b) {
  'use strict';
  var x = `t${a}`;
  return function inner(c) { return x + c + b; };
}
var o = {
  get g() { return this.v; },
  m(n) { label: for (;;) { break label; } return n; },
  async *ag() { yield await 1; },
};
class C extends Object {
  #p = 1;
  static s() { return 2; }
  method(q = 1) { return this.#p + q + super.toString(); }
}
var arrow = async (z) => { await z; return z; };
";
    let (script, text, mut lazy_interner) = parse_lazily(source).expect("the script parses");
    let mut eager_interner = Interner::default();
    let eager = Parser::new(Source::from_bytes(source))
        .parse_script(&Scope::new_global(), &mut eager_interner)
        .expect("the script parses");

    let mut eager_bodies = Bodies::default();
    let _ = eager.visit_with(&mut eager_bodies);
    let mut lazy_bodies = Bodies::default();
    let _ = script.visit_with(&mut lazy_bodies);

    let skipped: Vec<_> = lazy_bodies
        .found
        .iter()
        .filter_map(|(start, body)| body.skipped().map(|skipped| (*start, skipped.clone())))
        .collect();
    // The bodies nested in a skipped body are not in the AST.
    assert_eq!(skipped.len(), 7, "every outermost function body is skipped");

    for (start, skipped) in skipped {
        let eager_body = eager_bodies.found[&start];
        let parsed = parse_skipped_function_body(&text, &skipped, false, &mut lazy_interner)
            .expect("a skipped body parses");
        assert_eq!(parsed.span(), eager_body.span());
        assert_eq!(parsed.strict(), eager_body.strict());
        assert_eq!(parsed.linear_pos_end(), eager_body.linear_pos_end());
        assert_eq!(
            parsed.to_indented_string(&lazy_interner, 0),
            eager_body.to_indented_string(&eager_interner, 0),
        );
        assert_eq!(skipped.start().position(), eager_body.span().start());
        assert_eq!(skipped.end().position(), eager_body.span().end());
    }
}

#[test]
fn functions_called_at_once_are_parsed() {
    let source = "\
(function () { var a = 1; })();
!function () { var b = 2; }();
var c = function () { var c = 3; }();
(function (root, factory) { factory(); })(this, function () { var e = 5; });
(() => { var f = 6; })();
var d = function () { var d = 4; };
function top() { var t = 7; }
";
    let (script, _, _) = parse_lazily(source).expect("the script parses");
    let mut bodies = Bodies::default();
    let _ = script.visit_with(&mut bodies);
    let skipped: Vec<Position> = bodies
        .found
        .values()
        .filter(|body| body.is_skipped())
        .map(|body| body.span().start())
        .collect();
    assert_eq!(skipped, [Position::new(6, 21)]);
}

#[test]
fn bodies_that_outer_checks_look_into_are_parsed() {
    let source = "\
class W extends Object {
  m() {
    var a = () => { super.x; };
    var b = () => { return arguments; };
    var g = () => { return 1; };
  }
}
";
    let (script, text, mut interner) = parse_lazily(source).expect("the script parses");
    let mut bodies = Bodies::default();
    let _ = script.visit_with(&mut bodies);
    let method = bodies
        .found
        .values()
        .find_map(|body| body.skipped().cloned())
        .expect("the method is skipped");
    let parsed =
        parse_skipped_function_body(&text, &method, true, &mut interner).expect("the body parses");
    let mut inner = Bodies::default();
    let _ = parsed.visit_with(&mut inner);
    let skipped: Vec<Position> = inner
        .found
        .values()
        .filter(|body| body.is_skipped())
        .map(|body| body.span().start())
        .collect();
    // `a` may use `super` and `b` may use `arguments`, so only `g` is skipped.
    assert_eq!(skipped, [Position::new(5, 19)]);

    // A body that declares a class and uses a private name is parsed, so that
    // the private names are checked against the classes it declares.
    let source = "var c = () => { class D { #e; f() { this.#e; } } };";
    let (script, _, _) = parse_lazily(source).expect("the script parses");
    let mut bodies = Bodies::default();
    let _ = script.visit_with(&mut bodies);
    let skipped: Vec<Position> = bodies
        .found
        .values()
        .filter(|body| body.is_skipped())
        .map(|body| body.span().start())
        .collect();
    assert_eq!(skipped, [Position::new(1, 35)]);
}

#[test]
fn errors_come_from_the_first_body() {
    let source = "function f() { { let a; let a; } }\nfunction g() { a b }";
    let error = parse_lazily(source).expect_err("the script has errors");
    let eager = Parser::new(Source::from_bytes(source))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect_err("the script has errors");
    assert_eq!(error, eager.to_string());
}

/// Collects the identifiers of tagged templates in source order.
#[derive(Default)]
struct TemplateIds(Vec<u64>);

impl<'a> Visitor<'a> for TemplateIds {
    type BreakTy = ();

    fn visit_tagged_template(
        &mut self,
        node: &'a boa_ast::expression::TaggedTemplate,
    ) -> ControlFlow<()> {
        let result = node.visit_with(self);
        self.0.push(node.identifier());
        result
    }
}

#[test]
fn tagged_templates_keep_the_identifiers_of_the_full_parse() {
    let source = "\
var a = tag`a`;
function f() { return tag`b${tag`c`}`; }
var g = tag`d${function () { return tag`e`; }}`;
function h() { return [tag`f`, tag`g`]; }
var i = tag`h`;
";
    let mut eager_ids = TemplateIds::default();
    let eager = Parser::new(Source::from_bytes(source))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect("the script parses");
    let _ = eager.visit_with(&mut eager_ids);
    assert_eq!(eager_ids.0.len(), 8);

    let (script, text, mut interner) = parse_lazily(source).expect("the script parses");
    let mut ids = TemplateIds::default();
    let _ = script.visit_with(&mut ids);
    let mut bodies = Bodies::default();
    let _ = script.visit_with(&mut bodies);
    for body in bodies.found.values() {
        if let Some(skipped) = body.skipped() {
            let parsed = parse_skipped_function_body(&text, skipped, true, &mut interner)
                .expect("the body parses");
            let _ = parsed.visit_with(&mut ids);
        }
    }
    let mut lazy_ids = ids.0;
    lazy_ids.sort_unstable();
    let mut eager_ids = eager_ids.0;
    eager_ids.sort_unstable();
    assert_eq!(lazy_ids, eager_ids);
}

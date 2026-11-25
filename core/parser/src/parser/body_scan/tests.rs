use super::{BodyScan, BodyScanFlags};
use crate::{Parser, Source};
use boa_ast::scope::Scope;
use boa_interner::Interner;

/// Scans `body`, followed by `rest`, and checks that the scan ends right after
/// `body`. Also checks that the full parser accepts `body` as the body of
/// `wrapper`, where `BODY` stands for it.
#[track_caller]
fn scan_in(wrapper: &str, body: &str, rest: &str) -> (BodyScan, Interner) {
    let mut interner = Interner::default();
    let (before, after) = wrapper.split_once("BODY").expect("the wrapper has a BODY");
    let script = format!("{before}{body}{after}");
    Parser::new(Source::from_bytes(&script))
        .parse_script(&Scope::new_global(), &mut interner)
        .unwrap_or_else(|error| panic!("the parser rejects {script:?}: {error}"));

    let input = format!("{body}{rest}");
    let scan = Parser::new(Source::from_bytes(&input))
        .scan_function_body(&mut interner)
        .unwrap_or_else(|error| panic!("the scan of {input:?} fails: {error}"));
    assert_eq!(
        scan.linear_end().pos(),
        body.encode_utf16().count(),
        "the scan of {input:?} ends in the wrong place"
    );
    (scan, interner)
}

/// Scans the body of a plain function. A `]` follows the body, so a scan that
/// goes past the end fails.
#[track_caller]
fn scan(body: &str) -> (BodyScan, Interner) {
    scan_in("function f() BODY", body, "\n]")
}

#[track_caller]
fn identifiers(body: &str) -> Vec<String> {
    let (scan, interner) = scan(body);
    let mut names: Vec<String> = scan
        .identifiers()
        .iter()
        .map(|sym| interner.resolve_expect(*sym).to_string())
        .collect();
    names.sort();
    names
}

#[track_caller]
fn flags(body: &str) -> BodyScanFlags {
    scan(body).0.flags()
}

// Each case below has a `/` that, read the wrong way, takes in or leaves out
// a bracket, so the scan ends in the wrong place or fails.

#[test]
fn regex_after_statement_head() {
    scan("{ if (a) /\\)\\}/.test(b) }");
    scan("{ while (a) /\\)\\}/.test(b) }");
    scan("{ for (;;) /\\)\\}/.test(b) }");
    scan("{ for (var x in y) /\\)\\}/.test(b) }");
    scan("{ with (a) /\\)\\}/.test(b) }");
    scan_in(
        "async function f() BODY",
        "{ for await (x of y) /\\)\\}/.test(b) }",
        "]",
    );
}

#[test]
fn division_after_call() {
    scan("{ a = f(b) / (c / 2) }");
    scan("{ a = (b) / (c / 2) }");
}

#[test]
fn regex_after_block() {
    scan("{ {} /\\}/.test(a) }");
    scan("{ if (a) {} /\\}/.test(a) }");
    scan("{ if (a) {} else {} /\\}/.test(a) }");
    scan("{ try {} catch (e) {} finally {} /\\}/.test(a) }");
    scan("{ switch (a) { case 1: {} /\\}/.test(a) } }");
    scan("{ function g() {} /\\}/.test(a) }");
    scan("{ class A {} /\\}/.test(a) }");
    scan("{ label: {} /\\}/.test(a) }");
}

#[test]
fn division_after_expression_brace() {
    scan("{ a = {} / (b / 2) }");
    scan("{ a = {b: {}} / (b / 2) }");
    scan("{ a = function () {} / (b / 2) }");
    scan("{ a = function* g() {} / (b / 2) }");
    scan("{ a = async function () {} / (b / 2) }");
    scan("{ a = class {} / (b / 2) }");
    scan("{ a = class extends B {} / (b / 2) }");
    scan("{ a = x ? y : {} / (b / 2) }");
    scan("{ a = {}\n/ (b / 2) }");
}

#[test]
fn regex_after_operator_and_keyword() {
    scan("{ return /\\)\\}/ }");
    scan("{ a = typeof /\\)\\}/ }");
    scan("{ a = b in /\\)\\}/ }");
    scan("{ switch (a) { case /\\)\\}/: } }");
    scan("{ throw /\\)\\}/ }");
    scan("{ for (const a of /\\)\\}/g.exec(b)); }");
    scan("{ a = [/\\)\\}/, /\\]/] }");
    scan("{ a = b ? /\\)\\}/ : /\\}/ }");
    scan("{ a = () => /\\)\\}/ }");
}

#[test]
fn division_after_operand() {
    scan("{ a++ / (b / 2) }");
    scan("{ a.b / (b / 2) }");
    scan("{ a[0] / (b / 2) }");
    scan("{ this / (b / 2) }");
    scan("{ 1_000 / (b / 2) }");
    scan("{ 'a' / (b / 2) }");
    scan("{ `a` / (b / 2) }");
    scan("{ /\\)\\}/gimsuy / (b / 2) }");
    scan("{ var of = 1; of / (b / 2) }");
}

#[test]
fn templates() {
    scan("{ a = `x${ b }y${ c }z` / (d / 2) }");
    scan("{ a = `x${ `y${ {b: 1}.b }` }z${ c }` }");
    scan("{ a = `${ {} }}` }");
    scan("{ a = `${ () => { return `}` } }` }");
    scan("{ a = tag`${ /\\}/ }` }");
}

#[test]
fn automatic_semicolon_insertion() {
    scan("{ a = b\n{ c }\n/\\)\\}/.test(d) }");
    scan("{ return\n{ c }\n/\\)\\}/.test(d) }");
    scan("{ a\n++/\\)\\}/.lastIndex }");
    scan("{ x: while (a) { break x\n/\\)\\}/.test(d) } }");
    scan("{ a = () => {}\n/\\)\\}/.test(d) }");
    scan("{ a = b\nfunction g() {}\n/\\)\\}/.test(d) }");
}

#[cfg(feature = "annex-b")]
#[test]
fn html_comments() {
    scan("{ a = 1 <!-- } \n }");
    scan("{ a = 1\n--> } \n }");
    scan("{ a = 1 /*\n*/ --> } \n }");
}

#[test]
fn property_names() {
    scan("{ a.if / (b / 2) }");
    scan("{ a?.return / (b / 2) }");
    scan("{ a.class; b = {} / (c / 2) }");
    assert_eq!(identifiers("{ return a.b?.c.if?.[d] }"), ["a", "d"]);
    assert_eq!(identifiers("{ new.target }"), Vec::<String>::new());
}

#[test]
fn keyword_property_keys() {
    scan("{ a = { if: /\\)\\}/, class: 1, function: 2 } / (b / 2) }");
    scan("{ a = { class() { return /\\)\\}/ }, function() {} } }");
}

#[test]
fn identifiers_of_the_body() {
    assert_eq!(
        identifiers("{ var a = b; let c = `${d}`; function g(e = f) { return h } }"),
        ["a", "b", "c", "d", "e", "f", "g", "h", "let"]
    );
    assert_eq!(
        identifiers("{ return { a, b: c, [d]: e } }"),
        ["a", "b", "c", "d", "e"]
    );
    assert_eq!(
        identifiers("{ class A extends B { #x = c; m() { return this.#x } } }"),
        ["A", "B", "c", "m"]
    );
}

#[test]
fn getters_and_setters() {
    let (scan, _) = scan("{ return { get a() { return /\\)\\}/ }, set a(v) { this.v = v } } }");
    assert_eq!(scan.flags(), BodyScanFlags::empty());
}

#[test]
fn classes() {
    scan("{ class A extends B { static x = /\\)\\}/; m() { return this } } return A }");
    scan("{ class A { static { this.a = /\\)\\}/ } get [b]() {} } }");
    scan("{ class A { #x = 1; m() { return this.#x / (a / 2) } } }");
    scan("{ return class { m() {} } / (a / 2) }");
}

#[test]
fn directive_prologue() {
    let strict = |body| flags(body).contains(BodyScanFlags::STRICT);
    assert!(strict("{ 'use strict' }"));
    assert!(strict("{ \"use strict\"; a }"));
    assert!(strict("{ 'a'; \"use strict\"; a }"));
    assert!(strict("{ 'a'\n'use strict'\na }"));
    assert!(strict("{ 'use strict'\na }"));
    assert!(!strict("{ 'use\\x20strict' }"));
    assert!(!strict("{ 'use strict\\\n' }"));
    assert!(!strict("{ a; 'use strict' }"));
    assert!(!strict("{ ; 'use strict' }"));
    assert!(!strict("{ 'use strict' + a }"));
    assert!(!strict("{ 'use strict'\n+ a }"));
    assert!(!strict("{ 'use strict'\n.length }"));
    assert!(!strict("{ 'use strict'\n[0] }"));
    assert!(!strict("{ 'use strict'\n`a` }"));
    assert!(!strict("{ 'use strict'\nin a }"));
}

#[test]
fn eval_flag() {
    let eval = |body| flags(body).contains(BodyScanFlags::DIRECT_EVAL);
    assert!(eval("{ eval(a) }"));
    assert!(eval("{ (eval)(a) }"));
    assert!(eval("{ ((eval))(a) }"));
    assert!(eval("{ function g() { eval(a) } }"));
    assert!(!eval("{ a.eval(b) }"));
    assert!(!eval("{ eval?.(a) }"));
    assert!(!eval("{ eval`a` }"));
    assert!(!eval("{ f(eval) }"));
}

#[test]
fn function_flags() {
    assert_eq!(flags("{ this }"), BodyScanFlags::THIS);
    assert_eq!(flags("{ arguments }"), BodyScanFlags::ARGUMENTS);
    assert_eq!(flags("{ new.target }"), BodyScanFlags::NEW_TARGET);
    assert_eq!(flags("{ () => this }"), BodyScanFlags::THIS);
    assert_eq!(flags("{ () => { arguments } }"), BodyScanFlags::ARGUMENTS);
    assert_eq!(
        flags("{ function g() { this; arguments; new.target } }"),
        BodyScanFlags::empty()
    );
    assert_eq!(
        flags("{ a = function () { this } }"),
        BodyScanFlags::empty()
    );
    assert_eq!(flags("{ a = { m() { this } } }"), BodyScanFlags::empty());
    assert_eq!(flags("{ a.this }"), BodyScanFlags::empty());
    assert_eq!(flags("{ a.arguments }"), BodyScanFlags::empty());
    let (scan, _) = scan_in("({ m() BODY })", "{ super.m() }", "]");
    assert_eq!(scan.flags(), BodyScanFlags::SUPER);
}

#[test]
fn unbalanced_brackets_are_errors() {
    let mut interner = Interner::default();
    for input in ["{ ) }", "{ ( }", "{ [ }", "{ a", "a }"] {
        assert!(
            Parser::new(Source::from_bytes(input))
                .scan_function_body(&mut interner)
                .is_err(),
            "{input:?} scans"
        );
    }
}

#[test]
fn tagged_templates() {
    let count = |body: &str| scan(body).0.tagged_templates();
    assert_eq!(count("{ tag`a`; }"), 1);
    assert_eq!(count("{ a.b`x${c}y`; (f)`z`; g()`w`; }"), 3);
    assert_eq!(count("{ tag`a${tag`b`}`; }"), 2);
    assert_eq!(count("{ `a`; x = `b${c}`; return `d`; }"), 0);
    assert_eq!(count("{ return\n`a`; }"), 0);
}

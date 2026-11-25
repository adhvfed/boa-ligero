//! Checks the function body scanner against the full parser on real scripts,
//! and measures what it costs.
//!
//! ```text
//! cargo run --release -p boa_parser --features annex-b --example scan_bodies -- check <file>...
//! cargo run --release -p boa_parser --features annex-b --example scan_bodies -- measure <none|scan|parse> <rounds> <file>...
//! ```
//!
//! A file argument that starts with `@` is a list of files, one per line.
//!
//! `check` parses each script fully, then scans every function body in it,
//! nested ones included, from its `{`. For each body it compares the scan with
//! the AST: the end positions must be equal, the scanned names must contain
//! every name the body references, and the scanned flags must contain every
//! flag the AST has.
//!
//! `measure` finds the top-level function bodies of each script with a full
//! parse, then scans them (`scan`), parses them (`parse`) or does nothing more
//! (`none`), `rounds` times. Count the instructions of each mode with
//! `/usr/bin/time -l` and subtract `none` to get the cost of the scans or the
//! parses alone.

#![allow(clippy::print_stdout, clippy::print_stderr)]

use boa_ast::expression::literal::ObjectMethodDefinition;
use boa_ast::{
    Position, Spanned,
    expression::{Identifier, access::PropertyAccessField},
    function::{
        ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
        AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassElement, ClassExpression,
        FunctionBody, FunctionDeclaration, FunctionExpression, GeneratorDeclaration,
        GeneratorExpression,
    },
    operations::{ContainsSymbol, contains, contains_arguments},
    property::{MethodDefinitionKind, PropertyName},
    scope::Scope,
    visitor::{VisitWith, Visitor},
};
use boa_interner::{Interner, Sym};
use boa_parser::{Parser, Source, parser::BodyScanFlags};
use std::{collections::HashMap, ops::ControlFlow, path::PathBuf};

/// A function body found in the AST.
struct Body {
    start: Position,
    end: Position,
    linear_end: usize,
    allow_yield: bool,
    allow_await: bool,
    top_level: bool,
    identifiers: Vec<Sym>,
    flags: BodyScanFlags,
}

/// Collects every function body with a `{`, in source order.
#[derive(Default)]
struct Bodies {
    found: Vec<Body>,
    /// Whether `yield` and `await` are allowed in the body of each function
    /// being visited.
    modes: Vec<(bool, bool)>,
    depth: u32,
}

impl Bodies {
    fn with_mode<N: VisitWith>(&mut self, mode: (bool, bool), node: &N) -> ControlFlow<()> {
        self.modes.push(mode);
        let result = node.visit_with(self);
        self.modes.pop();
        result
    }
}

const fn method_mode(kind: MethodDefinitionKind) -> (bool, bool) {
    match kind {
        MethodDefinitionKind::Get | MethodDefinitionKind::Set | MethodDefinitionKind::Ordinary => {
            (false, false)
        }
        MethodDefinitionKind::Generator => (true, false),
        MethodDefinitionKind::Async => (false, true),
        MethodDefinitionKind::AsyncGenerator => (true, true),
    }
}

impl<'ast> Visitor<'ast> for Bodies {
    type BreakTy = ();

    fn visit_function_expression(&mut self, node: &'ast FunctionExpression) -> ControlFlow<()> {
        self.with_mode((false, false), node)
    }
    fn visit_function_declaration(&mut self, node: &'ast FunctionDeclaration) -> ControlFlow<()> {
        self.with_mode((false, false), node)
    }
    fn visit_generator_expression(&mut self, node: &'ast GeneratorExpression) -> ControlFlow<()> {
        self.with_mode((true, false), node)
    }
    fn visit_generator_declaration(&mut self, node: &'ast GeneratorDeclaration) -> ControlFlow<()> {
        self.with_mode((true, false), node)
    }
    fn visit_async_function_expression(
        &mut self,
        node: &'ast AsyncFunctionExpression,
    ) -> ControlFlow<()> {
        self.with_mode((false, true), node)
    }
    fn visit_async_function_declaration(
        &mut self,
        node: &'ast AsyncFunctionDeclaration,
    ) -> ControlFlow<()> {
        self.with_mode((false, true), node)
    }
    fn visit_async_generator_expression(
        &mut self,
        node: &'ast AsyncGeneratorExpression,
    ) -> ControlFlow<()> {
        self.with_mode((true, true), node)
    }
    fn visit_async_generator_declaration(
        &mut self,
        node: &'ast AsyncGeneratorDeclaration,
    ) -> ControlFlow<()> {
        self.with_mode((true, true), node)
    }
    fn visit_arrow_function(&mut self, node: &'ast ArrowFunction) -> ControlFlow<()> {
        self.with_mode((false, false), node)
    }
    fn visit_async_arrow_function(&mut self, node: &'ast AsyncArrowFunction) -> ControlFlow<()> {
        self.with_mode((false, true), node)
    }
    fn visit_object_method_definition(
        &mut self,
        node: &'ast ObjectMethodDefinition,
    ) -> ControlFlow<()> {
        self.with_mode(method_mode(node.kind()), node)
    }
    fn visit_class_element(&mut self, node: &'ast ClassElement) -> ControlFlow<()> {
        match node {
            ClassElement::MethodDefinition(method) => {
                self.with_mode(method_mode(method.kind()), node)
            }
            _ => self.with_mode((false, false), node),
        }
    }

    fn visit_function_body(&mut self, node: &'ast FunctionBody) -> ControlFlow<()> {
        let (allow_yield, allow_await) = self.modes.last().copied().unwrap_or_default();

        let mut references = References::default();
        let _ = node.visit_with(&mut references);
        references.identifiers.sort_unstable();
        references.identifiers.dedup();

        let mut flags = BodyScanFlags::empty();
        for (symbol, flag) in [
            (ContainsSymbol::DirectEval, BodyScanFlags::DIRECT_EVAL),
            (ContainsSymbol::This, BodyScanFlags::THIS),
            (ContainsSymbol::Super, BodyScanFlags::SUPER),
            (ContainsSymbol::NewTarget, BodyScanFlags::NEW_TARGET),
        ] {
            if contains(node, symbol) {
                flags |= flag;
            }
        }
        if contains_arguments(node) {
            flags |= BodyScanFlags::ARGUMENTS;
        }
        if node.strict() {
            flags |= BodyScanFlags::STRICT;
        }

        self.found.push(Body {
            start: node.span().start(),
            end: node.span().end(),
            linear_end: node.linear_pos_end().pos(),
            allow_yield,
            allow_await,
            top_level: self.depth == 0,
            identifiers: references.identifiers,
            flags,
        });

        self.depth += 1;
        let result = node.visit_with(self);
        self.depth -= 1;
        result
    }
}

/// Collects the identifiers in a node, except property names.
#[derive(Default)]
struct References {
    identifiers: Vec<Sym>,
}

impl<'ast> Visitor<'ast> for References {
    type BreakTy = ();

    fn visit_identifier(&mut self, node: &'ast Identifier) -> ControlFlow<()> {
        self.identifiers.push(node.sym());
        ControlFlow::Continue(())
    }

    fn visit_property_access_field(&mut self, node: &'ast PropertyAccessField) -> ControlFlow<()> {
        match node {
            PropertyAccessField::Const(_) => ControlFlow::Continue(()),
            PropertyAccessField::Expr(expression) => self.visit_expression(expression),
        }
    }

    fn visit_property_name(&mut self, node: &'ast PropertyName) -> ControlFlow<()> {
        match node {
            PropertyName::Literal(_) => ControlFlow::Continue(()),
            PropertyName::Computed(expression) => self.visit_expression(expression),
        }
    }

    // The name of a function or class expression binds only inside it, and the
    // parser fills it in from the property or variable an anonymous one is
    // assigned to, as in `{ "date-time": function () {} }`.

    fn visit_function_expression(&mut self, node: &'ast FunctionExpression) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_generator_expression(&mut self, node: &'ast GeneratorExpression) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_async_function_expression(
        &mut self,
        node: &'ast AsyncFunctionExpression,
    ) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_async_generator_expression(
        &mut self,
        node: &'ast AsyncGeneratorExpression,
    ) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_arrow_function(&mut self, node: &'ast ArrowFunction) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_async_arrow_function(&mut self, node: &'ast AsyncArrowFunction) -> ControlFlow<()> {
        self.visit_formal_parameter_list(node.parameters())?;
        self.visit_function_body(node.body())
    }
    fn visit_class_expression(&mut self, node: &'ast ClassExpression) -> ControlFlow<()> {
        if let Some(heritage) = node.super_ref() {
            self.visit_expression(heritage)?;
        }
        if let Some(constructor) = node.constructor() {
            self.visit_function_expression(constructor)?;
        }
        for element in node.elements() {
            self.visit_class_element(element)?;
        }
        ControlFlow::Continue(())
    }
}

/// A parsed script, with the UTF-16 offset of every `{`.
struct Script {
    utf16: Vec<u16>,
    module: bool,
    bodies: Vec<Body>,
    open_braces: HashMap<(u32, u32), usize>,
}

fn load(path: &PathBuf, interner: &mut Interner) -> Result<Script, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let utf16: Vec<u16> = text.encode_utf16().collect();

    let mut bodies = Bodies::default();
    let script = Parser::new(Source::from_utf16(&utf16))
        .parse_script(&Scope::new_global(), interner)
        .map(|script| {
            let _ = script.visit_with(&mut bodies);
        });
    let module = if script.is_err() {
        bodies = Bodies::default();
        let module = Parser::new(Source::from_utf16(&utf16))
            .parse_module(&Scope::new_global(), interner)
            .map_err(|e| e.to_string())?;
        let _ = module.visit_with(&mut bodies);
        true
    } else {
        false
    };

    Ok(Script {
        open_braces: open_braces(&text),
        utf16,
        module,
        bodies: bodies.found,
    })
}

/// Maps the position of each `{` to its UTF-16 offset, counting lines and
/// columns as the lexer does.
fn open_braces(text: &str) -> HashMap<(u32, u32), usize> {
    let mut map = HashMap::new();
    let (mut line, mut column, mut offset) = (1, 1, 0);
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '{' {
            map.insert((line, column), offset);
        }
        offset += c.len_utf16();
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                    offset += 1;
                }
                line += 1;
                column = 1;
            }
            '\n' | '\u{2028}' | '\u{2029}' => {
                line += 1;
                column = 1;
            }
            _ => column += 1,
        }
    }
    map
}

/// Moves a position in a slice that starts at `start` to the whole source.
const fn shift(position: Position, start: Position) -> (u32, u32) {
    if position.line_number() == 1 {
        (
            start.line_number(),
            start.column_number() + position.column_number() - 1,
        )
    } else {
        (
            start.line_number() + position.line_number() - 1,
            position.column_number(),
        )
    }
}

fn files(args: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for arg in args {
        if let Some(list) = arg.strip_prefix('@') {
            let list = std::fs::read_to_string(list).expect("cannot read the file list");
            files.extend(list.lines().filter(|l| !l.is_empty()).map(PathBuf::from));
        } else {
            files.push(PathBuf::from(arg));
        }
    }
    files
}

fn check(paths: &[PathBuf]) {
    let (mut scripts, mut checked, mut failed) = (0, 0, 0);
    let mut by_kind: HashMap<&str, usize> = HashMap::new();

    for path in paths {
        let mut interner = Interner::default();
        let script = match load(path, &mut interner) {
            Ok(script) => script,
            Err(error) => {
                println!("skip {}: {error}", path.display());
                continue;
            }
        };
        scripts += 1;

        for body in &script.bodies {
            let key = (body.start.line_number(), body.start.column_number());
            let Some(&offset) = script.open_braces.get(&key) else {
                // An arrow function with an expression body.
                continue;
            };
            checked += 1;

            let mut parser = Parser::new(Source::from_utf16(&script.utf16[offset..]));
            if script.module {
                parser.set_module();
            }
            let mut problems = Vec::new();
            match parser.scan_function_body(&mut interner) {
                Err(error) => problems.push(("error", format!("{error}"))),
                Ok(scan) => {
                    let end = shift(scan.end(), body.start);
                    let expected = (body.end.line_number(), body.end.column_number());
                    if end != expected || offset + scan.linear_end().pos() != body.linear_end {
                        problems.push((
                            "end",
                            format!(
                                "ends at {end:?} ({}), the parser at {expected:?} ({})",
                                offset + scan.linear_end().pos(),
                                body.linear_end
                            ),
                        ));
                    }
                    let missing: Vec<_> = body
                        .identifiers
                        .iter()
                        .filter(|sym| scan.identifiers().binary_search(sym).is_err())
                        .map(|sym| interner.resolve_expect(*sym).to_string())
                        .collect();
                    if !missing.is_empty() {
                        problems.push(("identifiers", format!("misses {missing:?}")));
                    }
                    let flags = body.flags - BodyScanFlags::STRICT;
                    if !scan.flags().contains(flags) {
                        problems.push((
                            "flags",
                            format!("has {:?}, the AST {:?}", scan.flags(), body.flags),
                        ));
                    }
                    if scan.flags().contains(BodyScanFlags::STRICT)
                        != body.flags.contains(BodyScanFlags::STRICT)
                    {
                        problems.push(("strict", format!("has {:?}", scan.flags())));
                    }
                }
            }

            if !problems.is_empty() {
                failed += 1;
                for (kind, message) in problems {
                    *by_kind.entry(kind).or_default() += 1;
                    if by_kind[kind] <= 20 {
                        let source: String = String::from_utf16_lossy(
                            &script.utf16[offset..(offset + 120).min(script.utf16.len())],
                        );
                        println!(
                            "{}:{}:{}: {kind}: {message}\n    {source:?}",
                            path.display(),
                            key.0,
                            key.1
                        );
                    }
                }
            }
        }
    }

    println!(
        "{scripts} scripts, {checked} bodies checked, {failed} mismatched; by kind: {by_kind:?}"
    );
}

fn measure(mode: &str, rounds: usize, paths: &[PathBuf]) {
    let mut bodies = 0;
    let mut work = 0usize;
    for path in paths {
        let mut interner = Interner::default();
        let script = load(path, &mut interner).expect("the script parses");
        let top_level: Vec<_> = script
            .bodies
            .iter()
            .filter(|body| body.top_level)
            .filter_map(|body| {
                let key = (body.start.line_number(), body.start.column_number());
                let offset = *script.open_braces.get(&key)?;
                Some((offset, body.linear_end, body))
            })
            .collect();
        bodies += top_level.len();

        for _ in 0..rounds {
            for &(offset, end, body) in &top_level {
                match mode {
                    "scan" => {
                        let mut parser = Parser::new(Source::from_utf16(&script.utf16[offset..]));
                        if script.module {
                            parser.set_module();
                        }
                        let scan = parser
                            .scan_function_body(&mut interner)
                            .expect("the body scans");
                        work += scan.identifiers().len();
                    }
                    "parse" => {
                        let mut parser =
                            Parser::new(Source::from_utf16(&script.utf16[offset + 1..end - 1]));
                        if script.module {
                            parser.set_module();
                        }
                        let parsed = parser
                            .parse_function_body(&mut interner, body.allow_yield, body.allow_await)
                            .expect("the body parses");
                        work += parsed.statements().len();
                    }
                    _ => {}
                }
            }
        }
    }
    println!("{mode}: {bodies} top-level bodies, {rounds} rounds, work {work}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("check") => check(&files(&args[1..])),
        Some("measure") if args.len() >= 3 => {
            let rounds = args[2].parse().expect("rounds is a number");
            measure(&args[1], rounds, &files(&args[3..]));
        }
        _ => eprintln!(
            "usage: scan_bodies check <file>... | measure <none|scan|parse> <rounds> <file>..."
        ),
    }
}

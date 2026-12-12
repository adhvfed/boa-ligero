//! Tests for the parser.

mod format;
mod nesting;

use std::convert::TryInto;

use crate::{Parser, Source};
use boa_ast::{
    Expression, LinearPosition, LinearSpan, Module, ModuleItem, ModuleItemList, Script, Span,
    Statement, StatementList, StatementListItem,
    declaration::{Declaration, LexicalDeclaration, VarDeclaration, Variable},
    expression::{
        Call, Identifier, New, Parenthesized,
        access::SimplePropertyAccess,
        literal::{Literal, ObjectLiteral, PropertyDefinition},
        operator::{
            Assign, Binary, Update,
            assign::AssignOp,
            binary::{ArithmeticOp, BinaryOp, LogicalOp, RelationalOp},
            update::{UpdateOp, UpdateTarget},
        },
    },
    function::{
        ArrowFunction, FormalParameter, FormalParameterList, FormalParameterListFlags,
        FunctionBody, FunctionDeclaration,
    },
    scope::Scope,
    statement::{Block, If, Return, With},
};
use boa_interner::Interner;
use boa_macros::utf16;
use indoc::indoc;

const PSEUDO_LINEAR_POS: LinearPosition = LinearPosition::new(0);
const EMPTY_LINEAR_SPAN: LinearSpan = LinearSpan::new(PSEUDO_LINEAR_POS, PSEUDO_LINEAR_POS);

/// Checks that the given JavaScript string gives the expected expression.
#[track_caller]
pub(super) fn check_script_parser<L>(js: &str, expr: L, interner: &mut Interner)
where
    L: Into<Box<[StatementListItem]>>,
{
    let mut script = Script::new(StatementList::from((expr.into(), PSEUDO_LINEAR_POS)));
    let scope = Scope::new_global();
    script
        .analyze_scope(&scope, interner)
        .expect("failed to analyze script");
    assert_eq!(
        Parser::new(Source::from_bytes(js))
            .parse_script(&Scope::new_global(), interner)
            .expect("failed to parse"),
        script,
    );
}

/// Checks that the given JavaScript string gives the expected expression.
#[track_caller]
pub(super) fn check_module_parser<L>(js: &str, expr: L, interner: &mut Interner)
where
    L: Into<Box<[ModuleItem]>>,
{
    let mut module = Module::new(ModuleItemList::from(expr.into()));
    let scope = Scope::new_global();
    module
        .analyze_scope(&scope, interner)
        .expect("failed to analyze");
    assert_eq!(
        Parser::new(Source::from_bytes(js))
            .parse_module(&Scope::new_global(), interner)
            .expect("failed to parse"),
        module,
    );
}

/// Checks that the given javascript string creates a parse error.
#[track_caller]
pub(super) fn check_invalid_script(js: &str) {
    assert!(
        Parser::new(Source::from_bytes(js))
            .parse_script(&Scope::new_global(), &mut Interner::default())
            .is_err()
    );
}

/// Should be parsed as `new Class().method()` instead of `new (Class().method())`
#[test]
fn check_construct_call_precedence() {
    let interner = &mut Interner::default();
    check_script_parser(
        "new Date().getTime()",
        vec![
            Statement::Expression(
                Call::new(
                    Expression::PropertyAccess(
                        SimplePropertyAccess::new(
                            New::from(Call::new(
                                Identifier::new(
                                    interner.get_or_intern_static("Date", utf16!("Date")),
                                    Span::new((1, 5), (1, 9)),
                                )
                                .into(),
                                Box::default(),
                                Span::new((1, 1), (1, 11)),
                            ))
                            .into(),
                            Identifier::new(
                                interner.get_or_intern_static("getTime", utf16!("getTime")),
                                Span::new((1, 12), (1, 19)),
                            ),
                        )
                        .into(),
                    ),
                    Box::default(),
                    Span::new((1, 19), (1, 21)),
                )
                .into(),
            )
            .into(),
        ],
        interner,
    );
}

#[test]
fn assign_operator_precedence() {
    let interner = &mut Interner::default();
    check_script_parser(
        "a = a + 1",
        vec![
            Statement::Expression(Expression::from(Assign::new(
                AssignOp::Assign,
                Identifier::new(
                    interner.get_or_intern_static("a", utf16!("a")),
                    Span::new((1, 1), (1, 2)),
                )
                .into(),
                Binary::new(
                    ArithmeticOp::Add.into(),
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    )
                    .into(),
                    Literal::new(1, Span::new((1, 9), (1, 10))).into(),
                )
                .into(),
            )))
            .into(),
        ],
        interner,
    );
}

#[test]
fn hoisting() {
    let interner = &mut Interner::default();
    let hello = interner.get_or_intern_static("hello", utf16!("hello"));
    let a = interner.get_or_intern_static("a", utf16!("a"));
    check_script_parser(
        indoc! {"
            var a = hello();
            a++;

            function hello() { return 10 }
        "},
        vec![
            Statement::Var(VarDeclaration(
                vec![Variable::from_identifier(
                    Identifier::new(a, Span::new((1, 5), (1, 6))),
                    Some(
                        Call::new(
                            Identifier::new(hello, Span::new((1, 9), (1, 14))).into(),
                            Box::default(),
                            Span::new((1, 14), (1, 16)),
                        )
                        .into(),
                    ),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Statement::Expression(
                Update::new(
                    UpdateOp::IncrementPost,
                    UpdateTarget::Identifier(Identifier::new(a, Span::new((2, 1), (2, 2)))),
                    Span::new((2, 1), (2, 4)),
                )
                .into(),
            )
            .into(),
            Declaration::FunctionDeclaration(FunctionDeclaration::new(
                Identifier::new(hello, Span::new((4, 10), (4, 15))),
                FormalParameterList::default(),
                FunctionBody::new(
                    StatementList::new(
                        [Statement::Return(Return::new(Some(
                            Literal::new(10, Span::new((4, 27), (4, 29))).into(),
                        )))
                        .into()],
                        PSEUDO_LINEAR_POS,
                        false,
                    ),
                    Span::new((4, 18), (4, 31)),
                ),
                EMPTY_LINEAR_SPAN,
            ))
            .into(),
        ],
        interner,
    );

    let interner = &mut Interner::default();
    let a = interner.get_or_intern_static("a", utf16!("a"));
    check_script_parser(
        indoc! {"
            a = 10;
            a++;

            var a;
        "},
        vec![
            Statement::Expression(Expression::from(Assign::new(
                AssignOp::Assign,
                Identifier::new(a, Span::new((1, 1), (1, 2))).into(),
                Literal::new(10, Span::new((1, 5), (1, 7))).into(),
            )))
            .into(),
            Statement::Expression(
                Update::new(
                    UpdateOp::IncrementPost,
                    UpdateTarget::Identifier(Identifier::new(a, Span::new((2, 1), (2, 2)))),
                    Span::new((2, 1), (2, 4)),
                )
                .into(),
            )
            .into(),
            Statement::Var(VarDeclaration(
                vec![Variable::from_identifier(
                    Identifier::new(a, Span::new((4, 5), (4, 6))),
                    None,
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn ambiguous_regex_divide_expression() {
    let s = "1 / a === 1 / b";

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Statement::Expression(Expression::from(Binary::new(
                RelationalOp::StrictEqual.into(),
                Binary::new(
                    ArithmeticOp::Div.into(),
                    Literal::new(1, Span::new((1, 1), (1, 2))).into(),
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    )
                    .into(),
                )
                .into(),
                Binary::new(
                    ArithmeticOp::Div.into(),
                    Literal::new(1, Span::new((1, 11), (1, 12))).into(),
                    Identifier::new(
                        interner.get_or_intern_static("b", utf16!("b")),
                        Span::new((1, 15), (1, 16)),
                    )
                    .into(),
                )
                .into(),
            )))
            .into(),
        ],
        interner,
    );
}

#[test]
fn two_divisions_in_expression() {
    let s = "a !== 0 || 1 / a === 1 / b;";

    let interner = &mut Interner::default();
    let a = interner.get_or_intern_static("a", utf16!("a"));
    check_script_parser(
        s,
        vec![
            Statement::Expression(Expression::from(Binary::new(
                LogicalOp::Or.into(),
                Binary::new(
                    RelationalOp::StrictNotEqual.into(),
                    Identifier::new(a, Span::new((1, 1), (1, 2))).into(),
                    Literal::new(0, Span::new((1, 7), (1, 8))).into(),
                )
                .into(),
                Binary::new(
                    RelationalOp::StrictEqual.into(),
                    Binary::new(
                        ArithmeticOp::Div.into(),
                        Literal::new(1, Span::new((1, 12), (1, 13))).into(),
                        Identifier::new(a, Span::new((1, 16), (1, 17))).into(),
                    )
                    .into(),
                    Binary::new(
                        ArithmeticOp::Div.into(),
                        Literal::new(1, Span::new((1, 22), (1, 23))).into(),
                        Identifier::new(
                            interner.get_or_intern_static("b", utf16!("b")),
                            Span::new((1, 26), (1, 27)),
                        )
                        .into(),
                    )
                    .into(),
                )
                .into(),
            )))
            .into(),
        ],
        interner,
    );
}

#[test]
fn comment_semi_colon_insertion() {
    let s = indoc! {"
        let a = 10 // Comment
        let b = 20;
    "};

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    ),
                    Some(Literal::new(10, Span::new((1, 9), (1, 11))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("b", utf16!("b")),
                        Span::new((2, 5), (2, 6)),
                    ),
                    Some(Literal::new(20, Span::new((2, 9), (2, 11))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn multiline_comment_semi_colon_insertion() {
    let s = indoc! {"
        let a = 10 /* Test
        Multiline
        Comment
        */ let b = 20;
    "};

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    ),
                    Some(Literal::new(10, Span::new((1, 9), (1, 11))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("b", utf16!("b")),
                        Span::new((4, 8), (4, 9)),
                    ),
                    Some(Literal::new(20, Span::new((4, 12), (4, 14))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn multiline_comment_no_lineterminator() {
    let s = indoc! {"
        let a = 10; /* Test comment */ let b = 20;
    "};

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    ),
                    Some(Literal::new(10, Span::new((1, 9), (1, 11))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("b", utf16!("b")),
                        Span::new((1, 36), (1, 37)),
                    ),
                    Some(Literal::new(20, Span::new((1, 40), (1, 42))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn assignment_line_terminator() {
    let s = indoc! {"
        let a = 3;

        a =
        5;
    "};

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("a", utf16!("a")),
                        Span::new((1, 5), (1, 6)),
                    ),
                    Some(Literal::new(3, Span::new((1, 9), (1, 10))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Statement::Expression(Expression::from(Assign::new(
                AssignOp::Assign,
                Identifier::new(
                    interner.get_or_intern_static("a", utf16!("a")),
                    Span::new((3, 1), (3, 2)),
                )
                .into(),
                Literal::new(5, Span::new((4, 1), (4, 2))).into(),
            )))
            .into(),
        ],
        interner,
    );
}

#[test]
fn assignment_multiline_terminator() {
    let s = indoc! {"
        let a = 3;


        a =


        5;
    "};

    let interner = &mut Interner::default();
    let a = interner.get_or_intern_static("a", utf16!("a"));
    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(a, Span::new((1, 5), (1, 6))),
                    Some(Literal::new(3, Span::new((1, 9), (1, 10))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Statement::Expression(Expression::from(Assign::new(
                AssignOp::Assign,
                Identifier::new(a, Span::new((4, 1), (4, 2))).into(),
                Literal::new(5, Span::new((7, 1), (7, 2))).into(),
            )))
            .into(),
        ],
        interner,
    );
}

#[test]
fn bracketed_expr() {
    let s = "(b)";

    let interner = &mut Interner::default();
    check_script_parser(
        s,
        vec![
            Statement::Expression(
                Parenthesized::new(
                    Identifier::new(
                        interner.get_or_intern_static("b", utf16!("b")),
                        Span::new((1, 2), (1, 3)),
                    )
                    .into(),
                    Span::new((1, 1), (1, 4)),
                )
                .into(),
            )
            .into(),
        ],
        interner,
    );
}

#[test]
fn increment_in_comma_op() {
    let s = "(b++, b)";

    let interner = &mut Interner::default();
    let b = interner.get_or_intern_static("b", utf16!("b"));
    check_script_parser(
        s,
        vec![
            Statement::Expression(
                Parenthesized::new(
                    Binary::new(
                        BinaryOp::Comma,
                        Update::new(
                            UpdateOp::IncrementPost,
                            UpdateTarget::Identifier(Identifier::new(b, Span::new((1, 2), (1, 3)))),
                            Span::new((1, 2), (1, 5)),
                        )
                        .into(),
                        Identifier::new(b, Span::new((1, 7), (1, 8))).into(),
                    )
                    .into(),
                    Span::new((1, 1), (1, 9)),
                )
                .into(),
            )
            .into(),
        ],
        interner,
    );
}

#[test]
fn spread_in_object() {
    let s = indoc! {"
        let x = {
            a: 1,
            ...b,
        }
    "};

    let interner = &mut Interner::default();

    let object_properties = vec![
        PropertyDefinition::Property(
            Identifier::new(
                interner.get_or_intern_static("a", utf16!("a")),
                Span::new((2, 5), (2, 6)),
            )
            .into(),
            Literal::new(1, Span::new((2, 8), (2, 9))).into(),
        ),
        PropertyDefinition::SpreadObject(
            Identifier::new(
                interner.get_or_intern_static("b", utf16!("b")),
                Span::new((3, 8), (3, 9)),
            )
            .into(),
        ),
    ];

    check_script_parser(
        s,
        vec![
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(
                        interner.get_or_intern_static("x", utf16!("x")),
                        Span::new((1, 5), (1, 6)),
                    ),
                    Some(
                        ObjectLiteral::new_with_trailing_comma(
                            object_properties,
                            true,
                            Span::new((1, 9), (4, 2)),
                        )
                        .into(),
                    ),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn spread_in_arrow_function() {
    let s = indoc! {r#"
        (...b) => {
            b
        }
    "#};

    let interner = &mut Interner::default();
    let b = interner.get_or_intern_static("b", utf16!("b"));
    let params = FormalParameterList::from(FormalParameter::new(
        Variable::from_identifier(Identifier::new(b, Span::new((1, 5), (1, 6))), None),
        true,
    ));
    assert_eq!(params.flags(), FormalParameterListFlags::HAS_REST_PARAMETER);
    assert_eq!(params.length(), 0);
    check_script_parser(
        s,
        vec![
            Statement::Expression(
                ArrowFunction::new(
                    None,
                    params,
                    FunctionBody::new(
                        StatementList::new(
                            [Statement::Expression(
                                Identifier::new(b, Span::new((2, 5), (2, 6))).into(),
                            )
                            .into()],
                            PSEUDO_LINEAR_POS,
                            false,
                        ),
                        Span::new((1, 11), (3, 2)),
                    ),
                    EMPTY_LINEAR_SPAN,
                    Span::new((1, 1), (3, 2)),
                )
                .into(),
            )
            .into(),
        ],
        interner,
    );
}

#[test]
fn empty_statement() {
    let interner = &mut Interner::default();
    let a = interner.get_or_intern_static("a", utf16!("a"));
    check_script_parser(
        indoc! {"
            ;;var a = 10;
            if(a) ;
        "},
        vec![
            Statement::Empty.into(),
            Statement::Empty.into(),
            Statement::Var(VarDeclaration(
                vec![Variable::from_identifier(
                    Identifier::new(a, Span::new((1, 7), (1, 8))),
                    Some(Literal::new(10, Span::new((1, 11), (1, 13))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
            Statement::If(If::new(
                Identifier::new(a, Span::new((2, 4), (2, 5))).into(),
                Statement::Empty,
                None,
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn empty_statement_ends_directive_prologues() {
    let interner = &mut Interner::default();
    let a = interner.get_or_intern_static("a", utf16!("a"));
    let use_strict = interner.get_or_intern_static("use strict", utf16!("use strict"));
    let public = interner.get_or_intern_static("public", utf16!("public"));
    check_script_parser(
        indoc! {r#"
            "a";
            ;
            "use strict";
            let public = 5;
        "#},
        vec![
            Statement::Expression(Literal::new(a, Span::new((1, 1), (1, 4))).into()).into(),
            Statement::Empty.into(),
            Statement::Expression(Literal::new(use_strict, Span::new((3, 1), (3, 13))).into())
                .into(),
            Declaration::Lexical(LexicalDeclaration::Let(
                vec![Variable::from_identifier(
                    Identifier::new(public, Span::new((4, 5), (4, 11))),
                    Some(Literal::new(5, Span::new((4, 14), (4, 15))).into()),
                )]
                .try_into()
                .unwrap(),
            ))
            .into(),
        ],
        interner,
    );
}

#[test]
fn hashbang_use_strict_no_with() {
    check_script_parser(
        r#"#!\"use strict"
        "#,
        vec![],
        &mut Interner::default(),
    );
}

#[test]
fn hashbang_use_strict_with_with_statement() {
    check_script_parser(
        indoc! {r#"
            #!\"use strict"
            with({}) {}
        "#},
        vec![
            Statement::With(With::new(
                ObjectLiteral::new([], Span::new((2, 6), (2, 8))).into(),
                Block::from(StatementList::new([], LinearPosition::new(27), false)).into(),
            ))
            .into(),
        ],
        &mut Interner::default(),
    );
}

#[test]
fn hashbang_comment() {
    check_script_parser(r"#!Comment Here", vec![], &mut Interner::default());
}

#[test]
fn deny_unicode_escape_in_false_expression() {
    check_invalid_script(r"let x = f\u{61}lse;");
}

#[test]
fn deny_unicode_escape_in_true_expression() {
    check_invalid_script(r"let x = tru\u{65};");
}

#[test]
fn deny_unicode_escape_in_null_expression() {
    check_invalid_script(r"let x = n\u{75}ll;");
}

#[test]
fn stress_test_operations() {
    let src = ("1 * 2 + /* comment why not */ 3 / 4 % 5 + ".repeat(1_000)
        + "1; // end of line\n\n")
        .repeat(1_000);

    assert!(
        Parser::new(Source::from_bytes(&src))
            .parse_script(&Scope::new_global(), &mut Interner::default())
            .is_ok()
    );
}

#[test]
fn debugger_statement() {
    check_script_parser(
        "debugger;",
        vec![Statement::Debugger.into()],
        &mut Interner::default(),
    );

    check_script_parser(
        "debugger",
        vec![Statement::Debugger.into()],
        &mut Interner::default(),
    );

    check_invalid_script("!debugger");

    check_invalid_script("let x = debugger;");

    check_invalid_script("debugger + debugger");
}

#[test]
fn invalid_arrow_function() {
    check_invalid_script(r#"(!()=>"#);
    check_invalid_script(r#"!()=>{}"#);
}

/// `{ a = 1 }` is only valid as an assignment target. It is an early error in
/// every other place, however deep inside functions and arrow functions.
#[test]
fn invalid_cover_initialized_name_in_nested_code() {
    check_invalid_script("function f() { function g() { ({a = 1}); } }");
    check_invalid_script("function f() { function g(p = {a = 1}) {} }");
    check_invalid_script("function f() { return x => y => ({a = 1}); }");
    check_invalid_script("var f = async () => ({a = 1});");
    check_invalid_script("var f = () => [({a = 1})];");
    check_invalid_script("function f() { class C { x = {a = 1}; } }");
    check_invalid_script("class C { static { ({a = 1}); } }");
    check_invalid_script("var o = { get g() { return {a = 1}; } };");
    check_invalid_script("({a = 1});");
    check_invalid_script("({a = 1} = {}); ({b = 2});");
    check_invalid_script("function f() { ({a = 1} = {}); return {b = 2}; }");
}

#[test]
fn cover_initialized_name_as_assignment_target() {
    for js in [
        "function f() { ({a = 1} = {}); }",
        "var f = () => ({a = 1} = {});",
        "var f = async ({a = 1}) => a;",
        "function f() { return x => ({b: ({a = 1} = {})}); }",
        "var o = { a, b: 1, c() {}, ...d };",
    ] {
        assert!(
            Parser::new(Source::from_bytes(js))
                .parse_script(&Scope::new_global(), &mut Interner::default())
                .is_ok(),
            "{js}"
        );
    }
}

/// Parses `js` and returns whether its first statement, a function declaration,
/// keeps its function scope after scope analysis.
fn function_declaration_requires_function_scope(js: &str) -> bool {
    let script = Parser::new(Source::from_bytes(js))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect("failed to parse");
    let Some(StatementListItem::Declaration(declaration)) = script.statements().first() else {
        panic!("{js}: the first statement is not a declaration");
    };
    let Declaration::FunctionDeclaration(function) = declaration.as_ref() else {
        panic!("{js}: the first statement is not a function declaration");
    };
    function.scopes().requires_function_scope()
}

/// Parses `js` and returns whether the method `m` of the object literal in its
/// first statement, `var o = { m() {...} }`, keeps its function scope.
fn object_method_requires_function_scope(js: &str) -> bool {
    let script = Parser::new(Source::from_bytes(js))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect("failed to parse");
    let Some(StatementListItem::Statement(statement)) = script.statements().first() else {
        panic!("{js}: the first statement is not a statement");
    };
    let Statement::Var(VarDeclaration(list)) = statement.as_ref() else {
        panic!("{js}: the first statement is not a `var` declaration");
    };
    let Some(Expression::ObjectLiteral(object)) = list.as_ref()[0].init() else {
        panic!("{js}: the variable is not initialized with an object literal");
    };
    let Some(PropertyDefinition::MethodDefinition(method)) = object.properties().first() else {
        panic!("{js}: the first property is not a method");
    };
    method.scopes().requires_function_scope()
}

/// A function that uses `new.target`, itself or from an arrow function, needs its
/// function scope even when all its bindings are local.
#[test]
fn new_target_requires_function_scope() {
    for js in [
        "function f() { return new.target; }",
        "function f(a = new.target) { return a; }",
        "function f() { return () => new.target; }",
        "function f(a = () => new.target) { return a; }",
        "function f() { return () => () => new.target; }",
        "function f() { return class extends new.target {}; }",
        "function f() { return { [new.target]: 1 }; }",
        "function f() { return class { [new.target] = 1; }; }",
    ] {
        assert!(function_declaration_requires_function_scope(js), "{js}");
    }
    for js in [
        "function f() { return 1; }",
        "function f() { return function () { return new.target; }; }",
        "function f() { function g() { return new.target; } return g; }",
        "function f() { return { m() { return new.target; } }; }",
        "function f() { return class { x = new.target; }; }",
        "function f() { return class { static { new.target; } }; }",
        "function f() { return class { constructor() { new.target; } }; }",
    ] {
        assert!(!function_declaration_requires_function_scope(js), "{js}");
    }
}

/// A method that uses `super`, itself or from an arrow function, needs its
/// function scope even when all its bindings are local.
#[test]
fn super_requires_function_scope() {
    for js in [
        "var o = { m() { return super.x; } };",
        "var o = { m(a = super.x) { return a; } };",
        "var o = { m() { return () => super.x; } };",
        "var o = { m() { return { [super.k]: 1 }; } };",
        "var o = { m() { return class extends super.base {}; } };",
        "var o = { m() { return class { [super.k]() {} }; } };",
    ] {
        assert!(object_method_requires_function_scope(js), "{js}");
    }
    for js in [
        "var o = { m() { return 1; } };",
        "var o = { m() { return { n() { return super.y; } }; } };",
        "var o = { m() { return class { x = super.z; }; } };",
        "var o = { m() { return class { #p = super.z; }; } };",
        "var o = { m() { return class { static { super.z; } }; } };",
    ] {
        assert!(!object_method_requires_function_scope(js), "{js}");
    }
}

/// Parses `js` and returns whether its first statement, a function declaration,
/// contains a direct `eval`.
fn function_declaration_contains_direct_eval(js: &str) -> bool {
    let script = Parser::new(Source::from_bytes(js))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect("failed to parse");
    let Some(StatementListItem::Declaration(declaration)) = script.statements().first() else {
        panic!("{js}: the first statement is not a declaration");
    };
    let Declaration::FunctionDeclaration(function) = declaration.as_ref() else {
        panic!("{js}: the first statement is not a function declaration");
    };
    function.contains_direct_eval()
}

/// A direct `eval` inside arrow functions counts for the enclosing function,
/// however deeply the arrow functions nest.
#[test]
fn direct_eval_in_arrow_functions() {
    for js in [
        "function f() { return () => eval('a'); }",
        "function f() { return () => () => eval('a'); }",
        "function f() { return async () => () => eval('a'); }",
        "function f() { return (x = eval('a')) => x; }",
        "function f() { return (x = () => eval('a')) => x; }",
        "function f() { return () => { { eval('a'); } }; }",
        "function f() { return [() => 1, () => eval('a')]; }",
        "function f() { return () => function () { eval('a'); }; }",
        // A nested method can still reach bindings in f through direct eval.
        "function f() { return () => ({ m() { eval('a'); } }); }",
    ] {
        assert!(function_declaration_contains_direct_eval(js), "{js}");
    }
    for js in [
        "function f() { return () => () => (0, eval)('a'); }",
        "function f() { return () => () => a; }",
        "function f() { return () => ({ m() { (0, eval)('a'); } }); }",
    ] {
        assert!(!function_declaration_contains_direct_eval(js), "{js}");
    }
}

/// `super` is an early error in a function that is not a method, also when
/// other functions and methods surround it.
#[test]
fn super_in_functions() {
    for js in [
        "function f() { super.x; }",
        "function f(a = super.x) {}",
        "function f() { return () => super.x; }",
        "var f = function () { super.x; };",
        "var f = function* () { super.x; };",
        "var f = async function () { super.x; };",
        "var f = async function* () { super.x; };",
        "function* g(a = super.x) {}",
        "async function f() { await super.x; }",
        "var o = { m() { function f() { super.x; } } };",
        "var o = { m() { return function () { super.x; }; } };",
        "function f() { var o = { m() { super.x; } }; function g() { super.y; } }",
        "function f() {} function g() { super.x; }",
        "function f() { super(); }",
        "class C { m() { function f() { super.x; } } }",
    ] {
        check_invalid_script(js);
    }
    for js in [
        "var o = { m() { function f() {} return super.x; } };",
        "var o = { m() { return super.x + (function () { return 1; })(); } };",
        "var o = { m() { return function () { return { n() { return super.x; } }; }; } };",
        "function f() { return { m() { return super.x; } }; }",
        "function f() { return class extends Object { constructor() { super(); } }; }",
        "function f() {} var o = { m() { super.x; } }; function g() {}",
    ] {
        assert!(
            Parser::new(Source::from_bytes(js))
                .parse_script(&Scope::new_global(), &mut Interner::default())
                .is_ok(),
            "{js}"
        );
    }
}

/// Parses `js` and returns whether all bindings of the function scope of its
/// first statement, a function declaration, stay local after scope analysis.
fn function_declaration_bindings_local(js: &str) -> bool {
    let script = Parser::new(Source::from_bytes(js))
        .parse_script(&Scope::new_global(), &mut Interner::default())
        .expect("failed to parse");
    let Some(StatementListItem::Declaration(declaration)) = script.statements().first() else {
        panic!("{js}: the first statement is not a declaration");
    };
    let Declaration::FunctionDeclaration(function) = declaration.as_ref() else {
        panic!("{js}: the first statement is not a function declaration");
    };
    function.scopes().function_scope().all_bindings_local()
}

/// A binding escapes its function when a nested function uses it, or when a
/// direct `eval`, a `with` statement or a mapped `arguments` object can reach it.
#[test]
fn function_bindings_escape() {
    for js in [
        "function f() { var a = 1; return a; }",
        "function f(a) { return a; }",
        "function f() { var a = 1; { let b = a; } return a; }",
        "function f() { var a = 1; return function () { var a = 2; return a; }; }",
        "function f(a) { 'use strict'; return arguments[0] + a; }",
        "function f() { var a = 1; return () => { var b = 2; return b; }; }",
    ] {
        assert!(function_declaration_bindings_local(js), "{js}");
    }
    for js in [
        "function f() { var a = 1; return () => a; }",
        "function f() { var a = 1; return function () { return a; }; }",
        "function f() { var a = 1; return () => () => a; }",
        "function f() { var a = 1; eval(''); return a; }",
        "function f() { var a = 1; { eval(''); } return a; }",
        "function f() { var a = 1; return () => eval(''); }",
        "function f(o) { var a = 1; with (o) { a; } }",
        "function f(a) { return arguments[0] + a; }",
        "function f() { var a = 1; class C { x = a; } return C; }",
        "function f() { var a = 1; return { m() { return a; } }; }",
    ] {
        assert!(!function_declaration_bindings_local(js), "{js}");
    }
}

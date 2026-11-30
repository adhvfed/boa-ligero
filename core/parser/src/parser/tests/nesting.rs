//! Tests for the limits on how deeply the source can nest.
//!
//! Each test runs on a thread with a small native stack, so a parser that keeps
//! the nesting on the native stack would abort the whole test process.

use crate::{Error, MAX_NESTING_DEPTH, MAX_TREE_HEIGHT, Parser, Source};
use boa_ast::scope::Scope;
use boa_interner::Interner;
use std::{sync::Mutex, thread};

/// The size of the native stack of the threads that run the tests.
const STACK_SIZE: usize = 2 * 1024 * 1024;

/// Parsing source at the limit uses a lot of memory in a build without optimizations. The
/// tests wait for each other, so that only one of them parses at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Parses `source` as a script on a thread with a small stack.
fn parse(source: String) -> Result<(), Error> {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(move || {
            let mut interner = Interner::default();
            Parser::new(Source::from_bytes(&source))
                .parse_script(&Scope::new_global(), &mut interner)
                .map(|_| ())
        })
        .expect("the thread should start")
        .join()
        .expect("the thread should not panic")
}

/// A kind of nesting. `source(n)` nests `n` times, and each repeat counts as
/// `levels` levels of nesting.
struct Kind {
    name: &'static str,
    source: fn(usize) -> String,
    levels: usize,
}

const NESTING_KINDS: &[Kind] = &[
    Kind {
        name: "array",
        source: |n| format!("{}{}", "[".repeat(n), "]".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "parentheses",
        source: |n| format!("{}1{}", "(".repeat(n), ")".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "object",
        source: |n| format!("({}1{})", "{a:".repeat(n), "}".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "block",
        source: |n| format!("{}{}", "{".repeat(n), "}".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "function expression",
        source: |n| format!("{}{}", "(function(){".repeat(n), "})".repeat(n)),
        levels: 4,
    },
    Kind {
        name: "function declaration",
        source: |n| format!("{}{}", "function f(){".repeat(n), "}".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "arrow function",
        source: |n| format!("{}1", "()=>".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "unary operator",
        source: |n| format!("{}1", "!".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "template",
        source: |n| format!("{}1{}", "`${".repeat(n), "}`".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "exponent",
        source: |n| format!("1{}", "**1".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "new",
        source: |n| format!("{}Object", "new ".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "call argument",
        source: |n| format!("{}1{}", "f(".repeat(n), ")".repeat(n)),
        levels: 1,
    },
    Kind {
        name: "binding pattern",
        source: |n| format!("var {}a{}=[]", "[".repeat(n), "]".repeat(n)),
        levels: 1,
    },
];

/// The name of a chain, and the source of a chain with the number of parts.
type Chain = (&'static str, fn(usize) -> String);

/// Chains of operators that the parser builds in a loop. Each repeat adds one to the
/// height of the tree.
const CHAIN_KINDS: &[Chain] = &[
    ("binary operator", |n| format!("1{}", "+1".repeat(n))),
    ("logical and", |n| format!("1{}", "&&1".repeat(n))),
    ("comma", |n| format!("1{}", ",1".repeat(n))),
    ("member access", |n| format!("q{}", ".q".repeat(n))),
    ("computed member access", |n| {
        format!("q{}", "[0]".repeat(n))
    }),
    ("call", |n| format!("f{}", "()".repeat(n))),
    ("tagged template", |n| format!("t{}", "``".repeat(n))),
];

#[test]
fn nesting_just_under_the_limit_parses() {
    for kind in NESTING_KINDS {
        let n = MAX_NESTING_DEPTH as usize / kind.levels - 5;
        assert!(
            parse((kind.source)(n)).is_ok(),
            "{} nested {n} times should parse",
            kind.name
        );
    }
}

#[test]
fn nesting_over_the_limit_is_an_error() {
    for kind in NESTING_KINDS {
        let n = MAX_NESTING_DEPTH as usize / kind.levels + 5;
        assert!(
            matches!(parse((kind.source)(n)), Err(Error::NestingTooDeep)),
            "{} nested {n} times should be too deep",
            kind.name
        );
    }
}

#[test]
fn the_first_array_over_the_limit_is_an_error() {
    // The statement that holds the array is one level.
    let n = MAX_NESTING_DEPTH as usize - 1;
    assert!(parse(format!("{}{}", "[".repeat(n), "]".repeat(n))).is_ok());
    assert!(matches!(
        parse(format!("{}{}", "[".repeat(n + 1), "]".repeat(n + 1))),
        Err(Error::NestingTooDeep)
    ));
}

#[test]
fn chains_just_under_the_limit_parse() {
    for (name, source) in CHAIN_KINDS {
        let n = MAX_TREE_HEIGHT as usize - 10;
        assert!(parse(source(n)).is_ok(), "{name} of {n} parts should parse");
    }
}

#[test]
fn chains_over_the_limit_are_an_error() {
    for (name, source) in CHAIN_KINDS {
        for n in [MAX_TREE_HEIGHT as usize + 10, 100_000] {
            assert!(
                matches!(parse(source(n)), Err(Error::NestingTooDeep)),
                "{name} of {n} parts should be too tall"
            );
        }
    }
}

#[test]
fn the_first_chain_over_the_limit_is_an_error() {
    // A statement that holds the chain is a level above it.
    let n = MAX_TREE_HEIGHT as usize - 2;
    assert!(parse(format!("1{}", "+1".repeat(n))).is_ok());
    assert!(matches!(
        parse(format!("1{}", "+1".repeat(n + 1))),
        Err(Error::NestingTooDeep)
    ));
}

#[test]
fn nesting_of_100000_levels_is_an_error() {
    for kind in NESTING_KINDS {
        assert!(
            matches!(parse((kind.source)(100_000)), Err(Error::NestingTooDeep)),
            "{} nested 100000 times should be too deep",
            kind.name
        );
    }
}

#[test]
fn chains_count_along_every_path_of_the_tree() {
    // Arrays that each hold a chain: the height of the tree is the nesting of the
    // arrays plus the length of the longest chain below them, not the larger one.
    let arrays = 3_000;
    let fits = MAX_TREE_HEIGHT as usize - arrays - 10;
    let source = |chain: usize| {
        format!(
            "{}1{}{}",
            "[".repeat(arrays),
            "+1".repeat(chain),
            "]".repeat(arrays)
        )
    };
    assert!(parse(source(fits)).is_ok());
    assert!(matches!(
        parse(source(MAX_TREE_HEIGHT as usize - arrays + 10)),
        Err(Error::NestingTooDeep)
    ));

    // A chain whose first operand holds another chain: the path from the top goes
    // through both chains.
    let source = format!("(1{}){}", "+1".repeat(6_000), "+1".repeat(6_000));
    assert!(matches!(parse(source), Err(Error::NestingTooDeep)));
    let source = format!("(1{}){}", "+1".repeat(4_000), "+1".repeat(4_000));
    assert!(parse(source).is_ok());
}

#[test]
fn many_parts_of_a_flat_expression_parse() {
    // Generated code has concatenations and `else if` chains with thousands of parts.
    let parts = 3_000;
    assert!(parse(format!("'a'{}", "+'a'".repeat(parts))).is_ok());
    assert!(parse(format!("{};", "if(0){}else ".repeat(parts))).is_ok());
    assert!(parse(format!("x{}", ".y".repeat(parts))).is_ok());
    assert!(parse(format!("[{}]", "1,".repeat(20_000))).is_ok());
    assert!(parse(format!("f({})", "1,".repeat(20_000))).is_ok());
    assert!(parse("a;\n".repeat(20_000)).is_ok());
}

#[test]
fn a_wide_expression_does_not_count_as_a_tall_one() {
    // Each element is a short chain. Their heights do not add up.
    let element = "a.b.c.d.e.f.g.h.i.j";
    assert!(parse(format!("[{}]", format!("{element},").repeat(5_000))).is_ok());
    assert!(parse(format!("1{}", format!("+{element}").repeat(3_000))).is_ok());
}

#[test]
fn long_chains_that_the_grammar_makes_with_recursion_parse() {
    // Each part of these chains is a recursive call of the parser, but a light one, so
    // as many parts as the tree allows can follow each other.
    let parts = 9_000;
    let kinds: [(&str, String); 4] = [
        ("else if", format!("{};", "if(0){}else ".repeat(parts))),
        ("logical or", format!("0{}", "||0".repeat(parts))),
        ("conditional", format!("{}1", "1?1:".repeat(parts))),
        ("assignment", format!("var x;{}1", "x=".repeat(parts))),
    ];
    for (name, source) in kinds {
        assert!(
            parse(source).is_ok(),
            "{name} of {parts} parts should parse"
        );
    }
}

#[test]
fn recursive_chains_over_the_limit_are_an_error() {
    let kinds: [(&str, fn(usize) -> String); 4] = [
        ("else if", |n| format!("{};", "if(0){}else ".repeat(n))),
        ("logical or", |n| format!("0{}", "||0".repeat(n))),
        ("conditional", |n| format!("{}1", "1?1:".repeat(n))),
        ("assignment", |n| format!("var x;{}1", "x=".repeat(n))),
    ];
    for (name, source) in kinds {
        for n in [MAX_TREE_HEIGHT as usize + 10, 100_000] {
            assert!(
                matches!(parse(source(n)), Err(Error::NestingTooDeep)),
                "{name} of {n} parts should be too deep"
            );
        }
    }
}

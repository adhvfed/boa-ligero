use boa_ast::Position;

use super::{Entry, SourceMap, SourcePath};

fn find_entry(entries: &[Entry], pc: u32) -> Option<Position> {
    SourceMap::new(entries, SourcePath::None).find(pc)
}

#[test]
fn find_empty() {
    let entries = &[];

    assert_eq!(find_entry(entries, 0), None);
}

#[test]
fn find_unit_ranges() {
    let entries = &[
        Entry {
            pc: 0,
            position: Some((1, 1).into()),
        },
        Entry {
            pc: 1,
            position: Some((2, 1).into()),
        },
        Entry {
            pc: 2,
            position: Some((3, 1).into()),
        },
        Entry {
            pc: 3,
            position: Some((4, 1).into()),
        },
    ];

    assert_eq!(find_entry(entries, 0), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 1), Some((2, 1).into()));
    assert_eq!(find_entry(entries, 2), Some((3, 1).into()));
    assert_eq!(find_entry(entries, 3), Some((4, 1).into()));

    assert_eq!(find_entry(entries, 4), Some((4, 1).into()));
    assert_eq!(find_entry(entries, u32::MAX), Some((4, 1).into()));
}

#[test]
fn find_before_first_entry() {
    let entries = &[Entry {
        pc: 10,
        position: Some((1, 1).into()),
    }];

    assert_eq!(find_entry(entries, 0), None);
    assert_eq!(find_entry(entries, 5), None);
    assert_eq!(find_entry(entries, 10), Some((1, 1).into()));
}

#[test]
fn find_past_last_entry() {
    let entries = &[Entry {
        pc: 0,
        position: Some((1, 1).into()),
    }];

    assert_eq!(find_entry(entries, 0), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 10), Some((1, 1).into()));
    assert_eq!(find_entry(entries, u32::MAX), Some((1, 1).into()));
}

#[test]
fn find_wide_spaced_ranges_odd() {
    let entries = &[
        Entry {
            pc: 0,
            position: Some((1, 1).into()),
        },
        Entry {
            pc: 10,
            position: Some((2, 1).into()),
        },
        Entry {
            pc: 20,
            position: Some((3, 1).into()),
        },
        Entry {
            pc: 30,
            position: Some((4, 1).into()),
        },
    ];

    assert_eq!(find_entry(entries, 0), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 5), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 9), Some((1, 1).into()));

    assert_eq!(find_entry(entries, 10), Some((2, 1).into()));
    assert_eq!(find_entry(entries, 15), Some((2, 1).into()));
    assert_eq!(find_entry(entries, 19), Some((2, 1).into()));

    assert_eq!(find_entry(entries, 20), Some((3, 1).into()));
    assert_eq!(find_entry(entries, 25), Some((3, 1).into()));
    assert_eq!(find_entry(entries, 29), Some((3, 1).into()));

    assert_eq!(find_entry(entries, 30), Some((4, 1).into()));
    assert_eq!(find_entry(entries, 35), Some((4, 1).into()));
    assert_eq!(find_entry(entries, 39), Some((4, 1).into()));
}

#[test]
fn find_wide_spaced_ranges_even() {
    let entries = &[
        Entry {
            pc: 0,
            position: Some((1, 1).into()),
        },
        Entry {
            pc: 10,
            position: Some((2, 1).into()),
        },
        Entry {
            pc: 20,
            position: Some((3, 1).into()),
        },
        Entry {
            pc: 30,
            position: Some((4, 1).into()),
        },
        Entry {
            pc: 40,
            position: Some((5, 1).into()),
        },
    ];

    assert_eq!(find_entry(entries, 0), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 5), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 9), Some((1, 1).into()));

    assert_eq!(find_entry(entries, 10), Some((2, 1).into()));
    assert_eq!(find_entry(entries, 15), Some((2, 1).into()));
    assert_eq!(find_entry(entries, 19), Some((2, 1).into()));

    assert_eq!(find_entry(entries, 20), Some((3, 1).into()));
    assert_eq!(find_entry(entries, 25), Some((3, 1).into()));
    assert_eq!(find_entry(entries, 29), Some((3, 1).into()));

    assert_eq!(find_entry(entries, 30), Some((4, 1).into()));
    assert_eq!(find_entry(entries, 35), Some((4, 1).into()));
    assert_eq!(find_entry(entries, 39), Some((4, 1).into()));

    assert_eq!(find_entry(entries, 40), Some((5, 1).into()));
    assert_eq!(find_entry(entries, 45), Some((5, 1).into()));
    assert_eq!(find_entry(entries, 49), Some((5, 1).into()));
}

#[test]
fn find_with_single_entry() {
    let entries = &[
        Entry {
            pc: 22,
            position: Some((1, 1).into()),
        },
        Entry {
            pc: 33,
            position: None,
        },
    ];

    assert_eq!(find_entry(entries, 0), None);
    assert_eq!(find_entry(entries, 10), None);
    assert_eq!(find_entry(entries, 21), None);

    assert_eq!(find_entry(entries, 22), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 30), Some((1, 1).into()));
    assert_eq!(find_entry(entries, 32), Some((1, 1).into()));

    assert_eq!(find_entry(entries, 33), None);
    assert_eq!(find_entry(entries, u32::MAX), None);
}

/// Decodes every entry and finds every `pc` the same as a binary search over the entries,
/// across checkpoints, with entries without a position, lines that go back and columns of
/// minified code.
#[test]
fn compact_map_matches_its_entries() {
    fn expected(entries: &[Entry], pc: u32) -> Option<Position> {
        entries
            .iter()
            .rev()
            .find(|entry| entry.pc <= pc)
            .and_then(|entry| entry.position)
    }

    for count in [0, 1, 2, 31, 32, 33, 64, 65, 100, 1000] {
        // A small generator, so the test needs no dependency.
        let mut seed = 0x2545_f491_4f6c_dd1d_u64 ^ count as u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut pc = (next() % 3) as u32;
        let mut entries = Vec::new();
        for _ in 0..count {
            let position = match next() % 6 {
                0 => None,
                1 => Some(Position::new(1, (next() % 2_000_000) as u32 + 1)),
                2 => Some(Position::new(u32::MAX, u32::MAX)),
                _ => Some(Position::new(
                    (next() % 300) as u32 + 1,
                    (next() % 120) as u32 + 1,
                )),
            };
            entries.push(Entry { pc, position });
            pc += (next() % 40) as u32 + 1;
        }
        let map = SourceMap::new(&entries, SourcePath::None);
        assert_eq!(map.entries().collect::<Vec<_>>(), entries);
        assert_eq!(map.is_empty(), entries.is_empty());
        for probe in (0..pc + 5).chain([u32::MAX]) {
            assert_eq!(map.find(probe), expected(&entries, probe), "pc {probe}");
        }
    }
}

/// A read of a name that cannot throw adds no entry to the source map: a name in a register,
/// a `var` and a parameter that a closure captured. A read of a global name does.
#[test]
fn only_names_that_can_throw_have_a_position() {
    use crate::{
        Context, Source,
        script::Script,
        vm::{CodeBlock, Constant},
    };

    fn positions(code: &CodeBlock, name: &str, out: &mut Vec<Vec<Option<Position>>>) {
        if code.name().to_std_string_escaped() == name {
            let mut found = code
                .source_info
                .map()
                .entries()
                .map(|entry| entry.position)
                .collect::<Vec<_>>();
            found.dedup();
            out.push(found);
        }
        for constant in &code.constants {
            if let Constant::Function(function) = constant {
                positions(function, name, out);
            }
        }
    }

    let source = indoc::indoc! {"
        function plain(a, b) {
          var c = a + b;
          let d = c;
          return d + a + c;
        }
        function outer(p) {
          var v = p;
          return function inner() {
            return p + v + p;
          };
        }
        function global() {
          return 1 + Math;
        }
    "};
    let context = &mut Context::default();
    context.set_lazy_functions(false);
    let script = Script::parse(Source::from_bytes(source), None, context).expect("parse");
    let code = script.codeblock(context).expect("compile");
    let body = |line, column| Some(Position::new(line, column));
    for (name, expected) in [
        ("plain", vec![body(1, 22), None]),
        ("inner", vec![body(8, 27), None]),
        (
            "global",
            vec![body(12, 19), body(13, 14), body(12, 19), None],
        ),
    ] {
        let mut found = Vec::new();
        positions(&code, name, &mut found);
        assert_eq!(found, [expected], "{name}");
    }
}

/// Prints the size of the source maps of the bundles in `tools/bench-compare/bundle-corpus`,
/// with every nested function compiled. Run it with
/// `cargo test -p boa_engine --lib bundle_source_map_size -- --ignored --nocapture`.
#[test]
#[ignore = "measures memory, prints the result"]
fn bundle_source_map_size() {
    use crate::{
        Context, Source,
        script::Script,
        vm::{CodeBlock, Constant},
    };
    use boa_gc::Gc;

    fn sum(code: &CodeBlock, entries: &mut usize, bytes: &mut usize, bytecode: &mut usize) {
        *entries += code.source_info.map().entries().count();
        *bytes += code.source_info.map().encoded_len();
        *bytecode += code.bytecode.canonical_bytes().len();
        for constant in &code.constants {
            if let Constant::Function(function) = constant {
                sum(function, entries, bytes, bytecode);
            }
        }
    }

    let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/bench-compare/bundle-corpus");
    let mut names = std::fs::read_dir(&corpus)
        .expect("read the bundle corpus")
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "js"))
        .collect::<Vec<_>>();
    names.sort();
    for path in names {
        let source = std::fs::read(&path).expect("read a bundle");
        let context = &mut Context::default();
        context.set_lazy_functions(false);
        let script =
            Script::parse(Source::from_bytes(&source), None, context).expect("parse a bundle");
        let code: Gc<CodeBlock> = script.codeblock(context).expect("compile a bundle");
        let (mut entries, mut bytes, mut bytecode) = (0, 0, 0);
        sum(&code, &mut entries, &mut bytes, &mut bytecode);
        println!(
            "{}: {entries} source map entries, {bytes} bytes encoded, {} bytes as entries, bytecode {bytecode} bytes",
            path.file_name().expect("a file name").display(),
            entries * size_of::<Entry>(),
        );
    }
}

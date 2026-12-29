#![allow(clippy::redundant_clone)]

use std::hash::{BuildHasher, BuildHasherDefault, Hash};

use crate::{
    CodePoint, CommonJsStringBuilder, JsStr, JsString, JsStringKind, Latin1JsStringBuilder,
    StaticJsStrings, StaticString, Utf16JsStringBuilder,
};

use rustc_hash::FxHasher;

fn hash_value<T: Hash>(value: &T) -> u64 {
    BuildHasherDefault::<FxHasher>::default().hash_one(value)
}

const fn ascii_to_utf16<const LEN: usize>(ascii: &[u8; LEN]) -> [u16; LEN] {
    let mut array = [0; LEN];
    let mut i = 0;
    while i < LEN {
        array[i] = ascii[i] as u16;
        i += 1;
    }
    array
}

#[test]
fn empty() {
    let s = StaticJsStrings::EMPTY_STRING;
    assert_eq!(&s, &[]);
}

#[test]
fn refcount() {
    let x = JsString::from("Hello world");
    assert_eq!(x.refcount(), Some(1));

    {
        let y = x.clone();
        assert_eq!(x.refcount(), Some(2));
        assert_eq!(y.refcount(), Some(2));

        {
            let z = y.clone();
            assert_eq!(x.refcount(), Some(3));
            assert_eq!(y.refcount(), Some(3));
            assert_eq!(z.refcount(), Some(3));
        }

        assert_eq!(x.refcount(), Some(2));
        assert_eq!(y.refcount(), Some(2));
    }

    assert_eq!(x.refcount(), Some(1));
}

#[test]
fn static_refcount() {
    let x = StaticJsStrings::EMPTY_STRING;
    assert_eq!(x.refcount(), None);

    {
        let y = x.clone();
        assert_eq!(x.refcount(), None);
        assert_eq!(y.refcount(), None);
    };

    assert_eq!(x.refcount(), None);
}

#[test]
fn ptr_eq() {
    let x = JsString::from("Hello");
    let y = x.clone();

    assert!(!x.is_static());

    assert_eq!(x.ptr.addr(), y.ptr.addr());

    let z = JsString::from("Hello");
    assert_ne!(x.ptr.addr(), z.ptr.addr());
    assert_ne!(y.ptr.addr(), z.ptr.addr());
}

#[test]
fn static_ptr_eq() {
    let x = StaticJsStrings::EMPTY_STRING;
    let y = x.clone();

    assert!(x.is_static());

    assert_eq!(x.ptr.addr(), y.ptr.addr());

    let z = StaticJsStrings::EMPTY_STRING;
    assert_eq!(x.ptr.addr(), z.ptr.addr());
    assert_eq!(y.ptr.addr(), z.ptr.addr());
}

#[test]
fn as_str() {
    const HELLO: &[u16] = &ascii_to_utf16(b"Hello");
    let x = JsString::from(HELLO);

    assert_eq!(&x, HELLO);
}

#[test]
fn hash() {
    const HELLOWORLD: JsStr<'_> = JsStr::latin1("Hello World!".as_bytes());
    let x = JsString::from(HELLOWORLD);

    assert_eq!(x.as_str(), HELLOWORLD);

    assert!(HELLOWORLD.is_latin1());
    assert!(x.as_str().is_latin1());

    let s_hash = hash_value(&HELLOWORLD);
    let x_hash = hash_value(&x);

    assert_eq!(s_hash, x_hash);
}

#[test]
fn concat() {
    const Y: &[u16] = &ascii_to_utf16(b", ");
    const W: &[u16] = &ascii_to_utf16(b"!");

    let x = JsString::from("hello");
    let z = JsString::from("world");

    let xy = JsString::concat(x.as_str(), JsString::from(Y).as_str());
    assert_eq!(&xy, &ascii_to_utf16(b"hello, "));
    assert_eq!(xy.refcount(), Some(1));

    let xyz = JsString::concat(xy.as_str(), z.as_str());
    assert_eq!(&xyz, &ascii_to_utf16(b"hello, world"));
    assert_eq!(xyz.refcount(), Some(1));

    let xyzw = JsString::concat(xyz.as_str(), JsString::from(W).as_str());
    assert_eq!(&xyzw, &ascii_to_utf16(b"hello, world!"));
    assert_eq!(xyzw.refcount(), Some(1));
}

#[test]
fn trim_start_non_ascii_to_ascii() {
    let s = "\u{2029}abc";
    let x = JsString::from(s);

    let y = x.trim_start();

    assert_eq!(&y, s.trim_start());
}

#[test]
fn conversion_to_known_static_js_string() {
    const JS_STR_U8: &JsStr<'_> = &JsStr::latin1("length".as_bytes());
    const JS_STR_U16: &JsStr<'_> = &JsStr::utf16(&ascii_to_utf16(b"length"));

    assert!(JS_STR_U8.is_latin1());
    assert!(!JS_STR_U16.is_latin1());

    assert_eq!(JS_STR_U8, JS_STR_U8);
    assert_eq!(JS_STR_U16, JS_STR_U16);

    assert_eq!(JS_STR_U8, JS_STR_U16);
    assert_eq!(JS_STR_U16, JS_STR_U8);

    assert_eq!(hash_value(JS_STR_U8), hash_value(JS_STR_U16));

    let string = StaticJsStrings::get_string(JS_STR_U8);

    assert!(string.is_some());
    assert!(string.unwrap().as_str().is_latin1());

    let string = StaticJsStrings::get_string(JS_STR_U16);

    assert!(string.is_some());
    assert!(string.unwrap().as_str().is_latin1());
}

#[test]
fn to_std_string_escaped() {
    assert_eq!(
        JsString::from("Hello, \u{1D49E} world!").to_std_string_escaped(),
        "Hello, \u{1D49E} world!"
    );

    assert_eq!(
        JsString::from("Hello, world!").to_std_string_escaped(),
        "Hello, world!"
    );

    // 15 should not be escaped.
    let unpaired_surrogates: [u16; 3] = [0xDC58, 0xD83C, 0x0015];
    assert_eq!(
        JsString::from(&unpaired_surrogates).to_std_string_escaped(),
        "\\uDC58\\uD83C\u{15}"
    );
}

#[test]
fn from_static_js_string() {
    static STATIC_HELLO_WORLD: StaticString =
        StaticString::new(JsStr::latin1("hello world".as_bytes()));
    static STATIC_EMOJIS: StaticString = StaticString::new(JsStr::utf16(&[
        0xD83C, 0xDFB9, 0xD83C, 0xDFB6, 0xD83C, 0xDFB5,
    ])); // 🎹🎶🎵

    let latin1 = JsString::from_static(&STATIC_HELLO_WORLD);
    let utf16 = JsString::from_static(&STATIC_EMOJIS);

    // content compare
    assert_eq!(latin1, "hello world");
    assert_eq!(utf16, "🎹🎶🎵");

    // refcount check
    let clone = latin1.clone();

    assert_eq!(clone, latin1);

    let clone = utf16.clone();

    assert_eq!(clone, utf16);

    assert!(latin1.refcount().is_none());
    assert!(utf16.refcount().is_none());

    // `is_latin1` check
    assert!(latin1.as_str().is_latin1());
    assert!(!utf16.as_str().is_latin1());
}

#[test]
fn compare_static_and_dynamic_js_string() {
    static STATIC_HELLO_WORLD: StaticString =
        StaticString::new(JsStr::latin1("hello world".as_bytes()));
    static STATIC_EMOJIS: StaticString = StaticString::new(JsStr::utf16(&[
        0xD83C, 0xDFB9, 0xD83C, 0xDFB6, 0xD83C, 0xDFB5,
    ])); // 🎹🎶🎵

    let static_latin1 = JsString::from_static(&STATIC_HELLO_WORLD);
    let static_utf16 = JsString::from_static(&STATIC_EMOJIS);

    let dynamic_latin1 = JsString::from(JsStr::latin1("hello world".as_bytes()));
    let dynamic_utf16 = JsString::from(&[0xD83C, 0xDFB9, 0xD83C, 0xDFB6, 0xD83C, 0xDFB5]);

    // content compare
    assert_eq!(static_latin1, dynamic_latin1);
    assert_eq!(static_utf16, dynamic_utf16);

    // length check
    assert_eq!(static_latin1.len(), dynamic_latin1.len());
    assert_eq!(static_utf16.len(), dynamic_utf16.len());

    // `is_static` check
    assert!(static_latin1.is_static());
    assert!(static_utf16.is_static());
    assert!(!dynamic_latin1.is_static());
    assert!(!dynamic_utf16.is_static());
}

#[test]
#[allow(clippy::cast_possible_truncation)]
#[allow(clippy::undocumented_unsafe_blocks)]
fn js_string_builder() {
    let s = "2024年5月21日";
    let utf16 = s.encode_utf16().collect::<Vec<_>>();
    let s_utf16 = utf16.as_slice();
    let ascii = "Lorem ipsum dolor sit amet";
    let s_ascii = ascii.as_bytes();
    let latin1_as_utf8_literal = "Déjà vu";
    let s_latin1_literal: &[u8] = &[
        b'D', 0xE9, /* é */
        b'j', 0xE0, /* à */
        b' ', b'v', b'u',
    ];

    // latin1 builder -- test

    // push ascii
    let mut builder = Latin1JsStringBuilder::new();
    for &code in s_ascii {
        builder.push(code);
    }
    let s_builder = builder.build().unwrap_or_default();
    assert_eq!(s_builder, ascii);

    // push latin1
    let mut builder = Latin1JsStringBuilder::new();
    for &code in s_latin1_literal {
        builder.push(code);
    }
    let s_builder = unsafe { builder.build_as_latin1() };
    assert_eq!(
        s_builder.to_std_string().unwrap_or_default(),
        latin1_as_utf8_literal
    );

    // from_iter ascii
    let s_builder = s_ascii
        .iter()
        .copied()
        .collect::<Latin1JsStringBuilder>()
        .build()
        .unwrap_or_default();
    assert_eq!(s_builder.to_std_string().unwrap_or_default(), ascii);

    // from_iter latin1
    let s_builder = unsafe {
        s_latin1_literal
            .iter()
            .copied()
            .collect::<Latin1JsStringBuilder>()
            .build_as_latin1()
    };
    assert_eq!(
        s_builder.to_std_string().unwrap_or_default(),
        latin1_as_utf8_literal
    );

    // extend_from_slice ascii
    let mut builder = Latin1JsStringBuilder::new();
    builder.extend_from_slice(s_ascii);
    let s_builder = builder.build().unwrap_or_default();
    assert_eq!(s_builder.to_std_string().unwrap_or_default(), ascii);

    // extend_from_slice latin1
    let mut builder = Latin1JsStringBuilder::new();
    builder.extend_from_slice(s_latin1_literal);
    let s_builder = unsafe { builder.build_as_latin1() };
    assert_eq!(
        s_builder.to_std_string().unwrap_or_default(),
        latin1_as_utf8_literal
    );

    // build from utf16 encoded string
    let s_builder = s
        .as_bytes()
        .iter()
        .copied()
        .collect::<Latin1JsStringBuilder>()
        .build();
    assert_eq!(None, s_builder);

    let s_builder = s_utf16
        .iter()
        .copied()
        .map(|v| v as u8)
        .collect::<Latin1JsStringBuilder>()
        .build();
    assert_eq!(None, s_builder);

    // utf16 builder -- test

    // push
    let mut builder = Utf16JsStringBuilder::new();
    for &code in s_utf16 {
        builder.push(code);
    }
    let s_builder = builder.build();
    assert_eq!(s_builder.to_std_string().unwrap_or_default(), s);

    // from_iter
    let s_builder = s_utf16
        .iter()
        .copied()
        .collect::<Utf16JsStringBuilder>()
        .build();
    assert_eq!(s_builder.to_std_string().unwrap_or_default(), s);

    // extend_from_slice
    let mut builder = Utf16JsStringBuilder::new();
    builder.extend_from_slice(s_utf16);
    let s_builder = builder.build();
    assert_eq!(s_builder.to_std_string().unwrap_or_default(), s);
}

#[test]
fn clone_builder() {
    // latin1 builder -- test
    let origin = Latin1JsStringBuilder::from(&b"0123456789"[..]);
    let empty_origin = Latin1JsStringBuilder::new();

    // clone == origin
    let cloned = origin.clone();
    assert_eq!(origin, cloned);

    // clone_from == origin
    let mut cloned_from = Latin1JsStringBuilder::new();
    cloned_from.clone_from(&origin);
    assert_eq!(origin, cloned_from);

    // clone == origin(empty)
    let cloned = empty_origin.clone();
    assert_eq!(empty_origin, cloned);

    // clone_from == origin(empty)

    cloned_from.clone_from(&empty_origin);
    assert!(cloned_from.capacity() > 0); // Should not be reallocated so the capacity is preserved.
    assert_eq!(empty_origin, cloned_from);

    // clone_from(empty) == origin(empty)
    let mut cloned_from = Latin1JsStringBuilder::new();
    cloned_from.clone_from(&empty_origin);
    assert_eq!(cloned_from.capacity(), 0);
    assert_eq!(empty_origin, cloned_from);

    // utf16 builder -- test
    let s = "2024年5月21日";

    let origin = Utf16JsStringBuilder::from(s.encode_utf16().collect::<Vec<_>>().as_slice());
    let empty_origin = Utf16JsStringBuilder::new();
    // clone == origin
    let cloned = origin.clone();
    assert_eq!(origin, cloned);

    // clone_from == origin(empty)
    let mut cloned_from = Utf16JsStringBuilder::new();
    cloned_from.clone_from(&origin);

    assert_eq!(origin, cloned_from);
    // clone == origin(empty)
    let cloned = empty_origin.clone();
    assert_eq!(empty_origin, cloned);

    // clone_from == origin(empty)

    cloned_from.clone_from(&empty_origin);
    assert!(cloned_from.capacity() > 0); // should not be reallocated so the capacity is preserved.
    assert_eq!(empty_origin, cloned_from);

    // clone_from(empty) == origin(empty)
    let mut cloned_from = Utf16JsStringBuilder::new();
    cloned_from.clone_from(&empty_origin);
    assert_eq!(cloned_from.capacity(), 0);
    assert_eq!(empty_origin, cloned_from);
}

#[test]
fn common_js_string_builder() {
    let utf16 = "2024年5月21日".encode_utf16().collect::<Vec<_>>();
    let s_utf16 = utf16.as_slice();
    let s = "Lorem ipsum dolor sit amet";
    let js_str_utf16 = JsStr::utf16(s_utf16);
    let js_str_ascii = JsStr::latin1(s.as_bytes());
    let latin1_bytes = [
        b'D', 0xE9, /* é */
        b'j', 0xE0, /* à */
        b' ', b'v', b'u',
    ];
    let ch = '🎹';
    let mut builder = CommonJsStringBuilder::with_capacity(10);
    builder += ch;
    builder += s;
    builder += js_str_utf16;
    builder += js_str_ascii;
    builder += ch;
    assert_eq!(builder.len(), 5);
    let js_string = builder.build_from_utf16();
    assert_eq!(
        js_string,
        "🎹Lorem ipsum dolor sit amet2024年5月21日Lorem ipsum dolor sit amet🎹"
    );
    let mut builder = CommonJsStringBuilder::new();
    for b in latin1_bytes {
        builder += b;
    }
    builder += s_utf16;
    builder += ch;
    let js_string = builder.build();
    assert_eq!(
        js_string.to_std_string().unwrap_or_default(),
        "Déjà vu2024年5月21日🎹"
    );
}

#[test]
fn code_points_optimization() {
    // Test Latin1 optimization with extended Latin1 characters
    let latin1_str = JsStr::latin1(b"Caf\xe9 na\xefve"); // "Café naïve" in Latin1 encoding
    let latin1_points: Vec<CodePoint> = latin1_str.code_points().collect();
    let expected_latin1: Vec<CodePoint> = "Café naïve".chars().map(CodePoint::Unicode).collect();
    assert_eq!(latin1_points, expected_latin1);

    // Test UTF-16 behavior unchanged (including non-ASCII)
    let utf16_str = JsStr::utf16(&[
        0x0043, 0x0061, 0x0066, 0x00E9, // "Café"
        0x0020, // space
        0x006E, 0x0061, 0x00EF, 0x0076, 0x0065, // "naïve"
    ]);
    let utf16_points: Vec<CodePoint> = utf16_str.code_points().collect();
    assert_eq!(latin1_points, utf16_points); // Same result for same content
}

#[test]
fn slice() {
    let sliced = {
        let base_str = JsString::from("Hello World");
        assert_eq!(base_str.kind(), JsStringKind::Latin1Sequence);

        base_str.slice(1, 5)
    };
    assert_eq!(sliced, JsString::from("ello"));
    assert_eq!(sliced.kind(), JsStringKind::Slice);

    let sliced2 = sliced.slice(1, 3);
    drop(sliced);
    assert_eq!(sliced2, JsString::from("ll"));
    assert_eq!(sliced2.kind(), JsStringKind::Slice);

    let sliced3 = sliced2.slice(0, 2);
    drop(sliced2);
    assert_eq!(sliced3, JsString::from("ll"));
    assert_eq!(sliced3.kind(), JsStringKind::Slice);

    let sliced4 = sliced3.slice(0, 2);
    drop(sliced3);
    assert_eq!(sliced4, JsString::from("ll"));
    assert_eq!(sliced4.kind(), JsStringKind::Slice);

    let sliced4 = sliced4.slice(0, 2);
    assert_eq!(sliced4, JsString::from("ll"));
    assert_eq!(sliced4.kind(), JsStringKind::Slice);

    let sliced5 = sliced4.slice(1, 1);
    assert_eq!(sliced5, JsString::from(""));
    assert_eq!(sliced5.kind(), JsStringKind::Static);

    assert_eq!(sliced5.slice(4, 4), StaticJsStrings::EMPTY_STRING);
}

#[test]
fn split() {
    let base_str = JsString::from("Hello World");
    assert_eq!(base_str.kind(), JsStringKind::Latin1Sequence);

    let str1 = base_str.slice(0, 5);
    let str2 = base_str.slice(6, base_str.len());

    assert_eq!(str1, JsString::from("Hello"));
    assert_eq!(str2, JsString::from("World"));

    let str3 = str1.clone();
    drop(str1);
    assert_eq!(str3, JsString::from("Hello"));
    drop(base_str);
    assert_eq!(str3, JsString::from("Hello"));
}

#[test]
fn trim() {
    // Very basic test for trimming. The extensive testing is done by `boa_engine`.
    let base_str = JsString::from(" \u{000B} Hello World \t ");
    assert_eq!(base_str.trim(), JsString::from("Hello World"));
}

#[test]
fn starts_with_and_ends_with_basic() {
    let basic = JsString::from("abcdef");
    let start_needle = JsStr::latin1("abc".as_bytes());
    assert!(basic.starts_with(start_needle));
    assert!(!basic.ends_with(start_needle));

    let end_needle = JsStr::latin1("def".as_bytes());
    assert!(!basic.starts_with(end_needle));
    assert!(basic.ends_with(end_needle));
}

#[test]
#[allow(clippy::float_cmp)]
fn to_number() {
    // `Infinity`, `+Infinity` and `-Infinity` are the only spellings of the infinite
    // `StrUnsignedDecimalLiteral`. Every other casing, abbreviation or sign combination is not a
    // `StringNumericLiteral` and must be `NaN`.
    assert_eq!(JsString::from("Infinity").to_number(), f64::INFINITY);
    assert_eq!(JsString::from("+Infinity").to_number(), f64::INFINITY);
    assert_eq!(JsString::from("-Infinity").to_number(), f64::NEG_INFINITY);
    for invalid in [
        "inf",
        "INF",
        "Inf",
        "infinity",
        "+inf",
        "-inf",
        "+Inf",
        "-Inf",
        "+INF",
        "-INF",
        "+infinity",
        "-infinity",
        "+INFINITY",
        "-INFINITY",
        "+iNfInItY",
    ] {
        assert!(
            JsString::from(invalid).to_number().is_nan(),
            "`{invalid}` is not a `StringNumericLiteral`"
        );
    }

    // A `NonDecimalIntegerLiteral` is a bare sequence of digits, so a sign after the prefix is
    // invalid.
    assert_eq!(JsString::from("0x10").to_number(), 16.0);
    assert_eq!(JsString::from("0X10").to_number(), 16.0);
    assert_eq!(JsString::from("0b101").to_number(), 5.0);
    assert_eq!(JsString::from("0o17").to_number(), 15.0);
    // Wider than `u32`, so this takes the slow path.
    assert_eq!(JsString::from("0x1FFFFFFFF").to_number(), 8_589_934_591.0);
    for invalid in [
        "0x", "0b", "0o", "0x+1", "0x-1", "0x+0", "0b+1", "0b-1", "0o+7", "0o-7",
    ] {
        assert!(
            JsString::from(invalid).to_number().is_nan(),
            "`{invalid}` is not a `StringNumericLiteral`"
        );
    }

    // `StrWhiteSpace` around the literal is stripped before it is parsed.
    assert_eq!(JsString::from("").to_number(), 0.0);
    assert_eq!(JsString::from(" \t\n").to_number(), 0.0);
    assert_eq!(
        JsString::from(" \t-Infinity\n ").to_number(),
        f64::NEG_INFINITY
    );
    assert!(JsString::from(" -inf ").to_number().is_nan());
    assert!(JsString::from(" 0x+1 ").to_number().is_nan());

    // A decimal literal too large for `f64` is still a `StringNumericLiteral`; its
    // `StringNumericValue` rounds to an infinity and must not be rejected.
    assert_eq!(JsString::from("1e400").to_number(), f64::INFINITY);
    assert_eq!(JsString::from("-1e400").to_number(), f64::NEG_INFINITY);
    assert_eq!(JsString::from("1e999").to_number(), f64::INFINITY);
}

/// `index_of` as the specification describes it: compare at every index.
fn index_of_by_definition(text: &[u16], search: &[u16], from: usize) -> Option<usize> {
    if search.is_empty() {
        return (from <= text.len()).then_some(from);
    }
    (from..=text.len().checked_sub(search.len())?).find(|&i| &text[i..i + search.len()] == search)
}

#[test]
fn string_search_matches_its_definition() {
    // Small alphabets make many partial matches, which the search has to undo.
    let alphabets: [&[u16]; 4] = [
        &[0x61, 0x62],
        &[0x61, 0x62, 0x100],
        &[0x61, 0xFF, 0x100, 0x101],
        &[0x00, 0xD800, 0xDC00, 0x00D8],
    ];
    let mut seed = 0x2545_F491_u32;
    let mut next = move |bound: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % bound
    };
    for _ in 0..20_000 {
        let alphabet = alphabets[next(alphabets.len())];
        let text: Vec<u16> = (0..next(24))
            .map(|_| alphabet[next(alphabet.len())])
            .collect();
        let search: Vec<u16> = (0..next(6))
            .map(|_| alphabet[next(alphabet.len())])
            .collect();
        let from = next(text.len() + 3);
        let expected = index_of_by_definition(&text, &search, from);
        let expected_last = (0..=from.min(text.len()))
            .rev()
            .find(|&i| text[i..].starts_with(&search));

        // Use borrowed views to force each representation and avoid interning.
        let narrow_text: Option<Vec<_>> =
            text.iter().map(|&unit| u8::try_from(unit).ok()).collect();
        let narrow_search: Option<Vec<_>> =
            search.iter().map(|&unit| u8::try_from(unit).ok()).collect();
        let text_variants = [
            Some(JsStr::utf16(&text)),
            narrow_text.as_deref().map(JsStr::latin1),
        ];
        let search_variants = [
            Some(JsStr::utf16(&search)),
            narrow_search.as_deref().map(JsStr::latin1),
        ];
        for text_view in text_variants.into_iter().flatten() {
            for search_view in search_variants.into_iter().flatten() {
                assert_eq!(
                    text_view.index_of(search_view, from),
                    expected,
                    "{text:?} {search:?} {from}"
                );
                assert_eq!(
                    text_view.last_index_of(search_view, from),
                    expected_last,
                    "{text:?} {search:?} {from}"
                );
            }
        }
    }
}

#[test]
fn reverse_search_handles_long_partial_matches_over_code_units() {
    let mut text = vec![0xD800; 4096];
    text[0] = 0xDC00;
    text[1000] = 0xDC00;
    let text = JsStr::utf16(&text);
    let mut needle = vec![0xD800; 250];
    needle[0] = 0xDC00;
    let needle = JsStr::utf16(&needle);

    assert_eq!(text.last_index_of(needle, usize::MAX), Some(1000));
    assert_eq!(text.last_index_of(needle, 1000), Some(1000));
    assert_eq!(text.last_index_of(needle, 999), Some(0));
    assert_eq!(
        text.last_index_of(JsStr::utf16(&[0xDC00]), 4094),
        Some(1000)
    );
    assert_eq!(text.last_index_of(JsStr::latin1(b"\xd8"), usize::MAX), None);
}

#[test]
fn reverse_latin1_search_continues_past_false_candidates() {
    let mut text = b"abz".to_vec();
    text.extend_from_slice(&b"xbz".repeat(40));
    let text = JsStr::latin1(&text);
    let needle = JsStr::latin1(b"abz");

    assert_eq!(text.last_index_of(needle, usize::MAX), Some(0));
    assert_eq!(text.last_index_of(needle, 12), Some(0));
    assert_eq!(
        text.get(1..).unwrap().last_index_of(needle, usize::MAX),
        None
    );
}

#[test]
fn extend_from_within_copies_a_range() {
    let mut builder = Latin1JsStringBuilder::new();
    builder.extend_from_slice(b"abc");
    builder.extend_from_within(1..3);
    builder.extend_from_within(0..5);
    builder.extend_from_within(2..2);
    assert_eq!(builder.as_slice(), b"abcbcabcbc");
}

#[test]
fn growable_concat_preserves_borrowed_ranges_and_branches() {
    let prefix = JsString::from("abcd".repeat(100));
    let candidate = prefix.concat_with(&JsString::from("?"));
    assert_eq!(candidate.kind(), JsStringKind::Latin1Sequence);
    let base = candidate.concat_with(&JsString::from("!"));
    assert_eq!(base.kind(), JsStringKind::Growable);
    let original = base.as_str();
    let suffix = JsString::from("right");
    assert!(base.concat_within(&suffix, 4).is_none());
    let (right, copied) = base.concat_within(&suffix, 5).expect("room for a suffix");
    assert_eq!(copied, 5);
    let left = JsString::from("left").concat_with(&base);
    let branch = base.concat_with(&JsString::from("branch"));

    assert_eq!(original.len(), 402);
    assert_eq!(original.get_expect(401), u16::from(b'!'));
    assert!(right.ends_with(JsStr::latin1(b"!right")));
    assert!(left.starts_with(JsStr::latin1(b"leftabcd")));
    assert!(branch.ends_with(JsStr::latin1(b"!branch")));

    let mut grown = right.clone();
    let fragment = JsString::from("xyz");
    for _ in 0..512 {
        grown = grown.concat_with(&fragment);
    }
    assert_eq!(grown.len(), right.len() + 512 * fragment.len());
    assert_eq!(grown.get_expect(..right.len()), right);
    assert_eq!(original.get_expect(401), u16::from(b'!'));
}

#[test]
fn growable_concat_accepts_an_aliased_utf16_slice() {
    let prefix = JsString::from("a".repeat(300));
    let candidate = prefix.concat_with(&JsString::from(&[0xd800][..]));
    assert_eq!(candidate.kind(), JsStringKind::Utf16Sequence);
    let base = candidate.concat_with(&JsString::from("b"));
    assert_eq!(base.kind(), JsStringKind::Growable);
    let original = base.as_str();
    let aliased = base.slice(299, 301);
    let joined = base.concat_with(&aliased);
    let prepended = JsString::from("é").concat_with(&base);

    assert_eq!(original.get_expect(299..), JsStr::utf16(&[97, 0xd800, 98]));
    assert_eq!(
        joined.as_str().get_expect(299..),
        JsStr::utf16(&[97, 0xd800, 98, 97, 0xd800])
    );
    assert_eq!(prepended.as_str().get_expect(..2), JsStr::utf16(&[233, 97]));
}

#[test]
fn aligned_raw_strings_round_trip() {
    static UTF16_STATIC: StaticString = StaticString::new(JsStr::utf16(&[0x03b2, 0xd800]));

    let latin1 = JsString::from("abc!");
    let utf16 = JsString::from(&[0x03b2, 0xd800, 0x03bb]);
    let slice = utf16.slice(0, 2);
    let nested = slice.slice(1, 2);
    let static_string = JsString::from_static(&UTF16_STATIC);

    assert_eq!(utf16.refcount(), Some(2));
    assert_eq!(slice.refcount(), Some(2));
    drop(utf16);
    drop(slice);
    assert_eq!(nested, [0xd800]);

    let utf16 = JsString::from(&[0x03b2, 0xd800]);
    for string in [latin1, utf16, nested, static_string, JsString::default()] {
        let copy = string.clone();
        let raw = string.into_raw();
        assert_eq!(raw.addr().get() % 8, 0);
        // SAFETY: This is the single reconstruction of the handle just consumed.
        let restored = unsafe { JsString::from_raw(raw) };
        assert!(JsString::ptr_eq(&restored, &copy));
        assert_eq!(
            restored.refcount(),
            if restored.is_static() { None } else { Some(2) }
        );
        drop(copy);
        assert_eq!(
            restored.refcount(),
            if restored.is_static() { None } else { Some(1) }
        );
    }
}

#[test]
fn concat_empty_single_and_mixed_encodings() {
    assert!(JsString::ptr_eq(
        &JsString::concat_array(&[]),
        &StaticJsStrings::EMPTY_STRING
    ));
    assert!(JsString::ptr_eq(
        &JsString::concat_array(&[JsStr::utf16(&[]), JsStr::EMPTY]),
        &StaticJsStrings::EMPTY_STRING,
    ));

    let input = JsStr::utf16(&[0x03bb, 0xd800]);
    let single = JsString::concat_array(&[input]);
    assert_eq!(single.as_str(), input);
    assert!(!single.as_str().is_latin1());

    let mixed = JsString::concat(JsStr::latin1(b"len"), JsStr::utf16(&[]));
    assert_eq!(mixed, "len");
    assert!(!mixed.as_str().is_latin1());
    let length = JsString::concat(JsStr::latin1(b"len"), JsStr::utf16(&[103, 116, 104]));
    assert_eq!(length, StaticJsStrings::LENGTH);
    assert!(length.is_static());
    assert!(length.as_str().is_latin1());

    let long = [b'X'; crate::common::MAX_STATIC_LENGTH + 1];
    let joined = JsString::concat(JsStr::latin1(&long), input);
    assert_eq!(joined.len(), long.len() + input.len());
    assert!(joined.as_str().starts_with(JsStr::latin1(&long)));
    assert!(joined.as_str().ends_with(input));
}

#[test]
fn sequence_cache_and_concat_all_short_and_long_lengths() {
    // Exercise every branch of `copy_short_bytes_le64` (0, 1..3, 4..7, 8..16, 17..32, 33..64),
    // the `> 64` slow path, `<= MAX_STATIC_LENGTH`, `> MAX_STATIC_LENGTH`, and `SequenceCache`
    // push/pop reuse across size classes.
    let a_buf: Vec<u8> = (0..96u8).map(|i| b'a' + (i % 26)).collect();
    let b_buf: Vec<u8> = (0..96u8).map(|i| b'A' + (i % 26)).collect();

    for round in 0..3 {
        let mut kept = Vec::new();
        for a_len in [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 80,
        ] {
            for b_len in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 33, 64, 65, 72] {
                let a = &a_buf[..a_len];
                let b = &b_buf[..b_len];
                let joined = JsString::concat(JsStr::latin1(a), JsStr::latin1(b));
                let mut expected = Vec::with_capacity(a_len + b_len);
                expected.extend_from_slice(a);
                expected.extend_from_slice(b);
                assert_eq!(
                    joined.as_str(),
                    JsStr::latin1(&expected),
                    "round={round} a_len={a_len} b_len={b_len}"
                );
                if round == 1 {
                    kept.push(joined);
                }
            }
        }
        drop(kept);
    }
}

#[test]
fn concat_three_parts_preserves_contents_across_cache_reuse() {
    fn join(a: &[u8], b: &[u8], c: &[u8]) -> JsString {
        JsString::concat_array(&[JsStr::latin1(a), JsStr::latin1(b), JsStr::latin1(c)])
    }
    assert!(JsString::ptr_eq(
        &join(b"le", b"ng", b"th"),
        &StaticJsStrings::LENGTH
    ));
    assert!(JsString::ptr_eq(
        &join(b"", b"", b""),
        &StaticJsStrings::EMPTY_STRING
    ));

    let bytes = [b'x'; 192];
    for (a, b, c) in [
        (0, 8, 64),
        (7, 8, 33),
        (16, 17, 31),
        (64, 64, 64),
        (65, 32, 1),
    ] {
        let len = a + b + c;
        let split = |input: &[u8]| join(&input[..a], &input[a..a + b], &input[a + b..len]);
        let original = split(&bytes);
        assert_eq!(original.as_str(), JsStr::latin1(&bytes[..len]));
        assert_eq!(split(&bytes), original);
        for index in 0..len {
            let mut changed = bytes;
            changed[index] = 0xff;
            let result = split(&changed);
            assert_eq!(result.as_str(), JsStr::latin1(&changed[..len]));
            assert_eq!(split(&bytes), original);
        }
    }

    let mixed = JsString::concat_array(&[
        JsStr::latin1(&bytes[..64]),
        JsStr::utf16(&[0xd800]),
        JsStr::latin1(&bytes[..64]),
    ]);
    let mut expected = [u16::from(b'x'); 129];
    expected[64] = 0xd800;
    assert_eq!(mixed.as_str(), JsStr::utf16(&expected));
}

#[test]
#[cfg(not(any(miri, all(target_vendor = "apple", target_arch = "aarch64"))))]
fn short_latin1_cache_matches_contents_across_different_splits() {
    let input = [b'Z'; 96];
    let pair = JsString::concat(JsStr::latin1(&input[..64]), JsStr::latin1(&input[64..]));
    let triple = JsString::concat_array(&[
        JsStr::latin1(&input[..8]),
        JsStr::latin1(&input[8..32]),
        JsStr::latin1(&input[32..]),
    ]);
    assert!(JsString::ptr_eq(&pair, &triple));
}

#[test]
fn concat_f64_and_after_f64_match_concat() {
    let numbers = [
        0.0,
        -0.0,
        1.0,
        -42.0,
        0.123_456_789_012_345_68,
        1e20,
        1e21,
        1e-7,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let prefixes = [
        JsString::from(""),
        JsString::from("k"),
        JsString::from("String for key "),
        JsString::from("a]".repeat(40).as_str()),
        JsString::from("\u{03bb}="),
    ];

    for prefix in &prefixes {
        for &n in &numbers {
            let num_str = JsString::from(n);
            let via_concat = JsString::concat(prefix.as_str(), num_str.as_str());
            let direct = prefix.concat_f64(n);
            assert_eq!(direct.as_str(), via_concat.as_str());

            let via_concat_after = JsString::concat(num_str.as_str(), prefix.as_str());
            let direct_after = prefix.concat_after_f64(n);
            assert_eq!(direct_after.as_str(), via_concat_after.as_str());
        }
    }
}

#[test]
fn intern_static_latin1_and_utf16_preserve_contents_and_identity() {
    let empty = JsString::from("").intern_static();
    assert!(JsString::ptr_eq(&empty, &StaticJsStrings::EMPTY_STRING));

    let single = JsString::from("q").intern_static();
    assert!(single.is_static());
    assert_eq!(single.refcount(), None);
    assert_eq!(single.as_str(), JsStr::latin1(b"q"));

    let l1 = JsString::from("intern_test_latin1").intern_static();
    let l2 = JsString::from("intern_test_latin1").intern_static();
    assert!(l1.is_static());
    assert_eq!(l1.refcount(), None);
    assert!(JsString::ptr_eq(&l1, &l2));
    assert_eq!(l1.as_str(), JsStr::latin1(b"intern_test_latin1"));

    let u1 = JsString::from("\u{1E9C}implies").intern_static();
    let u2 = JsString::from("\u{1E9C}implies").intern_static();
    assert!(u1.is_static());
    assert_eq!(u1.refcount(), None);
    assert!(JsString::ptr_eq(&u1, &u2));
    assert_eq!(u1.as_str(), JsString::from("\u{1E9C}implies").as_str());

    let long_src = JsString::from("a".repeat(33).as_str());
    let long = long_src.intern_static();
    assert!(!long.is_static());
    assert_eq!(long.as_str(), long_src.as_str());
}

#[test]
fn unique_append_reuses_only_a_private_header() {
    let part = JsString::from("x");
    let mut value = JsString::from("x".repeat(32))
        .concat_with(&part)
        .concat_with(&part);
    assert_eq!(value.kind(), JsStringKind::Growable);
    let shared = value.clone();
    assert!(!value.try_append_unique(part.as_str()));
    assert_eq!(shared.len(), 34);
    drop(shared);
    let old_ptr = value.ptr;
    assert!(value.try_append_unique(part.as_str()));
    assert_eq!(value.ptr, old_ptr);
    assert_eq!(value.len(), 35);
    assert!(!value.try_append_unique(JsStr::utf16(&[0xd800])));
    let mut wide = value.concat_with(&JsString::from(&[0xd800][..]));
    assert!(wide.try_append_unique(part.as_str()));
    assert_eq!(wide.as_str().get_expect(35..), JsStr::utf16(&[0xd800, 120]));
    assert_eq!(value.len(), 35);
}

#[test]
fn growable_jit_view_tracks_the_backing_frontier() {
    let x = JsString::from("x");
    let mut old = JsString::from("a".repeat(64))
        .concat_with(&x)
        .concat_with(&x);
    let extended = old.concat_with(&x);
    // This header has no aliases, but the initialized end is owned by
    // the newer range. A write through the old length would corrupt it.
    assert!(!old.try_append_unique(JsStr::latin1(b"y")));
    assert_eq!(extended.as_str().get_expect(64..), JsStr::latin1(b"xxx"));
    let mut prepended = x.concat_with(&extended);
    assert!(prepended.try_append_unique(JsStr::latin1(b"z")));
    for (value, at_end) in [(&old, false), (&extended, false), (&prepended, true)] {
        assert_eq!(value.kind(), JsStringKind::Growable);
        assert!(value.as_str().is_latin1());
        // SAFETY: Each value is a live growable Latin-1 header. Its backing
        // owns the Cell and the complete initialized range inspected here.
        unsafe {
            let ptr = value.ptr.as_ptr();
            let offset = |n| ptr.byte_add(n).cast::<usize>().read();
            let start = offset(JsString::JIT_GROWABLE_START_OFFSET);
            let capacity = offset(JsString::JIT_GROWABLE_CAPACITY_OFFSET);
            let end = ptr
                .byte_add(JsString::JIT_GROWABLE_END_OFFSET)
                .cast::<*const std::cell::Cell<usize>>()
                .read();
            let data = ptr
                .byte_add(JsString::JIT_GROWABLE_DATA_OFFSET)
                .cast::<*const u8>()
                .read();
            assert_eq!(start + value.len() == (*end).get(), at_end);
            assert!((*end).get() <= capacity);
            assert_eq!(
                std::slice::from_raw_parts(data.add(start), value.len()),
                value.as_str().as_latin1().unwrap()
            );
        }
    }
}

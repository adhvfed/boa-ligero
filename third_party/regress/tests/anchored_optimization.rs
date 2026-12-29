use regress::Regex;

#[cfg(feature = "utf16")]
#[test]
fn consumed_prefix_preserves_match_and_capture_offsets() {
    let regex = Regex::with_flags("💡(z+)", "u").unwrap();
    let input = "💡x💡zz".encode_utf16().collect::<Vec<_>>();
    let found = regex.find_from_utf16(&input, 0).next().unwrap();
    assert_eq!(found.range, 3..7);
    assert_eq!(found.captures, [Some(5..7)]);
}

#[cfg(feature = "utf16")]
#[test]
fn literal_prefix_search_retries_overlapping_starts() {
    let regex = Regex::with_flags("💡a💡(z)", "u").unwrap();
    let input = "💡a💡a💡z".encode_utf16().collect::<Vec<_>>();
    let found = regex.find_from_utf16(&input, 0).next().unwrap();
    assert_eq!(found.range, 3..9);
    assert_eq!(found.captures, [Some(8..9)]);

    let regex = Regex::new("a+b").unwrap();
    assert_eq!(regex.find_ranges_from_latin1(b"aaab", 0).next(), Some(0..4));
}

#[cfg(feature = "utf16")]
#[test]
fn literal_pair_matches_in_reverse_and_backtracks_on_failure() {
    let regex = Regex::with_flags("(?<=(Ωa))z", "u").unwrap();
    let input = "xΩaz".encode_utf16().collect::<Vec<_>>();
    let found = regex.find_from_utf16(&input, 0).next().unwrap();
    assert_eq!(found.range, 3..4);
    assert_eq!(found.captures, [Some(1..3)]);

    let regex = Regex::new("(?:Ωa|Ω)b").unwrap();
    let input = "Ωb".encode_utf16().collect::<Vec<_>>();
    assert_eq!(regex.find_ranges_from_ucs2(&input, 0).next(), Some(0..2));
}

#[cfg(feature = "utf16")]
#[test]
fn end_anchored_character_loop_respects_both_repeat_limits() {
    let regex = Regex::new(r"(?:^\d\d|[ab]{2,4}$)").unwrap();
    assert_eq!(
        regex
            .find_ranges_from_latin1(b"12junkabbab", 0)
            .collect::<Vec<_>>(),
        [0..2, 7..11]
    );
    assert_eq!(regex.find_range_at_latin1(b"junkabbab", 4), None);
    assert_eq!(regex.find_range_at_latin1(b"junkabbab", 7), Some(7..9));
    assert_eq!(regex.find_range_at_latin1(b"junkabbab", 8), None);

    let regex = Regex::with_flags("[ab]{2,4}$", "m").unwrap();
    assert_eq!(
        regex.find_ranges_from_latin1(b"ab\nx", 0).next(),
        Some(0..2)
    );
}

#[cfg(feature = "utf16")]
#[test]
fn anchored_branches_preserve_captures_and_leftmost_priority() {
    let regex = Regex::new(r"^(x)|([ab]{2,4}$)").unwrap();
    let matches = regex.find_from_latin1(b"xlongabbab", 0).collect::<Vec<_>>();
    assert_eq!(matches[0].range, 0..1);
    assert_eq!(matches[0].captures, [Some(0..1), None]);
    assert_eq!(matches[1].range, 6..10);
    assert_eq!(matches[1].captures, [None, Some(6..10)]);
    assert_eq!(matches.len(), 2);
}

#[cfg(feature = "utf16")]
#[test]
fn wide_literal_search_returns_the_first_matching_lane() {
    let regex = Regex::new("Ω").unwrap();
    let needle = 0x03a9;
    for lane in 0..19 {
        let mut input = [0u16; 20];
        input[lane] = needle;
        input[lane + 1] = needle;
        assert_eq!(
            regex.find_ranges_from_ucs2(&input, 0).next(),
            Some(lane..lane + 1)
        );
    }
}

#[cfg(feature = "utf16")]
#[test]
fn wide_literal_search_checks_the_middle_of_each_candidate() {
    let regex = Regex::with_flags("ΩaΩ", "u").unwrap();
    for start in 0..24 {
        let mut input = [0x03a9; 32];
        input[start + 1] = u16::from(b'a');
        input[30] = u16::from(b'a');
        let expected = Some(start..start + 3);
        assert_eq!(regex.find_ranges_from_utf16(&input, 0).next(), expected);
        assert_eq!(regex.find_ranges_from_ucs2(&input, 0).next(), expected);
    }
}

#[cfg(feature = "utf16")]
#[test]
fn plain_literal_search_respects_anchors_and_codepoint_boundaries() {
    let literal = Regex::with_flags("éà", "u").unwrap();
    let latin1 = [0xe9, 0xe9, 0xe0, 0xe9, 0xe0];
    let wide = latin1.map(u16::from);
    assert_eq!(
        literal
            .find_ranges_from_latin1(&latin1, 0)
            .collect::<Vec<_>>(),
        [1..3, 3..5]
    );
    assert_eq!(literal.find_range_at_ucs2(&wide, 1), Some(1..3));

    let anchored = Regex::with_flags("^💡z", "u").unwrap();
    let input = "💡z💡z".encode_utf16().collect::<Vec<_>>();
    assert_eq!(anchored.find_range_at_utf16(&input, 0), Some(0..3));
    assert_eq!(anchored.find_ranges_from_utf16(&input, 3).next(), None);
    let surrogate = Regex::with_flags(r"\uDCA1z", "u").unwrap();
    assert_eq!(surrogate.find_ranges_from_utf16(&input, 0).next(), None);
    assert_eq!(surrogate.find_range_at_ucs2(&input, 1), Some(1..3));
}

#[cfg(feature = "utf16")]
#[test]
fn literal_start_search_preserves_utf16_boundaries() {
    let regex = Regex::with_flags(r"\uDE00", "u").unwrap();
    let mut input = [u16::from(b'x'); 19];
    input[7..=8].copy_from_slice(&[0xD83D, 0xDE00]);
    input[17] = 0xDE00;
    assert_eq!(
        regex.find_from_utf16(&input, 0).next().unwrap().range,
        17..18
    );
    assert_eq!(regex.find_from_ucs2(&input, 0).next().unwrap().range, 8..9);

    let regex = Regex::with_flags("字", "u").unwrap();
    input[15] = 0x5B57;
    input[18] = 0x5B57;
    let ranges: Vec<_> = regex.find_from_utf16(&input, 1).map(|m| m.range).collect();
    assert_eq!(ranges, [15..16, 18..19]);
}

#[cfg(feature = "utf16")]
#[test]
fn required_literal_search_keeps_the_full_matcher() {
    let cases = [
        (r"(?:^|.)snow", "zzsnow", 0, Some(1..6)),
        (r"(?:^|.)snow", "sno", 0, None),
        (r"(?:^|.)snow", "snow", 1, None),
        (r".(?:unused)?end", "xend", 0, Some(0..4)),
        (r".(?:unused|end)", "xend", 0, Some(0..4)),
    ];
    for (pattern, input, start, expected) in cases {
        let regex = Regex::new(pattern).unwrap();
        let input: Vec<_> = input.encode_utf16().collect();
        let found = regex.find_from_ucs2(&input, start).next().map(|m| m.range);
        assert_eq!(found, expected, "{pattern}");
    }
}

#[test]
fn test_anchored_optimization() {
    // Test basic anchored regex
    let re = Regex::new(r"^abc").unwrap();
    assert!(re.find("abc").is_some());
    assert!(re.find("abcdef").is_some());
    assert!(re.find("xabc").is_none()); // Should not match when not at start

    // Test anchored regex with more complex pattern
    let re = Regex::new(r"^hello\s+world").unwrap();
    assert!(re.find("hello world").is_some());
    assert!(re.find("hello   world").is_some());
    assert!(re.find("  hello world").is_none()); // Should not match when not at start

    // Test anchored regex with capture groups
    let re = Regex::new(r"^(\w+)=(\d+)").unwrap();
    let text = "key=123 other=456";
    let m = re.find(text).unwrap();
    assert_eq!(m.group(1).map(|r| &text[r]), Some("key"));
    assert_eq!(m.group(2).map(|r| &text[r]), Some("123"));
    assert!(re.find(" key=123").is_none()); // Should not match when not at start
}

#[cfg(feature = "utf16")]
#[test]
fn ordered_alternatives_agree_with_capture_executor_at_every_offset() {
    for pattern in [
        r#"\b(function|const|let|var|return|if|else|for|while)\b|"(?:[^"\\]|\\.)*"|\b0x[0-9a-fA-F]+\b|\b\d+\b|//[^\n]*"#,
        r"foo|foobar|fo|bar|ba|[0-9]{1,4}\b|\b[a-z.]+\b",
        r"foobar|foo|for|fun|[0-9]+|\b0x[0-9a-f]+\b",
        r"fo(o)\1|a(?:b|c)*b|d+?|^$|[0-9]+",
    ] {
        let regex = Regex::new(pattern).unwrap();
        for bytes in [
            b"xfunction _var for while 0xFF 0xfg 0123t 4321 // input\nreturn".as_slice(),
            b"\"a\\\" b\"\"bad\\\n\" foo foobar fooo bar .123. \"unclosed\\",
            b"\xfffoo a.c. \x80if \"\xe9\" //foo\nfunction",
        ] {
            let mut wide: Vec<u16> = bytes.iter().copied().map(u16::from).collect();
            wide.extend(" \u{212a}return \"🦀\"".encode_utf16());
            for i in 0..=bytes.len() {
                assert_eq!(
                    regex.find_first_range_latin1(bytes, i),
                    regex.find_first_latin1(bytes, i).map(|m| m.range),
                    "{pattern} at {i}"
                );
                assert_eq!(
                    regex.find_range_at_latin1(bytes, i),
                    regex.find_at_latin1(bytes, i).map(|m| m.range),
                    "{pattern} at {i}"
                );
            }
            for i in 0..=wide.len() {
                assert_eq!(
                    regex.find_first_range_ucs2(&wide, i),
                    regex.find_first_ucs2(&wide, i).map(|m| m.range),
                    "{pattern} at {i}"
                );
                assert_eq!(
                    regex.find_range_at_ucs2(&wide, i),
                    regex.find_at_ucs2(&wide, i).map(|m| m.range),
                    "{pattern} at {i}"
                );
            }
        }
    }
}

#[cfg(feature = "utf16")]
#[test]
fn required_input_proof_does_not_admit_empty_matches() {
    for pattern in [r"^", r"a*", r"(?:foo|)", r"(?=ab)", r"a?$", r"\b", r"foo|$"] {
        let regex = Regex::new(pattern).unwrap();
        assert!(!regex.requires_nonempty_match(), "{pattern}");
    }
    for pattern in [r"a", r"(a)", r"abc", r"\d+", r"\bfoo\b"] {
        let regex = Regex::new(pattern).unwrap();
        assert!(regex.requires_nonempty_match(), "{pattern}");
    }
}

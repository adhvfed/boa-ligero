//! Leaf functions of `String.prototype`. See [`crate::native_function::leaf`].
//!
//! Each one needs the `this` value to be a string and every argument to be a string, a number
//! or `undefined`, so that no conversion can run user code. The tests compare each leaf with
//! its built-in.

use std::cmp::{max, min};

use super::String;
use crate::{
    Context, JsStr, JsString, JsValue,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
    value::IntegerOrInfinity,
};

/// `ToIntegerOrInfinity` for an argument that is missing, `undefined` or a number.
#[inline]
fn integer(args: &[JsValue], index: usize) -> Option<IntegerOrInfinity> {
    match args.get(index) {
        None => Some(IntegerOrInfinity::Integer(0)),
        Some(value) if value.is_undefined() => Some(IntegerOrInfinity::Integer(0)),
        Some(value) => value.as_number().map(IntegerOrInfinity::from),
    }
}

/// Like [`integer`], but a missing or `undefined` argument gives `default`.
#[inline]
fn integer_or(args: &[JsValue], index: usize, default: i64) -> Option<IntegerOrInfinity> {
    match args.get(index) {
        None => Some(IntegerOrInfinity::Integer(default)),
        Some(value) if value.is_undefined() => Some(IntegerOrInfinity::Integer(default)),
        Some(value) => value.as_number().map(IntegerOrInfinity::from),
    }
}

/// The index that a `slice` argument selects in a string of `len` code units.
fn relative(position: IntegerOrInfinity, len: i64) -> usize {
    (match position {
        IntegerOrInfinity::Integer(i) if i < 0 => max(len + i, 0),
        IntegerOrInfinity::Integer(i) => min(i, len),
        IntegerOrInfinity::PositiveInfinity => len,
        IntegerOrInfinity::NegativeInfinity => 0,
    }) as usize
}

fn char_code_at(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let IntegerOrInfinity::Integer(i) = integer(args, 0)? else {
        return None;
    };
    // An index outside the string gives `NaN`. That is left to the built-in.
    let unit = string.code_unit_at(usize::try_from(i).ok()?)?;
    Some(unit.into())
}

fn char_at(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    Some(match integer(args, 0)? {
        IntegerOrInfinity::Integer(i) if i >= 0 && i < string.len() as i64 => {
            let i = i as usize;
            crate::js_string!(string.get_expect(i..=i)).into()
        }
        _ => crate::js_string!().into(),
    })
}

fn code_point_at(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    Some(match integer(args, 0)? {
        IntegerOrInfinity::Integer(i) if i >= 0 && i < string.len() as i64 => {
            string.code_point_at(i as usize).as_u32().into()
        }
        _ => JsValue::undefined(),
    })
}

/// The longest search, in code units, that a leaf runs with a budget or a
/// deadline. A leaf cannot charge its work, so a longer search takes the
/// native call, which charges it with [`super::string_index_of`].
const LONGEST_UNCHARGED_SEARCH: usize = 1024;

/// `Some` when a leaf may search `scanned` code units itself.
fn short_search(scanned: usize, context: &Context) -> Option<()> {
    (scanned <= LONGEST_UNCHARGED_SEARCH || !context.requires_execution_checkpoints()).then_some(())
}

fn index_of(this: &JsValue, args: &[JsValue], context: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let search = args.first()?.as_string_borrowed()?;
    let start = integer(args, 1)?.clamp_finite(0, string.len() as i64) as usize;
    short_search(string.len() - start, context)?;
    Some(
        string
            .index_of(search.as_str(), start)
            .map_or(-1, |i| i as i64)
            .into(),
    )
}

fn includes(this: &JsValue, args: &[JsValue], context: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let search = args.first()?.as_string_borrowed()?;
    let start = integer(args, 1)?.clamp_finite(0, string.len() as i64) as usize;
    short_search(string.len() - start, context)?;
    Some(string.index_of(search.as_str(), start).is_some().into())
}

fn starts_with(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let search = args.first()?.as_string_borrowed()?;
    let len = string.len();
    let start = integer(args, 1)?.clamp_finite(0, len as i64) as usize;
    if search.is_empty() {
        return Some(true.into());
    }
    let end = start + search.len();
    if end > len {
        return Some(false.into());
    }
    Some((*search == string.get_expect(start..end)).into())
}

fn slice(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let len = string.len() as i64;
    let from = relative(integer(args, 0)?, len);
    let to = relative(integer_or(args, 1, len)?, len);
    if from >= to {
        return Some(crate::js_string!().into());
    }
    // SAFETY: `from < to <= len`.
    Some(unsafe { JsString::slice_unchecked(&string, from, to) }.into())
}

fn substring(this: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    let string = this.as_string_borrowed()?;
    let len = string.len() as i64;
    let start = integer(args, 0)?.clamp_finite(0, len) as usize;
    let end = integer_or(args, 1, len)?.clamp_finite(0, len) as usize;
    // SAFETY: Both are at most `len`, and `slice_unchecked` takes them in increasing order.
    Some(unsafe { JsString::slice_unchecked(&string, min(start, end), max(start, end)) }.into())
}

fn from_char_code(_: &JsValue, args: &[JsValue], _: &Context) -> Option<JsValue> {
    if args.is_empty() {
        return Some(crate::js_string!().into());
    }
    if args.len() == 1 {
        let unit = args[0].as_i32()? as u16;
        if unit <= 0xFF {
            let byte = unit as u8;
            return Some(JsString::from(JsStr::latin1(&[byte])).into());
        }
        return Some(crate::js_string!(&[unit][..]).into());
    }
    if args.len() <= 16 {
        let mut stack = [0u8; 16];
        let mut len = 0;
        let mut wide: Option<Vec<u16>> = None;
        for arg in args {
            // `ToUint16` of an integer keeps its 16 low bits.
            let unit = arg.as_i32()? as u16;
            if let Some(units) = &mut wide {
                units.push(unit);
            } else if unit <= 0xFF {
                stack[len] = unit as u8;
                len += 1;
            } else {
                let mut units = Vec::with_capacity(args.len());
                units.extend(stack[..len].iter().copied().map(u16::from));
                units.push(unit);
                wide = Some(units);
            }
        }
        return Some(if let Some(units) = wide {
            crate::js_string!(&units[..]).into()
        } else {
            JsString::from(JsStr::latin1(&stack[..len])).into()
        });
    }
    let mut latin1 = Vec::with_capacity(args.len());
    let mut wide: Option<Vec<u16>> = None;
    for arg in args {
        // `ToUint16` of an integer keeps its 16 low bits.
        let unit = arg.as_i32()? as u16;
        if let Some(units) = &mut wide {
            units.push(unit);
        } else if unit <= 0xFF {
            latin1.push(unit as u8);
        } else {
            let mut units = Vec::with_capacity(args.len());
            units.extend(latin1.iter().copied().map(u16::from));
            units.push(unit);
            wide = Some(units);
        }
    }
    Some(if let Some(units) = wide {
        crate::js_string!(&units[..]).into()
    } else {
        JsString::from(JsStr::latin1(&latin1)).into()
    })
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] = &[
    (String::char_code_at, char_code_at),
    (String::char_at, char_at),
    (String::code_point_at, code_point_at),
    (String::index_of, index_of),
    (String::includes, includes),
    (String::starts_with, starts_with),
    (String::slice, slice),
    (String::substring, substring),
    (String::from_char_code, from_char_code),
];

impl String {
    /// Register the leaf functions of `String.prototype`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAction, js_string, run_test_actions};

    fn subjects() -> Vec<JsValue> {
        [
            js_string!(),
            js_string!("a"),
            js_string!("hello world, hello"),
            js_string!(&[0xd83d, 0xde00, 0x61][..]),
            js_string!(&[0xd83d][..]),
            js_string!("\u{e9}\u{e9}"),
        ]
        .into_iter()
        .map(JsValue::from)
        .collect()
    }

    /// Positions that clamp, wrap, round and fall outside of the string.
    fn positions() -> Vec<JsValue> {
        let mut values: Vec<JsValue> = [
            0.0,
            -0.0,
            0.5,
            1.5,
            -1.5,
            2.9,
            -2.9,
            100.0,
            -100.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            4_294_967_296.5,
        ]
        .into_iter()
        .map(JsValue::new)
        .collect();
        values.extend([0, 1, 2, 3, -1, -2, i32::MAX, i32::MIN].map(JsValue::new));
        values.push(JsValue::undefined());
        values
    }

    fn needles() -> Vec<JsValue> {
        [
            js_string!(),
            js_string!("l"),
            js_string!("hello"),
            js_string!("o w"),
            js_string!("zz"),
            js_string!(&[0xd83d][..]),
            js_string!(&[0xde00][..]),
        ]
        .into_iter()
        .map(JsValue::from)
        .collect()
    }

    fn same(a: &JsValue, b: &JsValue) -> bool {
        JsValue::same_value(a, b)
    }

    #[test]
    fn leaves_match_their_builtins() {
        let mut context = Context::default();
        let mut reached = 0;
        for &(function, leaf) in LEAVES {
            let mut cases: Vec<Vec<JsValue>> = vec![vec![]];
            for p in positions() {
                cases.push(vec![p.clone()]);
                for q in positions() {
                    cases.push(vec![p.clone(), q]);
                }
            }
            for n in needles() {
                cases.push(vec![n.clone()]);
                for p in positions() {
                    cases.push(vec![n.clone(), p]);
                }
            }
            for subject in subjects() {
                for args in &cases {
                    let Some(actual) = leaf(&subject, args, &context) else {
                        continue;
                    };
                    reached += 1;
                    let expected = function(&subject, args, &mut context).unwrap();
                    assert!(
                        same(&expected, &actual),
                        "{subject:?} {args:?}: {expected:?} != {actual:?}"
                    );
                }
            }
        }
        assert!(reached > 1000, "only {reached} cases reached a leaf");
    }

    #[test]
    fn leaves_decline_what_needs_coercion() {
        let context = Context::default();
        let object = JsValue::from(crate::JsObject::with_null_proto());
        let subject = JsValue::from(js_string!("abc"));
        let from_char_code: NativeFunctionPointer = String::from_char_code;
        for &(function, leaf) in LEAVES {
            // A `this` value that is not a string primitive. `String.fromCharCode` ignores it.
            if !std::ptr::fn_addr_eq(function, from_char_code) {
                assert!(leaf(&JsValue::new(1), &[JsValue::new(0)], &context).is_none());
                assert!(leaf(&object, &[JsValue::new(0)], &context).is_none());
            }
            // An argument that converts.
            assert!(leaf(&subject, std::slice::from_ref(&object), &context).is_none());
            assert!(leaf(&subject, &[JsValue::new(true)], &context).is_none());
            assert!(leaf(&subject, &[JsValue::null()], &context).is_none());
        }
    }

    #[test]
    fn a_call_reaches_the_leaf() {
        run_test_actions([
            TestAction::run(
                "var t = 'hello world'; var s = 0;
                 for (var i = 0; i < 10; i++) s += t.charCodeAt(i) + t.indexOf('o', i);",
            ),
            TestAction::assert_eq("s", 1055),
            TestAction::assert_context(|context| context.vm.native_builtin_fast_calls >= 20),
        ]);
    }

    #[test]
    fn a_replaced_method_is_not_a_leaf() {
        run_test_actions([
            TestAction::run("String.prototype.indexOf = function () { return 'replaced'; };"),
            TestAction::assert_eq("'abc'.indexOf('b')", js_string!("replaced")),
        ]);
    }

    #[test]
    fn a_receiver_that_is_a_string_object_uses_the_builtin() {
        run_test_actions([
            TestAction::run(
                "var calls = 0;
                 var o = { toString() { calls++; return 'abc'; } };",
            ),
            TestAction::assert_eq("String.prototype.charAt.call(o, 1)", js_string!("b")),
            TestAction::assert_eq("new String('abc').slice(1)", js_string!("bc")),
            TestAction::assert_eq("calls", 1),
        ]);
    }
}

//! Leaf functions of `Math`. See [`crate::native_function::leaf`].
//!
//! Each one handles only arguments that are already numbers, so that `ToNumber` cannot run user
//! code. The tests compare each leaf with its built-in.

#![allow(
    clippy::float_cmp,
    reason = "The built-ins compare numbers exactly, as the specification does."
)]

use super::{Math, number};
use crate::{
    JsValue,
    native_function::{NativeFunctionPointer, leaf::LeafFunction},
};

/// The first argument, if it is a number.
#[inline]
fn first(args: &[JsValue]) -> Option<f64> {
    args.first()?.as_number()
}

macro_rules! unary {
    ($name:ident, |$n:ident| $result:expr) => {
        fn $name(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
            let $n = first(args)?;
            Some($result)
        }
    };
}

unary!(abs, |n| number(n.abs()));
unary!(ceil, |n| number(n.ceil()));
unary!(floor, |n| number(n.floor()));
unary!(trunc, |n| number(n.trunc()));
unary!(sqrt, |n| n.sqrt().into());
unary!(round, |n| if n.fract() == -0.5 {
    number(n.ceil())
} else {
    number(n.round())
});
unary!(sign, |n| if n == 0f64 {
    n.into()
} else {
    n.signum().into()
});

unary!(sin, |n| n.sin().into());
unary!(cos, |n| n.cos().into());
unary!(tan, |n| n.tan().into());
unary!(atan, |n| n.atan().into());
unary!(asin, |n| n.asin().into());
unary!(acos, |n| n.acos().into());
unary!(exp, |n| n.exp().into());
unary!(log, |n| n.ln().into());
unary!(log2, |n| n.log2().into());
unary!(log10, |n| n.log10().into());
unary!(cbrt, |n| n.cbrt().into());
unary!(fround, |n| f64::from(n as f32).into());

fn atan2(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
    let y = args.first()?.as_number()?;
    let x = args.get(1)?.as_number()?;
    Some(y.atan2(x).into())
}

fn imul(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
    let x = args.first()?.as_i32()?;
    let y = args.get(1)?.as_i32()?;
    Some(x.wrapping_mul(y).into())
}

fn max(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
    let mut highest = f64::NEG_INFINITY;
    for arg in args {
        let num = arg.as_number()?;
        highest = if highest.is_nan() {
            continue;
        } else if num.is_nan() {
            f64::NAN
        } else {
            match (highest, num) {
                (x, y) if x == 0f64 && y == 0f64 && x.signum() != y.signum() => 0f64,
                (x, y) => x.max(y),
            }
        };
    }
    Some(number(highest))
}

fn min(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
    let mut lowest = f64::INFINITY;
    for arg in args {
        let num = arg.as_number()?;
        lowest = if lowest.is_nan() {
            continue;
        } else if num.is_nan() {
            f64::NAN
        } else {
            match (lowest, num) {
                (x, y) if x == 0f64 && y == 0f64 && x.signum() != y.signum() => -0f64,
                (x, y) => x.min(y),
            }
        };
    }
    Some(number(lowest))
}

fn pow(_: &JsValue, args: &[JsValue], _: &crate::Context) -> Option<JsValue> {
    let x = args.first()?.as_number()?;
    let y = args.get(1)?.as_number()?;
    if y.is_nan() || (f64::abs(x) == 1f64 && y.is_infinite()) {
        return Some(f64::NAN.into());
    }
    Some(x.powf(y).into())
}

/// Each leaf with its built-in.
const LEAVES: &[(NativeFunctionPointer, LeafFunction)] = &[
    (Math::abs, abs),
    (Math::ceil, ceil),
    (Math::floor, floor),
    (Math::trunc, trunc),
    (Math::sqrt, sqrt),
    (Math::round, round),
    (Math::sign, sign),
    (Math::imul, imul),
    (Math::max, max),
    (Math::min, min),
    (Math::pow, pow),
    (Math::sin, sin),
    (Math::cos, cos),
    (Math::tan, tan),
    (Math::atan, atan),
    (Math::asin, asin),
    (Math::acos, acos),
    (Math::exp, exp),
    (Math::log, log),
    (Math::log2, log2),
    (Math::log10, log10),
    (Math::cbrt, cbrt),
    (Math::fround, fround),
    (Math::atan2, atan2),
];

impl Math {
    /// Register the leaf functions of `Math`.
    pub(crate) fn register_leaves(register: &mut dyn FnMut(NativeFunctionPointer, LeafFunction)) {
        for &(function, leaf) in LEAVES {
            register(function, leaf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, JsValue, TestAction, run_test_actions};

    /// Numbers where a leaf can differ from its built-in: zeros, ties, limits and `NaN`.
    fn numbers() -> Vec<JsValue> {
        let mut values: Vec<JsValue> = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_999_999_999_94,
            4_503_599_627_370_497.5,
            1e21,
            -1e21,
            2_147_483_647.0,
            2_147_483_648.0,
            -2_147_483_648.0,
            -2_147_483_649.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]
        .into_iter()
        .map(JsValue::new)
        .collect();
        values.extend([1, -1, 7, i32::MAX, i32::MIN].map(JsValue::new));
        values
    }

    #[test]
    fn leaves_match_their_builtins() {
        let mut context = Context::default();
        let values = numbers();
        for &(function, leaf) in LEAVES {
            let mut cases: Vec<Vec<JsValue>> = vec![vec![]];
            for a in &values {
                cases.push(vec![a.clone()]);
                for b in &values {
                    cases.push(vec![a.clone(), b.clone()]);
                }
            }
            cases.push(values.clone());
            for args in cases {
                let expected = function(&JsValue::undefined(), &args, &mut context).unwrap();
                let Some(actual) = leaf(&JsValue::undefined(), &args, &context) else {
                    continue;
                };
                // The same number, and the same representation, so that later arithmetic and
                // element reads take the same paths.
                assert_eq!(
                    (expected.as_i32(), expected.as_number().map(f64::to_bits)),
                    (actual.as_i32(), actual.as_number().map(f64::to_bits)),
                    "{args:?}"
                );
            }
        }
    }

    #[test]
    fn leaves_decline_what_needs_coercion() {
        let context = Context::default();
        let object = JsValue::from(crate::JsObject::with_null_proto());
        for &(_, leaf) in LEAVES {
            for args in [
                vec![],
                vec![JsValue::undefined()],
                vec![JsValue::from(crate::js_string!("1"))],
                vec![object.clone()],
            ] {
                // `Math.max()` and `Math.min()` accept no arguments.
                if args.is_empty() {
                    continue;
                }
                assert!(
                    leaf(&JsValue::undefined(), &args, &context).is_none(),
                    "{args:?}"
                );
            }
        }
    }

    #[test]
    fn a_call_reaches_the_leaf() {
        // `native_builtin_fast_calls` counts the calls that a leaf completed.
        run_test_actions([
            TestAction::run("var s = 0; for (var i = 0; i < 10; i++) s += Math.floor(i / 3);"),
            TestAction::assert_eq("s", 12),
            TestAction::assert_context(|context| context.vm.native_builtin_fast_calls >= 10),
        ]);
    }

    #[test]
    fn a_replaced_builtin_is_not_a_leaf() {
        run_test_actions([
            TestAction::run("Math.floor = function () { return 42; };"),
            TestAction::assert_eq("Math.floor(1.5)", 42),
        ]);
    }

    #[test]
    fn a_value_that_coerces_runs_user_code() {
        run_test_actions([
            TestAction::run("var seen = 0; var o = { valueOf() { seen++; return 4; } };"),
            TestAction::assert_eq("Math.sqrt(o)", 2),
            TestAction::assert_eq("seen", 1),
        ]);
    }
}

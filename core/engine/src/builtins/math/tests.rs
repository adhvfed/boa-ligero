use crate::{TestAction, run_test_actions};

#[test]
fn abs() {
    run_test_actions([
        TestAction::assert_eq("Math.abs(3 - 5)", 2.0),
        TestAction::assert_eq("Math.abs(1.23456 - 7.89012)", 6.655_559_999_999_999_5),
    ]);
}

#[test]
fn acos() {
    run_test_actions([
        TestAction::assert_eq("Math.acos(8 / 10)", 0.643_501_108_793_284_3),
        TestAction::assert_eq("Math.acos(5 / 3)", f64::NAN),
        TestAction::assert_eq("Math.acos(1)", 0.0),
        TestAction::assert_eq("Math.acos(2)", f64::NAN),
    ]);
}

#[test]
fn acosh() {
    run_test_actions([
        TestAction::assert_with_op("Math.acosh(2)", |v, _| {
            float_cmp::approx_eq!(f64, v.as_number().unwrap(), 1.316_957_896_924_816_6)
        }),
        TestAction::assert_eq("Math.acosh(-1)", f64::NAN),
        TestAction::assert_eq("Math.acosh(0.5)", f64::NAN),
        TestAction::assert_eq("Math.acosh(1e308)", 709.889_355_822_726_f64),
        TestAction::assert_eq("Math.acosh(Number.MAX_VALUE)", 710.475_860_073_943_9_f64),
    ]);
}

#[test]
fn asin() {
    run_test_actions([
        TestAction::assert_eq("Math.asin(6 / 10)", 0.643_501_108_793_284_4),
        TestAction::assert_eq("Math.asin(5 / 3)", f64::NAN),
    ]);
}

#[test]
fn asinh() {
    run_test_actions([
        TestAction::assert_eq("Math.asinh(1)", 0.881_373_587_019_543),
        TestAction::assert_eq("Math.asinh(0)", 0.0),
        TestAction::assert_eq("Math.asinh(1e308)", 709.889_355_822_726_f64),
        TestAction::assert_eq("Math.asinh(-1e308)", -709.889_355_822_726_f64),
        TestAction::assert_eq("Math.asinh(Number.MAX_VALUE)", 710.475_860_073_943_9_f64),
    ]);
}

#[test]
fn atan() {
    run_test_actions([
        TestAction::assert_eq("Math.atan(1)", std::f64::consts::FRAC_PI_4),
        TestAction::assert_eq("Math.atan(0)", 0.0),
        TestAction::assert_eq("Math.atan(-0)", -0.0),
    ]);
}

#[test]
fn atan2() {
    run_test_actions([
        TestAction::assert_eq("Math.atan2(90, 15)", 1.405_647_649_380_269_9),
        TestAction::assert_eq("Math.atan2(15, 90)", 0.165_148_677_414_626_83),
    ]);
}

#[test]
fn cbrt() {
    run_test_actions([
        TestAction::assert_eq("Math.cbrt(64)", 4.0),
        TestAction::assert_eq("Math.cbrt(-1)", -1.0),
        TestAction::assert_eq("Math.cbrt(1)", 1.0),
    ]);
}

#[test]
fn ceil() {
    run_test_actions([
        TestAction::assert_eq("Math.ceil(1.95)", 2.0),
        TestAction::assert_eq("Math.ceil(4)", 4.0),
        TestAction::assert_eq("Math.ceil(-7.004)", -7.0),
    ]);
}

#[test]
fn clz32() {
    run_test_actions([
        TestAction::assert_eq("Math.clz32()", 32),
        TestAction::assert_eq("Math.clz32({})", 32),
        TestAction::assert_eq("Math.clz32(-173)", 0),
        TestAction::assert_eq("Math.clz32('1')", 31),
        TestAction::assert_eq("Math.clz32(2147483647)", 1),
        TestAction::assert_eq("Math.clz32(Infinity)", 32),
        TestAction::assert_eq("Math.clz32(true)", 31),
        TestAction::assert_eq("Math.clz32(0)", 32),
    ]);
}

#[test]
fn cos() {
    run_test_actions([
        TestAction::assert_eq("Math.cos(0)", 1.0),
        TestAction::assert_eq("Math.cos(1)", 0.540_302_305_868_139_8),
    ]);
}

#[test]
fn cosh() {
    run_test_actions([
        TestAction::assert_eq("Math.cosh(0)", 1.0),
        TestAction::assert_eq("Math.cosh(1)", 1.543_080_634_815_243_7),
        TestAction::assert_eq("Math.cosh(-1)", 1.543_080_634_815_243_7),
    ]);
}

#[test]
fn exp() {
    run_test_actions([
        TestAction::assert_eq("Math.exp(0)", 1.0),
        TestAction::assert_eq("Math.exp(-1)", 0.367_879_441_171_442_33),
        TestAction::assert_eq("Math.exp(2)", 7.389_056_098_930_65),
    ]);
}

#[test]
fn expm1() {
    run_test_actions([
        TestAction::assert_eq("Math.expm1()", f64::NAN),
        TestAction::assert_eq("Math.expm1({})", f64::NAN),
        TestAction::assert_with_op("Math.expm1(1)", |v, _| {
            float_cmp::approx_eq!(f64, v.as_number().unwrap(), 1.718_281_828_459_045)
        }),
        TestAction::assert_with_op("Math.expm1(-1)", |v, _| {
            float_cmp::approx_eq!(f64, v.as_number().unwrap(), -0.632_120_558_828_557_7)
        }),
        TestAction::assert_with_op("Math.expm1(0)", |v, _| {
            float_cmp::approx_eq!(f64, v.as_number().unwrap(), 0.0)
        }),
        TestAction::assert_with_op("Math.expm1(2)", |v, _| {
            float_cmp::approx_eq!(f64, v.as_number().unwrap(), 6.389_056_098_930_65)
        }),
    ]);
}

#[test]
fn floor() {
    run_test_actions([
        TestAction::assert_eq("Math.floor(1.95)", 1.0),
        TestAction::assert_eq("Math.floor(-3.01)", -4.0),
        TestAction::assert_eq("Math.floor(3.01)", 3.0),
    ]);
}

#[test]
fn fround() {
    run_test_actions([
        TestAction::assert_eq("Math.fround(NaN)", f64::NAN),
        TestAction::assert_eq("Math.fround(Infinity)", f64::INFINITY),
        TestAction::assert_eq("Math.fround(5)", 5.0),
        TestAction::assert_eq("Math.fround(5.5)", 5.5),
        TestAction::assert_eq("Math.fround(5.05)", 5.050_000_190_734_863),
        TestAction::assert_eq("Math.fround(-5.05)", -5.050_000_190_734_863),
        TestAction::assert_eq("Math.fround()", f64::NAN),
    ]);
}

#[test]
fn hypot() {
    run_test_actions([
        TestAction::assert_eq("Math.hypot()", 0.0),
        TestAction::assert_eq("Math.hypot(3, 4)", 5.0),
        TestAction::assert_eq("Math.hypot(5, 12)", 13.0),
        TestAction::assert_eq("Math.hypot(3, 4, -5)", 7.071_067_811_865_475_5),
        TestAction::assert_eq("Math.hypot(4, [5], 6)", 8.774_964_387_392_123),
        TestAction::assert_eq("Math.hypot(3, -Infinity)", f64::INFINITY),
        TestAction::assert_eq("Math.hypot(12)", 12.0),
    ]);
}

#[test]
fn imul() {
    run_test_actions([
        TestAction::assert_eq("Math.imul(3, 4)", 12),
        TestAction::assert_eq("Math.imul(-5, 12)", -60),
        TestAction::assert_eq("Math.imul(0xffffffff, 5)", -5),
        TestAction::assert_eq("Math.imul(0xfffffffe, 5)", -10),
        TestAction::assert_eq("Math.imul(12)", 0),
        TestAction::assert_eq("Math.imul()", 0),
    ]);
}

#[test]
fn log() {
    run_test_actions([
        TestAction::assert_eq("Math.log(1)", 0.0),
        TestAction::assert_eq("Math.log(10)", std::f64::consts::LN_10),
        TestAction::assert_eq("Math.log(-1)", f64::NAN),
    ]);
}

#[test]
fn log1p() {
    run_test_actions([
        TestAction::assert_eq("Math.log1p(1)", std::f64::consts::LN_2),
        TestAction::assert_eq("Math.log1p(0)", 0.0),
        TestAction::assert_eq("Math.log1p(-0.9999999999999999)", -36.736_800_569_677_1),
        TestAction::assert_eq("Math.log1p(-1)", f64::NEG_INFINITY),
        TestAction::assert_eq("Math.log1p(-1.000000000000001)", f64::NAN),
        TestAction::assert_eq("Math.log1p(-2)", f64::NAN),
        TestAction::assert_eq("Math.log1p()", f64::NAN),
    ]);
}

#[test]
fn log10() {
    run_test_actions([
        TestAction::assert_eq("Math.log10(2)", std::f64::consts::LOG10_2),
        TestAction::assert_eq("Math.log10(1)", 0.0),
        TestAction::assert_eq("Math.log10(-2)", f64::NAN),
    ]);
}

#[test]
fn log2() {
    run_test_actions([
        TestAction::assert_eq("Math.log2(3)", 1.584_962_500_721_156),
        TestAction::assert_eq("Math.log2(1)", 0.0),
        TestAction::assert_eq("Math.log2(-2)", f64::NAN),
    ]);
}

#[test]
fn max() {
    run_test_actions([
        TestAction::assert_eq("Math.max(10, 20)", 20.0),
        TestAction::assert_eq("Math.max(-10, -20)", -10.0),
        TestAction::assert_eq("Math.max(-10, 20)", 20.0),
    ]);
}

#[test]
fn min() {
    run_test_actions([
        TestAction::assert_eq("Math.min(10, 20)", 10.0),
        TestAction::assert_eq("Math.min(-10, -20)", -20.0),
        TestAction::assert_eq("Math.min(-10, 20)", -10.0),
    ]);
}

#[test]
fn pow() {
    run_test_actions([
        TestAction::assert_eq("Math.pow(2, 10)", 1_024.0),
        TestAction::assert_eq("Math.pow(-7, 2)", 49.0),
        TestAction::assert_eq("Math.pow(4, 0.5)", 2.0),
        TestAction::assert_eq("Math.pow(7, -2)", 0.020_408_163_265_306_12),
        TestAction::assert_eq("Math.pow(241.983, 3)", 14_169_501.445_809_089),
        TestAction::assert_eq("(-7.921244093333203e121) ** 3", f64::NEG_INFINITY),
        TestAction::assert("Object.is((-Number.MIN_VALUE) ** 3, -0)"),
        TestAction::assert_eq("Math.pow(147, -3)", 1.0 / 3_176_523.0),
        TestAction::assert_eq("Math.pow(-147, -3)", -1.0 / 3_176_523.0),
        TestAction::assert("Object.is(147 ** -3, '147' ** '-3')"),
        TestAction::assert("Object.is(Math.pow(-0, 0.5), 0)"),
        TestAction::assert("Object.is((-0) ** 3, -0)"),
        TestAction::assert("Object.is((-Infinity) ** 0.5, Infinity)"),
        TestAction::assert_eq("Math.pow(1, NaN)", f64::NAN),
        TestAction::assert_eq("Math.pow(1, Infinity)", f64::NAN),
        TestAction::assert_eq("Math.pow(1, -Infinity)", f64::NAN),
        TestAction::assert_eq("Math.pow(-1, Infinity)", f64::NAN),
        TestAction::assert_eq("Math.pow(-1, -Infinity)", f64::NAN),
    ]);
}

#[test]
fn round() {
    run_test_actions([
        TestAction::assert_eq("Math.round(20.5)", 21.0),
        TestAction::assert_eq("Math.round(-20.3)", -20.0),
    ]);
}

#[test]
fn sign() {
    run_test_actions([
        TestAction::assert_eq("Math.sign(3)", 1.0),
        TestAction::assert_eq("Math.sign(-3)", -1.0),
        TestAction::assert_eq("Math.sign(0)", 0.0),
    ]);
}

#[test]
fn sin() {
    run_test_actions([
        TestAction::assert_eq("Math.sin(0)", 0.0),
        TestAction::assert_eq("Math.sin(1)", 0.841_470_984_807_896_5),
    ]);
}

#[test]
fn sinh() {
    run_test_actions([
        TestAction::assert_eq("Math.sinh(0)", 0.0),
        TestAction::assert_eq("Math.sinh(1)", 1.175_201_193_643_801_4),
    ]);
}

#[test]
fn sqrt() {
    run_test_actions([
        TestAction::assert_eq("Math.sqrt(0)", 0.0),
        TestAction::assert_eq("Math.sqrt(2)", std::f64::consts::SQRT_2),
        TestAction::assert_eq("Math.sqrt(9)", 3.0),
    ]);
}

#[test]
fn tan() {
    run_test_actions([TestAction::assert_with_op("Math.tan(1.1)", |v, _| {
        float_cmp::approx_eq!(f64, v.as_number().unwrap(), 1.964_759_657_248_652_5)
    })]);
}

#[test]
fn tanh() {
    run_test_actions([
        TestAction::assert_eq("Math.tanh(1)", 0.761_594_155_955_764_9),
        TestAction::assert_eq("Math.tanh(0)", 0.0),
    ]);
}

#[test]
fn trunc() {
    run_test_actions([
        TestAction::assert_eq("Math.trunc(13.37)", 13.0),
        TestAction::assert_eq("Math.trunc(0.123)", 0.0),
    ]);
}

#[test]
fn integral_results_keep_negative_zero() {
    run_test_actions([
        TestAction::assert("Object.is(Math.floor(-0), -0) && Object.is(Math.ceil(-0.5), -0)"),
        TestAction::assert("Object.is(Math.trunc(-0.5), -0) && Object.is(Math.round(-0.5), -0)"),
        TestAction::assert("Object.is(Math.min(0, -0), -0) && Object.is(Math.max(0, -0), 0)"),
        TestAction::assert("Object.is(Math.abs(-0), 0) && Number.isNaN(Math.floor(NaN))"),
        TestAction::assert("Math.floor(-2147483648.5) === -2147483649"),
        TestAction::assert("Math.abs(-2147483648) === 2147483648 && Math.max() === -Infinity"),
        TestAction::assert("Math.floor(2147483647.5) + 1 === 2147483648"),
    ]);
}

#[cfg(feature = "float16")]
#[test]
fn f64_to_f16_exact_ieee754_rounding() {
    use super::f64_to_f16;

    // 1. Every non-NaN binary16 value must round-trip losslessly through f64.
    for bits in 0u16..=u16::MAX {
        let h = float16::f16::from_bits(bits);
        let roundtrip = f64_to_f16(h.to_f64());
        if h.is_nan() {
            assert!(roundtrip.is_nan(), "NaN bits {bits:#06x} became non-NaN");
        } else {
            assert_eq!(
                roundtrip.to_bits(),
                bits,
                "round-trip mismatch for f16 bits {bits:#06x}"
            );
        }
    }

    // 2. Signed zeros, infinities, NaN.
    assert_eq!(f64_to_f16(0.0).to_bits(), 0x0000);
    assert_eq!(f64_to_f16(-0.0).to_bits(), 0x8000);
    assert_eq!(f64_to_f16(f64::INFINITY).to_bits(), 0x7C00);
    assert_eq!(f64_to_f16(f64::NEG_INFINITY).to_bits(), 0xFC00);
    assert!(f64_to_f16(f64::NAN).is_nan());
    assert!(f64_to_f16(-f64::NAN).is_nan());
    // Signaling / low-payload NaN must still produce a NaN (never Infinity).
    assert!(f64_to_f16(f64::from_bits(0x7FF0_0000_0000_0001)).is_nan());
    assert!(f64_to_f16(f64::from_bits(0xFFF0_0000_0000_0001)).is_nan());

    // 3. Double-rounding traps (x86_64 f16c f64 -> f32 -> f16 fails these).
    // 1.0 + 2^-10 + 2^-11 - 2^-52 is strictly below midpoint between 0x3C01 and 0x3C02:
    // casting to f32 rounds up to the exact midpoint, then f16 ties-to-even rounds up to 0x3C02.
    let below_odd_mid = f64::from_bits((1.0_f64.to_bits()) | (1u64 << 42) | ((1u64 << 41) - 1));
    assert_eq!(f64_to_f16(below_odd_mid).to_bits(), 0x3C01);
    assert_eq!(f64_to_f16(-below_odd_mid).to_bits(), 0xBC01);

    // 4. Lower-32-bit sticky traps (naive >>32 truncation drops bit 0 and misrounds to even).
    // 1.0 + 2^-11 + 2^-52 is strictly above midpoint between 0x3C00 and 0x3C01 -> must round up!
    let above_even_mid = f64::from_bits((1.0_f64.to_bits()) | (1u64 << 41) | 1);
    assert_eq!(f64_to_f16(above_even_mid).to_bits(), 0x3C01);
    assert_eq!(f64_to_f16(-above_even_mid).to_bits(), 0xBC01);

    // Exact ties-to-even on normal numbers.
    let exact_even_mid = f64::from_bits((1.0_f64.to_bits()) | (1u64 << 41));
    assert_eq!(f64_to_f16(exact_even_mid).to_bits(), 0x3C00);
    let exact_odd_mid = f64::from_bits((1.0_f64.to_bits()) | (1u64 << 42) | (1u64 << 41));
    assert_eq!(f64_to_f16(exact_odd_mid).to_bits(), 0x3C02);

    // 5. Subnormal boundaries and ties-to-even.
    // Smallest subnormal is 2^-24 (0x0001). Halfway is 2^-25.
    let half_min_subnormal = f64::from_bits(0x3E60_0000_0000_0000); // 2^-25
    assert_eq!(f64_to_f16(half_min_subnormal).to_bits(), 0x0000); // ties to even (0)
    assert_eq!(f64_to_f16(-half_min_subnormal).to_bits(), 0x8000); // ties to even (-0)
    // 2^-25 + 1 ULP(f64) is strictly above halfway -> rounds up to 0x0001!
    let just_above_half_min = f64::from_bits(0x3E60_0000_0000_0001);
    assert_eq!(f64_to_f16(just_above_half_min).to_bits(), 0x0001);
    assert_eq!(f64_to_f16(-just_above_half_min).to_bits(), 0x8001);
    // 1.5 * 2^-24 ties to even (0x0002).
    let three_halves_min = 1.5 * 2.0_f64.powi(-24);
    assert_eq!(f64_to_f16(three_halves_min).to_bits(), 0x0002);
    // Subnormal-to-normal carry: 2^-14 - 2^-25 ties to even (0x0400 = smallest normal 2^-14).
    let subnormal_to_normal_tie = 2.0_f64.powi(-14) - 2.0_f64.powi(-25);
    assert_eq!(f64_to_f16(subnormal_to_normal_tie).to_bits(), 0x0400);
    // Just below that tie -> stays max subnormal (0x03FF).
    let below_sub_to_norm = f64::from_bits(subnormal_to_normal_tie.to_bits() - 1);
    assert_eq!(f64_to_f16(below_sub_to_norm).to_bits(), 0x03FF);
    // f64 subnormal underflows to signed zero.
    assert_eq!(f64_to_f16(f64::from_bits(1)).to_bits(), 0x0000);
    assert_eq!(f64_to_f16(-f64::from_bits(1)).to_bits(), 0x8000);

    // 6. Overflow boundary: max finite f16 is 65504 (0x7BFF); midpoint to 65536 is 65520.
    assert_eq!(f64_to_f16(65504.0).to_bits(), 0x7BFF);
    assert_eq!(f64_to_f16(65520.0).to_bits(), 0x7C00); // ties to even -> +Inf
    assert_eq!(f64_to_f16(-65520.0).to_bits(), 0xFC00); // ties to even -> -Inf
    let just_below_overflow = f64::from_bits(65520.0_f64.to_bits() - 1);
    assert_eq!(f64_to_f16(just_below_overflow).to_bits(), 0x7BFF);
    assert_eq!(f64_to_f16(-just_below_overflow).to_bits(), 0xFBFF);
    assert_eq!(f64_to_f16(65536.0).to_bits(), 0x7C00);
    assert_eq!(f64_to_f16(1e100).to_bits(), 0x7C00);
    assert_eq!(f64_to_f16(-1e100).to_bits(), 0xFC00);
}

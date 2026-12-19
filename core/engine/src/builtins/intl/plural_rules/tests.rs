use crate::{TestAction, js_string, run_test_actions};

#[test]
fn plural_selection_preserves_bigints_and_exact_decimal_strings() {
    run_test_actions([TestAction::assert_eq(
        r#"
            const ceil = new Intl.PluralRules("en", {
                maximumFractionDigits: 0,
                roundingMode: "ceil",
            });
            const floor = new Intl.PluralRules("en", {
                maximumFractionDigits: 0,
                roundingMode: "floor",
            });
            [
                ceil.select(1n),
                ceil.select(1.0000000000000001),
                ceil.select("1.0000000000000001"),
                floor.select(0.99999999999999999),
                floor.select("0.99999999999999999"),
                floor.selectRange(1n, "1."),
                floor.selectRange(1n, "0.99999999999999999"),
                floor.selectRange(-1n, "+1"),
            ].join("|");
        "#,
        js_string!("one|one|other|one|other|one|other|one"),
    )]);
}

#[test]
fn plural_range_converts_endpoints_in_order_after_validating_the_receiver() {
    run_test_actions([TestAction::assert_eq(
        r#"
            const rules = new Intl.PluralRules("en");
            const log = [];
            const input = (name, value) => ({
                [Symbol.toPrimitive](hint) {
                    log.push(name + ":" + hint);
                    rules.lastInput = name;
                    return value;
                },
            });
            const observe = (call) => {
                try {
                    log.push(call());
                } catch (error) {
                    log.push(error.name);
                }
            };

            observe(() => rules.select.call({}, input("invalid receiver", 1n)));
            observe(() => rules.selectRange(input("skipped", 1n), undefined));
            observe(() => rules.selectRange(input("nan", NaN), input("end", 1n)));
            observe(() => rules.selectRange({
                [Symbol.toPrimitive]() {
                    log.push("throws");
                    throw new Error("stop");
                },
            }, input("unreached", 1n)));
            observe(() => rules.select(input("single", 1n)));
            log.join("|");
        "#,
        js_string!(
            "TypeError|TypeError|nan:number|end:number|RangeError|throws|Error|single:number|one"
        ),
    )]);
}

mod miri {

    use indoc::indoc;

    use crate::{TestAction, js_string, run_test_actions};

    #[test]
    fn finalization_registry_simple() {
        run_test_actions([
            TestAction::run(indoc! {r#"
            let counter = 0;
            const registry = new FinalizationRegistry(() => {
                counter++;
            });

            registry.register(["foo"]);
        "#}),
            TestAction::assert_eq("counter", 0),
            TestAction::inspect_context(|_| boa_gc::force_collect()),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            // Callback should run at least once
            TestAction::assert_eq("counter", 1),
        ]);
    }

    #[test]
    fn cleanup_survives_idle_turns_and_rearms_after_collection() {
        run_test_actions([
            TestAction::run(indoc! {r#"
                const cleaned = [];
                const registry = new FinalizationRegistry(value => {
                    Promise.resolve().then(() => cleaned.push(value));
                });
                let target = {};
                registry.register(target, "first");
            "#}),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            TestAction::run("target = null"),
            TestAction::inspect_context(|ctx| {
                boa_gc::force_collect();
                ctx.run_jobs_until_stalled().unwrap();
            }),
            TestAction::assert_eq("cleaned.join()", js_string!("first")),
            TestAction::run("target = {}; registry.register(target, 'second')"),
            TestAction::inspect_context(|ctx| {
                boa_gc::force_collect();
                ctx.run_jobs_until_stalled().unwrap();
            }),
            TestAction::assert_eq("cleaned.join()", js_string!("first")),
            TestAction::run("target = null"),
            TestAction::inspect_context(|ctx| {
                boa_gc::force_collect();
                ctx.run_jobs().unwrap();
            }),
            TestAction::assert_eq("cleaned.join()", js_string!("first,second")),
        ]);
    }

    #[test]
    fn finalization_registry_young_collection() {
        run_test_actions([
            TestAction::run(indoc! {r#"
            let counter = 0;
            const registry = new FinalizationRegistry(() => {
                counter++;
            });
            const kept = ["kept"];
            registry.register(kept);
            registry.register(["foo"]);
        "#}),
            TestAction::inspect_context(|ctx| {
                boa_gc::force_collect_young();
                // With `gc-stress`, a collection during the script can make the target old,
                // and only a full collection frees an old object.
                if cfg!(feature = "gc-stress") {
                    boa_gc::force_collect();
                }
                ctx.run_jobs().unwrap();
            }),
            TestAction::assert_eq("counter", 1),
            TestAction::inspect_context(|ctx| {
                boa_gc::force_collect_young();
                boa_gc::force_collect();
                ctx.run_jobs().unwrap();
            }),
            TestAction::assert_eq("counter", 1),
            TestAction::assert_eq("kept[0]", js_string!("kept")),
        ]);
    }

    #[test]
    fn finalization_registry_unregister() {
        run_test_actions([
            TestAction::run(indoc! {r#"
            let counter = 0;
            const registry = new FinalizationRegistry(() => {
                counter++;
            });

            {
                let array = ["foo"];
                registry.register(array, undefined, array);
                registry.unregister(array);
            }

        "#}),
            TestAction::assert_eq("counter", 0),
            TestAction::inspect_context(|_| boa_gc::force_collect()),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            // Callback shouldn't run
            TestAction::assert_eq("counter", 0),
        ]);
    }

    #[test]
    fn finalization_registry_held_value_handover() {
        run_test_actions([
            TestAction::run(indoc! {r#"
            let counter = 0;
            const registry = new FinalizationRegistry((value) => {
                counter += value.increment;
            });

            registry.register(["foo"], { increment: 5 });
        "#}),
            TestAction::assert_eq("counter", 0),
            TestAction::inspect_context(|_| boa_gc::force_collect()),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            // Registry should handover the held value as argument
            TestAction::assert_eq("counter", 5),
        ]);
    }

    #[test]
    fn finalization_registry_unrelated_unregister_token() {
        run_test_actions([
            TestAction::run(indoc! {r#"
            let counter = 0;

            const registry = new FinalizationRegistry((value) => {
                counter += 1;
            });

            registry.register(["foo"], undefined, {});
            registry.unregister({});
        "#}),
            TestAction::assert_eq("counter", 0),
            TestAction::inspect_context(|_| boa_gc::force_collect()),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            // Object should not have been unregistered if the token is not the correct one
            TestAction::assert_eq("counter", 1),
        ]);
    }

    #[test]
    fn finalization_registry_symbol_target_and_unregister() {
        run_test_actions([
            TestAction::run(indoc! {r#"
                let heldValues = [];
                const registry = new FinalizationRegistry((value) => {
                    heldValues.push(value);
                });

                {
                    let sym1 = Symbol("target1");
                    let sym2 = Symbol("target2");
                    let tok = Symbol("token");
                    registry.register(sym1, "first");
                    registry.register(sym2, "second", tok);
                    registry.unregister(tok);
                }
            "#}),
            TestAction::inspect_context(|_| boa_gc::force_collect()),
            TestAction::inspect_context(|ctx| ctx.run_jobs().unwrap()),
            TestAction::assert_eq("heldValues.length", 1),
            TestAction::assert_eq("heldValues[0]", js_string!("first")),
        ]);
    }
}

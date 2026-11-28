//! Guarded prototype resolution for ordinary `instanceof`.

use std::{cell::RefCell, ptr::fn_addr_eq};

use arrayvec::ArrayVec;

use super::ordinary_get_prototype_of;
use crate::{
    Context, JsObject, JsResult, JsSymbol, JsValue,
    builtins::function::{BuiltInFunctionObject, OrdinaryFunction},
    object::{
        ErasedObject, JsPrototype, PROTOTYPE,
        shape::{Shape, WeakShape},
    },
    property::PropertyKey,
    value::JsObjectBorrow,
};

#[derive(Debug)]
struct ShapeEntry<T> {
    shape: WeakShape,
    version: u64,
    slots: T,
}

type ShapeCache<T> = RefCell<ArrayVec<ShapeEntry<T>, 2>>;

#[derive(Clone, Copy, Debug)]
struct ConstructorSlots {
    prototype: u32,
    inherits_has_instance: bool,
}

/// Cache slot locations while reloading the live values on every access.
#[derive(Debug, Default)]
pub(crate) struct ConstructorPrototypeCache {
    constructor: ShapeCache<ConstructorSlots>,
    has_instance: ShapeCache<u32>,
}

impl ConstructorPrototypeCache {
    pub(crate) fn instance_of(&self, value: &JsValue, target: &JsValue) -> Option<bool> {
        let constructor = target.as_object_borrowed()?;
        if !OrdinaryFunction::has_ordinary_call(&constructor) {
            return None;
        }
        let constructor = constructor.try_borrow().ok()?;
        let shape = constructor.shape();
        let slots = self.constructor_slots(&constructor)?;
        if !slots.inherits_has_instance
            || !shape.with_prototype(|holder| holder.is_some_and(|holder| self.has_builtin(holder)))
        {
            return None;
        }

        let Some(object) = value.as_object_borrowed() else {
            return Some(false);
        };
        let expected = read_prototype(&constructor, slots.prototype)?;
        ordinary_chain_contains(&object, &expected)
    }

    #[inline]
    fn constructor_slots(&self, constructor: &ErasedObject) -> Option<ConstructorSlots> {
        let shape = constructor.shape();
        cached_slots(&self.constructor, shape, || {
            Some(ConstructorSlots {
                prototype: constructor
                    .properties()
                    .get_own_named_data_property_index(&PropertyKey::String(PROTOTYPE))?,
                inherits_has_instance: shape
                    .lookup(&PropertyKey::Symbol(JsSymbol::has_instance()))
                    .is_none(),
            })
        })
    }

    #[inline]
    fn has_builtin(&self, holder: &JsObject) -> bool {
        if !holder.uses_ordinary_property_reads() {
            return false;
        }
        let Ok(holder) = holder.try_borrow() else {
            return false;
        };
        let index = cached_slots(&self.has_instance, holder.shape(), || {
            holder
                .properties()
                .get_own_named_data_property_index(&PropertyKey::Symbol(JsSymbol::has_instance()))
        });
        index
            .and_then(|index| holder.properties().storage.get(index as usize))
            .and_then(JsValue::as_object_borrowed)
            .is_some_and(|method| BuiltInFunctionObject::is_has_instance(&method))
    }
}

#[inline]
fn cached_slots<T: Copy>(
    cache: &ShapeCache<T>,
    shape: &Shape,
    lookup: impl FnOnce() -> Option<T>,
) -> Option<T> {
    let version = shape.layout_version();
    if let Some(entry) = cache
        .borrow()
        .iter()
        .find(|entry| entry.version == version && entry.shape.points_to(shape))
    {
        return Some(entry.slots);
    }

    let slots = lookup()?;
    let has_room = {
        let mut entries = cache.borrow_mut();
        entries.retain(|entry| entry.shape.is_upgradable() && !entry.shape.points_to(shape));
        !entries.is_full()
    };
    if has_room {
        // Creating a weak shape can collect, so prepare it outside the cache borrow.
        let entry = ShapeEntry {
            shape: shape.into(),
            version,
            slots,
        };
        drop(cache.borrow_mut().try_push(entry));
    }
    Some(slots)
}

#[inline]
fn read_prototype(object: &ErasedObject, index: u32) -> Option<JsObjectBorrow<'_>> {
    let prototype = object
        .properties()
        .storage
        .get(index as usize)?
        .as_object_borrowed()?;
    has_ordinary_prototype(&prototype).then_some(prototype)
}

#[inline]
fn has_ordinary_prototype(object: &JsObject) -> bool {
    fn_addr_eq::<_, fn(&JsObject, &mut Context) -> JsResult<JsPrototype>>(
        object.vtable().__get_prototype_of__,
        ordinary_get_prototype_of,
    )
}

fn ordinary_chain_contains(object: &JsObject, expected: &JsObject) -> Option<bool> {
    enum Step {
        Match,
        Next(JsObject),
        End,
    }

    let mut next = None;
    loop {
        let cursor = next.as_ref().unwrap_or(object);
        if !has_ordinary_prototype(cursor) {
            return None;
        }
        let parent = {
            let cursor = cursor.try_borrow().ok()?;
            cursor.shape().with_prototype(|parent| match parent {
                Some(parent) if JsObject::equals(parent, expected) => Step::Match,
                Some(parent) => Step::Next(parent.clone()),
                None => Step::End,
            })
        };
        match parent {
            Step::Next(parent) => next = Some(parent),
            Step::Match => return Some(true),
            Step::End => return Some(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;

    use crate::{Context, JsValue, Source, js_string, property::Attribute};

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("evaluate script")
    }

    fn check(context: &mut Context, value: &str, target: &str, expected: Option<bool>) {
        let value = eval(context, value);
        let target = eval(context, target);
        assert_eq!(value.try_ordinary_instance_of(&target, context), expected);
    }

    #[test]
    fn instance_and_construction_reload_the_same_prototype_slot() {
        let mut context = Context::default();
        eval(&mut context, "function C() {} const first = new C();");
        check(&mut context, "first", "C", Some(true));

        eval(&mut context, "C.prototype = {}; const second = new C();");
        check(&mut context, "first", "C", Some(false));
        check(&mut context, "second", "C", Some(true));
        assert_eq!(
            eval(
                &mut context,
                "Object.getPrototypeOf(second) === C.prototype"
            ),
            true.into()
        );

        eval(&mut context, "C.prototype = 1;");
        check(&mut context, "first", "C", None);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            try { first instanceof C } catch (error) {
                error instanceof TypeError && !(1 instanceof C)
                    && Object.getPrototypeOf(new C()) === Object.prototype
            }
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn custom_has_instance_and_bound_targets_use_their_own_semantics() {
        let mut context = Context::default();
        eval(
            &mut context,
            "function C() {} const first = new C(); const bound = C.bind(null);",
        );
        check(&mut context, "first", "C", Some(true));
        check(&mut context, "first", "bound", None);
        assert_eq!(
            eval(
                &mut context,
                "first instanceof bound && new bound() instanceof C"
            ),
            true.into()
        );

        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            let customCalls = 0;
            Object.defineProperty(C, Symbol.hasInstance, {
                value() { ++customCalls; return false; },
            });
            !(first instanceof C) && !(first instanceof bound) && customCalls === 2
        "#}
            ),
            true.into()
        );
        check(&mut context, "first", "C", None);
    }

    #[test]
    fn an_inherited_has_instance_slot_is_reloaded_between_checks() {
        let mut context = Context::default();
        eval(
            &mut context,
            indoc! {r#"
            function C() {}
            const first = new C();
            const parent = Object.create(Function.prototype);
            Object.defineProperty(parent, Symbol.hasInstance, {
                value: Function.prototype[Symbol.hasInstance], writable: true,
            });
            Object.setPrototypeOf(C, parent);
        "#},
        );
        check(&mut context, "first", "C", Some(true));
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            let calls = 0;
            parent[Symbol.hasInstance] = function () { ++calls; return false; };
            !(first instanceof C) && calls === 1
        "#}
            ),
            true.into()
        );
        check(&mut context, "first", "C", None);
    }

    #[test]
    fn proxy_constructor_and_prototypes_keep_their_traps() {
        let mut context = Context::default();
        eval(
            &mut context,
            indoc! {r#"
            function C() {}
            const first = new C();
            const accesses = [];
            const wrapped = new Proxy(C, {
                get(target, key, receiver) {
                    accesses.push(key === Symbol.hasInstance ? "hasInstance" : key);
                    return Reflect.get(target, key, receiver);
                },
            });
            let prototypeCalls = 0;
            const link = new Proxy({}, {
                getPrototypeOf() { ++prototypeCalls; return C.prototype; },
            });
            const chained = Object.create(link);
        "#},
        );
        check(&mut context, "first", "wrapped", None);
        check(&mut context, "chained", "C", None);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            first instanceof wrapped && new wrapped() instanceof C
                && accesses.join() === "hasInstance,prototype,prototype"
                && chained instanceof C && prototypeCalls === 1
        "#}
            ),
            true.into()
        );

        eval(
            &mut context,
            "const proxyPrototype = new Proxy({}, {}); C.prototype = proxyPrototype;",
        );
        check(&mut context, "first", "C", None);
        assert_eq!(
            eval(
                &mut context,
                "Object.getPrototypeOf(new C()) === proxyPrototype"
            ),
            true.into()
        );
    }

    #[test]
    fn accessor_prototypes_run_getters_on_the_fallback() {
        let mut context = Context::default();
        eval(
            &mut context,
            indoc! {r#"
            const proto = {};
            const instance = Object.create(proto);
            const arrow = () => {};
            function C() {}
            const bound = C.bind(null);
            let reads = 0;
            for (const callable of [arrow, bound]) {
                Object.defineProperty(callable, "prototype", {
                    get() { ++reads; return proto; },
                });
            }
        "#},
        );
        check(&mut context, "instance", "arrow", None);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            instance instanceof arrow && Object.getPrototypeOf(Reflect.construct(C, [], bound)) === proto
                && reads === 2
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn cross_realm_construction_uses_the_foreign_prototype_and_default() {
        let mut context = Context::default();
        let foreign = context.create_realm().unwrap();
        let home = context.enter_realm(foreign);
        let constructor = eval(&mut context, "(function Foreign() {})");
        let default = eval(&mut context, "Object.prototype");
        context.enter_realm(home);
        context
            .register_global_property(js_string!("Foreign"), constructor, Attribute::all())
            .unwrap();
        context
            .register_global_property(js_string!("foreignDefault"), default, Attribute::all())
            .unwrap();

        eval(&mut context, "const foreign = new Foreign();");
        check(&mut context, "foreign", "Foreign", Some(true));
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            Foreign.prototype = null;
            Object.getPrototypeOf(new Foreign()) === foreignDefault
        "#}
            ),
            true.into()
        );
        check(&mut context, "foreign", "Foreign", None);
    }

    #[test]
    fn instance_fast_path_checks_the_builtin_call_limit() {
        let mut context = Context::default();
        eval(&mut context, "function C() {} const first = new C();");
        let lhs = eval(&mut context, "first");
        let rhs = eval(&mut context, "C");
        assert_eq!(lhs.try_ordinary_instance_of(&rhs, &context), Some(true));
        context.runtime_limits_mut().set_recursion_limit(0);
        assert!(lhs.try_ordinary_instance_of(&rhs, &context).is_none());
        let error = lhs.instance_of(&rhs, &mut context).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Maximum call stack size exceeded")
        );
    }
}

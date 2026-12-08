//! Guarded prototype resolution for ordinary `instanceof`.

use std::{cell::RefCell, ptr::fn_addr_eq};

use arrayvec::ArrayVec;

use super::ordinary_get_prototype_of;
use crate::{
    Context, JsObject, JsResult, JsSymbol, JsValue,
    builtins::function::{BuiltInFunctionObject, OrdinaryFunction},
    object::{
        ErasedObject, JsPrototype, PROTOTYPE,
        shape::{Shape, WeakShape, slot::SlotAttributes},
    },
    property::PropertyKey,
    value::JsObjectBorrow,
};

#[cfg(test)]
thread_local! {
    /// How many `instanceof` checks passed the cached checks of the constructor on this thread.
    static FAST_INSTANCE_OF: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
struct ShapeEntry<T> {
    shape_address: usize,
    shape: WeakShape,
    version: u64,
    slots: T,
}

type ShapeCache<T> = RefCell<ArrayVec<ShapeEntry<T>, 2>>;

#[derive(Clone, Copy, Debug)]
struct ConstructorSlots {
    prototype: u32,
    /// The constructor has no own `Symbol.hasInstance`, and its prototype has the built-in
    /// one in a property that can never change. The prototype of a layout never changes, so
    /// this holds for as long as the layout does.
    ordinary_has_instance: bool,
}

/// The layout that `new` gives to an object whose prototype is `prototype`.
#[derive(Debug)]
struct InstanceShape {
    prototype: usize,
    shape: WeakShape,
}

const INSTANCE_SHAPES: usize = 16;

/// Where the own `prototype` data property of a constructor with a given layout is stored.
#[derive(Debug)]
struct PrototypeSlot {
    shape_address: usize,
    shape: WeakShape,
    layout_version: u64,
    index: u32,
}

const PROTOTYPE_SLOTS: usize = 16;

/// Cache slot locations while reloading the live values on every access.
#[derive(Debug, Default)]
pub(crate) struct ConstructorPrototypeCache {
    constructor: ShapeCache<ConstructorSlots>,
    instances: RefCell<[Option<InstanceShape>; INSTANCE_SHAPES]>,
    prototype_slots: RefCell<[Option<PrototypeSlot>; PROTOTYPE_SLOTS]>,
}

impl ConstructorPrototypeCache {
    #[inline]
    fn instance_index(prototype: usize) -> usize {
        // Objects are at least 16 bytes apart, so the low bits carry no information.
        (prototype >> 4) % INSTANCE_SHAPES
    }

    /// The object in the own `prototype` data property of `constructor`, read
    /// from the slot that an earlier read found for this layout. It is `None`
    /// when `constructor` has no such property, when the property holds
    /// something other than an object, or when `constructor` does not use
    /// ordinary property reads. The caller then does the general `[[Get]]`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn own_prototype(&self, constructor: &JsObject) -> Option<JsObject> {
        if !constructor.uses_ordinary_property_reads() {
            return None;
        }
        let constructor = constructor.try_borrow().ok()?;
        let index = self.prototype_slot_index(&constructor)?;
        constructor
            .properties()
            .storage
            .get(index as usize)?
            .as_object()
    }

    /// Resolves the cached empty-instance [`Shape`] for `constructor`'s own
    /// `prototype` data property without cloning `prototype` on a cache hit.
    ///
    /// Returns:
    /// - `None` when `constructor` does not have an ordinary own `prototype`
    ///   data property holding an object.
    /// - `Some(Ok(shape))` when the empty-instance shape for `prototype` is cached.
    /// - `Some(Err(prototype))` when the own `prototype` object was found, but
    ///   its instance shape has not been cached yet.
    #[inline]
    pub(crate) fn instance_shape_for_constructor(
        &self,
        constructor: &JsObject,
        template_shape_matches: impl FnOnce(&Shape) -> bool,
        template_prototype_index: usize,
    ) -> Option<Result<Shape, JsObject>> {
        let constructor_ref = constructor.try_borrow().ok()?;
        let shape = constructor_ref.shape();
        let index = if template_shape_matches(shape) {
            template_prototype_index
        } else {
            if !constructor.uses_ordinary_property_reads() {
                return None;
            }
            self.prototype_slot_index(&constructor_ref)? as usize
        };
        let prototype = constructor_ref
            .properties()
            .storage
            .get(index)?
            .as_object_borrowed()?;
        if let Some(instance_shape) = self.instance_shape(&prototype) {
            return Some(Ok(instance_shape));
        }
        Some(Err((*prototype).clone()))
    }

    #[inline]
    fn prototype_slot_index(&self, constructor: &ErasedObject) -> Option<u32> {
        let shape = constructor.shape();
        let address = shape.to_addr_usize();
        let hit = match &self.prototype_slots.borrow()[(address >> 4) % PROTOTYPE_SLOTS] {
            Some(slot)
                if slot.shape_address == address
                    && slot.layout_version == shape.layout_version()
                    && slot.shape.points_to(shape) =>
            {
                Some(slot.index)
            }
            _ => None,
        };
        if let Some(index) = hit {
            return Some(index);
        }
        self.find_prototype_slot_index(constructor)
    }

    #[cold]
    #[inline(never)]
    fn find_prototype_slot_index(&self, constructor: &ErasedObject) -> Option<u32> {
        let shape = constructor.shape();
        let index = constructor
            .properties()
            .get_own_named_data_property_index(&PropertyKey::String(PROTOTYPE))?;
        // Creating a weak shape can collect, so prepare it outside the cache borrow.
        let address = shape.to_addr_usize();
        let entry = PrototypeSlot {
            shape_address: address,
            shape: shape.into(),
            layout_version: shape.layout_version(),
            index,
        };
        self.prototype_slots.borrow_mut()[(address >> 4) % PROTOTYPE_SLOTS] = Some(entry);
        Some(index)
    }

    /// The layout of an empty ordinary object with `prototype`, if an earlier
    /// construction recorded it. A live shape owns its prototype, so a shape
    /// that can still be upgraded belongs to the object at its address.
    #[inline]
    pub(crate) fn instance_shape(&self, prototype: &JsObject) -> Option<Shape> {
        let address = prototype.addr();
        let entries = self.instances.borrow();
        let entry = entries[Self::instance_index(address)].as_ref()?;
        if entry.prototype != address {
            return None;
        }
        let shape = entry.shape.upgrade()?;
        debug_assert!(shape.has_prototype(prototype));
        Some(shape)
    }

    /// Records the layout of an empty ordinary object with `prototype`.
    pub(crate) fn remember_instance_shape(&self, prototype: &JsObject, shape: &Shape) {
        if !shape.is_shared() || !shape.has_prototype(prototype) {
            return;
        }
        // Creating a weak shape can collect, so prepare it outside the cache borrow.
        let address = prototype.addr();
        let entry = InstanceShape {
            prototype: address,
            shape: shape.into(),
        };
        self.instances.borrow_mut()[Self::instance_index(address)] = Some(entry);
    }

    #[inline]
    pub(crate) fn instance_of(&self, value: &JsValue, target: &JsValue) -> Option<bool> {
        let constructor = target.as_object_borrowed()?;
        if !OrdinaryFunction::has_ordinary_call(&constructor) {
            return None;
        }
        let constructor = constructor.try_borrow().ok()?;
        let slots = self.constructor_slots(&constructor)?;
        if !slots.ordinary_has_instance {
            return None;
        }

        #[cfg(test)]
        FAST_INSTANCE_OF.with(|count| count.set(count.get() + 1));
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
                ordinary_has_instance: shape
                    .lookup(&PropertyKey::Symbol(JsSymbol::has_instance()))
                    .is_none()
                    && shape.with_prototype(|holder| holder.is_some_and(has_fixed_builtin)),
            })
        })
    }
}

/// Whether `holder` has the built-in `Symbol.hasInstance` of `Function.prototype` in an own data
/// property that is neither writable nor configurable, so that the property never changes.
pub(crate) fn has_fixed_builtin(holder: &JsObject) -> bool {
    if !holder.uses_ordinary_property_reads() {
        return false;
    }
    let Ok(holder) = holder.try_borrow() else {
        return false;
    };
    let key = PropertyKey::Symbol(JsSymbol::has_instance());
    let Some(slot) = holder.shape().lookup(&key) else {
        return false;
    };
    if slot.attributes.is_accessor_descriptor()
        || slot
            .attributes
            .intersects(SlotAttributes::WRITABLE | SlotAttributes::CONFIGURABLE)
    {
        return false;
    }
    holder
        .properties()
        .storage
        .get(slot.index as usize)
        .and_then(JsValue::as_object_borrowed)
        .is_some_and(|method| BuiltInFunctionObject::is_has_instance(&method))
}

#[inline]
fn cached_slots<T: Copy>(
    cache: &ShapeCache<T>,
    shape: &Shape,
    lookup: impl FnOnce() -> Option<T>,
) -> Option<T> {
    let address = shape.to_addr_usize();
    let version = shape.layout_version();
    if let Some(entry) = cache.borrow().iter().find(|entry| {
        entry.shape_address == address && entry.version == version && entry.shape.points_to(shape)
    }) {
        return Some(entry.slots);
    }

    cached_slots_miss(cache, shape, address, version, lookup)
}

#[cold]
#[inline(never)]
fn cached_slots_miss<T: Copy>(
    cache: &ShapeCache<T>,
    shape: &Shape,
    address: usize,
    version: u64,
    lookup: impl FnOnce() -> Option<T>,
) -> Option<T> {
    let slots = lookup()?;
    let has_room = {
        let mut entries = cache.borrow_mut();
        entries.retain(|entry| entry.shape.is_upgradable() && !entry.shape.points_to(shape));
        !entries.is_full()
    };
    if has_room {
        // Creating a weak shape can collect, so prepare it outside the cache borrow.
        let entry = ShapeEntry {
            shape_address: address,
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

#[inline]
pub(crate) fn ordinary_chain_contains(object: &JsObject, expected: &JsObject) -> Option<bool> {
    #[allow(variant_size_differences)]
    enum Step {
        Found(Option<bool>),
        Continue(JsObject),
    }

    if !has_ordinary_prototype(object) {
        return None;
    }
    let step = {
        let obj_ref = object.try_borrow().ok()?;
        obj_ref.shape().with_prototype(|p1| {
            let Some(p1) = p1 else {
                return Step::Found(Some(false));
            };
            if JsObject::equals(p1, expected) {
                return Step::Found(Some(true));
            }
            if !has_ordinary_prototype(p1) {
                return Step::Found(None);
            }
            let Ok(p1_ref) = p1.try_borrow() else {
                return Step::Found(None);
            };
            p1_ref.shape().with_prototype(|p2| {
                let Some(p2) = p2 else {
                    return Step::Found(Some(false));
                };
                if JsObject::equals(p2, expected) {
                    return Step::Found(Some(true));
                }
                if !has_ordinary_prototype(p2) {
                    return Step::Found(None);
                }
                let Ok(p2_ref) = p2.try_borrow() else {
                    return Step::Found(None);
                };
                p2_ref.shape().with_prototype(|p3| match p3 {
                    None => Step::Found(Some(false)),
                    Some(p3) if JsObject::equals(p3, expected) => Step::Found(Some(true)),
                    Some(p3) => Step::Continue(p3.clone()),
                })
            })
        })
    };
    match step {
        Step::Found(result) => result,
        Step::Continue(next) => ordinary_chain_contains_tail(next, expected),
    }
}

#[cold]
#[inline(never)]
fn ordinary_chain_contains_tail(mut current: JsObject, expected: &JsObject) -> Option<bool> {
    enum Step {
        Match,
        Next(JsObject),
        End,
    }

    loop {
        if !has_ordinary_prototype(&current) {
            return None;
        }
        let parent = {
            let cursor = current.try_borrow().ok()?;
            cursor.shape().with_prototype(|parent| match parent {
                Some(parent) if JsObject::equals(parent, expected) => Step::Match,
                Some(parent) => Step::Next(parent.clone()),
                None => Step::End,
            })
        };
        match parent {
            Step::Next(parent) => current = parent,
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
    fn a_writable_inherited_has_instance_is_left_to_the_general_path() {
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
        // The property can change, so the cached checks do not answer for it.
        check(&mut context, "first", "C", None);
        assert_eq!(eval(&mut context, "first instanceof C"), true.into());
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

    /// The layout of the objects that `new C()` makes comes from a cache, so
    /// each test builds its constructor from the function template.
    #[test]
    fn construction_remembers_the_layout_of_each_prototype() {
        let mut context = Context::default();
        eval(
            &mut context,
            "function C() { this.a = 1; } const first = new C(); const second = new C();",
        );
        let prototype = eval(&mut context, "C.prototype");
        let prototype = prototype.as_object().unwrap().clone();
        let cached = context
            .constructor_prototypes()
            .instance_shape(&prototype)
            .expect("the first construction records the layout");
        assert!(cached.has_prototype(&prototype));
        assert_eq!(
            eval(
                &mut context,
                "Object.getPrototypeOf(first) === C.prototype && Object.getPrototypeOf(second) === C.prototype && second.a === 1"
            ),
            true.into()
        );

        // A replaced `prototype` has no recorded layout until it is used.
        eval(&mut context, "C.prototype = { tag: 1 };");
        let replaced = eval(&mut context, "C.prototype");
        assert!(
            context
                .constructor_prototypes()
                .instance_shape(&replaced.as_object().unwrap().clone())
                .is_none()
        );
        assert_eq!(
            eval(
                &mut context,
                "const third = new C(); Object.getPrototypeOf(third) === C.prototype && third.tag === 1 && !(first instanceof C)"
            ),
            true.into()
        );
        assert!(
            context
                .constructor_prototypes()
                .instance_shape(&replaced.as_object().unwrap().clone())
                .is_some()
        );
    }

    #[test]
    fn construction_reads_a_replaced_prototype_every_time() {
        let mut context = Context::default();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            function C() {}
            const out = [];
            for (let i = 0; i < 4; i++) {
                out.push(i === 2 ? Object.getPrototypeOf(new C()) === Object.prototype
                                 : Object.getPrototypeOf(new C()) === C.prototype);
                C.prototype = i === 1 ? 7 : { i };
                const made = new C();
                out.push(i === 1 ? Object.getPrototypeOf(made) === Object.prototype
                                 : Object.getPrototypeOf(made) === C.prototype);
            }
            out.every(Boolean)
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn construction_honours_new_target_proxies_bound_functions_and_classes() {
        let mut context = Context::default();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            function C() { this.fromC = true; }
            function D() {}
            new C(); new C();
            const out = [];
            const viaD = Reflect.construct(C, [], D);
            out.push(Object.getPrototypeOf(viaD) === D.prototype, viaD.fromC);

            const log = [];
            const target = new Proxy(D, { get(t, k, r) { log.push(String(k)); return Reflect.get(t, k, r); } });
            const viaProxy = Reflect.construct(C, [], target);
            out.push(Object.getPrototypeOf(viaProxy) === D.prototype, log.join() === "prototype");

            const Bound = C.bind(null);
            out.push(Object.getPrototypeOf(new Bound()) === C.prototype);

            class E extends C { constructor() { super(); this.fromE = true; } }
            const e = new E();
            out.push(Object.getPrototypeOf(e) === E.prototype, e.fromC, e.fromE);

            function F() { return Reflect.construct(C, [], new.target); }
            F.prototype = Object.create(C.prototype);
            out.push(Object.getPrototypeOf(new F()) === F.prototype);

            Object.defineProperty(C, "prototype", { writable: false });
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            out.every(Boolean)
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn construction_keeps_working_while_prototypes_are_collected() {
        let mut context = Context::default();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            let ok = true;
            for (let i = 0; i < 3000; i++) {
                function F() { this.i = i; }
                F.prototype = { marker: i };
                const a = new F();
                const b = new F();
                ok = ok && Object.getPrototypeOf(a) === F.prototype && b.marker === i
                    && Object.getPrototypeOf(b) === Object.getPrototypeOf(a);
            }
            ok
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn construction_in_another_realm_uses_the_realm_of_the_function() {
        let mut context = Context::default();
        let realm = context.create_realm().expect("create a Realm");
        eval(&mut context, "function C() {} new C(); new C();");
        let previous = context.enter_realm(realm);
        eval(
            &mut context,
            "function Other() {} Other.prototype = 1; globalThis.OtherObject = Object.prototype;",
        );
        let other = eval(&mut context, "Other");
        let other_object_prototype = eval(&mut context, "OtherObject");
        context.enter_realm(previous);
        context
            .global_object()
            .set(js_string!("Other"), other, true, &mut context)
            .unwrap();
        context
            .global_object()
            .set(
                js_string!("OtherObjectPrototype"),
                other_object_prototype,
                true,
                &mut context,
            )
            .unwrap();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            new Other(); new Other();
            const made = new Other();
            Object.getPrototypeOf(made) === OtherObjectPrototype
                && OtherObjectPrototype !== Object.prototype
                && Object.getPrototypeOf(new C()) === C.prototype
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn construction_follows_the_prototype_slot_of_classes_and_changed_layouts() {
        let mut context = Context::default();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            class A { constructor() { this.a = 1; } static s1 = 1; }
            class B extends A { constructor() { super(); this.b = 2; } static s2 = 2; }
            const out = [];
            for (let i = 0; i < 3; i++) {
                const b = new B();
                out.push(Object.getPrototypeOf(b) === B.prototype, b.a === 1, b.b === 2);
            }
            // More properties on the constructor move `prototype` into a layout of its own.
            function C() {}
            new C();
            for (let i = 0; i < 40; i++) C["static" + i] = i;
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            C.prototype = { replaced: true };
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            delete C.static3;
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            Object.defineProperty(C, "prototype", { value: { again: 1 } });
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            Object.freeze(C);
            out.push(Object.getPrototypeOf(new C()) === C.prototype);
            // Built-in constructors and subclasses of them use the same lookup.
            class M extends Map { constructor() { super(); this.x = 1; } }
            out.push(new M() instanceof M, Object.getPrototypeOf(new Map()) === Map.prototype);
            // Several constructors in turn, more than the table holds apart.
            const makers = [];
            for (let i = 0; i < 40; i++) {
                const F = function () { this.i = i; };
                F["k" + i] = i;
                makers.push(F);
            }
            for (let round = 0; round < 3; round++) {
                for (const F of makers) out.push(Object.getPrototypeOf(new F()) === F.prototype);
            }
            out.every(Boolean)
        "#}
            ),
            true.into()
        );
    }

    #[test]
    fn construction_of_a_class_remembers_where_its_prototype_is() {
        let mut context = Context::default();
        eval(
            &mut context,
            "class A { constructor() { this.a = 1; } } class B extends A { constructor() { super(); } } new B(); new B();",
        );
        let class = eval(&mut context, "B");
        let class = class.as_object().unwrap().clone();
        let expected = eval(&mut context, "A.prototype");
        // `new B()` runs the constructor of `A` with `B` as `new.target`.
        let prototype = eval(&mut context, "B.prototype");
        let cache = context.constructor_prototypes();
        assert!(cache.prototype_slots.borrow().iter().flatten().count() > 0);
        assert_eq!(cache.own_prototype(&class), prototype.as_object());
        assert_ne!(prototype, expected);
    }

    /// `instanceof` while constructors change their `prototype`, their own `Symbol.hasInstance`
    /// and their own prototype, with bound functions, proxies and primitives as operands.
    /// `instanceof_cases.expected` is what Node prints for `instanceof_cases.js`.
    #[test]
    fn instanceof_matches_node() {
        let source = include_str!("instanceof_cases.js");
        let expected = include_str!("instanceof_cases.expected").trim_end();
        let interpreter = || {
            #[allow(unused_mut)]
            let mut context = Context::default();
            #[cfg(feature = "jit")]
            context.disable_jit();
            context
        };
        let mut contexts = vec![("interpreter", interpreter())];
        let mut metered = interpreter();
        metered.set_instruction_budget(usize::MAX / 2);
        contexts.push(("metered", metered));
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        for (name, optimizing) in [("baseline", false), ("optimizing", true)] {
            let mut context = Context::builder().jit(true).build().unwrap();
            crate::jit::configure_for_tests(&mut context, optimizing);
            contexts.push((name, context));
        }
        for (mode, mut context) in contexts {
            let before = super::FAST_INSTANCE_OF.with(std::cell::Cell::get);
            let result = eval(&mut context, source)
                .to_string(&mut context)
                .unwrap()
                .to_std_string_escaped();
            for (line, (actual, expected)) in result.lines().zip(expected.lines()).enumerate() {
                assert_eq!(actual, expected, "{mode}, line {}", line + 1);
            }
            assert_eq!(result.lines().count(), expected.lines().count(), "{mode}");
            let fast = super::FAST_INSTANCE_OF.with(std::cell::Cell::get) - before;
            if matches!(mode, "interpreter" | "metered") {
                assert!(fast > 300, "{mode}: {fast}");
            }
        }
    }
}

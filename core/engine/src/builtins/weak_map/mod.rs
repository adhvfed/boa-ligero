//! Boa's implementation of ECMAScript's `WeakMap` builtin object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma262/#sec-weakmap-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap

use std::cell::{Cell, RefCell};

use crate::{
    Context, JsArgs, JsData, JsResult, JsString, JsValue,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject,
        map::add_entries_from_iterable, symbol::is_registered_symbol,
    },
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    js_error, js_string,
    object::{ErasedVTableObject, JsObject, internal_methods::get_prototype_from_constructor},
    property::Attribute,
    realm::Realm,
    string::StaticJsStrings,
    symbol::{JsSymbol, WeakSymbol},
};
use boa_gc::{Finalize, Gc, Trace, Tracer};
use rustc_hash::FxHashMap;

#[derive(JsData)]
pub(crate) struct NativeWeakMap {
    objects: boa_gc::WeakMap<ErasedVTableObject, JsValue>,
    symbols: RefCell<FxHashMap<u64, (WeakSymbol, JsValue)>>,
    counted_in_non_roots: Cell<bool>,
}

impl NativeWeakMap {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            objects: boa_gc::WeakMap::new(),
            symbols: RefCell::new(FxHashMap::default()),
            counted_in_non_roots: Cell::new(false),
        }
    }

    fn prune_dead_symbols(symbols: &mut FxHashMap<u64, (WeakSymbol, JsValue)>) {
        loop {
            let before = symbols.len();
            symbols.retain(|_, (sym, _)| sym.is_alive());
            if symbols.len() == before {
                break;
            }
        }
    }

    pub(crate) fn insert_object(&mut self, key: &Gc<ErasedVTableObject>, value: JsValue) {
        self.objects.insert(key, value);
    }

    pub(crate) fn remove_object(&mut self, key: &Gc<ErasedVTableObject>) -> bool {
        self.objects.remove(key)
    }

    pub(crate) fn contains_object(&self, key: &Gc<ErasedVTableObject>) -> bool {
        self.objects.contains_key(key)
    }

    pub(crate) fn get_object(&self, key: &Gc<ErasedVTableObject>) -> Option<JsValue> {
        self.objects
            .get(key)
            .and_then(|entry| entry.value().map(|v| v.clone()))
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn get_object_with<R>(
        &self,
        key: &Gc<ErasedVTableObject>,
        f: impl FnOnce(&JsValue) -> R,
    ) -> Option<R> {
        self.objects.get_with(key, f)
    }

    pub(crate) fn insert_symbol(&mut self, key: &JsSymbol, value: JsValue) {
        let symbols = self.symbols.get_mut();
        Self::prune_dead_symbols(symbols);
        symbols.insert(key.hash(), (key.downgrade(), value));
    }

    pub(crate) fn remove_symbol(&mut self, key: &JsSymbol) -> bool {
        let symbols = self.symbols.get_mut();
        let Some((weak, _)) = symbols.remove(&key.hash()) else {
            return false;
        };
        weak.is_alive()
    }

    pub(crate) fn contains_symbol(&self, key: &JsSymbol) -> bool {
        self.symbols
            .borrow()
            .get(&key.hash())
            .is_some_and(|(weak, _)| weak.is_alive())
    }

    pub(crate) fn get_symbol(&self, key: &JsSymbol) -> Option<JsValue> {
        self.symbols
            .borrow()
            .get(&key.hash())
            .filter(|(weak, _)| weak.is_alive())
            .map(|(_, value)| value.clone())
    }
}

impl Finalize for NativeWeakMap {}

// SAFETY: `objects` is traced directly, and every entry remaining in `symbols` is
// consistently counted in `trace_non_roots` and marked in `trace`. Dead symbol entries
// are only pruned before `non_root_count` accounting for this map (either in
// `trace_non_roots`, or in `trace` when this map bypassed `trace_non_roots`), so
// `ref_count` and `non_root_count` remain balanced and no dangling `Gc` pointer can exist.
unsafe impl Trace for NativeWeakMap {
    unsafe fn trace(&self, tracer: &mut Tracer) {
        // SAFETY: `objects` is a valid `Trace` field.
        unsafe { self.objects.trace(tracer) };
        if !self.counted_in_non_roots.replace(false)
            && let Ok(mut symbols) = self.symbols.try_borrow_mut()
        {
            Self::prune_dead_symbols(&mut symbols);
        }
        for (_, value) in self.symbols.borrow().values() {
            // SAFETY: Every retained `JsValue` is valid and live.
            unsafe { value.trace(tracer) };
        }
    }

    unsafe fn trace_non_roots(&self) {
        // SAFETY: `objects` is a valid `Trace` field.
        unsafe { self.objects.trace_non_roots() };
        if let Ok(mut symbols) = self.symbols.try_borrow_mut() {
            Self::prune_dead_symbols(&mut symbols);
        }
        self.counted_in_non_roots.set(true);
        for (_, value) in self.symbols.borrow().values() {
            // SAFETY: Every retained `JsValue` is valid and live.
            unsafe { value.trace_non_roots() };
        }
    }

    fn run_finalizer(&self) {
        Finalize::finalize(self);
        // Release the same GC edges counted in trace_non_roots. Ordinary
        // handle drops do not decrement reference counts during a sweep.
        self.objects.run_finalizer();
        for (_, value) in self.symbols.borrow().values() {
            value.run_finalizer();
        }
    }
}

#[derive(Debug, Trace, Finalize)]
pub(crate) struct WeakMap;

mod leaves;

#[cfg(test)]
mod tests;

impl IntrinsicObject for WeakMap {
    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }

    fn init(realm: &Realm) {
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .property(
                JsSymbol::to_string_tag(),
                Self::NAME,
                Attribute::READONLY | Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE,
            )
            .method(Self::delete, js_string!("delete"), 1)
            .method(Self::get, js_string!("get"), 1)
            .method(Self::has, js_string!("has"), 1)
            .method(Self::set, js_string!("set"), 2)
            .method(Self::get_or_insert, js_string!("getOrInsert"), 2)
            .method(
                Self::get_or_insert_computed,
                js_string!("getOrInsertComputed"),
                2,
            )
            .build();
    }
}

impl BuiltInObject for WeakMap {
    const NAME: JsString = StaticJsStrings::WEAK_MAP;

    const ATTRIBUTE: Attribute = Attribute::WRITABLE.union(Attribute::CONFIGURABLE);
}

impl BuiltInConstructor for WeakMap {
    /// The amount of arguments the `WeakMap` constructor takes.
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 7;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::weak_map;

    /// `WeakMap ( [ iterable ] )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-weakmap-iterable
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/WeakMap
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. If NewTarget is undefined, throw a TypeError exception.
        if new_target.is_undefined() {
            return Err(js_error!(TypeError: "WeakMap: cannot call constructor without `new`"));
        }

        // 2. Let map be ? OrdinaryCreateFromConstructor(NewTarget, "%WeakMap.prototype%", « [[WeakMapData]] »).
        // 3. Set map.[[WeakMapData]] to a new empty List.
        let prototype =
            get_prototype_from_constructor(new_target, StandardConstructors::weak_map, context)?;
        let map = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            prototype,
            NativeWeakMap::new(),
        )
        .upcast();

        // 4. If iterable is either undefined or null, return map.
        let iterable = args.get_or_undefined(0);
        if iterable.is_null_or_undefined() {
            return Ok(map.into());
        }

        // 5. Let adder be ? Get(map, "set").
        // 6. If IsCallable(adder) is false, throw a TypeError exception.
        let adder = map
            .get(js_string!("set"), context)?
            .as_function()
            .ok_or_else(|| js_error!(TypeError: "WeakMap: 'add' is not a function"))?;

        // 7. Return ? AddEntriesFromIterable(map, iterable, adder).
        add_entries_from_iterable(&map, iterable, &adder, context)
    }
}

impl WeakMap {
    /// `WeakMap.prototype.delete ( key )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-weakmap.prototype.delete
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/delete
    pub(crate) fn delete(
        this: &JsValue,
        args: &[JsValue],
        _context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let mut map = object
            .as_ref()
            .and_then(JsObject::downcast_mut::<NativeWeakMap>)
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.delete: expected 'this' to be a WeakMap object",
                )
            })?;

        // 3. If CanBeHeldWeakly(key) is false, return false.
        let key = args.get_or_undefined(0);
        if let Some(obj) = key.as_object() {
            Ok(map.remove_object(obj.inner()).into())
        } else if let Some(sym) = key.as_symbol()
            && !is_registered_symbol(&sym)
        {
            Ok(map.remove_symbol(&sym).into())
        } else {
            Ok(false.into())
        }
    }

    /// `WeakMap.prototype.get ( key )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-weakmap.prototype.get
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/get
    pub(crate) fn get(
        this: &JsValue,
        args: &[JsValue],
        _context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let map = object
            .as_ref()
            .and_then(JsObject::downcast_ref::<NativeWeakMap>)
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.get: expected 'this' to be a WeakMap object")
            })?;

        // 3. If CanBeHeldWeakly(key) is false, return undefined.
        let key = args.get_or_undefined(0);
        if let Some(obj) = key.as_object() {
            Ok(map.get_object(obj.inner()).unwrap_or_default())
        } else if let Some(sym) = key.as_symbol()
            && !is_registered_symbol(&sym)
        {
            Ok(map.get_symbol(&sym).unwrap_or_default())
        } else {
            Ok(JsValue::undefined())
        }
    }

    /// `WeakMap.prototype.has ( key )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-weakmap.prototype.has
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/has
    pub(crate) fn has(
        this: &JsValue,
        args: &[JsValue],
        _context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let map = object
            .as_ref()
            .and_then(JsObject::downcast_ref::<NativeWeakMap>)
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.has: expected 'this' to be a WeakMap object")
            })?;

        // 3. If CanBeHeldWeakly(key) is false, return false.
        let key = args.get_or_undefined(0);
        if let Some(obj) = key.as_object() {
            Ok(map.contains_object(obj.inner()).into())
        } else if let Some(sym) = key.as_symbol()
            && !is_registered_symbol(&sym)
        {
            Ok(map.contains_symbol(&sym).into())
        } else {
            Ok(false.into())
        }
    }

    /// `WeakMap.prototype.set ( key, value )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-weakmap.prototype.set
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/set
    pub(crate) fn set(
        this: &JsValue,
        args: &[JsValue],
        _context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let mut map = object
            .as_ref()
            .and_then(JsObject::downcast_mut::<NativeWeakMap>)
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.set: expected 'this' to be a WeakMap object")
            })?;

        // 3. If CanBeHeldWeakly(key) is false, throw a TypeError exception.
        let key = args.get_or_undefined(0);
        let value = args.get_or_undefined(1).clone();
        if let Some(obj) = key.as_object() {
            map.insert_object(obj.inner(), value);
        } else if let Some(sym) = key.as_symbol()
            && !is_registered_symbol(&sym)
        {
            map.insert_symbol(&sym, value);
        } else {
            return Err(js_error!(TypeError:
                "WeakMap.set: expected target argument of type `object`, got target of type `{}`",
                key.type_of()
            ));
        }

        // 7. Return M.
        Ok(this.clone())
    }

    /// `WeakMap.prototype.getOrInsert ( key, value )`
    ///
    /// Given a key and a value, returns the existing value if it exists; otherwise inserts the
    /// provided default value and returns that value.
    ///
    /// More information:
    ///  - [Upsert proposal reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/proposal-upsert/#sec-weakmap.prototype.getOrInsert
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/getOrInsert
    pub(crate) fn get_or_insert(
        this: &JsValue,
        args: &[JsValue],
        _context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let map = object
            .and_then(|obj| obj.clone().downcast::<NativeWeakMap>().ok())
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.getOrInsert: expected 'this' to be a WeakMap object",
                )
            })?;

        // 3. If CanBeHeldWeakly(key) is false, throw a TypeError exception.
        let key_val = args.get_or_undefined(0);
        if let Some(key) = key_val.as_object() {
            if let Some(value) = map.borrow().data().get_object(key.inner()) {
                return Ok(value);
            }
            let value = args.get_or_undefined(1).clone();
            map.borrow_mut()
                .data_mut()
                .insert_object(key.inner(), value.clone());
            Ok(value)
        } else if let Some(sym) = key_val.as_symbol()
            && !is_registered_symbol(&sym)
        {
            if let Some(value) = map.borrow().data().get_symbol(&sym) {
                return Ok(value);
            }
            let value = args.get_or_undefined(1).clone();
            map.borrow_mut()
                .data_mut()
                .insert_symbol(&sym, value.clone());
            Ok(value)
        } else {
            Err(js_error!(TypeError:
                "WeakMap.getOrInsert: expected target argument of type `object`, got target of type `{}`",
                key_val.type_of()
            ))
        }
    }

    /// `WeakMap.prototype.getOrInsertComputed ( key, callback )`
    ///
    /// If the key exists, returns the existing value. Otherwise computes a new value by calling
    /// `callback` with the key, inserts it into the `WeakMap`, and returns it.
    ///
    /// More information:
    ///  - [Upsert proposal reference][spec]
    ///  - [MDN documentation][mdn]
    ///
    /// [spec]: https://tc39.es/proposal-upsert/#sec-weakmap.prototype.getOrInsertComputed
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/WeakMap/getOrInsertComputed
    pub(crate) fn get_or_insert_computed(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let M be the this value.
        // 2. Perform ? RequireInternalSlot(M, [[WeakMapData]]).
        let object = this.as_object();
        let map = object
            .and_then(|obj| obj.clone().downcast::<NativeWeakMap>().ok())
            .ok_or_else(|| {
                js_error!(TypeError:
                    "WeakMap.prototype.getOrInsertComputed: expected 'this' to be a WeakMap object",
                )
            })?;

        // 3. If CanBeHeldWeakly(key) is false, throw a TypeError exception.
        let key_value = args.get_or_undefined(0).clone();
        let key_is_valid = key_value.is_object()
            || key_value
                .as_symbol()
                .is_some_and(|sym| !is_registered_symbol(&sym));
        if !key_is_valid {
            return Err(js_error!(TypeError:
                "WeakMap.getOrInsertComputed: expected target argument of type `object`, got target of type `{}`",
                key_value.type_of()
            ));
        }

        // 4. If IsCallable(callback) is false, throw a TypeError exception.
        let Some(callback_fn) = args.get_or_undefined(1).as_callable() else {
            return Err(js_error!(TypeError:
                "Method WeakMap.prototype.getOrInsertComputed called with non-callable callback function"
            ));
        };

        // 5. For each Record { [[Key]], [[Value]] } p of M.[[WeakMapData]]
        if let Some(key_obj) = key_value.as_object() {
            if let Some(value) = map.borrow().data().get_object(key_obj.inner()) {
                return Ok(value);
            }
        } else if let Some(sym) = key_value.as_symbol()
            && let Some(value) = map.borrow().data().get_symbol(&sym)
        {
            return Ok(value);
        }

        // 6. Let value be ? Call(callback, undefined, « key »).
        // 7. NOTE: The WeakMap may have been modified during execution of callback.
        let value = callback_fn.call(
            &JsValue::undefined(),
            std::slice::from_ref(&key_value),
            context,
        )?;

        // 8-10. Insert or update the entry and return value.
        if let Some(key_obj) = key_value.as_object() {
            map.borrow_mut()
                .data_mut()
                .insert_object(key_obj.inner(), value.clone());
        } else if let Some(sym) = key_value.as_symbol() {
            map.borrow_mut()
                .data_mut()
                .insert_symbol(&sym, value.clone());
        }
        Ok(value)
    }
}

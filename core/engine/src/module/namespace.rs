use std::hash::BuildHasherDefault;

use indexmap::IndexSet;
use rustc_hash::{FxHashMap, FxHasher};

use boa_gc::{Finalize, Trace};

use crate::object::internal_methods::immutable_prototype::immutable_prototype_exotic_set_prototype_of;
use crate::object::internal_methods::{
    InternalMethodPropertyContext, InternalObjectMethods, ORDINARY_INTERNAL_METHODS,
    ordinary_define_own_property, ordinary_delete, ordinary_get, ordinary_get_own_property,
    ordinary_has_property, ordinary_own_property_keys, ordinary_try_get,
};
use crate::object::{JsData, JsPrototype};
use crate::property::{PropertyDescriptor, PropertyKey};
use crate::{Context, JsExpect, JsResult, JsString, JsValue, js_str, js_string, object::JsObject};
use crate::{JsNativeError, Module};

use super::{BindingName, ResolvedBinding};

/// Module namespace exotic object.
///
/// Exposes the bindings exported by a [`Module`] to be accessed from ECMAScript code.
#[derive(Debug, Trace, Finalize)]
pub struct ModuleNamespace {
    module: Module,
    #[unsafe_ignore_trace]
    exports: IndexSet<JsString, BuildHasherDefault<FxHasher>>,
    /// Cached binding resolutions for each export name.
    /// Populated once during namespace creation; bindings are immutable after linking.
    ///
    /// SAFETY: Every `Module` inside a `ResolvedBinding` is a transitive dependency
    /// of the parent `module` field (which IS traced). Those modules are reachable
    /// through `SourceTextModule::loaded_modules` / `SyntheticModule`, so tracing
    /// them again here would be redundant. Skipping the trace avoids walking the
    /// entire hashmap on every GC cycle. This is a performance optimization:
    /// our GC already ignores pointers that were already traced, but this avoids
    /// a lookup to check if the pointer is alive. The logic is correct either way.
    #[unsafe_ignore_trace]
    resolved_bindings: FxHashMap<JsString, ResolvedBinding>,
    /// Whether this namespace object is a deferred module namespace exotic object (`[[Deferred]]`).
    deferred: bool,
}

pub(crate) static MODULE_NAMESPACE_EXOTIC_INTERNAL_METHODS: InternalObjectMethods =
    InternalObjectMethods {
        __get_prototype_of__: module_namespace_exotic_get_prototype_of,
        __set_prototype_of__: module_namespace_exotic_set_prototype_of,
        __is_extensible__: module_namespace_exotic_is_extensible,
        __prevent_extensions__: module_namespace_exotic_prevent_extensions,
        property_reads: crate::object::internal_methods::READS_NONE,
        __get_own_property__: module_namespace_exotic_get_own_property,
        __define_own_property__: module_namespace_exotic_define_own_property,
        __has_property__: module_namespace_exotic_has_property,
        __try_get__: module_namespace_exotic_try_get,
        __get__: module_namespace_exotic_get,
        __set__: module_namespace_exotic_set,
        __delete__: module_namespace_exotic_delete,
        __own_property_keys__: module_namespace_exotic_own_property_keys,
        tag: crate::object::internal_methods::VTABLE_TAG_MODULE_NAMESPACE,
        ..ORDINARY_INTERNAL_METHODS
    };

impl JsData for ModuleNamespace {
    fn internal_methods(&self) -> &'static InternalObjectMethods {
        &MODULE_NAMESPACE_EXOTIC_INTERNAL_METHODS
    }
}

impl ModuleNamespace {
    /// Abstract operation [`ModuleNamespaceCreate ( module, exports, phase )`][spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-modulenamespacecreate
    pub(crate) fn create(
        module: Module,
        names: Vec<JsString>,
        deferred: bool,
        context: &mut Context,
    ) -> JsObject {
        // 1. Assert: module.[[Namespace]] (or [[DeferredNamespace]]) is empty.
        // ignored since this is ensured by `Module::namespace` / `Module::deferred_namespace`.

        // 6. Let sortedExports be a List whose elements are the elements of exports ordered as if an Array of the same values had been sorted using %Array.prototype.sort% using undefined as comparefn.
        let mut exports = names.into_iter().collect::<IndexSet<_, _>>();
        exports.sort();

        // Pre-resolve all export bindings and cache them.
        // After linking, ResolveExport results are stable (per spec),
        // so we can safely cache them to avoid repeated graph traversals.
        let mut resolved_bindings = FxHashMap::default();
        for name in &exports {
            if let Ok(binding) = module.resolve_export(
                name,
                &mut rustc_hash::FxHashSet::default(),
                &context.interner(),
            ) {
                resolved_bindings.insert(name.clone(), binding);
            }
        }

        // 2. Let internalSlotsList be the internal slots listed in Table 32.
        // 3. Let M be MakeBasicObject(internalSlotsList).
        // 4. Set M's essential internal methods to the definitions specified in 10.4.6.
        // 5. Set M.[[Module]] to module.
        // 7. Set M.[[Exports]] to sortedExports.
        // 8. Create own properties of M corresponding to the definitions in 28.3.
        let tag = if deferred {
            js_string!("Deferred Module")
        } else {
            js_string!("Module")
        };

        // 9. Set module.[[Namespace]] / [[DeferredNamespace]] to M.
        // Ignored because this is done by `Module::namespace` / `Module::deferred_namespace`.

        // 10. Return M.
        context.intrinsics().templates().namespace().create(
            Self {
                module,
                exports,
                resolved_bindings,
                deferred,
            },
            [tag.into()],
        )
    }

    /// Gets the export names of the Module Namespace object.
    pub(crate) const fn exports(&self) -> &IndexSet<JsString, BuildHasherDefault<FxHasher>> {
        &self.exports
    }

    /// Gets the module associated with this namespace.
    pub(crate) const fn module(&self) -> &Module {
        &self.module
    }

    /// Returns whether this namespace object is deferred (`[[Deferred]]`).
    pub(crate) const fn is_deferred(&self) -> bool {
        self.deferred
    }

    /// Gets a cached resolved binding for the given export name.
    pub(crate) fn get_resolved_binding(&self, name: &JsString) -> Option<&ResolvedBinding> {
        self.resolved_bindings.get(name)
    }
}

/// Abstract operation `IsSymbolLikeNamespaceKey ( P, ns )`.
fn is_symbol_like_namespace_key(key: &PropertyKey, deferred: bool) -> bool {
    match key {
        PropertyKey::Symbol(_) => true,
        PropertyKey::String(s) => deferred && s == &js_str!("then"),
        PropertyKey::Index(_) => false,
    }
}

/// Abstract operation `GetModuleExportsList ( O )`.
///
/// Triggers synchronous evaluation when `O.[[Deferred]]` is `true`.
fn ensure_deferred_namespace_evaluated(obj: &JsObject, context: &mut Context) -> JsResult<()> {
    let deferred_module = {
        let ns = obj
            .downcast_ref::<ModuleNamespace>()
            .js_expect("internal method can only be called on module namespace objects")?;
        ns.is_deferred().then(|| ns.module().clone())
    };
    if let Some(module) = deferred_module {
        module.evaluate_sync(context)?;
    }
    Ok(())
}

/// [`[[GetPrototypeOf]] ( )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-getprototypeof
#[allow(clippy::unnecessary_wraps)]
fn module_namespace_exotic_get_prototype_of(
    _: &JsObject,
    _: &mut Context,
) -> JsResult<JsPrototype> {
    // 1. Return null.
    Ok(None)
}

/// [`[[SetPrototypeOf]] ( V )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-setprototypeof-v
#[allow(clippy::unnecessary_wraps)]
fn module_namespace_exotic_set_prototype_of(
    obj: &JsObject,
    val: JsPrototype,
    context: &mut Context,
) -> JsResult<bool> {
    // 1. Return ! SetImmutablePrototype(O, V).
    Ok(
        immutable_prototype_exotic_set_prototype_of(obj, val, context)
            .js_expect("this must not fail per the spec")?,
    )
}

/// [`[[IsExtensible]] ( )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-isextensible
#[allow(clippy::unnecessary_wraps)]
fn module_namespace_exotic_is_extensible(_: &JsObject, _: &mut Context) -> JsResult<bool> {
    // 1. Return false.
    Ok(false)
}

/// [`[[PreventExtensions]] ( )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-preventextensions
#[allow(clippy::unnecessary_wraps)]
fn module_namespace_exotic_prevent_extensions(_: &JsObject, _: &mut Context) -> JsResult<bool> {
    Ok(true)
}

/// [`[[GetOwnProperty]] ( P )`][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-getownproperty-p
fn module_namespace_exotic_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<PropertyDescriptor>> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, return OrdinaryGetOwnProperty(O, P).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_get_own_property(obj, key, context);
    }

    let key = match key {
        PropertyKey::Symbol(_) => unreachable!("handled above"),
        PropertyKey::Index(idx) => js_string!(format!("{}", idx.get())),
        PropertyKey::String(s) => s.clone(),
    };

    // 2. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    {
        let obj = obj
            .downcast_ref::<ModuleNamespace>()
            .js_expect("internal method can only be called on module namespace objects")?;
        let exports = obj.exports();

        // 3. If exports does not contain P, return undefined.
        if !exports.contains(&key) {
            return Ok(None);
        }
    }

    // 4. Let value be ? O.[[Get]](P, O).
    let value = obj.get(key, context)?;

    // 5. Return PropertyDescriptor { [[Value]]: value, [[Writable]]: true, [[Enumerable]]: true, [[Configurable]]: false }.
    Ok(Some(
        PropertyDescriptor::builder()
            .value(value)
            .writable(true)
            .enumerable(true)
            .configurable(false)
            .build(),
    ))
}

/// [`[[DefineOwnProperty]] ( P, Desc )`][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-defineownproperty-p-desc
fn module_namespace_exotic_define_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    desc: PropertyDescriptor,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, return ! OrdinaryDefineOwnProperty(O, P, Desc).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_define_own_property(obj, key, desc, context);
    }

    // 2. Let current be ? O.[[GetOwnProperty]](P).
    let Some(current) = obj.__get_own_property__(key, context)? else {
        // 3. If current is undefined, return false.
        return Ok(false);
    };

    // 4. If Desc has a [[Configurable]] field and Desc.[[Configurable]] is true, return false.
    // 5. If Desc has an [[Enumerable]] field and Desc.[[Enumerable]] is false, return false.
    // 6. If IsAccessorDescriptor(Desc) is true, return false.
    // 7. If Desc has a [[Writable]] field and Desc.[[Writable]] is false, return false.
    if desc.configurable() == Some(true)
        || desc.enumerable() == Some(false)
        || desc.is_accessor_descriptor()
        || desc.writable() == Some(false)
    {
        return Ok(false);
    }

    // 8. If Desc has a [[Value]] field, return SameValue(Desc.[[Value]], current.[[Value]]).
    // 9. Return true.
    Ok(desc.value().is_none_or(|v| v == current.expect_value()))
}

/// [`[[HasProperty]] ( P )`][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-hasproperty-p
fn module_namespace_exotic_has_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, return ! OrdinaryHasProperty(O, P).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_has_property(obj, key, context);
    }

    let key = match key {
        PropertyKey::Symbol(_) => unreachable!("handled above"),
        PropertyKey::Index(idx) => js_string!(format!("{}", idx.get())),
        PropertyKey::String(s) => s.clone(),
    };

    // 2. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    let obj = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?;

    let exports = obj.exports();

    // 3. If exports contains P, return true.
    // 4. Return false.
    Ok(exports.contains(&key))
}

/// Internal optimization method for `Module Namespace` exotic objects.
///
/// This method combines the internal methods `[[HasProperty]]` and `[[Get]]`.
///
/// More information:
///  - [ECMAScript reference HasProperty][spec0]
///  - [ECMAScript reference Get][spec1]
///
/// [spec0]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-hasproperty-p
/// [spec1]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-get-p-receiver
fn module_namespace_exotic_try_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<JsValue>> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, then
    //     a. Return ! OrdinaryGet(O, P, Receiver).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_try_get(obj, key, receiver, context);
    }

    let key = match key {
        PropertyKey::Symbol(_) => unreachable!("handled above"),
        PropertyKey::Index(idx) => js_string!(format!("{}", idx.get())),
        PropertyKey::String(s) => s.clone(),
    };

    // 2. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    let (export_name, binding) = {
        let ns = obj
            .downcast_ref::<ModuleNamespace>()
            .js_expect("internal method can only be called on module namespace objects")?;

        // 3. If exports does not contain P, return undefined.
        let Some(export_name) = ns.exports().get(&key).cloned() else {
            return Ok(None);
        };

        // 4. Let m be O.[[Module]].
        // 5. Let binding be m.ResolveExport(P).
        // 6. Assert: binding is a ResolvedBinding Record.
        let binding = if let Some(b) = ns.get_resolved_binding(&export_name) {
            b.clone()
        } else {
            ns.module()
                .resolve_export(
                    &export_name,
                    &mut rustc_hash::FxHashSet::default(),
                    &context.interner(),
                )
                .expect("6. Assert: binding is a ResolvedBinding Record.")
        };

        (export_name, binding)
    };

    // 7. Let targetModule be binding.[[Module]].
    // 8. Assert: targetModule is not undefined.
    let target_module = binding.module();

    match binding.binding_name() {
        BindingName::Name(name) => {
            // 10. Let targetEnv be targetModule.[[Environment]].
            let Some(env) = target_module.environment() else {
                // 11. If targetEnv is empty, throw a ReferenceError exception.
                let import = export_name.to_std_string_escaped();
                return Err(JsNativeError::reference()
                    .with_message(format!(
                        "cannot get import `{import}` from an uninitialized module"
                    ))
                    .into());
            };

            let locator = env
                .kind()
                .as_module()
                .js_expect("must be module environment")?
                .compile()
                .get_binding(name)
                .js_expect("checked before that the name was reachable")?;

            // 12. Return ? targetEnv.GetBindingValue(binding.[[BindingName]], true).
            env.get(locator.binding_index()).map(Some).ok_or_else(|| {
                let import = export_name.to_std_string_escaped();

                JsNativeError::reference()
                    .with_message(format!("cannot get uninitialized import `{import}`"))
                    .into()
            })
        }
        // 9. If binding.[[BindingName]] is namespace, return GetModuleNamespace(targetModule).
        BindingName::Namespace => Ok(Some(target_module.namespace(context).into())),
        // 9b. If binding.[[BindingName]] is deferred-namespace, return GetModuleNamespace(targetModule, defer).
        BindingName::DeferredNamespace => {
            Ok(Some(target_module.deferred_namespace(context).into()))
        }
        // 9c. If binding.[[BindingName]] is source, return targetModule.[[ModuleSource]] or throw ReferenceError.
        BindingName::Source => {
            let source = target_module.module_source().ok_or_else(|| {
                let import = export_name.to_std_string_escaped();
                JsNativeError::reference()
                    .with_message(format!("cannot get source-phase export `{import}`"))
            })?;
            Ok(Some(source.into()))
        }
    }
}

/// [`[[Get]] ( P, Receiver )`][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-get-p-receiver
fn module_namespace_exotic_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<JsValue> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, then
    //     a. Return ! OrdinaryGet(O, P, Receiver).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_get(obj, key, receiver, context);
    }

    let key = match key {
        PropertyKey::Symbol(_) => unreachable!("handled above"),
        PropertyKey::Index(idx) => js_string!(format!("{}", idx.get())),
        PropertyKey::String(s) => s.clone(),
    };

    // 2. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    let (export_name, binding) = {
        let ns = obj
            .downcast_ref::<ModuleNamespace>()
            .js_expect("internal method can only be called on module namespace objects")?;

        // 3. If exports does not contain P, return undefined.
        let Some(export_name) = ns.exports().get(&key).cloned() else {
            return Ok(JsValue::undefined());
        };

        // 4. Let m be O.[[Module]].
        // 5. Let binding be m.ResolveExport(P).
        // 6. Assert: binding is a ResolvedBinding Record.
        let binding = if let Some(b) = ns.get_resolved_binding(&export_name) {
            b.clone()
        } else {
            ns.module()
                .resolve_export(
                    &export_name,
                    &mut rustc_hash::FxHashSet::default(),
                    &context.interner(),
                )
                .expect("6. Assert: binding is a ResolvedBinding Record.")
        };

        (export_name, binding)
    };

    // 7. Let targetModule be binding.[[Module]].
    // 8. Assert: targetModule is not undefined.
    let target_module = binding.module();

    match binding.binding_name() {
        BindingName::Name(name) => {
            // 10. Let targetEnv be targetModule.[[Environment]].
            let Some(env) = target_module.environment() else {
                // 11. If targetEnv is empty, throw a ReferenceError exception.
                let import = export_name.to_std_string_escaped();
                return Err(JsNativeError::reference()
                    .with_message(format!(
                        "cannot get import `{import}` from an uninitialized module"
                    ))
                    .into());
            };

            let locator = env
                .kind()
                .as_module()
                .js_expect("must be module environment")?
                .compile()
                .get_binding(name)
                .js_expect("checked before that the name was reachable")?;

            // 12. Return ? targetEnv.GetBindingValue(binding.[[BindingName]], true).
            env.get(locator.binding_index()).ok_or_else(|| {
                let import = export_name.to_std_string_escaped();

                JsNativeError::reference()
                    .with_message(format!("cannot get uninitialized import `{import}`"))
                    .into()
            })
        }
        // 9. If binding.[[BindingName]] is namespace, return GetModuleNamespace(targetModule).
        BindingName::Namespace => Ok(target_module.namespace(context).into()),
        // 9b. If binding.[[BindingName]] is deferred-namespace, return GetModuleNamespace(targetModule, defer).
        BindingName::DeferredNamespace => Ok(target_module.deferred_namespace(context).into()),
        // 9c. If binding.[[BindingName]] is source, return targetModule.[[ModuleSource]] or throw ReferenceError.
        BindingName::Source => {
            let source = target_module.module_source().ok_or_else(|| {
                let import = export_name.to_std_string_escaped();
                JsNativeError::reference()
                    .with_message(format!("cannot get source-phase export `{import}`"))
            })?;
            Ok(source.into())
        }
    }
}

/// [`[[Set]] ( P, V, Receiver )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-set-p-v-receiver
#[allow(clippy::needless_pass_by_value, clippy::unnecessary_wraps)]
fn module_namespace_exotic_set(
    _obj: &JsObject,
    _key: PropertyKey,
    _value: JsValue,
    _receiver: JsValue,
    _context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. Return false.
    Ok(false)
}

/// [`[[Delete]] ( P )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-delete-p
fn module_namespace_exotic_delete(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // 1. If IsSymbolLikeNamespaceKey(P, O) is true, return ! OrdinaryDelete(O, P).
    let deferred = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?
        .is_deferred();
    if is_symbol_like_namespace_key(key, deferred) {
        return ordinary_delete(obj, key, context);
    }

    let key = match key {
        PropertyKey::Symbol(_) => unreachable!("handled above"),
        PropertyKey::Index(idx) => js_string!(format!("{}", idx.get())),
        PropertyKey::String(s) => s.clone(),
    };

    // 2. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    let obj = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?;

    let exports = obj.exports();

    // 3. If exports contains P, return false.
    // 4. Return true.
    Ok(!exports.contains(&key))
}

/// [`[[OwnPropertyKeys]] ( )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-module-namespace-exotic-objects-ownpropertykeys
fn module_namespace_exotic_own_property_keys(
    obj: &JsObject,
    context: &mut Context,
) -> JsResult<Vec<PropertyKey>> {
    // 1. Let exports be ? GetModuleExportsList(O).
    ensure_deferred_namespace_evaluated(obj, context)?;

    // 2. Let symbolKeys be OrdinaryOwnPropertyKeys(O).
    let symbol_keys = ordinary_own_property_keys(obj, context)?;

    let obj = obj
        .downcast_ref::<ModuleNamespace>()
        .js_expect("internal method can only be called on module namespace objects")?;

    let exports = obj.exports();

    // 3. Return the list-concatenation of exports and symbolKeys.
    Ok(exports
        .iter()
        .map(|k| PropertyKey::String(k.clone()))
        .chain(symbol_keys)
        .collect())
}

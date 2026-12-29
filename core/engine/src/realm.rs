//! Boa's implementation of ECMAScript's `Realm Records`
//!
//! Conceptually, a realm consists of a set of intrinsic objects, an ECMAScript global environment,
//! all of the ECMAScript code that is loaded within the scope of that global environment,
//! and other associated state and resources.
//!
//! A realm is represented in this implementation as a Realm struct with the fields specified from the spec.

use std::any::TypeId;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_REALM_ID: AtomicU64 = AtomicU64::new(1);

fn next_realm_id() -> u64 {
    NEXT_REALM_ID.fetch_add(1, Ordering::Relaxed)
}

use crate::{
    Context, HostDefined, JsNativeError, JsObject, JsResult, JsString,
    class::Class,
    context::{
        HostHooks,
        intrinsics::{Intrinsics, StandardConstructor},
    },
    environments::DeclarativeEnvironment,
    module::Module,
    object::shape::RootShape,
};
use boa_ast::scope::Scope;
use boa_engine::JsValue;
use boa_engine::property::{Attribute, PropertyDescriptor, PropertyKey};
use boa_gc::{Finalize, Gc, GcRef, GcRefCell, GcRefMut, Trace};
use rustc_hash::FxHashMap;

thread_local! {
    /// Monotonic generation bumped whenever any `GlobalEnvironment::bindings`
    /// vector grows (and may reallocate), allowing JIT fast paths to read
    /// pinned global declarative binding slots directly without a helper call.
    static GLOBAL_ENV_RESIZE_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

#[inline]
fn bump_global_env_resize_gen() {
    GLOBAL_ENV_RESIZE_GEN.with(|gen_cell| {
        let next = gen_cell.get().wrapping_add(1);
        gen_cell.set(if next == 0 { 1 } else { next });
    });
}

/// Representation of a Realm.
///
/// In the specification these are called Realm Records.
#[derive(Clone, Trace, Finalize)]
// SAFETY: `Realm` has an empty finalizer and its `Gc<Inner>` field manages its own drop.
#[boa_gc(unsafe_no_drop)]
pub struct Realm {
    inner: Gc<Inner>,
}

impl Eq for Realm {}

impl PartialEq for Realm {
    fn eq(&self, other: &Self) -> bool {
        Gc::ptr_eq(&self.inner, &other.inner)
    }
}

impl std::fmt::Debug for Realm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Realm")
            .field("intrinsics", &self.inner.intrinsics)
            .field("environment", &self.inner.environment)
            .field("global_object", &self.inner.global_object)
            .field("global_this", &self.inner.global_this)
            .finish()
    }
}

#[cfg(feature = "jit")]
#[derive(Default)]
pub(crate) enum RealmJitState {
    /// No JIT backend has been materialized for this realm yet.
    #[default]
    Uninitialized,
    /// This realm owns a live JIT backend.
    Active(Box<crate::jit::JitBackend>),
    /// This realm's JIT backend is temporarily checked out on the Rust stack by
    /// an active scheduler frame.
    CheckedOut,
    /// This realm's JIT backend was retired after a resource overrun, module
    /// failure, or compromised metadata and stays on the interpreter path
    /// unless explicitly re-enabled.
    Retired,
}

#[cfg(feature = "jit")]
impl Finalize for RealmJitState {}

#[cfg(feature = "jit")]
// SAFETY: Traces the owned `JitBackend` when `Active`; all other variants hold
// no GC-managed references.
unsafe impl Trace for RealmJitState {
    boa_gc::custom_trace!(this, mark, {
        if let Self::Active(backend) = this {
            mark(backend);
        }
    });
}

#[derive(Trace, Finalize)]
struct Inner {
    /// Monotonically increasing unique identifier for this realm (always >= 1).
    #[unsafe_ignore_trace]
    id: u64,

    /// Whether this realm was created by `new ShadowRealm()`.
    #[unsafe_ignore_trace]
    is_shadow_realm: bool,

    intrinsics: Intrinsics,

    /// The global declarative environment of this realm.
    environment: Gc<DeclarativeEnvironment>,

    /// The global scope of this realm.
    /// This is directly related to the global declarative environment.
    // Safety: Nothing in `Scope` needs tracing.
    #[unsafe_ignore_trace]
    scope: Scope,

    global_object: JsObject,
    global_this: JsObject,
    template_map: GcRefCell<FxHashMap<u64, JsObject>>,
    loaded_modules: GcRefCell<FxHashMap<JsString, Module>>,
    host_classes: GcRefCell<FxHashMap<TypeId, StandardConstructor>>,

    host_defined: GcRefCell<HostDefined>,

    /// Monotonic `ENV_LAYOUT_GEN` captured when this realm was created.
    /// While the thread's `env_layout_gen()` still equals this value, no
    /// environment in this realm has been poisoned, pushed under `with`,
    /// resized, or had a binding deleted.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    clean_env_gen: u64,

    /// Whether at least one script has already undergone global declaration instantiation in this realm.
    #[unsafe_ignore_trace]
    has_evaluated_script: std::cell::Cell<bool>,

    /// Whether a subsequent script introduced global lexical bindings after an earlier script.
    #[unsafe_ignore_trace]
    has_late_global_lex: std::cell::Cell<bool>,

    /// Global object names embedded in native code, including properties that
    /// may have been deleted since compilation. Only names need to survive.
    #[cfg(feature = "jit")]
    #[unsafe_ignore_trace] // JsString has no GC-managed fields.
    jit_global_names: std::cell::RefCell<rustc_hash::FxHashSet<JsString>>,

    /// Per-realm JIT backend state, traced by the GC so executable code pages
    /// and JIT-owned GC handles are reclaimed whenever this realm is collected.
    #[cfg(feature = "jit")]
    jit_backend: GcRefCell<RealmJitState>,
}

impl Realm {
    /// Create a new [`Realm`].
    #[inline]
    pub fn create(hooks: &dyn HostHooks, root_shape: &RootShape) -> JsResult<Self> {
        let id = next_realm_id();
        let intrinsics = Intrinsics::uninit(root_shape, id).ok_or_else(|| {
            JsNativeError::typ().with_message("failed to create the realm intrinsics")
        })?;

        let global_object = hooks.create_global_object(&intrinsics);
        let global_this = hooks
            .create_global_this(&intrinsics)
            .unwrap_or_else(|| global_object.clone());
        let environment = Gc::new(DeclarativeEnvironment::global());
        let scope = Scope::new_global();

        let realm = Self {
            inner: Gc::new(Inner {
                id,
                is_shadow_realm: false,
                intrinsics,
                environment,
                scope,
                global_object,
                global_this,
                template_map: GcRefCell::default(),
                loaded_modules: GcRefCell::default(),
                host_classes: GcRefCell::default(),
                host_defined: GcRefCell::default(),
                #[cfg(all(
                    feature = "jit",
                    target_pointer_width = "64",
                    not(feature = "jsvalue-enum")
                ))]
                clean_env_gen: crate::environments::env_layout_gen(),
                has_evaluated_script: std::cell::Cell::new(false),
                has_late_global_lex: std::cell::Cell::new(false),
                #[cfg(feature = "jit")]
                jit_backend: GcRefCell::default(),
                #[cfg(feature = "jit")]
                jit_global_names: std::cell::RefCell::default(),
            }),
        };

        realm.initialize();

        Ok(realm)
    }

    /// Create a new [`Realm`] for a `ShadowRealm` with an ordinary global object.
    pub(crate) fn create_shadow_realm(root_shape: &RootShape) -> JsResult<Self> {
        let id = next_realm_id();
        let intrinsics = Intrinsics::uninit(root_shape, id).ok_or_else(|| {
            JsNativeError::typ().with_message("failed to create the shadow realm intrinsics")
        })?;

        // SetRealmGlobalObject(realmRec, undefined, undefined):
        // globalObj is OrdinaryObjectCreate(intrinsics.[[%Object.prototype%]])
        // and thisValue is globalObj.
        let global_object = JsObject::with_object_proto(&intrinsics);
        let global_this = global_object.clone();
        let environment = Gc::new(DeclarativeEnvironment::global());
        let scope = Scope::new_global();

        let realm = Self {
            inner: Gc::new(Inner {
                id,
                is_shadow_realm: true,
                intrinsics,
                environment,
                scope,
                global_object,
                global_this,
                template_map: GcRefCell::default(),
                loaded_modules: GcRefCell::default(),
                host_classes: GcRefCell::default(),
                host_defined: GcRefCell::default(),
                #[cfg(all(
                    feature = "jit",
                    target_pointer_width = "64",
                    not(feature = "jsvalue-enum")
                ))]
                clean_env_gen: crate::environments::env_layout_gen(),
                has_evaluated_script: std::cell::Cell::new(false),
                has_late_global_lex: std::cell::Cell::new(false),
                #[cfg(feature = "jit")]
                jit_backend: GcRefCell::default(),
                #[cfg(feature = "jit")]
                jit_global_names: std::cell::RefCell::default(),
            }),
        };

        realm.initialize();

        Ok(realm)
    }

    /// Returns the unique non-zero identifier of this [`Realm`].
    #[inline]
    #[must_use]
    pub(crate) fn id(&self) -> u64 {
        self.inner.id
    }

    /// Returns whether this [`Realm`] was created for a `ShadowRealm`.
    #[inline]
    #[must_use]
    pub(crate) fn is_shadow_realm(&self) -> bool {
        self.inner.is_shadow_realm
    }

    /// Gets the intrinsics of this `Realm`.
    #[inline]
    #[must_use]
    pub fn intrinsics(&self) -> &Intrinsics {
        &self.inner.intrinsics
    }

    /// Offset of the `Gc<Inner>` pointer word inside [`Realm`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const JIT_INNER_OFFSET: usize = std::mem::offset_of!(Self, inner);

    /// Returns the `ENV_LAYOUT_GEN` value captured when this realm was created.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    #[must_use]
    pub(crate) fn clean_env_gen(&self) -> u64 {
        self.inner.clean_env_gen
    }

    /// Returns a stable pointer identity for this realm allocation.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    #[must_use]
    pub(crate) fn jit_identity(&self) -> usize {
        Gc::as_raw(&self.inner).as_ptr() as usize
    }

    /// Returns an immutable reference to the [`ECMAScript specification`][spec] defined
    /// [`\[\[\HostDefined]\]`][`HostDefined`] field of the [`Realm`].
    ///
    /// [spec]: https://tc39.es/ecma262/#table-realm-record-fields
    ///
    /// # Panics
    ///
    /// Panics if [`HostDefined`] field is mutably borrowed.
    #[inline]
    #[must_use]
    pub fn host_defined(&self) -> GcRef<'_, HostDefined> {
        self.inner.host_defined.borrow()
    }

    /// Returns a mutable reference to [`ECMAScript specification`][spec] defined
    /// [`\[\[\HostDefined]\]`][`HostDefined`] field of the [`Realm`].
    ///
    /// [spec]: https://tc39.es/ecma262/#table-realm-record-fields
    ///
    /// # Panics
    ///
    /// Panics if [`HostDefined`] field is borrowed.
    #[inline]
    #[must_use]
    pub fn host_defined_mut(&self) -> GcRefMut<'_, HostDefined> {
        self.inner.host_defined.borrow_mut()
    }

    /// Checks if this `Realm` has the class `C` registered into its class map.
    #[must_use]
    pub fn has_class<C: Class>(&self) -> bool {
        self.inner
            .host_classes
            .borrow()
            .contains_key(&TypeId::of::<C>())
    }

    /// Gets the constructor and prototype of the class `C` if it is registered in the class map.
    #[must_use]
    pub fn get_class<C: Class>(&self) -> Option<StandardConstructor> {
        self.inner
            .host_classes
            .borrow()
            .get(&TypeId::of::<C>())
            .cloned()
    }

    #[inline]
    pub(crate) fn environment(&self) -> &Gc<DeclarativeEnvironment> {
        &self.inner.environment
    }

    /// Marks that a script has been evaluated in this realm and returns whether a script had
    /// already been evaluated previously.
    #[inline]
    pub(crate) fn mark_script_evaluated(&self) -> bool {
        self.inner.has_evaluated_script.replace(true)
    }

    /// Marks that a subsequent script introduced global lexical bindings in this realm.
    #[inline]
    pub(crate) fn set_has_late_global_lex(&self) {
        self.inner.has_late_global_lex.set(true);
    }

    /// Returns whether a subsequent script introduced global lexical bindings in this realm.
    #[inline]
    #[must_use]
    pub(crate) fn has_late_global_lex(&self) -> bool {
        self.inner.has_late_global_lex.get()
    }

    /// Returns whether `name` is shadowed by a global lexical binding introduced by a later script.
    #[inline]
    #[must_use]
    pub(crate) fn is_global_lex_shadowed(&self, name: &JsString) -> bool {
        self.inner.has_late_global_lex.get() && self.inner.scope.get_binding(name).is_some()
    }

    /// Register the global object names a native plan may resolve. Reject
    /// locators already redirected to later lexical declarations. Future
    /// conflicts invalidate the environment guard emitted by the JIT.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn watch_jit_globals(&self, code: &crate::vm::CodeBlock) -> Option<()> {
        let mut names = self.inner.jit_global_names.borrow_mut();
        for binding in code.bindings.iter().filter(|binding| binding.is_global()) {
            if self.is_global_lex_shadowed(binding.name()) {
                return None;
            }
            names.insert(binding.name().clone());
        }
        Some(())
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_depends_on_global(&self, name: &JsString) -> bool {
        self.inner.jit_global_names.borrow().contains(name)
    }

    /// Returns the scope of this realm.
    #[must_use]
    pub fn scope(&self) -> &Scope {
        &self.inner.scope
    }

    pub(crate) fn global_object(&self) -> &JsObject {
        &self.inner.global_object
    }

    pub(crate) fn global_this(&self) -> &JsObject {
        &self.inner.global_this
    }

    pub(crate) fn loaded_modules(&self) -> &GcRefCell<FxHashMap<JsString, Module>> {
        &self.inner.loaded_modules
    }

    /// Resizes the number of bindings on the global environment.
    pub(crate) fn resize_global_env(&self) {
        let binding_number = self.scope().num_bindings();
        let env = self
            .environment()
            .kind()
            .as_global()
            .expect("Realm should only store global environments");
        let mut bindings = env.bindings().borrow_mut();

        if bindings.len() < binding_number as usize {
            bindings.resize(binding_number as usize, None);
            bump_global_env_resize_gen();
        }
    }

    #[cfg(all(feature = "jit", not(feature = "jsvalue-enum")))]
    #[inline]
    pub(crate) fn global_env_resize_gen() -> u64 {
        GLOBAL_ENV_RESIZE_GEN.with(std::cell::Cell::get)
    }

    #[cfg(all(feature = "jit", not(feature = "jsvalue-enum")))]
    #[inline]
    pub(crate) fn global_env_resize_gen_ptr() -> *const u64 {
        GLOBAL_ENV_RESIZE_GEN
            .with(std::cell::Cell::as_ptr)
            .cast_const()
    }

    pub(crate) fn push_template(&self, site: u64, template: JsObject) {
        self.inner.template_map.borrow_mut().insert(site, template);
    }

    pub(crate) fn lookup_template(&self, site: u64) -> Option<JsObject> {
        self.inner.template_map.borrow().get(&site).cloned()
    }

    /// Register a property on the global object of this realm.
    ///
    /// It will return an error if the property is already defined.
    pub fn register_property<K, V>(
        &self,
        key: K,
        value: V,
        attribute: Attribute,
        context: &mut Context,
    ) -> JsResult<()>
    where
        K: Into<PropertyKey>,
        V: Into<JsValue>,
    {
        self.global_object().define_property_or_throw(
            key,
            PropertyDescriptor::builder()
                .value(value)
                .writable(attribute.writable())
                .enumerable(attribute.enumerable())
                .configurable(attribute.configurable()),
            context,
        )?;
        Ok(())
    }

    /// Register a class `C` in this realm.
    pub fn register_class<C: Class>(&self, spec: StandardConstructor) {
        self.inner
            .host_classes
            .borrow_mut()
            .insert(TypeId::of::<C>(), spec);
    }

    /// Unregister a class `C` in this realm.
    #[must_use]
    pub fn unregister_class<C: Class>(&self) -> Option<StandardConstructor> {
        self.inner
            .host_classes
            .borrow_mut()
            .remove(&TypeId::of::<C>())
    }

    pub(crate) fn addr(&self) -> *const () {
        let ptr: *const _ = &raw const *self.inner;
        ptr.cast()
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_state(&self) -> &GcRefCell<RealmJitState> {
        &self.inner.jit_backend
    }

    #[cfg(feature = "jit")]
    pub(crate) fn is_jit_retired(&self) -> bool {
        matches!(*self.inner.jit_backend.borrow(), RealmJitState::Retired)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn clear_jit_backend(&self) {
        let mut state = self.inner.jit_backend.borrow_mut();
        match &*state {
            RealmJitState::CheckedOut => {
                // Leave `CheckedOut` intact while a checked-out backend is live
                // on the stack so no second backend can be created for this
                // realm. The outer check-in will drop it cleanly.
                self.inner.jit_global_names.borrow_mut().clear();
            }
            RealmJitState::Active(_) => {
                let old = std::mem::replace(&mut *state, RealmJitState::Uninitialized);
                self.inner.jit_global_names.borrow_mut().clear();
                drop(state);
                drop(old);
            }
            RealmJitState::Uninitialized | RealmJitState::Retired => {
                *state = RealmJitState::Uninitialized;
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn reset_jit_retired(&self) {
        let mut state = self.inner.jit_backend.borrow_mut();
        if matches!(*state, RealmJitState::Retired) {
            *state = RealmJitState::Uninitialized;
        }
    }
}

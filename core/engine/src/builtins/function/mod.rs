//! Boa's implementation of ECMAScript's global `Function` object and Native Functions.
//!
//! Objects wrap `Function`s and expose them via call/construct slots.
//!
//! The `Function` object is used for matching text with a pattern.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma262/#sec-function-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function

use crate::{
    Context, JsArgs, JsExpect, JsResult, JsStr, JsString, JsValue, SpannedSourceText,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject, OrdinaryObject,
    },
    bytecompiler::FunctionCompiler,
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    environments::{EnvironmentStack, FunctionSlots, PrivateEnvironment, ThisBindingStatus},
    error::JsNativeError,
    js_error, js_string,
    native_function::NativeFunctionObject,
    object::{
        JsData, JsFunction, JsObject, Ref,
        internal_methods::{
            CallValue, InternalMethodCallContext, InternalObjectMethods, ORDINARY_INTERNAL_METHODS,
            get_prototype_from_constructor,
        },
    },
    property::{Attribute, PropertyDescriptor, PropertyKey},
    realm::Realm,
    string::StaticJsStrings,
    symbol::JsSymbol,
    value::IntegerOrInfinity,
    vm::{
        ActiveRunnable, CallFrame, CallFrameFlags, CodeBlock, DefinitionCache, compiled_function,
    },
};
use boa_ast::{
    LinearPosition, LinearSpan, Position, Span, Spanned, StatementList,
    function::{FormalParameterList, FunctionBody},
    operations::{
        ContainsSymbol, all_private_identifiers_valid, bound_names, contains,
        lexically_declared_names,
    },
    scope::BindingLocatorScope,
};
use boa_gc::{self, Finalize, Gc, Trace, Tracer, custom_trace};
use boa_interner::Sym;
use boa_macros::js_str;
use boa_parser::{Parser, Source};
use thin_vec::ThinVec;

use super::Proxy;

pub(crate) mod arguments;
mod bound;

pub use bound::BoundFunction;

#[cfg(test)]
mod tests;

/// Represents the `[[ThisMode]]` internal slot of function objects.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects
#[derive(Debug, Trace, Finalize, PartialEq, Eq, Clone)]
pub enum ThisMode {
    /// The `this` value refers to the `this` value of a lexically enclosing function.
    Lexical,

    /// The `this` value is used exactly as provided by an invocation of the function.
    Strict,

    /// The `this` value of `undefined` or `null` is interpreted as a reference to the global object,
    /// and any other `this` value is first passed to `ToObject`.
    Global,
}

impl ThisMode {
    /// Returns `true` if the this mode is `Lexical`.
    #[must_use]
    pub const fn is_lexical(&self) -> bool {
        matches!(self, Self::Lexical)
    }

    /// Returns `true` if the this mode is `Strict`.
    #[must_use]
    pub const fn is_strict(&self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Returns `true` if the this mode is `Global`.
    #[must_use]
    pub const fn is_global(&self) -> bool {
        matches!(self, Self::Global)
    }
}

/// Represents the `[[ConstructorKind]]` internal slot of function objects.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructorKind {
    /// The class constructor is not derived.
    Base,

    /// The class constructor is a derived class constructor.
    Derived,
}

impl ConstructorKind {
    /// Returns `true` if the constructor kind is `Base`.
    #[must_use]
    pub const fn is_base(&self) -> bool {
        matches!(self, Self::Base)
    }

    /// Returns `true` if the constructor kind is `Derived`.
    #[must_use]
    pub const fn is_derived(&self) -> bool {
        matches!(self, Self::Derived)
    }
}

/// Record containing the field definition of classes.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-classfielddefinition-record-specification-type
#[derive(Clone, Debug, Finalize)]
pub enum ClassFieldDefinition {
    /// A class field definition with a `string` or `symbol` as a name.
    Public(PropertyKey, FieldInitializer, Option<PropertyKey>),

    /// A class field definition with a private name, by the key of the name.
    Private(usize, FieldInitializer),

    /// A function that defines a run of fields of the class on its `this`, in the order of
    /// the source. It stands for their records, whose initializers need no environment.
    Initializer(JsFunction),
}

unsafe impl Trace for ClassFieldDefinition {
    custom_trace! {this, mark, {
        match this {
            Self::Public(_, initializer, _) | Self::Private(_, initializer) => {
                mark(initializer);
            }
            Self::Initializer(function) => mark(function),
        }
    }}
}

/// The `[[Initializer]]` of a class field.
#[derive(Clone, Debug, Trace, Finalize)]
pub enum FieldInitializer {
    /// A function that computes the value of the field for each object.
    Function(JsFunction),

    /// The value of a field whose initializer is a literal or missing. Evaluating it cannot be
    /// observed, so no function runs.
    Value(JsValue),
}

/// Boa representation of a JavaScript Function Object.
///
/// `FunctionBody` is specific to this interpreter, it will either be Rust code or JavaScript code
/// (AST Node).
///
/// <https://tc39.es/ecma262/#sec-ecmascript-function-objects>
#[derive(Debug, Finalize)]
pub struct OrdinaryFunction {
    /// The code block containing the compiled function.
    pub(crate) code: Gc<CodeBlock>,

    /// The `[[Environment]]` internal slot.
    pub(crate) environments: EnvironmentStack,

    /// The `[[HomeObject]]` internal slot.
    pub(crate) home_object: Option<JsObject>,

    /// The `[[ScriptOrModule]]` internal slot.
    pub(crate) script_or_module: Option<ActiveRunnable>,

    /// The [`Realm`] the function is defined in.
    pub(crate) realm: Realm,

    /// The `[[Fields]]` internal slot.
    fields: ThinVec<ClassFieldDefinition>,

    /// The layout change of the last definition of each field in [`Self::fields`].
    field_definitions: ThinVec<DefinitionCache>,

    /// The number of elements in the `[[PrivateMethods]]` internal slot. A getter and a
    /// setter with the same name are one element. The methods themselves are in the class's
    /// private environment, the innermost one in [`Self::environments`].
    private_method_count: u32,
}

// SAFETY: Traces and finalizes all GC-managed fields (`code`, `environments`, `home_object`,
// `script_or_module`, `realm`, `fields`, and `field_definitions`). `private_method_count` is a
// `u32`.
unsafe impl Trace for OrdinaryFunction {
    #[inline]
    fn needs_finalize_resurrection_check() -> bool {
        cfg!(feature = "jsvalue-enum")
    }

    #[inline]
    unsafe fn trace(&self, tracer: &mut Tracer) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_fields(func: &OrdinaryFunction, tracer: &mut Tracer) {
            // SAFETY: Forwarding trace to class field vectors.
            unsafe {
                if !func.fields.is_empty() {
                    Trace::trace(&func.fields, tracer);
                }
                if !func.field_definitions.is_empty() {
                    Trace::trace(&func.field_definitions, tracer);
                }
            }
        }

        if tracer.remaining_capacity() < 3 {
            tracer.reserve(3);
        }
        let mut cursor = tracer.unchecked_cursor();
        // SAFETY: Capacity was reserved for at least 3 entries (`code`, `environments`, `home_object`).
        unsafe {
            cursor.enqueue_gc_unchecked(&self.code);
            self.environments.trace_unchecked(&mut cursor);
            if let Some(home_object) = &self.home_object {
                home_object.trace_unchecked(&mut cursor);
            }
        }
        cursor.finish();

        // SAFETY: Forwarding trace to remaining GC-managed fields.
        unsafe {
            if let Some(runnable) = &self.script_or_module {
                Trace::trace(runnable, tracer);
            }
            Trace::trace(&self.realm, tracer);
            if !self.fields.is_empty() || !self.field_definitions.is_empty() {
                trace_fields(self, tracer);
            }
        }
    }

    #[inline]
    unsafe fn trace_non_roots(&self) {
        #[cold]
        #[inline(never)]
        unsafe fn trace_non_roots_fields(func: &OrdinaryFunction) {
            // SAFETY: Forwarding trace_non_roots to class field vectors.
            unsafe {
                if !func.fields.is_empty() {
                    Trace::trace_non_roots(&func.fields);
                }
                if !func.field_definitions.is_empty() {
                    Trace::trace_non_roots(&func.field_definitions);
                }
            }
        }

        // SAFETY: Forwarding trace_non_roots to all GC-managed fields.
        unsafe {
            Trace::trace_non_roots(&self.code);
            self.environments.trace_non_roots_inline();
            if let Some(home_object) = &self.home_object {
                Trace::trace_non_roots(home_object);
            }
            if let Some(runnable) = &self.script_or_module {
                Trace::trace_non_roots(runnable);
            }
            Trace::trace_non_roots(&self.realm);
            if !self.fields.is_empty() || !self.field_definitions.is_empty() {
                trace_non_roots_fields(self);
            }
        }
    }

    #[inline]
    fn run_finalizer(&self) {
        Trace::run_finalizer(&self.code);
        Trace::run_finalizer(&self.environments);
        if let Some(home_object) = &self.home_object {
            Trace::run_finalizer(home_object);
        }
        if let Some(runnable) = &self.script_or_module {
            Trace::run_finalizer(runnable);
        }
        Trace::run_finalizer(&self.realm);
        if !self.fields.is_empty() {
            Trace::run_finalizer(&self.fields);
        }
        if !self.field_definitions.is_empty() {
            Trace::run_finalizer(&self.field_definitions);
        }
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep(this: *mut Self, cascade: &boa_gc::CascadeSink) {
        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        unsafe { (*this).finalize_and_drop_in_sweep_in_place(cascade) };
    }

    #[inline]
    unsafe fn finalize_and_drop_in_sweep_in_place(&mut self, cascade: &boa_gc::CascadeSink) {
        #[cold]
        #[inline(never)]
        unsafe fn drop_fields_in_sweep(func: &mut OrdinaryFunction) {
            if !func.fields.is_empty() {
                Trace::run_finalizer(&func.fields);
            }
            if func.fields.capacity() != 0 {
                // SAFETY: Called once during sweep; `func` will not be dropped again.
                unsafe { std::ptr::drop_in_place(&raw mut func.fields) };
            }
            if !func.field_definitions.is_empty() {
                Trace::run_finalizer(&func.field_definitions);
            }
            if func.field_definitions.capacity() != 0 {
                // SAFETY: Called once during sweep; `func` will not be dropped again.
                unsafe { std::ptr::drop_in_place(&raw mut func.field_definitions) };
            }
        }

        // SAFETY: Caller guarantees single sweep pass under `!finalizer_safe()`.
        // Under `!finalizer_safe()`, `Gc::drop`, `JsObject::drop`, `EnvironmentStack::drop`,
        // `ActiveRunnable::drop`, and `Realm::drop` are all no-ops; decrementing GC refcounts
        // via `cursor` / `Trace::run_finalizer` is sufficient.
        let mut cursor = cascade.cursor();
        cursor.finalize_likely_shared_gc(&self.code);
        self.environments.finalize_with_cascade_cursor(&mut cursor);
        if let Some(home_object) = &self.home_object {
            home_object.finalize_with_cascade_cursor(&mut cursor);
        }
        cursor.finish();
        if let Some(runnable) = &self.script_or_module {
            Trace::run_finalizer(runnable);
        }
        Trace::run_finalizer(&self.realm);
        if (self.fields.capacity() | self.field_definitions.capacity()) != 0 {
            // SAFETY: Non-empty or allocated class field vectors dropped once during sweep.
            unsafe { drop_fields_in_sweep(self) };
        }
    }
}

/// The internal methods of an ordinary function object that is not a constructor.
static FUNCTION_METHODS: InternalObjectMethods = InternalObjectMethods {
    __call__: function_call,
    ..ORDINARY_INTERNAL_METHODS
};

/// The internal methods of an ordinary function object that is a constructor.
static CONSTRUCTOR_METHODS: InternalObjectMethods = InternalObjectMethods {
    __call__: function_call,
    __construct__: function_construct,
    ..ORDINARY_INTERNAL_METHODS
};

impl JsData for OrdinaryFunction {
    fn internal_methods(&self) -> &'static InternalObjectMethods {
        if self.code.has_prototype_property() {
            &CONSTRUCTOR_METHODS
        } else {
            &FUNCTION_METHODS
        }
    }
}

impl OrdinaryFunction {
    /// Whether `object` is an ordinary function object.
    ///
    /// Only [`OrdinaryFunction`] gives an object these internal methods, so the check of
    /// the address of the methods also checks the type of the data. It costs less than
    /// [`JsObject::is`], which compares type identifiers through a virtual call.
    #[inline]
    pub(crate) fn is_function_object(object: &JsObject) -> bool {
        let methods = object.vtable();
        let ordinary = std::ptr::eq(methods, &raw const FUNCTION_METHODS)
            || std::ptr::eq(methods, &raw const CONSTRUCTOR_METHODS);
        debug_assert_eq!(ordinary, object.is::<Self>());
        ordinary
    }

    #[inline]
    pub(crate) fn has_ordinary_call(object: &JsObject) -> bool {
        std::ptr::fn_addr_eq::<
            _,
            fn(&JsObject, usize, &mut InternalMethodCallContext<'_>) -> JsResult<CallValue>,
        >(object.vtable().__call__, function_call)
    }

    pub(crate) fn new(
        code: Gc<CodeBlock>,
        environments: EnvironmentStack,
        script_or_module: Option<ActiveRunnable>,
        realm: Realm,
    ) -> Self {
        Self {
            code,
            environments,
            home_object: None,
            script_or_module,
            realm,
            fields: ThinVec::default(),
            field_definitions: ThinVec::default(),
            private_method_count: 0,
        }
    }

    /// Returns the codeblock of the function.
    ///
    /// Before the first call of a function compiled lazily, this is a code
    /// block without bytecode that reports the function's name, length, flags
    /// and source text.
    #[must_use]
    pub fn codeblock(&self) -> &CodeBlock {
        self.code.compiled_if_ready().unwrap_or(&self.code)
    }

    /// Returns the static vtable address for an ordinary function with or without a `prototype` property.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    #[must_use]
    pub(crate) const fn jit_vtable(has_prototype_property: bool) -> *const InternalObjectMethods {
        if has_prototype_property {
            &raw const CONSTRUCTOR_METHODS
        } else {
            &raw const FUNCTION_METHODS
        }
    }

    /// Returns both static vtable addresses used by [`OrdinaryFunction`].
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    #[must_use]
    pub(crate) const fn jit_vtables() -> [*const InternalObjectMethods; 2] {
        [&raw const FUNCTION_METHODS, &raw const CONSTRUCTOR_METHODS]
    }

    /// Returns the compiled code of the function, or `None` before the first
    /// call of a function compiled lazily.
    pub(crate) fn compiled_codeblock(&self) -> Option<&CodeBlock> {
        self.code.compiled_if_ready()
    }

    /// Returns the compiled `Gc<CodeBlock>` of the function, or `None` before the
    /// first call of a function compiled lazily.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn compiled_code_gc(&self) -> Option<Gc<CodeBlock>> {
        if self.code.is_lazy() {
            self.code.lazy_compiled.get().cloned()
        } else {
            Some(self.code.clone())
        }
    }

    /// Returns the compiled code of a function object, compiling it first if
    /// the function is compiled lazily and was never called.
    ///
    /// The function object keeps the compiled code, so later calls do not
    /// look it up again. A caller that still borrows the function object only
    /// skips that step, because the lazy code block keeps the compiled code
    /// as well.
    ///
    /// # Panics
    ///
    /// Panics if `function_object` is not an `OrdinaryFunction`, if it is
    /// currently borrowed mutably, or if the interner of the context that
    /// parsed the function is borrowed.
    #[must_use]
    pub fn compile(function_object: &JsObject, context: &mut Context) -> Gc<CodeBlock> {
        let code = function_object
            .downcast_ref::<Self>()
            .expect("function object must be an ordinary function")
            .code
            .clone();
        if !code.is_lazy() {
            return code;
        }
        let code = compiled_function(code, context);
        let borrowed = function_object.try_borrow_mut().is_err();
        if !borrowed {
            function_object
                .downcast_mut::<Self>()
                .expect("function object must be an ordinary function")
                .code = code.clone();
        }
        code
    }

    /// Push a private environment to the function.
    pub(crate) fn push_private_environment(&mut self, environment: Gc<PrivateEnvironment>) {
        self.environments.push_private(environment);
    }

    /// Returns true if the function object is a derived constructor.
    pub(crate) fn is_derived_constructor(&self) -> bool {
        self.code.is_derived_constructor()
    }

    /// Does this function have the `[[ClassFieldInitializerName]]` internal slot set to non-empty value.
    pub(crate) fn in_class_field_initializer(&self) -> bool {
        self.code.in_class_field_initializer()
    }

    /// Returns a reference to the function `[[HomeObject]]` slot if present.
    pub(crate) const fn get_home_object(&self) -> Option<&JsObject> {
        self.home_object.as_ref()
    }

    ///  Sets the `[[HomeObject]]` slot if present.
    pub(crate) fn set_home_object(&mut self, object: JsObject) {
        self.home_object = Some(object);
    }

    /// Returns the values of the `[[Fields]]` internal slot.
    pub(crate) fn get_fields(&self) -> &[ClassFieldDefinition] {
        &self.fields
    }

    /// Pushes a value to the `[[Fields]]` internal slot if present.
    pub(crate) fn push_field(
        &mut self,
        key: PropertyKey,
        value: FieldInitializer,
        function_name: Option<PropertyKey>,
    ) {
        self.fields
            .push(ClassFieldDefinition::Public(key, value, function_name));
        self.field_definitions.push(DefinitionCache::default());
    }

    /// Pushes a private value to the `[[Fields]]` internal slot if present.
    pub(crate) fn push_field_private(&mut self, key: usize, value: FieldInitializer) {
        self.fields.push(ClassFieldDefinition::Private(key, value));
        self.field_definitions.push(DefinitionCache::default());
    }

    /// Pushes to the `[[Fields]]` internal slot a function that defines a run of fields.
    pub(crate) fn push_field_initializer(&mut self, function: JsFunction) {
        self.fields
            .push(ClassFieldDefinition::Initializer(function));
        self.field_definitions.push(DefinitionCache::default());
    }

    /// The layout change of the last definition of the field at `index` in `[[Fields]]`.
    pub(crate) fn field_definition(&self, index: usize) -> Option<&DefinitionCache> {
        self.field_definitions.get(index)
    }

    /// The number of elements in the `[[PrivateMethods]]` internal slot.
    pub(crate) const fn private_method_count(&self) -> u32 {
        self.private_method_count
    }

    /// Count one more element in the `[[PrivateMethods]]` internal slot.
    pub(crate) fn count_private_method(&mut self) {
        self.private_method_count += 1;
    }

    /// The brand of the objects that this class's constructor initialised, if the class has
    /// private methods or accessors.
    pub(crate) fn private_brand(&self) -> Option<usize> {
        if self.private_method_count == 0 {
            return None;
        }
        self.environments
            .innermost_private_environment()
            .map(PrivateEnvironment::instance_brand)
    }

    /// Gets the `Realm` from where this function originates.
    #[must_use]
    pub const fn realm(&self) -> &Realm {
        &self.realm
    }

    /// Checks if this function is an ordinary function.
    pub(crate) fn is_ordinary(&self) -> bool {
        self.code.is_ordinary()
    }
}

/// The internal representation of a `Function` object.
#[derive(Debug, Clone, Copy)]
pub struct BuiltInFunctionObject;

impl IntrinsicObject for BuiltInFunctionObject {
    fn init(realm: &Realm) {
        let has_instance = BuiltInBuilder::callable(realm, Self::has_instance)
            .name(js_string!("[Symbol.hasInstance]"))
            .length(1)
            .build();

        let throw_type_error = realm.intrinsics().objects().throw_type_error();

        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .method(Self::apply, js_string!("apply"), 2)
            .method(Self::bind, js_string!("bind"), 1)
            .method(Self::call, js_string!("call"), 1)
            .method(Self::to_string, js_string!("toString"), 0)
            .property(JsSymbol::has_instance(), has_instance, Attribute::default())
            .accessor(
                js_string!("caller"),
                Some(throw_type_error.clone()),
                Some(throw_type_error.clone()),
                Attribute::CONFIGURABLE,
            )
            .accessor(
                js_string!("arguments"),
                Some(throw_type_error.clone()),
                Some(throw_type_error),
                Attribute::CONFIGURABLE,
            )
            .build();

        let prototype = realm.intrinsics().constructors().function().prototype();

        BuiltInBuilder::callable_with_object(realm, prototype.clone(), Self::prototype)
            .name(js_string!())
            .length(0)
            .build();

        prototype.set_prototype(Some(realm.intrinsics().constructors().object().prototype()));
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for BuiltInFunctionObject {
    const NAME: JsString = StaticJsStrings::FUNCTION;
}

impl BuiltInConstructor for BuiltInFunctionObject {
    const CONSTRUCTOR_ARGUMENTS: usize = 1;
    const PROTOTYPE_STORAGE_SLOTS: usize = 10;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::function;

    /// `Function ( p1, p2, … , pn, body )`
    ///
    /// The `apply()` method invokes self with the first argument as the `this` value
    /// and the rest of the arguments provided as an array (or an array-like object).
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-p1-p2-pn-body
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/Function
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let active_function = context
            .active_function_object()
            .unwrap_or_else(|| context.intrinsics().constructors().function().constructor());
        Self::create_dynamic_function(active_function, new_target, args, false, false, context)
            .map(Into::into)
    }
}

impl BuiltInFunctionObject {
    #[inline]
    pub(crate) fn is_has_instance(method: &JsObject) -> bool {
        method
            .downcast_ref::<NativeFunctionObject>()
            .is_some_and(|method| method.f.is_pointer(Self::has_instance))
    }

    #[cfg(not(feature = "trace"))]
    pub(crate) fn is_apply(method: &JsObject) -> bool {
        method
            .downcast_ref::<NativeFunctionObject>()
            .is_some_and(|method| method.f.is_pointer(Self::apply))
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn is_call(method: &JsObject) -> bool {
        method
            .downcast_ref::<NativeFunctionObject>()
            .is_some_and(|method| method.f.is_pointer(Self::call))
    }

    /// `CreateDynamicFunction ( constructor, newTarget, kind, args )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createdynamicfunction
    /// Parses the parameters of a function that `Function` or one of its async and generator
    /// forms makes.
    ///
    /// The parser is large. `create_dynamic_function` runs JavaScript before it parses, and that
    /// code can call it again, so its frame can stay on the stack once for each level. In its
    /// own frame, the parser takes stack only while it parses.
    #[inline(never)]
    fn parse_dynamic_parameters(
        source: &[u16],
        linear_offset: usize,
        generator: bool,
        r#async: bool,
        context: &mut Context,
    ) -> JsResult<FormalParameterList> {
        let mut parser = Parser::new(Source::from_utf16(source));
        parser.set_identifier(context.next_parser_identifier());
        parser.set_linear_offset(linear_offset);
        Ok(parser
            .parse_formal_parameters(&mut context.interner_mut(), generator, r#async)
            .map_err(|e| match e {
                // The nesting limit is a `RangeError`, like the one for a script.
                boa_parser::Error::NestingTooDeep => JsNativeError::from(e),
                e => JsNativeError::syntax()
                    .with_message(format!("failed to parse function parameters: {e}")),
            })?)
    }

    /// Parses the body of a function that `Function` or one of its async and generator forms
    /// makes. It has its own frame for the reason that `parse_dynamic_parameters` gives.
    #[inline(never)]
    fn parse_dynamic_body(
        source: &[u16],
        linear_offset: usize,
        generator: bool,
        r#async: bool,
        context: &mut Context,
    ) -> JsResult<FunctionBody> {
        let mut parser = Parser::new(Source::from_utf16(source));
        parser.set_identifier(context.next_parser_identifier());
        parser.set_linear_offset(linear_offset);
        Ok(parser
            .parse_function_body(&mut context.interner_mut(), generator, r#async)
            .map_err(|e| match e {
                // The nesting limit is a `RangeError`, like the one for a script.
                boa_parser::Error::NestingTooDeep => JsNativeError::from(e),
                e => JsNativeError::syntax()
                    .with_message(format!("failed to parse function body: {e}")),
            })?)
    }

    pub(crate) fn create_dynamic_function(
        constructor: JsObject,
        new_target: &JsValue,
        args: &[JsValue],
        r#async: bool,
        generator: bool,
        context: &mut Context,
    ) -> JsResult<JsObject> {
        // 1. If newTarget is undefined, set newTarget to constructor.
        let new_target = if new_target.is_undefined() {
            constructor.into()
        } else {
            new_target.clone()
        };

        let default = if r#async && generator {
            // 5. Else,
            //     a. Assert: kind is async-generator.
            //     b. Let prefix be "async function*".
            //     c. Let exprSym be the grammar symbol AsyncGeneratorExpression.
            //     d. Let bodySym be the grammar symbol AsyncGeneratorBody.
            //     e. Let parameterSym be the grammar symbol FormalParameters[+Yield, +Await].
            //     f. Let fallbackProto be "%AsyncGeneratorFunction.prototype%".
            StandardConstructors::async_generator_function
        } else if r#async {
            // 4. Else if kind is async, then
            //     a. Let prefix be "async function".
            //     b. Let exprSym be the grammar symbol AsyncFunctionExpression.
            //     c. Let bodySym be the grammar symbol AsyncFunctionBody.
            //     d. Let parameterSym be the grammar symbol FormalParameters[~Yield, +Await].
            //     e. Let fallbackProto be "%AsyncFunction.prototype%".
            StandardConstructors::async_function
        } else if generator {
            // 3. Else if kind is generator, then
            //     a. Let prefix be "function*".
            //     b. Let exprSym be the grammar symbol GeneratorExpression.
            //     c. Let bodySym be the grammar symbol GeneratorBody.
            //     d. Let parameterSym be the grammar symbol FormalParameters[+Yield, ~Await].
            //     e. Let fallbackProto be "%GeneratorFunction.prototype%".
            StandardConstructors::generator_function
        } else {
            // 2. If kind is normal, then
            //     a. Let prefix be "function".
            //     b. Let exprSym be the grammar symbol FunctionExpression.
            //     c. Let bodySym be the grammar symbol FunctionBody[~Yield, ~Await].
            //     d. Let parameterSym be the grammar symbol FormalParameters[~Yield, ~Await].
            //     e. Let fallbackProto be "%Function.prototype%".
            StandardConstructors::function
        };

        // 6. Let argCount be the number of elements in parameterArgs.
        let (body, param_list) = if let Some((body, params)) = args.split_last() {
            // 7. Let parameterStrings be a new empty List.
            let mut parameters = Vec::with_capacity(args.len());

            // 8. For each element arg of parameterArgs, do
            for param in params {
                // a. Append ? ToString(arg) to parameterStrings.
                parameters.push(param.to_string(context)?);
            }

            // 9. Let bodyString be ? ToString(bodyArg).
            let body = body.to_string(context)?;

            (body, parameters)
        } else {
            (js_string!(), Vec::new())
        };
        let current_realm = context.realm().clone();

        context.host_hooks().ensure_can_compile_strings(
            current_realm,
            &param_list,
            &body,
            false,
            context,
        )?;

        let prefix = match (r#async, generator) {
            (true, true) => "async function*",
            (true, false) => "async function",
            (false, true) => "function*",
            (false, false) => "function",
        };
        let param_linear_offset = prefix.len() + " anonymous(".len();

        let (param_u16, parameters) = if param_list.is_empty() {
            (Vec::new(), FormalParameterList::default())
        } else {
            // 12. Let P be the empty String.
            // 13. If argCount > 0, then
            //     a. Set P to parameterStrings[0].
            //     b. Let k be 1.
            //     c. Repeat, while k < argCount,
            //         i. Let nextArgString be parameterStrings[k].
            //         ii. Set P to the string-concatenation of P, "," (a comma), and nextArgString.
            //         iii. Set k to k + 1.

            // TODO: Replace with standard `Iterator::intersperse` iterator method when it's stabilized.
            //       See: <https://github.com/rust-lang/rust/issues/79524>
            let param_u16 = itertools::Itertools::intersperse(
                param_list.iter().map(JsString::iter),
                js_str!(",").iter(),
            )
            .flatten()
            .collect::<Vec<_>>();
            // 17. Let parameters be ParseText(StringToCodePoints(P), parameterSym).
            // 18. If parameters is a List of errors, throw a SyntaxError exception.
            let parameters = Self::parse_dynamic_parameters(
                &param_u16,
                param_linear_offset,
                generator,
                r#async,
                context,
            )?;

            // It is a Syntax Error if FormalParameters Contains YieldExpression is true.
            if generator && contains(&parameters, ContainsSymbol::YieldExpression) {
                return Err(JsNativeError::syntax().with_message(
                    if r#async {
                        "yield expression is not allowed in formal parameter list of async generator"
                    } else {
                        "yield expression is not allowed in formal parameter list of generator"
                    }
                ).into());
            }

            // It is a Syntax Error if FormalParameters Contains AwaitExpression is true.
            if r#async && contains(&parameters, ContainsSymbol::AwaitExpression) {
                return Err(JsNativeError::syntax()
                    .with_message(
                        if generator {
                            "await expression is not allowed in formal parameter list of async function"
                        } else {
                            "await expression is not allowed in formal parameter list of async generator"
                        })
                    .into());
            }

            (param_u16, parameters)
        };

        let body_string = body;
        let body = if body_string.is_empty() {
            FunctionBody::new(StatementList::default(), Span::new((1, 1), (1, 1)))
        } else {
            // 14. Let bodyParseString be the string-concatenation of 0x000A (LINE FEED), bodyString, and 0x000A (LINE FEED).
            let mut body_parse = Vec::with_capacity(body_string.len() + 2);
            body_parse.push(u16::from(b'\n'));
            body_parse.extend(body_string.iter());
            body_parse.push(u16::from(b'\n'));

            // 19. Let body be ParseText(StringToCodePoints(bodyParseString), bodySym).
            // 20. If body is a List of errors, throw a SyntaxError exception.
            let body_linear_offset = param_linear_offset + param_u16.len() + "\n) {".len();
            let body = Self::parse_dynamic_body(
                &body_parse,
                body_linear_offset,
                generator,
                r#async,
                context,
            )?;

            // It is a Syntax Error if AllPrivateIdentifiersValid of StatementList with argument « »
            // is false unless the source text containing ScriptBody is eval code that is being
            // processed by a direct eval.
            // https://tc39.es/ecma262/#sec-scripts-static-semantics-early-errors
            if !all_private_identifiers_valid(&body, Vec::new()) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid private identifier usage")
                    .into());
            }

            // 21. NOTE: The parameters and body are parsed separately to ensure that each is valid alone. For example, new Function("/*", "*/ ) {") does not evaluate to a function.
            // 22. NOTE: If this step is reached, sourceText must have the syntax of exprSym (although the reverse implication does not hold). The purpose of the next two steps is to enforce any Early Error rules which apply to exprSym directly.
            // 23. Let expr be ParseText(sourceText, exprSym).
            // 24. If expr is a List of errors, throw a SyntaxError exception.
            // Check for errors that apply for the combination of body and parameters.

            // Early Error: If BindingIdentifier is present and the source text matched by BindingIdentifier is strict mode code,
            // it is a Syntax Error if the StringValue of BindingIdentifier is "eval" or "arguments".
            if body.strict() {
                for name in bound_names(&parameters) {
                    if name == Sym::ARGUMENTS || name == Sym::EVAL {
                        return Err(JsNativeError::syntax()
                            .with_message("Unexpected 'eval' or 'arguments' in strict mode")
                            .into());
                    }
                    if name.is_strict_reserved_identifier() {
                        return Err(JsNativeError::syntax()
                            .with_message("Unexpected strict mode reserved word")
                            .into());
                    }
                }
            }

            // Early Error: If the source code matching FormalParameters is strict mode code,
            // the Early Error rules for UniqueFormalParameters : FormalParameters are applied.
            if (body.strict()) && parameters.has_duplicates() {
                return Err(JsNativeError::syntax()
                    .with_message("Duplicate parameter name not allowed in this context")
                    .into());
            }

            // Early Error: It is a Syntax Error if FunctionBodyContainsUseStrict of GeneratorBody is true
            // and IsSimpleParameterList of FormalParameters is false.
            if body.strict() && !parameters.is_simple() {
                return Err(JsNativeError::syntax()
                    .with_message(
                        "Illegal 'use strict' directive in function with non-simple parameter list",
                    )
                    .into());
            }

            // It is a Syntax Error if FunctionBody Contains SuperProperty is true.
            if contains(&body, ContainsSymbol::SuperProperty) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid `super` reference")
                    .into());
            }

            // It is a Syntax Error if FunctionBody Contains SuperCall is true.
            if contains(&body, ContainsSymbol::SuperCall) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid `super` call")
                    .into());
            }

            // It is a Syntax Error if any element of the BoundNames of FormalParameters
            // also occurs in the LexicallyDeclaredNames of FunctionBody.
            // https://tc39.es/ecma262/#sec-function-definitions-static-semantics-early-errors
            {
                let lexically_declared_names = lexically_declared_names(&body);
                for name in bound_names(&parameters) {
                    if lexically_declared_names.contains(&name) {
                        return Err(JsNativeError::syntax()
                            .with_message(format!(
                                "Redeclaration of formal parameter `{}`",
                                context.interner().resolve_expect(name)
                            ))
                            .into());
                    }
                }
            }

            body
        };

        let function_span_start = Position::new(1, 1);
        let function_span_end = body.span().end();
        let mut function = boa_ast::function::FunctionExpression::new(
            None,
            parameters,
            body,
            None,
            false,
            Span::new(function_span_start, function_span_end),
        );

        // Function constructors do not inherit the caller's strict mode.
        if let Err(reason) =
            function.analyze_scope(false, context.realm().scope(), &context.interner())
        {
            return Err(js_error!(SyntaxError: "failed to analyze function scope: {}", reason));
        }

        let in_with = context.vm.frame().environments.has_object_environment();
        let mut source_u16 = Vec::with_capacity(
            prefix.len()
                + " anonymous(".len()
                + param_u16.len()
                + "\n) {\n".len()
                + body_string.len()
                + "\n}".len(),
        );
        source_u16.extend(prefix.bytes().map(u16::from));
        source_u16.extend(b" anonymous(".iter().copied().map(u16::from));
        source_u16.extend_from_slice(&param_u16);
        source_u16.extend(b"\n) {\n".iter().copied().map(u16::from));
        source_u16.extend(body_string.iter());
        source_u16.extend(b"\n}".iter().copied().map(u16::from));
        let source_len = source_u16.len();
        let spanned_source_text = SpannedSourceText::new(
            crate::spanned_source_text::SourceText::new(boa_ast::SourceText::from_vec(source_u16)),
            Some(LinearSpan::new(
                LinearPosition::new(0),
                LinearPosition::new(source_len),
            )),
        );

        let code = FunctionCompiler::new(spanned_source_text)
            .name(js_string!("anonymous"))
            .generator(generator)
            .r#async(r#async)
            .in_with(in_with)
            .force_function_scope(true)
            .compile(
                function.parameters(),
                function.body(),
                context.realm().scope().clone(),
                context.realm().scope().clone(),
                function.scopes(),
                function.contains_direct_eval(),
                &context.interner(),
            );

        // 22. Let proto be ? GetPrototypeFromConstructor(newTarget, fallbackProto).
        let prototype = get_prototype_from_constructor(&new_target, default, context)?;

        let saved = context.vm.frame_mut().environments_mut().pop_to_global();
        let function_object = crate::vm::create_function_object(code, prototype, context);
        context
            .vm
            .frame_mut()
            .environments_mut()
            .restore_from_saved(saved);

        Ok(function_object)
    }

    /// `Function.prototype.apply ( thisArg, argArray )`
    ///
    /// The `apply()` method invokes self with the first argument as the `this` value
    /// and the rest of the arguments provided as an array (or an array-like object).
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.apply
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/apply
    fn apply(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        #[cfg(not(feature = "trace"))]
        let forward = std::mem::take(&mut context.vm.forward_apply_arguments);

        // 1. Let func be the this value.
        // 2. If IsCallable(func) is false, throw a TypeError exception.
        let func = this.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message(format!("{} is not a function", this.display()))
        })?;

        let this_arg = args.get_or_undefined(0);
        #[cfg(not(feature = "trace"))]
        if forward {
            #[cfg(test)]
            {
                context.vm.forwarded_apply_calls += 1;
            }
            return func.call_with_frame_arguments(this_arg, context);
        }
        let arg_array = args.get_or_undefined(1);
        // 3. If argArray is undefined or null, then
        if arg_array.is_null_or_undefined() {
            // a. Perform PrepareForTailCall().
            // TODO?: 3.a. PrepareForTailCall

            // b. Return ? Call(func, thisArg).
            return func.call(this_arg, &[], context);
        }

        // 4. Let argList be ? CreateListFromArrayLike(argArray).
        // 5. Perform PrepareForTailCall().
        // TODO?: 5. PrepareForTailCall
        // 6. Return ? Call(func, thisArg, argList).
        arg_array.with_list_from_array_like(context, |arg_list, context| {
            func.call(this_arg, arg_list, context)
        })
    }

    /// `Function.prototype.bind ( thisArg, ...args )`
    ///
    /// The `bind()` method creates a new function that, when called, has its
    /// this keyword set to the provided value, with a given sequence of arguments
    /// preceding any provided when the new function is called.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.bind
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_objects/Function/bind
    fn bind(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let Target be the this value.
        // 2. If IsCallable(Target) is false, throw a TypeError exception.
        let target = this.as_callable().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("cannot bind `this` without a `[[Call]]` internal method")
        })?;

        let this_arg = args.get_or_undefined(0).clone();
        let bound_args = args.get(1..).unwrap_or(&[]).to_vec();
        let arg_count = bound_args.len() as i64;

        // 3. Let F be ? BoundFunctionCreate(Target, thisArg, args).
        let f = BoundFunction::create(target.clone(), this_arg, bound_args, context)?;

        // 4. Let L be 0.
        let mut l = JsValue::new(0);

        // 5. Let targetHasLength be ? HasOwnProperty(Target, "length").
        // 6. If targetHasLength is true, then
        if target.has_own_property(StaticJsStrings::LENGTH, context)? {
            // a. Let targetLen be ? Get(Target, "length").
            let target_len = target.get(StaticJsStrings::LENGTH, context)?;
            // b. If Type(targetLen) is Number, then
            if target_len.is_number() {
                // 1. Let targetLenAsInt be ! ToIntegerOrInfinity(targetLen).
                match target_len
                    .to_integer_or_infinity(context)
                    .js_expect("to_integer_or_infinity cannot fail for a number")?
                {
                    // i. If targetLen is +∞𝔽, set L to +∞.
                    IntegerOrInfinity::PositiveInfinity => l = f64::INFINITY.into(),
                    // ii. Else if targetLen is -∞𝔽, set L to 0.
                    IntegerOrInfinity::NegativeInfinity => {}
                    // iii. Else,
                    IntegerOrInfinity::Integer(target_len) => {
                        // 2. Assert: targetLenAsInt is finite.
                        // 3. Let argCount be the number of elements in args.
                        // 4. Set L to max(targetLenAsInt - argCount, 0).
                        l = (target_len - arg_count).max(0).into();
                    }
                }
            }
        }

        // 7. Perform ! SetFunctionLength(F, L).
        f.define_property_or_throw(
            StaticJsStrings::LENGTH,
            PropertyDescriptor::builder()
                .value(l)
                .writable(false)
                .enumerable(false)
                .configurable(true),
            context,
        )
        .js_expect("defining the `length` property for a new object should not fail")?;

        // 8. Let targetName be ? Get(Target, "name").
        let target_name = target.get(js_string!("name"), context)?;

        // 9. If Type(targetName) is not String, set targetName to the empty String.
        let target_name = target_name.as_string().unwrap_or_default();

        // 10. Perform SetFunctionName(F, targetName, "bound").
        set_function_name(&f, &target_name.into(), Some(js_str!("bound")), context)?;

        // 11. Return F.
        Ok(f.into())
    }

    /// `Function.prototype.call ( thisArg, ...args )`
    ///
    /// The `call()` method calls a function with a given this value and arguments provided individually.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.call
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/call
    fn call(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let func be the this value.
        // 2. If IsCallable(func) is false, throw a TypeError exception.
        let func = this.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message(format!("{} is not a function", this.display()))
        })?;
        let this_arg = args.get_or_undefined(0);

        // 3. Perform PrepareForTailCall().
        // TODO?: 3. Perform PrepareForTailCall

        // 4. Return ? Call(func, thisArg, args).
        func.call(this_arg, args.get(1..).unwrap_or(&[]), context)
    }

    /// `Function.prototype.toString()`
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.tostring
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/toString
    #[allow(clippy::wrong_self_convention)]
    fn to_string(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let func be the this value.
        let func = this;

        // TODO:
        //    2. If func is an Object, func has a [[SourceText]] internal slot, func.[[SourceText]] is a sequence of Unicode code points,and HostHasSourceTextAvailable(func) is true, then
        //        a. Return CodePointsToString(func.[[SourceText]]).

        // 3. If func is a built-in function object, return an implementation-defined String source code representation of func.
        //    The representation must have the syntax of a NativeFunction. Additionally, if func has an [[InitialName]] internal slot and
        //    func.[[InitialName]] is a String, the portion of the returned String that would be matched by
        //    NativeFunctionAccessor_opt PropertyName must be the value of func.[[InitialName]].

        // 4. If func is an Object and IsCallable(func) is true, return an implementation-defined String source code representation of func.
        //    The representation must have the syntax of a NativeFunction.
        // 5. Throw a TypeError exception.
        let Some(object) = func.as_callable() else {
            return Err(JsNativeError::typ().with_message("not a function").into());
        };

        if object.is::<NativeFunctionObject>() {
            let name = {
                // Is there a case here where if there is no name field on a value
                // name should default to None? Do all functions have names set?
                let value = object.get(js_string!("name"), &mut *context)?;
                if value.is_null_or_undefined() {
                    js_string!()
                } else {
                    value.to_string(context)?
                }
            };
            return Ok(
                js_string!(js_str!("function "), &name, js_str!("() { [native code] }")).into(),
            );
        } else if object.is::<Proxy>() || object.is::<BoundFunction>() {
            return Ok(js_string!("function () { [native code] }").into());
        }

        let function = object
            .downcast_ref::<OrdinaryFunction>()
            .ok_or_else(|| JsNativeError::typ().with_message("not a function"))?;

        let code = function.codeblock();
        if let Some(code_points) = code.source_info().text_spanned().to_code_points() {
            return Ok(JsString::from(code_points).into());
        }

        Ok(js_string!(
            js_str!("function "),
            code.name(),
            js_str!("() { [native code] }")
        )
        .into())
    }

    /// `Function.prototype [ @@hasInstance ] ( V )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype-@@hasinstance
    fn has_instance(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let F be the this value.
        // 2. Return ? OrdinaryHasInstance(F, V).
        Ok(JsValue::ordinary_has_instance(this, args.get_or_undefined(0), context)?.into())
    }

    #[allow(clippy::unnecessary_wraps)]
    fn prototype(_: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        Ok(JsValue::undefined())
    }
}

/// Abstract operation `SetFunctionName`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-setfunctionname
pub(crate) fn set_function_name(
    function: &JsObject,
    name: &PropertyKey,
    prefix: Option<JsStr<'_>>,
    context: &mut Context,
) -> JsResult<()> {
    // 1. Assert: F is an extensible object that does not have a "name" own property.
    // 2. If Type(name) is Symbol, then
    let mut name = match name {
        PropertyKey::Symbol(sym) => {
            // a. Let description be name's [[Description]] value.
            // b. If description is undefined, set name to the empty String.
            // c. Else, set name to the string-concatenation of "[", description, and "]".
            sym.description().map_or_else(
                || js_string!(),
                |desc| js_string!(js_str!("["), &desc, js_str!("]")),
            )
        }
        PropertyKey::String(string) => string.clone(),
        PropertyKey::Index(index) => js_string!(format!("{}", index.get())),
    };

    // 3. Else if name is a Private Name, then
    // a. Set name to name.[[Description]].
    // todo: implement Private Names

    // 4. If F has an [[InitialName]] internal slot, then
    // a. Set F.[[InitialName]] to name.
    // todo: implement [[InitialName]] for builtins

    // 5. If prefix is present, then
    if let Some(prefix) = prefix {
        name = js_string!(prefix, js_str!(" "), &name);
        // b. If F has an [[InitialName]] internal slot, then
        // i. Optionally, set F.[[InitialName]] to name.
        // todo: implement [[InitialName]] for builtins
    }

    // 6. Return ! DefinePropertyOrThrow(F, "name", PropertyDescriptor { [[Value]]: name,
    // [[Writable]]: false, [[Enumerable]]: false, [[Configurable]]: true }).
    function
        .define_property_or_throw(
            js_string!("name"),
            PropertyDescriptor::builder()
                .value(name)
                .writable(false)
                .enumerable(false)
                .configurable(true),
            context,
        )
        .js_expect("defining the `name` property must not fail per the spec")?;

    Ok(())
}

/// Call this object.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-prepareforordinarycall>
// <https://tc39.es/ecma262/#sec-ecmascript-function-objects-call-thisargument-argumentslist>
pub(crate) fn function_call(
    function_object: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    // SAFETY: The `[[Call]]` vtable entry is installed by `OrdinaryFunction::internal_methods`.
    let function = unsafe { function_object.downcast_ref_unchecked::<OrdinaryFunction>() };
    prepare_function_call::<false>(function_object, function, argument_count, context)?;
    Ok(CallValue::Ready)
}

/// Prepare an ordinary ECMAScript call using the callee's existing borrow.
pub(crate) fn prepare_function_call<const BOXED: bool>(
    function_object: &JsObject,
    function: Ref<'_, OrdinaryFunction>,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<()> {
    if let Err(mut error) = context.check_runtime_limits() {
        context.capture_error_backtrace(&mut error);
        return Err(error);
    }

    let realm = function.realm().clone();

    if function.code.is_class_constructor() {
        debug_assert!(
            function.is_ordinary(),
            "only ordinary functions can be classes"
        );
        return Err(JsNativeError::typ()
            .with_message("class constructor cannot be invoked without 'new'")
            .with_realm(realm)
            .into());
    }

    let code = function.code.clone();
    let environments = function.environments.clone();
    let script_or_module = function.script_or_module.clone();

    drop(function);

    let code = if code.is_lazy() {
        OrdinaryFunction::compile(function_object, context)
    } else {
        code
    };

    let env_fp = environments.len() as u32;

    let frame = CallFrame::new(code, script_or_module, environments, realm)
        .with_argument_count(argument_count as u32)
        .with_env_fp(env_fp);

    #[cfg(feature = "native-backtrace")]
    {
        let native_source_info = context.native_source_info();
        let depth = context.vm.frames.len();
        context
            .vm
            .shadow_stack
            .patch_last_native(depth, native_source_info);
    }

    #[cfg(feature = "jit")]
    let boxed_entry = BOXED
        && !context.active_jit_observes_interpreted_sites
        && matches!(
            frame
                .code_block()
                .jit_ready_entry(context.active_jit_backend_id),
            Some(crate::jit::CompiledEntry::Boxed(_))
        )
        && context.runtime_limits().loop_iteration_limit() == u64::MAX;
    #[cfg(not(feature = "jit"))]
    let boxed_entry = false;

    if frame.code_block().argument_prologue_end != 0
        && !cfg!(feature = "trace")
        && (!context.collects_jit_feedback() || boxed_entry)
        && (!context.requires_execution_checkpoints()
            || (boxed_entry && !context.requires_exact_instruction_budget()))
    {
        #[cfg(all(test, feature = "jit", not(feature = "trace")))]
        if boxed_entry {
            context.vm.boxed_reused_argument_frames += 1;
        }
        context.vm.push_frame_reusing_arguments(frame);
    } else {
        context.vm.push_frame(frame);
    }

    let context = context.context();

    let mut last_env = 0;

    let has_binding_identifier = context.vm.frame().code_block().has_binding_identifier();
    let has_function_scope = context.vm.frame().code_block().has_function_scope();

    if has_binding_identifier {
        let (environments, global) = context.vm.frame_mut().environments_and_global_mut();
        let index = environments.push_lexical(1, global);
        environments.put_lexical_value(
            BindingLocatorScope::Stack(index),
            0,
            function_object.clone().into(),
            global,
        );
        last_env += 1;
    }

    if has_function_scope {
        let lexical_this_mode = context.vm.frame().code_block.this_mode == ThisMode::Lexical;
        let this = if lexical_this_mode {
            ThisBindingStatus::Lexical
        } else {
            let (this, replace_receiver) = ordinary_this_value(context)?;
            context.vm.frame_mut().flags |= CallFrameFlags::THIS_VALUE_CACHED;
            if replace_receiver {
                context.vm.stack.set_this(
                    context.vm.frames.last().js_expect("frame must exist")?,
                    this.clone(),
                );
            }
            ThisBindingStatus::Initialized(this)
        };

        let code_block = context.vm.frame().code_block();
        let scope = code_block.constant_scope(last_env);
        let declares_variables = code_block.has_sloppy_direct_eval();
        let (environments, global) = context.vm.frame_mut().environments_and_global_mut();
        environments.push_function(
            scope,
            FunctionSlots::new(this, function_object.clone(), None),
            declares_variables,
            global,
        );
    }

    Ok(())
}

/// Apply `OrdinaryCallBindThis` coercion to the current frame's raw receiver.
///
/// Returns the bound value and whether it needs to replace the raw receiver.
#[inline]
pub(crate) fn ordinary_this_value(context: &mut Context) -> JsResult<(JsValue, bool)> {
    let this = context.vm.stack.get_this(context.vm.frame());
    if this.is_object() || context.vm.frame().code_block.strict() {
        Ok((this, false))
    } else if this.is_null_or_undefined() {
        Ok((context.realm().global_this().clone().into(), true))
    } else {
        let object = this
            .to_object(context)
            .js_expect("ordinary receiver conversion cannot fail")?;
        Ok((object.into(), true))
    }
}

/// The index of the `prototype` property in the properties of a function made from
/// the function template: `length`, `name`, `prototype`.
const TEMPLATE_PROTOTYPE_INDEX: usize = 2;

/// Creates the `this` value of a base constructor: an ordinary object whose
/// prototype is the `prototype` of `new_target`, as in `OrdinaryCreateFromConstructor`.
///
/// The place of `prototype` in `new_target` and the layout of the new object come from
/// earlier constructions, which saves a lookup of `prototype` and a search for the layout
/// that has this prototype. The cache reads the live `prototype` on each call.
///
/// <https://tc39.es/ecma262/#sec-ordinarycreatefromconstructor>
pub(crate) fn construct_receiver(
    new_target: &JsValue,
    context: &mut Context,
) -> JsResult<JsObject> {
    let template = context.intrinsics().templates().function_with_prototype();
    let cached = new_target.as_object_borrowed().and_then(|target| {
        context
            .constructor_prototypes()
            .instance_shape_for_constructor(
                &target,
                |shape| template.has_shape(shape),
                TEMPLATE_PROTOTYPE_INDEX,
            )
    });
    let prototype = match cached {
        Some(Ok(shape)) => return Ok(JsObject::from_shape_and_data(shape, OrdinaryObject).upcast()),
        Some(Err(prototype)) => prototype,
        None => {
            let prototype =
                get_prototype_from_constructor(new_target, StandardConstructors::object, context)?;
            return Ok(JsObject::from_proto_and_data_with_shared_shape(
                context.root_shape(),
                prototype,
                OrdinaryObject,
            )
            .upcast());
        }
    };

    let this = JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        prototype.clone(),
        OrdinaryObject,
    )
    .upcast();
    context
        .constructor_prototypes()
        .remember_instance_shape(&prototype, this.borrow().shape());
    Ok(this)
}

/// Fast-path `OrdinaryCreateFromConstructor` for ordinary base constructors
/// whose own `prototype` data property holds an object. Returns `None` without
/// invoking getters or mutating state if the constructor requires the slow path.
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) fn try_construct_ordinary_receiver(
    constructor: &JsObject,
    context: &mut Context,
) -> Option<JsObject> {
    let template = context.intrinsics().templates().function_with_prototype();
    let prototype = match context
        .constructor_prototypes()
        .instance_shape_for_constructor(
            constructor,
            |shape| template.has_shape(shape),
            TEMPLATE_PROTOTYPE_INDEX,
        )? {
        Ok(shape) => return Some(JsObject::from_shape_and_data(shape, OrdinaryObject).upcast()),
        Err(prototype) => prototype,
    };
    let this = JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        prototype.clone(),
        OrdinaryObject,
    )
    .upcast();
    context
        .constructor_prototypes()
        .remember_instance_shape(&prototype, this.borrow().shape());
    Some(this)
}

/// Construct an instance of this object with the specified arguments.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-ecmascript-function-objects-construct-argumentslist-newtarget>
fn function_construct(
    this_function_object: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    if let Err(mut error) = context.check_runtime_limits() {
        context.capture_error_backtrace(&mut error);
        return Err(error);
    }

    // SAFETY: `function_construct` is only reachable via the `__construct__`
    // vtable entry installed by `OrdinaryFunction::internal_methods` (which
    // gates this behind `has_prototype_property` → constructor methods),
    // so the inner data is guaranteed to be an `OrdinaryFunction`.
    let function = unsafe { this_function_object.downcast_ref_unchecked::<OrdinaryFunction>() };
    let realm = function.realm().clone();

    debug_assert!(
        function.is_ordinary(),
        "only ordinary functions can be constructed"
    );

    let code = function.code.clone();
    let environments = function.environments.clone();
    let script_or_module = function.script_or_module.clone();
    let has_instance_elements =
        function.private_brand().is_some() || !function.get_fields().is_empty();
    drop(function);

    let code = if code.is_lazy() {
        OrdinaryFunction::compile(this_function_object, context)
    } else {
        code
    };

    let env_fp = environments.len() as u32;

    let new_target = context.vm.stack.pop();

    let this = if code.is_derived_constructor() {
        None
    } else {
        // If the prototype of the constructor is not an object, then use the default object
        // prototype as prototype for the new object
        // see <https://tc39.es/ecma262/#sec-ordinarycreatefromconstructor>
        // see <https://tc39.es/ecma262/#sec-getprototypefromconstructor>
        let this = construct_receiver(&new_target, context)?;

        if has_instance_elements {
            this.initialize_instance_elements(this_function_object, context)?;
        }

        Some(this)
    };

    let mut frame = CallFrame::new(code, script_or_module, environments, realm)
        .with_argument_count(argument_count as u32)
        .with_env_fp(env_fp)
        .with_flags(CallFrameFlags::CONSTRUCT);

    // We push the `this` below so we can mark this function as having the this value
    // cached if it's initialized.
    frame
        .flags
        .set(CallFrameFlags::THIS_VALUE_CACHED, this.is_some());

    #[cfg(feature = "native-backtrace")]
    {
        let native_source_info = context.native_source_info();
        let depth = context.vm.frames.len();
        context
            .vm
            .shadow_stack
            .patch_last_native(depth, native_source_info);
    }

    if frame.code_block().argument_prologue_end != 0
        && !cfg!(feature = "trace")
        && !context.collects_jit_feedback()
        && !context.requires_execution_checkpoints()
    {
        context.vm.push_frame_reusing_arguments(frame);
    } else {
        context.vm.push_frame(frame);
    }

    let mut last_env = 0;

    let has_binding_identifier = context.vm.frame().code_block().has_binding_identifier();
    let has_function_scope = context.vm.frame().code_block().has_function_scope();

    if has_binding_identifier {
        let (environments, global) = context.vm.frame_mut().environments_and_global_mut();
        let index = environments.push_lexical(1, global);
        environments.put_lexical_value(
            BindingLocatorScope::Stack(index),
            0,
            this_function_object.clone().into(),
            global,
        );
        last_env += 1;
    }

    if has_function_scope {
        let code_block = context.vm.frame().code_block();
        let scope = code_block.constant_scope(last_env);
        let declares_variables = code_block.has_sloppy_direct_eval();
        let (environments, global) = context.vm.frame_mut().environments_and_global_mut();
        environments.push_function(
            scope,
            FunctionSlots::new(
                this.clone().map_or(ThisBindingStatus::Uninitialized, |o| {
                    ThisBindingStatus::Initialized(o.into())
                }),
                this_function_object.clone(),
                Some(
                    new_target
                        .as_object()
                        .js_expect("new.target should be an object")?
                        .clone(),
                ),
            ),
            declares_variables,
            global,
        );
    }

    let context = context.context();
    context.vm.stack.set_this(
        context.vm.frames.last().js_expect("frame must exist")?,
        this.map(JsValue::new).unwrap_or_default(),
    );

    Ok(CallValue::Ready)
}

/// Legacy sloppy-mode reflection for `Function.prototype.caller` and `Function.prototype.arguments`.
///
/// Keeps `Function.prototype.caller` and `Function.prototype.arguments` as `%ThrowTypeError%`
/// accessors (preserving all ECMA-262 descriptor and invariant checks) while returning the legacy
/// `caller` / `arguments` values when accessed on an ordinary non-strict, non-arrow, non-method,
/// non-async, non-generator, non-class function through `Function.prototype`.
pub(crate) fn try_legacy_function_property_get(
    holder: &JsObject,
    key: &PropertyKey,
    getter: &JsValue,
    receiver: &JsValue,
    context: &mut crate::object::internal_methods::InternalMethodPropertyContext<'_>,
) -> Option<JsResult<JsValue>> {
    use crate::object::shape::slot::SlotAttributes;
    use boa_macros::js_str;

    let PropertyKey::String(key_str) = key else {
        return None;
    };
    let is_caller = *key_str == js_str!("caller");
    let is_arguments = !is_caller && *key_str == js_str!("arguments");
    if !is_caller && !is_arguments {
        return None;
    }

    let getter_obj = getter.as_object()?;
    let current_thrower = context.intrinsics().objects().throw_type_error();
    let recv_realm_if_eligible = receiver.as_object().and_then(|recv_obj| {
        let func = recv_obj.downcast_ref::<OrdinaryFunction>()?;
        let code = func.codeblock();
        let eligible = code.has_prototype_property()
            && !code.strict()
            && !code.is_class_constructor()
            && !code.is_async()
            && !code.is_generator();
        eligible.then(|| func.realm().clone())
    });

    let is_thrower = JsObject::equals(&getter_obj, &current_thrower)
        || recv_realm_if_eligible.as_ref().is_some_and(|realm| {
            JsObject::equals(
                &getter_obj,
                &realm.intrinsics().objects().throw_type_error(),
            )
        });
    if !is_thrower {
        return None;
    }

    // Never cache `Function.prototype`'s `caller`/`arguments` getter in inline caches so
    // polymorphic sites mixing strict and sloppy functions always re-check eligibility.
    context.slot().attributes |= SlotAttributes::NOT_CACHEABLE;

    let recv_realm = recv_realm_if_eligible?;
    let is_func_proto = JsObject::equals(
        holder,
        &context.intrinsics().constructors().function().prototype(),
    ) || JsObject::equals(
        holder,
        &recv_realm
            .intrinsics()
            .constructors()
            .function()
            .prototype(),
    );
    if !is_func_proto {
        return None;
    }

    let recv_obj = receiver.as_object()?;
    if is_caller {
        Some(Ok(legacy_function_caller(&recv_obj, &recv_realm, context)))
    } else {
        Some(Ok(legacy_function_arguments(&recv_obj, context)))
    }
}

fn legacy_function_caller(
    target_fn: &JsObject,
    target_realm: &Realm,
    context: &Context,
) -> JsValue {
    let mut frames = context.vm.frames.iter().rev();

    // Find the most recent (innermost) active invocation of `target_fn`.
    let mut found = false;
    for frame in &mut frames {
        if let Some(func_obj) = context.vm.stack.get_function(frame)
            && JsObject::equals(&func_obj, target_fn)
        {
            found = true;
            break;
        }
    }
    if !found {
        return JsValue::null();
    }

    // Inspect the caller frame directly below `target_fn`, skipping `eval` frames.
    for caller_frame in frames {
        if caller_frame.code_block.is_eval() {
            continue;
        }
        let Some(caller_obj) = context.vm.stack.get_function(caller_frame) else {
            return JsValue::null();
        };
        let Some(caller_func) = caller_obj.downcast_ref::<OrdinaryFunction>() else {
            return JsValue::null();
        };
        let caller_code = caller_func.codeblock();
        if caller_code.strict()
            || caller_code.is_async()
            || caller_code.is_generator()
            || caller_code.is_class_constructor()
            || *caller_func.realm() != *target_realm
        {
            return JsValue::null();
        }
        drop(caller_func);
        return caller_obj.into();
    }

    JsValue::null()
}

fn legacy_function_arguments(target_fn: &JsObject, context: &mut Context) -> JsValue {
    let args_vec = {
        let mut matched_args = None;
        for frame in context.vm.frames.iter().rev() {
            if let Some(func_obj) = context.vm.stack.get_function(frame)
                && JsObject::equals(&func_obj, target_fn)
            {
                matched_args = Some(context.vm.stack.get_arguments(frame).to_vec());
                break;
            }
        }
        matched_args
    };

    match args_vec {
        Some(args) => arguments::UnmappedArguments::new_legacy(target_fn, &args, context).into(),
        None => JsValue::null(),
    }
}

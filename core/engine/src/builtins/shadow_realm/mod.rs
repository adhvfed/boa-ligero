//! Boa's implementation of ECMAScript's `ShadowRealm` built-in object.
//!
//! More information:
//!  - [TC39 ShadowRealm specification][spec]
//!
//! [spec]: https://tc39.es/proposal-shadowrealm/

use std::{cell::RefCell, mem::MaybeUninit};

use boa_ast::{
    operations::{ContainsSymbol, contains},
    scope::Scope,
};
use boa_gc::{Finalize, Gc, Trace};
use boa_parser::{Parser, Source};
use dynify::Dynify;

use crate::{
    Context, JsArgs, JsData, JsError, JsExpect, JsNativeError, JsObject, JsResult, JsString,
    JsSymbol, JsValue, NativeFunction, SpannedSourceText,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject, Promise,
        function::{BoundFunction, OrdinaryFunction},
        promise::PromiseCapability,
        proxy::Proxy,
        set_default_global_bindings,
    },
    bytecompiler::{ByteCompiler, prepare_eval_declaration_instantiation},
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    job::NativeAsyncJob,
    js_string,
    module::{Module, ModuleRequest, Referrer},
    native_function::NativeFunctionObject,
    object::{
        FunctionObjectBuilder,
        internal_methods::{
            CallValue, InternalMethodCallContext, InternalObjectMethods, ORDINARY_INTERNAL_METHODS,
            get_prototype_from_constructor,
        },
    },
    property::{Attribute, PropertyDescriptor},
    realm::Realm,
    spanned_source_text::SourceText,
    value::IntegerOrInfinity,
    vm::{CallFrame, CallFrameFlags, source_info::SourcePath},
};

/// Internal data of a `ShadowRealm` object (`[[ShadowRealm]]`).
#[derive(Debug, Clone, Trace, Finalize, JsData)]
pub struct ShadowRealm {
    realm: Realm,
}

impl IntrinsicObject for ShadowRealm {
    fn init(realm: &Realm) {
        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .method(Self::evaluate, js_string!("evaluate"), 1)
            .method(Self::import_value, js_string!("importValue"), 2)
            .property(
                JsSymbol::to_string_tag(),
                Self::NAME,
                Attribute::NON_ENUMERABLE | Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for ShadowRealm {
    const NAME: JsString = js_string!("ShadowRealm");
}

impl BuiltInConstructor for ShadowRealm {
    const CONSTRUCTOR_ARGUMENTS: usize = 0;
    const PROTOTYPE_STORAGE_SLOTS: usize = 3;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::shadow_realm;

    /// `ShadowRealm ( )`
    ///
    /// [spec]: https://tc39.es/proposal-shadowrealm/#sec-shadowrealm-constructor
    fn constructor(
        new_target: &JsValue,
        _: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. If NewTarget is undefined, throw a TypeError exception.
        if new_target.is_undefined() {
            return Err(JsNativeError::typ()
                .with_message("ShadowRealm constructor requires 'new'")
                .into());
        }

        // 2. Let O be ? OrdinaryCreateFromConstructor(NewTarget, "%ShadowRealm.prototype%", « [[ShadowRealm]] »).
        let proto = get_prototype_from_constructor(
            new_target,
            StandardConstructors::shadow_realm,
            context,
        )?;

        // 3. Let realmRec be CreateRealm().
        // 10. Perform ? SetRealmGlobalObject(realmRec, undefined, undefined).
        let realm = Realm::create_shadow_realm(context.root_shape())?;

        // 11. Perform ? SetDefaultGlobalBindings(realmRec).
        {
            let prev_realm = context.enter_realm(realm.clone());
            let mut guarded = context.guard(move |ctx| {
                ctx.enter_realm(prev_realm);
            });
            set_default_global_bindings(&mut guarded)?;
        }

        // 12. Perform ? HostInitializeShadowRealm(realmRec, innerContext, O).
        // Default host implementation is a no-op returning NormalCompletion(unused).

        // 13. Return O.
        Ok(JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            proto,
            Self { realm },
        )
        .upcast()
        .into())
    }
}

impl ShadowRealm {
    /// Returns the underlying [`Realm`] owned by this `ShadowRealm`.
    #[must_use]
    pub const fn realm(&self) -> &Realm {
        &self.realm
    }

    /// `ValidateShadowRealmObject ( O )`
    fn validate(this: &JsValue) -> JsResult<JsObject<Self>> {
        this.as_object()
            .and_then(|obj| obj.downcast::<Self>().ok())
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message("ShadowRealm method called on incompatible receiver")
                    .into()
            })
    }

    /// `ShadowRealm.prototype.evaluate ( sourceText )`
    ///
    /// [spec]: https://tc39.es/proposal-shadowrealm/#sec-shadowrealm.prototype.evaluate
    fn evaluate(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let O be the this value.
        // 2. Perform ? ValidateShadowRealmObject(O).
        let shadow_realm = Self::validate(this)?;

        // 3. If sourceText is not a String, throw a TypeError exception.
        let Some(source_text) = args.get_or_undefined(0).as_string() else {
            return Err(JsNativeError::typ()
                .with_message("ShadowRealm.prototype.evaluate requires a string argument")
                .into());
        };

        // 4. Let callerRealm be the current Realm Record.
        let caller_realm = context.realm().clone();

        // 5. Let evalRealm be O.[[ShadowRealm]].
        let eval_realm = shadow_realm.borrow().data().realm.clone();

        // 6. Return ? PerformShadowRealmEval(sourceText, callerRealm, evalRealm).
        perform_shadow_realm_eval(&source_text, &caller_realm, &eval_realm, context)
    }

    /// `ShadowRealm.prototype.importValue ( specifier, exportName )`
    ///
    /// [spec]: https://tc39.es/proposal-shadowrealm/#sec-shadowrealm.prototype.importvalue
    fn import_value(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let O be the this value.
        // 2. Perform ? ValidateShadowRealmObject(O).
        let shadow_realm = Self::validate(this)?;

        // 3. Let specifierString be ? ToString(specifier).
        let specifier_string = args.get_or_undefined(0).to_string(context)?;

        // 4. If exportName is not a String, throw a TypeError exception.
        let Some(export_name) = args.get_or_undefined(1).as_string() else {
            return Err(JsNativeError::typ()
                .with_message("ShadowRealm.prototype.importValue exportName must be a string")
                .into());
        };

        // 5. Let callerRealm be the current Realm Record.
        let caller_realm = context.realm().clone();

        // 6. Let evalRealm be O.[[ShadowRealm]].
        let eval_realm = shadow_realm.borrow().data().realm.clone();

        // 7. Return ShadowRealmImportValue(specifierString, exportName, callerRealm, evalRealm).
        Ok(shadow_realm_import_value(
            specifier_string,
            export_name,
            &caller_realm,
            &eval_realm,
            context,
        ))
    }
}

/// Parses `source_text` as a non-strict `Script` for `PerformShadowRealmEval`.
///
/// Kept `#[inline(never)]` so the large parser frame is not held across nested execution.
#[inline(never)]
fn parse_shadow_realm_script(
    source_text: &JsString,
    context: &mut Context,
) -> JsResult<(boa_ast::Script, boa_ast::SourceText)> {
    let utf16 = source_text.to_vec();
    let mut parser = Parser::new(Source::from_utf16(&utf16));
    parser.set_identifier(context.next_parser_identifier());
    Ok(parser.parse_eval(false, &mut context.interner_mut())?)
}

/// `PerformShadowRealmEval ( sourceText, callerRealm, evalRealm )`
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-performshadowrealmeval
fn perform_shadow_realm_eval(
    source_text: &JsString,
    caller_realm: &Realm,
    eval_realm: &Realm,
    context: &mut Context,
) -> JsResult<JsValue> {
    enum EvalOutcome {
        Ok(JsValue),
        SyntaxErr(JsError),
        RuntimeErr,
    }

    // Check native/VM nesting limits before evaluating.
    context.check_runtime_limits()?;

    // 2. Perform ? HostEnsureCanCompileStrings(evalRealm, « », sourceText, false).
    context.host_hooks().ensure_can_compile_strings(
        eval_realm.clone(),
        &[],
        source_text,
        false,
        context,
    )?;

    // 3.a-b. ParseText(StringToCodePoints(sourceText), Script) -> SyntaxError in callerRealm.
    let (mut body, source) = parse_shadow_realm_script(source_text, context)?;

    if contains(&body, ContainsSymbol::NewTarget) {
        return Err(JsNativeError::syntax()
            .with_message("invalid `new.target` expression inside ShadowRealm.prototype.evaluate")
            .into());
    }
    if contains(&body, ContainsSymbol::SuperProperty) {
        return Err(JsNativeError::syntax()
            .with_message("invalid `super` reference inside ShadowRealm.prototype.evaluate")
            .into());
    }
    if contains(&body, ContainsSymbol::SuperCall) {
        return Err(JsNativeError::syntax()
            .with_message("invalid `super` call inside ShadowRealm.prototype.evaluate")
            .into());
    }

    // 3.c. If script does not contain ScriptBody, return undefined.
    if body.statements().is_empty() {
        return Ok(JsValue::undefined());
    }

    let strict = body.strict();

    let outcome = {
        let prev_realm = context.enter_realm(eval_realm.clone());
        let saved_envs = context.vm.frame_mut().environments_mut().pop_to_global();
        let mut ctx = context.guard(move |ctx| {
            let envs = ctx.vm.frame_mut().environments_mut();
            envs.truncate(0);
            envs.restore_from_saved(saved_envs);
            ctx.enter_realm(prev_realm);
        });

        let var_environment = eval_realm.environment().clone();
        let mut variable_scope = eval_realm.scope().clone();
        let this_scope = variable_scope.clone();
        let lexical_scope = Scope::new(variable_scope.clone(), strict);

        let mut annex_b_function_names = Vec::new();
        if let Err(err) = prepare_eval_declaration_instantiation(
            &mut annex_b_function_names,
            &body,
            strict,
            if strict {
                &lexical_scope
            } else {
                &variable_scope
            },
            &lexical_scope,
            &mut ctx,
        ) {
            EvalOutcome::SyntaxErr(err)
        } else {
            let source_text_obj = SourceText::new(source);
            let spanned_source_text = SpannedSourceText::new_source_only(source_text_obj);

            let interner = ctx.interner();
            let mut compiler = ByteCompiler::new(
                js_string!("<eval>"),
                strict,
                false,
                variable_scope.clone(),
                lexical_scope.clone(),
                false,
                false,
                &interner,
                false,
                spanned_source_text,
                SourcePath::Eval,
            );
            compiler.current_open_environments_count += 1;

            if strict {
                variable_scope = lexical_scope.clone();
                compiler.variable_scope = lexical_scope.clone();
            }

            #[cfg(feature = "annex-b")]
            {
                compiler
                    .annex_b_function_names
                    .clone_from(&annex_b_function_names);
            }

            let analyze_res = body
                .analyze_scope_eval(
                    strict,
                    &variable_scope,
                    &lexical_scope,
                    &this_scope,
                    &annex_b_function_names,
                    compiler.interner(),
                )
                .map_err(|e| JsNativeError::syntax().with_message(e).into());

            match analyze_res {
                Err(err) => {
                    drop(compiler);
                    drop(interner);
                    EvalOutcome::SyntaxErr(err)
                }
                Ok(bindings) => {
                    compiler.eval_declaration_instantiation(
                        &body,
                        strict,
                        &variable_scope,
                        bindings,
                    );
                    compiler.compile_statement_list(body.statements(), true, false);
                    let code_block = Gc::new(compiler.finish());
                    drop(interner);

                    if !strict {
                        var_environment.extend_from_compile();
                    }

                    let env_fp = ctx.vm.frame().environments.len() as u32;
                    let environments = ctx.vm.frame().environments.clone();
                    let this = eval_realm.global_this().clone().into();
                    ctx.vm.push_frame_with_stack(
                        CallFrame::new(code_block.clone(), None, environments, eval_realm.clone())
                            .with_env_fp(env_fp)
                            .with_flags(CallFrameFlags::EXIT_EARLY),
                        this,
                        JsValue::null(),
                    );

                    eval_realm.resize_global_env();

                    {
                        let (environments, global) =
                            ctx.vm.frame_mut().environments_and_global_mut();
                        environments.push_lexical(lexical_scope.num_bindings_non_local(), global);
                    }

                    if ctx.eval_declaration_instantiation(&code_block).is_err() {
                        ctx.vm.pop_frame();
                        EvalOutcome::RuntimeErr
                    } else {
                        let record = ctx.run_nested();
                        ctx.vm.pop_frame();
                        match record.consume() {
                            Ok(val) => EvalOutcome::Ok(val),
                            Err(_) => EvalOutcome::RuntimeErr,
                        }
                    }
                }
            }
        }
    };

    // Guard has restored `caller_realm` and caller environments.
    match outcome {
        EvalOutcome::Ok(val) => get_wrapped_value(caller_realm, &val, context),
        EvalOutcome::SyntaxErr(err) => Err(err),
        EvalOutcome::RuntimeErr => Err(JsNativeError::typ()
            .with_message("ShadowRealm.prototype.evaluate threw an exception")
            .into()),
    }
}

/// `ShadowRealmImportValue ( specifierString, exportNameString, callerRealm, evalRealm )`
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-shadowrealmimportvalue
fn shadow_realm_import_value(
    specifier_string: JsString,
    export_name_string: JsString,
    caller_realm: &Realm,
    eval_realm: &Realm,
    context: &mut Context,
) -> JsValue {
    // 1. Let innerCapability be ! NewPromiseCapability(%Promise%) in evalRealm.
    let inner_cap = {
        let prev_realm = context.enter_realm(eval_realm.clone());
        let mut ctx = context.guard(move |ctx| {
            ctx.enter_realm(prev_realm);
        });

        let inner_cap = PromiseCapability::new(
            &eval_realm
                .intrinsics()
                .constructors()
                .promise()
                .constructor(),
            &mut ctx,
        )
        .expect("operation cannot fail for the %Promise% intrinsic");

        let referrer = Referrer::Realm(eval_realm.clone());
        let request = ModuleRequest::new(specifier_string, Box::new([]));
        let module_loader = ctx.module_loader();
        let detached = module_loader.clone().load_imported_module_job(
            referrer.clone(),
            request.clone(),
            &mut ctx,
        );
        let cap_for_job = inner_cap.clone();
        let realm_for_job = eval_realm.clone();
        let job = if let Some(job) = detached {
            NativeAsyncJob::from_future_with_realm(
                job,
                move |completion, context| {
                    let completion = completion.call(context);
                    continue_shadow_realm_import(&cap_for_job, completion, context)?;
                    Ok(JsValue::undefined())
                },
                realm_for_job,
            )
        } else {
            NativeAsyncJob::with_realm(
                async move |context| {
                    load_shadow_realm_import(referrer, request, cap_for_job, context).await?;
                    Ok(JsValue::undefined())
                },
                realm_for_job,
            )
        };
        ctx.enqueue_job(job.into());

        inner_cap
    };

    // 2. Create ExportGetter in callerRealm.
    let on_fulfilled = FunctionObjectBuilder::new(
        caller_realm,
        NativeFunction::from_copy_closure_with_captures(
            |_, args, (export_name, caller_realm), context| {
                let Some(exports) = args.get_or_undefined(0).as_object() else {
                    return Err(JsNativeError::typ()
                        .with_message("ShadowRealm.prototype.importValue expected module namespace")
                        .into());
                };
                let has_own = exports.has_own_property(export_name.clone(), context)?;
                if !has_own {
                    return Err(JsNativeError::typ()
                        .with_message("export not found in ShadowRealm module")
                        .into());
                }
                let value = exports.get(export_name.clone(), context)?;
                get_wrapped_value(caller_realm, &value, context)
            },
            (export_name_string, caller_realm.clone()),
        ),
    )
    .length(1)
    .build();

    // 3. Let promiseCapability be ! NewPromiseCapability(%Promise%) in callerRealm.
    let outer_cap = PromiseCapability::new(
        &caller_realm
            .intrinsics()
            .constructors()
            .promise()
            .constructor(),
        context,
    )
    .expect("operation cannot fail for the %Promise% intrinsic");

    // 4. Return ! PerformPromiseThen(innerCapability.[[Promise]], onFulfilled, callerRealm.[[Intrinsics]].[[%ThrowTypeError%]], promiseCapability).
    let on_rejected = caller_realm.intrinsics().objects().throw_type_error();
    let inner_promise = inner_cap
        .promise()
        .clone()
        .downcast::<Promise>()
        .expect("inner capability promise must be a Promise");
    Promise::perform_promise_then(
        &inner_promise,
        Some(on_fulfilled),
        Some(on_rejected),
        Some(outer_cap.clone()),
        context,
    );

    outer_cap.promise().clone().into()
}

async fn load_shadow_realm_import(
    referrer: Referrer,
    request: ModuleRequest,
    cap: PromiseCapability,
    context: &RefCell<&mut Context>,
) -> JsResult<()> {
    let loader = context.borrow().module_loader();
    let fut = loader.load_imported_module(referrer, request, context);
    let mut stack = [MaybeUninit::<u8>::uninit(); 16];
    let mut heap = Vec::<MaybeUninit<u8>>::new();
    let completion = fut.init2(&mut stack, &mut heap).await;

    continue_shadow_realm_import(&cap, completion, &mut context.borrow_mut())
}

fn continue_shadow_realm_import(
    cap: &PromiseCapability,
    completion: JsResult<Module>,
    context: &mut Context,
) -> JsResult<()> {
    let module = match completion {
        Err(err) => {
            let err = err.into_opaque(context)?;
            cap.reject()
                .call(&JsValue::undefined(), &[err], context)
                .expect("default `reject` function cannot throw");
            return Ok(());
        }
        Ok(m) => m,
    };

    let load = module.load(context);

    let on_rejected = FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, args, cap, context| {
                cap.reject()
                    .call(&JsValue::undefined(), args, context)
                    .expect("default `reject` function cannot throw");
                Ok(JsValue::undefined())
            },
            cap.clone(),
        ),
    )
    .build();

    let link_evaluate = FunctionObjectBuilder::new(
        context.realm(),
        NativeFunction::from_copy_closure_with_captures(
            |_, _, (module, cap, on_rejected), context| {
                if let Err(e) = module.link(context) {
                    let e = e.into_opaque(context)?;
                    cap.reject()
                        .call(&JsValue::undefined(), &[e], context)
                        .expect("default `reject` function cannot throw");
                    return Ok(JsValue::undefined());
                }

                let fulfill = FunctionObjectBuilder::new(
                    context.realm(),
                    NativeFunction::from_copy_closure_with_captures(
                        |_, _, (module, cap), context| {
                            let namespace = module.namespace(context);
                            cap.resolve()
                                .call(&JsValue::undefined(), &[namespace.into()], context)
                                .expect("default `resolve` function cannot throw");
                            Ok(JsValue::undefined())
                        },
                        (module.clone(), cap.clone()),
                    ),
                )
                .build();

                let eval = match module.evaluate(context) {
                    Ok(p) => p,
                    Err(e) => {
                        let e = e.into_opaque(context)?;
                        cap.reject()
                            .call(&JsValue::undefined(), &[e], context)
                            .expect("default `reject` function cannot throw");
                        return Ok(JsValue::undefined());
                    }
                };
                Promise::perform_promise_then(
                    &eval,
                    Some(fulfill),
                    Some(on_rejected.clone()),
                    None,
                    context,
                );
                Ok(JsValue::undefined())
            },
            (module, cap.clone(), on_rejected.clone()),
        ),
    )
    .build();

    Promise::perform_promise_then(&load, Some(link_evaluate), Some(on_rejected), None, context);
    Ok(())
}

/// Wrapped Function Exotic Object (`[[WrappedTargetFunction]]`, `[[Realm]]`).
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-wrapped-function-exotic-objects
#[derive(Debug, Trace, Finalize)]
pub struct WrappedFunction {
    target_function: JsObject,
    realm: Realm,
}

pub(crate) static WRAPPED_FUNCTION_METHODS: InternalObjectMethods = InternalObjectMethods {
    __call__: wrapped_function_exotic_call,
    tag: crate::object::internal_methods::VTABLE_TAG_WRAPPED_FUNCTION,
    ..ORDINARY_INTERNAL_METHODS
};

impl JsData for WrappedFunction {
    fn internal_methods(&self) -> &'static InternalObjectMethods {
        &WRAPPED_FUNCTION_METHODS
    }
}

impl WrappedFunction {
    /// Returns the target function (`[[WrappedTargetFunction]]`).
    #[must_use]
    pub const fn target_function(&self) -> &JsObject {
        &self.target_function
    }

    /// Returns the creation realm (`[[Realm]]`).
    #[must_use]
    pub const fn realm(&self) -> &Realm {
        &self.realm
    }
}

/// `GetFunctionRealm ( obj )` including `WrappedFunction` exotic objects.
fn get_function_realm_with_wrapped(obj: &JsObject, context: &mut Context) -> JsResult<Realm> {
    let mut current = obj.clone();
    loop {
        if let Some(wrapped) = current.downcast_ref::<WrappedFunction>() {
            return Ok(wrapped.realm().clone());
        }
        if let Some(fun) = current.downcast_ref::<OrdinaryFunction>() {
            return Ok(fun.realm().clone());
        }
        if let Some(f) = current.downcast_ref::<NativeFunctionObject>() {
            return Ok(f.realm.clone().unwrap_or_else(|| context.realm().clone()));
        }

        let next = if let Some(bound) = current.downcast_ref::<BoundFunction>() {
            bound.target_function().clone()
        } else if let Some(proxy) = current.downcast_ref::<Proxy>() {
            let (fun, _) = proxy.try_data()?;
            fun
        } else {
            return Ok(context.realm().clone());
        };
        current = next;
    }
}

/// `GetWrappedValue ( callerRealm, value )`
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-getwrappedvalue
pub(crate) fn get_wrapped_value(
    caller_realm: &Realm,
    value: &JsValue,
    context: &mut Context,
) -> JsResult<JsValue> {
    // 1. If value is an Object, then
    if let Some(obj) = value.as_object() {
        // a. If IsCallable(value) is false, throw a TypeError exception.
        if !obj.is_callable() {
            return Err(JsNativeError::typ()
                .with_message("non-callable object cannot cross ShadowRealm boundary")
                .into());
        }
        // b. Return ? WrappedFunctionCreate(callerRealm, value).
        return wrapped_function_create(caller_realm, &obj, context).map(Into::into);
    }

    // 2. Return value.
    Ok(value.clone())
}

/// `WrappedFunctionCreate ( callerRealm, Target )`
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-wrappedfunctioncreate
fn wrapped_function_create(
    caller_realm: &Realm,
    target: &JsObject,
    context: &mut Context,
) -> JsResult<JsObject> {
    // 1-6. Create wrapped function exotic object with [[Prototype]] = callerRealm.%Function.prototype%.
    let proto = caller_realm
        .intrinsics()
        .constructors()
        .function()
        .prototype();
    let wrapped = JsObject::from_proto_and_data_with_shared_shape(
        context.root_shape(),
        proto,
        WrappedFunction {
            target_function: target.clone(),
            realm: caller_realm.clone(),
        },
    )
    .upcast();

    // 7. Let result be Completion(CopyNameAndLength(wrapped, Target)).
    // 8. If result is an Abrupt Completion, throw a TypeError exception.
    if copy_name_and_length(&wrapped, target, context).is_err() {
        return Err(JsNativeError::typ()
            .with_message("failed to copy name and length for WrappedFunction")
            .into());
    }

    // 9. Return wrapped.
    Ok(wrapped)
}

/// `CopyNameAndLength ( F, Target [ , prefix [ , argCount ] ] )`
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-copynameandlength
fn copy_name_and_length(f: &JsObject, target: &JsObject, context: &mut Context) -> JsResult<()> {
    // 2. Let L be 0.
    let mut l: f64 = 0.0;

    // 3. Let targetHasLength be ? HasOwnProperty(Target, "length").
    let target_has_length = target.has_own_property(js_string!("length"), context)?;

    // 4. If targetHasLength is true, then
    if target_has_length {
        // a. Let targetLen be ? Get(Target, "length").
        let target_len = target.get(js_string!("length"), context)?;

        // b. If targetLen is a Number, then
        if let Some(len_num) = target_len.as_number() {
            if len_num == f64::INFINITY {
                l = f64::INFINITY;
            } else if len_num == f64::NEG_INFINITY {
                l = 0.0;
            } else {
                let target_len_as_int = target_len.to_integer_or_infinity(context)?;
                l = match target_len_as_int {
                    IntegerOrInfinity::Integer(i) => (i.max(0)) as f64,
                    IntegerOrInfinity::PositiveInfinity => f64::INFINITY,
                    IntegerOrInfinity::NegativeInfinity => 0.0,
                };
            }
        }
    }

    // 5. Perform ! SetFunctionLength(F, L).
    let length_value = if l == 0.0 {
        JsValue::new(0)
    } else {
        JsValue::new(l)
    };
    f.define_property_or_throw(
        js_string!("length"),
        PropertyDescriptor::builder()
            .value(length_value)
            .writable(false)
            .enumerable(false)
            .configurable(true),
        context,
    )?;

    // 6. Let targetName be ? Get(Target, "name").
    let target_name = target.get(js_string!("name"), context)?;

    // 7. If targetName is not a String, set targetName to the empty String.
    let target_name = target_name.as_string().unwrap_or_default();

    // 8. Perform ! SetFunctionName(F, targetName, prefix).
    f.define_property_or_throw(
        js_string!("name"),
        PropertyDescriptor::builder()
            .value(target_name)
            .writable(false)
            .enumerable(false)
            .configurable(true),
        context,
    )?;

    Ok(())
}

/// Internal method `[[Call]] ( thisArgument, argumentsList )` for Wrapped Function Exotic Objects.
///
/// [spec]: https://tc39.es/proposal-shadowrealm/#sec-wrapped-function-exotic-objects-call-thisargument-argumentslist
fn wrapped_function_exotic_call(
    obj: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    context.enter_native_nesting()?;
    let result = wrapped_function_exotic_call_unchecked(obj, argument_count, context);
    context.leave_native_nesting();
    result
}

fn wrapped_function_exotic_call_unchecked(
    obj: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    // Pop arguments, callee, and thisArgument from the VM stack.
    let args = context
        .vm
        .stack
        .calling_convention_pop_arguments(argument_count);
    let _func = context.vm.stack.pop();
    let _this_argument = context.vm.stack.pop();

    // 1. Let target be F.[[WrappedTargetFunction]].
    // 2. Assert: IsCallable(target) is true.
    // 3. Let callerRealm be F.[[Realm]].
    let (target, caller_realm) = {
        let wrapped = obj.downcast_ref::<WrappedFunction>().js_expect(
            "wrapped function exotic method should only be callable from wrapped function objects",
        )?;
        (wrapped.target_function().clone(), wrapped.realm().clone())
    };

    // 4. NOTE: Any exception objects produced after this point are associated with callerRealm.
    let prev_realm = context.enter_realm(caller_realm.clone());
    let mut ctx = context.guard(move |ctx| {
        ctx.enter_realm(prev_realm);
    });

    let call_outcome: JsResult<JsValue> = (|| {
        // 5. Let targetRealm be ? GetFunctionRealm(target).
        let target_realm = get_function_realm_with_wrapped(&target, &mut ctx)?;

        // 6. Let wrappedArgs be a new empty List.
        let mut wrapped_args = Vec::with_capacity(args.len());

        // 7. For each element arg of argumentsList, do
        for arg in &args {
            // a. Let wrappedValue be ? GetWrappedValue(targetRealm, arg).
            // b. Append wrappedValue to wrappedArgs.
            wrapped_args.push(get_wrapped_value(&target_realm, arg, &mut ctx)?);
        }

        // 8. Let result be Completion(Call(target, undefined, wrappedArgs)).
        let call_result = target.call(&JsValue::undefined(), &wrapped_args, &mut ctx);

        // 9. If result.[[Type]] is normal, then
        //    a. Return ? GetWrappedValue(callerRealm, result.[[Value]]).
        // 10. Else,
        //    a. Throw a TypeError exception.
        match call_result {
            Ok(value) => get_wrapped_value(&caller_realm, &value, &mut ctx),
            Err(_) => Err(JsNativeError::typ()
                .with_message("wrapped function threw an exception")
                .into()),
        }
    })();

    let return_value = match call_outcome {
        Ok(value) => value,
        Err(err) => {
            // Materialize native errors while `callerRealm` is still active so that
            // exceptions thrown by WrappedFunction.[[Call]] belong to `F.[[Realm]]`.
            let opaque = err.into_opaque(&mut ctx)?;
            return Err(JsError::from_opaque(opaque));
        }
    };

    ctx.vm.stack.push(return_value);
    Ok(CallValue::Complete)
}

#[cfg(test)]
mod tests {
    use crate::{Context, JsValue, Source};

    #[test]
    fn shadow_realm_basic_evaluate_and_wrapped_functions() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                r#"
                const sr = new ShadowRealm();
                const add = sr.evaluate('(a, b) => a + b');
                const sum = add(20, 22);
                const apply = sr.evaluate('(fn, x) => fn(x) * 2');
                const doubled = apply(n => n + 1, 5);
                sum === 42 && doubled === 12
                "#,
            ))
            .unwrap();
        assert_eq!(result, JsValue::new(true));
    }

    #[test]
    fn shadow_realm_gc_lifecycle_stress() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                r#"
                let total = 0;
                for (let i = 0; i < 12; i++) {
                    const r1 = new ShadowRealm();
                    const r2 = new ShadowRealm();
                    const fn1 = r1.evaluate('var x = ' + i + '; (y) => x + y');
                    const bridge = r2.evaluate('(f) => (z) => f(z) + 1');
                    const chained = bridge(fn1);
                    total += chained(10);
                }
                total
                "#,
            ))
            .unwrap();
        // Sum of (i + 10 + 1) for i = 0..12 = 12*11 + 66 = 198
        assert_eq!(result, JsValue::new(198));
    }
}

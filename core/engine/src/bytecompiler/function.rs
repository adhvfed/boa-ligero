use crate::{
    Context, JsString, SpannedSourceText,
    builtins::function::ThisMode,
    bytecompiler::ByteCompiler,
    js_string,
    vm::{
        CodeBlock, CodeBlockFlags,
        source_info::{SourceInfo, SourceMap, SourcePath},
    },
};
use boa_ast::{
    function::{FormalParameterList, FunctionBody},
    operations::{ContainsSymbol, contains},
    scope::{FunctionScopes, Scope},
    scope_analyzer::analyze_late_function,
};
use boa_gc::Gc;
use boa_interner::Interner;
use std::{cell::RefCell, rc::Rc};

/// `FunctionCompiler` is used to compile AST functions to bytecode.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct FunctionCompiler {
    name: JsString,
    generator: bool,
    r#async: bool,
    strict: bool,
    arrow: bool,
    method: bool,
    in_with: bool,
    force_function_scope: bool,
    lazy_functions: Option<Rc<RefCell<Interner>>>,
    name_scope: Option<Scope>,
    spanned_source_text: SpannedSourceText,
    source_path: SourcePath,
}

impl FunctionCompiler {
    /// Create a new `FunctionCompiler`.
    pub(crate) fn new(spanned_source_text: SpannedSourceText) -> Self {
        Self {
            name: js_string!(),
            generator: false,
            r#async: false,
            strict: false,
            arrow: false,
            method: false,
            in_with: false,
            force_function_scope: false,
            lazy_functions: None,
            name_scope: None,
            spanned_source_text,
            source_path: SourcePath::None,
        }
    }

    /// Set the name of the function.
    pub(crate) fn name<N>(mut self, name: N) -> Self
    where
        N: Into<Option<JsString>>,
    {
        let name = name.into();
        if let Some(name) = name {
            self.name = name;
        }
        self
    }

    /// Indicate if the function is an arrow function.
    pub(crate) const fn arrow(mut self, arrow: bool) -> Self {
        self.arrow = arrow;
        self
    }
    /// Indicate if the function is a method function.
    pub(crate) const fn method(mut self, method: bool) -> Self {
        self.method = method;
        self
    }
    /// Indicate if the function is a generator function.
    pub(crate) const fn generator(mut self, generator: bool) -> Self {
        self.generator = generator;
        self
    }

    /// Indicate if the function is an async function.
    pub(crate) const fn r#async(mut self, r#async: bool) -> Self {
        self.r#async = r#async;
        self
    }

    /// Indicate if the function is in a strict context.
    pub(crate) const fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Provide the name scope of the function.
    pub(crate) fn name_scope(mut self, name_scope: Option<Scope>) -> Self {
        self.name_scope = name_scope;
        self
    }

    /// Indicate if the function is in a `with` statement.
    pub(crate) const fn in_with(mut self, in_with: bool) -> Self {
        self.in_with = in_with;
        self
    }

    /// Indicate if the function is in a `with` statement.
    pub(crate) const fn force_function_scope(mut self, force_function_scope: bool) -> Self {
        self.force_function_scope = force_function_scope;
        self
    }

    /// Set source map file path.
    pub(crate) fn source_path(mut self, source_path: SourcePath) -> Self {
        self.source_path = source_path;
        self
    }

    /// Compile the functions nested in this one on their first call, using
    /// the given interner, which must be the one this function compiles with.
    pub(crate) fn lazy_functions(mut self, lazy_functions: Option<Rc<RefCell<Interner>>>) -> Self {
        self.lazy_functions = lazy_functions;
        self
    }

    /// Returns the flags and the `[[ThisMode]]` of the compiled function.
    ///
    /// A function compiled later reports these before it is compiled, so they
    /// depend only on the syntax tree and its scope analysis.
    fn code_block_flags(
        &self,
        body: &FunctionBody,
        scopes: &FunctionScopes,
        contains_direct_eval: bool,
    ) -> (CodeBlockFlags, ThisMode) {
        let mut flags = CodeBlockFlags::empty();
        flags.set(CodeBlockFlags::STRICT, self.strict || body.strict());
        flags.set(CodeBlockFlags::IS_ASYNC, self.r#async);
        flags.set(CodeBlockFlags::IS_GENERATOR, self.generator);
        flags.set(
            CodeBlockFlags::HAS_PROTOTYPE_PROPERTY,
            !self.arrow && !self.method && !self.r#async && !self.generator,
        );

        if let Some(scope) = &self.name_scope
            && !scope.all_bindings_local()
        {
            flags |= CodeBlockFlags::HAS_BINDING_IDENTIFIER;
        }

        if contains_direct_eval || !scopes.function_scope().all_bindings_local() {
            flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
        } else if !self.arrow {
            flags.set(
                CodeBlockFlags::HAS_FUNCTION_SCOPE,
                self.force_function_scope || scopes.requires_function_scope(),
            );
        }

        let this_mode = if self.arrow {
            ThisMode::Lexical
        } else {
            ThisMode::Global
        };

        (flags, this_mode)
    }

    /// Returns a code block that compiles the function on its first call or
    /// construct.
    ///
    /// Most functions in a page's scripts are never called. Until the first
    /// call, the code block holds a shared reference to the function's body
    /// and reports the same name, length, flags and source text as the
    /// compiled function.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile_lazily(
        self,
        parameters: &FormalParameterList,
        body: &FunctionBody,
        variable_environment: Scope,
        lexical_environment: Scope,
        scopes: &FunctionScopes,
        contains_direct_eval: bool,
        interner: Rc<RefCell<Interner>>,
    ) -> Gc<CodeBlock> {
        let (flags, this_mode) = self.code_block_flags(body, scopes, contains_direct_eval);
        let mut code = CodeBlock::new(
            self.name.clone(),
            parameters.length(),
            flags.contains(CodeBlockFlags::STRICT),
        );
        code.flags.set(flags | CodeBlockFlags::LAZY);
        code.this_mode = this_mode;
        code.source_info = SourceInfo::new(
            SourceMap::new(Box::default(), self.source_path.clone()),
            self.name.clone(),
            self.spanned_source_text.clone(),
        );
        *code.lazy_function.borrow_mut() = Some(Box::new(LazyFunction {
            compiler: self,
            parameters: parameters.clone(),
            body: body.clone(),
            variable_environment,
            lexical_environment,
            scopes: scopes.clone(),
            contains_direct_eval,
            interner,
        }));
        Gc::new(code)
    }

    /// Compile a function statement list and it's parameters into bytecode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile(
        mut self,
        parameters: &FormalParameterList,
        body: &FunctionBody,
        variable_environment: Scope,
        lexical_environment: Scope,
        scopes: &FunctionScopes,
        contains_direct_eval: bool,
        interner: &Interner,
    ) -> Gc<CodeBlock> {
        let (flags, this_mode) = self.code_block_flags(body, scopes, contains_direct_eval);
        self.strict = flags.contains(CodeBlockFlags::STRICT);

        let length = parameters.length();

        let mut compiler = ByteCompiler::new(
            self.name,
            self.strict,
            false,
            variable_environment,
            lexical_environment,
            self.r#async,
            self.generator,
            interner,
            self.in_with,
            self.spanned_source_text,
            self.source_path,
        );

        compiler.length = length;
        compiler.lazy_functions = self.lazy_functions;
        compiler.code_block_flags = flags;
        compiler.this_mode = this_mode;

        if flags.contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
            && let Some(scope) = &self.name_scope
        {
            let _ = compiler.push_scope(scope);
        }

        if compiler.code_block_flags.has_function_scope() {
            let _ = compiler.push_scope(scopes.function_scope());
        } else {
            compiler.variable_scope = scopes.function_scope().clone();
            compiler.lexical_scope = scopes.function_scope().clone();
        }

        // Taken from:
        //  - 15.9.3 Runtime Semantics: EvaluateAsyncConciseBody: <https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncconcisebody>
        //  - 15.8.4 Runtime Semantics: EvaluateAsyncFunctionBody: <https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncfunctionbody>
        //
        // Note: In `EvaluateAsyncGeneratorBody` unlike the async non-generator functions we don't handle exceptions thrown by
        // `FunctionDeclarationInstantiation` (so they are propagated).
        //
        // See: 15.6.2 Runtime Semantics: EvaluateAsyncGeneratorBody: https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncgeneratorbody
        if compiler.is_async() && !compiler.is_generator() {
            // 1. Let promiseCapability be ! NewPromiseCapability(%Promise%).
            compiler.bytecode.emit_create_promise_capability();

            // 2. Let declResult be Completion(FunctionDeclarationInstantiation(functionObject, argumentsList)).
            //
            // Note: We push an exception handler so we catch exceptions that are thrown by the
            // `FunctionDeclarationInstantiation` abstract function.
            //
            // Patched in `ByteCompiler::finish()`.
            compiler.async_handler = Some(compiler.push_handler());
        }

        compiler.function_declaration_instantiation(
            body,
            parameters,
            self.arrow,
            self.strict,
            self.generator,
            scopes,
        );

        // Taken from:
        // - 27.6.3.2 AsyncGeneratorStart ( generator, generatorBody ): <https://tc39.es/ecma262/#sec-asyncgeneratorstart>
        //
        // Note: We do handle exceptions thrown by generator body in `AsyncGeneratorStart`.
        if compiler.is_generator() {
            assert!(compiler.async_handler.is_none());

            if compiler.is_async() {
                // Patched in `ByteCompiler::finish()`.
                compiler.async_handler = Some(compiler.push_handler());
            }
        }

        {
            let mut compiler = compiler.position_guard(body);
            compiler.compile_statement_list_with_resources(body.statement_list(), false, false);
        }

        compiler.params = parameters.clone();
        compiler.parameter_scope = scopes.parameter_scope();

        let code = compiler.finish();

        Gc::new(code)
    }
}

/// What compiling a function later needs: the compiler settings, the
/// function's AST, the scopes it was analysed in, and the interner that
/// holds the AST's symbols.
#[derive(Debug, Clone)]
pub(crate) struct LazyFunction {
    compiler: FunctionCompiler,
    parameters: FormalParameterList,
    body: FunctionBody,
    variable_environment: Scope,
    lexical_environment: Scope,
    scopes: FunctionScopes,
    contains_direct_eval: bool,
    interner: Rc<RefCell<Interner>>,
}

impl LazyFunction {
    /// Returns `true` if the parser skipped the body of the function, so
    /// compiling it parses and analyses the body first.
    pub(crate) fn parses_body(&self) -> bool {
        self.body.is_skipped()
    }

    /// Compiles the function.
    ///
    /// A skipped body is parsed from the source text first, then analysed
    /// against the scopes around the function, and optimized like the rest of
    /// the script was, if `context` holds the interner that parsed it.
    ///
    /// # Panics
    ///
    /// Panics if the interner is borrowed, or if a skipped body does not
    /// parse. Before the script ran, its parse validated every skipped body.
    pub(crate) fn compile(self, context: Option<&mut Context>) -> Gc<CodeBlock> {
        let Self {
            mut compiler,
            mut parameters,
            body,
            variable_environment,
            lexical_environment,
            mut scopes,
            mut contains_direct_eval,
            interner,
        } = self;

        let body = match body.skipped() {
            None => body,
            Some(skipped) => {
                let source_text = compiler
                    .spanned_source_text
                    .whole_code_points()
                    .expect("a script with skipped function bodies keeps its source text");
                let mut body = boa_parser::parser::parse_skipped_function_body(
                    source_text,
                    skipped,
                    true,
                    &mut interner.borrow_mut(),
                )
                .expect("the parse of the script validated every skipped function body");

                contains_direct_eval = contains(&parameters, ContainsSymbol::DirectEval)
                    || contains(&body, ContainsSymbol::DirectEval);
                let late = analyze_late_function(
                    skipped.late_analysis(),
                    &mut parameters,
                    &mut body,
                    contains_direct_eval,
                    &interner.borrow(),
                )
                .expect("the scope analysis of a validated function body succeeds");
                scopes = late.scopes;
                compiler.name_scope = late.name_scope;

                if let Some(context) = context
                    && !context.optimizer_options().is_empty()
                    && Rc::ptr_eq(&context.shared_interner(), &interner)
                {
                    context.optimize_statement_list(body.statement_list_mut());
                }
                body
            }
        };

        let interner = interner.borrow();
        compiler.compile(
            &parameters,
            &body,
            variable_environment,
            lexical_environment,
            &scopes,
            contains_direct_eval,
            &interner,
        )
    }
}

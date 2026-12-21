//! Thread-safe, cross-[`Context`] compiled ECMAScript scripts.
//!
//! [`CompiledScript`] holds an AST-free, `Send + Sync + 'static` bytecode
//! snapshot of a shareable script. Embedders can parse and compile static
//! JavaScript once (even on a background thread or inside a `LazyLock`) and
//! instantiate it into any number of [`Context`]s or [`Realm`]s without
//! re-lexing, re-parsing, or re-compiling the source text.

use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use boa_ast::{
    LinearSpan,
    scope::{
        PortableBindingLocator, PortableScopeName, PortableScopeTable, PortableScopeTableBuilder,
        Scope,
    },
};
use boa_gc::Gc;
use boa_interner::Interner;
use boa_parser::{Parser, Source, source::ReadChar};

use crate::{
    Context, JsBigInt, JsNativeError, JsResult, JsValue, Script, SpannedSourceText,
    bigint::RawBigInt,
    builtins::function::ThisMode,
    bytecompiler::ByteCompiler,
    environments::PrivateNameCache,
    js_string,
    optimizer::{Optimizer, OptimizerOptions},
    realm::Realm,
    spanned_source_text::SourceText,
    vm::{
        CodeBlock, CodeBlockFlags, Constant, ElementIC, GlobalFunctionBinding, Handler,
        InlineCache,
        opcode::Bytecode,
        source_info::{SourceInfo, SourceMap, SourcePath},
    },
};

/// A compiled ECMAScript script that can be shared across threads and
/// instantiated into any [`Context`] or [`Realm`] without re-lexing,
/// re-parsing, or re-compiling its source text.
///
/// Like [`Script::parse_shareable`], a [`CompiledScript`] cannot declare
/// top-level `var`, `let`, `const`, `class`, or function bindings, because
/// those bindings belong to a specific realm's global environment. Scripts
/// wrapped in an IIFE (such as `(function () { ... })()`) or expression
/// scripts are shareable and can define properties on `globalThis`.
#[derive(Clone, Debug)]
pub struct CompiledScript {
    inner: Arc<CompiledScriptInner>,
}

// Compile-time guarantee that `CompiledScript` can be shared across threads
// and stored in static caches such as `std::sync::LazyLock`.
const _: fn() = || {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<CompiledScript>();
};

#[derive(Debug)]
struct CompiledScriptInner {
    root: CompiledCodeBlock,
    scopes: PortableScopeTable,
    source_text: SourceText,
    path: Option<Arc<Path>>,
}

#[derive(Debug)]
enum CompiledConstant {
    String(PortableScopeName),
    Function(Box<CompiledCodeBlock>),
    BigInt(RawBigInt),
    Scope(usize),
}

#[derive(Debug)]
struct CompiledCodeBlock {
    flags: CodeBlockFlags,
    length: u32,
    parameter_length: u32,
    argument_prologue_end: u32,
    argument_prologue_instructions: u32,
    register_count: u32,
    this_mode: ThisMode,
    mapped_arguments_binding_indices: Box<[Option<u32>]>,
    bytecode_register_bound: u32,
    bytecode_canonical: Arc<[u8]>,
    bytecode_transfer_image: Option<Arc<[u8]>>,
    constants: Box<[CompiledConstant]>,
    bindings: Box<[PortableBindingLocator]>,
    handlers: Box<[Handler]>,
    strict_ranges: Box<[(u32, u32)]>,
    ic_names: Box<[PortableScopeName]>,
    element_ic_len: usize,
    private_name_cache_names: Box<[u32]>,
    source_map_encoded: Arc<[u8]>,
    function_name: PortableScopeName,
    source_span: Option<LinearSpan>,
    global_lexs: Box<[u32]>,
    global_fns: Box<[GlobalFunctionBinding]>,
    global_vars: Box<[u32]>,
}

impl CompiledScript {
    /// Parses and compiles a shareable script into a thread-safe
    /// [`CompiledScript`] without requiring a [`Context`].
    ///
    /// This can be called from any thread (for example inside a
    /// `std::sync::LazyLock`) to pre-compile static JavaScript bundles once
    /// and instantiate them into fresh [`Context`]s or [`Realm`]s later.
    ///
    /// # Errors
    ///
    /// Returns a `SyntaxError` if `src` fails to parse, or a `TypeError` if
    /// the script declares a top-level `var`, `let`, `const`, `class`, or
    /// function binding.
    pub fn parse<R: ReadChar>(src: Source<'_, R>) -> JsResult<Self> {
        Self::parse_standalone(src, false)
    }

    /// Like [`CompiledScript::parse`], but forces strict mode.
    ///
    /// # Errors
    ///
    /// Returns a `SyntaxError` if `src` fails to parse, or a `TypeError` if
    /// the script declares a top-level binding.
    pub fn parse_strict<R: ReadChar>(src: Source<'_, R>) -> JsResult<Self> {
        Self::parse_standalone(src, true)
    }

    /// Parses, optimizes, and compiles a shareable script using `context`'s
    /// strict-mode setting and AST [`OptimizerOptions`].
    ///
    /// Unlike [`Script::parse_shareable`], the returned [`CompiledScript`] is
    /// completely decoupled from `context`'s GC heap and interner and can be
    /// cloned and sent to other threads and [`Context`]s.
    ///
    /// # Errors
    ///
    /// Returns a `SyntaxError` if `src` fails to parse, or a `TypeError` if
    /// the script declares a top-level binding.
    pub fn compile<R: ReadChar>(src: Source<'_, R>, context: &mut Context) -> JsResult<Self> {
        let path: Option<Arc<Path>> = src.path().map(Arc::from);
        let scope = Scope::new_global();
        let mut interner = Interner::default();
        let mut parser = Parser::new(src);
        parser.set_identifier(crate::context::next_off_thread_parser_identifier());
        if context.is_strict() {
            parser.set_strict();
        }
        let (mut ast, source) = parser.parse_script_with_source(&scope, &mut interner)?;
        ensure_shareable_declarations(&ast)?;

        let optimizer_options = context.optimizer_options();
        if !optimizer_options.is_empty() {
            Optimizer::new(optimizer_options, &mut interner, context).apply(ast.statements_mut());
        }

        let source_text = SourceText::new(source);
        Ok(Self::compile_ast(
            &ast,
            &scope,
            &interner,
            source_text,
            path,
        ))
    }

    fn parse_standalone<R: ReadChar>(src: Source<'_, R>, strict: bool) -> JsResult<Self> {
        let path: Option<Arc<Path>> = src.path().map(Arc::from);
        let scope = Scope::new_global();
        let mut interner = Interner::default();
        let mut parser = Parser::new(src);
        parser.set_identifier(crate::context::next_off_thread_parser_identifier());
        if strict {
            parser.set_strict();
        }
        let (ast, source) = parser.parse_script_with_source(&scope, &mut interner)?;
        ensure_shareable_declarations(&ast)?;

        let source_text = SourceText::new(source);
        Ok(Self::compile_ast(
            &ast,
            &scope,
            &interner,
            source_text,
            path,
        ))
    }

    fn compile_ast(
        ast: &boa_ast::Script,
        scope: &Scope,
        interner: &Interner,
        source_text: SourceText,
        path: Option<Arc<Path>>,
    ) -> Self {
        let spanned_source_text = SpannedSourceText::new_source_only(source_text.clone());
        let source_path = match &path {
            Some(p) => SourcePath::Path(Rc::from(p.as_ref())),
            None => SourcePath::None,
        };

        let mut compiler = ByteCompiler::new(
            js_string!("<main>"),
            ast.strict(),
            false,
            scope.clone(),
            scope.clone(),
            false,
            false,
            interner,
            false,
            spanned_source_text,
            source_path,
        );
        // Compile all nested functions eagerly so the resulting `CompiledScript`
        // holds zero AST nodes and zero `Interner` references.
        compiler.lazy_functions = None;
        compiler.lazy_optimizations = OptimizerOptions::empty();

        compiler.global_declaration_instantiation(ast);
        compiler.compile_statement_list(ast.statements(), true, false);

        let root_cb = compiler.finish();
        let mut scope_builder = PortableScopeTableBuilder::default();
        let root = CompiledCodeBlock::from_codeblock(&root_cb, &mut scope_builder);
        let scopes = scope_builder.finish();

        Self {
            inner: Arc::new(CompiledScriptInner {
                root,
                scopes,
                source_text,
                path,
            }),
        }
    }

    /// Instantiates this compiled script as a [`Script`] bound to `context`'s
    /// active realm.
    ///
    /// The returned [`Script`] is already compiled and shareable across realms
    /// within `context` via [`Script::with_realm`].
    #[must_use]
    pub fn instantiate(&self, context: &Context) -> Script {
        self.instantiate_in_realm(context.realm().clone())
    }

    /// Instantiates this compiled script directly into `realm`.
    #[must_use]
    pub fn instantiate_in_realm(&self, realm: Realm) -> Script {
        if realm.scope().num_bindings() > 0 {
            realm.set_has_late_global_lex();
        }
        let scopes = self.inner.scopes.instantiate();
        let source_path = match &self.inner.path {
            Some(p) => SourcePath::Path(Rc::from(p.as_ref())),
            None => SourcePath::None,
        };
        let root = self
            .inner
            .root
            .instantiate(&scopes, &self.inner.source_text, &source_path);
        let path: Option<PathBuf> = self.inner.path.as_deref().map(Path::to_path_buf);
        Script::from_compiled_codeblock(root, realm, self.inner.source_text.clone(), path)
    }

    /// Convenience helper that instantiates and evaluates this compiled script
    /// in `context`.
    ///
    /// # Errors
    ///
    /// Returns any runtime exception thrown during evaluation.
    pub fn evaluate(&self, context: &mut Context) -> JsResult<JsValue> {
        self.instantiate(context).evaluate(context)
    }
}

fn ensure_shareable_declarations(ast: &boa_ast::Script) -> JsResult<()> {
    let statements = ast.statements();
    if !boa_ast::operations::lexically_declared_names(statements).is_empty()
        || !boa_ast::operations::var_declared_names(statements).is_empty()
        || !boa_ast::operations::annex_b_function_declarations_names(statements).is_empty()
    {
        return Err(JsNativeError::typ()
            .with_message("a shareable script cannot declare global bindings")
            .into());
    }
    Ok(())
}

impl CompiledCodeBlock {
    fn from_codeblock(cb: &CodeBlock, scopes: &mut PortableScopeTableBuilder) -> Self {
        debug_assert!(
            !cb.flags.get().contains(CodeBlockFlags::LAZY),
            "CompiledScript eagerly compiles all nested functions"
        );
        let bytecode = cb.bytecode.snapshot_parts();

        let constants = cb
            .constants
            .iter()
            .map(|c| match c {
                Constant::String(s) => {
                    CompiledConstant::String(PortableScopeName::from_js_string(s))
                }
                Constant::Function(child) => {
                    CompiledConstant::Function(Box::new(Self::from_codeblock(child, scopes)))
                }
                Constant::BigInt(bi) => CompiledConstant::BigInt(bi.as_raw().clone()),
                Constant::Scope(scope) => CompiledConstant::Scope(scopes.intern(scope)),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let bindings = cb
            .bindings
            .iter()
            .map(boa_ast::scope::BindingLocator::to_portable)
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let ic_names = cb
            .ic
            .iter()
            .map(|ic| PortableScopeName::from_js_string(&ic.name))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let private_name_cache_names = cb
            .private_name_caches
            .iter()
            .map(|cache| cache.name)
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let source_info = cb.source_info();

        Self {
            flags: cb.flags.get(),
            length: cb.length,
            parameter_length: cb.parameter_length,
            argument_prologue_end: cb.argument_prologue_end,
            argument_prologue_instructions: cb.argument_prologue_instructions,
            register_count: cb.register_count,
            this_mode: cb.this_mode.clone(),
            mapped_arguments_binding_indices: cb
                .mapped_arguments_binding_indices
                .iter()
                .copied()
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            bytecode_register_bound: bytecode.register_bound,
            bytecode_canonical: bytecode.canonical,
            bytecode_transfer_image: bytecode.transfer_image,
            constants,
            bindings,
            handlers: cb
                .handlers
                .iter()
                .copied()
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            strict_ranges: cb
                .strict_ranges
                .iter()
                .copied()
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            ic_names,
            element_ic_len: cb.element_ic.len(),
            private_name_cache_names,
            source_map_encoded: Arc::clone(source_info.map().encoded()),
            function_name: PortableScopeName::from_js_string(source_info.function_name()),
            source_span: source_info.text_spanned().span(),
            global_lexs: cb.global_lexs.clone(),
            global_fns: cb.global_fns.clone(),
            global_vars: cb.global_vars.clone(),
        }
    }

    fn instantiate(
        &self,
        scopes: &[Scope],
        source_text: &SourceText,
        source_path: &SourcePath,
    ) -> Gc<CodeBlock> {
        let name = self.function_name.to_js_string();
        let mut cb = CodeBlock::new(
            name.clone(),
            self.length,
            self.flags.contains(CodeBlockFlags::STRICT),
        );
        cb.flags.set(self.flags);
        cb.parameter_length = self.parameter_length;
        cb.argument_prologue_end = self.argument_prologue_end;
        cb.argument_prologue_instructions = self.argument_prologue_instructions;
        cb.register_count = self.register_count;
        cb.this_mode = self.this_mode.clone();
        cb.mapped_arguments_binding_indices = self
            .mapped_arguments_binding_indices
            .iter()
            .copied()
            .collect();
        cb.bytecode = Bytecode::from_snapshot_parts(crate::vm::opcode::BytecodeSnapshot {
            register_bound: self.bytecode_register_bound,
            canonical: Arc::clone(&self.bytecode_canonical),
            transfer_image: self.bytecode_transfer_image.clone(),
        });
        cb.constants = self
            .constants
            .iter()
            .map(|c| match c {
                CompiledConstant::String(s) => Constant::String(s.to_js_string()),
                CompiledConstant::Function(child) => {
                    Constant::Function(child.instantiate(scopes, source_text, source_path))
                }
                CompiledConstant::BigInt(raw) => {
                    Constant::BigInt(JsBigInt::from_raw_bigint(raw.clone()))
                }
                CompiledConstant::Scope(idx) => Constant::Scope(scopes[*idx].clone()),
            })
            .collect();
        cb.bindings = self
            .bindings
            .iter()
            .map(PortableBindingLocator::to_locator)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        cb.handlers = self.handlers.iter().copied().collect();
        cb.strict_ranges = self.strict_ranges.iter().copied().collect();
        cb.ic = self
            .ic_names
            .iter()
            .map(|ic_name| InlineCache::new(ic_name.to_js_string()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        cb.element_ic = (0..self.element_ic_len)
            .map(|_| ElementIC::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        cb.private_name_caches = self
            .private_name_cache_names
            .iter()
            .map(|&name_idx| PrivateNameCache::new(name_idx))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        cb.source_info = SourceInfo::new(
            SourceMap::from_encoded(Arc::clone(&self.source_map_encoded), source_path.clone()),
            name,
            SpannedSourceText::new(source_text.clone(), self.source_span),
        );
        cb.global_lexs.clone_from(&self.global_lexs);
        cb.global_fns.clone_from(&self.global_fns);
        cb.global_vars.clone_from(&self.global_vars);

        #[cfg(not(feature = "trace"))]
        cb.initialize_apply_forwarding();

        Gc::new(cb)
    }
}

//! Thread-safe off-thread ECMAScript module parsing.

use std::{
    borrow::Cow,
    cell::RefCell,
    cmp::Ordering,
    fmt,
    hash::BuildHasherDefault,
    path::{Path, PathBuf},
    rc::Rc,
};

use boa_ast::{
    declaration::{
        ExportEntry, ImportAttribute as AstImportAttribute, ImportEntry, ImportKind, ImportName,
        IndirectExportEntry, LocalExportEntry, ReExportImportName,
    },
    expression::ImportPhase,
    operations::{ContainsSymbol, contains},
    scope::Scope,
    visitor::Visitor,
};
use boa_gc::{Gc, GcRefCell};
use boa_interner::{Interner, Sym};
use boa_parser::{Parser, Source, source::ReadChar};
use indexmap::IndexSet;
use rustc_hash::FxHasher;

use crate::{
    Context, HostDefined, JsResult, JsString, realm::Realm, spanned_source_text::SourceText,
};

use super::{
    ImportAttribute, Module, ModuleKind, ModuleRepr, ModuleRequest, source::SourceTextModule,
};

/// Lossless, thread-safe string storage for module specifiers and import
/// attribute keys/values extracted during off-thread parsing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PortableStr {
    Utf8(Box<str>),
    Utf16(Box<[u16]>),
}

impl PortableStr {
    fn from_sym(sym: Sym, interner: &Interner) -> Self {
        let resolved = interner.resolve_expect(sym);
        if let Some(s) = resolved.utf8() {
            Self::Utf8(Box::from(s))
        } else {
            Self::Utf16(Box::from(resolved.utf16()))
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Utf8(s) => Some(s),
            Self::Utf16(_) => None,
        }
    }

    fn to_string_lossy(&self) -> Cow<'_, str> {
        match self {
            Self::Utf8(s) => Cow::Borrowed(s),
            Self::Utf16(u) => Cow::Owned(String::from_utf16_lossy(u)),
        }
    }

    fn to_js_string(&self) -> JsString {
        match self {
            Self::Utf8(s) => JsString::from(s.as_ref()),
            Self::Utf16(u) => JsString::from(u.as_ref()),
        }
    }

    /// Compares two strings in UTF-16 code unit order, matching [`JsString::cmp`].
    fn cmp_utf16(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Utf8(a), Self::Utf8(b)) if a.is_ascii() && b.is_ascii() => a.cmp(b),
            (Self::Utf8(a), Self::Utf8(b)) => a.encode_utf16().cmp(b.encode_utf16()),
            (Self::Utf8(a), Self::Utf16(b)) => a.encode_utf16().cmp(b.iter().copied()),
            (Self::Utf16(a), Self::Utf8(b)) => a.iter().copied().cmp(b.encode_utf16()),
            (Self::Utf16(a), Self::Utf16(b)) => a.cmp(b),
        }
    }
}

/// An import attribute extracted during off-thread module parsing.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParsedImportAttribute {
    key: PortableStr,
    value: PortableStr,
}

impl ParsedImportAttribute {
    /// Returns the attribute key as UTF-8, or `None` if it contains unpaired
    /// UTF-16 surrogates.
    #[must_use]
    pub fn key_str(&self) -> Option<&str> {
        self.key.as_str()
    }

    /// Returns the attribute key as a lossy UTF-8 string.
    #[must_use]
    pub fn key_to_string_lossy(&self) -> Cow<'_, str> {
        self.key.to_string_lossy()
    }

    /// Returns the attribute value as UTF-8, or `None` if it contains unpaired
    /// UTF-16 surrogates.
    #[must_use]
    pub fn value_str(&self) -> Option<&str> {
        self.value.as_str()
    }

    /// Returns the attribute value as a lossy UTF-8 string.
    #[must_use]
    pub fn value_to_string_lossy(&self) -> Cow<'_, str> {
        self.value.to_string_lossy()
    }

    pub(crate) fn to_import_attribute(&self) -> ImportAttribute {
        ImportAttribute::new(self.key.to_js_string(), self.value.to_js_string())
    }
}

/// A deduplicated module request extracted during off-thread module parsing.
///
/// Embedders can inspect [`ParsedModule::requested_modules`] on background
/// fetch threads to prefetch transitive module dependencies before moving any
/// parsed module onto the JavaScript thread.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParsedModuleRequest {
    specifier: PortableStr,
    attributes: Box<[ParsedImportAttribute]>,
    phase: ImportPhase,
}

impl ParsedModuleRequest {
    fn from_ast(
        specifier: Sym,
        attributes: &[AstImportAttribute],
        phase: ImportPhase,
        interner: &Interner,
    ) -> Self {
        let mut attrs: Vec<ParsedImportAttribute> = attributes
            .iter()
            .map(|attr| ParsedImportAttribute {
                key: PortableStr::from_sym(attr.key(), interner),
                value: PortableStr::from_sym(attr.value(), interner),
            })
            .collect();
        attrs.sort_unstable_by(|a, b| a.key.cmp_utf16(&b.key));
        Self {
            specifier: PortableStr::from_sym(specifier, interner),
            attributes: attrs.into_boxed_slice(),
            phase,
        }
    }

    /// Returns the module specifier as UTF-8, or `None` if it contains unpaired
    /// UTF-16 surrogates.
    #[must_use]
    pub fn specifier_str(&self) -> Option<&str> {
        self.specifier.as_str()
    }

    /// Returns the module specifier as a lossy UTF-8 string.
    #[must_use]
    pub fn specifier_to_string_lossy(&self) -> Cow<'_, str> {
        self.specifier.to_string_lossy()
    }

    /// Returns the canonicalized import attributes for this request.
    #[must_use]
    pub fn attributes(&self) -> &[ParsedImportAttribute] {
        &self.attributes
    }

    /// Returns the UTF-8 value of the import attribute with the given key, if present.
    #[must_use]
    pub fn get_attribute(&self, key: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|attr| attr.key.as_str() == Some(key))
            .and_then(|attr| attr.value.as_str())
    }

    /// Returns `true` if this request is a deferred import (`import defer * as ns from ...`).
    #[must_use]
    pub const fn is_deferred(&self) -> bool {
        matches!(self.phase, ImportPhase::Defer)
    }

    /// Returns `true` if this request is a source-phase import (`import source x from ...`).
    #[must_use]
    pub const fn is_source(&self) -> bool {
        matches!(self.phase, ImportPhase::Source)
    }

    pub(crate) const fn phase(&self) -> ImportPhase {
        self.phase
    }

    pub(crate) fn to_module_request(&self) -> ModuleRequest {
        let attrs = self
            .attributes
            .iter()
            .map(ParsedImportAttribute::to_import_attribute)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        ModuleRequest::new(self.specifier.to_js_string(), attrs)
    }
}

struct ParsedModuleRequestsVisitor<'a> {
    interner: &'a Interner,
    requests: IndexSet<ParsedModuleRequest, BuildHasherDefault<FxHasher>>,
}

impl<'ast> Visitor<'ast> for ParsedModuleRequestsVisitor<'_> {
    type BreakTy = std::convert::Infallible;

    fn visit_import_declaration(
        &mut self,
        node: &'ast boa_ast::declaration::ImportDeclaration,
    ) -> std::ops::ControlFlow<Self::BreakTy> {
        let phase = match node.kind() {
            ImportKind::DeferredNamespaced { .. } => ImportPhase::Defer,
            ImportKind::Source { .. } => ImportPhase::Source,
            _ => ImportPhase::Evaluation,
        };
        self.requests.insert(ParsedModuleRequest::from_ast(
            node.specifier().sym(),
            node.attributes(),
            phase,
            self.interner,
        ));
        std::ops::ControlFlow::Continue(())
    }

    fn visit_export_declaration(
        &mut self,
        node: &'ast boa_ast::declaration::ExportDeclaration,
    ) -> std::ops::ControlFlow<Self::BreakTy> {
        if let boa_ast::declaration::ExportDeclaration::ReExport {
            specifier,
            attributes,
            ..
        } = node
        {
            self.requests.insert(ParsedModuleRequest::from_ast(
                specifier.sym(),
                attributes,
                ImportPhase::Evaluation,
                self.interner,
            ));
        }
        std::ops::ControlFlow::Continue(())
    }

    fn visit_statement_list_item(
        &mut self,
        _: &'ast boa_ast::StatementListItem,
    ) -> std::ops::ControlFlow<Self::BreakTy> {
        std::ops::ControlFlow::Continue(())
    }
}

struct ParsedModulePayload {
    source: boa_ast::Module,
    interner: Interner,
    import_entries: Vec<ImportEntry>,
    local_export_entries: Vec<LocalExportEntry>,
    indirect_export_entries: Vec<IndirectExportEntry>,
    star_export_entries: Vec<ParsedModuleRequest>,
}

/// An ECMAScript module parsed and scope-analyzed off-thread without a [`Context`].
///
/// `ParsedModule` is `Send + Sync + 'static`, allowing embedders to parse many ES
/// modules in parallel on background fetch threads, inspect their static
/// [`requested_modules`](Self::requested_modules) to prefetch transitive
/// dependencies, and then cheaply move each parsed module onto the JavaScript
/// thread via [`ParsedModule::into_module`] or [`Module::from_parsed`].
///
/// Nested function bodies remain lazily compiled until first call when
/// [`Context::lazy_functions`] is enabled.
pub struct ParsedModule {
    path: Option<PathBuf>,
    has_tla: bool,
    requested_modules: Box<[ParsedModuleRequest]>,
    source_text: SourceText,
    /// Closed single-owner AST and interner island constructed exclusively inside
    /// [`ParsedModule::parse`]. Never accessed by any `&self` method.
    payload: ParsedModulePayload,
}

// SAFETY:
// Every non-`Send` value inside `payload` (`Scope` `Rc`s, `FunctionBody` `Rc`s,
// `Interner` `RefCell`, and non-static heap `JsString`s) is freshly allocated
// during `ParsedModule::parse` with no external aliases:
// - `Scope::default()` uses an unallocated `None` sentinel (no thread-local `Rc`).
// - `StaticJsStrings` point to immutable `'static` memory without refcount writes.
// - `JsString::concat` (and its thread-local concat cache) is never invoked by
//   `boa_parser`, `boa_ast`, or `boa_interner`.
// - `SequenceCache` only pools freed allocations backed by the global allocator,
//   which may safely be deallocated on any thread.
// Moving `ParsedModule` transfers the entire isolated ownership graph to one thread.
unsafe impl Send for ParsedModule {}

// SAFETY:
// `ParsedModule` is not `Clone` and no `&self` method (including `Debug`) ever
// reads or touches `self.payload`. Shared references (`&ParsedModule`) only access
// the pure `Send + Sync` metadata fields (`path`, `has_tla`, `requested_modules`,
// `source_text`). `self.payload` is only accessed with exclusive ownership in
// `into_module(self, ...)` and `Drop::drop(&mut self)`.
unsafe impl Sync for ParsedModule {}

const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<ParsedModule>();
    assert_send_sync_static::<ParsedModuleRequest>();
    assert_send_sync_static::<ParsedImportAttribute>();
};

impl fmt::Debug for ParsedModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedModule")
            .field("path", &self.path)
            .field("has_top_level_await", &self.has_tla)
            .field("requested_modules", &self.requested_modules)
            .finish_non_exhaustive()
    }
}

impl ParsedModule {
    /// Parses and scope-analyzes an ECMAScript module without a [`Context`] or [`Realm`].
    ///
    /// Performs lexing, parsing, scope analysis, and static module metadata
    /// extraction (`requested_modules`, import/export tables, top-level `await`
    /// detection) on the calling thread. Nested functions are not compiled here
    /// and remain lazily compiled when instantiated in a [`Context`] with lazy
    /// functions enabled.
    ///
    /// # Errors
    ///
    /// Returns a `SyntaxError` if parsing or static scope analysis fails.
    pub fn parse<R: ReadChar>(src: Source<'_, R>) -> JsResult<Self> {
        let path = src.path().map(Path::to_path_buf);
        let global_scope = Scope::new_global();
        let mut interner = Interner::default();

        let mut parser = Parser::new(src);
        parser.set_identifier(crate::context::next_off_thread_parser_identifier());
        let (module, source) = parser.parse_module_with_source(&global_scope, &mut interner)?;
        let source_text = SourceText::new(source);

        let requested_modules = {
            let mut visitor = ParsedModuleRequestsVisitor {
                interner: &interner,
                requests: IndexSet::default(),
            };
            let _ = visitor.visit_module(&module);
            visitor
                .requests
                .into_iter()
                .collect::<Vec<_>>()
                .into_boxed_slice()
        };

        let import_entries = module.items().import_entries();
        let mut indirect_export_entries = Vec::new();
        let mut local_export_entries = Vec::new();
        let mut star_export_entries = Vec::new();

        for ee in module.items().export_entries() {
            match ee {
                ExportEntry::Ordinary(entry) => {
                    if let Some(ie) = import_entries
                        .iter()
                        .find(|ie| ie.local_name() == entry.local_name())
                    {
                        let import_name = match ie.import_name() {
                            ImportName::Namespace => ReExportImportName::Star,
                            ImportName::DeferredNamespace => ReExportImportName::DeferredStar,
                            ImportName::Source => ReExportImportName::Source,
                            ImportName::Name(import) => ReExportImportName::Name(import),
                        };
                        indirect_export_entries.push(IndirectExportEntry::new(
                            ie.module_request(),
                            import_name,
                            entry.export_name(),
                            ie.attributes().to_vec().into_boxed_slice(),
                        ));
                    } else {
                        local_export_entries.push(entry);
                    }
                }
                ExportEntry::StarReExport {
                    module_request,
                    attributes,
                } => {
                    star_export_entries.push(ParsedModuleRequest::from_ast(
                        module_request,
                        &attributes,
                        ImportPhase::Evaluation,
                        &interner,
                    ));
                }
                ExportEntry::ReExport(entry) => indirect_export_entries.push(entry),
            }
        }

        let has_tla = contains(&module, ContainsSymbol::Await);

        Ok(Self {
            path,
            has_tla,
            requested_modules,
            source_text,
            payload: ParsedModulePayload {
                source: module,
                interner,
                import_entries,
                local_export_entries,
                indirect_export_entries,
                star_export_entries,
            },
        })
    }

    /// Returns the source path recorded from [`Source::path`], if any.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns `true` if this module contains a top-level `await`.
    #[must_use]
    pub const fn has_top_level_await(&self) -> bool {
        self.has_tla
    }

    /// Returns the deduplicated static module requests (`import` and
    /// `export ... from`) in source order.
    #[must_use]
    pub fn requested_modules(&self) -> &[ParsedModuleRequest] {
        &self.requested_modules
    }

    /// Moves this parsed module into a [`Module`] bound to `realm` (or
    /// `context.realm()` when `None`).
    ///
    /// Performs no re-parsing, no AST cloning, and no eager compilation of
    /// nested functions.
    #[must_use]
    pub fn into_module(self, realm: Option<Realm>, context: &mut Context) -> Module {
        let realm = realm.unwrap_or_else(|| context.realm().clone());
        if realm.scope().num_bindings() > 0 {
            realm.set_has_late_global_lex();
        }
        let requested_modules: IndexSet<
            (ModuleRequest, ImportPhase),
            BuildHasherDefault<FxHasher>,
        > = self
            .requested_modules
            .iter()
            .map(|req| (req.to_module_request(), req.phase()))
            .collect();
        let star_export_entries: Vec<ModuleRequest> = self
            .payload
            .star_export_entries
            .iter()
            .map(ParsedModuleRequest::to_module_request)
            .collect();

        let src = SourceTextModule::from_parsed_parts(
            self.payload.source,
            Rc::new(RefCell::new(self.payload.interner)),
            self.source_text,
            self.path.clone(),
            self.has_tla,
            requested_modules,
            self.payload.import_entries,
            self.payload.local_export_entries,
            self.payload.indirect_export_entries,
            star_export_entries,
        );

        Module {
            inner: Gc::new(ModuleRepr {
                realm,
                namespace: GcRefCell::default(),
                deferred_namespace: GcRefCell::default(),
                kind: ModuleKind::SourceText(Box::new(src)),
                host_defined: HostDefined::default(),
                path: self.path,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::HashMap, path::Path, rc::Rc, thread};

    use boa_parser::Source;

    use crate::{
        Context, JsResult, JsValue, Module, ParsedModule,
        builtins::promise::PromiseState,
        js_string,
        module::{ModuleLoader, ModuleRequest, Referrer},
    };

    struct MapModuleLoader {
        modules: RefCell<HashMap<String, Module>>,
    }

    impl MapModuleLoader {
        fn new() -> Self {
            Self {
                modules: RefCell::new(HashMap::new()),
            }
        }

        fn insert(&self, specifier: &str, module: Module) {
            self.modules
                .borrow_mut()
                .insert(specifier.to_string(), module);
        }
    }

    impl ModuleLoader for MapModuleLoader {
        fn load_imported_module(
            self: Rc<Self>,
            _referrer: Referrer,
            request: ModuleRequest,
            _context: &RefCell<&mut Context>,
        ) -> impl Future<Output = JsResult<Module>> {
            let key = request.specifier().to_std_string_escaped();
            std::future::ready(self.modules.borrow().get(&key).cloned().ok_or_else(|| {
                crate::JsNativeError::typ()
                    .with_message(format!("missing module {key}"))
                    .into()
            }))
        }
    }

    #[test]
    fn parsed_module_off_thread_parallel_and_mixed_graph() {
        // Parse 3 modules on separate OS threads without any Context or Realm.
        let h_leaf = thread::spawn(|| {
            let src = r#"
                export const multiplier = 6;
                export function scale(v) {
                    const tag = (parts) => parts;
                    const t = tag`leaf`;
                    return v * multiplier + t[0].length;
                }
                export function unusedLazyFn(a, b) {
                    return a + b + 999;
                }
                export default 42;
            "#;
            ParsedModule::parse(Source::from_bytes(src).with_path(Path::new("leaf.mjs"))).unwrap()
        });

        let h_reexport = thread::spawn(|| {
            let src = r#"
                export { scale as scaled, default as leafDefault } from "./leaf.mjs";
                export * from "./sync_parsed.mjs";
                export const tagCheck = (() => {
                    const tag = (parts) => parts;
                    return tag`reexport`;
                })();
            "#;
            ParsedModule::parse(Source::from_bytes(src).with_path(Path::new("reexport.mjs")))
                .unwrap()
        });

        let h_entry = thread::spawn(|| {
            let src = r#"
                import { scaled, leafDefault, fromMainThread, tagCheck } from "./reexport.mjs";
                import * as leafNs from "./leaf.mjs";
                import defer * as deferredLeaf from "./leaf.mjs";
                class Box {
                    #secret;
                    constructor(v) { this.#secret = v; }
                    read() { return this.#secret; }
                }
                const box = new Box(scaled(5));
                const ownTag = ((parts) => parts)`entry`;
                globalThis.moduleResult = {
                    val: box.read(),
                    leafDefault,
                    fromMainThread,
                    globalLet: globalLexValue,
                    nsMult: leafNs.multiplier,
                    deferredMult: deferredLeaf.multiplier,
                    tagsDistinct: tagCheck !== ownTag,
                    fnSrc: leafNs.unusedLazyFn.toString().includes("999"),
                };
            "#;
            ParsedModule::parse(Source::from_bytes(src).with_path(Path::new("entry.mjs"))).unwrap()
        });

        let parsed_leaf = h_leaf.join().unwrap();
        let parsed_reexport = h_reexport.join().unwrap();
        let parsed_entry = h_entry.join().unwrap();

        // Inspect static metadata off-thread / before touching Context.
        assert!(!parsed_leaf.has_top_level_await());
        assert_eq!(parsed_leaf.requested_modules().len(), 0);
        assert_eq!(parsed_reexport.requested_modules().len(), 2);
        assert_eq!(
            parsed_reexport.requested_modules()[0].specifier_str(),
            Some("./leaf.mjs")
        );
        assert_eq!(
            parsed_reexport.requested_modules()[1].specifier_str(),
            Some("./sync_parsed.mjs")
        );
        assert_eq!(parsed_entry.requested_modules().len(), 3);
        assert!(!parsed_entry.requested_modules()[1].is_deferred());
        assert!(parsed_entry.requested_modules()[2].is_deferred());

        // Instantiate into a Context that already has a global lexical binding
        // AND a module parsed via standard `Module::parse` (mixed interners!).
        let loader = Rc::new(MapModuleLoader::new());
        let mut ctx = Context::builder()
            .module_loader(loader.clone())
            .build()
            .unwrap();
        assert!(ctx.lazy_functions());

        ctx.eval(Source::from_bytes("let globalLexValue = 100;"))
            .unwrap();

        let sync_mod = Module::parse(
            Source::from_bytes("export const fromMainThread = 7;"),
            None,
            &mut ctx,
        )
        .unwrap();
        loader.insert("./sync_parsed.mjs", sync_mod);
        loader.insert(
            "./leaf.mjs",
            Module::from_parsed(parsed_leaf, None, &mut ctx),
        );
        loader.insert(
            "./reexport.mjs",
            Module::from_parsed(parsed_reexport, None, &mut ctx),
        );
        let entry = Module::from_parsed(parsed_entry, None, &mut ctx);

        let promise = entry.load_link_evaluate(&mut ctx);
        ctx.run_jobs().unwrap();
        match promise.state() {
            PromiseState::Fulfilled(v) => assert_eq!(v, JsValue::undefined()),
            PromiseState::Rejected(err) => {
                panic!(
                    "module rejected: {}",
                    err.to_string(&mut ctx).unwrap().to_std_string_escaped()
                );
            }
            PromiseState::Pending => panic!("module promise still pending"),
        }

        let summary = ctx
            .eval(Source::from_bytes(
                r#"
                const r = globalThis.moduleResult;
                [r.val, r.leafDefault, r.fromMainThread, r.globalLet, r.nsMult, r.deferredMult, r.tagsDistinct, r.fnSrc].join(",")
                "#,
            ))
            .unwrap();
        assert_eq!(
            summary,
            JsValue::from(js_string!("34,42,7,100,6,6,true,true"))
        );
    }

    #[test]
    fn parsed_module_top_level_await_and_tagged_templates_distinct() {
        let h1 = thread::spawn(|| {
            ParsedModule::parse(Source::from_bytes(
                "const tag = (p) => p; export const t1 = tag`same`; export const v = await Promise.resolve(11);",
            ))
            .unwrap()
        });
        let h2 = thread::spawn(|| {
            ParsedModule::parse(Source::from_bytes(
                "import { t1, v } from './a.mjs'; const tag = (p) => p; const t2 = tag`same`; globalThis.tlaRes = (t1 !== t2) ? v + 1 : -1;",
            ))
            .unwrap()
        });

        let p1 = h1.join().unwrap();
        let p2 = h2.join().unwrap();
        assert!(p1.has_top_level_await());
        assert!(!p2.has_top_level_await());

        let loader = Rc::new(MapModuleLoader::new());
        let mut ctx = Context::builder()
            .module_loader(loader.clone())
            .build()
            .unwrap();
        loader.insert("./a.mjs", p1.into_module(None, &mut ctx));
        let entry = p2.into_module(None, &mut ctx);
        let promise = entry.load_link_evaluate(&mut ctx);
        ctx.run_jobs().unwrap();
        match promise.state() {
            PromiseState::Fulfilled(v) => assert_eq!(v, JsValue::undefined()),
            PromiseState::Rejected(err) => {
                panic!(
                    "module rejected: {}",
                    err.to_string(&mut ctx).unwrap().to_std_string_escaped()
                );
            }
            PromiseState::Pending => panic!("module promise still pending"),
        }
        assert_eq!(
            ctx.eval(Source::from_bytes("globalThis.tlaRes")).unwrap(),
            JsValue::from(12)
        );
    }
}

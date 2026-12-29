//! This module implements the scope analysis for the AST.
//!
//! The scope analysis is done in two steps:
//! 1. Collecting bindings: This step collects all the bindings in the AST, fills the scopes with
//!    them, and marks the bindings that escape their function scopes.
//! 2. Optimizing scope indices: This step numbers the scopes that remain at runtime. It loops
//!    over the scopes that the first step created.

#[cfg(feature = "annex-b")]
use crate::operations::annex_b_function_declarations_names;
use crate::{
    Declaration, Expression, Module, Script, StatementListItem, ToJsString,
    declaration::{Binding, ExportDeclaration, LexicalDeclaration, VariableList},
    expression::{
        Identifier, NewTarget, SuperCall, access::SuperPropertyAccess,
        literal::ObjectMethodDefinition,
    },
    function::{
        ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
        AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassDeclaration, ClassElement,
        ClassElementName, ClassExpression, FormalParameterList, FunctionBody, FunctionDeclaration,
        FunctionExpression, GeneratorDeclaration, GeneratorExpression,
    },
    operations::{
        LexicallyScopedDeclaration, VarScopedDeclarationRef, bound_names, lexically_declared_names,
        lexically_scoped_declarations, var_declared_names, var_scoped_declaration_refs,
    },
    property::PropertyName,
    scope::{FunctionScopes, IdentifierReference, Scope, name_hash},
    statement::{
        Block, Catch, ForInLoop, ForLoop, ForOfLoop, Switch, With,
        iteration::{ForLoopInitializer, IterableLoopInitializer},
    },
    visitor::{NodeRef, NodeRefMut, VisitWith, VisitorMut},
};
use boa_interner::{Interner, Sym};
use boa_string::JsString;
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::ControlFlow;

/// Collect bindings, fill the scopes with them and mark the bindings that
/// escape their function scopes.
///
/// Returns the scopes created inside `node`, for [`optimize_scope_indices`].
///
/// # Errors
/// Any break in the control flow that happened during the collection.
pub(crate) fn collect_bindings<'a, N>(
    node: &'a mut N,
    strict: bool,
    eval: bool,
    scope: &Scope,
    this_scope: &Scope,
    interner: &Interner,
) -> Result<CreatedScopes, &'static str>
where
    &'a mut N: Into<NodeRefMut<'a>>,
{
    debug_assert!(this_scope.is_function());
    let mut visitor = BindingCollectorVisitor {
        strict,
        eval,
        scope: scope.clone(),
        this_scope: this_scope.clone(),
        in_arrow: false,
        direct_eval: eval,
        with: false,
        interner,
        created_scopes: CreatedScopes::default(),
        names: NameCache::default(),
    };
    match visitor.visit(node) {
        ControlFlow::Continue(()) => Ok(visitor.created_scopes),
        ControlFlow::Break(reason) => Err(reason),
    }
}

/// How [`optimize_scope_indices`] numbers a scope, relative to its outer scope.
#[derive(Debug, Clone, Copy)]
enum IndexRule {
    /// One more than the outer scope if a binding of the scope escapes,
    /// else the same index. A scope with only local bindings does not exist at runtime.
    IfEscaping,
    /// Always one more than the outer scope. The scope always exists at runtime.
    Always,
    /// One more than the outer scope if the value is true.
    Fixed(bool),
}

/// The scopes that [`collect_bindings`] created, in creation order.
///
/// An outer scope is created before the scopes inside it.
#[derive(Debug, Default)]
pub(crate) struct CreatedScopes(Vec<(Scope, IndexRule)>);

impl CreatedScopes {
    fn push(&mut self, scope: &Scope, rule: IndexRule) -> usize {
        self.0.push((scope.clone(), rule));
        self.0.len() - 1
    }

    /// Makes the function scope always exist at runtime.
    pub(crate) fn force_function_scope(&mut self, function_scope: &Scope) {
        if let Some((_, rule)) = self
            .0
            .iter_mut()
            .find(|(scope, _)| scope.ptr_eq(function_scope))
        {
            *rule = IndexRule::Fixed(true);
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
struct BindingCollectorVisitor<'interner> {
    strict: bool,
    eval: bool,
    scope: Scope,
    this_scope: Scope,
    in_arrow: bool,
    /// Is the visited code directly inside the current function or script scope
    /// that contains a direct `eval` (not inherited across nested function
    /// boundaries, whose own local bindings cannot be observed by an outer `eval`).
    direct_eval: bool,
    /// Is the visited code inside a `with` statement.
    with: bool,
    interner: &'interner Interner,
    created_scopes: CreatedScopes,
    names: NameCache,
}

/// The string and [`name_hash`] of each name, indexed by symbol.
///
/// A name is resolved many times in a script. The cache spares a copy of
/// the string from the interner and a hash of it for each one.
#[derive(Default)]
struct NameCache(Vec<Option<(JsString, u64)>>);

impl NameCache {
    fn get(&mut self, sym: Sym, interner: &Interner) -> (&JsString, u64) {
        let index = sym.get() - 1;
        if index >= self.0.len() {
            self.0.resize(index + 1, None);
        }
        let (name, hash) = self.0[index].get_or_insert_with(|| {
            let name = interner.js_string(sym);
            let hash = name_hash(&name);
            (name, hash)
        });
        (name, *hash)
    }
}

impl<'ast> VisitorMut<'ast> for BindingCollectorVisitor<'_> {
    type BreakTy = &'static str;

    fn visit_identifier_mut(&mut self, node: &'ast mut Identifier) -> ControlFlow<Self::BreakTy> {
        let (name, hash) = self.names.get(node.sym(), self.interner);
        self.scope
            .access_binding_with_hash(name, hash, self.direct_eval || self.with);
        ControlFlow::Continue(())
    }

    fn visit_this_mut(
        &mut self,
        _node: &'ast mut crate::expression::This,
    ) -> ControlFlow<Self::BreakTy> {
        // Arrow functions inherit `this`, including through other arrows, so retain
        // the function scope that actually owns the binding.
        if self.in_arrow {
            self.this_scope.escape_this();
        }
        ControlFlow::Continue(())
    }

    // A function that refers to `super` or `new.target` needs its function
    // environment. The scope index pass reads this mark instead of searching
    // the function body.

    fn visit_super_property_access_mut(
        &mut self,
        node: &'ast mut SuperPropertyAccess,
    ) -> ControlFlow<Self::BreakTy> {
        self.this_scope.mark_super_or_new_target_used();
        node.visit_with_mut(self)
    }

    fn visit_super_call_mut(&mut self, node: &'ast mut SuperCall) -> ControlFlow<Self::BreakTy> {
        self.this_scope.mark_super_or_new_target_used();
        node.visit_with_mut(self)
    }

    fn visit_new_target_mut(&mut self, _node: &'ast mut NewTarget) -> ControlFlow<Self::BreakTy> {
        self.this_scope.mark_super_or_new_target_used();
        ControlFlow::Continue(())
    }

    fn visit_function_declaration_mut(
        &mut self,
        node: &'ast mut FunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_generator_declaration_mut(
        &mut self,
        node: &'ast mut GeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_async_function_declaration_mut(
        &mut self,
        node: &'ast mut AsyncFunctionDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_async_generator_declaration_mut(
        &mut self,
        node: &'ast mut AsyncGeneratorDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_function_expression_mut(
        &mut self,
        node: &'ast mut FunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        let force_function_scope = node.contains_direct_eval;
        self.visit_function_expression(node, force_function_scope)
    }

    fn visit_generator_expression_mut(
        &mut self,
        node: &'ast mut GeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        let name = if node.has_binding_identifier {
            node.name()
        } else {
            None
        };
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            name,
            &mut node.name_scope,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_async_function_expression_mut(
        &mut self,
        node: &'ast mut AsyncFunctionExpression,
    ) -> ControlFlow<Self::BreakTy> {
        let name = if node.has_binding_identifier {
            node.name()
        } else {
            None
        };
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            name,
            &mut node.name_scope,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_async_generator_expression_mut(
        &mut self,
        node: &'ast mut AsyncGeneratorExpression,
    ) -> ControlFlow<Self::BreakTy> {
        let name = if node.has_binding_identifier {
            node.name()
        } else {
            None
        };
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            name,
            &mut node.name_scope,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_arrow_function_mut(
        &mut self,
        node: &'ast mut ArrowFunction,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            true,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_async_arrow_function_mut(
        &mut self,
        node: &'ast mut AsyncArrowFunction,
    ) -> ControlFlow<Self::BreakTy> {
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            true,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_class_declaration_mut(
        &mut self,
        node: &'ast mut ClassDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        for dec in &mut *node.decorators {
            self.visit_expression_mut(dec)?;
        }
        let mut name_scope = self.new_scope(false, IndexRule::IfEscaping);
        let name = node.name().to_js_string(self.interner);
        name_scope.create_immutable_binding(name, true);
        std::mem::swap(&mut self.scope, &mut name_scope);
        if let Some(super_ref) = &mut node.super_ref {
            self.visit_expression_mut(super_ref)?;
        }
        if let Some(constructor) = &mut node.constructor {
            // A derived constructor keeps its `this` binding in its function
            // environment until `super()` initializes it.
            let force_function_scope = node.super_ref.is_some() || constructor.contains_direct_eval;
            self.visit_function_expression(constructor, force_function_scope)?;
        }
        for element in &mut *node.elements {
            self.visit_class_element_mut(element)?;
        }
        std::mem::swap(&mut self.scope, &mut name_scope);
        name_scope.escape_all_bindings();
        name_scope.reorder_binding_indices();
        node.name_scope = name_scope;
        ControlFlow::Continue(())
    }

    fn visit_class_expression_mut(
        &mut self,
        node: &'ast mut ClassExpression,
    ) -> ControlFlow<Self::BreakTy> {
        for dec in &mut *node.decorators {
            self.visit_expression_mut(dec)?;
        }
        let mut name_scope = None;
        if let Some(name) = node.name
            && node.name_scope.is_some()
        {
            let mut scope = self.new_scope(false, IndexRule::IfEscaping);
            let name = name.to_js_string(self.interner);
            scope.create_immutable_binding(name, true);
            node.name_scope = Some(scope.clone());
            std::mem::swap(&mut self.scope, &mut scope);
            name_scope = Some(scope);
        }

        if let Some(super_ref) = &mut node.super_ref {
            self.visit_expression_mut(super_ref)?;
        }
        if let Some(constructor) = &mut node.constructor {
            // A derived constructor keeps its `this` binding in its function
            // environment until `super()` initializes it.
            let force_function_scope = node.super_ref.is_some() || constructor.contains_direct_eval;
            self.visit_function_expression(constructor, force_function_scope)?;
        }
        for element in &mut *node.elements {
            self.visit_class_element_mut(element)?;
        }
        if let Some(mut scope) = name_scope {
            std::mem::swap(&mut self.scope, &mut scope);
            scope.escape_all_bindings();
            scope.reorder_binding_indices();
        }
        ControlFlow::Continue(())
    }

    fn visit_class_element_mut(
        &mut self,
        node: &'ast mut ClassElement,
    ) -> ControlFlow<Self::BreakTy> {
        match node {
            ClassElement::MethodDefinition(node) => {
                for dec in &mut *node.decorators {
                    self.visit_expression_mut(dec)?;
                }
                if let ClassElementName::PropertyName(name) = node.name_mut() {
                    self.visit_property_name_mut(name)?;
                }
                let strict = node.body.strict();
                self.visit_function_like(
                    &mut node.body,
                    &mut node.parameters,
                    &mut node.scopes,
                    None,
                    &mut None,
                    strict,
                    false,
                    node.contains_direct_eval,
                    node.contains_direct_eval,
                )
            }
            ClassElement::FieldDefinition(field) | ClassElement::AutoAccessorDefinition(field) => {
                for dec in &mut *field.decorators {
                    self.visit_expression_mut(dec)?;
                }
                self.visit_property_name_mut(&mut field.name)?;
                field.scope = self.visit_field_initializer(
                    field.initializer.as_mut(),
                    field.contains_direct_eval,
                    false,
                )?;
                ControlFlow::Continue(())
            }
            ClassElement::StaticFieldDefinition(field)
            | ClassElement::StaticAutoAccessorDefinition(field) => {
                for dec in &mut *field.decorators {
                    self.visit_expression_mut(dec)?;
                }
                self.visit_property_name_mut(&mut field.name)?;
                field.scope = self.visit_field_initializer(
                    field.initializer.as_mut(),
                    field.contains_direct_eval,
                    true,
                )?;
                ControlFlow::Continue(())
            }
            ClassElement::PrivateFieldDefinition(field)
            | ClassElement::PrivateAutoAccessorDefinition(field) => {
                for dec in &mut *field.decorators {
                    self.visit_expression_mut(dec)?;
                }
                field.scope = self.visit_field_initializer(
                    field.initializer.as_mut(),
                    field.contains_direct_eval,
                    false,
                )?;
                ControlFlow::Continue(())
            }
            ClassElement::PrivateStaticFieldDefinition(field)
            | ClassElement::PrivateStaticAutoAccessorDefinition(field) => {
                for dec in &mut *field.decorators {
                    self.visit_expression_mut(dec)?;
                }
                field.scope = self.visit_field_initializer(
                    field.initializer.as_mut(),
                    field.contains_direct_eval,
                    true,
                )?;
                ControlFlow::Continue(())
            }
            ClassElement::StaticBlock(node) => {
                let strict = node.body.strict();
                self.visit_function_like(
                    &mut node.body,
                    &mut FormalParameterList::default(),
                    &mut node.scopes,
                    None,
                    &mut None,
                    strict,
                    false,
                    node.contains_direct_eval,
                    true,
                )
            }
        }
    }

    fn visit_object_method_definition_mut(
        &mut self,
        node: &'ast mut ObjectMethodDefinition,
    ) -> ControlFlow<Self::BreakTy> {
        match &mut node.name {
            PropertyName::Literal(_) => {}
            PropertyName::Computed(name) => {
                self.visit_expression_mut(name)?;
            }
        }
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            None,
            &mut None,
            strict,
            false,
            node.contains_direct_eval,
            node.contains_direct_eval,
        )
    }

    fn visit_block_mut(&mut self, node: &'ast mut Block) -> ControlFlow<Self::BreakTy> {
        let mut scope = block_declaration_instantiation(
            node,
            &self.scope,
            &mut self.created_scopes,
            self.interner,
        );
        let direct_eval_old = self.direct_eval;
        self.direct_eval = node.contains_direct_eval || self.direct_eval;
        if let Some(scope) = &mut scope {
            std::mem::swap(&mut self.scope, scope);
        }
        self.visit_statement_list_mut(&mut node.statements)?;
        if let Some(scope) = &mut scope {
            std::mem::swap(&mut self.scope, scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            scope.reorder_binding_indices();
        }
        node.scope = scope;
        self.direct_eval = direct_eval_old;
        ControlFlow::Continue(())
    }

    fn visit_switch_mut(&mut self, node: &'ast mut Switch) -> ControlFlow<Self::BreakTy> {
        self.visit_expression_mut(&mut node.val)?;
        let mut scope = block_declaration_instantiation(
            node,
            &self.scope,
            &mut self.created_scopes,
            self.interner,
        );
        let direct_eval_old = self.direct_eval;
        self.direct_eval = node.contains_direct_eval || self.direct_eval;
        if let Some(scope) = &mut scope {
            std::mem::swap(&mut self.scope, scope);
        }
        for case in &mut *node.cases {
            self.visit_case_mut(case)?;
        }
        if let Some(scope) = &mut scope {
            std::mem::swap(&mut self.scope, scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            scope.reorder_binding_indices();
        }
        node.scope = scope;
        self.direct_eval = direct_eval_old;
        ControlFlow::Continue(())
    }

    fn visit_with_mut(&mut self, node: &'ast mut With) -> ControlFlow<Self::BreakTy> {
        let with = self.with;
        self.with = true;
        self.visit_expression_mut(&mut node.expression)?;
        let mut scope = self.new_scope(false, IndexRule::Always);
        std::mem::swap(&mut self.scope, &mut scope);
        self.visit_statement_mut(&mut node.statement)?;
        std::mem::swap(&mut self.scope, &mut scope);
        if self.direct_eval {
            scope.escape_all_bindings();
        }
        scope.reorder_binding_indices();
        node.scope = scope;
        self.with = with;
        ControlFlow::Continue(())
    }

    fn visit_catch_mut(&mut self, node: &'ast mut Catch) -> ControlFlow<Self::BreakTy> {
        let mut scope = self.new_scope(false, IndexRule::IfEscaping);
        if let Some(binding) = node.parameter() {
            match binding {
                Binding::Identifier(ident) => {
                    let ident = ident.to_js_string(self.interner);
                    drop(scope.create_mutable_binding(ident.clone(), false));
                    scope.mark_catch_identifier(&ident);
                }
                Binding::Pattern(pattern) => {
                    for ident in bound_names(pattern) {
                        let ident = ident.to_js_string(self.interner);
                        drop(scope.create_mutable_binding(ident, false));
                    }
                }
            }
        }
        let direct_eval_old = self.direct_eval;
        self.direct_eval = node.contains_direct_eval || self.direct_eval;
        std::mem::swap(&mut self.scope, &mut scope);
        if let Some(binding) = &mut node.parameter {
            self.visit_binding_mut(binding)?;
        }
        self.visit_block_mut(&mut node.block)?;
        std::mem::swap(&mut self.scope, &mut scope);
        if self.direct_eval {
            scope.escape_all_bindings();
        }
        scope.reorder_binding_indices();
        node.scope = scope;
        self.direct_eval = direct_eval_old;
        ControlFlow::Continue(())
    }

    fn visit_for_loop_mut(&mut self, node: &'ast mut ForLoop) -> ControlFlow<Self::BreakTy> {
        let direct_eval_old = self.direct_eval;
        self.direct_eval = node.inner.contains_direct_eval || self.direct_eval;
        let scope = match &mut node.inner.init {
            Some(ForLoopInitializer::Lexical(decl)) => {
                let mut scope = self.new_scope(false, IndexRule::IfEscaping);
                let names = bound_names(&decl.declaration);
                if decl.declaration.is_immutable() {
                    for name in &names {
                        let name = name.to_js_string(self.interner);
                        scope.create_immutable_binding(name, true);
                    }
                } else {
                    for name in &names {
                        let name = name.to_js_string(self.interner);
                        drop(scope.create_mutable_binding(name, false));
                    }
                }
                decl.scope = scope.clone();
                std::mem::swap(&mut self.scope, &mut scope);
                Some(scope)
            }
            _ => None,
        };
        if let Some(fli) = &mut node.inner.init {
            self.visit_for_loop_initializer_mut(fli)?;
        }
        if let Some(expr) = &mut node.inner.condition {
            self.visit_expression_mut(expr)?;
        }
        if let Some(expr) = &mut node.inner.final_expr {
            self.visit_expression_mut(expr)?;
        }
        self.visit_statement_mut(&mut node.inner.body)?;
        if let Some(mut scope) = scope {
            std::mem::swap(&mut self.scope, &mut scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            scope.reorder_binding_indices();
        }
        self.direct_eval = direct_eval_old;
        ControlFlow::Continue(())
    }

    fn visit_for_in_loop_mut(&mut self, node: &'ast mut ForInLoop) -> ControlFlow<Self::BreakTy> {
        let initializer_bound_names = match node.initializer() {
            IterableLoopInitializer::Let(declaration)
            | IterableLoopInitializer::Const(declaration)
            | IterableLoopInitializer::Using(declaration)
            | IterableLoopInitializer::AwaitUsing(declaration) => bound_names(declaration),
            _ => Vec::new(),
        };
        let direct_eval_old = self.direct_eval;
        if initializer_bound_names.is_empty() {
            self.visit_expression_mut(&mut node.target)?;
        } else {
            let mut scope = self.new_scope(false, IndexRule::IfEscaping);
            for name in &initializer_bound_names {
                let name = name.to_js_string(self.interner);
                drop(scope.create_mutable_binding(name, false));
            }
            self.direct_eval = node.target_contains_direct_eval || self.direct_eval;
            std::mem::swap(&mut self.scope, &mut scope);
            self.visit_expression_mut(&mut node.target)?;
            std::mem::swap(&mut self.scope, &mut scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            self.direct_eval = direct_eval_old;
            scope.reorder_binding_indices();
            node.target_scope = Some(scope);
        }
        let scope = match node.initializer() {
            IterableLoopInitializer::Let(declaration) => {
                let scope = self.new_scope(false, IndexRule::IfEscaping);
                match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner);
                        drop(scope.create_mutable_binding(ident.clone(), false));
                    }
                    Binding::Pattern(pattern) => {
                        for ident in bound_names(pattern) {
                            let ident = ident.to_js_string(self.interner);
                            drop(scope.create_mutable_binding(ident, false));
                        }
                    }
                }
                Some(scope)
            }
            IterableLoopInitializer::Const(declaration)
            | IterableLoopInitializer::Using(declaration)
            | IterableLoopInitializer::AwaitUsing(declaration) => {
                let scope = self.new_scope(false, IndexRule::IfEscaping);
                match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner);
                        scope.create_immutable_binding(ident.clone(), true);
                    }
                    Binding::Pattern(pattern) => {
                        for ident in bound_names(pattern) {
                            let ident = ident.to_js_string(self.interner);
                            scope.create_immutable_binding(ident, true);
                        }
                    }
                }
                Some(scope)
            }
            _ => None,
        };
        if let Some(mut scope) = scope {
            self.direct_eval = node.contains_direct_eval || self.direct_eval;
            std::mem::swap(&mut self.scope, &mut scope);
            self.visit_iterable_loop_initializer_mut(&mut node.initializer)?;
            self.visit_statement_mut(&mut node.body)?;
            std::mem::swap(&mut self.scope, &mut scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            scope.reorder_binding_indices();
            node.scope = Some(scope);
            self.direct_eval = direct_eval_old;
        } else {
            self.visit_iterable_loop_initializer_mut(&mut node.initializer)?;
            self.visit_statement_mut(&mut node.body)?;
        }
        ControlFlow::Continue(())
    }

    fn visit_for_of_loop_mut(&mut self, node: &'ast mut ForOfLoop) -> ControlFlow<Self::BreakTy> {
        let initializer_bound_names = match node.initializer() {
            IterableLoopInitializer::Let(declaration)
            | IterableLoopInitializer::Const(declaration)
            | IterableLoopInitializer::Using(declaration)
            | IterableLoopInitializer::AwaitUsing(declaration) => bound_names(declaration),
            _ => Vec::new(),
        };
        let direct_eval_old = self.direct_eval;
        if initializer_bound_names.is_empty() {
            self.visit_expression_mut(&mut node.iterable)?;
        } else {
            let mut scope = self.new_scope(false, IndexRule::IfEscaping);
            for name in &initializer_bound_names {
                let name = name.to_js_string(self.interner);
                drop(scope.create_mutable_binding(name, false));
            }
            self.direct_eval = node.iterable_contains_direct_eval || self.direct_eval;
            std::mem::swap(&mut self.scope, &mut scope);
            self.visit_expression_mut(&mut node.iterable)?;
            std::mem::swap(&mut self.scope, &mut scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            self.direct_eval = direct_eval_old;
            scope.reorder_binding_indices();
            node.iterable_scope = Some(scope);
        }
        let scope = match node.initializer() {
            IterableLoopInitializer::Let(declaration) => {
                let scope = self.new_scope(false, IndexRule::IfEscaping);
                match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner);
                        drop(scope.create_mutable_binding(ident.clone(), false));
                    }
                    Binding::Pattern(pattern) => {
                        for ident in bound_names(pattern) {
                            let ident = ident.to_js_string(self.interner);
                            drop(scope.create_mutable_binding(ident, false));
                        }
                    }
                }
                Some(scope)
            }
            IterableLoopInitializer::Const(declaration)
            | IterableLoopInitializer::Using(declaration)
            | IterableLoopInitializer::AwaitUsing(declaration) => {
                let scope = self.new_scope(false, IndexRule::IfEscaping);
                match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner);
                        scope.create_immutable_binding(ident.clone(), true);
                    }
                    Binding::Pattern(pattern) => {
                        for ident in bound_names(pattern) {
                            let ident = ident.to_js_string(self.interner);
                            scope.create_immutable_binding(ident, true);
                        }
                    }
                }
                Some(scope)
            }
            _ => None,
        };
        if let Some(mut scope) = scope {
            self.direct_eval = node.contains_direct_eval || self.direct_eval;
            std::mem::swap(&mut self.scope, &mut scope);
            self.visit_iterable_loop_initializer_mut(&mut node.init)?;
            self.visit_statement_mut(&mut node.body)?;
            std::mem::swap(&mut self.scope, &mut scope);
            if self.direct_eval {
                scope.escape_all_bindings();
            }
            scope.reorder_binding_indices();
            node.scope = Some(scope);
            self.direct_eval = direct_eval_old;
        } else {
            self.visit_iterable_loop_initializer_mut(&mut node.init)?;
            self.visit_statement_mut(&mut node.body)?;
        }
        ControlFlow::Continue(())
    }

    fn visit_export_declaration_mut(
        &mut self,
        node: &'ast mut ExportDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        match node {
            ExportDeclaration::ReExport {
                specifier, kind, ..
            } => {
                self.visit_module_specifier_mut(specifier)?;
                self.visit_re_export_kind_mut(kind)
            }
            ExportDeclaration::List(list) => {
                for item in &mut **list {
                    self.visit_export_specifier_mut(item)?;
                }
                ControlFlow::Continue(())
            }
            ExportDeclaration::VarStatement(var) => self.visit_var_declaration_mut(var),
            ExportDeclaration::Declaration(decl) => self.visit_declaration_mut(decl),
            ExportDeclaration::DefaultFunctionDeclaration(f) => {
                self.visit_function_declaration_mut(f)
            }
            ExportDeclaration::DefaultGeneratorDeclaration(g) => {
                self.visit_generator_declaration_mut(g)
            }
            ExportDeclaration::DefaultAsyncFunctionDeclaration(af) => {
                self.visit_async_function_declaration_mut(af)
            }
            ExportDeclaration::DefaultAsyncGeneratorDeclaration(ag) => {
                self.visit_async_generator_declaration_mut(ag)
            }
            ExportDeclaration::DefaultClassDeclaration(c) => self.visit_class_declaration_mut(c),
            ExportDeclaration::DefaultAssignmentExpression(expr) => {
                let name = Sym::DEFAULT_EXPORT.to_js_string(self.interner);
                drop(self.scope.create_mutable_binding(name.clone(), false));
                self.scope.access_binding(&name, true);
                self.visit_expression_mut(expr)
            }
        }
    }

    fn visit_module_mut(&mut self, node: &'ast mut Module) -> ControlFlow<Self::BreakTy> {
        let mut scope = Scope::new(self.scope.clone(), true);
        module_instantiation(node, &scope, self.interner);
        std::mem::swap(&mut self.scope, &mut scope);
        self.visit_module_item_list_mut(&mut node.items)?;
        std::mem::swap(&mut self.scope, &mut scope);
        scope.escape_all_bindings();
        scope.reorder_binding_indices();
        node.scope = scope;
        ControlFlow::Continue(())
    }

    fn visit_script_mut(&mut self, node: &'ast mut Script) -> ControlFlow<Self::BreakTy> {
        if self.eval {
            self.visit_statement_list_mut(node.statements_mut())?;
        } else {
            match global_declaration_instantiation(node, &self.scope, self.interner) {
                Ok(()) => {
                    self.visit_statement_list_mut(node.statements_mut())?;
                }
                Err(e) => return ControlFlow::Break(e),
            }
        }
        ControlFlow::Continue(())
    }
}

impl BindingCollectorVisitor<'_> {
    /// Creates a scope inside the current one and records it for [`optimize_scope_indices`].
    /// Collects the bindings of the initializer of a class field, and returns its scope.
    ///
    /// The initializer of a static field runs once, in an environment of its own. The
    /// initializer of an instance field runs for every object, so its scope exists at
    /// runtime only for what a function needs its environment for: a direct `eval`, a
    /// captured binding, `this` captured by an arrow, `super` or `new.target`.
    fn visit_field_initializer(
        &mut self,
        initializer: Option<&mut Expression>,
        contains_direct_eval: bool,
        is_static: bool,
    ) -> ControlFlow<&'static str, Scope> {
        let mut scope = Scope::new(self.scope.clone(), true);
        let entry = self.created_scopes.push(&scope, IndexRule::Always);
        let old_this_scope = std::mem::replace(&mut self.this_scope, scope.clone());
        let old_in_arrow = std::mem::replace(&mut self.in_arrow, false);
        let direct_eval_old = std::mem::replace(&mut self.direct_eval, contains_direct_eval);
        std::mem::swap(&mut self.scope, &mut scope);
        let visited = match initializer {
            Some(initializer) => self.visit_expression_mut(initializer),
            None => ControlFlow::Continue(()),
        };
        std::mem::swap(&mut self.scope, &mut scope);
        self.this_scope = old_this_scope;
        self.in_arrow = old_in_arrow;
        self.direct_eval = direct_eval_old;
        if let ControlFlow::Break(error) = visited {
            return ControlFlow::Break(error);
        }
        if !is_static {
            let exists = contains_direct_eval
                || !scope.all_bindings_local()
                || scope.escaped_this()
                || scope.super_or_new_target_used();
            self.created_scopes.0[entry].1 = IndexRule::Fixed(exists);
        }
        ControlFlow::Continue(scope)
    }

    fn new_scope(&mut self, function: bool, rule: IndexRule) -> Scope {
        let scope = Scope::new(self.scope.clone(), function);
        self.created_scopes.push(&scope, rule);
        scope
    }

    fn visit_function_expression(
        &mut self,
        node: &mut FunctionExpression,
        force_function_scope: bool,
    ) -> ControlFlow<&'static str> {
        let name = if node.has_binding_identifier {
            node.name()
        } else {
            None
        };
        let strict = node.body.strict();
        self.visit_function_like(
            &mut node.body,
            &mut node.parameters,
            &mut node.scopes,
            name,
            &mut node.name_scope,
            strict,
            false,
            node.contains_direct_eval,
            force_function_scope,
        )
    }

    /// Collects the bindings of a function.
    ///
    /// With `force_function_scope`, the function scope exists at runtime even
    /// when nothing in the function needs it.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn visit_function_like(
        &mut self,
        body: &mut FunctionBody,
        parameters: &mut FormalParameterList,
        scopes: &mut FunctionScopes,
        name: Option<Identifier>,
        name_scope: &mut Option<Scope>,
        strict: bool,
        arrow: bool,
        contains_direct_eval: bool,
        force_function_scope: bool,
    ) -> ControlFlow<&'static str> {
        let strict = self.strict || strict;
        let old_this_scope = self.this_scope.clone();
        let old_in_arrow = self.in_arrow;
        let direct_eval_old = self.direct_eval;
        self.in_arrow = arrow;
        self.direct_eval = contains_direct_eval;

        let function_scope = if let Some(name) = name {
            let scope = self.new_scope(false, IndexRule::IfEscaping);
            let name = name.to_js_string(self.interner);
            scope.create_immutable_binding(name, strict);
            *name_scope = Some(scope.clone());
            Scope::new(scope, true)
        } else {
            Scope::new(self.scope.clone(), true)
        };
        // The rule of the function scope is known once the body has been visited.
        let function_scope_entry = self
            .created_scopes
            .push(&function_scope, IndexRule::Fixed(true));
        if !arrow {
            self.this_scope = function_scope.clone();
        }

        let mut function_scopes = function_declaration_instantiation(
            body,
            parameters,
            arrow,
            strict,
            function_scope.clone(),
            self.interner,
        );

        for scope in [
            &function_scopes.parameters_eval_scope,
            &function_scopes.parameters_scope,
            &function_scopes.lexical_scope,
        ]
        .into_iter()
        .flatten()
        {
            self.created_scopes.push(scope, IndexRule::IfEscaping);
        }

        let mut params_scope = function_scopes.parameter_scope();
        let mut body_scope = function_scopes.body_scope();

        std::mem::swap(&mut self.scope, &mut params_scope);
        self.visit_formal_parameter_list_mut(parameters)?;
        std::mem::swap(&mut self.scope, &mut params_scope);

        std::mem::swap(&mut self.scope, &mut body_scope);
        self.visit_function_body_mut(body)?;
        std::mem::swap(&mut self.scope, &mut body_scope);

        if self.direct_eval {
            function_scopes.escape_all_bindings();
        }
        if function_scopes.arguments_object_accessed() && function_scopes.mapped_arguments_object {
            for name in bound_names(parameters) {
                function_scopes
                    .parameter_scope()
                    .access_binding(&name.to_js_string(self.interner), true);
            }
        }
        function_scopes.reorder_binding_indices();

        // The bindings of the function scope can only escape from code inside
        // the function, so this answer is final.
        let function_scope = &function_scopes.function_scope;
        let requires_function_scope = force_function_scope
            || !function_scope.all_bindings_local()
            || (!arrow
                && (function_scope.escaped_this() || function_scope.super_or_new_target_used()));
        function_scopes.requires_function_scope = requires_function_scope;
        self.created_scopes.0[function_scope_entry].1 = IndexRule::Fixed(requires_function_scope);
        *scopes = function_scopes;

        self.this_scope = old_this_scope;
        self.in_arrow = old_in_arrow;
        self.direct_eval = direct_eval_old;

        ControlFlow::Continue(())
    }
}

/// Optimize scope indices when scopes only contain local bindings.
///
/// Each scope gets the index of its outer scope, plus one if the scope exists
/// at runtime. An outer scope comes before the scopes inside it, so its index
/// is final when they are numbered.
pub(crate) fn optimize_scope_indices(created_scopes: CreatedScopes) {
    for (scope, rule) in created_scopes.0 {
        let exists = match rule {
            IndexRule::IfEscaping => !scope.all_bindings_local(),
            IndexRule::Always => true,
            IndexRule::Fixed(exists) => exists,
        };
        let outer = scope
            .outer()
            .expect("a created scope has an outer scope")
            .scope_index();
        scope.set_index(outer + u32::from(exists));
    }
}

/// `GlobalDeclarationInstantiation ( script, env )`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-globaldeclarationinstantiation
///
/// # Errors
///
/// - If a duplicate lexical declaration is found.
fn global_declaration_instantiation(
    script: &Script,
    env: &Scope,
    interner: &Interner,
) -> Result<(), &'static str> {
    // 1. Let lexNames be the LexicallyDeclaredNames of script.
    let lex_names = lexically_declared_names(script);

    // 2. Let varNames be the VarDeclaredNames of script.
    let var_names = var_declared_names(script);

    // 3. For each element name of lexNames, do
    for name in lex_names {
        let name = name.to_js_string(interner);

        // Note: Our implementation differs from the spec here.
        // a. If env.HasVarDeclaration(name) is true, throw a SyntaxError exception.
        // b. If env.HasLexicalDeclaration(name) is true, throw a SyntaxError exception.
        if env.has_binding(&name) {
            return Err("duplicate lexical declaration");
        }
    }

    // 4. For each element name of varNames, do
    for name in var_names {
        let name = name.to_js_string(interner);

        // a. If env.HasLexicalDeclaration(name) is true, throw a SyntaxError exception.
        if env.has_lex_binding(&name) {
            return Err("duplicate lexical declaration");
        }
    }

    // 13. Let lexDeclarations be the LexicallyScopedDeclarations of script.
    // 14. Let privateEnv be null.
    // 15. For each element d of lexDeclarations, do
    for statement in &**script.statements() {
        // a. NOTE: Lexically declared names are only instantiated here but not initialized.
        // b. For each element dn of the BoundNames of d, do
        //     i. If IsConstantDeclaration of d is true, then
        //         1. Perform ? env.CreateImmutableBinding(dn, true).
        //     ii. Else,
        //         1. Perform ? env.CreateMutableBinding(dn, false).
        if let StatementListItem::Declaration(declaration) = statement {
            match declaration.as_ref() {
                Declaration::ClassDeclaration(class) => {
                    for name in bound_names(class.as_ref()) {
                        let name = name.to_js_string(interner);
                        drop(env.create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(LexicalDeclaration::Let(declaration)) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        drop(env.create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(
                    LexicalDeclaration::Const(declaration)
                    | LexicalDeclaration::Using(declaration)
                    | LexicalDeclaration::AwaitUsing(declaration),
                ) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        env.create_immutable_binding(name, true);
                    }
                }
                _ => {}
            }
        }
    }

    Ok(())
}

/// `BlockDeclarationInstantiation ( code, env )`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-blockdeclarationinstantiation
fn block_declaration_instantiation<'a, N>(
    block: &'a N,
    outer: &Scope,
    created_scopes: &mut CreatedScopes,
    interner: &Interner,
) -> Option<Scope>
where
    &'a N: Into<NodeRef<'a>>,
{
    // 1. Let declarations be the LexicallyScopedDeclarations of code.
    let declarations = lexically_scoped_declarations(block);

    // Most blocks declare nothing, so their scope is created on the first binding.
    let mut scope: Option<Scope> = None;
    let mut block_scope = || {
        scope
            .get_or_insert_with(|| {
                let scope = Scope::new(outer.clone(), false);
                created_scopes.push(&scope, IndexRule::IfEscaping);
                scope
            })
            .clone()
    };

    // 2. Let privateEnv be the running execution context's PrivateEnvironment.
    // Note: Private environments are currently handled differently.

    // 3. For each element d of declarations, do
    for d in &declarations {
        // i. If IsConstantDeclaration of d is true, then
        if let LexicallyScopedDeclaration::LexicalDeclaration(
            LexicalDeclaration::Const(d)
            | LexicalDeclaration::Using(d)
            | LexicalDeclaration::AwaitUsing(d),
        ) = d
        {
            // a. For each element dn of the BoundNames of d, do
            for dn in bound_names::<'_, VariableList>(d) {
                // 1. Perform ! env.CreateImmutableBinding(dn, true).
                let dn = dn.to_js_string(interner);
                block_scope().create_immutable_binding(dn, true);
            }
        }
        // ii. Else,
        else {
            // a. For each element dn of the BoundNames of d, do
            for dn in d.bound_names() {
                let dn = dn.to_js_string(interner);

                let scope = block_scope();

                #[cfg(not(feature = "annex-b"))]
                // 1. Perform ! env.CreateMutableBinding(dn, false). NOTE: This step is replaced in section B.3.2.6.
                drop(scope.create_mutable_binding(dn, false));

                #[cfg(feature = "annex-b")]
                // 1. If ! env.HasBinding(dn) is false, then
                if !scope.has_binding(&dn) {
                    // a. Perform  ! env.CreateMutableBinding(dn, false).
                    drop(scope.create_mutable_binding(dn, false));
                }
            }
        }
    }

    scope
}

/// `FunctionDeclarationInstantiation ( func, argumentsList )`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-functiondeclarationinstantiation
enum InstantiatedVarNames {
    Small(Vec<Sym>),
    Large(FxHashSet<Sym>),
}

impl InstantiatedVarNames {
    /// Linear scans are cheaper for the overwhelmingly common small function;
    /// switch before repeated membership checks become quadratic in a large
    /// generated/minified scope.
    const SET_THRESHOLD: usize = 32;

    fn new(initial: Vec<Sym>, additional_names: usize) -> Self {
        if initial.len().saturating_add(additional_names) >= Self::SET_THRESHOLD {
            Self::Large(initial.into_iter().collect())
        } else {
            Self::Small(initial)
        }
    }

    #[cfg(feature = "annex-b")]
    fn contains(&self, name: Sym) -> bool {
        match self {
            Self::Small(names) => names.contains(&name),
            Self::Large(names) => names.contains(&name),
        }
    }

    fn insert(&mut self, name: Sym) -> bool {
        match self {
            Self::Small(names) => {
                if names.contains(&name) {
                    false
                } else {
                    names.push(name);
                    true
                }
            }
            Self::Large(names) => names.insert(name),
        }
    }
}

fn function_declaration_instantiation(
    body: &FunctionBody,
    formals: &FormalParameterList,
    arrow: bool,
    strict: bool,
    function_scope: Scope,
    interner: &Interner,
) -> FunctionScopes {
    let mut scopes = FunctionScopes {
        function_scope,
        parameters_eval_scope: None,
        parameters_scope: None,
        lexical_scope: None,
        mapped_arguments_object: false,
        requires_function_scope: false,
    };

    // 1. Let calleeContext be the running execution context.
    // 2. Let code be func.[[ECMAScriptCode]].
    // 3. Let strict be func.[[Strict]].
    // 4. Let formals be func.[[FormalParameters]].

    // 5. Let parameterNames be the BoundNames of formals.
    let mut parameter_names = bound_names(formals);

    // 6. If parameterNames has any duplicate entries, let hasDuplicates be true. Otherwise, let hasDuplicates be false.
    // 7. Let simpleParameterList be IsSimpleParameterList of formals.

    // 8. Let hasParameterExpressions be ContainsExpression of formals.
    let has_parameter_expressions = formals.has_expressions();

    // 9. Let varNames be the VarDeclaredNames of code.
    let var_names = var_declared_names(body);

    // 10. Let varDeclarations be the VarScopedDeclarations of code.
    let var_declarations = var_scoped_declaration_refs(body);

    // 11. Let lexicalNames be the LexicallyDeclaredNames of code.
    let lexical_names = lexically_declared_names(body);

    // 12. Let functionNames be a new empty List.
    let mut function_names = Vec::new();

    // 13. Let functionsToInitialize be a new empty List.
    // let mut functions_to_initialize = Vec::new();

    // 14. For each element d of varDeclarations, in reverse List order, do
    for declaration in var_declarations.iter().rev() {
        // a. If d is neither a VariableDeclaration nor a ForBinding nor a BindingIdentifier, then
        // a.i. Assert: d is either a FunctionDeclaration, a GeneratorDeclaration, an AsyncFunctionDeclaration, or an AsyncGeneratorDeclaration.
        // a.ii. Let fn be the sole element of the BoundNames of d.
        let name = match declaration {
            VarScopedDeclarationRef::FunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::GeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncFunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncGeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::VariableDeclaration(_) => continue,
        };

        // a.iii. If functionNames does not contain fn, then
        if !function_names.contains(&name.sym()) {
            // 1. Insert fn as the first element of functionNames.
            function_names.push(name.sym());
        }
    }

    function_names.reverse();

    // 15. Let argumentsObjectNeeded be true.
    let mut arguments_object_needed = true;

    let arguments = Sym::ARGUMENTS;

    // 16. If func.[[ThisMode]] is lexical, then
    // 17. Else if parameterNames contains "arguments", then
    if arrow || parameter_names.contains(&arguments) {
        // 16.a. NOTE: Arrow functions never have an arguments object.
        // 16.b. Set argumentsObjectNeeded to false.
        // 17.a. Set argumentsObjectNeeded to false.
        arguments_object_needed = false;
    }
    // 18. Else if hasParameterExpressions is false, then
    else if !has_parameter_expressions {
        //a. If functionNames contains "arguments" or lexicalNames contains "arguments", then
        if function_names.contains(&arguments) || lexical_names.contains(&arguments) {
            // i. Set argumentsObjectNeeded to false.
            arguments_object_needed = false;
        }
    }

    // 19. If strict is true or hasParameterExpressions is false, then
    let env = if strict || !has_parameter_expressions {
        // a. NOTE: Only a single Environment Record is needed for the parameters,
        //    since calls to eval in strict mode code cannot create new bindings which are visible outside of the eval.
        // b. Let env be the LexicalEnvironment of calleeContext.
        scopes.function_scope.clone()
    }
    // 20. Else,
    else {
        // a. NOTE: A separate Environment Record is needed to ensure that bindings created by
        //    direct eval calls in the formal parameter list are outside the environment where parameters are declared.
        // b. Let calleeEnv be the LexicalEnvironment of calleeContext.
        // c. Let env be NewDeclarativeEnvironment(calleeEnv).
        // d. Assert: The VariableEnvironment of calleeContext is calleeEnv.
        // e. Set the LexicalEnvironment of calleeContext to env.
        let scope = Scope::new(scopes.function_scope.clone(), false);
        scopes.parameters_eval_scope = Some(scope.clone());
        scope
    };

    // `env` receives "arguments", the parameters and, without parameter
    // expressions, the var names. Duplicates make this an upper bound.
    let var_names_in_env = if has_parameter_expressions {
        0
    } else {
        var_names.len()
    };
    env.reserve_bindings(
        usize::from(arguments_object_needed) + parameter_names.len() + var_names_in_env,
    );

    // 22. If argumentsObjectNeeded is true, then
    //
    // NOTE(HalidOdat): Has been moved up, so "arguments" gets registered as
    //     the first binding in the environment with index 0.
    if arguments_object_needed {
        let arguments = arguments.to_js_string(interner);

        // c. If strict is true, then
        if strict {
            // i. Perform ! env.CreateImmutableBinding("arguments", false).
            // ii. NOTE: In strict mode code early errors prevent attempting to assign
            //           to this binding, so its mutability is not observable.
            env.create_immutable_binding(arguments.clone(), false);
        }
        // d. Else,
        else {
            // i. Perform ! env.CreateMutableBinding("arguments", false).
            drop(env.create_mutable_binding(arguments.clone(), false));
        }
        env.mark_initialized(&arguments);
    }

    // 21. For each String paramName of parameterNames, do
    for param_name in &parameter_names {
        let param_name = param_name.to_js_string(interner);

        // a. Let alreadyDeclared be ! env.HasBinding(paramName).
        let already_declared = env.has_binding(&param_name);

        // b. NOTE: Early errors ensure that duplicate parameter names can only occur in non-strict
        //    functions that do not have parameter default values or rest parameters.

        // c. If alreadyDeclared is false, then
        if !already_declared {
            // i. Perform ! env.CreateMutableBinding(paramName, false).
            drop(env.create_mutable_binding(param_name.clone(), false));

            // Without parameter expressions, every parameter has its value before any code
            // of the function runs.
            if !has_parameter_expressions {
                env.mark_initialized(&param_name);
            }

            // Note: In this case the function contains a mapped arguments object.
            // Because we do not track (yet) if the mapped arguments object escapes the function,
            // we have to assume that the binding might escape trough the arguments object.
            if arguments_object_needed && !strict && formals.is_simple() {
                scopes.mapped_arguments_object = true;
            }

            // Note: These steps are not necessary in our implementation.
            // ii. If hasDuplicates is true, then
            //     1. Perform ! env.InitializeBinding(paramName, undefined).
        }
    }

    // 22. If argumentsObjectNeeded is true, then
    if arguments_object_needed {
        // MOVED: a-e.
        //
        // NOTE(HalidOdat): Has been moved up, see comment above.

        // f. Let parameterBindings be the list-concatenation of parameterNames and « "arguments" ».
        parameter_names.push(arguments);
    }

    // 23. Else,
    //     a. Let parameterBindings be parameterNames.

    // 27. If hasParameterExpressions is false, then
    // 28. Else,
    // Without parameter expressions, `instantiated_var_names` takes the
    // parameter names over and `parameter_names` is left empty. The Annex B
    // check below then finds the parameters in `instantiated_var_names`.
    #[allow(unused_variables, unused_mut)]
    let (mut instantiated_var_names, mut var_env, parameter_names) = if has_parameter_expressions {
        // a. NOTE: A separate Environment Record is needed to ensure that closures created by
        //          expressions in the formal parameter list do not have
        //          visibility of declarations in the function body.
        // b. Let varEnv be NewDeclarativeEnvironment(env).
        let var_env = Scope::new(env.clone(), false);
        scopes.parameters_scope = Some(var_env.clone());

        // c. Set the VariableEnvironment of calleeContext to varEnv.

        // d. Let instantiatedVarNames be a new empty List.
        let mut instantiated_var_names = InstantiatedVarNames::new(Vec::new(), var_names.len());

        // e. For each element n of varNames, do
        for n in var_names {
            // i. If instantiatedVarNames does not contain n, then
            if instantiated_var_names.insert(n) {
                // 1. Append n to instantiatedVarNames. The specification uses
                //    a List; only membership is observed below, while binding
                //    creation still follows `var_names` order.

                let n_string = n.to_js_string(interner);

                // 2. Perform ! varEnv.CreateMutableBinding(n, false).
                drop(var_env.create_mutable_binding(n_string, false));
            }
        }

        (instantiated_var_names, var_env, parameter_names)
    } else {
        // a. NOTE: Only a single Environment Record is needed for the parameters and top-level vars.
        // b. Let instantiatedVarNames be a copy of the List parameterBindings.
        let mut instantiated_var_names =
            InstantiatedVarNames::new(parameter_names, var_names.len());

        // c. For each element n of varNames, do
        for n in var_names {
            // i. If instantiatedVarNames does not contain n, then
            if instantiated_var_names.insert(n) {
                // 1. Append n to instantiatedVarNames. See the membership-only
                //    representation note in the parameter-expression branch.

                let n = n.to_js_string(interner);

                // 2. Perform ! env.CreateMutableBinding(n, false).
                // 3. Perform ! env.InitializeBinding(n, undefined).
                drop(env.create_mutable_binding(n, true));
            }
        }

        // d. Let varEnv be env.
        (instantiated_var_names, env, Vec::new())
    };

    // 29. NOTE: Annex B.3.2.1 adds additional steps at this point.
    // 29. If strict is false, then
    #[cfg(feature = "annex-b")]
    if !strict {
        // a. For each FunctionDeclaration f that is directly contained in the StatementList
        //    of a Block, CaseClause, or DefaultClause, do
        for f in annex_b_function_declarations_names(body) {
            // i. Let F be StringValue of the BindingIdentifier of f.
            // ii. If replacing the FunctionDeclaration f with a VariableStatement that has F
            //     as a BindingIdentifier would not produce any Early Errors
            //     for func and parameterNames does not contain F, then
            if !lexical_names.contains(&f) && !parameter_names.contains(&f) {
                // 1. NOTE: A var binding for F is only instantiated here if it is neither a
                //    VarDeclaredName, the name of a formal parameter, or another FunctionDeclaration.

                // 2. If initializedBindings does not contain F and F is not "arguments", then
                if !instantiated_var_names.contains(f) && f != arguments {
                    let f_string = f.to_js_string(interner);

                    // a. Perform ! varEnv.CreateMutableBinding(F, false).
                    // b. Perform ! varEnv.InitializeBinding(F, undefined).
                    drop(var_env.create_mutable_binding(f_string, false));

                    // c. Append F to instantiatedVarNames.
                    instantiated_var_names.insert(f);
                }
            }
        }
    }

    // 30. If strict is false, then
    // 31. Else,
    let mut lexical_scope = None;
    let mut lex_env = || {
        if strict {
            // a. Let lexEnv be varEnv.
            var_env.clone()
        } else {
            // a. Let lexEnv be NewDeclarativeEnvironment(varEnv).
            // b. NOTE: Non-strict functions use a separate Environment Record for top-level lexical
            //    declarations so that a direct eval can determine whether any var scoped declarations
            //    introduced by the eval code conflict with pre-existing top-level lexically scoped declarations.
            //    This is not needed for strict functions because a strict direct eval always
            //    places all declarations into a new Environment Record.
            // Most functions declare no lexical names, so the scope is created on the first one.
            lexical_scope
                .get_or_insert_with(|| Scope::new(var_env.clone(), false))
                .clone()
        }
    };

    // 32. Set the LexicalEnvironment of calleeContext to lexEnv.
    // 33. Let lexDeclarations be the LexicallyScopedDeclarations of code.
    // 34. For each element d of lexDeclarations, do
    //     a. NOTE: A lexically declared name cannot be the same as a function/generator declaration,
    //        formal parameter, or a var name. Lexically declared names are only instantiated here but not initialized.
    //     b. For each element dn of the BoundNames of d, do
    //         i. If IsConstantDeclaration of d is true, then
    //             1. Perform ! lexEnv.CreateImmutableBinding(dn, true).
    //         ii. Else,
    //             1. Perform ! lexEnv.CreateMutableBinding(dn, false).
    for statement in body.statements() {
        if let StatementListItem::Declaration(declaration) = statement {
            match declaration.as_ref() {
                Declaration::ClassDeclaration(class) => {
                    for name in bound_names(class.as_ref()) {
                        let name = name.to_js_string(interner);
                        drop(lex_env().create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(LexicalDeclaration::Let(declaration)) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        drop(lex_env().create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(
                    LexicalDeclaration::Const(declaration)
                    | LexicalDeclaration::Using(declaration)
                    | LexicalDeclaration::AwaitUsing(declaration),
                ) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        lex_env().create_immutable_binding(name, true);
                    }
                }
                _ => {}
            }
        }
    }

    // 35. Let privateEnv be the PrivateEnvironment of calleeContext.
    // 36. For each Parse Node f of functionsToInitialize, do

    scopes.lexical_scope = lexical_scope;

    // 37. Return unused.
    scopes
}

/// Abstract operation [`InitializeEnvironment ( )`][spec].
///
/// [spec]: https://tc39.es/ecma262/#sec-source-text-module-record-initialize-environment
fn module_instantiation(module: &Module, env: &Scope, interner: &Interner) {
    for entry in module.items().import_entries() {
        let local_name = entry.local_name().to_js_string(interner);
        env.create_immutable_binding(local_name, true);
    }
    let var_declarations = var_scoped_declaration_refs(module);
    let mut declared_var_names = FxHashSet::default();
    for var in var_declarations {
        for name in var.bound_names() {
            if declared_var_names.insert(name) {
                drop(env.create_mutable_binding(name.to_js_string(interner), false));
            }
        }
    }

    let lex_declarations = lexically_scoped_declarations(module);
    for declaration in lex_declarations {
        match declaration {
            LexicallyScopedDeclaration::FunctionDeclaration(f) => {
                let name = bound_names(f)[0].to_js_string(interner);
                drop(env.create_mutable_binding(name, false));
            }
            LexicallyScopedDeclaration::GeneratorDeclaration(g) => {
                let name = bound_names(g)[0].to_js_string(interner);
                drop(env.create_mutable_binding(name, false));
            }
            LexicallyScopedDeclaration::AsyncFunctionDeclaration(af) => {
                let name = bound_names(af)[0].to_js_string(interner);
                drop(env.create_mutable_binding(name, false));
            }
            LexicallyScopedDeclaration::AsyncGeneratorDeclaration(ag) => {
                let name = bound_names(ag)[0].to_js_string(interner);
                drop(env.create_mutable_binding(name, false));
            }
            LexicallyScopedDeclaration::ClassDeclaration(class) => {
                for name in bound_names(class) {
                    let name = name.to_js_string(interner);
                    drop(env.create_mutable_binding(name, false));
                }
            }
            LexicallyScopedDeclaration::LexicalDeclaration(
                LexicalDeclaration::Const(c)
                | LexicalDeclaration::Using(c)
                | LexicalDeclaration::AwaitUsing(c),
            ) => {
                for name in bound_names(c) {
                    let name = name.to_js_string(interner);
                    env.create_immutable_binding(name, true);
                }
            }
            LexicallyScopedDeclaration::LexicalDeclaration(LexicalDeclaration::Let(l)) => {
                for name in bound_names(l) {
                    let name = name.to_js_string(interner);
                    drop(env.create_mutable_binding(name, false));
                }
            }
            LexicallyScopedDeclaration::AssignmentExpression(expr) => {
                for name in bound_names(expr) {
                    let name = name.to_js_string(interner);
                    drop(env.create_mutable_binding(name, false));
                }
            }
        }
    }
}

/// This struct isused to store bindings created during the declaration of an eval ast node.
#[derive(Debug, Default)]
pub struct EvalDeclarationBindings {
    /// The Annex B function names that an eval ast node declares as variables.
    pub annex_b_function_names: Vec<IdentifierReference>,

    /// New function names created during the declaration of an eval ast node.
    pub new_function_names: FxHashMap<Identifier, IdentifierReference>,

    /// Variable names declared during the declaration of an eval ast node.
    pub declared_var_names: Vec<IdentifierReference>,
}

/// `EvalDeclarationInstantiation ( body, varEnv, lexEnv, privateEnv, strict )`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-evaldeclarationinstantiation
///
/// # Errors
///
/// * Returns a syntax error if a duplicate lexical declaration is found.
/// * Returns a syntax error if a variable declaration in an eval function already exists as a lexical variable.
#[allow(clippy::missing_panics_doc)]
pub(crate) fn eval_declaration_instantiation_scope(
    body: &Script,
    strict: bool,
    var_env: &Scope,
    lex_env: &Scope,
    #[allow(unused_variables)] annex_b_function_names: &[Sym],
    interner: &Interner,
) -> Result<EvalDeclarationBindings, String> {
    let mut result = EvalDeclarationBindings::default();

    // 2. Let varDeclarations be the VarScopedDeclarations of body.
    let var_declarations = var_scoped_declaration_refs(body);

    // 3. If strict is false, then
    if !strict {
        // 1. Let varNames be the VarDeclaredNames of body.
        let var_names = var_declared_names(body);

        // a. If varEnv is a Global Environment Record, then
        if var_env.is_global() {
            // i. For each element name of varNames, do
            for name in &var_names {
                let name = name.to_js_string(interner);

                // 1. If varEnv.HasLexicalDeclaration(name) is true, throw a SyntaxError exception.
                // 2. NOTE: eval will not create a global var declaration that would be shadowed by a global lexical declaration.
                if var_env.has_lex_binding(&name) {
                    return Err(format!(
                        "duplicate lexical declaration {}",
                        name.to_std_string_escaped()
                    ));
                }
            }
        }

        // b. Let thisEnv be lexEnv.
        let mut this_env = lex_env;

        // c. Assert: The following loop will terminate.
        // d. Repeat, while thisEnv is not varEnv,
        while this_env.scope_index() != var_env.scope_index() {
            // i. If thisEnv is not an Object Environment Record, then
            // 1. NOTE: The environment of with statements cannot contain any lexical
            //    declaration so it doesn't need to be checked for var/let hoisting conflicts.
            // 2. For each element name of varNames, do
            for name in &var_names {
                let name = interner.resolve_expect(*name).utf16().into();

                // a. If ! thisEnv.HasBinding(name) is true, then
                //    (Annex B.3.5 allows var declarations in direct eval to shadow a simple `catch (ident)` parameter.)
                if this_env.has_binding(&name)
                    && !(cfg!(feature = "annex-b") && this_env.is_catch_identifier(&name))
                {
                    // i. Throw a SyntaxError exception.
                    // ii. NOTE: Annex B.3.4 defines alternate semantics for the above step.
                    return Err(format!(
                        "variable declaration {} in eval function already exists as a lexical variable",
                        name.to_std_string_escaped()
                    ));
                }
                // b. NOTE: A direct eval will not hoist var declaration over a like-named lexical declaration.
            }

            // ii. Set thisEnv to thisEnv.[[OuterEnv]].
            if let Some(outer) = this_env.outer() {
                this_env = outer;
            } else {
                break;
            }
        }
    }

    // NOTE: These steps depend on the current environment state are done before bytecode compilation,
    //       in `eval_declaration_instantiation_context`.
    //
    // SKIP: 4. Let privateIdentifiers be a new empty List.
    // SKIP: 5. Let pointer be privateEnv.
    // SKIP: 6. Repeat, while pointer is not null,
    //           a. For each Private Name binding of pointer.[[Names]], do
    //               i. If privateIdentifiers does not contain binding.[[Description]],
    //                  append binding.[[Description]] to privateIdentifiers.
    //           b. Set pointer to pointer.[[OuterPrivateEnvironment]].
    // SKIP: 7. If AllPrivateIdentifiersValid of body with argument privateIdentifiers is false, throw a SyntaxError exception.

    // 8. Let functionsToInitialize be a new empty List.
    let mut functions_to_initialize = Vec::new();

    // 9. Let declaredFunctionNames be a new empty List.
    let mut declared_function_names = Vec::new();

    // 10. For each element d of varDeclarations, in reverse List order, do
    for declaration in var_declarations.iter().rev() {
        // a. If d is not either a VariableDeclaration, a ForBinding, or a BindingIdentifier, then
        // a.i. Assert: d is either a FunctionDeclaration, a GeneratorDeclaration, an AsyncFunctionDeclaration, or an AsyncGeneratorDeclaration.
        // a.ii. NOTE: If there are multiple function declarations for the same name, the last declaration is used.
        // a.iii. Let fn be the sole element of the BoundNames of d.
        let name = match &declaration {
            VarScopedDeclarationRef::FunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::GeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncFunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncGeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::VariableDeclaration(_) => continue,
        };
        // a.iv. If declaredFunctionNames does not contain fn, then
        if !declared_function_names.contains(&name.sym()) {
            // 1. If varEnv is a Global Environment Record, then
            // 2. Append fn to declaredFunctionNames.
            declared_function_names.push(name.sym());

            // 3. Insert d as the first element of functionsToInitialize.
            functions_to_initialize.push(*declaration);
        }
    }

    functions_to_initialize.reverse();

    // 11. NOTE: Annex B.3.2.3 adds additional steps at this point.
    // 11. If strict is false, then
    #[cfg(feature = "annex-b")]
    if !strict {
        // NOTE: This diviates from the specification, we split the first part of defining the annex-b names
        //       in `eval_declaration_instantiation_context`, because it depends on the context.
        if !var_env.is_global() {
            for name in annex_b_function_names {
                let f = name.to_js_string(interner);
                // i. Let bindingExists be ! varEnv.HasBinding(F).
                // ii. If bindingExists is false, then
                if !var_env.has_binding(&f) {
                    // i. Perform ! varEnv.CreateMutableBinding(F, true).
                    // ii. Perform ! varEnv.InitializeBinding(F, undefined).
                    drop(var_env.create_mutable_binding(f.clone(), true));
                    var_env.mark_eval_binding(&f);
                }

                // NOTE: The scope is shared by all calls of the function, so a
                //       binding can exist here that the current call does not
                //       have. The bytecode initializes it if it has to.
                let binding = var_env
                    .get_binding_reference(&f)
                    .expect("binding must exist");
                result.annex_b_function_names.push(IdentifierReference::new(
                    binding.locator(),
                    !var_env.is_function(),
                    true,
                ));
            }
        }
    }

    // 12. Let declaredVarNames be a new empty List.
    let mut declared_var_names = Vec::new();

    // 13. For each element d of varDeclarations, do
    for declaration in var_declarations {
        // a. If d is either a VariableDeclaration, a ForBinding, or a BindingIdentifier, then
        let VarScopedDeclarationRef::VariableDeclaration(declaration) = declaration else {
            continue;
        };

        // a.i. For each String vn of the BoundNames of d, do
        for name in bound_names(declaration) {
            // 1. If declaredFunctionNames does not contain vn, then
            if !declared_function_names.contains(&name) {
                // a. If varEnv is a Global Environment Record, then
                // b. If declaredVarNames does not contain vn, then
                if !declared_var_names.contains(&name) {
                    // i. Append vn to declaredVarNames.
                    declared_var_names.push(name);
                }
            }
        }
    }

    // 14. NOTE: No abnormal terminations occur after this algorithm step unless varEnv is a
    //           Global Environment Record and the global object is a Proxy exotic object.

    // 15. Let lexDeclarations be the LexicallyScopedDeclarations of body.
    // 16. For each element d of lexDeclarations, do
    for statement in &**body.statements() {
        // a. NOTE: Lexically declared names are only instantiated here but not initialized.
        // b. For each element dn of the BoundNames of d, do
        //     i. If IsConstantDeclaration of d is true, then
        //         1. Perform ? lexEnv.CreateImmutableBinding(dn, true).
        //     ii. Else,
        //         1. Perform ? lexEnv.CreateMutableBinding(dn, false).
        if let StatementListItem::Declaration(declaration) = statement {
            match declaration.as_ref() {
                Declaration::ClassDeclaration(class) => {
                    for name in bound_names(class.as_ref()) {
                        let name = name.to_js_string(interner);
                        drop(lex_env.create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(LexicalDeclaration::Let(declaration)) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        drop(lex_env.create_mutable_binding(name, false));
                    }
                }
                Declaration::Lexical(
                    LexicalDeclaration::Const(declaration)
                    | LexicalDeclaration::Using(declaration)
                    | LexicalDeclaration::AwaitUsing(declaration),
                ) => {
                    for name in bound_names(declaration) {
                        let name = name.to_js_string(interner);
                        lex_env.create_immutable_binding(name, true);
                    }
                }
                _ => {}
            }
        }
    }

    // 17. For each Parse Node f of functionsToInitialize, do
    for function in functions_to_initialize {
        // a. Let fn be the sole element of the BoundNames of f.
        let name = match &function {
            VarScopedDeclarationRef::FunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::GeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncFunctionDeclaration(f) => f.name(),
            VarScopedDeclarationRef::AsyncGeneratorDeclaration(f) => f.name(),
            VarScopedDeclarationRef::VariableDeclaration(_) => {
                continue;
            }
        };

        // c. If varEnv is a Global Environment Record, then
        // d. Else,
        if !var_env.is_global() {
            // b. Let fo be InstantiateFunctionObject of f with arguments lexEnv and privateEnv.
            let n = name.to_js_string(interner);

            // i. Let bindingExists be ! varEnv.HasBinding(fn).
            let binding_exists = var_env.has_binding(&n);

            // ii. If bindingExists is false, then
            // iii. Else,
            if binding_exists {
                // 1. Perform ! varEnv.SetMutableBinding(fn, fo, false).
                let binding = var_env.set_mutable_binding(n).expect("must not fail");
                result.new_function_names.insert(
                    name,
                    IdentifierReference::new(binding.locator(), !var_env.is_function(), true),
                );
            } else {
                // 1. NOTE: The following invocation cannot return an abrupt completion because of the validation preceding step 14.
                // 2. Perform ! varEnv.CreateMutableBinding(fn, true).
                // 3. Perform ! varEnv.InitializeBinding(fn, fo).
                let binding = var_env.create_mutable_binding(n.clone(), !strict);
                if !strict {
                    var_env.mark_eval_binding(&n);
                }
                result.new_function_names.insert(
                    name,
                    IdentifierReference::new(binding, !var_env.is_function(), true),
                );
            }
        }
    }

    // 18. For each String vn of declaredVarNames, do
    for name in declared_var_names {
        // a. If varEnv is a Global Environment Record, then
        // b. Else,
        if !var_env.is_global() {
            let name = name.to_js_string(interner);

            // i. Let bindingExists be ! varEnv.HasBinding(vn).
            let binding_exists = var_env.has_binding(&name);

            // ii. If bindingExists is false, then
            if !binding_exists {
                // 1. NOTE: The following invocation cannot return an abrupt completion because of the validation preceding step 14.
                // 2. Perform ! varEnv.CreateMutableBinding(vn, true).
                // 3. Perform ! varEnv.InitializeBinding(vn, undefined).
                drop(var_env.create_mutable_binding(name.clone(), true));
                if !strict {
                    var_env.mark_eval_binding(&name);
                }
            }

            let binding = var_env
                .get_binding_reference(&name)
                .expect("binding must exist");
            result.declared_var_names.push(IdentifierReference::new(
                binding.locator(),
                !var_env.is_function(),
                true,
            ));
        }
    }

    // 19. Return unused.
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LinearPosition, LinearSpan, Position, Span, Statement, StatementList,
        declaration::Variable,
        expression::{Call, literal::Literal},
        statement::Return,
    };

    #[test]
    fn eval_nested_function_keeps_local_bindings_unless_it_contains_direct_eval() {
        let mut interner = Interner::default();
        let x_sym = interner.get_or_intern("x");
        let y_sym = interner.get_or_intern("y");
        let span = Span::new(Position::new(1, 1), Position::new(1, 1));
        let linear_pos = LinearPosition::new(0);
        let linear = LinearSpan::new(linear_pos, linear_pos);

        // Plain arrow inside eval: `() => { let x = 1; return x; }`
        let plain_arrow = ArrowFunction::new(
            None,
            FormalParameterList::default(),
            FunctionBody::new(
                StatementList::new(
                    [
                        StatementListItem::Declaration(Box::new(Declaration::Lexical(
                            LexicalDeclaration::Let(
                                VariableList::try_from(vec![Variable::from_identifier(
                                    Identifier::new(x_sym, span),
                                    Some(Expression::Literal(Literal::new(1i32, span))),
                                )])
                                .unwrap(),
                            ),
                        ))),
                        StatementListItem::Statement(
                            Statement::Return(Return::new(Some(Expression::Identifier(
                                Identifier::new(x_sym, span),
                            ))))
                            .into(),
                        ),
                    ],
                    linear_pos,
                    false,
                ),
                span,
            ),
            linear,
            span,
        );

        // Nested arrow with direct eval inside eval: `() => { let y = 1; return eval("y"); }`
        let eval_arrow = ArrowFunction::new(
            None,
            FormalParameterList::default(),
            FunctionBody::new(
                StatementList::new(
                    [
                        StatementListItem::Declaration(Box::new(Declaration::Lexical(
                            LexicalDeclaration::Let(
                                VariableList::try_from(vec![Variable::from_identifier(
                                    Identifier::new(y_sym, span),
                                    Some(Expression::Literal(Literal::new(1i32, span))),
                                )])
                                .unwrap(),
                            ),
                        ))),
                        StatementListItem::Statement(
                            Statement::Return(Return::new(Some(Expression::Call(Call::new(
                                Expression::Identifier(Identifier::new(Sym::EVAL, span)),
                                Box::new([]),
                                span,
                            )))))
                            .into(),
                        ),
                    ],
                    linear_pos,
                    false,
                ),
                span,
            ),
            linear,
            span,
        );

        let mut script = Script::new(StatementList::new(
            [
                StatementListItem::Statement(
                    Statement::Expression(Expression::ArrowFunction(Box::new(plain_arrow))).into(),
                ),
                StatementListItem::Statement(
                    Statement::Expression(Expression::ArrowFunction(Box::new(eval_arrow))).into(),
                ),
            ],
            linear_pos,
            false,
        ));

        let global = Scope::new_global();
        let eval_lex = Scope::new(global.clone(), false);
        script
            .analyze_scope_eval(false, &global, &eval_lex, &global, &[], &interner)
            .expect("eval scope analysis must succeed");

        let items = script.statements().statements();
        let StatementListItem::Statement(stmt0) = &items[0] else {
            panic!("expected statement");
        };
        let Statement::Expression(Expression::ArrowFunction(plain)) = stmt0.as_ref() else {
            panic!("expected plain arrow");
        };
        assert!(
            plain.scopes().body_scope().all_bindings_local(),
            "nested arrow inside eval without its own direct eval must keep local bindings in registers"
        );
        assert!(plain.scopes().function_scope().all_bindings_local());
        assert!(!plain.scopes().requires_function_scope());

        let StatementListItem::Statement(stmt1) = &items[1] else {
            panic!("expected statement");
        };
        let Statement::Expression(Expression::ArrowFunction(with_eval)) = stmt1.as_ref() else {
            panic!("expected eval arrow");
        };
        assert!(
            !with_eval.scopes().body_scope().all_bindings_local(),
            "nested arrow containing its own direct eval must still escape its local bindings"
        );
        assert!(with_eval.scopes().requires_function_scope());
    }
}

use super::{BindingAccessOpcode, ByteCompiler, Register, ToJsString};
use crate::{
    JsString, SpannedSourceText, js_string,
    optimizer::OptimizerOptions,
    vm::{CodeBlock, CodeBlockFlags, opcode::BindingOpcode},
};
use boa_ast::{
    Expression, LinearSpan,
    expression::Identifier,
    function::{
        ClassDeclaration, ClassElement, ClassElementName, ClassExpression, FormalParameterList,
        FunctionExpression,
    },
    property::{MethodDefinitionKind, PropertyName},
    scope::Scope,
};
use boa_gc::Gc;
use boa_interner::Sym;
use thin_vec::ThinVec;

// Static class elements that are initialized at a later time in the class creation.
enum StaticElement {
    // A static class block with it's function code.
    StaticBlock(Gc<CodeBlock>),

    // A static class field with it's function code, an optional name index and the information if the function is an anonymous function.
    StaticField {
        code: Gc<CodeBlock>,
        name_index: StaticFieldName,
        is_anonymous_function: bool,
    },
}

enum StaticFieldName {
    PrivateName(u32),
    Index(u32),
    Register(Register),
}

/// How an instance field of a class is initialized.
#[derive(Debug, Clone, PartialEq)]
enum FieldPlan {
    /// The field has its own record: a value, or a function for this field alone.
    Own,
    /// The field is the first of a run of fields that one function initializes. The run
    /// holds the indices of their elements, in the order of the source.
    FirstOfRun(Vec<usize>),
    /// The function of an earlier field initializes this field.
    InRun,
}

/// Whether a field initializer is missing or a literal. Evaluating it cannot be observed,
/// so the class keeps its value.
fn is_literal_initializer(initializer: Option<&Expression>) -> bool {
    matches!(initializer, None | Some(Expression::Literal(_)))
}

/// Plans how the instance fields of a class are initialized, one entry for each element.
///
/// Calling a function for every field of every object costs a frame each time, so the
/// fields between the first and the last that need a function share one, which defines
/// them in the order of the source. A field can be in such a run when its name is known at
/// compile time and its initializer needs no environment of its own. Fields with a literal
/// at either end of a run keep their value in the class, which needs no call.
fn plan_fields(elements: &[ClassElement]) -> Vec<FieldPlan> {
    fn close(run: &mut Vec<(usize, bool)>, plan: &mut [FieldPlan]) {
        let first = run.iter().position(|&(_, literal)| !literal);
        let last = run.iter().rposition(|&(_, literal)| !literal);
        if let (Some(first), Some(last)) = (first, last) {
            let members: Vec<usize> = run[first..=last].iter().map(|&(index, _)| index).collect();
            for &index in &members[1..] {
                plan[index] = FieldPlan::InRun;
            }
            let first = members[0];
            plan[first] = FieldPlan::FirstOfRun(members);
        }
        run.clear();
    }

    let mut plan = vec![FieldPlan::Own; elements.len()];
    // The fields of the current run: their element index, and whether their initializer
    // is a literal.
    let mut run = Vec::new();
    for (index, element) in elements.iter().enumerate() {
        let (initializer, scope, name_is_known) = match element {
            ClassElement::FieldDefinition(field) => (
                field.initializer(),
                field.scope(),
                matches!(field.name(), PropertyName::Literal(_)),
            ),
            ClassElement::PrivateFieldDefinition(field) => {
                (field.initializer(), field.scope(), true)
            }
            // Methods and static elements are not in `[[Fields]]`, so they do not end a run.
            _ => continue,
        };
        if name_is_known && !scope.exists_at_runtime() {
            run.push((index, is_literal_initializer(initializer)));
        } else {
            close(&mut run, &mut plan);
        }
    }
    close(&mut run, &mut plan);
    plan
}

/// Describes the complete specification of a class.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ClassSpec<'a> {
    name: Option<Identifier>,
    super_ref: Option<&'a Expression>,
    constructor: Option<&'a FunctionExpression>,
    elements: &'a [ClassElement],
    has_binding_identifier: bool,
    name_scope: Option<&'a Scope>,
    is_expression: bool,
    linear_span: LinearSpan,
}

impl<'a> From<&'a ClassDeclaration> for ClassSpec<'a> {
    fn from(class: &'a ClassDeclaration) -> Self {
        Self {
            name: Some(class.name()),
            super_ref: class.super_ref(),
            constructor: class.constructor(),
            elements: class.elements(),
            has_binding_identifier: true,
            name_scope: Some(class.name_scope()),
            is_expression: false,
            linear_span: class.linear_span(),
        }
    }
}

impl<'a> From<&'a ClassExpression> for ClassSpec<'a> {
    fn from(class: &'a ClassExpression) -> Self {
        Self {
            name: class.name(),
            super_ref: class.super_ref(),
            constructor: class.constructor(),
            elements: class.elements(),
            has_binding_identifier: class.name().is_some(),
            name_scope: class.name_scope(),
            is_expression: true,
            linear_span: class.linear_span(),
        }
    }
}

impl ByteCompiler<'_> {
    /// This function compiles a class declaration or expression.
    ///
    /// The compilation of a class declaration and expression is mostly equal.
    /// A class declaration binds the resulting class object to it's identifier.
    /// A class expression leaves the resulting class object on the stack for following operations.
    /// Store the initial value of an instance field in a new register, if its initializer is
    /// missing or a literal. Evaluating such an initializer cannot be observed, so the field
    /// needs no initializer function, and creating an object calls none.
    fn compile_literal_field_initializer(
        &mut self,
        initializer: Option<&Expression>,
    ) -> Option<Register> {
        if !is_literal_initializer(initializer) {
            return None;
        }
        let value = self.register_allocator.alloc();
        match initializer {
            Some(node) => self.compile_expr(node, &value),
            None => self.bytecode.emit_store_undefined(value.variable()),
        }
        Some(value)
    }

    /// Compile the function that initializes a run of fields of a class, and push it to the
    /// class. `run` holds the indices of the fields in `elements`.
    ///
    /// Each field runs in its own scope, which needs no environment. A public field has a
    /// name known at compile time.
    fn compile_field_run(
        &mut self,
        elements: &[ClassElement],
        run: &[usize],
        class_name: &JsString,
        class: &Register,
        lazy_optimizations: OptimizerOptions,
    ) {
        let mut compiler = ByteCompiler::new(
            class_name.clone(),
            true,
            self.json_parse,
            self.variable_scope.clone(),
            self.lexical_scope.clone(),
            false,
            false,
            self.interner,
            self.in_with,
            self.spanned_source_text.clone_only_source(),
            self.source_path.clone(),
        );
        compiler.lazy_functions.clone_from(&self.lazy_functions);
        compiler.lazy_optimizations = lazy_optimizations;
        compiler.code_block_flags |= CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER;

        let this = compiler.register_allocator.alloc();
        compiler.bytecode.emit_this(this.variable());
        for &index in run {
            let (initializer, scope) = match &elements[index] {
                ClassElement::FieldDefinition(field) => (field.initializer(), field.scope()),
                ClassElement::PrivateFieldDefinition(field) => (field.initializer(), field.scope()),
                _ => continue,
            };
            compiler.variable_scope = scope.clone();
            compiler.lexical_scope = scope.clone();
            let value = compiler.register_allocator.alloc();
            match initializer {
                Some(node) => compiler.compile_expr(node, &value),
                None => compiler.bytecode.emit_store_undefined(value.variable()),
            }
            match &elements[index] {
                ClassElement::FieldDefinition(field) => {
                    if let PropertyName::Literal(name) = field.name() {
                        if initializer.is_some_and(Expression::is_anonymous_function_definition) {
                            let key = compiler.register_allocator.alloc();
                            compiler.emit_store_interned_string(name.sym(), &key);
                            compiler.bytecode.emit_set_function_name(
                                value.variable(),
                                key.variable(),
                                0u32.into(),
                            );
                            compiler.register_allocator.dealloc(key);
                        }
                        let name_index = compiler.get_or_insert_name(name.sym());
                        compiler.emit_define_own_property_by_name_ic(
                            this.variable(),
                            value.variable(),
                            name_index,
                        );
                    }
                }
                ClassElement::PrivateFieldDefinition(field) => {
                    let name_index = compiler.get_or_insert_private_name(*field.name());
                    compiler.bytecode.emit_define_private_field(
                        this.variable(),
                        value.variable(),
                        name_index.into(),
                    );
                }
                _ => {}
            }
            compiler.register_allocator.dealloc(value);
        }
        compiler.register_allocator.dealloc(this);

        let code = Gc::new(compiler.finish());
        let index = self.push_function_to_constants(code);
        let function = self.register_allocator.alloc();
        self.emit_get_function(&function, index);
        self.bytecode
            .emit_push_class_field_initializer(class.variable(), function.variable());
        self.register_allocator.dealloc(function);
    }

    /// Enter the scope of a field initializer that has a function of its own. The function
    /// gets an environment if the scope exists at runtime.
    fn enter_field_scope(&mut self, scope: &Scope) {
        if scope.exists_at_runtime() {
            self.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
            let _ = self.push_scope(scope);
        } else {
            self.variable_scope = scope.clone();
            self.lexical_scope = scope.clone();
        }
    }

    pub(crate) fn compile_class(&mut self, class: ClassSpec<'_>, dst: Option<&Register>) {
        // A static block can hold another class.
        boa_ast::stack::maybe_grow(|| self.compile_class_impl(class, dst));
    }

    fn compile_class_impl(&mut self, class: ClassSpec<'_>, dst: Option<&Register>) {
        // 11.2.2 Strict Mode Code - <https://tc39.es/ecma262/#sec-strict-mode-code>
        //  - All parts of a ClassDeclaration or a ClassExpression are strict mode code.
        let strict = self.strict();
        let strict_range_start = (!strict).then(|| self.next_opcode_location().as_u32());
        self.code_block_flags |= CodeBlockFlags::STRICT;

        let class_name = class
            .name
            .map_or(Sym::EMPTY_STRING, Identifier::sym)
            .to_js_string(self.interner());

        let outer_scope = self.push_declarative_scope(class.name_scope);

        // The source text of the class constructor is the whole class, from `class` to `}`.
        let spanned_source_text =
            SpannedSourceText::new(self.source_text(), Some(class.linear_span));
        let mut compiler = ByteCompiler::new(
            class_name.clone(),
            true,
            self.json_parse,
            self.variable_scope.clone(),
            self.lexical_scope.clone(),
            false,
            false,
            self.interner,
            self.in_with,
            spanned_source_text,
            self.source_path.clone(),
        );
        compiler.lazy_functions.clone_from(&self.lazy_functions);
        let lazy_optimizations = if class.is_expression {
            self.expression_lazy_optimizations()
        } else {
            self.lazy_optimizations
        };
        compiler.lazy_optimizations = lazy_optimizations;

        compiler.code_block_flags |= CodeBlockFlags::IS_CLASS_CONSTRUCTOR;

        if let Some(expr) = &class.constructor {
            // As for a function, the scope analysis decides whether the constructor
            // needs an environment. It always does in a derived class.
            if expr.scopes().requires_function_scope() {
                compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
                let _ = compiler.push_scope(expr.scopes().function_scope());
            } else {
                compiler.variable_scope = expr.scopes().function_scope().clone();
                compiler.lexical_scope = expr.scopes().function_scope().clone();
            }

            compiler.length = expr.parameters().length();
            compiler.params = expr.parameters().clone();
            compiler.parameter_scope = expr.scopes().parameter_scope();

            compiler.function_declaration_instantiation(
                expr.body(),
                expr.parameters(),
                false,
                true,
                false,
                expr.scopes(),
            );

            {
                let mut compiler = compiler.position_guard(expr);
                compiler.compile_statement_list_with_resources(
                    expr.body().statement_list(),
                    false,
                    false,
                );
            }
        } else if class.super_ref.is_some() {
            // We push an empty, unused function scope since the compiler expects a function scope.
            compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
            let _ = compiler.push_scope(&Scope::new(compiler.lexical_scope.clone(), true));
            let value = compiler.register_allocator.alloc();
            compiler.bytecode.emit_super_call_derived();
            compiler.pop_into_register(&value);
            compiler.bytecode.emit_bind_this_value(value.variable());
            compiler.bytecode.emit_set_accumulator(value.variable());
            compiler.register_allocator.dealloc(value);
        }
        // The default constructor of a base class does nothing, so it needs no environment.

        // 17. If ClassHeritageopt is present, set F.[[ConstructorKind]] to derived.
        compiler.code_block_flags.set(
            CodeBlockFlags::IS_DERIVED_CONSTRUCTOR,
            class.super_ref.is_some(),
        );

        let code = Gc::new(compiler.finish());
        let index = self.push_function_to_constants(code);

        let class_register = self.register_allocator.alloc();
        self.emit_get_function(&class_register, index);

        let prototype_register = self.register_allocator.alloc();

        if let Some(node) = class.super_ref {
            self.compile_expr(node, &prototype_register);
            self.bytecode.emit_store_class_prototype(
                prototype_register.variable(),
                class_register.variable(),
                prototype_register.variable(),
            );
        } else {
            self.bytecode
                .emit_store_undefined(prototype_register.variable());
        }

        let proto_register = self.register_allocator.alloc();

        self.bytecode.emit_set_class_prototype(
            proto_register.variable(),
            prototype_register.variable(),
            class_register.variable(),
        );
        self.register_allocator.dealloc(prototype_register);

        let mut name_indices = ThinVec::new();
        for element in class.elements {
            match element {
                ClassElement::MethodDefinition(m) => {
                    if let ClassElementName::PrivateName(name) = m.name() {
                        let index = self.get_or_insert_private_name(*name);
                        name_indices.push(index);
                    }
                }
                ClassElement::PrivateFieldDefinition(field)
                | ClassElement::PrivateStaticFieldDefinition(field) => {
                    let index = self.get_or_insert_private_name(*field.name());
                    name_indices.push(index);
                }
                _ => {}
            }
        }
        // An exception in the class body leaves the class's private environment, so that the
        // names of later code in this frame do not resolve in it. An environment without names
        // cannot change a resolution, so a class without private names needs no handler.
        let has_private_names = !name_indices.is_empty();
        self.bytecode
            .emit_push_private_environment(class_register.variable(), name_indices);
        let private_environment_handler = has_private_names.then(|| self.push_handler());

        let mut static_elements = Vec::new();

        let field_plan = plan_fields(class.elements);
        for (element_index, element) in class.elements.iter().enumerate() {
            match &field_plan[element_index] {
                FieldPlan::Own => {}
                FieldPlan::InRun => continue,
                FieldPlan::FirstOfRun(run) => {
                    self.compile_field_run(
                        class.elements,
                        run,
                        &class_name,
                        &class_register,
                        lazy_optimizations,
                    );
                    continue;
                }
            }
            match element {
                ClassElement::MethodDefinition(m) => match m.name() {
                    ClassElementName::PropertyName(PropertyName::Literal(name)) => {
                        let index = self.get_or_insert_name(name.sym());
                        let method = self.method(m.into(), lazy_optimizations);

                        let object_register = if m.is_static() {
                            &class_register
                        } else {
                            &proto_register
                        };

                        match (m.is_static(), m.kind()) {
                            (true, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_define_class_static_getter_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                            (true, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_define_class_static_setter_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                            (true, _) => {
                                self.bytecode.emit_define_class_static_method_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                            (false, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_define_class_getter_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                            (false, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_define_class_setter_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                            (false, _) => {
                                self.bytecode.emit_define_class_method_by_name(
                                    method.variable(),
                                    object_register.variable(),
                                    index.into(),
                                );
                            }
                        }

                        self.register_allocator.dealloc(method);
                    }
                    ClassElementName::PropertyName(PropertyName::Computed(name)) => {
                        let key = self.register_allocator.alloc();
                        self.compile_expr(name, &key);
                        self.bytecode
                            .emit_to_property_key(key.variable(), key.variable());
                        let method = self.method(m.into(), lazy_optimizations);
                        let object_register = if m.is_static() {
                            &class_register
                        } else {
                            &proto_register
                        };

                        match (m.is_static(), m.kind()) {
                            (true, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_define_class_static_getter_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                            (true, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_define_class_static_setter_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                            (true, _) => {
                                self.bytecode.emit_define_class_static_method_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                            (false, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_define_class_getter_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                            (false, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_define_class_setter_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                            (false, _) => {
                                self.bytecode.emit_define_class_method_by_value(
                                    method.variable(),
                                    key.variable(),
                                    object_register.variable(),
                                );
                            }
                        }

                        self.register_allocator.dealloc(method);
                        self.register_allocator.dealloc(key);
                    }
                    ClassElementName::PrivateName(name) => {
                        let index = self.get_or_insert_private_name(*name);
                        let method = self.method(m.into(), lazy_optimizations);
                        match (m.is_static(), m.kind()) {
                            (true, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_set_private_getter(
                                    class_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                            (true, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_set_private_setter(
                                    class_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                            (true, _) => {
                                self.bytecode.emit_set_private_method(
                                    class_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                            (false, MethodDefinitionKind::Get) => {
                                self.bytecode.emit_push_class_private_getter(
                                    class_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                            (false, MethodDefinitionKind::Set) => {
                                self.bytecode.emit_push_class_private_setter(
                                    class_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                            (false, _) => {
                                self.bytecode.emit_push_class_private_method(
                                    class_register.variable(),
                                    proto_register.variable(),
                                    method.variable(),
                                    index.into(),
                                );
                            }
                        }
                        self.register_allocator.dealloc(method);
                    }
                },
                ClassElement::FieldDefinition(field) => {
                    let name = self.register_allocator.alloc();
                    match field.name() {
                        PropertyName::Literal(ident) => {
                            self.emit_store_interned_string(ident.sym(), &name);
                        }
                        PropertyName::Computed(expr) => {
                            self.compile_expr(expr, &name);
                        }
                    }
                    if let Some(value) = self.compile_literal_field_initializer(field.initializer())
                    {
                        self.bytecode.emit_push_class_field(
                            class_register.variable(),
                            name.variable(),
                            value.variable(),
                            0u32.into(),
                        );
                        self.register_allocator.dealloc(name);
                        self.register_allocator.dealloc(value);
                        continue;
                    }
                    let mut field_compiler = ByteCompiler::new(
                        js_string!(),
                        true,
                        self.json_parse,
                        self.variable_scope.clone(),
                        self.lexical_scope.clone(),
                        false,
                        false,
                        self.interner,
                        self.in_with,
                        self.spanned_source_text.clone_only_source(),
                        self.source_path.clone(),
                    );
                    field_compiler
                        .lazy_functions
                        .clone_from(&self.lazy_functions);
                    field_compiler.lazy_optimizations = lazy_optimizations;

                    field_compiler.enter_field_scope(field.scope());
                    let value = field_compiler.register_allocator.alloc();
                    let is_anonymous_function = if let Some(node) = &field.initializer() {
                        field_compiler.compile_expr(node, &value);
                        node.is_anonymous_function_definition()
                    } else {
                        field_compiler
                            .bytecode
                            .emit_store_undefined(value.variable());
                        false
                    };

                    field_compiler
                        .bytecode
                        .emit_set_accumulator(value.variable());
                    field_compiler.register_allocator.dealloc(value);

                    field_compiler.code_block_flags |= CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER;

                    let code = Gc::new(field_compiler.finish());
                    let index = self.push_function_to_constants(code);

                    let dst = self.register_allocator.alloc();
                    self.emit_get_function(&dst, index);
                    self.bytecode.emit_push_class_field(
                        class_register.variable(),
                        name.variable(),
                        dst.variable(),
                        is_anonymous_function.into(),
                    );
                    self.register_allocator.dealloc(name);
                    self.register_allocator.dealloc(dst);
                }
                ClassElement::PrivateFieldDefinition(field) => {
                    let name_index = self.get_or_insert_private_name(*field.name());
                    if let Some(value) = self.compile_literal_field_initializer(field.initializer())
                    {
                        self.bytecode.emit_push_class_field_private(
                            class_register.variable(),
                            value.variable(),
                            name_index.into(),
                        );
                        self.register_allocator.dealloc(value);
                        continue;
                    }
                    let mut field_compiler = ByteCompiler::new(
                        class_name.clone(),
                        true,
                        self.json_parse,
                        self.variable_scope.clone(),
                        self.lexical_scope.clone(),
                        false,
                        false,
                        self.interner,
                        self.in_with,
                        self.spanned_source_text.clone_only_source(),
                        self.source_path.clone(),
                    );
                    field_compiler
                        .lazy_functions
                        .clone_from(&self.lazy_functions);
                    field_compiler.lazy_optimizations = lazy_optimizations;
                    field_compiler.enter_field_scope(field.scope());
                    let value = field_compiler.register_allocator.alloc();
                    if let Some(node) = field.initializer() {
                        field_compiler.compile_expr(node, &value);
                    } else {
                        field_compiler
                            .bytecode
                            .emit_store_undefined(value.variable());
                    }
                    field_compiler
                        .bytecode
                        .emit_set_accumulator(value.variable());
                    field_compiler.register_allocator.dealloc(value);

                    field_compiler.code_block_flags |= CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER;

                    let code = Gc::new(field_compiler.finish());
                    let index = self.push_function_to_constants(code);
                    let dst = self.register_allocator.alloc();
                    self.emit_get_function(&dst, index);
                    self.bytecode.emit_push_class_field_private(
                        class_register.variable(),
                        dst.variable(),
                        name_index.into(),
                    );
                    self.register_allocator.dealloc(dst);
                }
                ClassElement::StaticFieldDefinition(field) => {
                    let name_index = match field.name() {
                        PropertyName::Literal(name) => {
                            StaticFieldName::Index(self.get_or_insert_name(name.sym()))
                        }
                        PropertyName::Computed(name) => {
                            let name_register = self.register_allocator.alloc();
                            self.compile_expr(name, &name_register);
                            StaticFieldName::Register(name_register)
                        }
                    };
                    let mut field_compiler = ByteCompiler::new(
                        class_name.clone(),
                        true,
                        self.json_parse,
                        self.variable_scope.clone(),
                        self.lexical_scope.clone(),
                        false,
                        false,
                        self.interner,
                        self.in_with,
                        self.spanned_source_text.clone_only_source(),
                        self.source_path.clone(),
                    );
                    field_compiler
                        .lazy_functions
                        .clone_from(&self.lazy_functions);
                    field_compiler.lazy_optimizations = lazy_optimizations;
                    field_compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
                    let _ = field_compiler.push_scope(field.scope());
                    let value = field_compiler.register_allocator.alloc();
                    let is_anonymous_function = if let Some(node) = &field.initializer() {
                        field_compiler.compile_expr(node, &value);
                        node.is_anonymous_function_definition()
                    } else {
                        field_compiler
                            .bytecode
                            .emit_store_undefined(value.variable());
                        false
                    };

                    field_compiler
                        .bytecode
                        .emit_set_accumulator(value.variable());
                    field_compiler.register_allocator.dealloc(value);

                    field_compiler.code_block_flags |= CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER;

                    let code = field_compiler.finish();
                    let code = Gc::new(code);

                    static_elements.push(StaticElement::StaticField {
                        code,
                        name_index,
                        is_anonymous_function,
                    });
                }
                ClassElement::PrivateStaticFieldDefinition(field) => {
                    let name_index = self.get_or_insert_private_name(*field.name());
                    let mut field_compiler = ByteCompiler::new(
                        class_name.clone(),
                        true,
                        self.json_parse,
                        self.variable_scope.clone(),
                        self.lexical_scope.clone(),
                        false,
                        false,
                        self.interner,
                        self.in_with,
                        self.spanned_source_text.clone_only_source(),
                        self.source_path.clone(),
                    );
                    field_compiler
                        .lazy_functions
                        .clone_from(&self.lazy_functions);
                    field_compiler.lazy_optimizations = lazy_optimizations;
                    field_compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
                    let _ = field_compiler.push_scope(field.scope());
                    let value = field_compiler.register_allocator.alloc();
                    let is_anonymous_function = if let Some(node) = &field.initializer() {
                        field_compiler.compile_expr(node, &value);
                        node.is_anonymous_function_definition()
                    } else {
                        field_compiler
                            .bytecode
                            .emit_store_undefined(value.variable());
                        false
                    };

                    field_compiler
                        .bytecode
                        .emit_set_accumulator(value.variable());
                    field_compiler.register_allocator.dealloc(value);

                    field_compiler.code_block_flags |= CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER;

                    let code = field_compiler.finish();
                    let code = Gc::new(code);

                    static_elements.push(StaticElement::StaticField {
                        code,
                        name_index: StaticFieldName::PrivateName(name_index),
                        is_anonymous_function,
                    });
                }
                ClassElement::StaticBlock(block) => {
                    let mut compiler = ByteCompiler::new(
                        Sym::EMPTY_STRING.to_js_string(self.interner()),
                        true,
                        false,
                        self.variable_scope.clone(),
                        self.lexical_scope.clone(),
                        false,
                        false,
                        self.interner,
                        self.in_with,
                        self.spanned_source_text.clone_only_source(),
                        self.source_path.clone(),
                    );
                    compiler.lazy_functions.clone_from(&self.lazy_functions);
                    compiler.lazy_optimizations = lazy_optimizations;
                    compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
                    let _ = compiler.push_scope(block.scopes().function_scope());

                    compiler.function_declaration_instantiation(
                        block.statements(),
                        &FormalParameterList::default(),
                        false,
                        true,
                        false,
                        block.scopes(),
                    );

                    {
                        let mut compiler = compiler.position_guard(block.statements());
                        compiler.compile_statement_list_with_resources(
                            block.statements().statement_list(),
                            false,
                            false,
                        );
                    }

                    let code = Gc::new(compiler.finish());
                    static_elements.push(StaticElement::StaticBlock(code));
                }
            }
        }

        if let Some(scope) = class.name_scope {
            let binding = scope.get_identifier_reference(class_name.clone());
            let index = self.insert_binding(binding);
            self.emit_binding_access(
                BindingAccessOpcode::PutLexicalValue,
                &index,
                &class_register,
            );
        }

        for element in static_elements {
            match element {
                StaticElement::StaticBlock(code) => {
                    let index = self.push_function_to_constants(code);
                    let function = self.register_allocator.alloc();
                    self.emit_get_function(&function, index);
                    self.bytecode
                        .emit_set_home_object(function.variable(), class_register.variable());
                    self.push_from_register(&class_register);
                    self.push_from_register(&function);
                    self.register_allocator.dealloc(function);
                    self.bytecode.emit_call(0u32.into());
                    self.bytecode.emit_pop();
                }
                StaticElement::StaticField {
                    code,
                    name_index,
                    is_anonymous_function,
                } => {
                    let index = self.push_function_to_constants(code);
                    let function = self.register_allocator.alloc();
                    self.emit_get_function(&function, index);
                    self.bytecode
                        .emit_set_home_object(function.variable(), class_register.variable());
                    self.push_from_register(&class_register);
                    self.push_from_register(&function);
                    self.register_allocator.dealloc(function);
                    self.bytecode.emit_call(0u32.into());
                    let value = self.register_allocator.alloc();
                    self.pop_into_register(&value);
                    match name_index {
                        StaticFieldName::PrivateName(name) => {
                            self.bytecode.emit_define_private_field(
                                class_register.variable(),
                                value.variable(),
                                name.into(),
                            );
                        }
                        StaticFieldName::Index(name) => {
                            self.emit_define_own_property_by_name_ic(
                                class_register.variable(),
                                value.variable(),
                                name,
                            );
                        }
                        StaticFieldName::Register(key) => {
                            if is_anonymous_function {
                                self.bytecode
                                    .emit_to_property_key(key.variable(), key.variable());
                                self.bytecode.emit_set_function_name(
                                    value.variable(),
                                    key.variable(),
                                    0u32.into(),
                                );
                            }
                            self.bytecode.emit_define_own_property_by_value(
                                value.variable(),
                                key.variable(),
                                class_register.variable(),
                            );
                            self.register_allocator.dealloc(key);
                        }
                    }

                    self.register_allocator.dealloc(value);
                }
            }
        }

        self.register_allocator.dealloc(proto_register);

        self.pop_declarative_scope(outer_scope);
        self.bytecode.emit_pop_private_environment();
        if let Some(handler) = private_environment_handler {
            let class_defined = self.jump();
            self.patch_handler(handler);
            let error = self.register_allocator.alloc();
            self.bytecode.emit_exception(error.variable());
            self.bytecode.emit_pop_private_environment();
            self.bytecode.emit_throw(error.variable());
            self.register_allocator.dealloc(error);
            self.patch_jump(class_defined);
        }

        if let Some(start) = strict_range_start {
            let end = self.next_opcode_location().as_u32();
            if end > start {
                self.strict_ranges.push((start, end));
            }
        }

        if let Some(dst) = dst {
            self.bytecode
                .emit_move(dst.variable(), class_register.variable());
        } else {
            self.emit_binding(BindingOpcode::InitVar, class_name, &class_register);
        }

        self.register_allocator.dealloc(class_register);

        // NOTE: Reset strict mode to before class declaration/expression evaluation.
        self.code_block_flags.set(CodeBlockFlags::STRICT, strict);
    }
}

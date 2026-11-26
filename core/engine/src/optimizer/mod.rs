pub(crate) mod pass;

use self::pass::{ConstantFolding, DeadCodeElimination, StrengthReduction};
use crate::Context;
use bitflags::bitflags;
use boa_ast::{
    Declaration, Expression, StatementList, StatementListItem,
    expression::literal::ObjectMethodDefinition,
    function::{
        ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
        AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassDeclaration, ClassElement,
        ClassElementName, ClassExpression, FormalParameterList, FunctionBody, FunctionDeclaration,
        FunctionExpression, GeneratorDeclaration, GeneratorExpression,
    },
    statement::{LabelledItem, Statement},
    visitor::{VisitWith, VisitorMut},
};
use boa_interner::Interner;
use std::{fmt, ops::ControlFlow};

bitflags! {
    /// Optimizer options.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct OptimizerOptions: u8 {
        /// Print statistics to `stdout`.
        const STATISTICS = 0b0000_0001;
        /// Apply constant folding optimization.
        const CONSTANT_FOLDING = 0b0000_0010;
        /// Apply strength reduction.
        const STRENGTH_REDUCTION = 0b0000_0100;
        /// Apply dead code elimination.
        const DEAD_CODE_ELIMINATION = 0b0000_1000;
        /// Apply all optimizations.
        const OPTIMIZE_ALL = Self::CONSTANT_FOLDING.bits()
            | Self::STRENGTH_REDUCTION.bits()
            | Self::DEAD_CODE_ELIMINATION.bits();
    }
}

/// The action to be performed after an optimization step.
#[derive(Debug)]
pub(crate) enum PassAction<T> {
    /// Keep the node, do nothing.
    Keep,
    /// The node was modified inplace.
    Modified,
    /// Replace the node.
    Replace(T),
}

/// Contains statistics about the optimizer execution.
#[derive(Debug, Default, Clone, Copy)]
pub struct OptimizerStatistics {
    /// Constant folding run count.
    pub constant_folding_run_count: usize,
    /// Constant folding pass count.
    pub constant_folding_pass_count: usize,
    /// Strength reduction run count.
    pub strength_reduction_run_count: usize,
    /// Strength reduction pass count.
    pub strength_reduction_pass_count: usize,
    /// Dead code elimination count.
    pub dead_code_elimination_count: usize,
}

impl fmt::Display for OptimizerStatistics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Optimizer {{")?;
        writeln!(
            f,
            "    constant folding: {} run(s), {} pass(es)",
            self.constant_folding_run_count, self.constant_folding_pass_count,
        )?;
        writeln!(
            f,
            "    strength reduction: {} run(s), {} pass(es)",
            self.strength_reduction_run_count, self.strength_reduction_pass_count,
        )?;
        writeln!(
            f,
            "    dead code elimination: {} elimination(s)",
            self.dead_code_elimination_count,
        )?;
        writeln!(f, "}}")?;
        Ok(())
    }
}

/// This represents an AST optimizer.
///
/// Dead code elimination runs only on statements that no expression encloses,
/// such as the body of a function declaration. In the body of a function
/// expression, the optimizer folds expressions only.
#[derive(Debug)]
pub(crate) struct Optimizer<'context> {
    statistics: OptimizerStatistics,
    options: OptimizerOptions,
    /// Whether the node being visited lies inside an expression.
    in_expression: bool,
    /// Whether to leave out the parameters and body of the functions that
    /// compile on their first call. Those functions are folded when they
    /// compile, see [`Optimizer::apply_to_lazy_function`].
    skip_lazy_functions: bool,
    /// Whether the labelled statement being visited is a statement of the
    /// script itself, which makes a function it labels compile with the
    /// script.
    top_level_label: bool,
    interner: &'context mut Interner,
    context: &'context mut Context,
}

impl<'context> Optimizer<'context> {
    /// Create a optimizer.
    pub(crate) fn new(
        options: OptimizerOptions,
        interner: &'context mut Interner,
        context: &'context mut Context,
    ) -> Self {
        Self {
            statistics: OptimizerStatistics::default(),
            options,
            in_expression: false,
            skip_lazy_functions: false,
            top_level_label: false,
            interner,
            context,
        }
    }

    /// Runs constant folding and strength reduction on an expression tree in
    /// one postorder walk.
    ///
    /// One walk reaches a fixpoint. Postorder hands every node to the passes
    /// after its children are final, and each pass leaves the node final too:
    /// constant folding returns a literal, a child that is already final, or a
    /// comma whose left side is `undefined`. Strength reduction rewrites `x / 2`
    /// and `x ** 2` into `*`, which it never rewrites again. Neither pass turns
    /// a non-literal into a literal or back, so running strength reduction on
    /// a child before constant folding sees the parent changes nothing.
    fn run_all(&mut self, expr: &mut Expression) {
        let fold = self.options.contains(OptimizerOptions::CONSTANT_FOLDING);
        let reduce = self.options.contains(OptimizerOptions::STRENGTH_REDUCTION);
        if fold {
            self.statistics.constant_folding_run_count += 1;
            self.statistics.constant_folding_pass_count += 1;
        }
        if reduce {
            self.statistics.strength_reduction_run_count += 1;
            self.statistics.strength_reduction_pass_count += 1;
        }
        if !fold && !reduce {
            return;
        }

        self.in_expression = true;
        self.fold_postorder(expr, fold, reduce);
        self.in_expression = false;
    }

    /// Folds the children of `expr`, then `expr` itself.
    fn fold_postorder(&mut self, expr: &mut Expression, fold: bool, reduce: bool) {
        let _ = expr.visit_with_mut(self);

        if fold
            && let PassAction::Replace(new) =
                ConstantFolding::fold_expression(expr, self.interner, self.context)
        {
            *expr = new;
        }
        if reduce && let PassAction::Replace(new) = StrengthReduction::reduce_expression(expr) {
            *expr = new;
        }
    }

    fn print_statistics(&self) {
        #[allow(clippy::print_stdout)]
        if self.options.contains(OptimizerOptions::STATISTICS) {
            println!("{}", self.statistics);
        }
    }

    /// Optimizes `statement_list` and every function in it.
    pub(crate) fn apply(&mut self, statement_list: &mut StatementList) -> OptimizerStatistics {
        let _ = self.visit_statement_list_mut(statement_list);
        self.print_statistics();
        self.statistics
    }

    /// Optimizes the statements of a script, except the functions that will
    /// compile on their first call.
    ///
    /// A function that the script declares at its top level compiles with the
    /// script, so this optimizes its body. It still leaves out the functions
    /// nested in that body.
    pub(crate) fn apply_to_script(
        &mut self,
        statement_list: &mut StatementList,
    ) -> OptimizerStatistics {
        self.skip_lazy_functions = true;
        for item in statement_list.statements_mut() {
            let _ = match item {
                StatementListItem::Declaration(declaration) => match declaration.as_mut() {
                    Declaration::FunctionDeclaration(f) => f.visit_with_mut(self),
                    Declaration::GeneratorDeclaration(f) => f.visit_with_mut(self),
                    Declaration::AsyncFunctionDeclaration(f) => f.visit_with_mut(self),
                    Declaration::AsyncGeneratorDeclaration(f) => f.visit_with_mut(self),
                    declaration => self.visit_declaration_mut(declaration),
                },
                StatementListItem::Statement(statement) => {
                    self.top_level_label = matches!(**statement, Statement::Labelled(_));
                    let result = self.visit_statement_mut(statement);
                    self.top_level_label = false;
                    result
                }
            };
        }
        self.print_statistics();
        self.statistics
    }

    /// Optimizes the parameters and body of a function that compiles on its
    /// first call, just before it compiles. This leaves out the functions
    /// nested in it, which compile on their own first call.
    pub(crate) fn apply_to_lazy_function(
        &mut self,
        parameters: &mut FormalParameterList,
        body: &mut FunctionBody,
    ) {
        self.skip_lazy_functions = true;
        let _ = self.visit_formal_parameter_list_mut(parameters);
        let _ = self.visit_function_body_mut(body);
    }

    /// Visits the parts of a class that compile with the class: the computed
    /// keys, the field initializers, the static blocks and the constructor.
    fn visit_class_parts(
        &mut self,
        super_ref: Option<&mut Expression>,
        constructor: Option<&mut FunctionExpression>,
        elements: &mut [ClassElement],
    ) -> ControlFlow<()> {
        if let Some(super_ref) = super_ref {
            self.visit_expression_mut(super_ref)?;
        }
        if let Some(constructor) = constructor {
            constructor.visit_with_mut(self)?;
        }
        for element in elements {
            self.visit_class_element_mut(element)?;
        }
        ControlFlow::Continue(())
    }
}

/// Implements a visitor method that leaves out a function that compiles on
/// its first call.
macro_rules! skip_lazy_function {
    ($($method:ident: $node:ty),* $(,)?) => {
        $(
            fn $method(&mut self, node: &'ast mut $node) -> ControlFlow<Self::BreakTy> {
                if self.skip_lazy_functions {
                    return ControlFlow::Continue(());
                }
                node.visit_with_mut(self)
            }
        )*
    };
}

impl<'ast> VisitorMut<'ast> for Optimizer<'_> {
    type BreakTy = ();

    skip_lazy_function! {
        visit_function_declaration_mut: FunctionDeclaration,
        visit_generator_declaration_mut: GeneratorDeclaration,
        visit_async_function_declaration_mut: AsyncFunctionDeclaration,
        visit_async_generator_declaration_mut: AsyncGeneratorDeclaration,
        visit_function_expression_mut: FunctionExpression,
        visit_generator_expression_mut: GeneratorExpression,
        visit_async_function_expression_mut: AsyncFunctionExpression,
        visit_async_generator_expression_mut: AsyncGeneratorExpression,
        visit_arrow_function_mut: ArrowFunction,
        visit_async_arrow_function_mut: AsyncArrowFunction,
    }

    fn visit_object_method_definition_mut(
        &mut self,
        node: &'ast mut ObjectMethodDefinition,
    ) -> ControlFlow<Self::BreakTy> {
        if self.skip_lazy_functions {
            return self.visit_property_name_mut(node.name_mut());
        }
        node.visit_with_mut(self)
    }

    fn visit_class_element_mut(
        &mut self,
        node: &'ast mut ClassElement,
    ) -> ControlFlow<Self::BreakTy> {
        if self.skip_lazy_functions
            && let ClassElement::MethodDefinition(method) = node
        {
            if let ClassElementName::PropertyName(name) = method.name_mut() {
                return self.visit_property_name_mut(name);
            }
            return ControlFlow::Continue(());
        }
        node.visit_with_mut(self)
    }

    fn visit_class_declaration_mut(
        &mut self,
        node: &'ast mut ClassDeclaration,
    ) -> ControlFlow<Self::BreakTy> {
        let (super_ref, constructor, elements) = node.parts_mut();
        self.visit_class_parts(super_ref, constructor, elements)
    }

    fn visit_class_expression_mut(
        &mut self,
        node: &'ast mut ClassExpression,
    ) -> ControlFlow<Self::BreakTy> {
        let (super_ref, constructor, elements) = node.parts_mut();
        self.visit_class_parts(super_ref, constructor, elements)
    }

    fn visit_labelled_item_mut(
        &mut self,
        node: &'ast mut LabelledItem,
    ) -> ControlFlow<Self::BreakTy> {
        let top_level = std::mem::take(&mut self.top_level_label);
        match node {
            LabelledItem::FunctionDeclaration(f) if top_level => f.visit_with_mut(self),
            LabelledItem::Statement(statement @ Statement::Labelled(_)) => {
                self.top_level_label = top_level;
                let result = self.visit_statement_mut(statement);
                self.top_level_label = false;
                result
            }
            _ => node.visit_with_mut(self),
        }
    }

    fn visit_expression_mut(&mut self, node: &'ast mut Expression) -> ControlFlow<Self::BreakTy> {
        if self.in_expression {
            let fold = self.options.contains(OptimizerOptions::CONSTANT_FOLDING);
            let reduce = self.options.contains(OptimizerOptions::STRENGTH_REDUCTION);
            self.fold_postorder(node, fold, reduce);
        } else {
            self.run_all(node);
        }
        ControlFlow::Continue(())
    }

    fn visit_statement_mut(&mut self, node: &'ast mut Statement) -> ControlFlow<Self::BreakTy> {
        // First, recurse into children so constant folding and
        // strength reduction run on nested expressions.
        node.visit_with_mut(self)?;

        // Then apply dead code elimination if enabled.
        if !self.in_expression
            && self
                .options
                .contains(OptimizerOptions::DEAD_CODE_ELIMINATION)
        {
            match node {
                Statement::If(if_stmt) => {
                    if let PassAction::Replace(replacement) =
                        DeadCodeElimination::try_eliminate_if(if_stmt)
                    {
                        *node = replacement;
                        self.statistics.dead_code_elimination_count += 1;
                    }
                }
                Statement::WhileLoop(while_loop) => {
                    if let PassAction::Replace(replacement) =
                        DeadCodeElimination::try_eliminate_while(while_loop)
                    {
                        *node = replacement;
                        self.statistics.dead_code_elimination_count += 1;
                    }
                }
                Statement::ForLoop(for_loop) => {
                    if let PassAction::Replace(replacement) =
                        DeadCodeElimination::try_eliminate_for(for_loop)
                    {
                        *node = replacement;
                        self.statistics.dead_code_elimination_count += 1;
                    }
                }
                _ => {}
            }
        }

        ControlFlow::Continue(())
    }
}

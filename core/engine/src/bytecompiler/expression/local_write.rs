use std::ops::ControlFlow;

use boa_ast::{
    Expression,
    expression::operator::{Update, assign::AssignTarget, update::UpdateTarget},
    function::{ClassExpression, FormalParameterList, FunctionBody},
    operations::bound_names,
    visitor::{VisitWith, Visitor},
};
use boa_interner::Sym;

/// Check for writes to a register-backed binding during expression evaluation.
/// Scope analysis places bindings accessible to closures or direct eval in an
/// environment, so only writes in the current function can change the register.
pub(in crate::bytecompiler) fn writes_local_binding(expr: &Expression, binding: Sym) -> bool {
    expr.visit_with(&mut LocalWrite(binding)).is_break()
}

struct LocalWrite(Sym);

impl<'ast> Visitor<'ast> for LocalWrite {
    type BreakTy = ();

    fn visit_assign_target(&mut self, target: &'ast AssignTarget) -> ControlFlow<()> {
        let writes_binding = match target {
            AssignTarget::Identifier(name) => name.sym() == self.0,
            AssignTarget::Pattern(pattern) => bound_names(pattern).contains(&self.0),
            AssignTarget::Access(_) => false,
            #[cfg(feature = "annex-b")]
            AssignTarget::Call(_) => false,
        };
        if writes_binding {
            return ControlFlow::Break(());
        }
        target.visit_with(self)
    }

    fn visit_update(&mut self, update: &'ast Update) -> ControlFlow<()> {
        if matches!(update.target(), UpdateTarget::Identifier(name) if name.sym() == self.0) {
            return ControlFlow::Break(());
        }
        update.visit_with(self)
    }

    fn visit_formal_parameter_list(&mut self, _: &'ast FormalParameterList) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    fn visit_function_body(&mut self, _: &'ast FunctionBody) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    fn visit_class_expression(&mut self, class: &'ast ClassExpression) -> ControlFlow<()> {
        if class.name_scope().is_some() && class.name().is_some_and(|name| name.sym() == self.0) {
            return ControlFlow::Continue(());
        }
        class.visit_with(self)
    }
}

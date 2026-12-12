use crate::bytecompiler::ByteCompiler;
use boa_ast::{
    Statement,
    statement::{Labelled, LabelledItem},
};
use thin_vec::ThinVec;

impl ByteCompiler<'_> {
    /// Compile a [`Labelled`] `boa_ast` node
    pub(crate) fn compile_labelled(&mut self, labelled: &Labelled, use_expr: bool, block: bool) {
        // Consecutive labels belong to one statement. In particular every
        // continue must target the loop update, not its initializer, and must
        // leave the target loop's iterator open.
        let mut labels = ThinVec::new();
        let mut current = labelled;
        let item = loop {
            labels.push(current.label());
            match current.item() {
                LabelledItem::Statement(Statement::Labelled(inner)) => current = inner,
                item => break item,
            }
        };

        match item {
            LabelledItem::Statement(stmt) => match stmt {
                Statement::ForLoop(node) => self.compile_for_loop(node, labels, use_expr),
                Statement::ForInLoop(node) => self.compile_for_in_loop(node, labels, use_expr),
                Statement::ForOfLoop(node) => self.compile_for_of_loop(node, labels, use_expr),
                Statement::WhileLoop(node) => self.compile_while_loop(node, labels, use_expr),
                Statement::DoWhileLoop(node) => self.compile_do_while_loop(node, labels, use_expr),
                stmt => {
                    let start = self.next_opcode_location();
                    self.push_labelled_control_info(labels, start, use_expr);
                    self.compile_stmt(stmt, use_expr, true);
                    self.pop_labelled_control_info();
                }
            },
            #[cfg(feature = "annex-b")]
            LabelledItem::FunctionDeclaration(f) => {
                if block {
                    self.compile_annex_b_function_decl(f.name());
                }
            }
            #[cfg(not(feature = "annex-b"))]
            LabelledItem::FunctionDeclaration(_) => {
                let _ = block;
            }
        }
    }
}

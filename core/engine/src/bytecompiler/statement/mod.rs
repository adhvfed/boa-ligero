use super::{
    CallResultDest, Callable,
    jump_control::{
        JumpControlInfo, JumpRecord, JumpRecordAction, JumpRecordKind, ReturnValueLocation,
    },
};
use crate::{bytecompiler::ByteCompiler, vm::CallFrame};
use boa_ast::{
    Expression, Statement,
    expression::operator::binary::{BinaryOp, LogicalOp},
};
use thin_vec::ThinVec;

mod block;
mod r#break;
mod r#continue;
mod r#if;
mod labelled;
mod r#loop;
mod switch;
mod r#try;
mod with;

impl ByteCompiler<'_> {
    /// Compiles a [`Statement`] `boa_ast` node.
    pub fn compile_stmt(&mut self, node: &Statement, use_expr: bool, root_statement: bool) {
        // Compiling recurses once for each level of a nested statement. The
        // stack grows when it is nearly used up, so that the levels that the
        // parser allows fit on any stack size.
        boa_ast::stack::maybe_grow(|| {
            self.compile_stmt_impl(node, use_expr, root_statement);
        });
    }

    fn compile_stmt_impl(&mut self, node: &Statement, use_expr: bool, root_statement: bool) {
        match node {
            Statement::Var(var) => self.compile_var_decl(var),
            Statement::If(node) => self.compile_if(node, use_expr),
            Statement::ForLoop(for_loop) => {
                self.compile_for_loop(for_loop, ThinVec::new(), use_expr);
            }
            Statement::ForInLoop(for_in_loop) => {
                self.compile_for_in_loop(for_in_loop, ThinVec::new(), use_expr);
            }
            Statement::ForOfLoop(for_of_loop) => {
                self.compile_for_of_loop(for_of_loop, ThinVec::new(), use_expr);
            }
            Statement::WhileLoop(while_loop) => {
                self.compile_while_loop(while_loop, ThinVec::new(), use_expr);
            }
            Statement::DoWhileLoop(do_while_loop) => {
                self.compile_do_while_loop(do_while_loop, ThinVec::new(), use_expr);
            }
            Statement::Block(block) => {
                self.compile_block(block, use_expr);
            }
            Statement::Labelled(labelled) => {
                self.compile_labelled(labelled, use_expr, false);
            }
            Statement::Continue(node) => {
                if root_statement && (use_expr || self.jump_control_info_has_use_expr()) {
                    self.bytecode
                        .emit_set_accumulator(CallFrame::undefined_register().variable());
                }
                self.compile_continue(*node, use_expr);
            }
            Statement::Break(node) => {
                if root_statement && (use_expr || self.jump_control_info_has_use_expr()) {
                    self.bytecode
                        .emit_set_accumulator(CallFrame::undefined_register().variable());
                }
                self.compile_break(*node, use_expr);
            }
            Statement::Throw(throw) => {
                let mut compiler = self.position_guard(throw.target());

                let error = compiler.register_allocator.alloc();
                compiler.compile_expr(throw.target(), &error);
                compiler.bytecode.emit_throw(error.variable());
                compiler.register_allocator.dealloc(error);
            }
            Statement::Switch(switch) => {
                self.compile_switch(switch, use_expr);
            }
            Statement::Return(ret) => {
                let slot = self.finally_return_slot();
                let target = ret.target().map(Expression::flatten);
                if let Some(expr) = target
                    && self.allows_tail_call()
                    && Self::expr_has_tail_call(expr)
                {
                    self.compile_tail_expr(expr);
                    return;
                }
                // Iterator closing can run JavaScript before the return. Calls and
                // constructions already produce their result on the operand stack.
                if slot.is_none()
                    && !self.is_async_generator()
                    && !self.jump_info.iter().any(JumpControlInfo::iterator_loop)
                    && !matches!(target, Some(Expression::Call(_) | Expression::New(_)))
                {
                    if let Some(expr) = target {
                        self.compile_expr_operand(expr, |compiler, value| {
                            if compiler.register_allocator.is_temporary(value) {
                                compiler.bytecode.emit_take_register_to_accumulator(value);
                            } else {
                                compiler.bytecode.emit_set_accumulator(value);
                            }
                        });
                    } else {
                        self.bytecode
                            .emit_set_accumulator(CallFrame::undefined_register().variable());
                    }
                    self.r#return(ReturnValueLocation::InAccumulator);
                    return;
                }
                if let Some(expr) = ret.target() {
                    if self.is_async_generator() {
                        let value = self.register_allocator.alloc();
                        self.compile_expr(expr, &value);
                        self.bytecode.emit_await(value.variable());
                        let resume_kind = self.register_allocator.alloc();
                        self.pop_into_register(&resume_kind);
                        self.pop_into_register(&value);
                        self.generator_next(&value, &resume_kind);
                        self.register_allocator.dealloc(resume_kind);
                        if let Some(slot) = slot {
                            self.bytecode.emit_move(slot.into(), value.variable());
                        } else {
                            self.push_from_register(&value);
                        }
                        self.register_allocator.dealloc(value);
                    } else if let Some(slot) = slot {
                        let value = self.register_allocator.alloc();
                        self.compile_expr(expr, &value);
                        self.bytecode.emit_move(slot.into(), value.variable());
                        self.register_allocator.dealloc(value);
                    } else {
                        self.compile_expr_to_stack(expr);
                    }
                } else if let Some(slot) = slot {
                    self.bytecode
                        .emit_move(slot.into(), CallFrame::undefined_register().variable());
                } else {
                    self.push_from_register(&CallFrame::undefined_register());
                }

                if let Some(slot) = slot {
                    self.r#return(ReturnValueLocation::InSlot(slot));
                } else {
                    self.r#return(ReturnValueLocation::OnStack);
                }
            }
            Statement::Try(t) => self.compile_try(t, use_expr),
            Statement::Expression(expr) => {
                if use_expr {
                    let value = self.register_allocator.alloc();
                    self.compile_expr(expr, &value);
                    self.bytecode.emit_set_accumulator(value.variable());
                    self.register_allocator.dealloc(value);
                } else {
                    self.compile_expr_for_side_effects(expr);
                }
            }
            Statement::With(with) => self.compile_with(with, use_expr),
            Statement::Empty | Statement::Debugger => {}
        }
    }

    fn allows_tail_call(&self) -> bool {
        self.strict()
            && !self.is_async()
            && !self.is_generator()
            && !self
                .jump_info
                .iter()
                .any(|info| info.is_try_with_finally_block() && !info.in_finally())
            && !self.jump_info.iter().any(JumpControlInfo::iterator_loop)
            && !self.handlers.iter().any(|h| h.end == Self::DUMMY_ADDRESS)
    }

    fn expr_has_tail_call(expr: &Expression) -> bool {
        match expr.flatten() {
            Expression::Call(_) | Expression::TaggedTemplate(_) => true,
            Expression::Conditional(cond) => {
                Self::expr_has_tail_call(cond.if_true())
                    || Self::expr_has_tail_call(cond.if_false())
            }
            Expression::Binary(binary)
                if matches!(binary.op(), BinaryOp::Logical(_) | BinaryOp::Comma) =>
            {
                Self::expr_has_tail_call(binary.rhs())
            }
            _ => false,
        }
    }

    fn compile_tail_expr(&mut self, expr: &Expression) {
        match expr.flatten() {
            Expression::Call(call) => {
                self.call(Callable::CallTail(call), CallResultDest::Stack);
                self.r#return(ReturnValueLocation::OnStack);
            }
            Expression::TaggedTemplate(template) => {
                let tmp = self.register_allocator.alloc();
                self.compile_tagged_template(template, &tmp, true);
                self.register_allocator.dealloc(tmp);
                self.r#return(ReturnValueLocation::OnStack);
            }
            Expression::Conditional(cond) => {
                let test = self.register_allocator.alloc();
                self.compile_expr(cond.condition(), &test);
                let jelse = self.jump_if_false(&test);
                self.register_allocator.dealloc(test);
                self.compile_tail_expr(cond.if_true());
                self.patch_jump(jelse);
                self.compile_tail_expr(cond.if_false());
            }
            Expression::Binary(binary) if matches!(binary.op(), BinaryOp::Comma) => {
                self.compile_expr_for_side_effects(binary.lhs());
                self.compile_tail_expr(binary.rhs());
            }
            Expression::Binary(binary) if let BinaryOp::Logical(op) = binary.op() => {
                let lhs = self.register_allocator.alloc();
                self.compile_expr(binary.lhs(), &lhs);
                let eval_rhs = match op {
                    LogicalOp::And => self.jump_if_true(&lhs),
                    LogicalOp::Or => self.jump_if_false(&lhs),
                    LogicalOp::Coalesce => self.jump_if_null_or_undefined(&lhs),
                };
                self.bytecode
                    .emit_take_register_to_accumulator(lhs.variable());
                self.register_allocator.dealloc(lhs);
                self.r#return(ReturnValueLocation::InAccumulator);
                self.patch_jump(eval_rhs);
                self.compile_tail_expr(binary.rhs());
            }
            other => {
                self.compile_expr_operand(other, |compiler, value| {
                    if compiler.register_allocator.is_temporary(value) {
                        compiler.bytecode.emit_take_register_to_accumulator(value);
                    } else {
                        compiler.bytecode.emit_set_accumulator(value);
                    }
                });
                self.r#return(ReturnValueLocation::InAccumulator);
            }
        }
    }

    pub(crate) fn r#return(&mut self, value_location: ReturnValueLocation) {
        let actions = self.return_jump_record_actions();

        JumpRecord::new(JumpRecordKind::Return { value_location }, actions)
            .perform_actions(Self::DUMMY_ADDRESS, self);
    }

    fn return_jump_record_actions(&self) -> Vec<JumpRecordAction> {
        let mut actions = Vec::default();
        for (i, info) in self.jump_info.iter().enumerate().rev() {
            let count = self.jump_info_open_environment_count(i);
            actions.push(JumpRecordAction::PopEnvironments { count });

            if !info.in_finally()
                && let Some((finally_throw_flag, finally_throw_index)) = info.finally_throw
            {
                actions.push(JumpRecordAction::HandleFinally {
                    index: info.jumps.len() as u32,
                    finally_throw_flag,
                    finally_throw_index,
                });
                actions.push(JumpRecordAction::Transfer { index: i as u32 });
            }

            if info.iterator_loop() {
                actions.push(JumpRecordAction::CloseIterator {
                    r#async: info.for_await_of_loop(),
                });
            }
        }

        actions.reverse();
        actions
    }
}

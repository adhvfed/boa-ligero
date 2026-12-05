//! Machine code for a loop with inferred representations.

use std::mem::offset_of;

use arrayvec::ArrayVec;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value,
    condcodes::{FloatCC, IntCC},
    types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::FxHashSet;

use crate::Context;

use super::{
    super::{super::primitive::checked_integer_arithmetic, MAX_CODE_BYTES},
    Activation, Binary, Entry, Exit, Failure, Kernel, Kind, LoopOperation, MAX_ARRAYS,
    MAX_REGISTERS, MAX_WORK, Site, Source, Step, Target, Tier, View,
    analysis::{Held, Layout, State},
    bit,
};

const MAX_IR: usize = 16_384;

impl Kind {
    /// The machine type of this representation, if it needs a register.
    const fn lane(self) -> Option<(usize, Type)> {
        match self {
            Self::Int => Some((0, types::I32)),
            Self::Double => Some((1, types::F64)),
            Self::Bool => Some((2, types::I8)),
            Self::Undefined | Self::Object(_) => None,
        }
    }
}

extern "C" fn remainder(lhs: f64, rhs: f64) -> f64 {
    (lhs % rhs).copysign(lhs)
}

extern "C" fn check_preemption(context: *mut Context) -> i32 {
    // SAFETY: the loop activation holds an exclusively borrowed `Context`,
    // and `check_jit_preemption` performs no JS or GC allocations.
    let context = unsafe { &mut *context };
    match context.check_jit_preemption() {
        Ok(()) => context.preemption_countdown,
        Err(_) => 0,
    }
}

#[derive(Clone, Copy)]
struct Operand(Kind, Value);

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    site: &'a Site,
    layout: &'a Layout,
    activation: Value,
    remainder: SigRef,
    check_preemption: SigRef,
    inputs: Vec<Option<Value>>,
    /// The data and the length of each borrowed array.
    views: ArrayVec<(Value, Value), MAX_ARRAYS>,
    blocks: Vec<Option<Block>>,
    registers: [[Option<Variable>; 3]; MAX_REGISTERS],
    dirty: Variable,
    iterations: Variable,
    countdown: Variable,
    exits: Vec<Exit>,
    /// Array bounds that a check in this block already covers.
    checked: FxHashSet<(usize, Value)>,
}

impl Emitter<'_, '_> {
    fn variable(&mut self, register: usize, kind: Kind) -> Option<Variable> {
        let (lane, ty) = kind.lane()?;
        if let Some(variable) = self.registers[register][lane] {
            return Some(variable);
        }
        let variable = self.builder.declare_var(ty);
        self.registers[register][lane] = Some(variable);
        Some(variable)
    }

    fn set(&mut self, register: usize, kind: Kind, value: Option<Value>) {
        if let Some(variable) = self.variable(register, kind) {
            self.builder
                .def_var(variable, value.expect("unboxed register"));
        }
    }

    fn get(&mut self, register: usize, kind: Kind) -> Option<Value> {
        let variable = self.variable(register, kind)?;
        Some(self.builder.use_var(variable))
    }

    fn operand(&mut self, state: &State, register: u8) -> Operand {
        let register = usize::from(register);
        let kind = state[register].expect("analyzed operand").kind;
        let value = self
            .get(register, kind)
            .unwrap_or_else(|| self.builder.ins().iconst(types::I8, 0));
        Operand(kind, value)
    }

    fn double(&mut self, Operand(kind, value): Operand) -> Value {
        match kind {
            Kind::Int => self.builder.ins().fcvt_from_sint(types::F64, value),
            _ => value,
        }
    }

    /// Whether moving between two states needs any instructions.
    fn converts(&self, state: &State, target: Target) -> bool {
        let Target::Inside(index) = target else {
            return true;
        };
        let next = self.layout.states[index].as_ref().expect("reached block");
        state.iter().zip(next).any(|(held, next)| {
            matches!((held, next), (Some(held), Some(next))
                if held.kind != next.kind || held.partial != next.partial)
        })
    }

    /// End the current block with a move to `target`.
    fn flow(&mut self, state: &State, target: Target) {
        let index = match target {
            Target::Inside(index) => index,
            Target::Outside(index) => {
                let live = self.site.exits[index].1;
                self.exit(state, target, live, None);
                return;
            }
        };
        let next = *self.layout.states[index].as_ref().expect("reached block");
        let mut newly_dirty = 0;
        for (register, (held, next)) in state.iter().zip(&next).enumerate() {
            let (Some(held), Some(next)) = (held, next) else {
                continue;
            };
            if held.kind == Kind::Int && next.kind == Kind::Double {
                let value = self.get(register, Kind::Int).expect("integer register");
                let value = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.set(register, Kind::Double, Some(value));
            }
            if next.partial && !held.partial {
                newly_dirty |= bit(register);
            }
        }
        if newly_dirty != 0 {
            let dirty = self.builder.use_var(self.dirty);
            let dirty = self.builder.ins().bor_imm(dirty, newly_dirty as i64);
            self.builder.def_var(self.dirty, dirty);
        }
        let block = self.blocks[index].expect("branch target block");
        self.builder.ins().jump(block, &[]);
    }

    /// Return to the boxed code at `target`.
    fn exit(&mut self, state: &State, target: Target, live: u64, failed: Option<Failure>) {
        let mut writes = Vec::new();
        for (register, held) in state.iter().enumerate() {
            let Some(Held {
                kind,
                partial,
                clean: false,
            }) = *held
            else {
                continue;
            };
            if live & bit(register) == 0 {
                continue;
            }
            if let Some(value) = self.get(register, kind) {
                let value = match kind {
                    Kind::Double => self
                        .builder
                        .ins()
                        .bitcast(types::I64, MemFlags::new(), value),
                    _ => self.builder.ins().uextend(types::I64, value),
                };
                let offset = offset_of!(Activation, registers) + register * size_of::<u64>();
                self.store(value, offset);
            }
            writes.push((register as u8, kind, partial));
        }
        let dirty = self.builder.use_var(self.dirty);
        self.store(dirty, offset_of!(Activation, dirty));
        let iterations = self.builder.use_var(self.iterations);
        self.store(iterations, offset_of!(Activation, iterations));
        let countdown = self.builder.use_var(self.countdown);
        self.store(countdown, offset_of!(Activation, countdown));
        let index = self
            .builder
            .ins()
            .iconst(types::I32, self.exits.len() as i64);
        self.builder.ins().return_(&[index]);
        self.exits.push(Exit {
            target,
            failed,
            writes: writes.into_boxed_slice(),
        });
    }

    fn store(&mut self, value: Value, offset: usize) {
        self.builder
            .ins()
            .store(MemFlags::trusted(), value, self.activation, offset as i32);
    }

    fn load(&mut self, ty: Type, offset: usize) -> Value {
        self.builder
            .ins()
            .load(ty, MemFlags::trusted(), self.activation, offset as i32)
    }

    /// Resume before this bytecode if a check fails. The caller must not
    /// have changed memory or any register yet.
    fn check(&mut self, failed: Value, index: usize, state: &State, failure: Failure) {
        let exit = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(exit);
        self.builder.ins().brif(failed, exit, &[], passed, &[]);
        self.builder.switch_to_block(exit);
        let live = self.site.operations[index].live;
        self.exit(state, Target::Inside(index), live, Some(failure));
        self.builder.switch_to_block(passed);
    }

    fn int32(&mut self, Operand(kind, value): Operand, index: usize, state: &State) -> Value {
        if kind == Kind::Int {
            return value;
        }
        // Truncate first, then keep the low 32 bits. The boxed code converts
        // numbers that do not fit a signed 64-bit integer.
        let wide = self.builder.ins().fcvt_to_sint_sat(types::I64, value);
        let low = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
        let high = self.builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
        let saturated = self.builder.ins().bor(low, high);
        self.check(saturated, index, state, Failure::Other);
        self.builder.ins().ireduce(types::I32, wide)
    }

    /// The address of an existing element.
    fn element(&mut self, index: usize, state: &State, object: u8, key: u8) -> (Kind, Value) {
        let (array, element) = self.layout.element_of(state, object);
        let (data, len) = self.views[array];
        let Operand(kind, mut key) = self.operand(state, key);
        if kind == Kind::Double {
            let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, key);
            let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
            // This comparison also fails for NaN. Negative zero is index 0.
            let inexact = self.builder.ins().fcmp(FloatCC::NotEqual, exact, key);
            self.check(inexact, index, state, Failure::Other);
            key = integer;
        }
        // A negative index becomes larger than the length of any borrowed array.
        let offset = self.builder.ins().uextend(types::I64, key);
        if self.checked.insert((array, key)) {
            let outside = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, offset, len);
            self.check(outside, index, state, Failure::Other);
        }
        let size = element.lane().expect("numeric element").1.bytes();
        let offset = self
            .builder
            .ins()
            .ishl_imm(offset, i64::from(size.trailing_zeros()));
        (element, self.builder.ins().iadd(data, offset))
    }

    fn truth(&mut self, Operand(kind, value): Operand) -> Value {
        match kind {
            Kind::Int => self.builder.ins().icmp_imm(IntCC::NotEqual, value, 0),
            Kind::Double => {
                // NaN is not greater than zero either.
                let magnitude = self.builder.ins().fabs(value);
                let zero = self.builder.ins().f64const(0.0);
                self.builder
                    .ins()
                    .fcmp(FloatCC::GreaterThan, magnitude, zero)
            }
            Kind::Bool | Kind::Undefined => value,
            Kind::Object(_) => unreachable!("analyzed truth value"),
        }
    }

    /// Compare two values. A branch on an inverted relation must also be
    /// taken when a number is `NaN`.
    fn compare(&mut self, lhs: Operand, rhs: Operand, condition: IntCC, inverted: bool) -> Value {
        if lhs.0 == rhs.0 && lhs.0 != Kind::Double {
            return self.builder.ins().icmp(condition, lhs.1, rhs.1);
        }
        let condition = match (condition, inverted) {
            (IntCC::Equal, _) => FloatCC::Equal,
            (IntCC::NotEqual, _) => FloatCC::NotEqual,
            (IntCC::SignedLessThan, false) => FloatCC::LessThan,
            (IntCC::SignedLessThanOrEqual, false) => FloatCC::LessThanOrEqual,
            (IntCC::SignedGreaterThan, false) => FloatCC::GreaterThan,
            (IntCC::SignedGreaterThanOrEqual, false) => FloatCC::GreaterThanOrEqual,
            (IntCC::SignedLessThan, true) => FloatCC::UnorderedOrLessThan,
            (IntCC::SignedLessThanOrEqual, true) => FloatCC::UnorderedOrLessThanOrEqual,
            (IntCC::SignedGreaterThan, true) => FloatCC::UnorderedOrGreaterThan,
            (IntCC::SignedGreaterThanOrEqual, true) => FloatCC::UnorderedOrGreaterThanOrEqual,
            _ => unreachable!("relational comparison"),
        };
        let (lhs, rhs) = (self.double(lhs), self.double(rhs));
        self.builder.ins().fcmp(condition, lhs, rhs)
    }

    fn binary(
        &mut self,
        index: usize,
        state: &State,
        operation: Binary,
        lhs: Operand,
        rhs: Operand,
        result: Kind,
    ) -> Value {
        match operation {
            Binary::Compare(condition) => return self.compare(lhs, rhs, condition, false),
            Binary::Add | Binary::Sub | Binary::Mul if result == Kind::Int => {
                let (value, failed) =
                    checked_integer_arithmetic(self.builder, operation, lhs.1, rhs.1);
                self.check(failed, index, state, Failure::Overflow);
                return value;
            }
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div => {
                let (lhs, rhs) = (self.double(lhs), self.double(rhs));
                return match operation {
                    Binary::Add => self.builder.ins().fadd(lhs, rhs),
                    Binary::Sub => self.builder.ins().fsub(lhs, rhs),
                    Binary::Mul => self.builder.ins().fmul(lhs, rhs),
                    _ => self.builder.ins().fdiv(lhs, rhs),
                };
            }
            _ => {}
        }
        let lhs = self.int32(lhs, index, state);
        let rhs = self.int32(rhs, index, state);
        match operation {
            Binary::And => self.builder.ins().band(lhs, rhs),
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => self.builder.ins().ishl(lhs, rhs),
            Binary::ShiftRight => self.builder.ins().sshr(lhs, rhs),
            Binary::UnsignedShiftRight => {
                let value = self.builder.ins().ushr(lhs, rhs);
                if result == Kind::Double {
                    return self.builder.ins().fcvt_from_uint(types::F64, value);
                }
                let outside = self.builder.ins().icmp_imm(IntCC::SignedLessThan, value, 0);
                self.check(outside, index, state, Failure::Overflow);
                value
            }
            _ => unreachable!("bitwise operation"),
        }
    }

    /// Run one bytecode and return its branch condition. Register writes
    /// come last, after every check.
    fn operation(&mut self, index: usize, op: &LoopOperation, state: &mut State) -> Option<Value> {
        let before = *state;
        let written = self.layout.advance(op, state);
        let state = &before;
        let result = written.map_or(Kind::Undefined, |(_, kind)| kind);
        let value = match op.step {
            Step::Constant(_, kind, bits) => match kind {
                Kind::Int => Some(self.builder.ins().iconst(types::I32, bits as i64)),
                Kind::Double => Some(self.builder.ins().f64const(f64::from_bits(bits))),
                Kind::Bool => Some(self.builder.ins().iconst(types::I8, bits as i64)),
                Kind::Undefined | Kind::Object(_) => None,
            },
            Step::Move(_, src) => self.get(usize::from(src), result),
            Step::Update(_, src, delta) => {
                let src = self.operand(state, src);
                let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                let delta = Operand(Kind::Int, delta);
                Some(self.binary(index, state, Binary::Add, src, delta, result))
            }
            Step::Binary(_, lhs, rhs, operation) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                Some(self.binary(index, state, operation, lhs, rhs, result))
            }
            Step::Remainder(_, lhs, rhs) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                Some(self.modulo(index, state, lhs, rhs, result))
            }
            Step::Negate(value) => {
                let value = self.operand(state, value);
                Some(if result == Kind::Int {
                    // Zero becomes -0, and the minimum does not fit.
                    let magnitude = self.builder.ins().band_imm(value.1, i64::from(i32::MAX));
                    let failed = self.builder.ins().icmp_imm(IntCC::Equal, magnitude, 0);
                    self.check(failed, index, state, Failure::Overflow);
                    self.builder.ins().ineg(value.1)
                } else {
                    let value = self.double(value);
                    self.builder.ins().fneg(value)
                })
            }
            Step::Not(value) => {
                let value = self.operand(state, value);
                let truth = self.truth(value);
                Some(self.builder.ins().bxor_imm(truth, 1))
            }
            Step::Int32(_, src) => {
                let src = self.operand(state, src);
                Some(self.int32(src, index, state))
            }
            Step::Compare(lhs, rhs, condition) => {
                let (lhs, rhs) = (self.operand(state, lhs), self.operand(state, rhs));
                return Some(self.compare(lhs, rhs, condition, true));
            }
            Step::Test(value, sense) => {
                let value = self.operand(state, value);
                let truth = self.truth(value);
                return Some(if sense {
                    truth
                } else {
                    self.builder.ins().bxor_imm(truth, 1)
                });
            }
            Step::Load(_, object, key, _) => {
                let (kind, address) = self.element(index, state, object, key);
                let ty = kind.lane().expect("numeric element").1;
                Some(self.builder.ins().load(ty, MemFlags::trusted(), address, 0))
            }
            Step::Store(object, key, value) => {
                let (kind, address) = self.element(index, state, object, key);
                let value = self.operand(state, value);
                let value = if kind == Kind::Double {
                    self.double(value)
                } else {
                    self.exact_int(index, state, value)
                };
                self.builder
                    .ins()
                    .store(MemFlags::trusted(), value, address, 0);
                return None;
            }
            Step::Named(_, object, ic, length) => {
                let Kind::Object(object) = state[usize::from(object)].expect("object").kind else {
                    unreachable!("analyzed object");
                };
                self.inputs[self.layout.find(Source::Named(object, ic, length))]
            }
            Step::Hoisted(_, source) => self.inputs[self.layout.find(source)],
            Step::Iteration => {
                let countdown = self.builder.use_var(self.countdown);
                let decremented = self.builder.ins().iadd_imm(countdown, -1);
                self.builder.def_var(self.countdown, decremented);
                let expired =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedLessThanOrEqual, decremented, 0);
                let slow = self.builder.create_block();
                let passed = self.builder.create_block();
                self.builder.set_cold_block(slow);
                self.builder.ins().brif(expired, slow, &[], passed, &[]);

                self.builder.switch_to_block(slow);
                let context = self.load(types::I64, offset_of!(Activation, context));
                let helper = self
                    .builder
                    .ins()
                    .iconst(types::I64, check_preemption as *const () as usize as i64);
                let call =
                    self.builder
                        .ins()
                        .call_indirect(self.check_preemption, helper, &[context]);
                let refilled = self.builder.inst_results(call)[0];
                self.builder.def_var(self.countdown, refilled);
                let preempted =
                    self.builder
                        .ins()
                        .icmp_imm(IntCC::SignedLessThanOrEqual, refilled, 0);
                let exit_block = self.builder.create_block();
                self.builder.set_cold_block(exit_block);
                self.builder
                    .ins()
                    .brif(preempted, exit_block, &[], passed, &[]);

                self.builder.switch_to_block(exit_block);
                let live = self.site.operations[index].live;
                self.exit(state, Target::Inside(index), live, Some(Failure::Preempt));

                self.builder.switch_to_block(passed);
                let iterations = self.builder.use_var(self.iterations);
                let iterations = self.builder.ins().iadd_imm(iterations, 1);
                self.builder.def_var(self.iterations, iterations);
                return None;
            }
            Step::Jump => return None,
        };
        let (register, kind) = written.expect("written register");
        self.set(usize::from(register), kind, value);
        None
    }

    fn modulo(
        &mut self,
        index: usize,
        state: &State,
        lhs: Operand,
        rhs: Operand,
        result: Kind,
    ) -> Value {
        if result == Kind::Int {
            // A negative dividend can give -0, and a zero divisor gives NaN.
            let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, lhs.1, 0);
            let invalid = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedLessThanOrEqual, rhs.1, 0);
            let failed = self.builder.ins().bor(negative, invalid);
            self.check(failed, index, state, Failure::Overflow);
            return self.builder.ins().srem(lhs.1, rhs.1);
        }
        let (lhs, rhs) = (self.double(lhs), self.double(rhs));
        let helper = self
            .builder
            .ins()
            .iconst(types::I64, remainder as *const () as usize as i64);
        let call = self
            .builder
            .ins()
            .call_indirect(self.remainder, helper, &[lhs, rhs]);
        self.builder.inst_results(call)[0]
    }

    /// A value that integer storage can hold. Negative zero is not one.
    fn exact_int(&mut self, index: usize, state: &State, Operand(kind, value): Operand) -> Value {
        if kind == Kind::Int {
            return value;
        }
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, value);
        let exact = self.builder.ins().fcvt_from_sint(types::F64, integer);
        let exact = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlags::new(), exact);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlags::new(), value);
        let inexact = self.builder.ins().icmp(IntCC::NotEqual, exact, bits);
        self.check(inexact, index, state, Failure::Other);
        integer
    }

    /// Load the inputs, then enter the loop at its header.
    fn prologue(&mut self) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(self.dirty, zero);
        self.builder.def_var(self.iterations, zero);
        let countdown = self.load(types::I32, offset_of!(Activation, countdown));
        self.builder.def_var(self.countdown, countdown);
        for index in 0..self.layout.arrays.len() {
            let view = offset_of!(Activation, views) + index * size_of::<View>();
            let data = self.load(types::I64, view + offset_of!(View, data));
            let len = self.load(types::I64, view + offset_of!(View, len));
            self.views.push((data, len));
        }
        let mut state: State = [None; MAX_REGISTERS];
        for (index, input) in self.layout.inputs.iter().enumerate() {
            let offset = offset_of!(Activation, inputs) + index * size_of::<u64>();
            let value = input.kind.lane().map(|(_, ty)| {
                if ty == types::F64 {
                    self.load(ty, offset)
                } else {
                    let bits = self.load(types::I64, offset);
                    self.builder.ins().ireduce(ty, bits)
                }
            });
            self.inputs.push(value);
            if let Source::Register(register) = input.source {
                let register = usize::from(register);
                self.set(register, input.kind, value);
                state[register] = Some(Held {
                    kind: input.kind,
                    partial: false,
                    clean: true,
                });
            }
        }
        self.flow(&state, Target::Inside(0));
    }

    fn body(&mut self) {
        let site = self.site;
        for (index, op) in site.operations.iter().enumerate() {
            let Some(mut state) = self.layout.states[index] else {
                continue;
            };
            if let Some(block) = self.blocks[index] {
                self.builder.switch_to_block(block);
                self.checked.clear();
            }
            let condition = self.operation(index, op, &mut state);
            let Some(condition) = condition else {
                // The next bytecode continues this block unless another
                // one can also reach it.
                let joined = match op.next {
                    Target::Inside(next) => next != index + 1 || self.blocks[next].is_some(),
                    Target::Outside(_) => true,
                };
                if joined {
                    self.flow(&state, op.next);
                }
                continue;
            };
            let branch = op.branch.expect("branch target");
            let mut edges = ArrayVec::<_, 2>::new();
            let [taken, fallthrough] = [branch, op.next].map(|target| {
                if let Target::Inside(next) = target
                    && !self.converts(&state, target)
                {
                    return self.blocks[next].expect("branch target block");
                }
                let edge = self.builder.create_block();
                edges.push((edge, target));
                edge
            });
            self.builder
                .ins()
                .brif(condition, taken, &[], fallthrough, &[]);
            for (edge, target) in edges {
                self.builder.switch_to_block(edge);
                self.flow(&state, target);
            }
        }
    }
}

pub(super) fn compile(tier: &mut Tier, site: &Site, layout: Layout) -> Option<Kernel> {
    if tier.loops.work >= MAX_WORK || tier.code_bytes >= MAX_CODE_BYTES {
        return None;
    }
    let mut context = tier.module.make_context();
    let mut frontend = FunctionBuilderContext::new();
    context
        .func
        .signature
        .params
        .push(AbiParam::new(types::I64));
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I32));
    let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
    let mut signature = tier.module.make_signature();
    signature.params.extend([AbiParam::new(types::F64); 2]);
    signature.returns.push(AbiParam::new(types::F64));
    let remainder = builder.import_signature(signature);

    let mut preemption_sig = tier.module.make_signature();
    preemption_sig.params.push(AbiParam::new(types::I64));
    preemption_sig.returns.push(AbiParam::new(types::I32));
    let check_preemption = builder.import_signature(preemption_sig);

    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    let activation = builder.block_params(entry)[0];

    // A block starts at the header, after a branch, and where a jump lands.
    let mut blocks = vec![None; site.operations.len()];
    let mut start = |index: usize| {
        if blocks[index].is_none() {
            blocks[index] = Some(builder.create_block());
        }
    };
    start(0);
    for (index, op) in site.operations.iter().enumerate() {
        for target in op.branch.iter().chain([&op.next]) {
            if let Target::Inside(target) = *target
                && (op.branch.is_some() || target != index + 1)
            {
                start(target);
            }
        }
    }

    let dirty = builder.declare_var(types::I64);
    let iterations = builder.declare_var(types::I64);
    let countdown = builder.declare_var(types::I32);
    let mut emitter = Emitter {
        builder: &mut builder,
        site,
        layout: &layout,
        activation,
        remainder,
        check_preemption,
        inputs: Vec::new(),
        views: ArrayVec::new(),
        blocks,
        registers: [[None; 3]; MAX_REGISTERS],
        dirty,
        iterations,
        countdown,
        exits: Vec::new(),
        checked: FxHashSet::default(),
    };
    emitter.prologue();
    emitter.body();
    let exits = emitter.exits.into_boxed_slice();
    builder.seal_all_blocks();
    builder.finalize();

    let work = context
        .func
        .layout
        .blocks()
        .map(|block| context.func.layout.block_insts(block).count())
        .sum::<usize>();
    if work > MAX_IR || work > MAX_WORK - tier.loops.work {
        return None;
    }
    // Count rejected machine code as work too.
    tier.loops.work += work;
    let name = format!("jit_loop_{}", tier.serial);
    tier.serial += 1;
    let id = tier
        .module
        .declare_function(&name, Linkage::Local, &context.func.signature)
        .ok()?;
    tier.module.define_function(id, &mut context).ok()?;
    tier.code_bytes += context.compiled_code()?.code_buffer().len();
    tier.module.finalize_definitions().ok()?;
    let code = tier.module.get_finalized_function(id);
    // SAFETY: the function above has this signature, and the tier owns its
    // code until every activation has returned.
    let entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };
    Some(Kernel {
        entry,
        inputs: layout.inputs.into_iter().collect(),
        arrays: layout.arrays,
        exits,
    })
}

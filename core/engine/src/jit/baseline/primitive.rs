//! Native operations on the non-owning, primitive portion of the register file.

use arrayvec::ArrayVec;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use rustc_hash::FxHashMap;

use crate::JsValue;
use crate::vm::Instruction;
use crate::vm::opcode::RegisterOperand;

use super::Operation;

/// Test one valid NaN-boxed value. Pointer tags have a clear sign bit
/// and follow all non-owning tags. Signed order also puts every negative
/// double below the first pointer, without masking off its sign or payload.
/// For a bitwise OR of values use `property::may_contain_pointer` instead.
pub(super) fn is_owning(builder: &mut FunctionBuilder<'_>, bits: Value) -> Value {
    builder.ins().icmp_imm(
        IntCC::SignedGreaterThanOrEqual,
        bits,
        JsValue::JIT_FIRST_POINTER_TAG as i64,
    )
}

/// A straight-line run whose connected i32 operations can share unboxed values.
pub(super) struct IntegerChain {
    steps: ArrayVec<(IntegerStep, u32), 8>,
    next: u32,
}

type StagedIntegers = ArrayVec<(RegisterOperand, Value), 8>;

struct IntegerExit {
    fault: Block,
    resume: Block,
    values: StagedIntegers,
}

#[derive(Clone, Copy)]
enum IntegerStep {
    Constant(RegisterOperand, i32),
    Move(RegisterOperand, RegisterOperand),
    Update(RegisterOperand, RegisterOperand, i32),
    Binary(RegisterOperand, RegisterOperand, RegisterOperand, Binary),
}

impl IntegerStep {
    fn from_instruction(instruction: &Instruction) -> Option<Self> {
        Some(match Primitive::from_instruction(instruction)? {
            Primitive::Constant(dst, bits)
                if bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG =>
            {
                Self::Constant(dst, bits as i32)
            }
            Primitive::Move(dst, src) => Self::Move(dst, src),
            Primitive::Update(dst, src, delta) => Self::Update(dst, src, delta),
            Primitive::Binary(dst, lhs, rhs, operation)
                if !matches!(operation, Binary::Compare(_) | Binary::Div) =>
            {
                Self::Binary(dst, lhs, rhs, operation)
            }
            _ => return None,
        })
    }

    fn destination(self) -> RegisterOperand {
        match self {
            Self::Constant(dst, _)
            | Self::Move(dst, _)
            | Self::Update(dst, _, _)
            | Self::Binary(dst, _, _, _) => dst,
        }
    }

    fn reads(self, source: RegisterOperand) -> bool {
        match self {
            Self::Constant(..) => false,
            Self::Move(_, input) | Self::Update(_, input, _) => {
                u32::from(input) == u32::from(source)
            }
            Self::Binary(_, lhs, rhs, _) => [lhs, rhs].map(u32::from).contains(&u32::from(source)),
        }
    }

    fn emit(self, emitter: &mut Emitter<'_, '_>, staged: &[(RegisterOperand, Value)]) -> Value {
        let load = |emitter: &mut Emitter<'_, '_>, register| {
            staged
                .iter()
                .find(|(dst, _)| u32::from(*dst) == u32::from(register))
                .map_or_else(|| emitter.integer(register), |(_, value)| *value)
        };
        match self {
            Self::Constant(_, value) => emitter.builder.ins().iconst(types::I32, i64::from(value)),
            Self::Move(_, src) => load(emitter, src),
            Self::Update(_, src, delta) => {
                let value = load(emitter, src);
                let delta = emitter.builder.ins().iconst(types::I32, i64::from(delta));
                let (result, overflow) = emitter.builder.ins().sadd_overflow(value, delta);
                emitter.guard_unless(overflow);
                result
            }
            Self::Binary(_, lhs, rhs, operation) => {
                let lhs = load(emitter, lhs);
                let rhs = load(emitter, rhs);
                match operation {
                    Binary::Add | Binary::Sub | Binary::Mul => {
                        let (result, needs_float) =
                            checked_integer_arithmetic(emitter.builder, operation, lhs, rhs);
                        emitter.guard_unless(needs_float);
                        result
                    }
                    Binary::And
                    | Binary::Or
                    | Binary::Xor
                    | Binary::ShiftLeft
                    | Binary::ShiftRight
                    | Binary::UnsignedShiftRight => emitter.bitwise(operation, lhs, rhs),
                    Binary::Div | Binary::Compare(_) => unreachable!(),
                }
            }
        }
    }
}

impl IntegerChain {
    pub(super) fn collect(operations: &[Operation]) -> Option<Self> {
        let mut steps = ArrayVec::<(IntegerStep, u32), 8>::new();
        let mut connected = 0;
        let mut bitwise = 0;
        let mut next = operations.first()?.pc;
        for operation in operations.iter().take(8) {
            if operation.pc != next {
                break;
            }
            let Some(step) = IntegerStep::from_instruction(&operation.instruction) else {
                break;
            };
            if steps
                .iter()
                .any(|(previous, _)| step.reads(previous.destination()))
            {
                connected += 1;
            }
            if matches!(
                step,
                IntegerStep::Binary(
                    _,
                    _,
                    _,
                    Binary::And
                        | Binary::Or
                        | Binary::Xor
                        | Binary::ShiftLeft
                        | Binary::ShiftRight
                        | Binary::UnsignedShiftRight,
                )
            ) {
                bitwise += 1;
            }
            steps.push((step, operation.pc));
            next = operation.next;
        }
        // Bitwise operations produce integers and make the following
        // register types predictable inside a connected chain.
        (connected >= 2 && bitwise >= 2).then_some(Self { steps, next })
    }

    pub(super) const fn next_pc(&self) -> u32 {
        self.next
    }

    pub(super) fn len(&self) -> usize {
        self.steps.len()
    }

    pub(super) fn emit(
        self,
        builder: &mut FunctionBuilder<'_>,
        base: Value,
        next: Block,
        first_slow: Block,
        blocks: &FxHashMap<u32, Block>,
    ) {
        let mut staged = StagedIntegers::new();
        let mut exits = ArrayVec::<IntegerExit, 8>::new();
        for (index, (step, pc)) in self.steps.into_iter().enumerate() {
            let fault = builder.create_block();
            let mut emitter = Emitter {
                builder,
                base,
                slow: fault,
                emitted_guard: false,
            };
            let dst = step.destination();
            let previous = staged
                .iter()
                .position(|(register, _)| u32::from(*register) == u32::from(dst));
            if previous.is_none() {
                let old = emitter.load(dst);
                emitter.guard_non_owning(old);
            }
            let result = step.emit(&mut emitter, &staged);
            // Every guard for this step precedes its write. Publish the
            // preceding results before retrying this exact bytecode.
            if emitter.emitted_guard {
                let resume = if index == 0 { first_slow } else { blocks[&pc] };
                exits.push(IntegerExit {
                    fault,
                    resume,
                    values: staged.clone(),
                });
            }
            if let Some(position) = previous {
                staged[position].1 = result;
            } else {
                staged.push((dst, result));
            }
        }
        let mut emitter = Emitter {
            builder,
            base,
            slow: first_slow,
            emitted_guard: false,
        };
        emitter.flush_integers(&staged);
        emitter.builder.ins().jump(next, &[]);
        for exit in exits {
            emitter.builder.switch_to_block(exit.fault);
            emitter.flush_integers(&exit.values);
            emitter.builder.ins().jump(exit.resume, &[]);
        }
    }
}

/// Store a computed primitive into an owning destination using Rust's drop.
pub(super) fn store_signature(
    builder: &mut FunctionBuilder<'_>,
    module: &impl Module,
    pointer_type: Type,
) -> SigRef {
    let mut signature = module.make_signature();
    signature
        .params
        .extend([AbiParam::new(pointer_type), AbiParam::new(types::I64)]);
    builder.import_signature(signature)
}

extern "C" fn replace_with_primitive(destination: *mut JsValue, bits: u64) {
    // SAFETY: only the primitive emitter calls this helper. Its result is
    // non-owning, and the register window points into the exclusive VM stack.
    unsafe { *destination = JsValue::from_jit_primitive(bits) };
}

#[derive(Clone, Copy)]
pub(super) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    And,
    Or,
    Xor,
    ShiftLeft,
    ShiftRight,
    UnsignedShiftRight,
    Compare(IntCC),
}

#[derive(Clone, Copy)]
pub(super) enum Primitive {
    Constant(RegisterOperand, u64),
    Move(RegisterOperand, RegisterOperand),
    Update(RegisterOperand, RegisterOperand, i32),
    Binary(RegisterOperand, RegisterOperand, RegisterOperand, Binary),
    IntegerBranch(RegisterOperand, RegisterOperand, IntCC),
    BooleanBranch(RegisterOperand, bool),
    NullishBranch(RegisterOperand, bool),
}

impl Primitive {
    pub(super) fn from_instruction(instruction: &Instruction) -> Option<Self> {
        use Instruction as I;
        let integer =
            |dst, value: i32| Self::Constant(dst, JsValue::JIT_INT32_TAG | u64::from(value as u32));
        let constant = |dst, value: JsValue| Self::Constant(dst, value.jit_bits());
        Some(match *instruction {
            I::StoreZero { dst } => integer(dst, 0),
            I::StoreOne { dst } => integer(dst, 1),
            I::StoreInt8 { dst, value } => integer(dst, i32::from(value)),
            I::StoreInt16 { dst, value } => integer(dst, i32::from(value)),
            I::StoreInt32 { dst, value } => integer(dst, value),
            I::StoreFloat { dst, value } => constant(dst, JsValue::from(value)),
            I::StoreDouble { dst, value } => constant(dst, JsValue::from(value)),
            I::StoreNan { dst } => constant(dst, JsValue::nan()),
            I::StorePositiveInfinity { dst } => constant(dst, JsValue::from(f64::INFINITY)),
            I::StoreNegativeInfinity { dst } => constant(dst, JsValue::from(f64::NEG_INFINITY)),
            I::StoreTrue { dst } => constant(dst, JsValue::from(true)),
            I::StoreFalse { dst } => constant(dst, JsValue::from(false)),
            I::StoreNull { dst } => constant(dst, JsValue::null()),
            I::StoreUndefined { dst } => constant(dst, JsValue::undefined()),
            I::Move { dst, src } => Self::Move(dst, src),
            I::Inc { dst, src } => Self::Update(dst, src, 1),
            I::Dec { dst, src } => Self::Update(dst, src, -1),
            I::Add { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Add),
            I::Sub { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Sub),
            I::Mul { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Mul),
            I::Div { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Div),
            I::BitAnd { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::And),
            I::BitOr { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Or),
            I::BitXor { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Xor),
            I::ShiftLeft { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::ShiftLeft),
            I::ShiftRight { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::ShiftRight),
            I::UnsignedShiftRight { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::UnsignedShiftRight)
            }
            I::LessThan { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::Compare(IntCC::SignedLessThan))
            }
            I::LessThanOrEq { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::Compare(IntCC::SignedLessThanOrEqual))
            }
            I::GreaterThan { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::Compare(IntCC::SignedGreaterThan))
            }
            I::GreaterThanOrEq { dst, lhs, rhs } => Self::Binary(
                dst,
                lhs,
                rhs,
                Binary::Compare(IntCC::SignedGreaterThanOrEqual),
            ),
            I::StrictEq { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::Compare(IntCC::Equal))
            }
            I::StrictNotEq { dst, lhs, rhs } => {
                Self::Binary(dst, lhs, rhs, Binary::Compare(IntCC::NotEqual))
            }
            I::JumpIfNotLessThan { lhs, rhs, .. } => {
                Self::IntegerBranch(lhs, rhs, IntCC::SignedGreaterThanOrEqual)
            }
            I::JumpIfNotLessThanOrEqual { lhs, rhs, .. } => {
                Self::IntegerBranch(lhs, rhs, IntCC::SignedGreaterThan)
            }
            I::JumpIfNotGreaterThan { lhs, rhs, .. } => {
                Self::IntegerBranch(lhs, rhs, IntCC::SignedLessThanOrEqual)
            }
            I::JumpIfNotGreaterThanOrEqual { lhs, rhs, .. } => {
                Self::IntegerBranch(lhs, rhs, IntCC::SignedLessThan)
            }
            I::JumpIfNotEqual { lhs, rhs, .. } => Self::IntegerBranch(lhs, rhs, IntCC::NotEqual),
            I::JumpIfTrue { value, .. } | I::LogicalOr { value, .. } => {
                Self::BooleanBranch(value, true)
            }
            I::JumpIfFalse { value, .. } | I::LogicalAnd { value, .. } => {
                Self::BooleanBranch(value, false)
            }
            I::JumpIfNotUndefined { value, .. } => Self::NullishBranch(value, false),
            I::JumpIfNullOrUndefined { value, .. } => Self::NullishBranch(value, true),
            _ => return None,
        })
    }

    /// Emit the successful primitive path. Any type, ownership, or overflow
    /// miss reaches the original handler with the entire frame unmodified.
    pub(super) fn emit(
        self,
        builder: &mut FunctionBuilder<'_>,
        base: Value,
        slow: Block,
        next: Block,
        target: Option<Block>,
        store: SigRef,
    ) {
        let mut emitter = Emitter {
            builder,
            base,
            slow,
            emitted_guard: false,
        };
        let (dst, result) = match self {
            Self::Constant(dst, bits) => {
                (dst, emitter.builder.ins().iconst(types::I64, bits as i64))
            }
            Self::Move(dst, src) => {
                let value = emitter.load(src);
                emitter.guard_non_owning(value);
                (dst, value)
            }
            Self::Update(dst, src, delta) => {
                let value = emitter.integer(src);
                let delta = emitter.builder.ins().iconst(types::I32, i64::from(delta));
                let (result, overflow) = emitter.builder.ins().sadd_overflow(value, delta);
                emitter.guard_unless(overflow);
                (dst, emitter.box_integer(result))
            }
            Self::Binary(dst, lhs, rhs, operation) => (dst, emitter.binary(operation, lhs, rhs)),
            Self::IntegerBranch(lhs, rhs, condition) => {
                let lhs = emitter.integer(lhs);
                let rhs = emitter.integer(rhs);
                let result = emitter.builder.ins().icmp(condition, lhs, rhs);
                emitter
                    .builder
                    .ins()
                    .brif(result, target.expect("branch target"), &[], next, &[]);
                return;
            }
            Self::BooleanBranch(register, sense) => {
                let value = emitter.load(register);
                let tag = JsValue::from(false).jit_bits();
                let kind = emitter.kind(value);
                let wrong_kind = emitter
                    .builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, kind, tag as i64);
                emitter.guard_unless(wrong_kind);
                let result = emitter.builder.ins().icmp_imm(
                    IntCC::Equal,
                    value,
                    JsValue::from(sense).jit_bits() as i64,
                );
                emitter
                    .builder
                    .ins()
                    .brif(result, target.expect("branch target"), &[], next, &[]);
                return;
            }
            Self::NullishBranch(register, include_null) => {
                let value = emitter.load(register);
                let result = if include_null {
                    let kind = emitter.kind(value);
                    emitter.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::null().jit_bits() as i64,
                    )
                } else {
                    emitter.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        value,
                        JsValue::undefined().jit_bits() as i64,
                    )
                };
                emitter
                    .builder
                    .ins()
                    .brif(result, target.expect("branch target"), &[], next, &[]);
                return;
            }
        };

        // A raw store is sufficient when the previous value is non-owning.
        // Otherwise keep the computed result and let Rust drop the old value.
        let previous = emitter.load(dst);
        let owning = is_owning(emitter.builder, previous);
        let replace = emitter.builder.create_block();
        let raw = emitter.builder.create_block();
        emitter.builder.ins().brif(owning, replace, &[], raw, &[]);
        emitter.builder.switch_to_block(raw);
        emitter
            .builder
            .ins()
            .store(MemFlags::trusted(), result, base, register_offset(dst));
        emitter.builder.ins().jump(next, &[]);

        emitter.builder.switch_to_block(replace);
        let helper = emitter.builder.ins().iconst(
            types::I64,
            replace_with_primitive as *const () as usize as i64,
        );
        let destination = emitter
            .builder
            .ins()
            .iadd_imm(base, i64::from(register_offset(dst)));
        emitter
            .builder
            .ins()
            .call_indirect(store, helper, &[destination, result]);
        emitter.builder.ins().jump(next, &[]);
    }
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    base: Value,
    slow: Block,
    emitted_guard: bool,
}

impl Emitter<'_, '_> {
    fn load(&mut self, register: RegisterOperand) -> Value {
        self.builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            self.base,
            register_offset(register),
        )
    }

    fn kind(&mut self, value: Value) -> Value {
        self.builder
            .ins()
            .band_imm(value, JsValue::JIT_KIND_MASK as i64)
    }

    fn guard_unless(&mut self, failed: Value) {
        self.emitted_guard = true;
        let passed = self.builder.create_block();
        self.builder.ins().brif(failed, self.slow, &[], passed, &[]);
        self.builder.switch_to_block(passed);
    }

    fn guard_non_owning(&mut self, value: Value) {
        let owning = is_owning(self.builder, value);
        self.guard_unless(owning);
    }

    fn integer(&mut self, register: RegisterOperand) -> Value {
        let value = self.load(register);
        let kind = self.kind(value);
        let wrong_kind =
            self.builder
                .ins()
                .icmp_imm(IntCC::NotEqual, kind, JsValue::JIT_INT32_TAG as i64);
        self.guard_unless(wrong_kind);
        self.builder.ins().ireduce(types::I32, value)
    }

    fn box_integer(&mut self, value: Value) -> Value {
        let payload = self.builder.ins().uextend(types::I64, value);
        self.builder
            .ins()
            .bor_imm(payload, JsValue::JIT_INT32_TAG as i64)
    }

    fn flush_integers(&mut self, staged: &[(RegisterOperand, Value)]) {
        for &(dst, value) in staged {
            let boxed = self.box_integer(value);
            self.builder
                .ins()
                .store(MemFlags::trusted(), boxed, self.base, register_offset(dst));
        }
    }

    fn binary(&mut self, operation: Binary, lhs: RegisterOperand, rhs: RegisterOperand) -> Value {
        if matches!(
            operation,
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div
        ) {
            return self.number_arithmetic(operation, lhs, rhs);
        }
        let lhs = self.integer(lhs);
        let rhs = self.integer(rhs);
        if let Binary::Compare(cc) = operation {
            let result = self.builder.ins().icmp(cc, lhs, rhs);
            let result = self.builder.ins().uextend(types::I64, result);
            self.builder
                .ins()
                .bor_imm(result, JsValue::from(false).jit_bits() as i64)
        } else {
            let result = self.bitwise(operation, lhs, rhs);
            self.box_integer(result)
        }
    }

    fn bitwise(&mut self, operation: Binary, lhs: Value, rhs: Value) -> Value {
        match operation {
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div | Binary::Compare(_) => {
                unreachable!()
            }
            Binary::And => self.builder.ins().band(lhs, rhs),
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => self.builder.ins().ishl(lhs, rhs),
            Binary::ShiftRight => self.builder.ins().sshr(lhs, rhs),
            Binary::UnsignedShiftRight => {
                let result = self.builder.ins().ushr(lhs, rhs);
                let outside_i32 = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::SignedLessThan, result, 0);
                self.guard_unless(outside_i32);
                result
            }
        }
    }

    fn number_arithmetic(
        &mut self,
        operation: Binary,
        lhs: RegisterOperand,
        rhs: RegisterOperand,
    ) -> Value {
        let left = self.load(lhs);
        let right = self.load(rhs);
        let left_kind = self.kind(left);
        let right_kind = self.kind(right);
        let integer_tag = JsValue::JIT_INT32_TAG as i64;
        let left_i32 = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, left_kind, integer_tag);
        let right_i32 = self
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, right_kind, integer_tag);
        let both_i32 = self.builder.ins().band(left_i32, right_i32);
        let floating = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);

        if matches!(operation, Binary::Div) {
            // The interpreter keeps exact integer quotients in the integer
            // representation. Leave that case to its existing handler.
            self.builder
                .ins()
                .brif(both_i32, self.slow, &[], floating, &[]);
        } else {
            let integral = self.builder.create_block();
            self.builder
                .ins()
                .brif(both_i32, integral, &[], floating, &[]);
            self.builder.switch_to_block(integral);
            let lhs = self.builder.ins().ireduce(types::I32, left);
            let rhs = self.builder.ins().ireduce(types::I32, right);
            let (result, needs_float) =
                checked_integer_arithmetic(self.builder, operation, lhs, rhs);
            let boxed = self.box_integer(result);
            self.builder
                .ins()
                .brif(needs_float, floating, &[], done, &[boxed.into()]);
        }

        self.builder.switch_to_block(floating);
        let lhs = self.number_as_f64(left, left_kind, left_i32);
        let rhs = self.number_as_f64(right, right_kind, right_i32);
        let result = match operation {
            Binary::Add => self.builder.ins().fadd(lhs, rhs),
            Binary::Sub => self.builder.ins().fsub(lhs, rhs),
            Binary::Mul => self.builder.ins().fmul(lhs, rhs),
            Binary::Div => self.builder.ins().fdiv(lhs, rhs),
            _ => unreachable!(),
        };
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, result, result);
        let canonical_nan = self
            .builder
            .ins()
            .iconst(types::I64, JsValue::nan().jit_bits() as i64);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlags::new(), result);
        let boxed = self.builder.ins().select(nan, canonical_nan, bits);
        self.builder.ins().jump(done, &[boxed.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    fn number_as_f64(&mut self, bits: Value, kind: Value, is_i32: Value) -> Value {
        // The kind mask drops the sign bit. Canonical NaN and all f64
        // encodings are below the integer tag, including negative numbers.
        let invalid = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            kind,
            JsValue::JIT_INT32_TAG as i64,
        );
        self.guard_unless(invalid);
        let float = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlags::new(), bits);
        let integer = self.builder.ins().ireduce(types::I32, bits);
        let converted = self.builder.ins().fcvt_from_sint(types::F64, integer);
        self.builder.ins().select(is_i32, converted, float)
    }
}

/// An integer product is negative zero only for zero times a negative
/// operand. Overflow is handled separately, including a wrapped zero.
pub(super) fn product_is_negative_zero(
    builder: &mut FunctionBuilder<'_>,
    lhs: Value,
    rhs: Value,
    product: Value,
) -> Value {
    use cranelift_codegen::ir::{InstructionData, Opcode};
    if lhs == rhs {
        return builder.ins().iconst(types::I8, 0);
    }
    for (constant, other) in [(lhs, rhs), (rhs, lhs)] {
        if let Some(inst) = builder.func.dfg.value_def(constant).inst()
            && let InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            } = builder.func.dfg.insts[inst]
        {
            return match imm.bits() as i32 {
                0 => builder.ins().icmp_imm(IntCC::SignedLessThan, other, 0),
                ..0 => builder.ins().icmp_imm(IntCC::Equal, other, 0),
                _ => builder.ins().iconst(types::I8, 0),
            };
        }
    }
    let zero = builder.ins().icmp_imm(IntCC::Equal, product, 0);
    let sign = builder.ins().bor(lhs, rhs);
    let negative = builder.ins().icmp_imm(IntCC::SignedLessThan, sign, 0);
    builder.ins().band(zero, negative)
}

pub(super) fn checked_integer_arithmetic(
    builder: &mut FunctionBuilder<'_>,
    operation: Binary,
    lhs: Value,
    rhs: Value,
) -> (Value, Value) {
    let (result, overflow) = match operation {
        Binary::Add => builder.ins().sadd_overflow(lhs, rhs),
        Binary::Sub => builder.ins().ssub_overflow(lhs, rhs),
        Binary::Mul => builder.ins().smul_overflow(lhs, rhs),
        _ => unreachable!(),
    };
    let needs_float = if matches!(operation, Binary::Mul) {
        let negative_zero = product_is_negative_zero(builder, lhs, rhs, result);
        builder.ins().bor(overflow, negative_zero)
    } else {
        overflow
    };
    (result, needs_float)
}

pub(super) fn register_offset(register: RegisterOperand) -> i32 {
    // The bounded register operands index a contiguous 64-bit JsValue window.
    const { assert!(size_of::<JsValue>() == size_of::<u64>()) };
    (usize::from(register) * size_of::<JsValue>()) as i32
}

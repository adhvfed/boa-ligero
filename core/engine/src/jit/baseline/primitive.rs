//! Native operations on the non-owning, primitive portion of the register file.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block, InstBuilder, MemFlags, Value, types};
use cranelift_frontend::FunctionBuilder;

use crate::JsValue;
use crate::vm::Instruction;
use crate::vm::opcode::RegisterOperand;

#[derive(Clone, Copy)]
pub(super) enum Binary {
    Add,
    Sub,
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
            I::StoreTrue { dst } => constant(dst, JsValue::from(true)),
            I::StoreFalse { dst } => constant(dst, JsValue::from(false)),
            I::StoreNull { dst } => constant(dst, JsValue::null()),
            I::StoreUndefined { dst } => constant(dst, JsValue::undefined()),
            I::Move { dst, src } => Self::Move(dst, src),
            I::Inc { dst, src } => Self::Update(dst, src, 1),
            I::Dec { dst, src } => Self::Update(dst, src, -1),
            I::Add { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Add),
            I::Sub { dst, lhs, rhs } => Self::Binary(dst, lhs, rhs, Binary::Sub),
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
            I::JumpIfTrue { value, .. } => Self::BooleanBranch(value, true),
            I::JumpIfFalse { value, .. } => Self::BooleanBranch(value, false),
            I::LogicalOr { value, .. } => Self::BooleanBranch(value, true),
            I::LogicalAnd { value, .. } => Self::BooleanBranch(value, false),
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
    ) {
        let mut emitter = Emitter {
            builder,
            base,
            slow,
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
            Self::Binary(dst, lhs, rhs, operation) => {
                let lhs = emitter.integer(lhs);
                let rhs = emitter.integer(rhs);
                (dst, emitter.binary(operation, lhs, rhs))
            }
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

        // Neither reading a borrowed word nor writing non-owning bits can
        // run a destructor or invalidate the register window.
        let previous = emitter.load(dst);
        emitter.guard_non_owning(previous);
        emitter
            .builder
            .ins()
            .store(MemFlags::trusted(), result, base, register_offset(dst));
        emitter.builder.ins().jump(next, &[]);
    }
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    base: Value,
    slow: Block,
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
        let passed = self.builder.create_block();
        self.builder.ins().brif(failed, self.slow, &[], passed, &[]);
        self.builder.switch_to_block(passed);
    }

    fn guard_non_owning(&mut self, value: Value) {
        let kind = self.kind(value);
        let owning = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        );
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

    fn binary(&mut self, operation: Binary, lhs: Value, rhs: Value) -> Value {
        let result = match operation {
            Binary::Add | Binary::Sub => {
                let (result, overflow) = if matches!(operation, Binary::Add) {
                    self.builder.ins().sadd_overflow(lhs, rhs)
                } else {
                    self.builder.ins().ssub_overflow(lhs, rhs)
                };
                self.guard_unless(overflow);
                result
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
            Binary::Compare(cc) => {
                let result = self.builder.ins().icmp(cc, lhs, rhs);
                let result = self.builder.ins().uextend(types::I64, result);
                return self
                    .builder
                    .ins()
                    .bor_imm(result, JsValue::from(false).jit_bits() as i64);
            }
        };
        self.box_integer(result)
    }
}

fn register_offset(register: RegisterOperand) -> i32 {
    // The bounded register operands index a contiguous 64-bit JsValue window.
    const { assert!(size_of::<JsValue>() == size_of::<u64>()) };
    (usize::from(register) * size_of::<JsValue>()) as i32
}

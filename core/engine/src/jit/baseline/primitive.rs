//! Native operations on the non-owning, primitive portion of the register file.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value, types};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::JsValue;
use crate::vm::Instruction;
use crate::vm::opcode::RegisterOperand;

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
        store: SigRef,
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
        let owning = emitter.is_owning(previous);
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
        let owning = self.is_owning(value);
        self.guard_unless(owning);
    }

    fn is_owning(&mut self, value: Value) -> Value {
        let kind = self.kind(value);
        self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            kind,
            JsValue::JIT_FIRST_POINTER_TAG as i64,
        )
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

    fn binary(&mut self, operation: Binary, lhs: RegisterOperand, rhs: RegisterOperand) -> Value {
        if matches!(
            operation,
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div
        ) {
            return self.number_arithmetic(operation, lhs, rhs);
        }
        let lhs = self.integer(lhs);
        let rhs = self.integer(rhs);
        let result = match operation {
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div => unreachable!(),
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
            let (result, overflow) = match operation {
                Binary::Add => self.builder.ins().sadd_overflow(lhs, rhs),
                Binary::Sub => self.builder.ins().ssub_overflow(lhs, rhs),
                Binary::Mul => self.builder.ins().smul_overflow(lhs, rhs),
                _ => unreachable!(),
            };
            let needs_float = if matches!(operation, Binary::Mul) {
                let zero = self.builder.ins().icmp_imm(IntCC::Equal, result, 0);
                let sign = self.builder.ins().bor(lhs, rhs);
                let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, sign, 0);
                let negative_zero = self.builder.ins().band(zero, negative);
                self.builder.ins().bor(overflow, negative_zero)
            } else {
                overflow
            };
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

fn register_offset(register: RegisterOperand) -> i32 {
    // The bounded register operands index a contiguous 64-bit JsValue window.
    const { assert!(size_of::<JsValue>() == size_of::<u64>()) };
    (usize::from(register) * size_of::<JsValue>()) as i32
}

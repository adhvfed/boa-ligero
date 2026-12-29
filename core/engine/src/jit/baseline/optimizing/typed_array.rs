//! Numeric element access shared by graph code and specialized loop kernels.

use crate::builtins::{number::f64_to_int32, typed_array::TypedArrayKind};
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlags, Signature, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;

extern "C" fn to_int32(number: f64) -> i32 {
    f64_to_int32(number)
}

/// Truncating to i64 and keeping the low bits implements all six wrapping
/// integer conversions. Saturation (including infinity) needs the full JS
/// modulo conversion. The cold helper is pure and cannot run JS or GC.
fn wrapping_integer(builder: &mut FunctionBuilder<'_>, number: Value) -> Value {
    let wide = builder.ins().fcvt_to_sint_sat(types::I64, number);
    let low = builder.ins().icmp_imm(IntCC::Equal, wide, i64::MIN);
    let high = builder.ins().icmp_imm(IntCC::Equal, wide, i64::MAX);
    let saturated = builder.ins().bor(low, high);
    let integer = builder.ins().ireduce(types::I32, wide);
    let slow = builder.create_block();
    builder.set_cold_block(slow);
    let done = builder.create_block();
    builder.append_block_param(done, types::I32);
    builder
        .ins()
        .brif(saturated, slow, &[], done, &[integer.into()]);
    builder.switch_to_block(slow);
    let mut sig = Signature::new(builder.func.signature.call_conv);
    sig.params.push(AbiParam::new(types::F64));
    sig.returns.push(AbiParam::new(types::I32));
    let sig = builder.import_signature(sig);
    let helper = builder
        .ins()
        .iconst(types::I64, to_int32 as *const () as usize as i64);
    let call = builder.ins().call_indirect(sig, helper, &[number]);
    let converted = builder.inst_results(call)[0];
    builder.ins().jump(done, &[converted.into()]);
    builder.switch_to_block(done);
    builder.block_params(done)[0]
}

/// Load a checked numeric element. Preserve the raw bits of unsigned
/// 32-bit integers so graph code can still box small values as integers.
/// Callers canonicalize `NaN` values before storing a double in a boxed value.
pub(super) fn load(
    builder: &mut FunctionBuilder<'_>,
    kind: TypedArrayKind,
    address: Value,
) -> Value {
    use TypedArrayKind as K;
    let flags = MemFlags::trusted();
    match kind {
        K::Int8 => builder.ins().sload8(types::I32, flags, address, 0),
        K::Uint8 | K::Uint8Clamped => builder.ins().uload8(types::I32, flags, address, 0),
        K::Int16 => builder.ins().sload16(types::I32, flags, address, 0),
        K::Uint16 => builder.ins().uload16(types::I32, flags, address, 0),
        K::Int32 | K::Uint32 => builder.ins().load(types::I32, flags, address, 0),
        K::Float32 => {
            let value = builder.ins().load(types::F32, flags, address, 0);
            builder.ins().fpromote(types::F64, value)
        }
        K::Float64 => builder.ins().load(types::F64, flags, address, 0),
        _ => unreachable!("unsupported typed array kind"),
    }
}

/// Store an unboxed i32 or f64 into a checked, writable element. The original
/// assignment value stays in its register, independent of the conversion.
pub(super) fn store(
    builder: &mut FunctionBuilder<'_>,
    kind: TypedArrayKind,
    address: Value,
    value: Value,
) {
    use TypedArrayKind as K;
    let integer = builder.func.dfg.value_type(value) == types::I32;
    let flags = MemFlags::trusted();
    match kind {
        K::Float32 | K::Float64 => {
            let number = if integer {
                builder.ins().fcvt_from_sint(types::F64, value)
            } else {
                value
            };
            let number = if kind == K::Float32 {
                builder.ins().fdemote(types::F32, number)
            } else {
                number
            };
            builder.ins().store(flags, number, address, 0);
        }
        K::Uint8Clamped => {
            // nearest rounds ties to even. Saturating conversion maps NaN to zero.
            let rounded = if integer {
                value
            } else {
                let nearest = builder.ins().nearest(value);
                builder.ins().fcvt_to_sint_sat(types::I32, nearest)
            };
            let zero = builder.ins().iconst(types::I32, 0);
            let max = builder.ins().iconst(types::I32, 255);
            let nonnegative = builder.ins().smax(rounded, zero);
            let clamped = builder.ins().smin(nonnegative, max);
            builder.ins().istore8(flags, clamped, address, 0);
        }
        K::Int8 | K::Uint8 | K::Int16 | K::Uint16 | K::Int32 | K::Uint32 => {
            let bits = if integer {
                value
            } else {
                wrapping_integer(builder, value)
            };
            match kind.element_size() {
                1 => builder.ins().istore8(flags, bits, address, 0),
                2 => builder.ins().istore16(flags, bits, address, 0),
                _ => builder.ins().store(flags, bits, address, 0),
            };
        }
        _ => unreachable!("unsupported typed view"),
    }
}

/// The flag belongs to the backing `ArrayBuffer`, independently of the
/// `TypedArray` object's own borrow flag. Both must allow direct memory access.
pub(super) fn buffer_borrow(builder: &mut FunctionBuilder<'_>, slot: Value) -> Value {
    builder.ins().load(
        types::I32,
        MemFlags::trusted(),
        slot,
        crate::builtins::array_buffer::ArrayBuffer::JIT_BORROW_FROM_DATA_SLOT,
    )
}

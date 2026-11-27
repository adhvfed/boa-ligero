//! Direct named data accesses guarded by the inline cache.

use std::{mem::offset_of, rc::Rc};

use boa_gc::GcRefCell;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Value, condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use crate::{
    JsObject, JsValue,
    object::{
        ErasedObject, ObjectStorage, PropertyMap,
        internal_methods::{
            InternalObjectMethods, ordinary_define_own_property, ordinary_get,
            ordinary_get_own_property, ordinary_get_prototype_of, ordinary_set, ordinary_try_get,
        },
        shape::Shape,
    },
    vm::{
        CodeBlock, NativeOwnCache, NativeOwnSlot,
        opcode::{IndexOperand, Instruction, RegisterOperand},
    },
};

pub(super) fn copy_signature(builder: &mut FunctionBuilder<'_>, module: &impl Module) -> SigRef {
    let mut signature = module.make_signature();
    signature.params.extend([AbiParam::new(types::I64); 2]);
    builder.import_signature(signature)
}

extern "C" fn copy_slot(destination: *mut JsValue, source: *const JsValue) {
    // SAFETY: the emitter supplies two initialized slots in the current window
    // or in an unborrowed object. Clone first because both pointers may alias.
    unsafe {
        let value = (&*source).clone();
        (&mut *destination).overwrite(value);
    }
}

pub(super) struct Access {
    object: RegisterOperand,
    value: RegisterOperand,
    cache: IndexOperand,
    write: bool,
}

impl Access {
    pub(super) fn from_instruction(instruction: &Instruction) -> Option<Self> {
        let (object, value, cache, write) = match *instruction {
            Instruction::GetPropertyByName {
                dst,
                value,
                ic_index,
            }
            | Instruction::GetPropertyByNameWithThis {
                dst,
                value,
                ic_index,
                ..
            } => (value, dst, ic_index, false),
            Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            } => (object, value, ic_index, true),
            _ => return None,
        };
        Some(Self {
            object,
            value,
            cache,
            write,
        })
    }

    pub(super) fn emit(
        self,
        builder: &mut FunctionBuilder<'_>,
        code: &CodeBlock,
        copy: SigRef,
        registers: Value,
        miss: Block,
        next: Block,
    ) -> Rc<NativeOwnCache> {
        let mut emitter = Emitter { builder, miss };
        let receiver = emitter.register(registers, self.object);
        let boxed = emitter.load(types::I64, receiver, 0);
        let kind = emitter
            .builder
            .ins()
            .band_imm(boxed, JsValue::JIT_KIND_MASK as i64);
        emitter.require(kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
        let object = emitter
            .builder
            .ins()
            .band_imm(boxed, JsValue::JIT_POINTER_MASK as i64);

        let properties = JsObject::JIT_PROPERTIES_OFFSET;
        let shape = properties + offset_of!(PropertyMap, shape);
        let tag = emitter.load(types::I8, object, shape);
        emitter.require(tag, Shape::JIT_SHARED_TAG);

        let borrow = emitter.load(types::I64, object, JsObject::JIT_BORROW_OFFSET);
        emitter.require(borrow, GcRefCell::<ErasedObject>::UNBORROWED as i64);

        let cache = code.ic[usize::from(self.cache)].native_own_slot();
        let cached = emitter
            .builder
            .ins()
            .iconst(types::I64, cache.slot_ptr() as i64);
        let expected = emitter.load(types::I64, cached, offset_of!(NativeOwnSlot, shape));
        let actual = emitter.load(types::I64, object, shape + Shape::JIT_SHARED_POINTER_OFFSET);
        let matched = emitter.builder.ins().icmp(IntCC::Equal, actual, expected);
        emitter.guard(matched);

        let vtable = emitter.load(types::I64, object, JsObject::JIT_VTABLE_OFFSET);
        emitter.method(
            vtable,
            offset_of!(InternalObjectMethods, __get_own_property__),
            ordinary_get_own_property as *const (),
        );
        if self.write {
            let writable = emitter.load(types::I8, cached, offset_of!(NativeOwnSlot, writable));
            emitter.require(writable, 1);
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __set__),
                ordinary_set as *const (),
            );
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __get_prototype_of__),
                ordinary_get_prototype_of as *const (),
            );
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __define_own_property__),
                ordinary_define_own_property as *const (),
            );
        } else {
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __get__),
                ordinary_get as *const (),
            );
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __try_get__),
                ordinary_try_get as *const (),
            );
        }

        let storage = properties + offset_of!(PropertyMap, storage);
        let length = emitter.load(types::I64, object, storage + ObjectStorage::LENGTH_OFFSET);
        let index = emitter.load(types::I32, cached, offset_of!(NativeOwnSlot, index));
        let index = emitter.builder.ins().uextend(types::I64, index);
        let initialized = emitter
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, length);
        emitter.guard(initialized);
        let data = emitter.load(types::I64, object, storage + ObjectStorage::DATA_OFFSET);
        let offset = emitter
            .builder
            .ins()
            .imul_imm(index, size_of::<JsValue>() as i64);
        let slot = emitter.builder.ins().iadd(data, offset);
        let register = emitter.register(registers, self.value);
        let (destination, source) = if self.write {
            (slot, register)
        } else {
            (register, slot)
        };
        #[cfg(test)]
        {
            let counter = emitter
                .builder
                .ins()
                .iconst(types::I64, cache.hits_ptr() as i64);
            let hits = emitter.load(types::I64, counter, 0);
            let hits = emitter.builder.ins().iadd_imm(hits, 1);
            emitter
                .builder
                .ins()
                .store(MemFlags::trusted(), hits, counter, 0);
        }

        // The guards and copy execute without JS reentry or collection.
        // Primitive bits can be copied directly. For reference values, Rust
        // clones the source and releases the old destination.
        let incoming = emitter.load(types::I64, source, 0);
        let previous = emitter.load(types::I64, destination, 0);
        let source_owns = is_owning(emitter.builder, incoming);
        let destination_owns = is_owning(emitter.builder, previous);
        let combined = emitter.builder.ins().bor(source_owns, destination_owns);
        let owned = emitter.builder.create_block();
        let primitive = emitter.builder.create_block();
        emitter
            .builder
            .ins()
            .brif(combined, owned, &[], primitive, &[]);
        emitter.builder.switch_to_block(owned);
        let copy_address = emitter
            .builder
            .ins()
            .iconst(types::I64, copy_slot as *const () as i64);
        emitter
            .builder
            .ins()
            .call_indirect(copy, copy_address, &[destination, source]);
        emitter.builder.ins().jump(next, &[]);
        emitter.builder.switch_to_block(primitive);
        emitter
            .builder
            .ins()
            .store(MemFlags::trusted(), incoming, destination, 0);
        emitter.builder.ins().jump(next, &[]);
        cache
    }
}

fn is_owning(builder: &mut FunctionBuilder<'_>, bits: Value) -> Value {
    let kind = builder.ins().band_imm(bits, JsValue::JIT_KIND_MASK as i64);
    builder.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        kind,
        JsValue::JIT_FIRST_POINTER_TAG as i64,
    )
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    miss: Block,
}

impl Emitter<'_, '_> {
    fn register(&mut self, registers: Value, register: RegisterOperand) -> Value {
        self.builder.ins().iadd_imm(
            registers,
            i64::from(u32::from(register)) * size_of::<JsValue>() as i64,
        )
    }

    fn load(&mut self, ty: cranelift_codegen::ir::Type, base: Value, offset: usize) -> Value {
        self.builder
            .ins()
            .load(ty, MemFlags::trusted(), base, offset as i32)
    }

    fn method(&mut self, vtable: Value, offset: usize, expected: *const ()) {
        let actual = self.load(types::I64, vtable, offset);
        self.require(actual, expected as i64);
    }

    fn require(&mut self, actual: Value, expected: i64) {
        let matched = self.builder.ins().icmp_imm(IntCC::Equal, actual, expected);
        self.guard(matched);
    }

    fn guard(&mut self, condition: Value) {
        let hit = self.builder.create_block();
        self.builder.ins().brif(condition, hit, &[], self.miss, &[]);
        self.builder.switch_to_block(hit);
    }
}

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
            InternalObjectMethods, ORDINARY_INTERNAL_METHODS, READS_NAMED,
            ordinary_define_own_property, ordinary_get_own_property, ordinary_get_prototype_of,
            ordinary_set,
        },
        shape::Shape,
    },
    vm::{
        CodeBlock, NativeInheritedSlot, NativeNamedSlot, NativeOwnCache, NativeOwnSlot,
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
        let object = emitter.shared_object(boxed);
        let cache = code.ic[usize::from(self.cache)].native_own_slot();
        let (cached, expected) = emitter.cached_shape(&cache);
        let actual = emitter.shape_identity(object);
        emitter.require_shape(actual, expected);

        let vtable = emitter.load(types::I64, object, JsObject::JIT_VTABLE_OFFSET);
        if self.write {
            emitter.method(
                vtable,
                offset_of!(InternalObjectMethods, __get_own_property__),
                ordinary_get_own_property as *const (),
            );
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
            emitter.ordinary_reads(vtable);
        }

        let length = emitter.storage(object, ObjectStorage::LENGTH_OFFSET);
        let index = emitter.initialized_index(cached, length);
        let data = emitter.storage(object, ObjectStorage::DATA_OFFSET);
        let slot = emitter.data_slot(data, index);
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
        // Joining the bits can send non-owning values to Rust. All tag bits
        // from either value are still present, so it cannot miss a pointer.
        let combined = emitter.builder.ins().bor(incoming, previous);
        let may_own = is_owning(emitter.builder, combined);
        let owned = emitter.builder.create_block();
        let primitive = emitter.builder.create_block();
        emitter
            .builder
            .ins()
            .brif(may_own, owned, &[], primitive, &[]);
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

/// Object facts shared by own-slot reads in a region with no calls or writes.
#[derive(Clone, Copy)]
pub(super) struct ReadReceiver {
    pub(super) shape: Value,
    length: Value,
    data: Value,
}

impl ReadReceiver {
    pub(super) fn emit(builder: &mut FunctionBuilder<'_>, miss: Block, boxed: Value) -> Self {
        let mut emitter = Emitter { builder, miss };
        let object = emitter.shared_object(boxed);
        let shape = emitter.shape_identity(object);
        let vtable = emitter.load(types::I64, object, JsObject::JIT_VTABLE_OFFSET);
        emitter.ordinary_reads(vtable);
        Self {
            shape,
            length: emitter.storage(object, ObjectStorage::LENGTH_OFFSET),
            data: emitter.storage(object, ObjectStorage::DATA_OFFSET),
        }
    }

    /// The slot at a fixed index. The receiver's layout, which the caller
    /// compared, fixes the index. The storage can still be shorter.
    pub(super) fn indexed_slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        index: u32,
    ) -> Value {
        let mut emitter = Emitter { builder, miss };
        let index = emitter.builder.ins().iconst(types::I64, i64::from(index));
        let initialized = emitter
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, self.length);
        emitter.guard(initialized);
        emitter.data_slot(self.data, index)
    }

    pub(super) fn slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        cache: &NativeOwnCache,
    ) -> Value {
        let mut emitter = Emitter { builder, miss };
        let (cached, expected) = emitter.cached_shape(cache);
        emitter.require_shape(self.shape, expected);
        let index = emitter.initialized_index(cached, self.length);
        emitter.data_slot(self.data, index)
    }
}

pub(super) fn writable_own_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    boxed: Value,
    cache: &NativeOwnCache,
) -> Value {
    let mut emitter = Emitter { builder, miss };
    let object = emitter.shared_object(boxed);
    let vtable = emitter.load(types::I64, object, JsObject::JIT_VTABLE_OFFSET);
    emitter.require(vtable, (&raw const ORDINARY_INTERNAL_METHODS) as i64);
    let (cached, expected) = emitter.cached_shape(cache);
    let actual = emitter.shape_identity(object);
    emitter.require_shape(actual, expected);
    let writable = emitter.load(types::I8, cached, offset_of!(NativeOwnSlot, writable));
    emitter.require(writable, 1);
    let length = emitter.storage(object, ObjectStorage::LENGTH_OFFSET);
    let index = emitter.initialized_index(cached, length);
    let data = emitter.storage(object, ObjectStorage::DATA_OFFSET);
    emitter.data_slot(data, index)
}

/// Load the current storage only after checking the prototype layout.
pub(super) fn inherited_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    entry: &NativeInheritedSlot,
) -> Value {
    fixed_named_slot(builder, miss, entry.prototype, &entry.field)
}

pub(super) fn fixed_named_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
) -> Value {
    let mut emitter = Emitter { builder, miss };
    let holder = emitter.builder.ins().iconst(types::I64, object as i64);
    emitter.require_unborrowed(holder);
    let (tag, identity) = field.shape.jit_identity();
    let actual_tag = emitter.load(types::I8, holder, Emitter::SHAPE_OFFSET);
    emitter.require(actual_tag, tag);
    let shape = emitter.shape_identity(holder);
    emitter.require(shape, identity as i64);
    if let Some(version) = field.shape.jit_layout_version_ptr() {
        let version = emitter.builder.ins().iconst(types::I64, version as i64);
        let actual = emitter.load(types::I64, version, 0);
        emitter.require(actual, field.version as i64);
    }
    let data = emitter.storage(holder, ObjectStorage::DATA_OFFSET);
    // The guarded layout fixes this slot's index and guarantees that
    // the current backing allocation contains it.
    emitter
        .builder
        .ins()
        .iadd_imm(data, i64::from(field.index) * size_of::<JsValue>() as i64)
}

pub(super) fn is_owning(builder: &mut FunctionBuilder<'_>, bits: Value) -> Value {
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
    const SHAPE_OFFSET: usize = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape);

    fn shared_object(&mut self, boxed: Value) -> Value {
        let kind = self
            .builder
            .ins()
            .band_imm(boxed, JsValue::JIT_KIND_MASK as i64);
        self.require(kind, JsValue::JIT_FIRST_POINTER_TAG as i64);
        let object = self
            .builder
            .ins()
            .band_imm(boxed, JsValue::JIT_POINTER_MASK as i64);
        self.require_shared(object);
        object
    }

    fn require_shared(&mut self, object: Value) {
        self.require_unborrowed(object);
        let tag = self.load(types::I8, object, Self::SHAPE_OFFSET);
        self.require(tag, Shape::JIT_SHARED_TAG);
    }

    fn require_unborrowed(&mut self, object: Value) {
        let borrow = self.load(types::I64, object, JsObject::JIT_BORROW_OFFSET);
        self.require(borrow, GcRefCell::<ErasedObject>::UNBORROWED as i64);
    }

    fn shape_identity(&mut self, object: Value) -> Value {
        self.load(
            types::I64,
            object,
            Self::SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET,
        )
    }

    fn cached_shape(&mut self, cache: &NativeOwnCache) -> (Value, Value) {
        let cached = self
            .builder
            .ins()
            .iconst(types::I64, cache.slot_ptr() as i64);
        let expected = self.load(types::I64, cached, offset_of!(NativeOwnSlot, shape));
        (cached, expected)
    }

    fn require_shape(&mut self, actual: Value, expected: Value) {
        let matched = self.builder.ins().icmp(IntCC::Equal, actual, expected);
        self.guard(matched);
    }

    fn ordinary_reads(&mut self, vtable: Value) {
        let ordinary = self.load(
            types::I8,
            vtable,
            offset_of!(InternalObjectMethods, property_reads),
        );
        let named = self
            .builder
            .ins()
            .band_imm(ordinary, i64::from(READS_NAMED));
        self.require(named, i64::from(READS_NAMED));
    }

    fn storage(&mut self, object: Value, field: usize) -> Value {
        let storage = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
        self.load(types::I64, object, storage + field)
    }

    fn initialized_index(&mut self, cached: Value, length: Value) -> Value {
        let index = self.load(types::I32, cached, offset_of!(NativeOwnSlot, index));
        let index = self.builder.ins().uextend(types::I64, index);
        let initialized = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, index, length);
        self.guard(initialized);
        index
    }

    fn data_slot(&mut self, data: Value, index: Value) -> Value {
        let offset = self
            .builder
            .ins()
            .imul_imm(index, size_of::<JsValue>() as i64);
        self.builder.ins().iadd(data, offset)
    }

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

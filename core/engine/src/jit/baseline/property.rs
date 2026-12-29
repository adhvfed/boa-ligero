//! Direct named data accesses guarded by the inline cache.

use std::mem::offset_of;

use boa_gc::Gc;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Value, condcodes::IntCC, types,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_module::Module;

use crate::{
    JsObject, JsValue,
    object::{
        IndexedProperties, ObjectStorage, PropertyMap,
        internal_methods::{
            VTABLE_MASK_BORROW_OR_NON_ORDINARY_OWN_WRITE, VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
            VTABLE_TAG_ORDINARY,
        },
        shape::{Shape, SharedShape},
    },
    vm::{
        CodeBlock, NATIVE_INHERITED_CACHE_WAYS, NativeInheritedCache, NativeInheritedCachedSlot,
        NativeInheritedSlot, NativeNamedSlot, NativeOwnCache, NativeOwnSlot,
        opcode::{IndexOperand, Instruction, RegisterOperand},
    },
};

pub(super) fn copy_signature(builder: &mut FunctionBuilder<'_>, module: &impl Module) -> SigRef {
    let mut signature = module.make_signature();
    signature.params.extend([AbiParam::new(types::I64); 3]);
    builder.import_signature(signature)
}

extern "C" fn copy_slot(_unused_owner: *mut u8, destination: *mut JsValue, source: *const JsValue) {
    // SAFETY: the emitter supplies a counted destination register and an initialized source
    // slot in an unborrowed object. Clone first because both pointers may alias.
    unsafe {
        let value = (&*source).clone();
        (&mut *destination).overwrite(value);
    }
}

#[allow(clippy::cast_ptr_alignment)]
extern "C" fn write_object_slot_ptr(
    owner_gc_box: *mut u8,
    destination: *mut JsValue,
    source: *const JsValue,
) {
    // SAFETY: the emitter supplies a live `owner_gc_box`, an initialized slot inside its
    // heap-owned `ObjectStorage`, and an initialized source value in the register window.
    unsafe {
        let src = &*source;
        let is_obj = src.is_object();
        if src.is_non_gc_owned() {
            let cap = owner_gc_box
                .add(JsObject::JIT_STORAGE_CAPACITY_OFFSET)
                .cast::<u32>();
            *cap |= ObjectStorage::JIT_HAS_NON_GC_OWNED_TAG;
            boa_gc::clear_trivial_drop_raw(std::ptr::NonNull::new_unchecked(owner_gc_box));
        }
        let new_slot = src.clone_uncounted_object_slot();
        let slot_md = destination.cast::<std::mem::ManuallyDrop<JsValue>>();
        let mut old = slot_md.read();
        slot_md.write(new_slot);
        JsValue::drop_uncounted_object_slot(&mut old);
        if is_obj {
            boa_gc::write_barrier_raw(std::ptr::NonNull::new_unchecked(owner_gc_box));
        }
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
    ) -> Gc<NativeOwnCache> {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let receiver = emitter.register(registers, self.object);
        let boxed = emitter.load(types::I64, receiver, 0);
        let mask = if self.write {
            VTABLE_MASK_BORROW_OR_NON_ORDINARY_OWN_WRITE
        } else {
            VTABLE_MASK_BORROW_OR_NOT_READS_NAMED
        };
        let (object, _) = emitter.object_with_tag_mask(boxed, false, true, mask);
        let cache = code.ic[usize::from(self.cache)].native_own_slot();
        let actual = emitter.clean_shape_identity(object);
        let cached = emitter.guard_cached_shape(&cache, actual);

        if self.write {
            let writable = emitter.load(types::I8, cached, offset_of!(NativeOwnSlot, writable));
            emitter.require(writable, 1);
            let register = emitter.register(registers, self.value);
            let incoming = emitter.load(types::I64, register, 0);
            let min_bits = emitter.load(types::I64, cached, offset_of!(NativeOwnSlot, min_bits));
            let span_bits = emitter.load(types::I64, cached, offset_of!(NativeOwnSlot, span_bits));
            let delta = emitter.builder.ins().isub(incoming, min_bits);
            let out_of_range =
                emitter
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, delta, span_bits);
            emitter.require(out_of_range, 0);
            emitter.require_slot_shape(cached, incoming);
        }

        let index = emitter.cached_index(cached);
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

        // Boxed-baseline property writes bypass `JsObject::try_borrow_mut`,
        // so bump the thread-local object mutation epoch before mutating the
        // slot. Optimizing-tier re-entry observes this and refreshes any
        // epoch-guarded constant-folded reads (e.g. namespace/enum properties).
        if self.write {
            let epoch_ptr = emitter.builder.ins().iconst(
                types::I64,
                JsObject::object_mutation_epoch_ptr() as usize as i64,
            );
            let epoch = emitter.load(types::I64, epoch_ptr, 0);
            let next_epoch = emitter.builder.ins().iadd_imm(epoch, 1);
            emitter
                .builder
                .ins()
                .store(MemFlags::trusted(), next_epoch, epoch_ptr, 0);
        }

        // The guards and copy execute without JS reentry or collection.
        // Primitive bits can be copied directly. For reference values, Rust
        // clones the source and releases the old destination.
        let incoming = emitter.load(types::I64, source, 0);
        let previous = emitter.load(types::I64, destination, 0);
        // Joining the bits can send non-owning values to Rust. All tag bits
        // from either value are still present, so it cannot miss a pointer.
        let combined = emitter.builder.ins().bor(incoming, previous);
        let may_own = may_contain_pointer(emitter.builder, combined);
        let owned = emitter.builder.create_block();
        let primitive = emitter.builder.create_block();
        emitter
            .builder
            .ins()
            .brif(may_own, owned, &[], primitive, &[]);
        emitter.builder.switch_to_block(owned);
        let copy_fn = if self.write {
            write_object_slot_ptr as *const () as i64
        } else {
            copy_slot as *const () as i64
        };
        let copy_address = emitter.builder.ins().iconst(types::I64, copy_fn);
        emitter
            .builder
            .ins()
            .call_indirect(copy, copy_address, &[object, destination, source]);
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
    pub(super) data: Value,
    /// The internal methods of the object. Ordinary methods also allow a cached write.
    pub(super) vtable: Value,
}

impl ReadReceiver {
    pub(super) fn emit(builder: &mut FunctionBuilder<'_>, miss: Block, boxed: Value) -> Self {
        Self::emit_checked(builder, miss, boxed, false, true)
    }

    pub(super) fn emit_checked(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Self {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let (object, tag_borrow) = emitter.object_with_tag_mask(
            boxed,
            known_object,
            check_tag,
            VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
        );
        Self {
            shape: emitter.shape_identity(object),
            vtable: tag_borrow,
            data: emitter.storage(object, ObjectStorage::DATA_OFFSET),
        }
    }

    /// Verify receiver and dispatch unique-shape objects directly to `unique_miss(object, shape)`
    /// without re-checking object boxing, borrow state, or shape tag.
    pub(super) fn emit_checked_or_unique(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        unique_miss: Block,
        boxed: Value,
        known_object: bool,
        ordinary_writes: bool,
    ) -> Self {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let (object, tag_borrow) = if ordinary_writes {
            emitter.object_ordinary_writes(boxed, known_object, false)
        } else {
            emitter.object_with_tag_mask(
                boxed,
                known_object,
                false,
                VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
            )
        };
        let shape = emitter.shape_identity(object);
        let tag = emitter.builder.ins().band_imm(shape, Shape::JIT_TAG_MASK);
        let is_shared = emitter
            .builder
            .ins()
            .icmp_imm(IntCC::Equal, tag, Shape::JIT_SHARED_TAG);
        let shared = emitter.builder.create_block();
        emitter.builder.ins().brif(
            is_shared,
            shared,
            &[],
            unique_miss,
            &[object.into(), shape.into()],
        );
        emitter.builder.seal_block(shared);
        emitter.builder.switch_to_block(shared);
        Self {
            shape,
            vtable: tag_borrow,
            data: emitter.storage(object, ObjectStorage::DATA_OFFSET),
        }
    }

    /// Verify receiver uses ordinary internal methods (supporting both reads and
    /// cached own-slot writes), avoiding a second vtable check on subsequent stores.
    pub(super) fn emit_ordinary_writes(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Self {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let (object, tag_borrow) = emitter.object_ordinary_writes(boxed, known_object, check_tag);
        Self {
            shape: emitter.shape_identity(object),
            vtable: tag_borrow,
            data: emitter.storage(object, ObjectStorage::DATA_OFFSET),
        }
    }

    /// Verify receiver and load only its shared shape and vtable tag, returning
    /// `(object, shape, vtable)`.
    pub(super) fn emit_shape_only_with_object(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value, Value) {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let (object, tag_borrow) = emitter.object_with_tag_mask(
            boxed,
            known_object,
            check_tag,
            VTABLE_MASK_BORROW_OR_NOT_READS_NAMED,
        );
        let shape = emitter.shape_identity(object);
        (object, shape, tag_borrow)
    }

    /// Verify receiver and load only its shared shape and vtable tag, skipping storage
    /// header loads when an inherited fast path does not need own-slot storage.
    pub(super) fn emit_shape_only(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        let (_, shape, tag_borrow) =
            Self::emit_shape_only_with_object(builder, miss, boxed, known_object, check_tag);
        (shape, tag_borrow)
    }

    /// Verify receiver is an unborrowed object and load its shape and storage data,
    /// omitting the vtable load and comparison when the caller immediately guards
    /// `shape` against ordinary-vtable-only `SharedShape`s.
    pub(super) fn emit_no_vtable(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Self {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let object = emitter.object_checked(boxed, known_object, check_tag);
        let shape = emitter.shape_identity(object);
        let data = emitter.storage(object, ObjectStorage::DATA_OFFSET);
        Self::known(shape, data, shape)
    }

    /// Verify receiver uses ordinary internal methods and return `(object, shape)`.
    pub(super) fn emit_shape_only_ordinary_writes_with_object(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let (object, _) = emitter.object_ordinary_writes(boxed, known_object, check_tag);
        let shape = emitter.shape_identity(object);
        (object, shape)
    }

    /// Verify receiver uses ordinary internal methods and load only its shared shape.
    pub(super) fn emit_shape_only_ordinary_writes(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Value {
        Self::emit_shape_only_ordinary_writes_with_object(
            builder,
            miss,
            boxed,
            known_object,
            check_tag,
        )
        .1
    }

    /// Verify receiver is an unborrowed object and return `(object, shape)`,
    /// omitting the vtable load and comparison when the caller immediately guards
    /// `shape` against ordinary-vtable-only `SharedShape`s.
    pub(super) fn emit_shape_only_no_vtable_with_object(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let object = emitter.object_checked(boxed, known_object, check_tag);
        let shape = emitter.shape_identity(object);
        (object, shape)
    }

    /// Verify receiver is an unborrowed object and load only its shared shape,
    /// omitting the vtable load and comparison when the caller immediately guards
    /// `shape` against ordinary-vtable-only `SharedShape`s.
    pub(super) fn emit_shape_only_no_vtable(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Value {
        Self::emit_shape_only_no_vtable_with_object(builder, miss, boxed, known_object, check_tag).1
    }

    /// A receiver that an earlier guard verified to have `shape`.
    ///
    /// `vtable` is only read by the code that records facts, so it is any
    /// value here.
    pub(super) const fn known(shape: Value, data: Value, vtable: Value) -> Self {
        Self {
            shape,
            data,
            vtable,
        }
    }

    /// Whether the object uses the ordinary internal methods, so a cached
    /// write of an own data slot is also allowed.
    pub(super) fn ordinary_writes(self, builder: &mut FunctionBuilder<'_>) -> Value {
        builder
            .ins()
            .icmp_imm(IntCC::Equal, self.vtable, i64::from(VTABLE_TAG_ORDINARY))
    }

    /// The slot at a fixed index. The receiver's shared shape, which the caller
    /// compared, fixes the index and guarantees that storage contains it.
    pub(super) fn indexed_slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        _miss: Block,
        index: u32,
    ) -> Value {
        builder
            .ins()
            .iadd_imm(self.data, i64::from(index) * size_of::<JsValue>() as i64)
    }

    pub(super) fn slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        cache: &NativeOwnCache,
    ) -> Value {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let clean_shape = emitter
            .builder
            .ins()
            .band_imm(self.shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let cached = emitter.guard_cached_shape(cache, clean_shape);
        let index = emitter.cached_index(cached);
        emitter.data_slot(self.data, index)
    }

    /// Emit a compact multi-way runtime-mutable inherited property lookup.
    ///
    /// Probes each way's `receiver_shape` first, then jumps to a single shared
    /// validation block so IR size stays small even with 4 ways.
    pub(super) fn inherited_cache_slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        cache: &NativeInheritedCache,
    ) -> Value {
        let clean_shape = builder
            .ins()
            .band_imm(self.shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let base = builder.ins().iconst(types::I64, cache.slot_ptr(0) as i64);
        let validate = builder.create_block();
        builder.append_block_param(validate, types::I64);
        for way in 0..NATIVE_INHERITED_CACHE_WAYS {
            let offset = (way * size_of::<NativeInheritedCachedSlot>()) as i64;
            let slot_ptr = if offset == 0 {
                base
            } else {
                builder.ins().iadd_imm(base, offset)
            };
            let expected = builder.ins().load(
                types::I64,
                MemFlags::trusted(),
                slot_ptr,
                offset_of!(NativeInheritedCachedSlot, receiver_shape) as i32,
            );
            let matches = builder.ins().icmp(IntCC::Equal, clean_shape, expected);
            let next = if way + 1 == NATIVE_INHERITED_CACHE_WAYS {
                miss
            } else {
                builder.create_block()
            };
            builder
                .ins()
                .brif(matches, validate, &[slot_ptr.into()], next, &[]);
            if way + 1 < NATIVE_INHERITED_CACHE_WAYS {
                builder.switch_to_block(next);
            }
        }

        builder.switch_to_block(validate);
        let slot_ptr = builder.block_params(validate)[0];
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let chain_valid_ptr = emitter.load(
            types::I64,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, chain_valid_ptr),
        );
        let has_chain = emitter
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, chain_valid_ptr, 0);
        let check_chain = emitter.builder.create_block();
        let check_holder = emitter.builder.create_block();
        emitter
            .builder
            .ins()
            .brif(has_chain, check_chain, &[], check_holder, &[]);

        emitter.builder.switch_to_block(check_chain);
        let valid = emitter.load(types::I8, chain_valid_ptr, 0);
        emitter.guard(valid);
        emitter.builder.ins().jump(check_holder, &[]);

        emitter.builder.switch_to_block(check_holder);
        let holder = emitter.load(
            types::I64,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, holder_object),
        );
        // `expected_shape` is a live `SharedShape` or `UniqueShape` `GcBox`
        // pointer retained by `cache`. Both variants store their pointer at
        // `Shape::JIT_SHARED_POINTER_OFFSET` and live allocations are disjoint,
        // so matching the pointer proves the shape tag as well.
        let expected_shape = emitter.load(
            types::I64,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, holder_shape),
        );
        let actual_shape = emitter.clean_shape_identity(holder);
        let shape_ok = emitter
            .builder
            .ins()
            .icmp(IntCC::Equal, actual_shape, expected_shape);
        emitter.guard(shape_ok);

        let version_ptr = emitter.load(
            types::I64,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, holder_version_ptr),
        );
        let has_version = emitter
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, version_ptr, 0);
        let check_version = emitter.builder.create_block();
        let load_slot = emitter.builder.create_block();
        emitter
            .builder
            .ins()
            .brif(has_version, check_version, &[], load_slot, &[]);

        emitter.builder.switch_to_block(check_version);
        let expected_version = emitter.load(
            types::I64,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, holder_version),
        );
        let actual_version = emitter.load(types::I64, version_ptr, 0);
        let version_ok = emitter
            .builder
            .ins()
            .icmp(IntCC::Equal, actual_version, expected_version);
        emitter.guard(version_ok);
        emitter.builder.ins().jump(load_slot, &[]);

        emitter.builder.switch_to_block(load_slot);
        let data = emitter.storage(holder, ObjectStorage::DATA_OFFSET);
        let raw_index = emitter.load(
            types::I32,
            slot_ptr,
            offset_of!(NativeInheritedCachedSlot, index),
        );
        let index = emitter.builder.ins().uextend(types::I64, raw_index);
        emitter.data_slot(data, index)
    }
}

/// Object facts shared by own-slot writes at a polymorphic site.
#[derive(Clone, Copy)]
pub(super) struct WriteReceiver {
    pub(super) shape: Value,
    pub(super) data: Value,
}

impl WriteReceiver {
    pub(super) fn emit(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Self {
        let receiver =
            ReadReceiver::emit_ordinary_writes(builder, miss, boxed, known_object, check_tag);
        Self::known(receiver.shape, receiver.data)
    }

    /// Verify receiver is an unborrowed object for writes when the caller
    /// immediately guards `shape` against ordinary-vtable-only `SharedShape`s.
    pub(super) fn emit_no_vtable(
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> Self {
        let receiver = ReadReceiver::emit_no_vtable(builder, miss, boxed, known_object, check_tag);
        Self::known(receiver.shape, receiver.data)
    }

    /// A receiver that an earlier guard verified for writes.
    pub(super) const fn known(shape: Value, data: Value) -> Self {
        Self { shape, data }
    }

    pub(super) fn indexed_slot(self, builder: &mut FunctionBuilder<'_>, index: u32) -> Value {
        builder
            .ins()
            .iadd_imm(self.data, i64::from(index) * size_of::<JsValue>() as i64)
    }

    pub(super) fn slot(
        self,
        builder: &mut FunctionBuilder<'_>,
        miss: Block,
        cache: &NativeOwnCache,
        incoming: Value,
    ) -> Value {
        let mut emitter = Emitter {
            builder,
            miss,
            cold: false,
        };
        let clean_shape = emitter
            .builder
            .ins()
            .band_imm(self.shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let cached = emitter.guard_cached_shape(cache, clean_shape);
        let writable = emitter.load(types::I8, cached, offset_of!(NativeOwnSlot, writable));
        emitter.require(writable, 1);
        let min_bits = emitter.load(types::I64, cached, offset_of!(NativeOwnSlot, min_bits));
        let span_bits = emitter.load(types::I64, cached, offset_of!(NativeOwnSlot, span_bits));
        let delta = emitter.builder.ins().isub(incoming, min_bits);
        let out_of_range = emitter
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, delta, span_bits);
        emitter.require(out_of_range, 0);
        emitter.require_slot_shape(cached, incoming);
        let index = emitter.cached_index(cached);
        emitter.data_slot(self.data, index)
    }
}

/// The storage data address of an object that an earlier guard verified.
///
/// Only code that changes the object's layout moves its storage. The caller
/// verifies the object again after such code.
pub(super) fn verified_storage_data(builder: &mut FunctionBuilder<'_>, boxed: Value) -> Value {
    let object = builder
        .ins()
        .band_imm(boxed, JsValue::JIT_POINTER_MASK as i64);
    let storage = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
    builder.ins().load(
        types::I64,
        MemFlags::trusted(),
        object,
        (storage + ObjectStorage::DATA_OFFSET) as i32,
    )
}

/// Emit a 1-way runtime-mutable own-property lookup for a `UniqueShape` object
/// whose pointer (`object`) and unique shape (`actual_shape`) were already verified
/// unborrowed and readable by `ReadReceiver::emit_checked_or_unique`.
#[allow(clippy::too_many_arguments)]
pub(super) fn unique_own_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: Value,
    actual_shape: Value,
    slot_ptr: usize,
    shape_offset: usize,
    version_ptr_offset: usize,
    version_offset: usize,
    index_offset: usize,
) -> Value {
    const _: () = assert!(
        Shape::JIT_TAG_MASK == 1 && Shape::JIT_SHARED_TAG == 0 && Shape::JIT_UNIQUE_TAG == 1
    );
    let mut emitter = Emitter {
        builder,
        miss,
        cold: false,
    };
    let cached = emitter.builder.ins().iconst(types::I64, slot_ptr as i64);
    let expected_shape = emitter.load(types::I64, cached, shape_offset);
    let clean_shape = emitter
        .builder
        .ins()
        .band_imm(actual_shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
    emitter.require_shape(clean_shape, expected_shape);
    let version_ptr = emitter.load(types::I64, cached, version_ptr_offset);
    let expected_version = emitter.load(types::I64, cached, version_offset);
    let actual_version = emitter.load(types::I64, version_ptr, 0);
    let version_ok = emitter
        .builder
        .ins()
        .icmp(IntCC::Equal, actual_version, expected_version);
    emitter.guard(version_ok);
    let length = emitter.storage_len(object);
    let raw_index = emitter.load(types::I32, cached, index_offset);
    let initialized = emitter
        .builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, raw_index, length);
    emitter.guard(initialized);
    let index = emitter.builder.ins().uextend(types::I64, raw_index);
    let data = emitter.storage(object, ObjectStorage::DATA_OFFSET);
    emitter.data_slot(data, index)
}

/// Load the current storage only after checking the prototype chain and layout.
pub(super) fn inherited_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    entry: &NativeInheritedSlot,
) -> Value {
    inherited_slot_cached(builder, miss, entry, None)
}

/// A variable that holds a holder's verified storage address, or zero.
pub(super) struct StorageCache<'a> {
    pub(super) variable: Variable,
    /// Receives each address the generated code verifies. Such an address is
    /// never zero, so a later branch on the variable can be resolved.
    pub(super) nonzero: &'a mut Vec<Value>,
    /// Optional address of the artifact's shared cache entry. Only a freshly
    /// verified holder can publish its storage for subsequent calls.
    pub(super) publish_to: Option<usize>,
}

/// [`inherited_slot`] that can reuse the holder's verified storage address,
/// as [`fixed_named_slot_cached`] describes.
pub(super) fn inherited_slot_cached(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    entry: &NativeInheritedSlot,
    known: Option<StorageCache<'_>>,
) -> Value {
    let chain_valid_ptr = entry
        .chain_cell
        .as_ref()
        .map(|cell| cell.valid_ptr() as usize);
    fixed_named_slot_cached_with_chain(
        builder,
        miss,
        entry.prototype,
        &entry.field,
        chain_valid_ptr,
        known,
        false,
    )
}

/// [`inherited_slot`] emitted inside an already-cold verification path so all
/// intermediate guard blocks are also marked cold.
pub(super) fn inherited_slot_cold(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    entry: &NativeInheritedSlot,
) -> Value {
    let chain_valid_ptr = entry
        .chain_cell
        .as_ref()
        .map(|cell| cell.valid_ptr() as usize);
    fixed_named_slot_cached_with_chain(
        builder,
        miss,
        entry.prototype,
        &entry.field,
        chain_valid_ptr,
        None,
        true,
    )
}

/// The address of a slot of a fixed holder object, such as the global object
/// or a prototype.
pub(super) fn fixed_named_slot(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
) -> Value {
    fixed_named_slot_cached_with_chain(builder, miss, object, field, None, None, false)
}

/// [`fixed_named_slot`] emitted inside an already-cold verification path so all
/// intermediate guard blocks are also marked cold.
pub(super) fn fixed_named_slot_cold(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
) -> Value {
    fixed_named_slot_cached_with_chain(builder, miss, object, field, None, None, true)
}

/// [`fixed_named_slot`] that can skip the holder checks.
///
/// `known` holds the holder's storage address once this layout was verified,
/// and zero otherwise. Code that can change the holder sets it to zero, so a
/// nonzero value skips the checks.
pub(super) fn fixed_named_slot_cached(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
    known: Option<StorageCache<'_>>,
) -> Value {
    fixed_named_slot_cached_with_chain(builder, miss, object, field, None, known, false)
}

fn fixed_named_slot_cached_with_chain(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
    chain_valid_ptr: Option<usize>,
    known: Option<StorageCache<'_>>,
    cold: bool,
) -> Value {
    let data = if let Some(StorageCache {
        variable,
        nonzero,
        publish_to,
    }) = known
    {
        let cached = builder.use_var(variable);
        let verify = builder.create_block();
        builder.set_cold_block(verify);
        let ready = builder.create_block();
        builder.append_block_param(ready, types::I64);
        builder
            .ins()
            .brif(cached, ready, &[cached.into()], verify, &[]);
        builder.switch_to_block(verify);
        let data = verified_holder_storage(builder, miss, object, field, chain_valid_ptr, true);
        nonzero.push(data);
        builder.def_var(variable, data);
        if let Some(address) = publish_to {
            let slot = builder.ins().iconst(types::I64, address as i64);
            builder.ins().store(MemFlags::trusted(), data, slot, 0);
        }
        builder.ins().jump(ready, &[data.into()]);
        builder.switch_to_block(ready);
        let data = builder.block_params(ready)[0];
        nonzero.push(data);
        builder.def_var(variable, data);
        data
    } else {
        verified_holder_storage(builder, miss, object, field, chain_valid_ptr, cold)
    };
    // The guarded layout fixes this slot's index and guarantees that
    // the current backing allocation contains it.
    builder
        .ins()
        .iadd_imm(data, i64::from(field.index) * size_of::<JsValue>() as i64)
}

fn verified_holder_storage(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    object: usize,
    field: &NativeNamedSlot,
    chain_valid_ptr: Option<usize>,
    cold: bool,
) -> Value {
    let mut emitter = Emitter {
        builder,
        miss,
        cold,
    };
    if let Some(valid_ptr) = chain_valid_ptr {
        let valid_ptr = emitter.builder.ins().iconst(types::I64, valid_ptr as i64);
        let valid = emitter.load(types::I8, valid_ptr, 0);
        emitter.guard(valid);
    }
    let holder = emitter.builder.ins().iconst(types::I64, object as i64);
    // `field.shape` is kept alive by the artifact's dependencies. Because
    // `SharedShape` and `UniqueShape` place their `Gc` pointer at
    // `Shape::JIT_SHARED_POINTER_OFFSET` and live allocations of the two types
    // are disjoint, matching the pointer proves the tag as well.
    let (_tag, identity) = field.shape.jit_identity();
    let shape = emitter.clean_shape_identity(holder);
    emitter.require(shape, identity as i64);
    if let Some(version) = field.shape.jit_layout_version_ptr() {
        let version = emitter.builder.ins().iconst(types::I64, version as i64);
        let actual = emitter.load(types::I64, version, 0);
        emitter.require(actual, field.version as i64);
    }
    emitter.storage(holder, ObjectStorage::DATA_OFFSET)
}

/// A bitwise OR of several values can set the sign bit even when one is
/// a pointer. Mask off both the sign and the payload before testing it.
pub(super) fn may_contain_pointer(builder: &mut FunctionBuilder<'_>, bits: Value) -> Value {
    let kind = builder.ins().band_imm(bits, JsValue::JIT_KIND_MASK as i64);
    builder.ins().icmp_imm(
        IntCC::UnsignedGreaterThanOrEqual,
        kind,
        JsValue::JIT_FIRST_POINTER_TAG as i64,
    )
}

/// Resolve the header of readable dense indexed storage. Shared integer arrays
/// have one extra indirection. Never use this result for stores, including
/// a loop view that an inlined callee or an alias can write through.
pub(super) fn readable_dense_storage(
    builder: &mut FunctionBuilder<'_>,
    raw: Value,
    max_tag: i64,
    miss: Block,
) -> (Value, Value) {
    debug_assert!(
        (IndexedProperties::JIT_DENSE_I32_TAG..=IndexedProperties::JIT_DENSE_READONLY_ELEMENT_TAG)
            .contains(&max_tag)
    );
    let tag = builder.ins().band_imm(raw, IndexedProperties::JIT_TAG_MASK);
    let hdr = builder.ins().band_imm(raw, IndexedProperties::JIT_PTR_MASK);
    let ordinary = builder
        .ins()
        .icmp_imm(IntCC::UnsignedLessThanOrEqual, tag, max_tag);
    let other = builder.create_block();
    builder.set_cold_block(other);
    let shared = builder.create_block();
    builder.set_cold_block(shared);
    let ready = builder.create_block();
    builder.append_block_param(ready, types::I64);
    builder.append_block_param(ready, types::I64);
    builder
        .ins()
        .brif(ordinary, ready, &[tag.into(), hdr.into()], other, &[]);
    builder.seal_block(other);
    builder.switch_to_block(other);
    let supported =
        builder
            .ins()
            .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_SHARED_I32_TAG);
    builder.ins().brif(supported, shared, &[], miss, &[]);
    builder.seal_block(shared);
    builder.switch_to_block(shared);
    let dense = builder.ins().load(
        types::I64,
        MemFlags::trusted(),
        hdr,
        IndexedProperties::JIT_SHARED_I32_VALUES_OFFSET as i32,
    );
    let i32_tag = builder
        .ins()
        .iconst(types::I64, IndexedProperties::JIT_DENSE_I32_TAG);
    builder.ins().jump(ready, &[i32_tag.into(), dense.into()]);
    builder.seal_block(ready);
    builder.switch_to_block(ready);
    let params = builder.block_params(ready);
    (params[0], params[1])
}

/// Unbox a receiver pointer without checking its borrow state or vtable tag.
/// The caller must check the packed `(vtable_tag, borrow)` word before accessing
/// any object data.
pub(super) fn unbox_object(
    builder: &mut FunctionBuilder<'_>,
    miss: Block,
    boxed: Value,
    known_object: bool,
    cold: bool,
) -> Value {
    Emitter {
        builder,
        miss,
        cold,
    }
    .unbox_object(boxed, known_object)
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    miss: Block,
    cold: bool,
}

impl Emitter<'_, '_> {
    const SHAPE_OFFSET: usize = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape);

    fn unbox_object(&mut self, boxed: Value, known_object: bool) -> Value {
        if known_object {
            self.builder
                .ins()
                .iadd_imm(boxed, -(JsValue::JIT_FIRST_POINTER_TAG as i64))
        } else {
            // A boxed object occupies the contiguous range from its tag
            // through tag | POINTER_MASK. Wrapping subtraction gives the
            // address on success and an out-of-range word for every other
            // value, including those below the tag that wrap around.
            let address = self
                .builder
                .ins()
                .iadd_imm(boxed, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
            let valid = self.builder.ins().icmp_imm(
                IntCC::UnsignedLessThanOrEqual,
                address,
                JsValue::JIT_POINTER_MASK as i64,
            );
            self.guard(valid);
            address
        }
    }

    fn require_shared_tag(&mut self, object: Value) {
        let shape = self.shape_identity(object);
        let tag = self.builder.ins().band_imm(shape, Shape::JIT_TAG_MASK);
        self.require(tag, Shape::JIT_SHARED_TAG);
    }

    /// Unbox an object without checking `vtable_tag` or `borrow`.
    ///
    /// Only valid inside optimizing JIT code guarded by `!boa_gc::jit::has_active_borrows()`
    /// where the caller immediately verifies a `SharedShape` that implies an ordinary vtable.
    fn object_checked(&mut self, boxed: Value, known_object: bool, check_tag: bool) -> Value {
        let object = self.unbox_object(boxed, known_object);
        if check_tag {
            self.require_shared_tag(object);
        }
        object
    }

    fn require_tag_mask(&mut self, object: Value, mask: i64) -> Value {
        let tag_borrow = self.load(types::I64, object, JsObject::JIT_TAG_BORROW_OFFSET);
        let forbidden = self.builder.ins().band_imm(tag_borrow, mask);
        self.require(forbidden, 0);
        tag_borrow
    }

    fn object_with_tag_mask(
        &mut self,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
        mask: i64,
    ) -> (Value, Value) {
        let object = self.unbox_object(boxed, known_object);
        let tag_borrow = self.require_tag_mask(object, mask);
        if check_tag {
            self.require_shared_tag(object);
        }
        (object, tag_borrow)
    }

    fn object_ordinary_writes(
        &mut self,
        boxed: Value,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        let object = self.unbox_object(boxed, known_object);
        let tag_borrow = self.load(types::I64, object, JsObject::JIT_TAG_BORROW_OFFSET);
        self.require(tag_borrow, i64::from(VTABLE_TAG_ORDINARY));
        if check_tag {
            self.require_shared_tag(object);
        }
        (object, tag_borrow)
    }

    fn shape_identity(&mut self, object: Value) -> Value {
        self.load(
            types::I64,
            object,
            Self::SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET,
        )
    }

    fn clean_shape_identity(&mut self, object: Value) -> Value {
        let raw = self.shape_identity(object);
        self.builder
            .ins()
            .band_imm(raw, !(Shape::JIT_INLINE_STORAGE_BIT as i64))
    }

    /// For both reads and writes, compare `actual` (with only
    /// `Shape::JIT_INLINE_STORAGE_BIT` masked off) against the cached
    /// `SharedShape` `GcBox` pointer first, then—in a fresh block where
    /// `actual` is proven to be a live `SharedShape` pointer—require its
    /// immutable monotone `layout_id` to match the cached ID.
    ///
    /// `self.load` uses `MemFlags::trusted()` (aligned and notrap, without
    /// `can_move` or `readonly`), so Cranelift cannot speculate the live-shape
    /// load across the pointer check or reuse it across collection.
    fn guard_cached_shape(&mut self, cache: &NativeOwnCache, actual: Value) -> Value {
        let cached = self
            .builder
            .ins()
            .iconst(types::I64, cache.slot_ptr() as i64);
        let cached = if cache.is_megamorphic() {
            // Same direct map as NativeOwnCache::observe. A collision can
            // only miss: both pointer and immutable layout ID are guarded.
            let low = self
                .builder
                .ins()
                .ushr_imm(actual, i64::from(NativeOwnCache::LOW_SHIFT));
            let high = self
                .builder
                .ins()
                .ushr_imm(actual, i64::from(NativeOwnCache::HIGH_SHIFT));
            let hash = self.builder.ins().bxor(low, high);
            let index = self
                .builder
                .ins()
                .band_imm(hash, (NativeOwnCache::SETS - 1) as i64);
            let offset = self
                .builder
                .ins()
                .imul_imm(index, size_of::<NativeOwnSlot>() as i64);
            self.builder.ins().iadd(cached, offset)
        } else {
            cached
        };
        let expected = self.load(types::I64, cached, offset_of!(NativeOwnSlot, shape));
        self.require_shape(actual, expected);
        let live_id = self.load(types::I64, actual, SharedShape::JIT_LAYOUT_ID_OFFSET);
        let expected_id = self.load(types::I64, cached, offset_of!(NativeOwnSlot, layout_id));
        let id_ok = self.builder.ins().icmp(IntCC::Equal, live_id, expected_id);
        self.guard(id_ok);
        cached
    }

    fn require_shape(&mut self, actual: Value, expected: Value) {
        let matched = self.builder.ins().icmp(IntCC::Equal, actual, expected);
        self.guard(matched);
    }

    fn require_slot_shape(&mut self, cached: Value, incoming: Value) {
        let expected_slot_shape = self.load(
            types::I64,
            cached,
            offset_of!(NativeOwnSlot, expected_slot_shape),
        );
        let has_constraint = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, expected_slot_shape, 0);
        let check_blk = self.builder.create_block();
        let ok_blk = self.builder.create_block();
        self.builder
            .ins()
            .brif(has_constraint, check_blk, &[], ok_blk, &[]);
        self.builder.switch_to_block(check_blk);
        let is_null = self.builder.ins().icmp_imm(
            IntCC::Equal,
            incoming,
            JsValue::JIT_NULL_BITS.cast_signed(),
        );
        let check_obj = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_null, ok_blk, &[], check_obj, &[]);
        self.builder.switch_to_block(check_obj);
        let val_obj = self
            .builder
            .ins()
            .band_imm(incoming, JsValue::JIT_POINTER_MASK as i64);
        let val_shape = self.shape_identity(val_obj);
        // When `expected_slot_shape` has `JIT_INLINE_STORAGE_BIT == 0`, it
        // accepts both inline and out-of-line objects carrying that shape.
        let inline_bit = self
            .builder
            .ins()
            .band_imm(expected_slot_shape, Shape::JIT_INLINE_STORAGE_BIT as i64);
        let mask = self
            .builder
            .ins()
            .bor_imm(inline_bit, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let masked_val = self.builder.ins().band(val_shape, mask);
        let shape_ok = self
            .builder
            .ins()
            .icmp(IntCC::Equal, masked_val, expected_slot_shape);
        self.builder
            .ins()
            .brif(shape_ok, ok_blk, &[], self.miss, &[]);
        self.builder.switch_to_block(ok_blk);
    }

    fn storage(&mut self, object: Value, field: usize) -> Value {
        let storage = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
        self.load(types::I64, object, storage + field)
    }

    fn storage_len(&mut self, object: Value) -> Value {
        let storage = JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage);
        self.load(types::I32, object, storage + ObjectStorage::LENGTH_OFFSET)
    }

    fn cached_index(&mut self, cached: Value) -> Value {
        let index = self.load(types::I32, cached, offset_of!(NativeOwnSlot, index));
        self.builder.ins().uextend(types::I64, index)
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

    fn require(&mut self, actual: Value, expected: i64) {
        let matched = self.builder.ins().icmp_imm(IntCC::Equal, actual, expected);
        self.guard(matched);
    }

    fn guard(&mut self, condition: Value) {
        let hit = self.builder.create_block();
        if self.cold {
            self.builder.set_cold_block(hit);
        }
        self.builder.ins().brif(condition, hit, &[], self.miss, &[]);
        self.builder.switch_to_block(hit);
    }
}

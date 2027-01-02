//! Array and typed array access.

use super::*;
use crate::builtins::typed_array::{TypedArray, TypedArrayKind};

/// Valid only along one fallthrough chain of lexical and numeric reads.
/// The binding owns the view. No call, write, or allocation may intervene.
#[derive(Clone, Copy)]
pub(super) struct TypedRead {
    pub(super) pc: u32,
    binding: usize,
    kind: TypedArrayKind,
    receiver: Value,
    base: Value,
    length: Value,
}

impl Emitter<'_, '_> {
    /// Inline Latin1 single-character load for `string[i]` without C calls or allocation.
    /// Jumps to `joined` with the static interned 1-char `JsString` bits on hit, or
    /// falls through to `non_string` for non-strings, non-simple/UTF-16 strings, or OOB.
    fn emit_string_index_load(
        &mut self,
        bits: Value,
        index: Value,
        joined: Block,
        non_string: Block,
    ) {
        let tag = self.tag(bits);
        let is_str =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_STRING_TAG));
        let str_blk = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_str, str_blk, &[], non_string, &[]);
        self.builder.switch_to_block(str_blk);

        let ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let hdr = self.builder.ins().load(WORD, MemFlags::trusted(), ptr, 0);
        let non_simple = self
            .builder
            .ins()
            .band_imm(hdr, JsString::JIT_NON_SIMPLE_LATIN1_MASK as i64);
        self.check(non_simple, non_string);

        let len = self
            .builder
            .ins()
            .ushr_imm(hdr, i64::from(JsString::JIT_TAG_BITS));
        let idx64 = self.builder.ins().sextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, non_string);

        let seq_data = self
            .builder
            .ins()
            .iadd_imm(ptr, JsString::JIT_SEQUENCE_DATA_OFFSET as i64);
        let static_data = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            ptr,
            JsString::JIT_STATIC_DATA_OFFSET as i32,
        );
        let is_static = self
            .builder
            .ins()
            .band_imm(hdr, JsString::JIT_STATIC_FLAG as i64);
        let data = self.builder.ins().select(is_static, static_data, seq_data);
        let addr = self.builder.ins().iadd(data, idx64);
        let byte = self
            .builder
            .ins()
            .load(types::I8, MemFlags::trusted(), addr, 0);
        let byte_w = self.builder.ins().uextend(WORD, byte);

        let (table_base, stride) = JsString::jit_latin1_units_table();
        let unit_offset = self.builder.ins().imul_imm(byte_w, stride as i64);
        let base = self.word(table_base);
        let unit_ptr = self.builder.ins().iadd(base, unit_offset);
        let str_bits = self
            .builder
            .ins()
            .bor_imm(unit_ptr, JsValue::JIT_STRING_TAG as i64);
        self.builder.ins().jump(joined, &[str_bits.into()]);
    }

    /// Only an indexed data read may accept an ordinary non-array.
    /// Length, mutation, and array intrinsics require an actual array.
    fn guard_array_access<const INDEXED_READ: bool>(
        &mut self,
        bits: Value,
        known_object: bool,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        fail: Block,
    ) -> Value {
        if let Some(var) = record_var {
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder.def_var(var, zero);
        }

        match known_array {
            Some(KnownArray::Static | KnownArray::HoistedDense { is_array: None, .. }) => {
                self.verified_object_ptr(bits, true)
            }
            Some(
                KnownArray::Guarded(var)
                | KnownArray::HoistedDense {
                    is_array: Some(var),
                    ..
                },
            ) => {
                let ok = self.builder.use_var(var);
                if INDEXED_READ {
                    // A previous array check may have failed on an array-like
                    // object. Recheck its current indexed read semantics.
                    let ordinary = self.builder.create_block();
                    self.builder.set_cold_block(ordinary);
                    let ready = self.create_block();
                    self.builder.ins().brif(ok, ready, &[], ordinary, &[]);
                    self.builder.switch_to_block(ordinary);
                    self.with_cold(|this| {
                        this.check_indexed_receiver::<true>(bits, known_object, None, fail);
                    });
                    self.builder.ins().jump(ready, &[]);
                    self.builder.switch_to_block(ready);
                } else {
                    self.require_nonzero(ok, fail);
                }
                self.builder
                    .ins()
                    .band_imm(bits, JsValue::JIT_POINTER_MASK as i64)
            }
            None => {
                self.check_indexed_receiver::<INDEXED_READ>(bits, known_object, record_var, fail)
            }
        }
    }

    fn check_indexed_receiver<const INDEXED_READ: bool>(
        &mut self,
        bits: Value,
        known_object: bool,
        record_var: Option<Variable>,
        fail: Block,
    ) -> Value {
        let object = unbox_object(self.builder, fail, bits, known_object, self.cold);
        let tag_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_TAG_BORROW_OFFSET as i32,
        );
        if INDEXED_READ {
            let forbidden = self
                .builder
                .ins()
                .band_imm(tag_borrow, VTABLE_MASK_BORROW_OR_NOT_READS_ALL);
            self.check(forbidden, fail);
            if let Some(var) = record_var {
                let is_array = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag_borrow,
                    i64::from(VTABLE_TAG_ARRAY),
                );
                self.builder.def_var(var, is_array);
            }
        } else {
            let not_array = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                tag_borrow,
                i64::from(VTABLE_TAG_ARRAY),
            );
            self.check(not_array, fail);
            if let Some(var) = record_var {
                let one = self.builder.ins().iconst(types::I8, 1);
                self.builder.def_var(var, one);
            }
        }
        object
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_length(
        &mut self,
        function: &Gc<Function>,
        pc: u32,
        index: usize,
        receiver: Pair,
        known_object: bool,
        known_array: Option<KnownArray>,
        known_inline_array: bool,
        record_var: Option<Variable>,
        speculate_i32: bool,
        miss: Block,
    ) -> Pair {
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;

        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);

        let object = self.guard_array_access::<false>(
            receiver.bits,
            known_object,
            known_array,
            record_var,
            slow,
        );
        // Every genuine Array (`VTABLE_TAG_ARRAY`) keeps non-configurable `"length"` at slot 0
        // (`Array::length_slot`), so `storage.len >= 1` holds unconditionally.
        let bits = if known_inline_array {
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                object,
                JsObject::JIT_PAYLOAD_OFFSET as i32,
            )
        } else {
            let data = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                object,
                STORAGE_OFFSET + ObjectStorage::DATA_OFFSET as i32,
            );
            self.builder.ins().load(WORD, MemFlags::trusted(), data, 0)
        };
        if speculate_i32 {
            let tag = self.tag(bits);
            let not_i32 =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, tag, jit_tag(JsValue::JIT_INT32_TAG));
            self.check(not_i32, fallback);
        }
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(slow);
        if !known_object {
            let tag = self.tag(receiver.bits);
            let is_str =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, tag, jit_tag(JsValue::JIT_STRING_TAG));
            let str_block = self.builder.create_block();
            let not_str = self.builder.create_block();
            self.builder.set_cold_block(not_str);
            self.builder
                .ins()
                .brif(is_str, str_block, &[], not_str, &[]);
            self.builder.switch_to_block(str_block);
            let ptr = self
                .builder
                .ins()
                .band_imm(receiver.bits, JsValue::JIT_POINTER_MASK as i64);
            let header = self.builder.ins().load(WORD, MemFlags::trusted(), ptr, 0);
            let len = self
                .builder
                .ins()
                .ushr_imm(header, i64::from(JsString::JIT_TAG_BITS));
            let too_big =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, len, i64::from(i32::MAX));
            self.check(too_big, not_str);
            let boxed_len = self
                .builder
                .ins()
                .bor_imm(len, JsValue::JIT_INT32_TAG as i64);
            self.builder.ins().jump(joined, &[boxed_len.into()]);
            self.builder.switch_to_block(not_str);
        }
        let bits = self.helper(
            self.signatures.length,
            length as *const () as usize,
            &[receiver.bits],
        );
        if speculate_i32 {
            let tag = self.tag(bits);
            let not_i32 =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, tag, jit_tag(JsValue::JIT_INT32_TAG));
            self.builder
                .ins()
                .brif(not_i32, fallback, &[], joined, &[bits.into()]);
            self.builder.switch_to_block(fallback);
            self.emit_ic_deopt(function, pc, false, miss);
        } else {
            let missing =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
            self.builder
                .ins()
                .brif(missing, fallback, &[], joined, &[bits.into()]);
            self.builder.switch_to_block(fallback);
            let prev_cold = std::mem::replace(&mut self.cold, true);
            let (value, _, _) = self.load(
                function,
                None,
                index,
                receiver,
                if known_object {
                    KnownType::Object
                } else {
                    KnownType::Any
                },
                None,
                None,
                false,
                false,
                false,
                miss,
            );
            self.cold = prev_cold;
            self.builder.ins().jump(joined, &[value.bits.into()]);
        }
        self.builder.switch_to_block(joined);
        let result = Pair::block_params(self.builder, joined);
        if speculate_i32 {
            let raw = self.builder.ins().ireduce(types::I32, result.bits);
            self.value_knowledge.int32.insert(result.bits, raw);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_array_push(
        &mut self,
        receiver: Pair,
        receiver_ty: KnownType,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        facts: Option<ReceiverFacts>,
        argument: Pair,
        arg_ty: KnownType,
        fast_ptrs: Option<(usize, usize, usize, usize)>,
        meta_addr: usize,
        cached_len: Option<Value>,
        miss: Block,
    ) -> Pair {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const STORAGE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, storage)) as i32;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;
        const THIN_VEC_CAP_OFFSET: i32 = size_of::<usize>() as i32;

        let Some((array_shape_addr, chain_valid_ptr, array_proto_ptr, object_proto_ptr)) =
            fast_ptrs
        else {
            if let Some(var) = record_var {
                let zero = self.builder.ins().iconst(types::I8, 0);
                self.builder.def_var(var, zero);
            }
            let meta_ptr = self.word(meta_addr);
            let bits = self.helper(
                self.signatures.array_push,
                array_push as *const () as usize,
                &[receiver.bits, argument.bits, meta_ptr],
            );
            let failed =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
            self.check(failed, miss);
            self.clobber_array_proto_clean();
            return Pair { bits };
        };

        let array_shape_inline = array_shape_addr | Shape::JIT_INLINE_STORAGE_BIT;
        let known_exact_array = receiver_ty.as_object_shape() == Some(array_shape_inline);
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);

        let obj_ptr = if known_exact_array {
            if let Some(var) = record_var {
                let one = self.builder.ins().iconst(types::I8, 1);
                self.builder.def_var(var, one);
            }
            self.verified_object_ptr(receiver.bits, true)
        } else {
            self.guard_array_access::<false>(
                receiver.bits,
                self.is_known_object(receiver_ty, receiver.bits),
                known_array,
                record_var,
                fallback,
            )
        };
        if !known_exact_array {
            let raw_shape = if let Some(facts) = facts {
                let known = self.builder.use_var(facts.shape);
                let load_shape = self.create_block();
                let have_shape = self.create_block();
                self.builder.append_block_param(have_shape, WORD);
                self.builder
                    .ins()
                    .brif(known, have_shape, &[known.into()], load_shape, &[]);
                self.builder.switch_to_block(load_shape);
                let loaded = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    obj_ptr,
                    SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                );
                self.builder.ins().jump(have_shape, &[loaded.into()]);
                self.builder.switch_to_block(have_shape);
                self.builder.block_params(have_shape)[0]
            } else {
                self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    obj_ptr,
                    SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                )
            };
            let wrong_shape =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, raw_shape, array_shape_inline as i64);
            self.check(wrong_shape, fallback);
        }
        if let Some(facts) = facts {
            let shape_const = self.word(array_shape_inline);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
        }
        let storage_cap = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            obj_ptr,
            STORAGE_OFFSET + ObjectStorage::CAPACITY_OFFSET as i32,
        );
        let non_ext_bits = self.builder.ins().band_imm(
            storage_cap,
            i64::from(ObjectStorage::JIT_NON_EXTENSIBLE_TAG),
        );
        let not_extensible = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, non_ext_bits, 0);
        self.check(not_extensible, fallback);

        self.guard_array_proto_clean(
            (chain_valid_ptr, array_proto_ptr, object_proto_ptr),
            fallback,
        );

        let len32 = if let Some(len_bits) = cached_len {
            if let Some(&raw_i32) = self.value_knowledge.int32.get(&len_bits) {
                raw_i32
            } else {
                let len_tag = self.tag(len_bits);
                let len_not_i32 = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    len_tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                self.check(len_not_i32, fallback);
                self.builder.ins().ireduce(types::I32, len_bits)
            }
        } else {
            let len_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                obj_ptr,
                JsObject::JIT_PAYLOAD_OFFSET as i32,
            );
            let len_tag = self.tag(len_bits);
            let len_not_i32 = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                len_tag,
                jit_tag(JsValue::JIT_INT32_TAG),
            );
            self.check(len_not_i32, fallback);
            self.builder.ins().ireduce(types::I32, len_bits)
        };
        let len_invalid = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            len32,
            i64::from(i32::MAX),
        );
        self.check(len_invalid, fallback);
        let len64 = self.builder.ins().uextend(WORD, len32);

        let raw = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let tag = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
        let not_dense = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        self.check(not_dense, fallback);
        let hdr = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_PTR_MASK);
        let vec_len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let len_mismatch = self.builder.ins().icmp(IntCC::NotEqual, vec_len, len64);
        self.check(len_mismatch, fallback);

        let new_len32 = self.builder.ins().iadd_imm(len32, 1);
        let new_len64 = self.builder.ins().iadd_imm(len64, 1);
        let new_len_bits = self.integer_value(new_len32).bits;

        let dense_grow = self.builder.create_block();
        self.builder.set_cold_block(dense_grow);

        let raw_cap = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), hdr, THIN_VEC_CAP_OFFSET);
        let vec_cap = self
            .builder
            .ins()
            .band_imm(raw_cap, crate::object::DenseElementVec::JIT_CAP_MASK as i64);
        let full = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, len64, vec_cap);
        self.check(full, dense_grow);

        let can_be_i32 = matches!(
            arg_ty.kind(),
            KnownType::Int32 | KnownType::Number | KnownType::NonOwning | KnownType::Any
        );
        let dense_el = self.create_block();
        let check_i32 = can_be_i32.then(|| self.create_block());
        if let Some(check_i32) = check_i32 {
            let not_el = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                tag,
                IndexedProperties::JIT_DENSE_ELEMENT_TAG,
            );
            self.builder
                .ins()
                .brif(not_el, check_i32, &[], dense_el, &[]);
        } else {
            let not_el = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                tag,
                IndexedProperties::JIT_DENSE_ELEMENT_TAG,
            );
            self.check(not_el, dense_grow);
            self.builder.ins().jump(dense_el, &[]);
        }

        self.builder.switch_to_block(dense_el);
        if !arg_ty.is_non_owning() && !arg_ty.is_object_or_null() {
            // Non-GC-owned values (`JsString`/`JsSymbol`/`JsBigInt`) fall back to `dense_grow`
            // so `HAS_NON_GC_OWNED_BIT` is set and their refcount is cloned.
            let fast = self.primitive_or_object(argument.bits);
            self.require_nonzero(fast, dense_grow);
        }

        let offset = self.builder.ins().ishl_imm(len64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            argument.bits,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len_bits,
            obj_ptr,
            JsObject::JIT_PAYLOAD_OFFSET as i32,
        );
        if arg_ty.is_non_owning() {
            self.builder.ins().jump(done, &[new_len_bits.into()]);
        } else {
            let pushed = self.builder.create_block();
            let barrier_bits =
                (!self.is_known_object(arg_ty, argument.bits)).then_some(argument.bits);
            self.emit_object_write_barrier(obj_ptr, barrier_bits, pushed);
            self.builder.switch_to_block(pushed);
            self.builder.ins().jump(done, &[new_len_bits.into()]);
        }

        if let Some(check_i32) = check_i32 {
            self.builder.switch_to_block(check_i32);
            let is_i32 = self.builder.ins().icmp_imm(
                IntCC::Equal,
                tag,
                IndexedProperties::JIT_DENSE_I32_TAG,
            );
            let dense_i32 = self.create_block();
            self.builder
                .ins()
                .brif(is_i32, dense_i32, &[], dense_grow, &[]);

            self.builder.switch_to_block(dense_i32);
            if arg_ty != KnownType::Int32 {
                let arg_tag = self.tag(argument.bits);
                let arg_not_i32 = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    arg_tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                self.check(arg_not_i32, dense_grow);
            }
            let val32 = self.builder.ins().ireduce(types::I32, argument.bits);
            let offset = self.builder.ins().ishl_imm(len64, 2);
            let addr = self.builder.ins().iadd(hdr, offset);
            self.builder.ins().store(
                MemFlags::trusted(),
                val32,
                addr,
                IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                new_len64,
                hdr,
                IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                new_len_bits,
                obj_ptr,
                JsObject::JIT_PAYLOAD_OFFSET as i32,
            );
            self.builder.ins().jump(done, &[new_len_bits.into()]);
        }

        self.builder.switch_to_block(dense_grow);
        self.with_cold(|this| {
            let grow_bits = this.helper(
                this.signatures.array_push,
                array_push_dense_grow as *const () as usize,
                &[receiver.bits, argument.bits, new_len_bits],
            );
            let grow_failed = this.builder.ins().icmp_imm(
                IntCC::Equal,
                grow_bits,
                JsValue::null().jit_bits() as i64,
            );
            this.check(grow_failed, miss);
            this.builder.ins().jump(done, &[grow_bits.into()]);
        });

        self.builder.switch_to_block(fallback);
        self.with_cold(|this| {
            let meta_ptr = this.word(meta_addr);
            let bits = this.helper(
                this.signatures.array_push,
                array_push as *const () as usize,
                &[receiver.bits, argument.bits, meta_ptr],
            );
            let failed =
                this.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, bits, JsValue::null().jit_bits() as i64);
            this.check(failed, miss);
            this.clobber_array_proto_clean();
            this.builder.ins().jump(done, &[bits.into()]);
        });

        self.builder.switch_to_block(done);
        let bits = self.builder.block_params(done)[0];
        Pair { bits }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_array_pop(
        &mut self,
        receiver: Pair,
        receiver_ty: KnownType,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        facts: Option<ReceiverFacts>,
        array_shape_addr: usize,
        cached_len: Option<Value>,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        const SHAPE_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;
        const ROOTS_LEN_OFFSET: i32 =
            (offset_of!(Activation, roots) + offset_of!(RootSlots, len)) as i32;
        const ROOTS_SLOTS_OFFSET: i64 =
            (offset_of!(Activation, roots) + offset_of!(RootSlots, slots)) as i64;

        self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
        self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
        let array_shape_inline =
            (array_shape_addr - SharedShape::JIT_VALUE_OFFSET) | Shape::JIT_INLINE_STORAGE_BIT;
        let known_exact_array = receiver_ty.as_object_shape() == Some(array_shape_inline);
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);

        let obj_ptr = if known_exact_array {
            if let Some(var) = record_var {
                let one = self.builder.ins().iconst(types::I8, 1);
                self.builder.def_var(var, one);
            }
            self.verified_object_ptr(receiver.bits, true)
        } else {
            self.guard_array_access::<false>(
                receiver.bits,
                self.is_known_object(receiver_ty, receiver.bits),
                known_array,
                record_var,
                fallback,
            )
        };
        if !known_exact_array {
            let raw_shape = if let Some(facts) = facts {
                let known = self.builder.use_var(facts.shape);
                let load_shape = self.create_block();
                let have_shape = self.create_block();
                self.builder.append_block_param(have_shape, WORD);
                self.builder
                    .ins()
                    .brif(known, have_shape, &[known.into()], load_shape, &[]);
                self.builder.switch_to_block(load_shape);
                let loaded = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    obj_ptr,
                    SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                );
                self.builder.ins().jump(have_shape, &[loaded.into()]);
                self.builder.switch_to_block(have_shape);
                self.builder.block_params(have_shape)[0]
            } else {
                self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    obj_ptr,
                    SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                )
            };
            let wrong_shape =
                self.builder
                    .ins()
                    .icmp_imm(IntCC::NotEqual, raw_shape, array_shape_inline as i64);
            self.check(wrong_shape, fallback);
        }
        if let Some(facts) = facts {
            let shape_const = self.word(array_shape_inline);
            self.nonzero.push(shape_const);
            self.builder.def_var(facts.shape, shape_const);
        }

        let len32 = if let Some(len_bits) = cached_len {
            if let Some(&raw_i32) = self.value_knowledge.int32.get(&len_bits) {
                raw_i32
            } else {
                let len_tag = self.tag(len_bits);
                let len_not_i32 = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    len_tag,
                    jit_tag(JsValue::JIT_INT32_TAG),
                );
                self.check(len_not_i32, fallback);
                self.builder.ins().ireduce(types::I32, len_bits)
            }
        } else {
            let len_bits = self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                obj_ptr,
                JsObject::JIT_PAYLOAD_OFFSET as i32,
            );
            let len_tag = self.tag(len_bits);
            let len_not_i32 = self.builder.ins().icmp_imm(
                IntCC::NotEqual,
                len_tag,
                jit_tag(JsValue::JIT_INT32_TAG),
            );
            self.check(len_not_i32, fallback);
            self.builder.ins().ireduce(types::I32, len_bits)
        };
        let len_negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, len32, 0);
        self.check(len_negative, fallback);
        let len64 = self.builder.ins().uextend(WORD, len32);

        let raw = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let tag = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
        let not_dense = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThan,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        self.check(not_dense, fallback);
        let hdr = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_PTR_MASK);
        let vec_len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let len_mismatch = self.builder.ins().icmp(IntCC::NotEqual, vec_len, len64);
        self.check(len_mismatch, fallback);

        let is_empty = self.builder.ins().icmp_imm(IntCC::Equal, len64, 0);
        let non_empty = self.builder.create_block();
        let undef = self.word(JsValue::undefined().jit_bits() as usize);
        self.builder
            .ins()
            .brif(is_empty, done, &[undef.into()], non_empty, &[]);

        self.builder.switch_to_block(non_empty);
        let new_len32 = self.builder.ins().iadd_imm(len32, -1);
        let new_len64 = self.builder.ins().iadd_imm(len64, -1);
        let new_len_bits = self.integer_value(new_len32).bits;

        let is_el = self.builder.ins().icmp_imm(
            IntCC::Equal,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        let dense_el = self.builder.create_block();
        let check_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_el, dense_el, &[], check_i32, &[]);

        self.builder.switch_to_block(dense_el);
        let offset = self.builder.ins().ishl_imm(new_len64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let elem_bits = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let prim_elem = self.builder.create_block();
        let non_gc_elem = self.builder.create_block();
        if self.no_gc || no_gc_object {
            self.builder.set_cold_block(non_gc_elem);
            let fast = self.primitive_or_object(elem_bits);
            self.builder
                .ins()
                .brif(fast, prim_elem, &[], non_gc_elem, &[]);
        } else {
            let owns = is_owning(self.builder, elem_bits);
            let owning_elem = self.builder.create_block();
            self.builder
                .ins()
                .brif(owns, owning_elem, &[], prim_elem, &[]);

            self.builder.switch_to_block(owning_elem);
            let is_obj = self.primitive_or_object(elem_bits);
            let obj_elem = self.builder.create_block();
            self.builder
                .ins()
                .brif(is_obj, obj_elem, &[], non_gc_elem, &[]);

            // Uncounted `JsObject` edges move directly into `ObjectRoots` with zero refcount traffic.
            self.builder.switch_to_block(obj_elem);
            let obj_len = self.root_count::<true>();
            let obj_full = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_len,
                runtime::MAX_ROOTS as i64,
            );
            self.check(obj_full, fallback);
            let obj_slot = self.object_root_slot(obj_len);
            self.builder
                .ins()
                .store(MemFlags::trusted(), elem_bits, obj_slot, 0);
            let next_obj_len = self.builder.ins().iadd_imm(obj_len, 1);
            self.set_object_count(next_obj_len);
            self.builder.ins().store(
                MemFlags::trusted(),
                new_len64,
                hdr,
                IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
            );
            self.builder.ins().store(
                MemFlags::trusted(),
                new_len_bits,
                obj_ptr,
                JsObject::JIT_PAYLOAD_OFFSET as i32,
            );
            self.builder.ins().jump(done, &[elem_bits.into()]);
        }

        // Non-GC-owned (`JsString`/`JsSymbol`/`JsBigInt`) values transfer their single counted ref
        // into `Activation::roots`.
        self.builder.switch_to_block(non_gc_elem);
        let roots_len =
            self.builder
                .ins()
                .load(WORD, MemFlags::trusted(), self.activation, ROOTS_LEN_OFFSET);
        let roots_full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            roots_len,
            runtime::MAX_ROOTS as i64,
        );
        self.check(roots_full, fallback);
        let root_off = self.builder.ins().ishl_imm(roots_len, 3);
        let roots_base = self
            .builder
            .ins()
            .iadd_imm(self.activation, ROOTS_SLOTS_OFFSET);
        let root_slot = self.builder.ins().iadd(roots_base, root_off);
        self.builder
            .ins()
            .store(MemFlags::trusted(), elem_bits, root_slot, 0);
        let next_roots_len = self.builder.ins().iadd_imm(roots_len, 1);
        self.builder.ins().store(
            MemFlags::trusted(),
            next_roots_len,
            self.activation,
            ROOTS_LEN_OFFSET,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len_bits,
            obj_ptr,
            JsObject::JIT_PAYLOAD_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[elem_bits.into()]);

        self.builder.switch_to_block(prim_elem);
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len_bits,
            obj_ptr,
            JsObject::JIT_PAYLOAD_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[elem_bits.into()]);

        self.builder.switch_to_block(check_i32);
        let is_i32 =
            self.builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG);
        let dense_i32 = self.builder.create_block();
        self.builder
            .ins()
            .brif(is_i32, dense_i32, &[], fallback, &[]);

        self.builder.switch_to_block(dense_i32);
        let offset = self.builder.ins().ishl_imm(new_len64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        let elem32 = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len64,
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        self.builder.ins().store(
            MemFlags::trusted(),
            new_len_bits,
            obj_ptr,
            JsObject::JIT_PAYLOAD_OFFSET as i32,
        );
        let boxed = self.integer_value(elem32);
        self.builder.ins().jump(done, &[boxed.bits.into()]);

        self.builder.switch_to_block(fallback);
        let array_shape = self.word(array_shape_addr);
        let out = self.call_result.values(self.builder, 1);
        let ok = self.helper(
            self.signatures.array_pop,
            array_pop as *const () as usize,
            &[self.activation, receiver.bits, array_shape, out],
        );
        self.require_nonzero(ok, miss);
        let pair = Pair::load(self.builder, out, 0);
        self.builder.ins().jump(done, &[pair.bits.into()]);

        self.builder.switch_to_block(done);
        Pair::block_params(self.builder, done)
    }

    /// Check an indexed read or overwrite without changing the array layout.
    pub(super) fn dense_index<const READ: bool>(
        &mut self,
        object: Value,
        known_object: bool,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        index: Value,
        fallback: Block,
    ) -> (Value, Value, Value, Value) {
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;

        let obj_ptr = self.guard_array_access::<READ>(
            object,
            known_object,
            known_array,
            record_var,
            fallback,
        );
        let raw = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let (tag, hdr) = if READ {
            readable_dense_storage(
                self.builder,
                raw,
                IndexedProperties::JIT_DENSE_READONLY_ELEMENT_TAG,
                fallback,
            )
        } else {
            let tag = self
                .builder
                .ins()
                .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
            let not_dense = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                tag,
                IndexedProperties::JIT_DENSE_ELEMENT_TAG,
            );
            let hdr = self
                .builder
                .ins()
                .band_imm(raw, IndexedProperties::JIT_PTR_MASK);
            self.check(not_dense, fallback);
            (tag, hdr)
        };
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        // A negative i32 sign-extends above every valid ThinVec length,
        // so the unsigned comparison rejects both ends of the range.
        let idx64 = self.builder.ins().sextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, fallback);

        (obj_ptr, tag, hdr, idx64)
    }

    /// Check an indexed read specialized to a single observed dense kind with
    /// one tag comparison before loading the vector length.
    #[allow(clippy::too_many_arguments)]
    fn dense_index_kind(
        &mut self,
        object: Value,
        known_object: bool,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        index: Value,
        kind: crate::vm::IndexedKind,
        fallback: Block,
    ) -> (Value, Value, Value) {
        use crate::vm::IndexedKind;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;
        const {
            assert!(IndexedProperties::JIT_TAG_MASK == 7);
            assert!(IndexedProperties::JIT_DENSE_ELEMENT_TAG == 2);
            assert!(IndexedProperties::JIT_DENSE_READONLY_ELEMENT_TAG == 3);
        }

        let obj_ptr = self.guard_array_access::<true>(
            object,
            known_object,
            known_array,
            record_var,
            fallback,
        );
        let raw = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let wrong_tag = match kind {
            IndexedKind::DenseElement => {
                // Tags 2 (`DenseElement`) and 3 (`DenseReadOnlyElement`) are
                // the only tags with `(raw & 6) == 2`.
                let masked = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK & !1);
                self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    masked,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                )
            }
            IndexedKind::DenseI32 => {
                let tag = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
                self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                )
            }
            IndexedKind::DenseF64 => {
                let tag = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
                self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    IndexedProperties::JIT_DENSE_F64_TAG,
                )
            }
            IndexedKind::SparseData => unreachable!("SparseData is never specialized"),
        };
        self.check(wrong_tag, fallback);
        let hdr = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_PTR_MASK);
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        // A negative i32 sign-extends above every valid ThinVec length,
        // so the unsigned comparison rejects both ends of the range.
        let idx64 = self.builder.ins().sextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, fallback);

        (obj_ptr, hdr, idx64)
    }

    /// Hoists the dense backing `(data_ptr, len)` of a known array at a
    /// dominating loop preheader where the loop cannot mutate indexed storage
    /// or `length`. If the receiver is not an unborrowed dense array of `kind`,
    /// yields `len = 0` so the loop body's `idx64 >= len` guard routes straight
    /// to `fallback` without an extra branch.
    pub(super) fn hoist_dense_array(
        &mut self,
        bits: Value,
        known: KnownArray,
        kind: crate::vm::IndexedKind,
    ) -> KnownArray {
        use crate::vm::IndexedKind;
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;

        let is_array = match known {
            KnownArray::Static => None,
            KnownArray::Guarded(var) => Some(var),
            KnownArray::HoistedDense { .. } => return known,
        };
        let zero = self.word(0);
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, WORD);
        self.builder.append_block_param(ready, WORD);
        let not_dense = self.builder.create_block();
        self.builder.set_cold_block(not_dense);

        if let Some(var) = is_array {
            let ok = self.builder.use_var(var);
            let check_dense = self.create_block();
            self.builder
                .ins()
                .brif(ok, check_dense, &[], not_dense, &[]);
            self.builder.switch_to_block(check_dense);
        }
        let obj_ptr = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let raw = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
        let tag_ok = match kind {
            IndexedKind::DenseElement => {
                let masked = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK & !1);
                self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    masked,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                )
            }
            IndexedKind::DenseI32 => {
                let tag = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_I32_TAG)
            }
            IndexedKind::DenseF64 => {
                let tag = self
                    .builder
                    .ins()
                    .band_imm(raw, IndexedProperties::JIT_TAG_MASK);
                self.builder
                    .ins()
                    .icmp_imm(IntCC::Equal, tag, IndexedProperties::JIT_DENSE_F64_TAG)
            }
            IndexedKind::SparseData => return known,
        };
        let dense_ok = self.create_block();
        self.builder
            .ins()
            .brif(tag_ok, dense_ok, &[], not_dense, &[]);

        self.builder.switch_to_block(dense_ok);
        let hdr = self
            .builder
            .ins()
            .band_imm(raw, IndexedProperties::JIT_PTR_MASK);
        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            hdr,
            IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
        );
        let data_ptr = self
            .builder
            .ins()
            .iadd_imm(hdr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        self.builder
            .ins()
            .jump(ready, &[data_ptr.into(), len.into()]);

        self.builder.switch_to_block(not_dense);
        self.builder.ins().jump(ready, &[zero.into(), zero.into()]);

        self.builder.switch_to_block(ready);
        let params = self.builder.block_params(ready);
        KnownArray::HoistedDense {
            is_array,
            kind,
            data_ptr: params[0],
            len: params[1],
            bce_index_alias: None,
        }
    }

    /// A lexical binding supplies a prediction only. The generated access
    /// checks the *current* receiver, kind, attachment and bounds, even for
    /// const bindings (a buffer can detach between two reads).
    fn predicted_view(frame: &Frame<'_>, class: u32) -> Option<(usize, TypedArrayKind)> {
        let ClassOrigin::Result(origin) = frame.classes.origin(class)? else {
            return None;
        };
        let Step::Global(_, binding, None) = frame.function.plan.operations[origin].step else {
            return None;
        };
        Some((binding, Self::binding_view(frame, binding)?))
    }

    pub(super) fn binding_view(frame: &Frame<'_>, binding: usize) -> Option<TypedArrayKind> {
        let index = frame.function.code().bindings[binding].binding_index();
        let env = frame.function.realm.environment();
        env.jit_slot(index)?;
        let object = env.get(index)?.into_object()?;
        let _borrowed = object.try_borrow().ok()?;
        let view = object.downcast_ref::<TypedArray>()?;
        (!view.jit_data_slot.is_null()).then_some(view.kind())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_indexed(
        &mut self,
        frame: &Frame<'_>,
        class: u32,
        pc: u32,
        object: Pair,
        known_object: bool,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        index: Value,
        idx_alias: u32,
        transient: bool,
        no_gc_object: bool,
        observed_kind: Option<crate::vm::IndexedKind>,
        miss: Block,
    ) -> Pair {
        use crate::vm::IndexedKind;
        let previous_read = frame.typed_read.take();
        let function = frame.function;

        let speculate_ic = self.allow_speculate_ic
            && !self
                .ic_fallback_sites
                .contains(&(function.code().debug_id, pc));
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);

        if let Some(KnownArray::HoistedDense {
            kind,
            data_ptr,
            len,
            bce_index_alias,
            ..
        }) = known_array
        {
            let idx64 = self.builder.ins().sextend(WORD, index);
            let skip_bounds = bce_index_alias.is_some_and(|a| a != 0 && a == idx_alias);
            let fallback = (!skip_bounds).then(|| {
                let fb = self.builder.create_block();
                self.builder.set_cold_block(fb);
                let oob = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
                self.check(oob, fb);
                fb
            });
            match kind {
                IndexedKind::DenseElement => {
                    let offset = self.builder.ins().ishl_imm(idx64, 3);
                    let slot = self.builder.ins().iadd(data_ptr, offset);
                    if transient {
                        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                        self.builder.ins().jump(joined, &[bits.into()]);
                    } else {
                        self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
                    }
                }
                IndexedKind::DenseI32 => {
                    let offset = self.builder.ins().ishl_imm(idx64, 2);
                    let addr = self.builder.ins().iadd(data_ptr, offset);
                    let value = self
                        .builder
                        .ins()
                        .load(types::I32, MemFlags::trusted(), addr, 0);
                    let boxed = self.integer_value(value);
                    self.builder.ins().jump(joined, &[boxed.bits.into()]);
                }
                IndexedKind::DenseF64 => {
                    let offset = self.builder.ins().ishl_imm(idx64, 3);
                    let addr = self.builder.ins().iadd(data_ptr, offset);
                    let value = self
                        .builder
                        .ins()
                        .load(types::F64, MemFlags::trusted(), addr, 0);
                    let bits = self.float_bits(value);
                    self.builder.ins().jump(joined, &[bits.into()]);
                }
                IndexedKind::SparseData => unreachable!("SparseData is never hoisted"),
            }
            if let Some(fallback) = fallback {
                self.builder.switch_to_block(fallback);
                if speculate_ic {
                    self.emit_ic_deopt(function, pc, true, miss);
                } else {
                    self.with_cold(|this| {
                        let out = this.call_result.values(this.builder, 1);
                        let ok = this.helper(
                            this.signatures.read_indexed,
                            read_indexed as *const () as usize,
                            &[this.activation, object.bits, index, out],
                        );
                        this.require_nonzero(ok, miss);
                        let value = Pair::load(this.builder, out, 0);
                        this.builder.ins().jump(joined, &[value.bits.into()]);
                    });
                }
            }
            self.builder.switch_to_block(joined);
            return Pair::block_params(self.builder, joined);
        }
        let try_typed_array = !matches!(
            known_array,
            Some(KnownArray::Static | KnownArray::HoistedDense { .. })
        ) && observed_kind.is_none();
        if try_typed_array
            && speculate_ic
            && let Some((binding, view)) = Self::predicted_view(frame, class)
        {
            if let Some(var) = record_var {
                let zero = self.builder.ins().iconst(types::I8, 0);
                self.builder.def_var(var, zero);
            }
            let fallback = self.builder.create_block();
            self.builder.set_cold_block(fallback);
            let (base, idx64, length) = if let Some(previous) = previous_read
                && previous.binding == binding
                && previous.kind == view
            {
                // A different receiver must not inherit the previous bounds.
                let changed =
                    self.builder
                        .ins()
                        .icmp(IntCC::NotEqual, previous.receiver, object.bits);
                self.check(changed, fallback);
                let idx64 = self.check_view_index(index, previous.length, fallback);
                (previous.base, idx64, previous.length)
            } else {
                let (base, idx64, tag, length) =
                    self.typed_array_access(object.bits, known_object, index, fallback, None);
                let wrong_kind = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    i64::from(TypedArray::jit_kind_for(view)),
                );
                self.check(wrong_kind, fallback);
                (base, idx64, length)
            };
            frame.typed_read.set(Some(TypedRead {
                pc,
                binding,
                kind: view,
                receiver: object.bits,
                base,
                length,
            }));
            self.load_view_element(view, base, idx64, joined);
            self.builder.switch_to_block(fallback);
            self.emit_ic_deopt(function, pc, true, miss);
            self.builder.switch_to_block(joined);
            return Pair::block_params(self.builder, joined);
        }
        let fallback = self.builder.create_block();
        if !try_typed_array {
            self.builder.set_cold_block(fallback);
        }

        if speculate_ic
            && let Some(
                kind @ (IndexedKind::DenseElement | IndexedKind::DenseI32 | IndexedKind::DenseF64),
            ) = observed_kind
        {
            let (_obj_ptr, hdr, idx64) = self.dense_index_kind(
                object.bits,
                known_object,
                known_array,
                record_var,
                index,
                kind,
                fallback,
            );
            match kind {
                IndexedKind::DenseElement => {
                    let offset = self.builder.ins().ishl_imm(idx64, 3);
                    let addr = self.builder.ins().iadd(hdr, offset);
                    let slot = self
                        .builder
                        .ins()
                        .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
                    if transient {
                        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
                        self.builder.ins().jump(joined, &[bits.into()]);
                    } else {
                        self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
                    }
                }
                IndexedKind::DenseI32 => {
                    let offset = self.builder.ins().ishl_imm(idx64, 2);
                    let addr = self.builder.ins().iadd(hdr, offset);
                    let value = self.builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        addr,
                        IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
                    );
                    let boxed = self.integer_value(value);
                    self.builder.ins().jump(joined, &[boxed.bits.into()]);
                }
                IndexedKind::DenseF64 => {
                    let offset = self.builder.ins().ishl_imm(idx64, 3);
                    let addr = self.builder.ins().iadd(hdr, offset);
                    let value = self.builder.ins().load(
                        types::F64,
                        MemFlags::trusted(),
                        addr,
                        IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
                    );
                    let bits = self.float_bits(value);
                    self.builder.ins().jump(joined, &[bits.into()]);
                }
                IndexedKind::SparseData => unreachable!(),
            }
            self.builder.switch_to_block(fallback);
            self.emit_ic_deopt(function, pc, true, miss);
            self.builder.switch_to_block(joined);
            return Pair::block_params(self.builder, joined);
        }

        let (_obj_ptr, tag, hdr, idx64) = self.dense_index::<true>(
            object.bits,
            known_object,
            known_array,
            record_var,
            index,
            fallback,
        );

        let dense_i32 = self.builder.create_block();
        let dense_el = self.builder.create_block();
        let dense_float = self.builder.create_block();

        match observed_kind {
            Some(IndexedKind::DenseElement) => {
                let not_el = self.builder.create_block();
                self.builder.set_cold_block(not_el);
                self.builder.set_cold_block(dense_i32);
                self.builder.set_cold_block(dense_float);
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder.ins().brif(is_el, dense_el, &[], not_el, &[]);
                self.builder.switch_to_block(not_el);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], dense_float, &[]);
            }
            Some(IndexedKind::DenseF64) => {
                let not_f64 = self.builder.create_block();
                self.builder.set_cold_block(not_f64);
                self.builder.set_cold_block(dense_i32);
                self.builder.set_cold_block(dense_el);
                let is_float = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_F64_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_float, dense_float, &[], not_f64, &[]);
                self.builder.switch_to_block(not_f64);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], dense_el, &[]);
            }
            Some(IndexedKind::DenseI32) => {
                let not_i32 = self.builder.create_block();
                self.builder.set_cold_block(not_i32);
                self.builder.set_cold_block(dense_el);
                self.builder.set_cold_block(dense_float);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], not_i32, &[]);
                self.builder.switch_to_block(not_i32);
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_el, dense_el, &[], dense_float, &[]);
            }
            None | Some(IndexedKind::SparseData) => {
                let not_i32 = self.builder.create_block();
                self.builder.set_cold_block(dense_float);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], not_i32, &[]);
                self.builder.switch_to_block(not_i32);
                // Writable and read-only elements have identical boxed storage.
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_el, dense_el, &[], dense_float, &[]);
            }
        }

        self.builder.switch_to_block(dense_i32);
        let offset = self.builder.ins().ishl_imm(idx64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        let value = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let boxed = self.integer_value(value);
        self.builder.ins().jump(joined, &[boxed.bits.into()]);

        self.builder.switch_to_block(dense_el);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            self.builder.ins().jump(joined, &[bits.into()]);
        } else {
            self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
        }

        self.builder.switch_to_block(dense_float);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let value = self.builder.ins().load(
            types::F64,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        let bits = self.float_bits(value);
        self.builder.ins().jump(joined, &[bits.into()]);

        self.builder.switch_to_block(fallback);
        if !known_object {
            let not_str = self.builder.create_block();
            self.builder.set_cold_block(not_str);
            self.emit_string_index_load(object.bits, index, joined, not_str);
            self.builder.switch_to_block(not_str);
        }
        if try_typed_array {
            let slow_read = self.builder.create_block();
            self.builder.set_cold_block(slow_read);
            self.emit_typed_array_load(object.bits, known_object, index, joined, slow_read);
            self.builder.switch_to_block(slow_read);
        }
        self.with_cold(|this| {
            let out = this.call_result.values(this.builder, 1);
            let ok = this.helper(
                this.signatures.read_indexed,
                read_indexed as *const () as usize,
                &[this.activation, object.bits, index, out],
            );
            this.require_nonzero(ok, miss);
            let value = Pair::load(this.builder, out, 0);
            this.builder.ins().jump(joined, &[value.bits.into()]);
        });

        self.builder.switch_to_block(joined);
        Pair::block_params(self.builder, joined)
    }

    /// A non-null slot certifies a supported fixed-length, engine-owned,
    /// unshared, mutable view. Reload its contents after any effect: a previous
    /// call can detach the buffer while leaving the view itself unchanged.
    pub(super) fn typed_array_access(
        &mut self,
        object_bits: Value,
        known_object: bool,
        index: Value,
        slow: Block,
        skip_store: Option<Block>,
    ) -> (Value, Value, Value, Value) {
        use crate::object::internal_methods::VTABLE_TAG_TYPED_ARRAY;

        if !known_object {
            let shifted = self
                .builder
                .ins()
                .iadd_imm(object_bits, -(JsValue::JIT_FIRST_POINTER_TAG as i64));
            let not_obj = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThan,
                shifted,
                JsValue::JIT_POINTER_MASK as i64,
            );
            self.check(not_obj, slow);
        }
        let obj_ptr = self
            .builder
            .ins()
            .band_imm(object_bits, JsValue::JIT_POINTER_MASK as i64);
        let tag_borrow = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_TAG_BORROW_OFFSET as i32,
        );
        // Packed little-endian `(vtable_tag: u32, borrow: u32)`: equality checks both
        // `vtable_tag == VTABLE_TAG_TYPED_ARRAY` and `borrow == 0`.
        let not_ta = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            tag_borrow,
            i64::from(VTABLE_TAG_TYPED_ARRAY),
        );
        self.check(not_ta, slow);

        let data_slot = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_TYPED_ARRAY_DATA_SLOT_OFFSET as i32,
        );
        let no_slot = self.builder.ins().icmp_imm(IntCC::Equal, data_slot, 0);
        self.check(no_slot, slow);

        if skip_store.is_some() {
            // A store needs exclusive access to the backing bytes. Keep the
            // read path on its existing JIT entry and call-boundary guards.
            let borrowed = runtime::typed_array::buffer_borrow(self.builder, data_slot);
            self.check(borrowed, slow);
        }
        let buf_ptr = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), data_slot, 0);
        let detached = self.builder.ins().icmp_imm(IntCC::Equal, buf_ptr, 0);
        self.check(detached, slow);

        let len = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_TYPED_ARRAY_LENGTH_OFFSET as i32,
        );
        let idx64 = self.check_view_index(index, len, skip_store.unwrap_or(slow));

        let byte_off = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_TYPED_ARRAY_BYTE_OFFSET_OFFSET as i32,
        );
        let base = self.builder.ins().iadd(buf_ptr, byte_off);
        let kind = self.builder.ins().load(
            types::I8,
            MemFlags::trusted(),
            obj_ptr,
            JsObject::JIT_TYPED_ARRAY_KIND_OFFSET as i32,
        );

        (base, idx64, kind, len)
    }

    fn check_view_index(&mut self, index: Value, len: Value, slow: Block) -> Value {
        let idx64 = self.builder.ins().sextend(WORD, index);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx64, len);
        self.check(oob, slow);

        idx64
    }

    #[allow(clippy::similar_names)]
    fn emit_typed_array_load(
        &mut self,
        object_bits: Value,
        known_object: bool,
        index: Value,
        joined: Block,
        slow: Block,
    ) {
        use TypedArrayKind as K;
        let (base, idx64, tag, _) =
            self.typed_array_access(object_bits, known_object, index, slow, None);
        for kind in [
            K::Int32,
            K::Uint8,
            K::Float64,
            K::Uint32,
            K::Float32,
            K::Int16,
            K::Uint16,
            K::Int8,
        ] {
            let matches = self.builder.ins().icmp_imm(
                IntCC::Equal,
                tag,
                i64::from(TypedArray::jit_kind_for(kind)),
            );
            let matches = if kind == K::Uint8 {
                let clamped = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    i64::from(TypedArray::JIT_KIND_UINT8_CLAMPED),
                );
                self.builder.ins().bor(matches, clamped)
            } else {
                matches
            };
            let load = self.builder.create_block();
            let next = self.builder.create_block();
            self.builder.ins().brif(matches, load, &[], next, &[]);
            self.builder.switch_to_block(load);
            self.load_view_element(kind, base, idx64, joined);
            self.builder.switch_to_block(next);
        }
        self.builder.ins().jump(slow, &[]);
    }

    fn load_view_element(
        &mut self,
        kind: TypedArrayKind,
        base: Value,
        index: Value,
        joined: Block,
    ) {
        let offset = self
            .builder
            .ins()
            .ishl_imm(index, i64::from(kind.element_size().trailing_zeros()));
        let address = self.builder.ins().iadd(base, offset);
        let value = runtime::typed_array::load(self.builder, kind, address);
        if kind == TypedArrayKind::Uint32 {
            let fits = self
                .builder
                .ins()
                .icmp_imm(IntCC::SignedGreaterThanOrEqual, value, 0);
            let small = self.builder.create_block();
            let large = self.builder.create_block();
            self.builder.ins().brif(fits, small, &[], large, &[]);
            self.builder.switch_to_block(large);
            let double = self.builder.ins().fcvt_from_uint(types::F64, value);
            let bits = self.float_bits(double);
            self.builder.ins().jump(joined, &[bits.into()]);
            self.builder.switch_to_block(small);
        }
        let bits = if matches!(kind, TypedArrayKind::Float32 | TypedArrayKind::Float64) {
            self.float_bits(value)
        } else {
            self.integer_value(value).bits
        };
        self.builder.ins().jump(joined, &[bits.into()]);
    }

    fn emit_typed_array_store(
        &mut self,
        base: Value,
        index: Value,
        tag: Value,
        value: Value,
        done: Block,
        slow: Block,
    ) {
        use crate::builtins::typed_array::{TypedArray, TypedArrayKind as K};

        // Signed and unsigned stores of the same width write identical bits.
        for (kind, equivalent) in [
            (K::Int32, Some(K::Uint32)),
            (K::Uint8, Some(K::Int8)),
            (K::Uint8Clamped, None),
            (K::Int16, Some(K::Uint16)),
            (K::Float64, None),
            (K::Float32, None),
        ] {
            let matches = self.builder.ins().icmp_imm(
                IntCC::Equal,
                tag,
                i64::from(TypedArray::jit_kind_for(kind)),
            );
            let matches = if let Some(other) = equivalent {
                let also = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    i64::from(TypedArray::jit_kind_for(other)),
                );
                self.builder.ins().bor(matches, also)
            } else {
                matches
            };
            let store = self.create_block();
            let next = self.create_block();
            self.builder.ins().brif(matches, store, &[], next, &[]);
            self.builder.switch_to_block(store);
            let offset = self
                .builder
                .ins()
                .ishl_imm(index, i64::from(kind.element_size().trailing_zeros()));
            let address = self.builder.ins().iadd(base, offset);
            runtime::typed_array::store(self.builder, kind, address, value);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(next);
        }
        self.builder.ins().jump(slow, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn store_indexed(
        &mut self,
        realm: &crate::realm::Realm,
        object: Pair,
        known_object: bool,
        known_array: Option<KnownArray>,
        record_var: Option<Variable>,
        index: Value,
        src_slot: RegSlot,
        src_ty: KnownType,
        observed_kind: Option<crate::vm::IndexedKind>,
        miss: Block,
    ) {
        use crate::vm::IndexedKind;

        let meta = Box::new(ArrayProtoMeta::new(realm));
        let meta_addr = std::ptr::from_ref(&*meta) as usize;
        self.dependencies.array_proto_metas.push(meta);

        let fallback = self.builder.create_block();
        let try_typed_array = observed_kind.is_none()
            && !matches!(
                known_array,
                Some(KnownArray::Static | KnownArray::HoistedDense { .. })
            );
        if !try_typed_array {
            self.builder.set_cold_block(fallback);
        }
        let done = self.builder.create_block();

        let (obj_ptr, tag, hdr, idx64) = self.dense_index::<false>(
            object.bits,
            known_object,
            known_array,
            record_var,
            index,
            fallback,
        );

        let dense_i32 = self.builder.create_block();
        let dense_el = self.builder.create_block();
        let dense_float = self.builder.create_block();

        match observed_kind {
            Some(IndexedKind::DenseElement) => {
                let not_el = self.builder.create_block();
                self.builder.set_cold_block(not_el);
                self.builder.set_cold_block(dense_i32);
                self.builder.set_cold_block(dense_float);
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder.ins().brif(is_el, dense_el, &[], not_el, &[]);
                self.builder.switch_to_block(not_el);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], dense_float, &[]);
            }
            Some(IndexedKind::DenseF64) => {
                let not_f64 = self.builder.create_block();
                self.builder.set_cold_block(not_f64);
                self.builder.set_cold_block(dense_i32);
                self.builder.set_cold_block(dense_el);
                let is_float = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_F64_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_float, dense_float, &[], not_f64, &[]);
                self.builder.switch_to_block(not_f64);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], dense_el, &[]);
            }
            Some(IndexedKind::DenseI32) => {
                let not_i32 = self.builder.create_block();
                self.builder.set_cold_block(not_i32);
                self.builder.set_cold_block(dense_el);
                self.builder.set_cold_block(dense_float);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], not_i32, &[]);
                self.builder.switch_to_block(not_i32);
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_el, dense_el, &[], dense_float, &[]);
            }
            None | Some(IndexedKind::SparseData) => {
                let not_i32 = self.builder.create_block();
                self.builder.set_cold_block(dense_float);
                let is_i32 = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_I32_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_i32, dense_i32, &[], not_i32, &[]);
                self.builder.switch_to_block(not_i32);
                let is_el = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                self.builder
                    .ins()
                    .brif(is_el, dense_el, &[], dense_float, &[]);
            }
        }

        self.builder.switch_to_block(dense_i32);
        let val = self.read_i32(src_slot, src_ty, fallback);
        let offset = self.builder.ins().ishl_imm(idx64, 2);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            val,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(dense_el);
        let src_pair = src_slot.get_pair(self.builder);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        let slot = self
            .builder
            .ins()
            .iadd_imm(addr, IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64);
        let cold_el = matches!(
            observed_kind,
            Some(IndexedKind::DenseI32 | IndexedKind::DenseF64)
        );
        self.emit_write_dense_element_slot(
            obj_ptr,
            hdr,
            slot,
            src_pair,
            WriteSrcKind::from_reg_type(src_ty),
            cold_el,
            done,
        );

        self.builder.switch_to_block(dense_float);
        let val = self.read_f64(src_slot, src_ty, fallback);
        let offset = self.builder.ins().ishl_imm(idx64, 3);
        let addr = self.builder.ins().iadd(hdr, offset);
        self.builder.ins().store(
            MemFlags::trusted(),
            val,
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        );
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(fallback);
        if try_typed_array {
            let slow_write = self.builder.create_block();
            self.builder.set_cold_block(slow_write);
            // Only Numbers may skip [[Set]]: even an invalid integer index
            // must run observable value coercion. Preserve -0 for float stores.
            let value = match src_slot {
                RegSlot::I32(var) | RegSlot::F64(var) => self.builder.use_var(var),
                _ if src_ty.is_int32() => self.read_i32(src_slot, src_ty, slow_write),
                _ => {
                    let pair = src_slot.get_pair(self.builder);
                    self.number(pair, slow_write)
                }
            };
            let (base, offset, kind, _) =
                self.typed_array_access(object.bits, known_object, index, slow_write, Some(done));
            self.emit_typed_array_store(base, offset, kind, value, done, slow_write);
            self.builder.switch_to_block(slow_write);
        }
        self.with_cold(|this| {
            let src_fallback = src_slot.get_pair(this.builder);
            let meta_ptr = this.word(meta_addr);
            let wrote = this.helper(
                this.signatures.write_indexed,
                write_indexed as *const () as usize,
                &[
                    this.activation,
                    object.bits,
                    index,
                    src_fallback.bits,
                    meta_ptr,
                ],
            );
            this.require_nonzero(wrote, miss);
            this.clobber_array_proto_clean();
            let dirty_write = this.builder.create_block();
            this.builder.set_cold_block(dirty_write);
            let is_dirty = this.builder.ins().icmp_imm(IntCC::NotEqual, wrote, 1);
            this.builder
                .ins()
                .brif(is_dirty, dirty_write, &[], done, &[]);
            this.builder.switch_to_block(dirty_write);
            this.clobber_after_dirty_write();
            this.builder.ins().jump(done, &[]);
        });

        self.builder.switch_to_block(done);
    }

    /// Overwrites an initialized heap-owned `DenseElementVec` slot inside `owner` (`GcBox`
    /// pointer). Primitives and `JsObject` values require zero refcount traffic (only the 1-bit
    /// generational write barrier on `owner`); only `JsString`/`JsSymbol`/`JsBigInt` in either
    /// `old` or `src` call `write_dense_element_slot`.
    #[allow(clippy::too_many_arguments)]
    fn emit_write_dense_element_slot(
        &mut self,
        owner: Value,
        hdr: Value,
        slot: Value,
        src: Pair,
        src_kind: WriteSrcKind,
        cold_el: bool,
        done: Block,
    ) {
        let old = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let largest = if src_kind == WriteSrcKind::Any {
            self.builder.ins().smax(src.bits, old)
        } else {
            old
        };
        let fallback = self.builder.create_block();
        self.builder.set_cold_block(fallback);
        let fast_block = self.create_block();
        if cold_el {
            self.builder.set_cold_block(fast_block);
        }
        let fast = self.primitive_or_object(largest);
        self.builder
            .ins()
            .brif(fast, fast_block, &[], fallback, &[]);
        self.builder.switch_to_block(fast_block);
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, slot, 0);
        match src_kind {
            WriteSrcKind::NonOwning | WriteSrcKind::Nullish => {
                self.builder.ins().jump(done, &[]);
            }
            WriteSrcKind::Object => {
                self.emit_object_write_barrier(owner, None, done);
            }
            WriteSrcKind::ObjectOrNull | WriteSrcKind::Any => {
                self.emit_object_write_barrier(owner, Some(src.bits), done);
            }
        }

        self.builder.switch_to_block(fallback);
        self.invoke(
            self.signatures.write_dense_element_slot,
            write_dense_element_slot as *const () as usize,
            &[owner, hdr, slot, src.bits],
        );
        self.builder.ins().jump(done, &[]);
    }

    pub(super) fn guard_array_proto_clean(
        &mut self,
        (chain_valid_ptr, array_proto_ptr, object_proto_ptr): (usize, usize, usize),
        fail_block: Block,
    ) {
        const INDEXED_OFFSET: i32 =
            (JsObject::JIT_PROPERTIES_OFFSET + PropertyMap::INDEXED_PROPERTIES_OFFSET) as i32;
        if self.try_epoch_array_proto_clean((chain_valid_ptr, array_proto_ptr, object_proto_ptr)) {
            return;
        }
        let cached_clean = self
            .array_proto_clean
            .filter(|&(key, _, _)| key == (chain_valid_ptr, array_proto_ptr, object_proto_ptr))
            .map(|(_, mask_var, bit_mask)| (mask_var, bit_mask));
        if cached_clean.is_some() && self.known_valid_masks.array_proto_clean {
            return;
        }
        let proto_ok = cached_clean.map(|(mask_var, bit_mask)| {
            let verify_proto = self.builder.create_block();
            self.builder.set_cold_block(verify_proto);
            let ok = self.create_block();
            let mask = self.builder.use_var(mask_var);
            let is_clean = self.builder.ins().band_imm(mask, bit_mask as i64);
            self.builder
                .ins()
                .brif(is_clean, ok, &[], verify_proto, &[]);
            self.builder.switch_to_block(verify_proto);
            (mask_var, bit_mask, ok)
        });

        let emit_proto_checks = |this: &mut Self| {
            let valid_addr = this.word(chain_valid_ptr);
            let valid = this
                .builder
                .ins()
                .load(types::I8, MemFlags::trusted(), valid_addr, 0);
            let chain_invalid = this.builder.ins().icmp_imm(IntCC::Equal, valid, 0);
            this.check(chain_invalid, fail_block);

            for proto_addr in [array_proto_ptr, object_proto_ptr] {
                let proto = this.word(proto_addr);
                let p_raw =
                    this.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), proto, INDEXED_OFFSET);
                let p_tag = this
                    .builder
                    .ins()
                    .band_imm(p_raw, IndexedProperties::JIT_TAG_MASK);
                let p_not_dense = this.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThan,
                    p_tag,
                    IndexedProperties::JIT_DENSE_ELEMENT_TAG,
                );
                this.check(p_not_dense, fail_block);
                let p_hdr = this
                    .builder
                    .ins()
                    .band_imm(p_raw, IndexedProperties::JIT_PTR_MASK);
                let p_len = this.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    p_hdr,
                    IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
                );
                let p_nonempty = this.builder.ins().icmp_imm(IntCC::NotEqual, p_len, 0);
                this.check(p_nonempty, fail_block);
            }
        };

        if let Some((mask_var, bit_mask, ok)) = proto_ok {
            self.with_cold(|this| {
                emit_proto_checks(this);
                this.mark_mask_valid(mask_var, bit_mask);
                this.builder.ins().jump(ok, &[]);
            });
            self.builder.switch_to_block(ok);
            self.known_valid_masks.array_proto_clean = true;
        } else {
            emit_proto_checks(self);
        }
    }

    #[inline]
    fn scratch_len_offset(lane: u8) -> i32 {
        (offset_of!(ObjectRoots, scratch_len) + usize::from(lane) * size_of::<usize>()) as i32
    }

    #[inline]
    fn scratch_slots_offset(lane: u8) -> i64 {
        (offset_of!(ObjectRoots, scratch_slots)
            + usize::from(lane) * runtime::SCRATCH_ARRAY_CAP * size_of::<JsValue>()) as i64
    }

    pub(super) fn init_virtual_array(&mut self, va: VirtualArray) {
        let len_off = Self::scratch_len_offset(va.lane);
        let is_active = self.builder.use_var(va.active);
        let already_active = self.create_block();
        let fresh = self.create_block();
        let done = self.create_block();
        self.builder
            .ins()
            .brif(is_active, already_active, &[], fresh, &[]);

        // Re-entering a loop-local virtual array creation: rewind `scratch_len[lane]`
        // back to `va.base` so the previous iteration's dead elements are reclaimed.
        self.builder.switch_to_block(already_active);
        let objects = self.object_roots_ptr();
        let saved_base = self.builder.use_var(va.base);
        self.builder
            .ins()
            .store(MemFlags::trusted(), saved_base, objects, len_off);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(fresh);
        let objects = self.object_roots_ptr();
        let base = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), objects, len_off);
        let one = self.builder.ins().iconst(types::I8, 1);
        self.builder.def_var(va.base, base);
        self.builder.def_var(va.active, one);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        let zero = self.word(0);
        self.builder.def_var(va.len, zero);
    }

    pub(super) fn cleanup_virtual_array_vars(
        &mut self,
        lane: u8,
        base: Variable,
        active: Variable,
    ) {
        let is_active = self.builder.use_var(active);
        let reset = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(is_active, reset, &[], done, &[]);
        self.builder.switch_to_block(reset);
        let objects = self.object_roots_ptr();
        let saved_base = self.builder.use_var(base);
        self.builder.ins().store(
            MemFlags::trusted(),
            saved_base,
            objects,
            Self::scratch_len_offset(lane),
        );
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.builder.def_var(active, zero);
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    fn scratch_array_slot(&mut self, lane: u8, index: Value) -> Value {
        let off = self.builder.ins().ishl_imm(index, 3);
        let objects = self.object_roots_ptr();
        let slots = self
            .builder
            .ins()
            .iadd_imm(objects, Self::scratch_slots_offset(lane));
        self.builder.ins().iadd(slots, off)
    }

    pub(super) fn emit_array_push_virtual(
        &mut self,
        va: VirtualArray,
        argument: Pair,
        arg_ty: KnownType,
        fast_ptrs: Option<(usize, usize, usize, usize)>,
        miss: Block,
    ) -> Pair {
        let Some((_, chain_valid_ptr, array_proto_ptr, object_proto_ptr)) = fast_ptrs else {
            self.builder.ins().jump(miss, &[]);
            let dead = self.builder.create_block();
            self.builder.switch_to_block(dead);
            return self.immediate(JsValue::undefined().jit_bits());
        };
        self.guard_array_proto_clean((chain_valid_ptr, array_proto_ptr, object_proto_ptr), miss);
        if !arg_ty.is_non_owning() && !arg_ty.is_object_or_null() {
            let fast = self.primitive_or_object(argument.bits);
            self.require_nonzero(fast, miss);
        }
        let base = self.builder.use_var(va.base);
        let len = self.builder.use_var(va.len);
        let idx = self.builder.ins().iadd(base, len);
        let full = self.builder.ins().icmp_imm(
            IntCC::UnsignedGreaterThanOrEqual,
            idx,
            runtime::SCRATCH_ARRAY_CAP as i64,
        );
        self.check(full, miss);
        let slot = self.scratch_array_slot(va.lane, idx);
        self.builder
            .ins()
            .store(MemFlags::trusted(), argument.bits, slot, 0);
        let new_len = self.builder.ins().iadd_imm(len, 1);
        let new_scratch_len = self.builder.ins().iadd_imm(idx, 1);
        self.builder.def_var(va.len, new_len);
        let objects = self.object_roots_ptr();
        self.builder.ins().store(
            MemFlags::trusted(),
            new_scratch_len,
            objects,
            Self::scratch_len_offset(va.lane),
        );
        let new_len32 = self.builder.ins().ireduce(types::I32, new_len);
        self.integer_value(new_len32)
    }

    pub(super) fn emit_array_pop_virtual(
        &mut self,
        va: VirtualArray,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        let len = self.builder.use_var(va.len);
        let is_empty = self.builder.ins().icmp_imm(IntCC::Equal, len, 0);
        let empty = self.create_block();
        let non_empty = self.create_block();
        let done = self.create_block();
        self.builder.append_block_param(done, WORD);
        self.builder
            .ins()
            .brif(is_empty, empty, &[], non_empty, &[]);

        self.builder.switch_to_block(empty);
        let undef = self.immediate(JsValue::undefined().jit_bits());
        self.builder.ins().jump(done, &[undef.bits.into()]);

        self.builder.switch_to_block(non_empty);
        let base = self.builder.use_var(va.base);
        let new_len = self.builder.ins().iadd_imm(len, -1);
        let idx = self.builder.ins().iadd(base, new_len);
        let slot = self.scratch_array_slot(va.lane, idx);
        let elem_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        if !self.no_gc && !no_gc_object {
            let owns = is_owning(self.builder, elem_bits);
            let root_block = self.create_block();
            let after_root = self.create_block();
            self.builder
                .ins()
                .brif(owns, root_block, &[], after_root, &[]);
            self.builder.switch_to_block(root_block);
            // SAFETY: `scratch_slots` only holds primitives and `JsObject`s; check capacity
            // before decrementing `va.len` and `scratch_len` so deopt stays atomic.
            self.borrow_object(elem_bits, miss);
            self.builder.ins().jump(after_root, &[]);
            self.builder.switch_to_block(after_root);
        }
        self.builder.def_var(va.len, new_len);
        let objects = self.object_roots_ptr();
        self.builder.ins().store(
            MemFlags::trusted(),
            idx,
            objects,
            Self::scratch_len_offset(va.lane),
        );
        self.builder.ins().jump(done, &[elem_bits.into()]);

        self.builder.switch_to_block(done);
        Pair {
            bits: self.builder.block_params(done)[0],
        }
    }

    pub(super) fn emit_load_indexed_virtual(
        &mut self,
        va: VirtualArray,
        index: Value,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        let index = self.builder.ins().uextend(WORD, index);
        let len = self.builder.use_var(va.len);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, index, len);
        self.check(oob, miss);
        let base = self.builder.use_var(va.base);
        let idx = self.builder.ins().iadd(base, index);
        let slot = self.scratch_array_slot(va.lane, idx);
        let elem_bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        if !self.no_gc && !no_gc_object {
            let owns = is_owning(self.builder, elem_bits);
            let root_block = self.create_block();
            let after_root = self.create_block();
            self.builder
                .ins()
                .brif(owns, root_block, &[], after_root, &[]);
            self.builder.switch_to_block(root_block);
            self.borrow_object(elem_bits, miss);
            self.builder.ins().jump(after_root, &[]);
            self.builder.switch_to_block(after_root);
        }
        Pair { bits: elem_bits }
    }

    pub(super) fn emit_store_indexed_virtual(
        &mut self,
        va: VirtualArray,
        index: Value,
        src: Pair,
        src_ty: KnownType,
        miss: Block,
    ) {
        let index = self.builder.ins().uextend(WORD, index);
        let len = self.builder.use_var(va.len);
        let oob = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, index, len);
        self.check(oob, miss);
        if !src_ty.is_non_owning() && !src_ty.is_object_or_null() {
            let fast = self.primitive_or_object(src.bits);
            self.require_nonzero(fast, miss);
        }
        let base = self.builder.use_var(va.base);
        let idx = self.builder.ins().iadd(base, index);
        let slot = self.scratch_array_slot(va.lane, idx);
        self.builder
            .ins()
            .store(MemFlags::trusted(), src.bits, slot, 0);
    }
}

impl Emitter<'_, '_> {
    /// Borrow the last element of a genuine, dense Array. Neither the length
    /// nor the index can reach a prototype or an accessor. The caller must
    /// consume the result before allocating or leaving the guarded path.
    pub(super) fn last_dense_element(&mut self, bits: Value, fail: Block) -> Value {
        let object = self.check_indexed_receiver::<false>(bits, false, None, fail);
        let storage = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            object,
            JsObject::JIT_STORAGE_DATA_OFFSET as i32,
        );
        let bits_len = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), storage, 0);
        let len = self.integer(Pair { bits: bits_len }, fail);
        let index = self.builder.ins().iadd_imm(len, -1);
        let (_, tag, hdr, idx) =
            self.dense_index::<true>(bits, true, Some(KnownArray::Static), None, index, fail);
        let other = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            tag,
            IndexedProperties::JIT_DENSE_ELEMENT_TAG,
        );
        self.check(other, fail);
        let off = self.builder.ins().ishl_imm(idx, 3);
        let addr = self.builder.ins().iadd(hdr, off);
        self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            addr,
            IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
        )
    }
}

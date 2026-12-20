//! Reads and writes of receivers, and the facts they establish.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReceiverVtable {
    /// Load vtable and verify `property_reads != 0`.
    Checked,
    /// Load vtable and require exact `&ORDINARY_INTERNAL_METHODS`.
    OrdinaryWrites,
    /// Caller immediately guards `shape` against ordinary-vtable-only `SharedShape`s
    /// and deopts on miss, so matching the shape proves `&ORDINARY_INTERNAL_METHODS`.
    ProvenByShape,
}

impl Emitter<'_, '_> {
    pub(super) fn forget(&mut self, facts: Option<&Vec<ReceiverFacts>>) {
        let Some(facts) = facts else {
            return;
        };
        let zero = self.builder.ins().iconst(WORD, 0);
        for fact in facts {
            for variable in fact.variables() {
                self.builder.def_var(variable, zero);
            }
        }
    }

    /// The variable holding the verified storage of a fixed holder object.
    pub(super) fn holder(&mut self, object: usize, field: &NativeNamedSlot) -> Variable {
        let key = holder_key(object, field, 0);
        *self
            .holders
            .entry(key)
            .or_insert_with(|| self.builder.declare_var(WORD))
    }

    /// Only the primary mutable global holder can share storage across calls.
    pub(super) fn holder_cache_address(
        &self,
        object: usize,
        field: &NativeNamedSlot,
    ) -> Option<usize> {
        let key = holder_key(object, field, 0);
        self.primary_holder
            .filter(|(k, _)| *k == key)
            .map(|_| self.const_mask_cache_addr + offset_of!(ConstMaskCache, primary_holder_data))
    }

    /// The variable holding the verified storage of an inherited prototype
    /// holder, including its prototype-chain validity cell.
    pub(super) fn inherited_holder(&mut self, entry: &NativeInheritedSlot) -> Variable {
        let (key, ..) = inherited_value_key(entry);
        *self
            .holders
            .entry(key)
            .or_insert_with(|| self.builder.declare_var(WORD))
    }

    /// Verifies that `bits` is an object that allows cached own-slot reads,
    /// or reuses the facts of an earlier guard.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        vtable: ReceiverVtable,
        known_object: bool,
        check_tag: bool,
    ) -> ReadReceiver {
        self.read_receiver_impl(miss, None, bits, facts, vtable, known_object, check_tag)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_receiver_with_unique(
        &mut self,
        miss: Block,
        unique_miss: Option<Block>,
        bits: Value,
        facts: Option<ReceiverFacts>,
        vtable: ReceiverVtable,
        known_object: bool,
        check_tag: bool,
    ) -> ReadReceiver {
        self.read_receiver_impl(
            miss,
            unique_miss,
            bits,
            facts,
            vtable,
            known_object,
            check_tag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn read_receiver_impl(
        &mut self,
        miss: Block,
        unique_miss: Option<Block>,
        bits: Value,
        facts: Option<ReceiverFacts>,
        vtable: ReceiverVtable,
        known_object: bool,
        check_tag: bool,
    ) -> ReadReceiver {
        let emit_fresh = |builder: &mut FunctionBuilder<'_>| {
            if let Some(unique_miss) = unique_miss {
                debug_assert_ne!(vtable, ReceiverVtable::ProvenByShape);
                ReadReceiver::emit_checked_or_unique(
                    builder,
                    miss,
                    unique_miss,
                    bits,
                    known_object,
                    vtable == ReceiverVtable::OrdinaryWrites,
                )
            } else {
                match vtable {
                    ReceiverVtable::Checked => {
                        ReadReceiver::emit_checked(builder, miss, bits, known_object, check_tag)
                    }
                    ReceiverVtable::OrdinaryWrites => ReadReceiver::emit_ordinary_writes(
                        builder,
                        miss,
                        bits,
                        known_object,
                        check_tag,
                    ),
                    ReceiverVtable::ProvenByShape => {
                        ReadReceiver::emit_no_vtable(builder, miss, bits, known_object, check_tag)
                    }
                }
            }
        };
        let Some(facts) = facts else {
            return emit_fresh(self.builder);
        };
        if vtable != ReceiverVtable::Checked
            && let Some(write_shape) = facts.write_shape
        {
            let known = if vtable == ReceiverVtable::ProvenByShape {
                self.builder.use_var(facts.shape)
            } else {
                self.builder.use_var(write_shape)
            };
            let ready = self.reuse_storage(known, facts.data, bits);
            let fresh = emit_fresh(self.builder);
            self.nonzero.push(fresh.shape);
            self.nonzero.push(fresh.data);
            self.builder.def_var(facts.shape, fresh.shape);
            self.builder.def_var(write_shape, fresh.shape);
            self.builder.def_var(facts.data, fresh.data);
            self.builder
                .ins()
                .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
            self.builder.switch_to_block(ready);
            let &[shape, data] = self.builder.block_params(ready) else {
                unreachable!()
            };
            self.nonzero.push(shape);
            self.nonzero.push(data);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            self.builder.def_var(facts.data, data);
            return ReadReceiver::known(shape, data, shape);
        }
        let known = self.builder.use_var(facts.shape);
        let ready = self.reuse_storage(known, facts.data, bits);
        let fresh = emit_fresh(self.builder);
        if vtable == ReceiverVtable::Checked {
            self.define_read_facts(facts, fresh);
        } else {
            self.nonzero.push(fresh.shape);
            self.nonzero.push(fresh.data);
            self.builder.def_var(facts.shape, fresh.shape);
            self.builder.def_var(facts.data, fresh.data);
        }
        self.builder
            .ins()
            .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
        self.builder.switch_to_block(ready);
        let &[shape, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        self.nonzero.push(shape);
        self.nonzero.push(data);
        self.builder.def_var(facts.shape, shape);
        self.builder.def_var(facts.data, data);
        ReadReceiver::known(shape, data, shape)
    }

    /// Verifies `bits` and returns `(raw_shape, slot_base)` without loading
    /// `storage.data`. `slot_base` equals `object + JsObject::JIT_PAYLOAD_OFFSET`
    /// when newly verified (or reuses cached `facts.data` when already populated).
    /// Callers must only store `slot_base` into `facts.data` after proving
    /// `raw_shape` has `INLINE_STORAGE_BIT` set.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_receiver_inline_data(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        vtable: ReceiverVtable,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        let emit_fresh = |builder: &mut FunctionBuilder<'_>| -> (Value, Value, Option<Value>) {
            match vtable {
                ReceiverVtable::Checked => {
                    let (object, shape, vt) = ReadReceiver::emit_shape_only_with_object(
                        builder,
                        miss,
                        bits,
                        known_object,
                        check_tag,
                    );
                    let slot_base = builder
                        .ins()
                        .iadd_imm(object, JsObject::JIT_PAYLOAD_OFFSET as i64);
                    (shape, slot_base, Some(vt))
                }
                ReceiverVtable::OrdinaryWrites => {
                    let (object, shape) = ReadReceiver::emit_shape_only_ordinary_writes_with_object(
                        builder,
                        miss,
                        bits,
                        known_object,
                        check_tag,
                    );
                    let slot_base = builder
                        .ins()
                        .iadd_imm(object, JsObject::JIT_PAYLOAD_OFFSET as i64);
                    (shape, slot_base, None)
                }
                ReceiverVtable::ProvenByShape => {
                    let (object, shape) = ReadReceiver::emit_shape_only_no_vtable_with_object(
                        builder,
                        miss,
                        bits,
                        known_object,
                        check_tag,
                    );
                    let slot_base = builder
                        .ins()
                        .iadd_imm(object, JsObject::JIT_PAYLOAD_OFFSET as i64);
                    (shape, slot_base, None)
                }
            }
        };
        let Some(facts) = facts else {
            let (shape, slot_base, _) = emit_fresh(self.builder);
            return (shape, slot_base);
        };
        let known = if vtable != ReceiverVtable::Checked
            && let Some(write_shape) = facts.write_shape
        {
            if vtable == ReceiverVtable::ProvenByShape {
                self.builder.use_var(facts.shape)
            } else {
                self.builder.use_var(write_shape)
            }
        } else {
            self.builder.use_var(facts.shape)
        };
        let reuse = self.builder.create_block();
        let compute_inline = self.builder.create_block();
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        for _ in 0..2 {
            self.builder.append_block_param(ready, WORD);
        }
        self.builder.ins().brif(known, reuse, &[], verify, &[]);
        self.builder.switch_to_block(reuse);
        let known_data = self.builder.use_var(facts.data);
        self.builder.ins().brif(
            known_data,
            ready,
            &[known.into(), known_data.into()],
            compute_inline,
            &[],
        );
        self.builder.switch_to_block(compute_inline);
        let obj = self
            .builder
            .ins()
            .band_imm(bits, JsValue::JIT_POINTER_MASK as i64);
        let inline_data = self
            .builder
            .ins()
            .iadd_imm(obj, JsObject::JIT_PAYLOAD_OFFSET as i64);
        self.builder
            .ins()
            .jump(ready, &[known.into(), inline_data.into()]);

        self.builder.switch_to_block(verify);
        let (fresh_shape, fresh_data, fresh_vt) = emit_fresh(self.builder);
        if let Some(vt) = fresh_vt
            && let Some(variable) = facts.write_shape
        {
            let ordinary =
                ReadReceiver::known(fresh_shape, fresh_shape, vt).ordinary_writes(self.builder);
            let zero = self.word(0);
            let write_shape = self.builder.ins().select(ordinary, fresh_shape, zero);
            self.builder.def_var(variable, write_shape);
        } else if vtable != ReceiverVtable::Checked
            && let Some(write_shape) = facts.write_shape
        {
            self.builder.def_var(write_shape, fresh_shape);
        }
        self.nonzero.push(fresh_shape);
        self.builder.def_var(facts.shape, fresh_shape);
        self.builder
            .ins()
            .jump(ready, &[fresh_shape.into(), fresh_data.into()]);

        self.builder.switch_to_block(ready);
        let &[shape, slot_base] = self.builder.block_params(ready) else {
            unreachable!()
        };
        self.nonzero.push(shape);
        self.nonzero.push(slot_base);
        self.builder.def_var(facts.shape, shape);
        if vtable != ReceiverVtable::Checked
            && let Some(write_shape) = facts.write_shape
        {
            self.builder.def_var(write_shape, shape);
        }
        (shape, slot_base)
    }

    /// Verifies `bits` for writes and returns `(raw_shape, slot_base)` without
    /// loading `storage.data`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_receiver_inline_data(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        proven_by_shape: bool,
        known_object: bool,
        check_tag: bool,
    ) -> (Value, Value) {
        if proven_by_shape {
            return self.read_receiver_inline_data(
                miss,
                bits,
                facts,
                ReceiverVtable::ProvenByShape,
                known_object,
                check_tag,
            );
        }
        if facts.is_some_and(|f| f.write_shape.is_some()) {
            return self.read_receiver_inline_data(
                miss,
                bits,
                facts,
                ReceiverVtable::OrdinaryWrites,
                known_object,
                check_tag,
            );
        }
        let (object, shape) = ReadReceiver::emit_shape_only_ordinary_writes_with_object(
            self.builder,
            miss,
            bits,
            known_object,
            check_tag,
        );
        let slot_base = self
            .builder
            .ins()
            .iadd_imm(object, JsObject::JIT_PAYLOAD_OFFSET as i64);
        (shape, slot_base)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_receiver_shape(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        vtable: ReceiverVtable,
        known_object: bool,
        check_tag: bool,
    ) -> Value {
        let Some(facts) = facts else {
            return match vtable {
                ReceiverVtable::Checked => {
                    ReadReceiver::emit_shape_only(self.builder, miss, bits, known_object, check_tag)
                        .0
                }
                ReceiverVtable::OrdinaryWrites => ReadReceiver::emit_shape_only_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                ),
                ReceiverVtable::ProvenByShape => ReadReceiver::emit_shape_only_no_vtable(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                ),
            };
        };
        if vtable != ReceiverVtable::Checked
            && let Some(write_shape) = facts.write_shape
        {
            let known = if vtable == ReceiverVtable::ProvenByShape {
                self.builder.use_var(facts.shape)
            } else {
                self.builder.use_var(write_shape)
            };
            let verify = self.builder.create_block();
            let ready = self.builder.create_block();
            self.builder.append_block_param(ready, WORD);
            self.builder
                .ins()
                .brif(known, ready, &[known.into()], verify, &[]);
            self.builder.switch_to_block(verify);
            let shape = if vtable == ReceiverVtable::ProvenByShape {
                ReadReceiver::emit_shape_only_no_vtable(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            } else {
                ReadReceiver::emit_shape_only_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            };
            self.nonzero.push(shape);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            self.builder.ins().jump(ready, &[shape.into()]);
            self.builder.switch_to_block(ready);
            let shape = self.builder.block_params(ready)[0];
            self.nonzero.push(shape);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(write_shape, shape);
            return shape;
        }
        let known = self.builder.use_var(facts.shape);
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, WORD);
        self.builder
            .ins()
            .brif(known, ready, &[known.into()], verify, &[]);
        self.builder.switch_to_block(verify);
        let shape = match vtable {
            ReceiverVtable::ProvenByShape => ReadReceiver::emit_shape_only_no_vtable(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            ),
            ReceiverVtable::OrdinaryWrites => ReadReceiver::emit_shape_only_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            ),
            ReceiverVtable::Checked => {
                let (shape, vtable) = ReadReceiver::emit_shape_only(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                );
                if let Some(variable) = facts.write_shape {
                    let ordinary =
                        ReadReceiver::known(shape, shape, vtable).ordinary_writes(self.builder);
                    let zero = self.word(0);
                    let write_shape = self.builder.ins().select(ordinary, shape, zero);
                    self.builder.def_var(variable, write_shape);
                }
                shape
            }
        };
        self.nonzero.push(shape);
        self.builder.def_var(facts.shape, shape);
        self.builder.ins().jump(ready, &[shape.into()]);
        self.builder.switch_to_block(ready);
        let shape = self.builder.block_params(ready)[0];
        self.nonzero.push(shape);
        self.builder.def_var(facts.shape, shape);
        shape
    }

    pub(super) fn define_read_facts(&mut self, facts: ReceiverFacts, fresh: ReadReceiver) {
        if let Some(variable) = facts.write_shape {
            let ordinary = fresh.ordinary_writes(self.builder);
            let zero = self.word(0);
            let write_shape = self.builder.ins().select(ordinary, fresh.shape, zero);
            self.builder.def_var(variable, write_shape);
        }
        self.nonzero.push(fresh.shape);
        self.nonzero.push(fresh.data);
        self.builder.def_var(facts.shape, fresh.shape);
        self.builder.def_var(facts.data, fresh.data);
    }

    /// Branches on a remembered shape. A nonzero shape reuses cached storage
    /// data (or loads it once if only shape was verified) and jumps to `ready`.
    /// Otherwise code continues in a new block, which must verify `bits` and
    /// jump there with `(shape, data)`.
    pub(super) fn reuse_storage(
        &mut self,
        known: Value,
        facts_data: Variable,
        bits: Value,
    ) -> Block {
        let reuse = self.builder.create_block();
        let load_data = self.builder.create_block();
        let verify = self.builder.create_block();
        let ready = self.builder.create_block();
        for _ in 0..2 {
            self.builder.append_block_param(ready, WORD);
        }
        self.builder.ins().brif(known, reuse, &[], verify, &[]);
        self.builder.switch_to_block(reuse);
        let known_data = self.builder.use_var(facts_data);
        self.builder.ins().brif(
            known_data,
            ready,
            &[known.into(), known_data.into()],
            load_data,
            &[],
        );
        self.builder.switch_to_block(load_data);
        let data = verified_storage_data(self.builder, bits);
        self.nonzero.push(data);
        self.builder.def_var(facts_data, data);
        self.builder.ins().jump(ready, &[known.into(), data.into()]);
        self.builder.switch_to_block(verify);
        ready
    }

    /// Reuses cached storage `data` for an already-verified receiver, or loads
    /// and caches it once.
    pub(super) fn verified_data(&mut self, bits: Value, facts: Option<ReceiverFacts>) -> Value {
        let Some(facts) = facts else {
            return verified_storage_data(self.builder, bits);
        };
        let known_data = self.builder.use_var(facts.data);
        let load_data = self.builder.create_block();
        let ready = self.builder.create_block();
        self.builder.append_block_param(ready, WORD);
        self.builder
            .ins()
            .brif(known_data, ready, &[known_data.into()], load_data, &[]);
        self.builder.switch_to_block(load_data);
        let data = verified_storage_data(self.builder, bits);
        self.nonzero.push(data);
        self.builder.def_var(facts.data, data);
        self.builder.ins().jump(ready, &[data.into()]);
        self.builder.switch_to_block(ready);
        let data = self.builder.block_params(ready)[0];
        self.nonzero.push(data);
        self.builder.def_var(facts.data, data);
        data
    }

    /// Verifies that `bits` is an object that allows cached own-slot writes,
    /// or reuses the facts of an earlier guard.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        proven_by_shape: bool,
        known_object: bool,
        check_tag: bool,
    ) -> WriteReceiver {
        let emit_fresh = |builder: &mut FunctionBuilder<'_>| {
            if proven_by_shape {
                WriteReceiver::emit_no_vtable(builder, miss, bits, known_object, check_tag)
            } else {
                WriteReceiver::emit(builder, miss, bits, known_object, check_tag)
            }
        };
        if proven_by_shape {
            let Some(facts) = facts else {
                return emit_fresh(self.builder);
            };
            let known = self.builder.use_var(facts.shape);
            let ready = self.reuse_storage(known, facts.data, bits);
            let fresh = emit_fresh(self.builder);
            self.nonzero.push(fresh.shape);
            self.nonzero.push(fresh.data);
            self.builder.def_var(facts.shape, fresh.shape);
            self.builder.def_var(facts.data, fresh.data);
            if let Some(write_shape) = facts.write_shape {
                self.builder.def_var(write_shape, fresh.shape);
            }
            self.builder
                .ins()
                .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
            self.builder.switch_to_block(ready);
            let &[shape, data] = self.builder.block_params(ready) else {
                unreachable!()
            };
            self.nonzero.push(shape);
            self.nonzero.push(data);
            self.builder.def_var(facts.shape, shape);
            self.builder.def_var(facts.data, data);
            if let Some(write_shape) = facts.write_shape {
                self.builder.def_var(write_shape, shape);
            }
            return WriteReceiver::known(shape, data);
        }
        let Some((facts, write_shape)) = facts.and_then(|facts| Some((facts, facts.write_shape?)))
        else {
            return emit_fresh(self.builder);
        };
        let known = self.builder.use_var(write_shape);
        let ready = self.reuse_storage(known, facts.data, bits);
        let fresh = emit_fresh(self.builder);
        self.define_write_facts(facts, write_shape, fresh);
        self.builder
            .ins()
            .jump(ready, &[fresh.shape.into(), fresh.data.into()]);
        self.builder.switch_to_block(ready);
        let &[shape, data] = self.builder.block_params(ready) else {
            unreachable!()
        };
        self.nonzero.push(shape);
        self.nonzero.push(data);
        self.builder.def_var(facts.shape, shape);
        self.builder.def_var(facts.data, data);
        self.builder.def_var(write_shape, shape);
        WriteReceiver::known(shape, data)
    }

    pub(super) fn define_write_facts(
        &mut self,
        facts: ReceiverFacts,
        write_shape: Variable,
        fresh: WriteReceiver,
    ) {
        // The ordinary internal methods also allow cached reads.
        self.nonzero.push(fresh.shape);
        self.nonzero.push(fresh.data);
        self.builder.def_var(facts.shape, fresh.shape);
        self.builder.def_var(facts.data, fresh.data);
        self.builder.def_var(write_shape, fresh.shape);
    }
}

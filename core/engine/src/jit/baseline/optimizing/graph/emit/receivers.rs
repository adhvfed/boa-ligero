//! Reads and writes of receivers, and the facts they establish.

use super::*;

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
        ordinary_writes: bool,
        known_object: bool,
        check_tag: bool,
    ) -> ReadReceiver {
        let Some(facts) = facts else {
            return if ordinary_writes {
                ReadReceiver::emit_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            } else {
                ReadReceiver::emit_checked(self.builder, miss, bits, known_object, check_tag)
            };
        };
        if ordinary_writes && let Some(write_shape) = facts.write_shape {
            let known = self.builder.use_var(write_shape);
            let ready = self.reuse_storage(known, facts.data, bits);
            let fresh = ReadReceiver::emit_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            );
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
        let fresh = if ordinary_writes {
            ReadReceiver::emit_ordinary_writes(self.builder, miss, bits, known_object, check_tag)
        } else {
            ReadReceiver::emit_checked(self.builder, miss, bits, known_object, check_tag)
        };
        if ordinary_writes {
            self.nonzero.push(fresh.shape);
            self.nonzero.push(fresh.data);
            self.builder.def_var(facts.shape, fresh.shape);
            self.builder.def_var(facts.data, fresh.data);
        } else {
            self.define_read_facts(facts, fresh);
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_receiver_shape(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        ordinary_writes: bool,
        known_object: bool,
        check_tag: bool,
    ) -> Value {
        let Some(facts) = facts else {
            return if ordinary_writes {
                ReadReceiver::emit_shape_only_ordinary_writes(
                    self.builder,
                    miss,
                    bits,
                    known_object,
                    check_tag,
                )
            } else {
                ReadReceiver::emit_shape_only(self.builder, miss, bits, known_object, check_tag).0
            };
        };
        if ordinary_writes && let Some(write_shape) = facts.write_shape {
            let known = self.builder.use_var(write_shape);
            let verify = self.builder.create_block();
            let ready = self.builder.create_block();
            self.builder.append_block_param(ready, WORD);
            self.builder
                .ins()
                .brif(known, ready, &[known.into()], verify, &[]);
            self.builder.switch_to_block(verify);
            let shape = ReadReceiver::emit_shape_only_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            );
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
        let shape = if ordinary_writes {
            ReadReceiver::emit_shape_only_ordinary_writes(
                self.builder,
                miss,
                bits,
                known_object,
                check_tag,
            )
        } else {
            let (shape, vtable) =
                ReadReceiver::emit_shape_only(self.builder, miss, bits, known_object, check_tag);
            if let Some(variable) = facts.write_shape {
                let ordinary =
                    ReadReceiver::known(shape, shape, vtable).ordinary_writes(self.builder);
                let zero = self.word(0);
                let write_shape = self.builder.ins().select(ordinary, shape, zero);
                self.builder.def_var(variable, write_shape);
            }
            shape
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
    pub(super) fn write_receiver(
        &mut self,
        miss: Block,
        bits: Value,
        facts: Option<ReceiverFacts>,
        known_object: bool,
        check_tag: bool,
    ) -> WriteReceiver {
        let Some((facts, write_shape)) = facts.and_then(|facts| Some((facts, facts.write_shape?)))
        else {
            return WriteReceiver::emit(self.builder, miss, bits, known_object, check_tag);
        };
        let known = self.builder.use_var(write_shape);
        let ready = self.reuse_storage(known, facts.data, bits);
        let fresh = WriteReceiver::emit(self.builder, miss, bits, known_object, check_tag);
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

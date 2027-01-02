//! Emits one bytecode operation.

use super::*;

impl Emitter<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn operation(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
    ) -> (bool, bool) {
        self.operation_with_next(
            frame,
            op_index,
            op,
            callers,
            check_preemption,
            loop_site,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn operation_with_next(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
        next_override: Option<Block>,
    ) -> (bool, bool) {
        self.operation_with_overrides(
            frame,
            op_index,
            op,
            callers,
            check_preemption,
            loop_site,
            next_override,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn operation_with_overrides(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        callers: &[&Snapshot],
        check_preemption: bool,
        loop_site: Option<&runtime::loops::Site>,
        next_override: Option<Block>,
        miss_override: Option<Block>,
    ) -> (bool, bool) {
        use Step as S;
        // The cold block owns the pre-bytecode register and operand map. All
        // guards precede their effects, so a successful write is never replayed.
        // Inside an inlined pure constructor, any guard miss rewinds directly
        // to the enclosing `Step::Construct` miss block.
        let miss = miss_override
            .or(frame.construct_miss)
            .unwrap_or_else(|| frame.misses[&op.pc]);
        if !frame.can_return[op_index] {
            self.builder.ins().jump(miss, &[]);
            return (false, false);
        }
        if check_preemption {
            self.emit_preemption_check(miss);
        }
        if let Some(site) = loop_site {
            self.emit_loop_site(frame, site, callers);
        }
        let reg =
            |operand: crate::vm::opcode::RegisterOperand| frame.registers[usize::from(operand)];
        let reg_ty =
            |operand: crate::vm::opcode::RegisterOperand| frame.reg_type(op_index, operand);
        let mut next = next_override.or_else(|| frame.blocks.get(&op.next).copied());
        let mut skip_result_reset = false;
        if frame.construct_miss.is_none() {
            self.field_rep_dirty = FieldRepDirty::None;
            self.const_deps_dirty = false;
        }
        match op.step {
            S::This(dst) => {
                let this = frame.input(self.builder, 0).expect("this input");
                let known_object = frame.input_types.first().is_some_and(|ty| ty.is_object())
                    || frame.input_virtuals.first().is_some_and(Option::is_some);
                if frame.staged_init.is_none() && !frame.function.code().strict() && !known_object {
                    if let Some(checked_var) = frame.this_checked {
                        let checked = self.builder.use_var(checked_var);
                        let ok = self.builder.create_block();
                        let verify = self.builder.create_block();
                        self.builder.set_cold_block(verify);
                        self.builder.ins().brif(checked, ok, &[], verify, &[]);
                        self.builder.switch_to_block(verify);
                        let tag = self.tag(this.bits);
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        let pass = self.builder.create_block();
                        self.builder.set_cold_block(pass);
                        self.builder.ins().brif(invalid, miss, &[], pass, &[]);
                        self.builder.switch_to_block(pass);
                        let one = self.word(1);
                        self.builder.def_var(checked_var, one);
                        self.builder.ins().jump(ok, &[]);
                        self.builder.switch_to_block(ok);
                    } else {
                        let tag = self.tag(this.bits);
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        self.check(invalid, miss);
                    }
                }
                reg(dst).set_pair(self.builder, this);
            }
            S::LexicalThis(dst) => {
                let value = self.emit_lexical_this(frame, miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::Argument(dst, index) => {
                let value = frame
                    .input(self.builder, index + 2)
                    .unwrap_or_else(|| self.immediate(JsValue::undefined().jit_bits()));
                reg(dst).set_pair(self.builder, value);
            }
            S::Accumulator(src) => {
                let value = reg(src).get_pair(self.builder);
                frame.accumulator.set(self.builder, value);
            }
            S::FromAccumulator(dst) => {
                let value = frame.accumulator.get(self.builder);
                reg(dst).set_pair(self.builder, value);
            }
            S::Push(src) => {
                let value = reg(src).get_pair(self.builder);
                frame.operands[op.depth].set(self.builder, value);
            }
            S::Pop(Some(dst)) => {
                let value = frame.operands[op.depth - 1].get(self.builder);
                reg(dst).set_pair(self.builder, value);
            }
            S::Pop(None) | S::PopBinding | S::CheckReturn => {}
            S::Load(dst, src, index) => {
                if frame.selected.accessor_boundaries.contains(&op.pc) && callers.is_empty() {
                    let receiver = reg(src).get_pair(self.builder);
                    if let Some(method) = frame.methods.get(&op.pc) {
                        let no_target = self.word(0);
                        self.builder.def_var(method.selector, no_target);
                        method.all_paths_selected.set(false);
                        method.verified_ordinary_writes.set(false);
                    }
                    let value =
                        self.runtime_property_get(frame, op_index, op, dst, receiver, index, miss);
                    self.known_arrays.clear();
                    self.private_slot_cache.clear();
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let src_class = frame.classes.register(op_index, src);
                    if frame.virtual_args_of(src_class).is_some() {
                        debug_assert_eq!(
                            frame.function.code().ic[index].name,
                            StaticJsStrings::LENGTH
                        );
                        let argc = frame.inputs.len().saturating_sub(2) as i32;
                        reg(dst).set_const(self.builder, JsValue::new(argc).jit_bits());
                    } else if let Some(va) = frame.virtual_array_of(src_class) {
                        let name = &frame.function.code().ic[index].name;
                        if *name == StaticJsStrings::LENGTH {
                            let len = self.builder.use_var(va.len);
                            let len32 = self.builder.ins().ireduce(types::I32, len);
                            let pair = self.integer_value(len32);
                            reg(dst).set_pair(self.builder, pair);
                        } else {
                            let array_shape_addr = frame
                                .function
                                .realm
                                .intrinsics()
                                .templates()
                                .array()
                                .shape()
                                .jit_raw_shape(false);
                            let method = frame.methods.get(&op.pc);
                            let value = self.load_virtual_inherited_for_shape(
                                frame.function,
                                index,
                                array_shape_addr,
                                method,
                                miss,
                            );
                            reg(dst).set_pair(self.builder, value);
                        }
                    } else if let Some(vobj) = frame.virtual_of(src_class) {
                        let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                        if let Some(layout) = &vobj.states {
                            let mask = frame
                                .virtual_op_states
                                .get(&(op_index, src_class))
                                .copied()
                                .expect("growing virtual load must have state mask");
                            let own_guaranteed = mask != 0
                                && (0..layout.state_keys.len()).all(|s| {
                                    (mask & (1u32 << s)) == 0 || layout.state_keys[s].contains(&key)
                                });
                            if own_guaranteed
                                && let Some(slot_idx) = vobj.slot_of(&key)
                                && let FieldSlot::F64(var) = vobj.fields.borrow()[slot_idx]
                            {
                                if let Some(method) = frame.methods.get(&op.pc) {
                                    let no_target = self.word(0);
                                    self.builder.def_var(method.selector, no_target);
                                }
                                let value = self.builder.use_var(var);
                                reg(dst).set_f64(self.builder, value);
                            } else {
                                let value = self.load_growing_virtual(
                                    frame, op_index, op.pc, index, src_class, vobj, layout, &key,
                                    miss,
                                );
                                reg(dst).set_pair(self.builder, value);
                            }
                        } else if let Some(slot_idx) = vobj.slot_of(&key) {
                            if vobj
                                .deferred_array
                                .as_ref()
                                .is_some_and(|da| da.field_idx == slot_idx)
                            {
                                let undefined = self.immediate(JsValue::undefined().jit_bits());
                                reg(dst).set_pair(self.builder, undefined);
                            } else {
                                if vobj
                                    .deferred
                                    .as_ref()
                                    .is_some_and(|d| d.field_idx == slot_idx)
                                {
                                    self.ensure_deferred_materialized(vobj, miss);
                                }
                                let field = vobj.fields.borrow()[slot_idx];
                                match field {
                                    FieldSlot::Boxed(slot) => {
                                        let value = slot.get(self.builder);
                                        reg(dst).set_pair(self.builder, value);
                                    }
                                    FieldSlot::F64(var) => {
                                        let value = self.builder.use_var(var);
                                        reg(dst).set_f64(self.builder, value);
                                    }
                                }
                            }
                        } else {
                            let method = frame.methods.get(&op.pc);
                            let value = self.load_virtual_inherited_for_shape(
                                frame.function,
                                index,
                                vobj.final_shape_addr,
                                method,
                                miss,
                            );
                            reg(dst).set_pair(self.builder, value);
                        }
                    } else if let Some((const_obj, access, const_val)) = {
                        let const_obj = (src_class != 0)
                            .then(|| frame.const_objects.borrow().get(&src_class).cloned())
                            .flatten();
                        const_obj.and_then(|obj| {
                            let name = &frame.function.code().ic[index].name;
                            if self.self_stored_names.contains(name) {
                                return None;
                            }
                            let key: PropertyKey = name.clone().into();
                            let (access, const_val) =
                                frame.function.const_object_slot(&obj, &key)?;
                            if self
                                .skip_const_globals
                                .contains(&(access.object, access.field.index))
                                || matches!(
                                    &self.self_written_globals,
                                    WrittenGlobals::Slots(slots)
                                        if slots.contains(&(access.object, access.field.index))
                                )
                            {
                                return None;
                            }
                            Some((obj, access, const_val))
                        })
                    } {
                        let receiver = reg(src).get_pair(self.builder);
                        let method = frame.methods.get(&op.pc);
                        let const_ty = match &const_val {
                            ConstSlotValue::Primitive(bits) => Some(KnownType::Const(*bits)),
                            ConstSlotValue::Snapshot(val) => {
                                if val.is_object() {
                                    Some(KnownType::Object)
                                } else if val.is_string() {
                                    Some(KnownType::String)
                                } else {
                                    None
                                }
                            }
                        };
                        let (value, next_const_obj) = self.load_const_property(
                            frame.function,
                            op.pc,
                            index,
                            receiver,
                            &const_obj,
                            access,
                            const_val,
                            method,
                            miss,
                        );
                        reg(dst).set_pair(self.builder, value);
                        let dst_class = frame.classes.result(op_index, 0);
                        if dst_class != 0 {
                            if let Some(next_obj) = next_const_obj {
                                frame.const_objects.borrow_mut().insert(dst_class, next_obj);
                            }
                            if let Some(const_ty) = const_ty {
                                frame.const_types.borrow_mut().insert(dst_class, const_ty);
                            }
                        }
                    } else {
                        let method = frame.methods.get(&op.pc);
                        let no_acc_boundary = frame.selected.accessor_boundaries.is_empty();
                        let transient = no_acc_boundary
                            && (frame.function.plan.transient_loads.contains(&op.pc)
                                || (frame.staged_init.is_none()
                                    && frame.virtuals.is_empty()
                                    && frame.function.plan.store_transient_loads.contains(&op.pc)));
                        let transient_shared =
                            transient || frame.transient_shared_loads.contains(&op.pc);
                        let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                        let name = &frame.function.code().ic[index].name;
                        let src_alias = self.alias_for_class(frame, src_class);
                        let cached_hit =
                            if method.is_none() && src_alias != 0 && !self.slot_cache.is_empty() {
                                self.slot_cache.get(&(src_alias, name.clone())).copied()
                            } else {
                                None
                            };
                        let is_unboxed_primitive = matches!(
                            reg(dst),
                            RegSlot::I32(_) | RegSlot::F64(_) | RegSlot::Bool(_)
                        );
                        let dst_class = frame.classes.result(op_index, 0);
                        let dst_facts = frame.class_facts.get(&dst_class).copied();
                        if let Some(cached) = cached_hit {
                            let direct_ok = is_unboxed_primitive
                                || cached.non_owning
                                || (cached.object_or_null && (self.no_gc || no_gc_object))
                                || match cached.kind {
                                    SlotCacheKind::Rooted => true,
                                    SlotCacheKind::NoGcObject => no_gc_object,
                                    SlotCacheKind::TransientShared => transient || transient_shared,
                                    SlotCacheKind::Transient => transient,
                                };
                            let dst_alias = if cached.dst_alias != 0 {
                                if dst_class != 0 {
                                    frame
                                        .class_aliases
                                        .borrow_mut()
                                        .insert(dst_class, cached.dst_alias);
                                }
                                cached.dst_alias
                            } else {
                                self.alias_for_class(frame, dst_class)
                            };
                            let next_source_facts = match (cached.source_facts, dst_facts) {
                                (Some(src_f), Some(dst_f)) => {
                                    self.copy_receiver_facts(src_f, dst_f);
                                    debug_assert!(
                                        frame
                                            .result_resets
                                            .get(&op.pc)
                                            .is_none_or(|v| v.len() <= 1)
                                    );
                                    skip_result_reset = true;
                                    if src_f.write_shape.is_none() && dst_f.write_shape.is_some() {
                                        Some(dst_f)
                                    } else {
                                        Some(src_f)
                                    }
                                }
                                (None, Some(dst_f)) => Some(dst_f),
                                (existing, None) => existing,
                            };
                            if direct_ok {
                                reg(dst).set_pair(self.builder, cached.value);
                                let upgrade_facts = match (cached.source_facts, next_source_facts) {
                                    (None, Some(_)) => true,
                                    (Some(old_f), Some(new_f)) => {
                                        old_f.write_shape.is_none() && new_f.write_shape.is_some()
                                    }
                                    _ => false,
                                };
                                if (upgrade_facts || (cached.dst_alias == 0 && dst_alias != 0))
                                    && let Some(entry) =
                                        self.slot_cache.get_mut(&(src_alias, name.clone()))
                                {
                                    if upgrade_facts {
                                        entry.source_facts = next_source_facts;
                                    }
                                    if entry.dst_alias == 0 {
                                        entry.dst_alias = dst_alias;
                                    }
                                }
                            } else {
                                let upgrade_no_gc = no_gc_object && !self.no_gc;
                                let upgraded =
                                    self.retain_cached_pair(cached.value, upgrade_no_gc, miss);
                                reg(dst).set_pair(self.builder, upgraded);
                                let upgraded_kind =
                                    if upgrade_no_gc && !cached.non_owning && !is_unboxed_primitive
                                    {
                                        SlotCacheKind::NoGcObject
                                    } else {
                                        SlotCacheKind::Rooted
                                    };
                                let upgraded_entry = CachedSlot {
                                    value: upgraded,
                                    kind: upgraded_kind,
                                    is_index_or_length: cached.is_index_or_length,
                                    source_facts: next_source_facts,
                                    non_owning: cached.non_owning || is_unboxed_primitive,
                                    object_or_null: cached.object_or_null,
                                    dst_alias,
                                };
                                self.slot_cache
                                    .insert((src_alias, name.clone()), upgraded_entry);
                            }
                        } else {
                            let receiver = reg(src).get_pair(self.builder);
                            let facts = frame.receivers.get(&op.pc).copied();
                            let (value, load_non_owning, load_object_or_null) = self.load(
                                frame.function,
                                Some(op.pc),
                                index,
                                receiver,
                                reg_ty(src),
                                method,
                                facts,
                                transient || is_unboxed_primitive,
                                transient_shared,
                                no_gc_object,
                                miss,
                            );
                            let dst_non_owning = is_unboxed_primitive || load_non_owning;
                            reg(dst).set_pair(self.builder, value);
                            if src_alias != 0 && method.is_none_or(|m| !m.has_elided()) {
                                let (cached_value, kind) = if dst_non_owning {
                                    (value, SlotCacheKind::Rooted)
                                } else if !transient && !transient_shared {
                                    (
                                        value,
                                        if no_gc_object && !self.no_gc {
                                            SlotCacheKind::NoGcObject
                                        } else {
                                            SlotCacheKind::Rooted
                                        },
                                    )
                                } else if !transient && transient_shared {
                                    (value, SlotCacheKind::TransientShared)
                                } else {
                                    let ic = &frame.function.code().ic[index];
                                    let own_only_shared = method.is_none()
                                        && frame.function.string_prototype_slot(index).is_none()
                                        && !ic.has_observed_inherited()
                                        && ic.native_inherited_slots().is_empty()
                                        && !ic.native_own_snapshots().is_empty();
                                    (
                                        value,
                                        if own_only_shared {
                                            SlotCacheKind::TransientShared
                                        } else {
                                            SlotCacheKind::Transient
                                        },
                                    )
                                };
                                let is_index_or_length = *name == StaticJsStrings::LENGTH
                                    || matches!(
                                        PropertyKey::from(name.clone()),
                                        PropertyKey::Index(_)
                                    );
                                let dst_alias = self.alias_for_class(frame, dst_class);
                                self.slot_cache.insert(
                                    (src_alias, name.clone()),
                                    CachedSlot {
                                        value: cached_value,
                                        kind,
                                        is_index_or_length,
                                        source_facts: dst_facts,
                                        non_owning: dst_non_owning,
                                        object_or_null: load_object_or_null,
                                        dst_alias,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            S::Length(dst, src, index) => {
                let src_class = frame.classes.register(op_index, src);
                if frame.virtual_args_of(src_class).is_some() {
                    let argc = frame.inputs.len().saturating_sub(2) as i32;
                    reg(dst).set_const(self.builder, JsValue::new(argc).jit_bits());
                } else if let Some(va) = frame.virtual_array_of(src_class) {
                    let len = self.builder.use_var(va.len);
                    let len32 = self.builder.ins().ireduce(types::I32, len);
                    let pair = self.integer_value(len32);
                    reg(dst).set_pair(self.builder, pair);
                } else {
                    let speculate_i32 = is_speculative_length_i32(
                        self.allow_speculate_ic,
                        &self.ic_fallback_sites,
                        frame.function,
                        op.pc,
                        index,
                    );
                    let src_alias = self.alias_for_class(frame, src_class);
                    if src_alias != 0
                        && let Some(ref mut recorded) = self.recording_length_aliases
                    {
                        recorded.insert(src_alias);
                    }
                    let cached_len = if src_alias != 0 && !self.slot_cache.is_empty() {
                        self.slot_cache
                            .get(&(src_alias, StaticJsStrings::LENGTH))
                            .copied()
                            .filter(|entry| {
                                (entry.kind == SlotCacheKind::Rooted || entry.non_owning)
                                    && (!speculate_i32
                                        || self
                                            .value_knowledge
                                            .int32
                                            .contains_key(&entry.value.bits))
                            })
                    } else {
                        None
                    };
                    if let Some(cached) = cached_len {
                        reg(dst).set_pair(self.builder, cached.value);
                    } else {
                        let receiver = reg(src).get_pair(self.builder);
                        let src_ty = reg_ty(src);
                        let array_shape_inline = frame
                            .function
                            .realm
                            .intrinsics()
                            .templates()
                            .array()
                            .shape()
                            .jit_raw_shape(true);
                        let known_inline_array =
                            src_ty.as_object_shape() == Some(array_shape_inline);
                        let known_array = (src_alias != 0)
                            .then(|| self.known_arrays.get(&src_alias).copied())
                            .flatten()
                            .or(known_inline_array.then_some(KnownArray::Static));
                        let record_var = (src_alias != 0 && known_array.is_none())
                            .then(|| self.builder.declare_var(types::I8));
                        let value = self.load_length(
                            frame.function,
                            op.pc,
                            index,
                            receiver,
                            self.is_known_object(src_ty, receiver.bits),
                            known_array,
                            known_inline_array,
                            record_var,
                            speculate_i32,
                            miss,
                        );
                        if let Some(var) = record_var {
                            self.known_arrays
                                .insert(src_alias, KnownArray::Guarded(var));
                        } else if known_inline_array && src_alias != 0 {
                            self.known_arrays
                                .entry(src_alias)
                                .or_insert(KnownArray::Static);
                        }
                        reg(dst).set_pair(self.builder, value);
                        if src_alias != 0 {
                            let dst_class = frame.classes.result(op_index, 0);
                            let dst_alias = self.alias_for_class(frame, dst_class);
                            self.slot_cache.insert(
                                (src_alias, StaticJsStrings::LENGTH),
                                CachedSlot {
                                    value,
                                    kind: SlotCacheKind::Rooted,
                                    is_index_or_length: true,
                                    source_facts: None,
                                    non_owning: true,
                                    object_or_null: false,
                                    dst_alias,
                                },
                            );
                        }
                    }
                }
            }
            S::Store(target, src, index) => {
                if frame.selected.accessor_boundaries.contains(&op.pc) && callers.is_empty() {
                    let target_pair = reg(target).get_pair(self.builder);
                    let src_pair = reg(src).get_pair(self.builder);
                    self.runtime_property_set(
                        frame,
                        op_index,
                        op,
                        target_pair,
                        src_pair,
                        index,
                        miss,
                    );
                    self.known_arrays.clear();
                    self.private_slot_cache.clear();
                } else if let Some((pc_to_slot, slots)) = frame.staged_init {
                    let ctor_slot = pc_to_slot[&op.pc];
                    if frame
                        .staged_deferred
                        .is_some_and(|(_, _, def_ctor_slot, _)| def_ctor_slot == ctor_slot)
                        || frame
                            .staged_deferred_array
                            .is_some_and(|(_, def_ctor_slot, _, _)| def_ctor_slot == ctor_slot)
                    {
                        // Deferred child was staged directly into `def.fields` with `active = 1`.
                        self.staged_init_all_primitive = false;
                        if let Some(slot_ty) = self.staged_init_types.get_mut(ctor_slot) {
                            *slot_ty = slot_ty.join(KnownType::Object);
                        }
                    } else {
                        match slots[ctor_slot] {
                            FieldSlot::Boxed(slot) => {
                                let ty = reg_ty(src);
                                if !ty.is_non_owning() {
                                    self.staged_init_all_primitive = false;
                                }
                                if let Some(slot_ty) = self.staged_init_types.get_mut(ctor_slot) {
                                    *slot_ty = slot_ty.join(ty);
                                }
                                let pair = reg(src).get_pair(self.builder);
                                slot.set(self.builder, pair);
                            }
                            FieldSlot::F64(var) => {
                                if let Some(slot_ty) = self.staged_init_types.get_mut(ctor_slot) {
                                    *slot_ty = slot_ty.join(KnownType::Float);
                                }
                                let value = self.read_f64(reg(src), reg_ty(src), miss);
                                self.builder.def_var(var, value);
                            }
                        }
                    }
                } else if let Some(vobj) = {
                    let target_class = frame.classes.register(op_index, target);
                    frame.virtual_of(target_class).map(|v| (target_class, v))
                } {
                    let (target_class, vobj) = vobj;
                    let key: PropertyKey = frame.function.code().ic[index].name.clone().into();
                    let slot_idx = vobj
                        .slot_of(&key)
                        .expect("escape analysis verified virtual own-property store");
                    if let Some(ref def) = vobj.deferred
                        && def.field_idx == slot_idx
                    {
                        let zero = self.builder.ins().iconst(types::I8, 0);
                        self.builder.def_var(def.active, zero);
                        let undef = self.immediate(JsValue::undefined().jit_bits());
                        for slot in def.fields.iter() {
                            slot.set(self.builder, undef);
                        }
                    }
                    let field = vobj.fields.borrow()[slot_idx];
                    match field {
                        FieldSlot::Boxed(slot) => {
                            let pair = reg(src).get_pair(self.builder);
                            slot.set(self.builder, pair);
                        }
                        FieldSlot::F64(var) => {
                            let value = self.read_f64(reg(src), reg_ty(src), miss);
                            self.builder.def_var(var, value);
                        }
                    }
                    if let Some(layout) = &vobj.states {
                        let mask = frame
                            .virtual_op_states
                            .get(&(op_index, target_class))
                            .copied()
                            .expect("growing virtual store must have state mask");
                        let mut transitions: Vec<(usize, usize)> = Vec::new();
                        let mut bits = mask;
                        while bits != 0 {
                            let old_s = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let new_s = if layout.state_keys[old_s].contains(&key) {
                                old_s
                            } else {
                                let mut next_keys = layout.state_keys[old_s].to_vec();
                                next_keys.push(key.clone());
                                layout
                                    .state_keys
                                    .iter()
                                    .position(|ks| ks.as_ref() == next_keys.as_slice())
                                    .expect("growing virtual transition state must exist")
                            };
                            transitions.push((old_s, new_s));
                        }
                        if transitions.iter().any(|&(old_s, new_s)| old_s != new_s) {
                            let first_new = transitions[0].1;
                            if transitions.iter().all(|&(_, new_s)| new_s == first_new) {
                                let c = self.builder.ins().iconst(types::I32, first_new as i64);
                                self.builder.def_var(layout.state_var, c);
                            } else {
                                let cur = self.builder.use_var(layout.state_var);
                                let mut next_state = cur;
                                for (old_s, new_s) in transitions {
                                    if old_s != new_s {
                                        let is_old = self.builder.ins().icmp_imm(
                                            IntCC::Equal,
                                            cur,
                                            old_s as i64,
                                        );
                                        let new_val =
                                            self.builder.ins().iconst(types::I32, new_s as i64);
                                        next_state =
                                            self.builder.ins().select(is_old, new_val, next_state);
                                    }
                                }
                                self.builder.def_var(layout.state_var, next_state);
                            }
                        }
                    }
                } else {
                    let target_class = frame.classes.register(op_index, target);
                    let target_alias = self.alias_for_class(frame, target_class);
                    let target_ty = reg_ty(target);
                    let target = reg(target).get_pair(self.builder);
                    let src_ty = reg_ty(src);
                    let src_non_owning = src_ty.is_non_owning();
                    let src_kind = WriteSrcKind::from_reg_type(src_ty);
                    let src_rooted = src_non_owning
                        || Self::is_statically_rooted(frame, op_index, src, callers.is_empty());
                    let src_pair = reg(src).get_pair(self.builder);
                    let facts = frame.receivers.get(&op.pc).copied();
                    let speculate_ic = self.allow_speculate_ic
                        && is_speculative_store_ic(
                            &self.ic_fallback_sites,
                            frame.function,
                            op.pc,
                            index,
                        );
                    let name = &frame.function.code().ic[index].name;
                    let prev_non_owning = target_alias != 0
                        && self
                            .slot_cache
                            .get(&(target_alias, name.clone()))
                            .is_some_and(|entry| entry.non_owning);
                    let stored_slot = self.store(
                        frame.function,
                        op.pc,
                        index,
                        target,
                        target_ty,
                        src_pair,
                        src_ty,
                        src_kind,
                        prev_non_owning,
                        facts,
                        miss,
                    );
                    self.slot_cache_mutated.record_key(name);
                    if !speculate_ic {
                        self.slot_cache_allocated = true;
                    }
                    if *name == PROTOTYPE {
                        self.clobber_local_instanceof_valid();
                    }
                    let is_len = *name == StaticJsStrings::LENGTH
                        || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                    if is_len {
                        self.downgrade_hoisted_dense_arrays();
                    }
                    self.slot_cache.retain(|(_, entry_name), entry| {
                        entry_name != name
                            && (entry.kind == SlotCacheKind::Rooted
                                || entry.non_owning
                                || (speculate_ic
                                    && matches!(
                                        entry.kind,
                                        SlotCacheKind::TransientShared | SlotCacheKind::NoGcObject
                                    )))
                            && (!is_len || !entry.is_index_or_length)
                    });
                    if target_alias != 0 && (src_rooted || stored_slot) {
                        let kind = if src_rooted {
                            SlotCacheKind::Rooted
                        } else {
                            SlotCacheKind::TransientShared
                        };
                        let is_index_or_length = is_len
                            || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                        let src_class = frame.classes.register(op_index, src);
                        let source_facts = frame.class_facts.get(&src_class).copied();
                        let dst_alias = self.alias_for_class(frame, src_class);
                        self.slot_cache.insert(
                            (target_alias, name.clone()),
                            CachedSlot {
                                value: src_pair,
                                kind,
                                is_index_or_length,
                                source_facts,
                                non_owning: src_non_owning,
                                object_or_null: src_ty.is_object_or_null(),
                                dst_alias,
                            },
                        );
                    }
                }
            }
            S::EmptyObject(dst) => {
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let value = if let Some(keys) = frame.function.plan.literals.get(&op.pc) {
                    let meta = Box::new(ObjectLiteralMeta::new(keys.clone()));
                    let entry = meta.get_or_init(frame.function);
                    let lit_shape = entry.and_then(|(shape, _)| {
                        // DefineOwnProperty stores arbitrary values directly. Widen
                        // before emitting an allocation that skips the Rust helpers.
                        for idx in 0..keys.len() {
                            shape.observe_slot_any(idx as u32);
                        }
                        shape.with_shared(Clone::clone)
                    });
                    let meta_ptr = self.word(std::ptr::from_ref(&*meta) as usize);
                    #[cfg(not(feature = "trace"))]
                    let inlined = if keys.len() <= 8 {
                        entry.and_then(|(_, tpl)| tpl.as_ref()).and_then(|tpl| {
                            let undef = self.immediate(JsValue::undefined().jit_bits()).bits;
                            let vals = [undef; 8];
                            self.emit_inline_nursery_alloc(
                                tpl,
                                lit_shape.as_ref(),
                                &vals[..keys.len()],
                                true,
                                None,
                                true,
                                None,
                                |this| {
                                    this.helper(
                                        this.signatures.captured,
                                        new_object_literal as *const () as usize,
                                        &[this.activation, function, meta_ptr],
                                    )
                                },
                            )
                        })
                    } else {
                        None
                    };
                    #[cfg(feature = "trace")]
                    let inlined: Option<Value> = None;
                    self.dependencies.object_literals.push(meta);
                    let bits = inlined.unwrap_or_else(|| {
                        self.helper(
                            self.signatures.captured,
                            new_object_literal as *const () as usize,
                            &[self.activation, function, meta_ptr],
                        )
                    });
                    self.require_nonzero(bits, miss);
                    self.mark_field_rep_dirty_shape(lit_shape);
                    Pair { bits }
                } else {
                    let owner = self.helper(
                        self.signatures.clone,
                        new_empty_object as *const () as usize,
                        &[self.activation, function],
                    );
                    self.require_nonzero(owner, miss);
                    self.root_value(owner)
                };
                self.invalidate_slot_cache_gc();
                reg(dst).set_pair(self.builder, value);
            }
            S::DefineOwnProperty(target, src, index) => {
                let target = reg(target).get_pair(self.builder);
                let src_ty = reg_ty(src);
                let src_non_owning = src_ty.is_non_owning();
                let src_kind = WriteSrcKind::from_reg_type(src_ty);
                let src = reg(src).get_pair(self.builder);
                if let Some(&slot) = frame.function.plan.literal_slots.get(&op.pc) {
                    // The literal's object has its final shape and no other
                    // code has seen it, so the slot exists and holds
                    // `undefined`.
                    let data = verified_storage_data(self.builder, target.bits);
                    let slot = self
                        .builder
                        .ins()
                        .iadd_imm(data, i64::from(slot) * size_of::<u64>() as i64);
                    if src_non_owning {
                        self.builder
                            .ins()
                            .store(MemFlags::trusted(), src.bits, slot, 0);
                    } else {
                        let owner = self
                            .builder
                            .ins()
                            .band_imm(target.bits, JsValue::JIT_POINTER_MASK as i64);
                        let done = self.builder.create_block();
                        self.emit_write_object_slot_at(
                            owner,
                            slot,
                            0,
                            src,
                            src_kind,
                            PrevSlotKind::NonOwning,
                            done,
                        );
                        self.builder.switch_to_block(done);
                    }
                } else {
                    let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                    let index = self.word(index);
                    let defined = self.helper(
                        self.signatures.runtime_call,
                        define_own_property as *const () as usize,
                        &[self.activation, function, index, target.bits, src.bits],
                    );
                    self.require_nonzero(defined, miss);
                    self.clobber_global_values();
                    self.invalidate_slot_cache_all();
                }
            }
            S::NewArray(dst) => {
                if let Some((arr_pc, _, None, va)) = frame.staged_deferred_array
                    && op.pc == arr_pc
                {
                    self.init_virtual_array(va);
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    reg(dst).set_pair(self.builder, undefined);
                } else if let Some(&(va, None)) = frame.virtual_array_creations.get(&op.pc) {
                    self.init_virtual_array(va);
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    reg(dst).set_pair(self.builder, undefined);
                } else {
                    let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                    let owner = self.helper(
                        self.signatures.clone,
                        new_array as *const () as usize,
                        &[self.activation, function],
                    );
                    self.require_nonzero(owner, miss);
                    self.invalidate_slot_cache_gc();
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                    let dst_alias = self.alias_for_class(frame, frame.classes.result(op_index, 0));
                    if dst_alias != 0 {
                        self.known_arrays.insert(dst_alias, KnownArray::Static);
                    }
                }
            }
            S::NewI32Array(dst, array_index, (tmp, last_val)) => {
                let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                let index = self.word(array_index);
                let owner = self.helper(
                    self.signatures.construct_receiver,
                    new_i32_array as *const () as usize,
                    &[self.activation, function, index],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
                let dst_alias = self.alias_for_class(frame, frame.classes.result(op_index, 0));
                if dst_alias != 0 {
                    self.known_arrays.insert(dst_alias, KnownArray::Static);
                }
                let last_bits = JsValue::new(last_val).jit_bits();
                reg(tmp).set_const(self.builder, last_bits);
            }
            S::CoerceToString(dst, src) => {
                let input = reg(src).get_pair(self.builder);
                // Forward stable owners like arguments and literals. A borrowed
                // property can be overwritten by a later substitution.
                let value = if Self::is_statically_rooted(frame, op_index, src, callers.is_empty())
                {
                    self.primitive_string::<false>(input, miss)
                } else {
                    self.primitive_string::<true>(input, miss)
                };
                reg(dst).set_pair(self.builder, value);
            }
            S::ConcatRange(dst, first, last) => {
                let inputs = &frame.registers[usize::from(first)..=usize::from(last)];
                let values = self.spill_borrowed_values(inputs, RegSlot::get_pair);
                let count = self.word(inputs.len());
                let owner = self.helper(
                    self.signatures.construct_receiver,
                    concat_string_range as *const () as usize,
                    &[self.activation, values, count],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
            }
            S::Concat3(dst, a, b, third) => {
                let first = reg(a).get_pair(self.builder);
                let second = reg(b).get_pair(self.builder);
                let (third_pair, lit_dst) = match third {
                    ConcatThird::Register(c) => (reg(c).get_pair(self.builder), None),
                    ConcatThird::Literal(c, lit_idx) => {
                        let literal = &frame.function.literals[&lit_idx];
                        let bits = if let Some(name_idx) = type_name_index(literal) {
                            let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                            // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                            // which remains pinned and GC-traced for the tier's lifetime.
                            let bits =
                                unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                            self.word(bits)
                        } else {
                            self.word(literal.jit_bits() as usize)
                        };
                        (Pair { bits }, Some(c))
                    }
                };
                let owner = self.helper(
                    self.signatures.read,
                    concat_strings_3 as *const () as usize,
                    &[self.activation, first.bits, second.bits, third_pair.bits],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                let value = self.root_value(owner);
                reg(dst).set_pair(self.builder, value);
                if let Some(c) = lit_dst
                    && u32::from(c) != u32::from(dst)
                {
                    reg(c).set_pair(self.builder, third_pair);
                }
            }
            S::PushArray(src, array) => {
                let array = reg(array).get_pair(self.builder);
                let src = reg(src).get_pair(self.builder);
                let pushed = self.helper(
                    self.signatures.push_array,
                    push_array as *const () as usize,
                    &[array.bits, src.bits],
                );
                self.require_nonzero(pushed, miss);
                self.slot_cache_mutated.record_index_or_length();
                self.slot_cache_allocated = true;
                self.downgrade_hoisted_dense_arrays();
                self.slot_cache.retain(|_, entry| {
                    entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                });
            }
            S::LoadIndexed(dst, object, index, ic_index) => {
                let obj_class = frame.classes.register(op_index, object);
                if frame.virtual_args_of(obj_class).is_some() {
                    let idx_ty = reg_ty(index);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let value = self.load_virtual_argument(frame, index, miss);
                    reg(dst).set_pair(self.builder, value);
                } else if let Some(va) = frame.virtual_array_of(obj_class) {
                    let idx_ty = reg_ty(index);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                    let value = self.emit_load_indexed_virtual(va, index, no_gc_object, miss);
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let obj_alias = self.alias_for_class(frame, obj_class);
                    let obj_ty = reg_ty(object);
                    let array_shape_inline = frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .jit_raw_shape(true);
                    let known_inline_array = obj_ty.as_object_shape() == Some(array_shape_inline);
                    let known_array = (obj_alias != 0)
                        .then(|| self.known_arrays.get(&obj_alias).copied())
                        .flatten()
                        .or(known_inline_array.then_some(KnownArray::Static));
                    let record_var = (obj_alias != 0 && known_array.is_none())
                        .then(|| self.builder.declare_var(types::I8));
                    let idx_ty = reg_ty(index);
                    let idx_alias =
                        self.alias_for_class(frame, frame.classes.register(op_index, index));
                    let object = reg(object).get_pair(self.builder);
                    let value = if idx_ty.is_string() {
                        let key_pair = reg(index).get_pair(self.builder);
                        let out = self.call_result.values(self.builder, 1);
                        let ok = self.helper(
                            self.signatures.array_pop,
                            read_property_by_string as *const () as usize,
                            &[self.activation, object.bits, key_pair.bits, out],
                        );
                        self.require_nonzero(ok, miss);
                        Pair::load(self.builder, out, 0)
                    } else if !idx_ty.is_int32()
                        && !idx_ty.is_number()
                        && !matches!(reg(index), RegSlot::I32(_) | RegSlot::F64(_))
                    {
                        let key_pair = reg(index).get_pair(self.builder);
                        let key_tag = self.tag(key_pair.bits);
                        let is_str = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            key_tag,
                            jit_tag(JsValue::JIT_STRING_TAG),
                        );
                        let str_block = self.builder.create_block();
                        let num_block = self.builder.create_block();
                        let joined = self.builder.create_block();
                        self.builder.append_block_param(joined, WORD);
                        self.builder
                            .ins()
                            .brif(is_str, str_block, &[], num_block, &[]);

                        self.builder.switch_to_block(str_block);
                        if let Some(var) = record_var {
                            let zero = self.builder.ins().iconst(types::I8, 0);
                            self.builder.def_var(var, zero);
                        }
                        let out = self.call_result.values(self.builder, 1);
                        let ok = self.helper(
                            self.signatures.array_pop,
                            read_property_by_string as *const () as usize,
                            &[self.activation, object.bits, key_pair.bits, out],
                        );
                        self.require_nonzero(ok, miss);
                        let str_val = Pair::load(self.builder, out, 0);
                        self.builder.ins().jump(joined, &[str_val.bits.into()]);

                        self.builder.switch_to_block(num_block);
                        let index_val = self.read_exact_index(reg(index), idx_ty, miss);
                        let no_acc_boundary = frame.selected.accessor_boundaries.is_empty();
                        let transient = (no_acc_boundary
                            && (frame.function.plan.transient_loads.contains(&op.pc)
                                || (frame.staged_init.is_none()
                                    && frame.virtuals.is_empty()
                                    && frame
                                        .function
                                        .plan
                                        .store_transient_loads
                                        .contains(&op.pc))))
                            || frame.transient_shared_loads.contains(&op.pc);
                        let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                        let observed_kind = frame
                            .function
                            .code()
                            .element_ic
                            .get(ic_index)
                            .and_then(crate::vm::ElementIC::indexed_kind);
                        let num_val = self.load_indexed(
                            frame,
                            obj_class,
                            op.pc,
                            object,
                            obj_ty.is_object(),
                            known_array,
                            record_var,
                            index_val,
                            idx_alias,
                            transient,
                            no_gc_object,
                            observed_kind,
                            miss,
                        );
                        self.builder.ins().jump(joined, &[num_val.bits.into()]);

                        self.builder.switch_to_block(joined);
                        Pair::block_params(self.builder, joined)
                    } else {
                        let index = self.read_exact_index(reg(index), idx_ty, miss);
                        let no_acc_boundary = frame.selected.accessor_boundaries.is_empty();
                        let transient = (no_acc_boundary
                            && (frame.function.plan.transient_loads.contains(&op.pc)
                                || (frame.staged_init.is_none()
                                    && frame.virtuals.is_empty()
                                    && frame
                                        .function
                                        .plan
                                        .store_transient_loads
                                        .contains(&op.pc))))
                            || frame.transient_shared_loads.contains(&op.pc);
                        let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                        let observed_kind = frame
                            .function
                            .code()
                            .element_ic
                            .get(ic_index)
                            .and_then(crate::vm::ElementIC::indexed_kind);
                        self.load_indexed(
                            frame,
                            obj_class,
                            op.pc,
                            object,
                            obj_ty.is_object(),
                            known_array,
                            record_var,
                            index,
                            idx_alias,
                            transient,
                            no_gc_object,
                            observed_kind,
                            miss,
                        )
                    };
                    if let Some(var) = record_var {
                        self.known_arrays
                            .insert(obj_alias, KnownArray::Guarded(var));
                    } else if known_inline_array && obj_alias != 0 {
                        self.known_arrays
                            .entry(obj_alias)
                            .or_insert(KnownArray::Static);
                    }
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::StoreIndexed(object, index, src, ic_index) => {
                let obj_class = frame.classes.register(op_index, object);
                if let Some(va) = frame.virtual_array_of(obj_class) {
                    let idx_ty = reg_ty(index);
                    let src_ty = reg_ty(src);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let val = reg(src).get_pair(self.builder);
                    self.emit_store_indexed_virtual(va, index, val, src_ty, miss);
                } else {
                    let obj_alias = self.alias_for_class(frame, obj_class);
                    let obj_ty = reg_ty(object);
                    let array_shape_inline = frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .jit_raw_shape(true);
                    let known_inline_array = obj_ty.as_object_shape() == Some(array_shape_inline);
                    let known_array = (obj_alias != 0)
                        .then(|| self.known_arrays.get(&obj_alias).copied())
                        .flatten()
                        .or(known_inline_array.then_some(KnownArray::Static));
                    let record_var = (obj_alias != 0 && known_array.is_none())
                        .then(|| self.builder.declare_var(types::I8));
                    let idx_ty = reg_ty(index);
                    let src_ty = reg_ty(src);
                    let object = reg(object).get_pair(self.builder);
                    let index = self.read_exact_index(reg(index), idx_ty, miss);
                    let observed_kind = frame
                        .function
                        .code()
                        .element_ic
                        .get(ic_index)
                        .and_then(crate::vm::ElementIC::indexed_kind);
                    self.store_indexed(
                        &frame.function.realm,
                        object,
                        obj_ty.is_object(),
                        known_array,
                        record_var,
                        index,
                        reg(src),
                        src_ty,
                        observed_kind,
                        miss,
                    );
                    if let Some(var) = record_var {
                        self.known_arrays
                            .insert(obj_alias, KnownArray::Guarded(var));
                    } else if known_inline_array && obj_alias != 0 {
                        self.known_arrays
                            .entry(obj_alias)
                            .or_insert(KnownArray::Static);
                    }
                    self.slot_cache_mutated.record_index_or_length();
                    self.slot_cache_allocated = true;
                    self.downgrade_hoisted_dense_arrays();
                    self.slot_cache.retain(|_, entry| {
                        entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                    });
                }
            }
            S::Global(dst, binding, cache) | S::CaptureGlobalLocator(Some(dst), binding, cache) => {
                let (value, const_obj) = self.load_global(frame, op.pc, binding, cache, miss);
                reg(dst).set_pair(self.builder, value);
                if let Some(obj) = const_obj {
                    let dst_class = frame.classes.result(op_index, 0);
                    if dst_class != 0 {
                        frame.const_objects.borrow_mut().insert(dst_class, obj);
                    }
                }
            }
            S::StoreGlobal(src, binding, cache) => {
                let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                let prev_non_owning =
                    cache.is_some_and(|c| self.global_slot_prev_non_owning(frame, op_index, c));
                let value = reg(src).get_pair(self.builder);
                self.store_global(
                    frame.function,
                    op.pc,
                    frame.poison_flag,
                    binding,
                    cache,
                    value,
                    src_kind,
                    prev_non_owning,
                    miss,
                );
                let spec_global_name = cache.and_then(|c| {
                    (self.allow_speculate_ic
                        && !self
                            .ic_fallback_sites
                            .contains(&(frame.function.code().debug_id, op.pc))
                        && frame.function.global_writable_slot(c).is_some())
                    .then(|| &frame.function.code().ic[c].name)
                });
                if let Some(name) = spec_global_name {
                    self.slot_cache_mutated.record_key(name);
                    if *name == PROTOTYPE {
                        self.clobber_local_instanceof_valid();
                    }
                    let is_len = *name == StaticJsStrings::LENGTH
                        || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                    if is_len {
                        self.downgrade_hoisted_dense_arrays();
                    }
                    self.slot_cache.retain(|(_, entry_name), entry| {
                        entry_name != name
                            && matches!(
                                entry.kind,
                                SlotCacheKind::Rooted
                                    | SlotCacheKind::TransientShared
                                    | SlotCacheKind::NoGcObject
                            )
                            && (!is_len || !entry.is_index_or_length)
                    });
                } else {
                    self.invalidate_slot_cache_all();
                }
            }
            S::CaptureGlobalLocator(None, _, _) => {
                if let Some(poison_flag) = frame.poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
            }
            S::StoreCapturedGlobal(src, binding) => {
                let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                let value = reg(src).get_pair(self.builder);
                match binding {
                    BindingRef::Global { ic_index } => {
                        let ic_index = ic_index as usize;
                        let prev_non_owning =
                            self.global_slot_prev_non_owning(frame, op_index, ic_index);
                        self.store_global(
                            frame.function,
                            op.pc,
                            None,
                            0,
                            Some(ic_index),
                            value,
                            src_kind,
                            prev_non_owning,
                            miss,
                        );
                        if self.allow_speculate_ic
                            && !self
                                .ic_fallback_sites
                                .contains(&(frame.function.code().debug_id, op.pc))
                            && frame.function.global_writable_slot(ic_index).is_some()
                        {
                            let name = &frame.function.code().ic[ic_index].name;
                            self.slot_cache_mutated.record_key(name);
                            if *name == PROTOTYPE {
                                self.clobber_local_instanceof_valid();
                            }
                            let is_len = *name == StaticJsStrings::LENGTH
                                || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_));
                            if is_len {
                                self.downgrade_hoisted_dense_arrays();
                            }
                            self.slot_cache.retain(|(_, entry_name), entry| {
                                entry_name != name
                                    && matches!(
                                        entry.kind,
                                        SlotCacheKind::Rooted
                                            | SlotCacheKind::TransientShared
                                            | SlotCacheKind::NoGcObject
                                    )
                                    && (!is_len || !entry.is_index_or_length)
                            });
                        } else {
                            self.invalidate_slot_cache_all();
                        }
                    }
                    BindingRef::Declarative { binding_index } => {
                        self.store_global(
                            frame.function,
                            op.pc,
                            None,
                            binding_index as usize,
                            None,
                            value,
                            src_kind,
                            false,
                            miss,
                        );
                        self.invalidate_slot_cache_all();
                    }
                    BindingRef::Captured { binding_index } => {
                        if let Some(&vc_id) = frame.selected.vclosure_binding_stores.get(&op.pc) {
                            let def = self.vclosure_defs[&vc_id];
                            if let Some(ref lazy) = frame.lazy_vm_env
                                && let Some(bidx) = def.own_binding_index
                            {
                                let mask = self.builder.use_var(lazy.init_mask);
                                let initialized = self.builder.ins().band_imm(mask, 1_i64 << bidx);
                                self.require_nonzero(initialized, miss);
                            }
                            let one = self.builder.ins().iconst(types::I8, 1);
                            self.builder.def_var(def.stored_var, one);
                        } else {
                            self.store_captured_at(
                                frame,
                                op_index,
                                binding_index as usize,
                                value,
                                src_kind,
                                miss,
                            );
                        }
                    }
                }
            }
            S::Captured(dst, binding) => {
                if let Some(&vc_id) = frame.selected.vclosure_ref_loads.get(&op.pc) {
                    let def = self.vclosure_defs[&vc_id];
                    let stored = self.builder.use_var(def.stored_var);
                    self.require_nonzero(stored, miss);
                    let placeholder = self.immediate(JsValue::undefined().jit_bits());
                    reg(dst).set_pair(self.builder, placeholder);
                } else {
                    let no_acc_boundary = frame.selected.accessor_boundaries.is_empty();
                    let transient = (no_acc_boundary
                        && (frame.function.plan.transient_loads.contains(&op.pc)
                            || (frame.staged_init.is_none()
                                && frame.virtuals.is_empty()
                                && frame.function.plan.store_transient_loads.contains(&op.pc))))
                        || frame.transient_shared_loads.contains(&op.pc);
                    let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                    let value = self.load_captured_at(
                        frame,
                        op_index,
                        binding,
                        transient,
                        no_gc_object,
                        miss,
                    );
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::StoreCaptured(src, binding) => {
                if let Some(&vc_id) = frame.selected.vclosure_binding_stores.get(&op.pc) {
                    let def = self.vclosure_defs[&vc_id];
                    if let Some(ref lazy) = frame.lazy_vm_env
                        && let Some(bidx) = def.own_binding_index
                    {
                        let mask = self.builder.use_var(lazy.init_mask);
                        let initialized = self.builder.ins().band_imm(mask, 1_i64 << bidx);
                        self.require_nonzero(initialized, miss);
                    }
                    let one = self.builder.ins().iconst(types::I8, 1);
                    self.builder.def_var(def.stored_var, one);
                } else {
                    let src_kind = WriteSrcKind::from_reg_type(reg_ty(src));
                    let value = reg(src).get_pair(self.builder);
                    self.store_captured_at(frame, op_index, binding, value, src_kind, miss);
                }
            }
            S::CaptureCapturedLocator(dst, binding) => {
                if let Some(dst) = dst {
                    if let Some(&vc_id) = frame.selected.vclosure_ref_loads.get(&op.pc) {
                        let def = self.vclosure_defs[&vc_id];
                        let stored = self.builder.use_var(def.stored_var);
                        self.require_nonzero(stored, miss);
                        let placeholder = self.immediate(JsValue::undefined().jit_bits());
                        reg(dst).set_pair(self.builder, placeholder);
                    } else {
                        let value =
                            self.load_captured_at(frame, op_index, binding, false, false, miss);
                        reg(dst).set_pair(self.builder, value);
                    }
                } else if let Some(poison_flag) = frame.poison_flag {
                    self.guard_binding_env(poison_flag, miss);
                }
            }
            S::PutLexical(src, binding) | S::DefInitVar(src, binding) => {
                if let Some(&vc_id) = frame.selected.vclosure_binding_stores.get(&op.pc) {
                    let def = self.vclosure_defs[&vc_id];
                    if let Some(ref lazy) = frame.lazy_vm_env
                        && let Some(bidx) = def.own_binding_index
                    {
                        let mask = self.builder.use_var(lazy.init_mask);
                        let next_mask = self.builder.ins().bor_imm(mask, 1_i64 << bidx);
                        self.builder.def_var(lazy.init_mask, next_mask);
                    }
                    let one = self.builder.ins().iconst(types::I8, 1);
                    self.builder.def_var(def.stored_var, one);
                } else {
                    let value = reg(src).get_pair(self.builder);
                    self.init_own_binding_at(frame, op_index, binding, value, miss);
                    if let Some(bidx) = frame
                        .function
                        .plan
                        .own_binding_index(frame.function.code(), binding)
                    {
                        for site in frame.selected.virtual_closures.values() {
                            if site.own_binding_index == Some(bidx) {
                                let def = self.vclosure_defs[&site.id];
                                let zero = self.builder.ins().iconst(types::I8, 0);
                                self.builder.def_var(def.stored_var, zero);
                            }
                        }
                    }
                }
            }
            S::DefVar(binding) => {
                self.def_var_own_binding_at(frame, op_index, binding, miss);
            }
            S::GetFunction(dst, index) => {
                if let Some(&vc_id) = frame.selected.elided_get_functions.get(&op.pc) {
                    let def = self.vclosure_defs[&vc_id];
                    let one = self.builder.ins().iconst(types::I8, 1);
                    self.builder.def_var(def.defined_var, one);
                    let placeholder = self.immediate(JsValue::undefined().jit_bits());
                    reg(dst).set_pair(self.builder, placeholder);
                } else {
                    if let Some(ref lazy) = frame.lazy_vm_env {
                        self.emit_ensure_lazy_vm_env_materialized(
                            frame,
                            lazy.may_be_materialized[op_index],
                            true,
                        );
                    }
                    let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
                    let index = self.word(index);
                    let owner = self.helper(
                        self.signatures.captured,
                        get_function as *const () as usize,
                        &[self.activation, function, index],
                    );
                    self.require_nonzero(owner, miss);
                    self.invalidate_slot_cache_gc();
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::VirtualArguments(dst, _) => {
                let placeholder = self.immediate(JsValue::undefined().jit_bits());
                reg(dst).set_pair(self.builder, placeholder);
            }
            S::Literal(dst, index) => {
                let literal = &frame.function.literals[&index];
                let bits = if let Some(name_idx) = type_name_index(literal) {
                    let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                    // SAFETY: `self.type_names` points into `Tier::type_names: Box<[JsValue; 8]>`,
                    // which remains pinned and GC-traced for the tier's lifetime.
                    let bits = unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                    self.word(bits)
                } else {
                    self.word(literal.jit_bits() as usize)
                };
                reg(dst).set_pair(self.builder, Pair { bits });
            }
            S::TypeOf(dst) => {
                const _: () = assert!(size_of::<JsValue>() == 8);
                let src_ty = reg_ty(dst);
                let fixed_idx = match src_ty.kind() {
                    KnownType::Int32 | KnownType::Float | KnownType::Number => Some(3),
                    KnownType::Bool => Some(2),
                    KnownType::String | KnownType::StaticString | KnownType::TypeName => Some(4),
                    _ => match src_ty.as_const_bits() {
                        Some(b) if b == JsValue::undefined().jit_bits() => Some(0),
                        Some(b) if b == JsValue::null().jit_bits() => Some(1),
                        _ => None,
                    },
                };
                if let Some(name_idx) = fixed_idx {
                    let owner_ptr = self.type_names + name_idx * size_of::<JsValue>();
                    let bits = unsafe { (*(owner_ptr as *const JsValue)).jit_bits() } as usize;
                    let bits = self.word(bits);
                    reg(dst).set_pair(self.builder, Pair { bits });
                } else if src_ty.is_object() {
                    let value = reg(dst).get_pair(self.builder);
                    let names = self.word(self.type_names);
                    let owner = self.helper(
                        self.signatures.clone,
                        type_of as *const () as usize,
                        &[value.bits, names],
                    );
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                } else {
                    let value = reg(dst).get_pair(self.builder);
                    let tag = self.tag(value.bits);
                    let is_object = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    let obj_block = self.builder.create_block();
                    let non_obj_block = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, WORD);
                    self.builder
                        .ins()
                        .brif(is_object, obj_block, &[], non_obj_block, &[]);

                    self.builder.switch_to_block(non_obj_block);
                    let string_tag = jit_tag(JsValue::JIT_STRING_TAG);
                    let tag_step = string_tag - jit_tag(JsValue::JIT_FIRST_POINTER_TAG);
                    let symbol_tag = string_tag + tag_step;
                    let bigint_tag = string_tag + tag_step * 2;
                    let is_str = self.builder.ins().icmp_imm(IntCC::Equal, tag, string_tag);
                    let is_bool = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        jit_tag(JsValue::from(false).jit_bits()),
                    );
                    let is_nullish = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        jit_tag(JsValue::JIT_NULLISH_TAG),
                    );
                    let is_undef = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        value.bits,
                        JsValue::undefined().jit_bits() as i64,
                    );
                    let is_sym = self.builder.ins().icmp_imm(IntCC::Equal, tag, symbol_tag);
                    let is_bigint = self.builder.ins().icmp_imm(IntCC::Equal, tag, bigint_tag);
                    let idx_undef = self.word(0);
                    let idx_null = self.word(1);
                    let idx_bool = self.word(2);
                    let idx_num = self.word(3);
                    let idx_str = self.word(4);
                    let idx_sym = self.word(5);
                    let idx_bigint = self.word(7);
                    let nullish_idx = self.builder.ins().select(is_undef, idx_undef, idx_null);
                    let idx = self.builder.ins().select(is_bigint, idx_bigint, idx_num);
                    let idx = self.builder.ins().select(is_sym, idx_sym, idx);
                    let idx = self.builder.ins().select(is_nullish, nullish_idx, idx);
                    let idx = self.builder.ins().select(is_bool, idx_bool, idx);
                    let idx = self.builder.ins().select(is_str, idx_str, idx);
                    let byte_off = self.builder.ins().ishl_imm(idx, 3);
                    let names = self.word(self.type_names);
                    let fast_owner = self.builder.ins().iadd(names, byte_off);
                    self.builder.ins().jump(done, &[fast_owner.into()]);

                    self.builder.switch_to_block(obj_block);
                    let names = self.word(self.type_names);
                    let slow_owner = self.helper(
                        self.signatures.clone,
                        type_of as *const () as usize,
                        &[value.bits, names],
                    );
                    self.builder.ins().jump(done, &[slow_owner.into()]);

                    self.builder.switch_to_block(done);
                    let owner = self.builder.block_params(done)[0];
                    let value = self.root_value(owner);
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::InstanceOf(dst, left, right) => {
                let lhs_facts = frame.receivers.get(&op.pc).copied();
                let lhs_known_object = reg_ty(left).is_object();
                let lhs_class = frame.classes.register(op_index, left);
                let rhs_class = frame.classes.register(op_index, right);
                let rhs_const_obj = (rhs_class != 0)
                    .then(|| frame.const_objects.borrow().get(&rhs_class).cloned())
                    .flatten();
                let left = reg(left).get_pair(self.builder);
                let right = reg(right).get_pair(self.builder);
                let result = self.emit_instance_of_bool(
                    frame,
                    left,
                    lhs_class,
                    lhs_known_object,
                    right,
                    rhs_const_obj.as_ref(),
                    lhs_facts,
                    miss,
                );
                reg(dst).set_bool(self.builder, result);
            }
            S::GetPrivate(dst, object, index) => {
                let obj_class = frame.classes.register(op_index, object);
                let obj_alias = self.alias_for_class(frame, obj_class);
                let code_addr = std::ptr::from_ref::<CodeBlock>(frame.function.code()) as usize;
                if obj_alias != 0
                    && let Some(&(_, cached_val)) =
                        self.private_slot_cache.get(&(code_addr, obj_alias, index))
                {
                    reg(dst).set_pair(self.builder, cached_val);
                } else {
                    let obj_known = reg_ty(object).is_object();
                    let obj = reg(object).get_pair(self.builder);
                    if !obj_known {
                        let tag = self.tag(obj.bits);
                        let invalid = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        self.check(invalid, miss);
                    }
                    let cache = Box::new(PrivateFieldSiteCache::new());
                    let cache_addr = std::ptr::from_ref(&*cache) as usize;
                    self.dependencies.private_field_caches.push(cache);

                    let epoch_ptr = self.word(crate::object::private_elements_epoch_ptr() as usize);
                    let cache_ptr = self.word(cache_addr);
                    let cur_epoch =
                        self.builder
                            .ins()
                            .load(WORD, MemFlags::trusted(), epoch_ptr, 0);
                    let cached_epoch = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, epoch) as i32,
                    );
                    let cached_callee = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, callee_bits) as i32,
                    );
                    let cached_obj = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, obj_bits) as i32,
                    );
                    let diff_epoch = self.builder.ins().bxor(cur_epoch, cached_epoch);
                    let diff_callee = self
                        .builder
                        .ins()
                        .bxor(frame.captured_callee.bits, cached_callee);
                    let diff_obj = self.builder.ins().bxor(obj.bits, cached_obj);
                    let diff0 = self.builder.ins().bor(diff_epoch, diff_callee);
                    let any_diff = self.builder.ins().bor(diff0, diff_obj);
                    let fast = self.builder.create_block();
                    let slow = self.builder.create_block();
                    self.builder.set_cold_block(slow);
                    let loaded = self.builder.create_block();
                    self.builder.append_block_param(loaded, WORD);
                    self.builder.append_block_param(loaded, WORD);
                    self.builder.ins().brif(any_diff, slow, &[], fast, &[]);

                    self.builder.switch_to_block(fast);
                    let fast_slot_ptr = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, slot_ptr) as i32,
                    );
                    let fast_bits = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        fast_slot_ptr,
                        offset_of!(crate::object::PrivateSlot, value) as i32,
                    );
                    self.builder
                        .ins()
                        .jump(loaded, &[fast_bits.into(), fast_slot_ptr.into()]);

                    self.builder.switch_to_block(slow);
                    self.with_cold(|this| {
                        let out = this.call_result.values(this.builder, 2);
                        let code_ptr = this.word(code_addr);
                        let idx_val = this.word(index);
                        let ok = this.helper(
                            this.signatures.write,
                            get_private_field_cached as *const () as usize,
                            &[
                                code_ptr,
                                idx_val,
                                frame.captured_callee.bits,
                                obj.bits,
                                cache_ptr,
                                out,
                            ],
                        );
                        this.require_nonzero(ok, miss);
                        let slow_bits = this.builder.ins().load(WORD, MemFlags::trusted(), out, 0);
                        let slow_slot = this.builder.ins().load(
                            WORD,
                            MemFlags::trusted(),
                            out,
                            size_of::<u64>() as i32,
                        );
                        this.builder
                            .ins()
                            .jump(loaded, &[slow_bits.into(), slow_slot.into()]);
                    });

                    self.builder.switch_to_block(loaded);
                    let bits = self.builder.block_params(loaded)[0];
                    let loaded_slot_ptr = self.builder.block_params(loaded)[1];
                    let joined = self.builder.create_block();
                    self.builder.append_block_param(joined, WORD);
                    self.retain_loaded_bits_no_gc(bits, false, joined, miss);
                    self.builder.switch_to_block(joined);
                    let value = Pair {
                        bits: self.builder.block_params(joined)[0],
                    };
                    if obj_alias != 0 {
                        self.private_slot_cache
                            .insert((code_addr, obj_alias, index), (loaded_slot_ptr, value));
                    }
                    reg(dst).set_pair(self.builder, value);
                }
            }
            S::SetPrivate(object, value, index) => {
                let obj_class = frame.classes.register(op_index, object);
                let obj_alias = self.alias_for_class(frame, obj_class);
                let code_addr = std::ptr::from_ref::<CodeBlock>(frame.function.code()) as usize;
                let cached_slot = (obj_alias != 0)
                    .then(|| {
                        self.private_slot_cache
                            .get(&(code_addr, obj_alias, index))
                            .copied()
                    })
                    .flatten();
                let obj_known = reg_ty(object).is_object();
                let obj = reg(object).get_pair(self.builder);
                if !obj_known && cached_slot.is_none() {
                    let tag = self.tag(obj.bits);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(invalid, miss);
                }
                let src_non_owning = reg_ty(value).is_non_owning();
                let val = reg(value).get_pair(self.builder);
                let cache = Box::new(PrivateFieldSiteCache::new());
                let cache_addr = std::ptr::from_ref(&*cache) as usize;
                self.dependencies.private_field_caches.push(cache);
                let cache_ptr = self.word(cache_addr);

                let slow = self.builder.create_block();
                self.builder.set_cold_block(slow);
                let done = self.builder.create_block();

                let reusable_slot_ptr = if let Some((slot_ptr, prev_val)) = cached_slot {
                    // Already validated `(epoch, callee, obj)` in this straight-line block;
                    // just check `slot_ptr != 0` (non-method) and both values are primitive.
                    let is_method = self.builder.ins().icmp_imm(IntCC::Equal, slot_ptr, 0);
                    self.check(is_method, slow);
                    if !src_non_owning {
                        let val_tag = self.tag(val.bits);
                        let val_owning = self.builder.ins().icmp_imm(
                            IntCC::UnsignedGreaterThanOrEqual,
                            val_tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        self.check(val_owning, slow);
                    }
                    let old_tag = self.tag(prev_val.bits);
                    let old_owning = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThanOrEqual,
                        old_tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(old_owning, slow);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        val.bits,
                        slot_ptr,
                        offset_of!(crate::object::PrivateSlot, value) as i32,
                    );
                    self.builder.ins().jump(done, &[]);
                    Some(slot_ptr)
                } else {
                    let epoch_ptr = self.word(crate::object::private_elements_epoch_ptr() as usize);
                    let cur_epoch =
                        self.builder
                            .ins()
                            .load(WORD, MemFlags::trusted(), epoch_ptr, 0);
                    let cached_epoch = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, epoch) as i32,
                    );
                    let cached_callee = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, callee_bits) as i32,
                    );
                    let cached_obj = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, obj_bits) as i32,
                    );
                    let diff_epoch = self.builder.ins().bxor(cur_epoch, cached_epoch);
                    let diff_callee = self
                        .builder
                        .ins()
                        .bxor(frame.captured_callee.bits, cached_callee);
                    let diff_obj = self.builder.ins().bxor(obj.bits, cached_obj);
                    let diff0 = self.builder.ins().bor(diff_epoch, diff_callee);
                    let any_diff = self.builder.ins().bor(diff0, diff_obj);
                    let fast = self.builder.create_block();
                    self.builder.ins().brif(any_diff, slow, &[], fast, &[]);

                    self.builder.switch_to_block(fast);
                    if !src_non_owning {
                        let val_tag = self.tag(val.bits);
                        let val_owning = self.builder.ins().icmp_imm(
                            IntCC::UnsignedGreaterThanOrEqual,
                            val_tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        self.check(val_owning, slow);
                    }
                    let slot_ptr = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        cache_ptr,
                        offset_of!(PrivateFieldSiteCache, slot_ptr) as i32,
                    );
                    let old_bits = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        slot_ptr,
                        offset_of!(crate::object::PrivateSlot, value) as i32,
                    );
                    let old_tag = self.tag(old_bits);
                    let old_owning = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThanOrEqual,
                        old_tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(old_owning, slow);
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        val.bits,
                        slot_ptr,
                        offset_of!(crate::object::PrivateSlot, value) as i32,
                    );
                    self.builder.ins().jump(done, &[]);
                    None
                };

                self.builder.switch_to_block(slow);
                self.with_cold(|this| {
                    let code_ptr = this.word(code_addr);
                    let idx_val = this.word(index);
                    let ok = this.helper(
                        this.signatures.write,
                        set_private_field_cached as *const () as usize,
                        &[
                            code_ptr,
                            idx_val,
                            frame.captured_callee.bits,
                            obj.bits,
                            val.bits,
                            cache_ptr,
                        ],
                    );
                    this.require_nonzero(ok, miss);
                    this.builder.ins().jump(done, &[]);
                });

                self.builder.switch_to_block(done);
                if obj_alias != 0 {
                    // Evict any possibly-aliasing receiver's cached private values.
                    self.private_slot_cache
                        .retain(|&(c, a, _), _| c == code_addr && a == obj_alias);
                    if let Some(slot_ptr) = reusable_slot_ptr {
                        self.private_slot_cache
                            .insert((code_addr, obj_alias, index), (slot_ptr, val));
                    } else {
                        self.private_slot_cache
                            .remove(&(code_addr, obj_alias, index));
                    }
                } else {
                    self.private_slot_cache.clear();
                }
            }
            S::InPrivate(dst, index, rhs) => {
                let rhs_known = reg_ty(rhs).is_object();
                let rhs_pair = reg(rhs).get_pair(self.builder);
                if !rhs_known {
                    let tag = self.tag(rhs_pair.bits);
                    let invalid = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    self.check(invalid, miss);
                }
                let code_ptr =
                    self.word(std::ptr::from_ref::<CodeBlock>(frame.function.code()) as usize);
                let idx_val = self.word(index);
                let res = self.helper(
                    self.signatures.in_private,
                    in_private as *const () as usize,
                    &[code_ptr, idx_val, frame.captured_callee.bits, rhs_pair.bits],
                );
                let deopt = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThan, res, 1);
                self.check(deopt, miss);
                reg(dst).set_bool(self.builder, res);
            }
            S::ForOfInit(src) => {
                const SHAPE_OFFSET: i32 =
                    (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                let depth = usize::from(op.iter_depth);
                let slot = frame.for_of_slots[depth];
                let meta = ArrayIteratorMeta::new(&frame.function.realm);
                if let Some((array_shape_inline, ap_valid_ptr, ip_valid_ptr, _, _)) =
                    meta.inline_fast_ptrs()
                {
                    self.dependencies.for_of_metas.push(Box::new(meta));
                    let arr = reg(src).get_pair(self.builder);
                    if !reg_ty(src).is_object() {
                        let tag = self.tag(arr.bits);
                        let not_obj = self.builder.ins().icmp_imm(
                            IntCC::NotEqual,
                            tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        self.check(not_obj, miss);
                    }
                    let obj_ptr = self
                        .builder
                        .ins()
                        .band_imm(arr.bits, JsValue::JIT_POINTER_MASK as i64);
                    let raw_shape = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        obj_ptr,
                        SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                    );
                    let wrong_shape = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        raw_shape,
                        array_shape_inline as i64,
                    );
                    self.check(wrong_shape, miss);
                    let ap_addr = self.word(ap_valid_ptr);
                    let ap_valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), ap_addr, 0);
                    let ip_addr = self.word(ip_valid_ptr);
                    let ip_valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), ip_addr, 0);
                    let both_valid = self.builder.ins().band(ap_valid, ip_valid);
                    let invalid = self.builder.ins().icmp_imm(IntCC::Equal, both_valid, 0);
                    self.check(invalid, miss);
                    slot.arr.set(self.builder, arr);
                    let zero_i32 = self.builder.ins().iconst(types::I32, 0);
                    self.builder.def_var(slot.idx, zero_i32);
                    let undef = self.immediate(JsValue::undefined().jit_bits());
                    slot.val.set(self.builder, undef);
                    let zero_i8 = self.builder.ins().iconst(types::I8, 0);
                    self.builder.def_var(slot.done, zero_i8);
                } else {
                    self.builder.ins().jump(miss, &[]);
                    next = None;
                }
            }
            S::ForOfNext => {
                const SHAPE_OFFSET: i32 =
                    (JsObject::JIT_PROPERTIES_OFFSET + offset_of!(PropertyMap, shape)) as i32;
                const INDEXED_OFFSET: i32 = (JsObject::JIT_PROPERTIES_OFFSET
                    + PropertyMap::INDEXED_PROPERTIES_OFFSET)
                    as i32;
                let depth = usize::from(op.iter_depth) - 1;
                let slot = frame.for_of_slots[depth];
                let meta = ArrayIteratorMeta::new(&frame.function.realm);
                if let Some((array_shape_inline, _, ip_valid_ptr, _, _)) = meta.inline_fast_ptrs() {
                    self.dependencies.for_of_metas.push(Box::new(meta));
                    let done_flag = self.builder.use_var(slot.done);
                    let already_done = self.builder.ins().icmp_imm(IntCC::NotEqual, done_flag, 0);
                    let step_block = self.builder.create_block();
                    let next_done = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(already_done, next_done, &[], step_block, &[]);

                    self.builder.switch_to_block(step_block);
                    let ip_addr = self.word(ip_valid_ptr);
                    let ip_valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), ip_addr, 0);
                    let ip_invalid = self.builder.ins().icmp_imm(IntCC::Equal, ip_valid, 0);
                    self.check(ip_invalid, miss);

                    let arr = slot.arr.get(self.builder);
                    let obj_ptr = self
                        .builder
                        .ins()
                        .band_imm(arr.bits, JsValue::JIT_POINTER_MASK as i64);
                    let raw_shape = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        obj_ptr,
                        SHAPE_OFFSET + Shape::JIT_SHARED_POINTER_OFFSET as i32,
                    );
                    let wrong_shape = self.builder.ins().icmp_imm(
                        IntCC::NotEqual,
                        raw_shape,
                        array_shape_inline as i64,
                    );
                    self.check(wrong_shape, miss);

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
                    self.check(len_not_i32, miss);
                    let len32 = self.builder.ins().ireduce(types::I32, len_bits);
                    let len_invalid = self.builder.ins().icmp_imm(
                        IntCC::UnsignedGreaterThanOrEqual,
                        len32,
                        i64::from(i32::MAX),
                    );
                    self.check(len_invalid, miss);
                    let len64 = self.builder.ins().uextend(WORD, len32);

                    let idx32 = self.builder.use_var(slot.idx);
                    let idx = self.builder.ins().uextend(WORD, idx32);
                    let at_end =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, idx, len64);
                    let finish_block = self.builder.create_block();
                    let load_block = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(at_end, finish_block, &[], load_block, &[]);

                    self.builder.switch_to_block(finish_block);
                    let one_i8 = self.builder.ins().iconst(types::I8, 1);
                    self.builder.def_var(slot.done, one_i8);
                    let undef = self.immediate(JsValue::undefined().jit_bits());
                    slot.val.set(self.builder, undef);
                    self.builder.ins().jump(next_done, &[]);

                    self.builder.switch_to_block(load_block);
                    let raw =
                        self.builder
                            .ins()
                            .load(WORD, MemFlags::trusted(), obj_ptr, INDEXED_OFFSET);
                    let (tag, hdr) = readable_dense_storage(
                        self.builder,
                        raw,
                        IndexedProperties::JIT_DENSE_READONLY_ELEMENT_TAG,
                        miss,
                    );
                    let vec_len = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        hdr,
                        IndexedProperties::JIT_THIN_VEC_LEN_OFFSET as i32,
                    );
                    let len_mismatch = self.builder.ins().icmp(IntCC::NotEqual, vec_len, len64);
                    self.check(len_mismatch, miss);

                    let is_i32 = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        IndexedProperties::JIT_DENSE_I32_TAG,
                    );
                    let i32_block = self.builder.create_block();
                    let check_f64 = self.builder.create_block();
                    let f64_block = self.builder.create_block();
                    let elem_block = self.builder.create_block();
                    let got_val = self.builder.create_block();
                    self.builder.append_block_param(got_val, WORD);
                    self.builder
                        .ins()
                        .brif(is_i32, i32_block, &[], check_f64, &[]);

                    self.builder.switch_to_block(i32_block);
                    let i32_off = self.builder.ins().ishl_imm(idx, 2);
                    let i32_addr = self.builder.ins().iadd(hdr, i32_off);
                    let v32 = self.builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        i32_addr,
                        IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
                    );
                    let boxed = self.integer_value(v32);
                    self.builder.ins().jump(got_val, &[boxed.bits.into()]);

                    self.builder.switch_to_block(check_f64);
                    let is_float = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        IndexedProperties::JIT_DENSE_F64_TAG,
                    );
                    self.builder
                        .ins()
                        .brif(is_float, f64_block, &[], elem_block, &[]);

                    self.builder.switch_to_block(f64_block);
                    let f64_off = self.builder.ins().ishl_imm(idx, 3);
                    let f64_addr = self.builder.ins().iadd(hdr, f64_off);
                    let vf64 = self.builder.ins().load(
                        types::F64,
                        MemFlags::trusted(),
                        f64_addr,
                        IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i32,
                    );
                    let fbits = self.float_bits(vf64);
                    self.builder.ins().jump(got_val, &[fbits.into()]);

                    self.builder.switch_to_block(elem_block);
                    let elem_off = self.builder.ins().ishl_imm(idx, 3);
                    let elem_base = self.builder.ins().iadd(hdr, elem_off);
                    let elem_slot = self.builder.ins().iadd_imm(
                        elem_base,
                        IndexedProperties::JIT_THIN_VEC_DATA_OFFSET as i64,
                    );
                    self.retain_slot_no_gc(elem_slot, false, got_val, miss);

                    self.builder.switch_to_block(got_val);
                    let val_bits = self.builder.block_params(got_val)[0];
                    slot.val.set(self.builder, Pair { bits: val_bits });
                    let next_idx32 = self.builder.ins().iadd_imm(idx32, 1);
                    self.builder.def_var(slot.idx, next_idx32);
                    self.builder.ins().jump(next_done, &[]);

                    self.builder.switch_to_block(next_done);
                } else {
                    self.builder.ins().jump(miss, &[]);
                    next = None;
                }
            }
            S::ForOfDone(dst) => {
                let depth = usize::from(op.iter_depth) - 1;
                let slot = frame.for_of_slots[depth];
                let done_i8 = self.builder.use_var(slot.done);
                reg(dst).set_bool(self.builder, done_i8);
            }
            S::ForOfValue(dst) => {
                let depth = usize::from(op.iter_depth) - 1;
                let slot = frame.for_of_slots[depth];
                let val = slot.val.get(self.builder);
                reg(dst).set_pair(self.builder, val);
            }
            S::ForOfReturn(val_reg, called_reg) => {
                let depth = usize::from(op.iter_depth) - 1;
                let slot = frame.for_of_slots[depth];
                let done_flag = self.builder.use_var(slot.done);
                let is_done = self.builder.ins().icmp_imm(IntCC::NotEqual, done_flag, 0);
                let check_return = self.builder.create_block();
                let closed = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_done, closed, &[], check_return, &[]);

                self.builder.switch_to_block(check_return);
                let meta = ArrayIteratorMeta::new(&frame.function.realm);
                if let Some((_, _, ip_valid_ptr, _, _)) = meta.inline_fast_ptrs() {
                    self.dependencies.for_of_metas.push(Box::new(meta));
                    let ip_addr = self.word(ip_valid_ptr);
                    let ip_valid =
                        self.builder
                            .ins()
                            .load(types::I8, MemFlags::trusted(), ip_addr, 0);
                    let ip_invalid = self.builder.ins().icmp_imm(IntCC::Equal, ip_valid, 0);
                    self.check(ip_invalid, miss);
                    self.builder.ins().jump(closed, &[]);
                } else {
                    self.builder.ins().jump(miss, &[]);
                }

                self.builder.switch_to_block(closed);
                let undef = self.immediate(JsValue::undefined().jit_bits());
                slot.val.set(self.builder, undef);
                reg(val_reg).set_pair(self.builder, undef);
                let zero_i8 = self.builder.ins().iconst(types::I8, 0);
                reg(called_reg).set_bool(self.builder, zero_i8);
            }
            S::Power(dst, left, right) => {
                let base = self.read_f64(reg(left), reg_ty(left), miss);
                let exponent = self.read_f64(reg(right), reg_ty(right), miss);
                let value = self.power(base, reg_ty(left), exponent, reg_ty(right));
                reg(dst).set_f64(self.builder, value);
            }
            S::Remainder(dst, left, right) => {
                let value =
                    self.remainder_typed(reg(left), reg_ty(left), reg(right), reg_ty(right), miss);
                reg(dst).set_pair(self.builder, value);
            }
            S::Equal(dst, left, right, mode, invert) => {
                let left_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, left));
                let right_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, right));
                let result = self.equality_typed(
                    reg(left),
                    reg_ty(left),
                    left_alias,
                    reg(right),
                    reg_ty(right),
                    right_alias,
                    mode,
                    invert,
                    miss,
                );
                reg(dst).set_bool(self.builder, result);
            }
            S::CaseBranch(value, condition) => {
                let target_pc = op.target.expect("case target");
                let val_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, value));
                let cond_alias =
                    self.alias_for_class(frame, frame.classes.register(op_index, condition));
                if !frame.virtual_edges.contains_key(&(op_index, target_pc))
                    && !frame.virtual_edges.contains_key(&(op_index, op.next))
                {
                    self.branch_equality_typed(
                        reg(value),
                        reg_ty(value),
                        val_alias,
                        reg(condition),
                        reg_ty(condition),
                        cond_alias,
                        Equality::Strict,
                        frame.blocks[&target_pc],
                        frame.blocks[&op.next],
                        miss,
                    );
                } else {
                    let matched = self.equality_typed(
                        reg(value),
                        reg_ty(value),
                        val_alias,
                        reg(condition),
                        reg_ty(condition),
                        cond_alias,
                        Equality::Strict,
                        false,
                        miss,
                    );
                    self.emit_branch_with_edges(frame, op_index, matched, target_pc, op.next, miss);
                }
                next = None;
            }
            S::Not(dst) => {
                if frame
                    .virtual_of(frame.classes.register(op_index, dst))
                    .is_some()
                {
                    let zero = self.builder.ins().iconst(types::I8, 0);
                    reg(dst).set_bool(self.builder, zero);
                } else {
                    let truth = self.read_bool_truth(reg(dst), reg_ty(dst));
                    let result = self.builder.ins().bxor_imm(truth, 1);
                    reg(dst).set_bool(self.builder, result);
                }
            }
            S::Negate(dst) => {
                let force_f64 = frame.types.is_float_demanded(op_index);
                self.negate_typed(reg(dst), reg_ty(dst), force_f64, miss);
            }
            S::Int32(dst, src) => {
                let src_class = frame.classes.register(op_index, src);
                let value = self.read_numeric_int32(reg(src), reg_ty(src), miss);
                self.mark_slot_cache_non_owning(frame, src_class);
                reg(dst).set_i32(self.builder, value);
            }
            S::Primitive(Primitive::IntegerBranch(lhs, rhs, condition))
                if next_override.is_some()
                    || (!frame
                        .virtual_edges
                        .contains_key(&(op_index, op.target.expect("branch target")))
                        && !frame.virtual_edges.contains_key(&(op_index, op.next))) =>
            {
                let target_pc = op.target.expect("branch target");
                let target_block = frame.blocks[&target_pc];
                let fallthrough_block = next_override.unwrap_or_else(|| frame.blocks[&op.next]);
                if condition == IntCC::NotEqual {
                    self.branch_equality_typed(
                        reg(lhs),
                        reg_ty(lhs),
                        0,
                        reg(rhs),
                        reg_ty(rhs),
                        0,
                        Equality::Value,
                        fallthrough_block,
                        target_block,
                        miss,
                    );
                } else {
                    let lhs_class = frame.classes.register(op_index, lhs);
                    let rhs_class = frame.classes.register(op_index, rhs);
                    self.branch_compare_numbers_typed(
                        reg(lhs),
                        reg_ty(lhs),
                        reg(rhs),
                        reg_ty(rhs),
                        condition,
                        true,
                        target_block,
                        fallthrough_block,
                        miss,
                    );
                    self.mark_slot_cache_non_owning(frame, lhs_class);
                    self.mark_slot_cache_non_owning(frame, rhs_class);
                }
                next = None;
            }
            S::Primitive(primitive) => {
                if let Some((condition, jump_if_true)) =
                    self.primitive(frame, op_index, primitive, miss)
                {
                    let target_pc = op.target.expect("branch target");
                    if let Some(fallthrough_block) = next_override {
                        let target_block = frame.blocks[&target_pc];
                        let (then_block, else_block) = if jump_if_true {
                            (target_block, fallthrough_block)
                        } else {
                            (fallthrough_block, target_block)
                        };
                        self.builder
                            .ins()
                            .brif(condition, then_block, &[], else_block, &[]);
                    } else {
                        let (then_pc, else_pc) = if jump_if_true {
                            (target_pc, op.next)
                        } else {
                            (op.next, target_pc)
                        };
                        self.emit_branch_with_edges(
                            frame, op_index, condition, then_pc, else_pc, miss,
                        );
                    }
                    next = None;
                }
            }
            S::LoopIteration => {
                if let Some(count) = frame.loop_iterations {
                    let previous = self.builder.use_var(count);
                    let incremented = self.builder.ins().iadd_imm(previous, 1);
                    self.builder.def_var(count, incremented);
                }
            }
            S::Jump => {
                let target = op.target.expect("jump target");
                self.emit_edge_actions(frame, op_index, target, miss);
                let (obj_emitted, own_emitted) =
                    if frame.loop_max_pc.get(&target).copied() != Some(op.pc) {
                        (true, true)
                    } else if let Some(&(hdr_obj, hdr_own)) =
                        frame.header_roots_emitted.borrow().get(&target)
                    {
                        (
                            hdr_obj != self.object_roots_emitted,
                            hdr_own != self.owned_roots_emitted,
                        )
                    } else {
                        (true, true)
                    };
                if target < op.pc
                    && (obj_emitted || own_emitted)
                    && let Some((objects, owned)) = frame.root_bases_values(self.builder)
                {
                    self.release_loop_roots(
                        frame,
                        target,
                        op_index,
                        op.depth,
                        obj_emitted.then_some(objects),
                        own_emitted.then_some(owned),
                    );
                }
                self.builder.ins().jump(frame.blocks[&target], &[]);
                next = None;
            }
            S::Call(argc) => {
                if let Some(&vc_id) = frame.selected.vclosure_tail_calls.get(&op.pc) {
                    self.emit_vclosure_tail_call(frame, op, argc, vc_id, miss);
                    next = None;
                } else if let Some(site) = frame.selected.virtual_closures.get(&op.pc) {
                    self.emit_vclosure_call(frame, op_index, op, argc, site, callers, miss);
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                } else if self.call(frame, op_index, op, argc, callers, miss) {
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                } else if frame.selected.boundary_calls.contains(&op.pc) && callers.is_empty() {
                    if op.is_tail_call {
                        let cur_depth = frame.current_depth(self.builder);
                        let depth = self.builder.ins().iadd_imm(cur_depth, 1);
                        self.emit_tail_call_depth_check(depth, miss);
                    }
                    self.runtime_call(
                        frame,
                        op_index,
                        op,
                        argc,
                        runtime::call_boundary::<false> as *const () as usize,
                        miss,
                    );
                } else {
                    next = Some(miss);
                }
            }
            S::Construct(argc) => {
                if self.construct(frame, op_index, op, argc, callers, miss) {
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                } else if frame.selected.boundary_calls.contains(&op.pc) && callers.is_empty() {
                    self.runtime_call(
                        frame,
                        op_index,
                        op,
                        argc,
                        runtime::call_boundary::<true> as *const () as usize,
                        miss,
                    );
                } else {
                    next = Some(miss);
                }
            }
            S::Return => {
                let value = if frame.return_virtual.is_some() {
                    self.immediate(JsValue::undefined().jit_bits())
                } else if let Some(vobj) = frame.virtual_of(frame.classes.accumulator(op_index)) {
                    let pair = self.emit_materialize_live_virtual(vobj, miss);
                    if !callers.is_empty() && frame.construct_miss.is_none() {
                        self.flush_field_rep_dirty(miss);
                    }
                    pair
                } else {
                    frame.accumulator.get(self.builder)
                };
                if self.no_gc
                    && callers.is_empty()
                    && frame.return_virtual.is_none()
                    && !frame.types.return_type().is_non_owning()
                {
                    let tag = self.tag(value.bits);
                    let is_obj = self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                    );
                    let root_blk = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.ins().brif(is_obj, root_blk, &[], done, &[]);
                    self.builder.switch_to_block(root_blk);
                    self.borrow_object(value.bits, miss);
                    self.event(5);
                    self.builder.ins().jump(done, &[]);
                    self.builder.switch_to_block(done);
                }
                if frame
                    .lazy_vm_env
                    .as_ref()
                    .is_some_and(|lazy| lazy.may_be_materialized[op_index])
                {
                    self.emit_drop_lazy_vm_env_if_active(frame, false);
                }
                for &va in &frame.owned_virtual_arrays {
                    self.cleanup_virtual_array_vars(va.lane, va.base, va.active);
                }
                self.record_return_slot_cache();
                self.record_return_known_arrays();
                self.record_return_known_masks();
                self.record_return_value_knowledge();
                self.builder.ins().jump(frame.returns, &[value.bits.into()]);
                next = None;
            }
            S::Interpret => next = Some(miss),
        }
        if let Some(next) = next {
            if !skip_result_reset {
                self.forget(frame.result_resets.get(&op.pc));
            }
            if next != miss {
                self.emit_edge_actions(frame, op_index, op.next, miss);
                if next_override.is_none() && frame.construct_miss.is_none() {
                    self.flush_field_rep_dirty(frame.misses[&op.next]);
                    self.flush_const_deps_dirty(frame.misses[&op.next]);
                }
            }
            self.builder.ins().jump(next, &[]);
            return (false, next != miss);
        }
        match op.step {
            S::CaseBranch(..) | S::Primitive(_) if op.target.is_some() => (true, true),
            S::Jump => (true, false),
            _ => (false, false),
        }
    }
}

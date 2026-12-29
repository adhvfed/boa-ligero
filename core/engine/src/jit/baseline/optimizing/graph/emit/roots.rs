//! Keeps objects alive for the garbage collector.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn retain_slot(&mut self, slot: Value, joined: Block, miss: Block) {
        self.retain_slot_impl(slot, joined, miss, self.cold, self.no_gc);
    }

    pub(super) fn retain_slot_no_gc(
        &mut self,
        slot: Value,
        no_gc_object: bool,
        joined: Block,
        miss: Block,
    ) {
        self.retain_slot_impl(slot, joined, miss, self.cold, self.no_gc || no_gc_object);
    }

    pub(super) fn retain_loaded_bits_no_gc(
        &mut self,
        bits: Value,
        no_gc_object: bool,
        joined: Block,
        miss: Block,
    ) {
        self.retain_loaded_bits_impl(bits, joined, miss, self.cold, self.no_gc || no_gc_object);
    }

    pub(super) fn retain_slot_impl(
        &mut self,
        slot: Value,
        joined: Block,
        miss: Block,
        cold: bool,
        no_gc_object: bool,
    ) {
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        self.retain_loaded_bits_impl(bits, joined, miss, cold, no_gc_object);
    }

    pub(super) fn retain_loaded_bits_impl(
        &mut self,
        bits: Value,
        joined: Block,
        miss: Block,
        cold: bool,
        no_gc_object: bool,
    ) {
        if no_gc_object {
            let fast = self.primitive_or_object(bits);
            let clone = self.builder.create_block();
            self.builder.set_cold_block(clone);
            self.builder
                .ins()
                .brif(fast, joined, &[bits.into()], clone, &[]);
            self.builder.switch_to_block(clone);
            let ok = self.helper(
                self.signatures.clone,
                runtime::clone_root as *const () as usize,
                &[self.activation, bits],
            );
            self.require_nonzero(ok, miss);
            self.builder.ins().jump(joined, &[bits.into()]);
            return;
        }
        let owns = is_owning(self.builder, bits);
        let root = self.builder.create_block();
        if cold {
            self.builder.set_cold_block(root);
        }
        self.builder
            .ins()
            .brif(owns, root, &[], joined, &[bits.into()]);
        self.builder.switch_to_block(root);
        let is_object = self.primitive_or_object(bits);
        let borrowed = self.builder.create_block();
        if cold {
            self.builder.set_cold_block(borrowed);
        }
        let clone = self.builder.create_block();
        self.builder.set_cold_block(clone);
        self.builder
            .ins()
            .brif(is_object, borrowed, &[], clone, &[]);
        self.builder.switch_to_block(borrowed);
        self.borrow_object(bits, miss);
        self.event(5);
        self.builder.ins().jump(joined, &[bits.into()]);
        self.builder.switch_to_block(clone);
        let ok = self.helper(
            self.signatures.clone,
            runtime::clone_root as *const () as usize,
            &[self.activation, bits],
        );
        self.require_nonzero(ok, miss);
        self.builder.ins().jump(joined, &[bits.into()]);
    }

    pub(super) fn retain_cached_pair(
        &mut self,
        cached: Pair,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        let joined = self.builder.create_block();
        if self.no_gc || no_gc_object {
            let fast = self.primitive_or_object(cached.bits);
            let clone = self.builder.create_block();
            self.builder.set_cold_block(clone);
            self.builder.ins().brif(fast, joined, &[], clone, &[]);
            self.builder.switch_to_block(clone);
            let ok = self.helper(
                self.signatures.clone,
                runtime::clone_root as *const () as usize,
                &[self.activation, cached.bits],
            );
            self.require_nonzero(ok, miss);
            self.builder.ins().jump(joined, &[]);
            self.builder.switch_to_block(joined);
            return cached;
        }
        let owns = is_owning(self.builder, cached.bits);
        let root = self.builder.create_block();
        self.builder.ins().brif(owns, root, &[], joined, &[]);
        self.builder.switch_to_block(root);
        let is_object = self.primitive_or_object(cached.bits);
        let borrowed = self.builder.create_block();
        let clone = self.builder.create_block();
        self.builder.set_cold_block(clone);
        self.builder
            .ins()
            .brif(is_object, borrowed, &[], clone, &[]);
        self.builder.switch_to_block(borrowed);
        self.borrow_object(cached.bits, miss);
        self.event(5);
        self.builder.ins().jump(joined, &[]);
        self.builder.switch_to_block(clone);
        let ok = self.helper(
            self.signatures.clone,
            runtime::clone_root as *const () as usize,
            &[self.activation, cached.bits],
        );
        self.require_nonzero(ok, miss);
        self.builder.ins().jump(joined, &[]);
        self.builder.switch_to_block(joined);
        cached
    }

    pub(super) fn object_roots_ptr(&mut self) -> Value {
        self.objects
    }

    pub(super) fn root_count<const OBJECTS: bool>(&mut self) -> Value {
        if OBJECTS {
            let objects = self.object_roots_ptr();
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                objects,
                offset_of!(ObjectRoots, len) as i32,
            )
        } else {
            self.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                self.activation,
                (offset_of!(Activation, roots) + offset_of!(RootSlots, len)) as i32,
            )
        }
    }

    pub(super) fn object_root_slot(&mut self, index: Value) -> Value {
        let offset = self
            .builder
            .ins()
            .imul_imm(index, size_of::<JsValue>() as i64);
        let objects = self.object_roots_ptr();
        let slots = self
            .builder
            .ins()
            .iadd_imm(objects, offset_of!(ObjectRoots, slots) as i64);
        self.builder.ins().iadd(slots, offset)
    }

    pub(super) fn set_object_count(&mut self, count: Value) {
        let objects = self.object_roots_ptr();
        self.builder.ins().store(
            MemFlags::trusted(),
            count,
            objects,
            offset_of!(ObjectRoots, len) as i32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn release_loop_roots(
        &mut self,
        frame: &Frame<'_>,
        target: u32,
        depth: usize,
        object_base: Option<Value>,
        owned_base: Option<Value>,
    ) {
        const HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const MIN_GROWTH: i64 = 128;
        const _: () = assert!((runtime::MAX_ROOTS / 2).is_power_of_two());

        let obj_count = object_base.map(|_| self.root_count::<true>());
        let owned_count = owned_base.map(|_| self.root_count::<false>());
        let combined = match (obj_count, owned_count) {
            (Some(o), Some(v)) => self.builder.ins().bor(o, v),
            (Some(o), None) => o,
            (None, Some(v)) => v,
            (None, None) => return,
        };
        let any_high =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, combined, HIGH_WATER);
        let done = self.builder.create_block();
        let check_compact = self.builder.create_block();
        self.builder.set_cold_block(check_compact);
        self.builder
            .ins()
            .brif(any_high, check_compact, &[], done, &[]);

        self.builder.switch_to_block(check_compact);
        let both_checked = object_base.is_some() && owned_base.is_some();
        let obj_need = if let (Some(obj_count), Some(obj_base)) = (obj_count, object_base) {
            let obj_grew = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, obj_count, obj_base);
            let obj_diff = self.builder.ins().isub(obj_count, obj_base);
            let obj_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_diff,
                MIN_GROWTH,
            );
            let obj_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                obj_count,
                URGENT_WATER,
            );
            let obj_trigger = self.builder.ins().bor(obj_batch, obj_urgent);
            let need = if both_checked {
                let obj_high = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    obj_count,
                    HIGH_WATER,
                );
                self.builder.ins().band(obj_high, obj_grew)
            } else {
                obj_grew
            };
            Some(self.builder.ins().band(need, obj_trigger))
        } else {
            None
        };
        let owned_need = if let (Some(owned_count), Some(own_base)) = (owned_count, owned_base) {
            let owned_grew =
                self.builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, owned_count, own_base);
            let owned_diff = self.builder.ins().isub(owned_count, own_base);
            let owned_batch = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_diff,
                MIN_GROWTH,
            );
            let owned_urgent = self.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                owned_count,
                URGENT_WATER,
            );
            let owned_trigger = self.builder.ins().bor(owned_batch, owned_urgent);
            let need = if both_checked {
                let owned_high = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    owned_count,
                    HIGH_WATER,
                );
                self.builder.ins().band(owned_high, owned_grew)
            } else {
                owned_grew
            };
            Some(self.builder.ins().band(need, owned_trigger))
        } else {
            None
        };
        let needs_compact = match (obj_need, owned_need) {
            (Some(a), Some(b)) => self.builder.ins().bor(a, b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => unreachable!(),
        };
        let compact = self.builder.create_block();
        self.builder.set_cold_block(compact);
        self.builder
            .ins()
            .brif(needs_compact, compact, &[], done, &[]);

        // Callers and the frame's inputs own only slots below the bases. Compact
        // any live owners in `[base..count)` down to `[base..base + k)` and
        // update their owner variables in place.
        self.builder.switch_to_block(compact);
        let live = frame.function.plan.live_registers(target);
        let target_idx = frame
            .function
            .plan
            .operations
            .binary_search_by_key(&target, |op| op.pc)
            .expect("loop compaction target");
        let target_classes = frame.classes.state(target_idx);
        let mut slots =
            Vec::with_capacity(frame.reusable_literals.len() + frame.registers.len() + depth + 1);
        // A reusable instance can be dead in all JS registers on this
        // backedge, but generated code still holds a reference to it.
        slots.extend(frame.reusable_literals.values().copied());
        let mut seen_virtuals: FxHashSet<u32> = FxHashSet::default();
        let push_vobj_boxed_fields =
            |slots: &mut Vec<Slot>, vobj: &VirtualObject| {
                let da_idx = vobj.deferred_array.as_ref().map(|da| da.field_idx);
                slots.extend(vobj.fields.borrow().iter().enumerate().filter_map(
                    |(i, f)| match *f {
                        FieldSlot::Boxed(s) if Some(i) != da_idx => Some(s),
                        _ => None,
                    },
                ));
                if let Some(ref def) = vobj.deferred {
                    slots.extend(def.fields.iter().copied());
                }
            };
        for (index, slot) in frame.registers.iter().enumerate() {
            if live & (1_u64 << index) != 0 {
                if let Some(vobj) = frame.virtual_of(target_classes[index]) {
                    if seen_virtuals.insert(vobj.id) {
                        push_vobj_boxed_fields(&mut slots, vobj);
                    }
                } else if frame.virtual_array_of(target_classes[index]).is_some() {
                    // Elements live in `ObjectRoots::scratch_slots`, already traced by GC.
                } else if let RegSlot::Boxed(slot) = *slot {
                    slots.push(slot);
                }
            }
        }
        for (slot_idx, &slot) in frame.operands[..depth].iter().enumerate() {
            let cls = target_classes[MAX_REGISTERS + slot_idx];
            if let Some(vobj) = frame.virtual_of(cls) {
                if seen_virtuals.insert(vobj.id) {
                    push_vobj_boxed_fields(&mut slots, vobj);
                }
            } else if frame.virtual_array_of(cls).is_some() {
            } else {
                slots.push(slot);
            }
        }
        if let Some(vobj) = frame.virtual_of(target_classes[ACCUMULATOR_LOCATION]) {
            if seen_virtuals.insert(vobj.id) {
                push_vobj_boxed_fields(&mut slots, vobj);
            }
        } else if frame
            .virtual_array_of(target_classes[ACCUMULATOR_LOCATION])
            .is_some()
        {
        } else {
            slots.push(frame.accumulator);
        }
        for vobj in frame.input_virtuals.iter().flatten() {
            if seen_virtuals.insert(vobj.id) {
                push_vobj_boxed_fields(&mut slots, vobj);
            }
        }
        let lazy_own_count = frame.lazy_vm_env.as_ref().map_or(0, |lazy| lazy.own_count);
        let ancestor_end = if frame.vclosure_frame_pushed {
            self.vclosure_frames.len().saturating_sub(1)
        } else {
            self.vclosure_frames.len()
        };
        let ancestor_lazies: Vec<LazyVmEnvState> = self.vclosure_frames[..ancestor_end]
            .iter()
            .filter_map(|vf| vf.lazy_vm_env.clone())
            .collect();
        let ancestor_own_count: usize = ancestor_lazies.iter().map(|l| l.own_count).sum();
        let total_owners = slots.len() + lazy_own_count + ancestor_own_count;
        if total_owners > MAX_LIVE_OWNERS {
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            return;
        }
        // Compaction finishes before execution continues or captures an exit.
        // Size from the actual live-value list, including virtual inputs and lazy environments.
        let buf = self
            .frame_state
            .address(self.builder, total_owners * size_of::<u64>());
        for (index, slot) in slots.iter().enumerate() {
            let bits = self.builder.use_var(slot.0);
            self.builder.ins().store(
                MemFlags::trusted(),
                bits,
                buf,
                (index * size_of::<u64>()) as i32,
            );
        }
        let mut cursor = slots.len();
        if let Some(ref lazy) = frame.lazy_vm_env {
            for bidx in 0..lazy.own_count {
                let bits = self.builder.ins().stack_load(
                    WORD,
                    lazy.values_slot,
                    (bidx * size_of::<NativeValue>()) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    bits,
                    buf,
                    (cursor * size_of::<u64>()) as i32,
                );
                cursor += 1;
            }
        }
        for lazy in &ancestor_lazies {
            for bidx in 0..lazy.own_count {
                let bits = self.builder.ins().stack_load(
                    WORD,
                    lazy.values_slot,
                    (bidx * size_of::<NativeValue>()) as i32,
                );
                self.builder.ins().store(
                    MemFlags::trusted(),
                    bits,
                    buf,
                    (cursor * size_of::<u64>()) as i32,
                );
                cursor += 1;
            }
        }
        debug_assert_eq!(cursor, total_owners);
        let len = self.word(total_owners);
        // When a buffer was not written by this loop, pass its current length as
        // base inside this cold block so the base value is dead across the loop.
        let compact_obj_base = object_base.unwrap_or_else(|| self.root_count::<true>());
        let compact_own_base = owned_base.unwrap_or_else(|| self.root_count::<false>());
        self.invoke(
            self.signatures.compact_roots,
            runtime::compact_loop_roots as *const () as usize,
            &[
                self.activation,
                compact_obj_base,
                compact_own_base,
                buf,
                len,
            ],
        );
        self.clobber_global_value_slots();
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }
}

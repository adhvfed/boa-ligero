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

    /// Retains a non-object owning value (`bits >= JIT_STRING_TAG` signed):
    /// - `StaticString`: no refcount and no `RootSlots` entry needed.
    /// - Heap `JsString`: inline refcount increment + `RootSlots` push (no FFI call).
    /// - Symbol / `BigInt` / refcount overflow / full `RootSlots`: cold `clone_root` fallback.
    fn retain_non_object_bits(&mut self, bits: Value, joined: Block, miss: Block, pass_bits: bool) {
        self.with_cold(|this| {
            let is_str = this.builder.ins().icmp_imm(
                IntCC::SignedLessThan,
                bits,
                JsValue::JIT_SYMBOL_TAG.cast_signed(),
            );
            let str_blk = this.create_block();
            let heap_blk = this.create_block();
            let slow_blk = this.create_block();
            this.builder.ins().brif(is_str, str_blk, &[], slow_blk, &[]);
            this.builder.switch_to_block(str_blk);
            let sptr = this
                .builder
                .ins()
                .band_imm(bits, JsValue::JIT_POINTER_MASK.cast_signed());
            let shdr = this.builder.ins().load(WORD, MemFlags::trusted(), sptr, 0);
            let is_static = this
                .builder
                .ins()
                .band_imm(shdr, JsString::JIT_STATIC_FLAG.cast_signed());
            if pass_bits {
                this.builder
                    .ins()
                    .brif(is_static, joined, &[bits.into()], heap_blk, &[]);
            } else {
                this.builder
                    .ins()
                    .brif(is_static, joined, &[], heap_blk, &[]);
            }
            this.builder.switch_to_block(heap_blk);
            let rc = this.builder.ins().load(
                WORD,
                MemFlags::trusted(),
                sptr,
                JsString::JIT_REFCOUNT_OFFSET as i32,
            );
            let next_rc = this.builder.ins().iadd_imm(rc, 1);
            let rc_overflow = this.builder.ins().icmp_imm(IntCC::Equal, next_rc, 0);
            this.check(rc_overflow, slow_blk);
            let rlen = this.root_count::<false>();
            let rfull = this.builder.ins().icmp_imm(
                IntCC::UnsignedGreaterThanOrEqual,
                rlen,
                runtime::MAX_ROOTS as i64,
            );
            this.check(rfull, slow_blk);
            this.builder.ins().store(
                MemFlags::trusted(),
                next_rc,
                sptr,
                JsString::JIT_REFCOUNT_OFFSET as i32,
            );
            let roff = this.builder.ins().ishl_imm(rlen, 3);
            let rslots = this.builder.ins().iadd_imm(
                this.activation,
                (offset_of!(Activation, roots) + offset_of!(RootSlots, slots)) as i64,
            );
            let raddr = this.builder.ins().iadd(rslots, roff);
            this.builder
                .ins()
                .store(MemFlags::trusted(), bits, raddr, 0);
            let next_rlen = this.builder.ins().iadd_imm(rlen, 1);
            this.builder.ins().store(
                MemFlags::trusted(),
                next_rlen,
                this.activation,
                (offset_of!(Activation, roots) + offset_of!(RootSlots, len)) as i32,
            );
            if pass_bits {
                this.builder.ins().jump(joined, &[bits.into()]);
            } else {
                this.builder.ins().jump(joined, &[]);
            }
            this.builder.switch_to_block(slow_blk);
            let ok = this.helper(
                this.signatures.clone,
                runtime::clone_root as *const () as usize,
                &[this.activation, bits],
            );
            this.require_nonzero(ok, miss);
            if pass_bits {
                this.builder.ins().jump(joined, &[bits.into()]);
            } else {
                this.builder.ins().jump(joined, &[]);
            }
        });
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
            self.retain_non_object_bits(bits, joined, miss, true);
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
        self.retain_non_object_bits(bits, joined, miss, true);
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
            self.retain_non_object_bits(cached.bits, joined, miss, false);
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
        self.retain_non_object_bits(cached.bits, joined, miss, false);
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
        backedge_idx: usize,
        depth: usize,
        mut object_base: Option<Value>,
        owned_base: Option<Value>,
    ) {
        const OBJ_HIGH_WATER: i64 = 64;
        const OWN_HIGH_WATER: i64 = (runtime::MAX_ROOTS / 2) as i64;
        const URGENT_WATER: i64 = (runtime::MAX_ROOTS - 128) as i64;
        const OBJ_MIN_GROWTH: i64 = 16;
        const OWN_MIN_GROWTH: i64 = 128;
        const _: () = assert!((runtime::MAX_ROOTS / 2).is_power_of_two());

        let live = frame.function.plan.live_registers(target);
        let target_idx = frame
            .function
            .plan
            .operations
            .binary_search_by_key(&target, |op| op.pc)
            .expect("loop compaction target");
        let target_classes = frame.classes.state(target_idx);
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

        // Inline `ObjectRoots` compaction when no lazy environments hold object
        // bindings and at most 4 live boxed slots at the loop header can hold a
        // `JsObject`. Avoids C helper calls and prevents dead subgraphs returned
        // by calls or allocated inside loops from staying rooted across GCs.
        if let Some(obj_base) = object_base
            && lazy_own_count == 0
            && ancestor_own_count == 0
        {
            const MAX_INLINE_OBJ_SLOTS: usize = 4;
            let mut live_obj_slots: Vec<Slot> = Vec::with_capacity(MAX_INLINE_OBJ_SLOTS + 1);
            let mut seen_virtuals: FxHashSet<u32> = FxHashSet::default();
            let push_slot = |slots: &mut Vec<Slot>, slot: Slot| {
                if slots.len() <= MAX_INLINE_OBJ_SLOTS {
                    slots.push(slot);
                }
            };
            let push_vobj =
                |slots: &mut Vec<Slot>, seen: &mut FxHashSet<u32>, vobj: &VirtualObject| {
                    if !seen.insert(vobj.id) {
                        return;
                    }
                    let da_idx = vobj.deferred_array.as_ref().map(|da| da.field_idx);
                    let field_types = vobj.field_types.borrow();
                    for (i, f) in vobj.fields.borrow().iter().enumerate() {
                        if Some(i) != da_idx
                            && let FieldSlot::Boxed(s) = *f
                            && !field_types.get(i).is_some_and(|ty| ty.is_non_owning())
                        {
                            push_slot(slots, s);
                        }
                    }
                    if let Some(ref def) = vobj.deferred {
                        for &s in def.fields.iter() {
                            push_slot(slots, s);
                        }
                    }
                };
            for &slot in frame.reusable_literals.values() {
                push_slot(&mut live_obj_slots, slot);
            }
            for (index, slot) in frame.registers.iter().enumerate() {
                if live_obj_slots.len() > MAX_INLINE_OBJ_SLOTS {
                    break;
                }
                if live & (1_u64 << index) == 0 {
                    continue;
                }
                if let Some(vobj) = frame.virtual_of(target_classes[index]) {
                    push_vobj(&mut live_obj_slots, &mut seen_virtuals, vobj);
                } else if frame.virtual_array_of(target_classes[index]).is_some() {
                    // Elements live in `ObjectRoots::scratch_slots`, already traced by GC.
                } else if let RegSlot::Boxed(s) = *slot
                    && !frame
                        .types
                        .register_index(target_idx, index)
                        .is_non_owning()
                {
                    push_slot(&mut live_obj_slots, s);
                }
            }
            for slot_idx in 0..depth {
                if live_obj_slots.len() > MAX_INLINE_OBJ_SLOTS {
                    break;
                }
                let cls = target_classes[MAX_REGISTERS + slot_idx];
                if let Some(vobj) = frame.virtual_of(cls) {
                    push_vobj(&mut live_obj_slots, &mut seen_virtuals, vobj);
                } else if frame.virtual_array_of(cls).is_some() {
                } else if !frame.types.operand(target_idx, slot_idx).is_non_owning() {
                    push_slot(&mut live_obj_slots, frame.operands[slot_idx]);
                }
            }
            let clear_dead_acc = if live_obj_slots.len() > MAX_INLINE_OBJ_SLOTS {
                false
            } else if let Some(vobj) = frame.virtual_of(target_classes[ACCUMULATOR_LOCATION]) {
                push_vobj(&mut live_obj_slots, &mut seen_virtuals, vobj);
                false
            } else if frame
                .virtual_array_of(target_classes[ACCUMULATOR_LOCATION])
                .is_some()
                || frame.types.accumulator(target_idx).is_non_owning()
            {
                false
            } else if !frame.function.plan.is_accumulator_live(target_idx) {
                true
            } else {
                push_slot(&mut live_obj_slots, frame.accumulator);
                false
            };
            for vobj in frame.input_virtuals.iter().flatten() {
                if live_obj_slots.len() > MAX_INLINE_OBJ_SLOTS {
                    break;
                }
                push_vobj(&mut live_obj_slots, &mut seen_virtuals, vobj);
            }

            if live_obj_slots.len() <= MAX_INLINE_OBJ_SLOTS {
                if clear_dead_acc {
                    let undefined = self.immediate(JsValue::undefined().jit_bits());
                    frame.accumulator.set(self.builder, undefined);
                }
                if live_obj_slots.is_empty() {
                    self.set_object_count(obj_base);
                    self.clobber_global_value_slots();
                    object_base = None;
                } else {
                    let loop_has_call = frame.function.plan.operations
                        [target_idx..=backedge_idx.min(frame.function.plan.operations.len() - 1)]
                        .iter()
                        .any(|op| matches!(op.step, Step::Call(_)));
                    let k = live_obj_slots.len() as i64;
                    let threshold = if loop_has_call { k + 1 } else { 16 };
                    let obj_count = self.root_count::<true>();
                    let limit = self.builder.ins().iadd_imm(obj_base, threshold);
                    let grew_enough = self.builder.ins().icmp(
                        IntCC::UnsignedGreaterThanOrEqual,
                        obj_count,
                        limit,
                    );
                    let need = if loop_has_call {
                        grew_enough
                    } else {
                        let min_shrink = self.builder.ins().iadd_imm(obj_base, k);
                        let can_shrink = self.builder.ins().icmp(
                            IntCC::UnsignedGreaterThan,
                            obj_count,
                            min_shrink,
                        );
                        let urgent = self.builder.ins().icmp_imm(
                            IntCC::UnsignedGreaterThanOrEqual,
                            obj_count,
                            URGENT_WATER,
                        );
                        let urgent_shrink = self.builder.ins().band(urgent, can_shrink);
                        self.builder.ins().bor(grew_enough, urgent_shrink)
                    };
                    let inline_compact = self.builder.create_block();
                    self.builder.set_cold_block(inline_compact);
                    let after_obj = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(need, inline_compact, &[], after_obj, &[]);

                    self.builder.switch_to_block(inline_compact);
                    let mut cursor = obj_base;
                    for &slot in &live_obj_slots {
                        let bits = self.builder.use_var(slot.0);
                        let addr = self.object_root_slot(cursor);
                        self.builder.ins().store(MemFlags::trusted(), bits, addr, 0);
                        let tag = self.tag(bits);
                        let is_obj = self.builder.ins().icmp_imm(
                            IntCC::Equal,
                            tag,
                            jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                        );
                        let inc = self.builder.ins().uextend(WORD, is_obj);
                        cursor = self.builder.ins().iadd(cursor, inc);
                    }
                    self.set_object_count(cursor);
                    self.clobber_global_value_slots();
                    self.builder.ins().jump(after_obj, &[]);

                    self.builder.switch_to_block(after_obj);
                    object_base = None;
                }
            }
        }

        let obj_count = object_base.map(|_| self.root_count::<true>());
        let owned_count = owned_base.map(|_| self.root_count::<false>());
        let any_high = match (obj_count, owned_count) {
            (Some(o), Some(v)) => {
                let obj_hi = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    o,
                    OBJ_HIGH_WATER,
                );
                let own_hi = self.builder.ins().icmp_imm(
                    IntCC::UnsignedGreaterThanOrEqual,
                    v,
                    OWN_HIGH_WATER,
                );
                self.builder.ins().bor(obj_hi, own_hi)
            }
            (Some(o), None) => {
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, o, OBJ_HIGH_WATER)
            }
            (None, Some(v)) => {
                self.builder
                    .ins()
                    .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, v, OWN_HIGH_WATER)
            }
            (None, None) => return,
        };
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
                OBJ_MIN_GROWTH,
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
                    OBJ_HIGH_WATER,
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
                OWN_MIN_GROWTH,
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
                    OWN_HIGH_WATER,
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
        for iter_slot in &frame.for_of_slots {
            slots.push(iter_slot.arr);
            slots.push(iter_slot.val);
        }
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

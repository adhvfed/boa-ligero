//! Captured and lazily created bindings.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn load_lazy_binding(&mut self, lazy: &LazyVmEnvState, bidx: usize) -> Pair {
        let base = (bidx * size_of::<NativeValue>()) as i32;
        let bits = self.builder.ins().stack_load(WORD, lazy.values_slot, base);
        Pair { bits }
    }

    pub(super) fn store_lazy_binding(&mut self, lazy: &LazyVmEnvState, bidx: usize, value: Pair) {
        let base = (bidx * size_of::<NativeValue>()) as i32;
        self.builder
            .ins()
            .stack_store(value.bits, lazy.values_slot, base);
    }

    pub(super) fn emit_ensure_lazy_vm_env_materialized(
        &mut self,
        frame: &Frame<'_>,
        check_active: bool,
        populate_captured_slots: bool,
    ) {
        const _: () = assert!(
            offset_of!(LazyEnvArgs, this_val) == 0
                && offset_of!(LazyEnvArgs, callee_val) == size_of::<NativeValue>()
        );
        let Some(ref lazy) = frame.lazy_vm_env else {
            return;
        };
        let done = if check_active {
            let active = self.builder.use_var(lazy.active);
            let mat_block = self.builder.create_block();
            if self.cold {
                self.builder.set_cold_block(mat_block);
            }
            let done = self.builder.create_block();
            self.builder.ins().brif(active, done, &[], mat_block, &[]);
            self.builder.switch_to_block(mat_block);
            Some(done)
        } else {
            None
        };
        let init_mask = self.builder.use_var(lazy.init_mask);
        self.builder.ins().stack_store(
            init_mask,
            lazy.args_slot,
            offset_of!(LazyEnvArgs, init_mask) as i32,
        );
        let args_ptr = self.builder.ins().stack_addr(WORD, lazy.args_slot, 0);
        let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
        let func_ptr = self.word(std::ptr::from_ref::<Function>(&**frame.function) as usize);
        self.invoke(
            self.signatures.materialize_lazy_vm_env,
            materialize_lazy_vm_env as *const () as usize,
            &[self.activation, func_ptr, env_ptr, args_ptr],
        );
        if populate_captured_slots {
            let one = self.builder.ins().iconst(types::I8, 1);
            self.builder.def_var(lazy.active, one);
            let out_slots_ptr = self.builder.ins().stack_addr(WORD, lazy.out_slots_slot, 0);
            let code = frame.function.code();
            for (&binding, &var) in &frame.captured_slots {
                if let Some(bidx) = frame.function.plan.own_binding_index(code, binding) {
                    let slot = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        out_slots_ptr,
                        (bidx as usize * size_of::<*const JsValue>()) as i32,
                    );
                    self.builder.def_var(var, slot);
                }
            }
            self.invalidate_slot_cache_gc();
        }
        if let Some(done) = done {
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
        }
    }

    pub(super) fn emit_drop_lazy_vm_env_if_active(
        &mut self,
        frame: &Frame<'_>,
        known_active: bool,
    ) {
        let Some(ref lazy) = frame.lazy_vm_env else {
            return;
        };
        if known_active {
            let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
            self.invoke(
                self.signatures.drop_lazy_vm_env,
                drop_lazy_vm_env as *const () as usize,
                &[self.activation, env_ptr],
            );
            return;
        }
        let active = self.builder.use_var(lazy.active);
        let drop_block = self.builder.create_block();
        self.builder.set_cold_block(drop_block);
        let done = self.builder.create_block();
        self.builder.ins().brif(active, drop_block, &[], done, &[]);
        self.builder.switch_to_block(drop_block);
        let env_ptr = self.builder.ins().stack_addr(WORD, lazy.env_slot, 0);
        self.invoke(
            self.signatures.drop_lazy_vm_env,
            drop_lazy_vm_env as *const () as usize,
            &[self.activation, env_ptr],
        );
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
    }

    pub(super) fn find_ancestor_lazy_binding(
        &self,
        frame: &Frame<'_>,
        binding: usize,
    ) -> Option<(LazyVmEnvState, usize)> {
        if frame.vclosure_id.is_none() || self.vclosure_frames.is_empty() {
            return None;
        }
        let locator = &frame.function.code().bindings[binding];
        let boa_ast::scope::BindingLocatorScope::Stack(scope_idx) = locator.scope() else {
            return None;
        };
        let bidx = locator.binding_index() as usize;
        let end = if frame.vclosure_frame_pushed {
            self.vclosure_frames.len().saturating_sub(1)
        } else {
            self.vclosure_frames.len()
        };
        for vf in self.vclosure_frames[..end].iter().rev() {
            if vf.own_scope_stack_idx == Some(scope_idx)
                && let Some(ref lazy) = vf.lazy_vm_env
                && bidx < lazy.own_count
            {
                return Some((lazy.clone(), bidx));
            }
            if vf.vclosure_id.is_none() {
                break;
            }
        }
        None
    }

    /// Resolves `Step::LexicalThis` from the authoritative live lexical
    /// environment: either the innermost enclosing non-lexical virtual-closure
    /// host frame, or the captured environments on `frame.captured_callee`.
    pub(super) fn emit_lexical_this(&mut self, frame: &Frame<'_>, miss: Block) -> Pair {
        let enclosing_this = if frame.vclosure_id.is_some() && !self.vclosure_frames.is_empty() {
            let end = if frame.vclosure_frame_pushed {
                self.vclosure_frames.len().saturating_sub(1)
            } else {
                self.vclosure_frames.len()
            };
            let mut found = None;
            for vf in self.vclosure_frames[..end].iter().rev() {
                if !vf.is_lexical_this {
                    found = Some((
                        vf.has_virtual_this,
                        vf.is_strict,
                        vf.this_source,
                        vf.global_this_bits,
                    ));
                    break;
                }
                if vf.vclosure_id.is_none() {
                    break;
                }
            }
            found
        } else {
            None
        };
        if let Some((has_virtual_this, is_strict, this_source, global_this_bits)) = enclosing_this {
            if has_virtual_this {
                let failed = self.builder.ins().iconst(types::I8, 1);
                self.check(failed, miss);
                return self.immediate(JsValue::undefined().jit_bits());
            }
            let raw_this = match this_source {
                VClosureThisSource::Pair(pair) => pair,
                VClosureThisSource::Slot(slot) => slot.get(self.builder),
            };
            let resolved_bits = if is_strict {
                raw_this.bits
            } else {
                let tag = self.tag(raw_this.bits);
                let is_object = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    tag,
                    jit_tag(JsValue::JIT_FIRST_POINTER_TAG),
                );
                let check_nullish = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, WORD);
                self.builder.ins().brif(
                    is_object,
                    done,
                    &[raw_this.bits.into()],
                    check_nullish,
                    &[],
                );
                self.builder.switch_to_block(check_nullish);
                let not_nullish = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    tag,
                    jit_tag(JsValue::JIT_NULLISH_TAG),
                );
                self.check(not_nullish, miss);
                let global_bits = self.immediate(global_this_bits).bits;
                self.builder.ins().jump(done, &[global_bits.into()]);
                self.builder.switch_to_block(done);
                self.builder.block_params(done)[0]
            };
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.retain_loaded_bits_no_gc(resolved_bits, false, joined, miss);
            self.builder.switch_to_block(joined);
            return Pair {
                bits: self.builder.block_params(joined)[0],
            };
        }
        let out = self.call_result.values(self.builder, 1);
        let function = self.word(std::ptr::from_ref::<Function>(&**frame.function) as usize);
        let ok = self.helper(
            self.signatures.lexical_this,
            lexical_this as *const () as usize,
            &[function, frame.captured_callee.bits, out],
        );
        self.require_nonzero(ok, miss);
        let bits = self.builder.ins().load(WORD, MemFlags::trusted(), out, 0);
        let joined = self.builder.create_block();
        self.builder.append_block_param(joined, WORD);
        self.retain_loaded_bits_no_gc(bits, false, joined, miss);
        self.builder.switch_to_block(joined);
        Pair {
            bits: self.builder.block_params(joined)[0],
        }
    }

    pub(super) fn load_captured_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        transient: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        if let Some(ref lazy) = frame.lazy_vm_env
            && let Some(bidx) = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
        {
            let bidx = bidx as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                let mask = self.builder.use_var(lazy.init_mask);
                let initialized = self.builder.ins().band_imm(mask, bit_mask);
                self.require_nonzero(initialized, miss);
                return self.load_lazy_binding(lazy, bidx);
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            let ssa_val = self.load_lazy_binding(lazy, bidx);
            self.builder.ins().jump(done, &[ssa_val.bits.into()]);
            self.builder.switch_to_block(env_block);
            let env_val = self.load_captured(frame, binding, transient, no_gc_object, miss);
            self.builder.ins().jump(done, &[env_val.bits.into()]);
            self.builder.switch_to_block(done);
            return Pair::block_params(self.builder, done);
        }
        if let Some((ancestor_lazy, bidx)) = self.find_ancestor_lazy_binding(frame, binding) {
            let bit_mask = 1_i64 << bidx;
            let mask = self.builder.use_var(ancestor_lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            return self.load_lazy_binding(&ancestor_lazy, bidx);
        }
        self.load_captured(frame, binding, transient, no_gc_object, miss)
    }

    pub(super) fn store_captured_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        src: Pair,
        src_kind: WriteSrcKind,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env
            && let Some(bidx) = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
        {
            let bidx = bidx as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                let mask = self.builder.use_var(lazy.init_mask);
                let initialized = self.builder.ins().band_imm(mask, bit_mask);
                self.require_nonzero(initialized, miss);
                self.store_lazy_binding(lazy, bidx, src);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            self.store_lazy_binding(lazy, bidx, src);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            self.store_captured(frame, binding, src, src_kind, miss);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            return;
        }
        if let Some((ancestor_lazy, bidx)) = self.find_ancestor_lazy_binding(frame, binding) {
            let bit_mask = 1_i64 << bidx;
            let mask = self.builder.use_var(ancestor_lazy.init_mask);
            let initialized = self.builder.ins().band_imm(mask, bit_mask);
            self.require_nonzero(initialized, miss);
            self.store_lazy_binding(&ancestor_lazy, bidx, src);
            return;
        }
        self.store_captured(frame, binding, src, src_kind, miss);
    }

    pub(super) fn init_own_binding_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        value: Pair,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env {
            let bidx = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
                .expect("lazy own binding") as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                self.store_lazy_binding(lazy, bidx, value);
                let mask = self.builder.use_var(lazy.init_mask);
                let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
                self.builder.def_var(lazy.init_mask, next_mask);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            self.store_lazy_binding(lazy, bidx, value);
            let mask = self.builder.use_var(lazy.init_mask);
            let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
            self.builder.def_var(lazy.init_mask, next_mask);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
            let binding_word = self.word(binding);
            let slot = self.helper(
                self.signatures.read,
                init_frame_binding as *const () as usize,
                &[self.activation, function, binding_word, value.bits],
            );
            self.require_nonzero(slot, miss);
            if let Some(&var) = frame.captured_slots.get(&binding) {
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            return;
        }
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let binding_word = self.word(binding);
        let slot = self.helper(
            self.signatures.read,
            init_frame_binding as *const () as usize,
            &[self.activation, function, binding_word, value.bits],
        );
        self.require_nonzero(slot, miss);
        if let Some(&var) = frame.captured_slots.get(&binding) {
            self.builder.def_var(var, slot);
            self.nonzero.push(slot);
        }
    }

    pub(super) fn def_var_own_binding_at(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        binding: usize,
        miss: Block,
    ) {
        if let Some(ref lazy) = frame.lazy_vm_env {
            let bidx = frame
                .function
                .plan
                .own_binding_index(frame.function.code(), binding)
                .expect("lazy own binding") as usize;
            let bit_mask = 1_i64 << bidx;
            if !lazy.may_be_materialized[op_index] {
                // `values_slot[bidx]` is pre-initialized to `undefined` in the
                // prologue, so marking bit `bidx` initialized preserves any
                // prior parameter value and yields `undefined` otherwise.
                let mask = self.builder.use_var(lazy.init_mask);
                let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
                self.builder.def_var(lazy.init_mask, next_mask);
                return;
            }
            let active = self.builder.use_var(lazy.active);
            let env_block = self.builder.create_block();
            let ssa_block = self.builder.create_block();
            let done = self.builder.create_block();
            self.builder
                .ins()
                .brif(active, env_block, &[], ssa_block, &[]);
            self.builder.switch_to_block(ssa_block);
            let mask = self.builder.use_var(lazy.init_mask);
            let next_mask = self.builder.ins().bor_imm(mask, bit_mask);
            self.builder.def_var(lazy.init_mask, next_mask);
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(env_block);
            let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
            let binding_word = self.word(binding);
            let slot = self.helper(
                self.signatures.captured,
                def_var_binding as *const () as usize,
                &[self.activation, function, binding_word],
            );
            self.require_nonzero(slot, miss);
            if let Some(&var) = frame.captured_slots.get(&binding) {
                self.builder.def_var(var, slot);
                self.nonzero.push(slot);
            }
            self.builder.ins().jump(done, &[]);
            self.builder.switch_to_block(done);
            self.clobber_global_values();
            self.invalidate_slot_cache_all();
            return;
        }
        let function = self.word(std::ptr::from_ref(&**frame.function) as usize);
        let binding_word = self.word(binding);
        let slot = self.helper(
            self.signatures.captured,
            def_var_binding as *const () as usize,
            &[self.activation, function, binding_word],
        );
        self.require_nonzero(slot, miss);
        if let Some(&var) = frame.captured_slots.get(&binding) {
            self.builder.def_var(var, slot);
            self.nonzero.push(slot);
        }
        self.clobber_global_values();
        self.invalidate_slot_cache_all();
    }

    pub(super) fn fetch_captured_slot(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        binding: usize,
        miss: Block,
    ) -> Value {
        let use_frame_env = function.code().has_function_scope()
            && !function.plan.is_outer_captured(function.code(), binding);
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let binding = self.word(binding);
        let slot = if use_frame_env {
            self.helper(
                self.signatures.captured,
                frame_captured_slot as *const () as usize,
                &[self.activation, function, binding],
            )
        } else {
            self.helper(
                self.signatures.captured,
                captured_slot as *const () as usize,
                &[function, callee.bits, binding],
            )
        };
        self.require_nonzero(slot, miss);
        slot
    }

    pub(super) fn load_captured_batch_slot(
        &mut self,
        batch: &CapturedBatch,
        callee: Pair,
        offset: i32,
        on_fallback: impl FnOnce(&mut Self) -> Value,
    ) -> Value {
        let base = self.builder.use_var(batch.base_var);
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, WORD);
        self.builder.ins().brif(base, fast, &[], slow, &[]);
        self.builder.switch_to_block(fast);
        let loaded = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), base, offset);
        self.builder.ins().jump(done, &[loaded.into()]);
        self.builder.switch_to_block(slow);
        let cache_ptr = self.word(batch.cache_addr);
        let cached_callee = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(CapturedSlotsCache, callee_bits) as i32,
        );
        let cached_gen = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(CapturedSlotsCache, generation) as i32,
        );
        let cached_gc = self.builder.ins().load(
            WORD,
            MemFlags::trusted(),
            cache_ptr,
            offset_of!(CapturedSlotsCache, gc_epoch) as i32,
        );
        let gen_ptr = self.word(crate::environments::env_layout_gen_ptr() as usize);
        let cur_gen = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gen_ptr, 0);
        let gc_epoch_ptr = self.word(boa_gc::jit::collection_epoch_ptr() as usize);
        let cur_gc = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), gc_epoch_ptr, 0);
        let callee_eq = self
            .builder
            .ins()
            .icmp(IntCC::Equal, cached_callee, callee.bits);
        let gen_eq = self.builder.ins().icmp(IntCC::Equal, cached_gen, cur_gen);
        let gc_eq = self.builder.ins().icmp(IntCC::Equal, cached_gc, cur_gc);
        let callee_gen_eq = self.builder.ins().band(callee_eq, gen_eq);
        let hit_cond = self.builder.ins().band(callee_gen_eq, gc_eq);
        let cache_hit = self.builder.create_block();
        let cache_miss = self.builder.create_block();
        self.builder.set_cold_block(cache_miss);
        self.builder
            .ins()
            .brif(hit_cond, cache_hit, &[], cache_miss, &[]);
        self.builder.switch_to_block(cache_hit);
        let slots_base = self.word(batch.slots_addr);
        self.builder.def_var(batch.base_var, slots_base);
        let hit_slot = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), slots_base, offset);
        self.builder.ins().jump(done, &[hit_slot.into()]);
        self.builder.switch_to_block(cache_miss);
        let function_word = self.word(batch.function_word);
        let local_ptr = match batch.local_slots {
            Some(stack_slot) => self.builder.ins().stack_addr(WORD, stack_slot, 0),
            None => self.word(0),
        };
        let ret = self.helper(
            self.signatures.fetch_captured_batch,
            fetch_captured_slots_batch_cached as *const () as usize,
            &[
                self.activation,
                function_word,
                callee.bits,
                cache_ptr,
                local_ptr,
            ],
        );
        let miss_ok = self.builder.create_block();
        let miss_fallback = self.builder.create_block();
        self.builder.set_cold_block(miss_fallback);
        self.builder
            .ins()
            .brif(ret, miss_ok, &[], miss_fallback, &[]);
        self.builder.switch_to_block(miss_ok);
        self.builder.def_var(batch.base_var, ret);
        let miss_slot = self
            .builder
            .ins()
            .load(WORD, MemFlags::trusted(), ret, offset);
        self.builder.ins().jump(done, &[miss_slot.into()]);
        self.builder.switch_to_block(miss_fallback);
        let fetched = on_fallback(self);
        self.builder.ins().jump(done, &[fetched.into()]);
        self.builder.switch_to_block(done);
        let resolved = self.builder.block_params(done)[0];
        self.nonzero.push(resolved);
        resolved
    }

    pub(super) fn resolve_captured_slot(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        miss: Block,
    ) -> Value {
        if let Some(batch) = &frame.captured_batch
            && let Some(&idx) = batch.indices.get(&binding)
        {
            let offset = (idx * size_of::<*const JsValue>()) as i32;
            return self.load_captured_batch_slot(batch, frame.captured_callee, offset, |this| {
                this.fetch_captured_slot(frame.function, frame.captured_callee, binding, miss)
            });
        }
        if let Some(&var) = frame.captured_slots.get(&binding) {
            let cached = self.builder.use_var(var);
            let done = self.builder.create_block();
            self.builder.append_block_param(done, WORD);
            let slow = self.builder.create_block();
            self.builder.set_cold_block(slow);
            self.builder
                .ins()
                .brif(cached, done, &[cached.into()], slow, &[]);
            self.builder.switch_to_block(slow);
            let fetched =
                self.fetch_captured_slot(frame.function, frame.captured_callee, binding, miss);
            self.builder.def_var(var, fetched);
            self.nonzero.push(fetched);
            self.builder.ins().jump(done, &[fetched.into()]);
            self.builder.switch_to_block(done);
            let resolved = self.builder.block_params(done)[0];
            self.nonzero.push(resolved);
            self.builder.def_var(var, resolved);
            resolved
        } else {
            self.fetch_captured_slot(frame.function, frame.captured_callee, binding, miss)
        }
    }

    pub(super) fn load_captured(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        transient: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        let slot = self.resolve_captured_slot(frame, binding, miss);
        self.event(11);
        self.load_binding_slot(slot, transient, no_gc_object, miss)
    }

    pub(super) fn load_binding_slot(
        &mut self,
        slot: Value,
        transient: bool,
        no_gc_object: bool,
        miss: Block,
    ) -> Pair {
        if transient {
            let bits = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
            Pair { bits }
        } else {
            let joined = self.builder.create_block();
            self.builder.append_block_param(joined, WORD);
            self.retain_slot_no_gc(slot, no_gc_object, joined, miss);
            self.builder.switch_to_block(joined);
            Pair::block_params(self.builder, joined)
        }
    }

    pub(super) fn store_captured(
        &mut self,
        frame: &Frame<'_>,
        binding: usize,
        src: Pair,
        src_kind: WriteSrcKind,
        miss: Block,
    ) {
        if frame.captured_slots.contains_key(&binding)
            || frame
                .captured_batch
                .as_ref()
                .is_some_and(|batch| batch.indices.contains_key(&binding))
        {
            let slot = self.resolve_captured_slot(frame, binding, miss);
            let done = self.builder.create_block();
            self.emit_write_slot(slot, src, src_kind, false, false, done);
            self.builder.switch_to_block(done);
            return;
        }
        let use_frame_env = frame.function.code().has_function_scope()
            && !frame
                .function
                .plan
                .is_outer_captured(frame.function.code(), binding);
        let function = self.word(std::ptr::from_ref::<Function>(&**frame.function) as usize);
        let binding = self.word(binding);
        let wrote = if use_frame_env {
            self.helper(
                self.signatures.write_captured,
                frame_write_captured as *const () as usize,
                &[self.activation, function, binding, src.bits],
            )
        } else {
            self.helper(
                self.signatures.write_captured,
                write_captured as *const () as usize,
                &[function, frame.captured_callee.bits, binding, src.bits],
            )
        };
        self.require_nonzero(wrote, miss);
    }

    pub(super) fn load_global_slow(
        &mut self,
        function: &Gc<Function>,
        callee: Pair,
        cache: usize,
        miss: Block,
    ) -> Pair {
        let function = self.word(std::ptr::from_ref::<Function>(&**function) as usize);
        let cache = self.word(cache);
        let owner = self.helper(
            self.signatures.read,
            global as *const () as usize,
            &[self.activation, function, callee.bits, cache],
        );
        self.require_nonzero(owner, miss);
        self.root_value(owner)
    }
}

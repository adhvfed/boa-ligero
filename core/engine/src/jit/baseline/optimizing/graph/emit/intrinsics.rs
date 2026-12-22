//! Calls to builtins that are emitted inline.

use super::*;

impl Emitter<'_, '_> {
    /// Convert only values that cannot invoke user code or throw. A miss
    /// resumes the caller's original instruction with its inputs intact.
    pub(super) fn primitive_string<const ROOT_STRING: bool>(
        &mut self,
        input: Pair,
        miss: Block,
    ) -> Pair {
        let bits = self.helper(
            self.signatures.clone,
            to_string_primitive::<ROOT_STRING> as *const () as usize,
            &[self.activation, input.bits],
        );
        self.require_nonzero(bits, miss);
        self.invalidate_slot_cache_gc();
        Pair { bits }
    }

    /// Compute a call of a built-in function. The guard on the function word
    /// comes first, so any other callee leaves with the call still pending.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn intrinsic_call(
        &mut self,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        argc: usize,
        callee: u64,
        kind: Intrinsic,
        miss: Block,
    ) {
        let first = op.depth - argc - 2;
        let function = frame.operands[first + 1].get(self.builder);
        let other = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, function.bits, callee as i64);
        self.check(other, miss);
        self.dependencies
            .intrinsic_sites
            .push((frame.function.code().debug_id, op.pc));
        let result = match kind {
            Intrinsic::MathRandom => {
                let value = self.helper(
                    self.signatures.math_random,
                    math_random as *const () as usize,
                    &[],
                );
                Pair {
                    bits: self.float_bits(value),
                }
            }
            Intrinsic::MathPow => {
                let base = frame.operands[first + 2].get(self.builder);
                let exponent = frame.operands[first + 3].get(self.builder);
                let base_ty = frame.types.operand(op_index, first + 2);
                let exp_ty = frame.types.operand(op_index, first + 3);
                let base = self.number_typed(base, base_ty, miss);
                let const_exp = match exp_ty {
                    KnownType::Const(bits) => {
                        let kind = bits & JsValue::JIT_KIND_MASK;
                        match kind.cmp(&JsValue::JIT_INT32_TAG) {
                            std::cmp::Ordering::Equal => Some(f64::from(bits as i32)),
                            std::cmp::Ordering::Less => Some(f64::from_bits(bits)),
                            std::cmp::Ordering::Greater => None,
                        }
                    }
                    _ => None,
                };
                let value = match const_exp {
                    Some(0.0) => self.builder.ins().f64const(1.0),
                    Some(1.0) => base,
                    Some(2.0) => self.builder.ins().fmul(base, base),
                    Some(3.0) => {
                        let sq = self.builder.ins().fmul(base, base);
                        self.builder.ins().fmul(sq, base)
                    }
                    Some(0.5) => {
                        // A positive half exponent uses the principal square root.
                        // JavaScript maps both signed zeros to +0 and -∞ to +∞.
                        let zero = self.builder.ins().f64const(0.0);
                        let negative_infinity = self.builder.ins().f64const(f64::NEG_INFINITY);
                        let positive_infinity = self.builder.ins().f64const(f64::INFINITY);
                        let is_negative_infinity =
                            self.builder
                                .ins()
                                .fcmp(FloatCC::Equal, base, negative_infinity);
                        let unsigned_zero = self.builder.ins().fadd(base, zero);
                        let root = self.builder.ins().sqrt(unsigned_zero);
                        self.builder
                            .ins()
                            .select(is_negative_infinity, positive_infinity, root)
                    }
                    _ => {
                        let known_exp_i32 = if exp_ty.is_int32() {
                            Some(self.builder.ins().ireduce(types::I32, exponent.bits))
                        } else {
                            self.value_knowledge.int32.get(&exponent.bits).copied()
                        };
                        let zero = self.builder.ins().f64const(0.0);
                        let done_block = self.builder.create_block();
                        self.builder.append_block_param(done_block, types::F64);
                        let int_pow_entry = self.builder.create_block();
                        self.builder.append_block_param(int_pow_entry, types::I32);
                        let slow_block = self.builder.create_block();
                        self.builder.set_cold_block(slow_block);
                        let sq_block = self.builder.create_block();
                        let exponent_f64 = if let Some(exp_i32) = known_exp_i32 {
                            // Fast path 1: `(+0.0) ** y === +0.0` for `y > 0`.
                            let base_bits = self.builder.ins().bitcast(WORD, MemFlags::new(), base);
                            let base_is_pos_zero =
                                self.builder.ins().icmp_imm(IntCC::Equal, base_bits, 0);
                            let exp_pos =
                                self.builder
                                    .ins()
                                    .icmp_imm(IntCC::SignedGreaterThan, exp_i32, 0);
                            let fast_pos_zero = self.builder.ins().band(base_is_pos_zero, exp_pos);
                            let check_exp = self.builder.create_block();
                            self.builder.ins().brif(
                                fast_pos_zero,
                                done_block,
                                &[zero.into()],
                                check_exp,
                                &[],
                            );

                            // Fast path 2: `x ** 2 === x * x`.
                            self.builder.switch_to_block(check_exp);
                            let is_two = self.builder.ins().icmp_imm(IntCC::Equal, exp_i32, 2);
                            let check_int = self.builder.create_block();
                            self.builder
                                .ins()
                                .brif(is_two, sq_block, &[], check_int, &[]);

                            // Fast path 3: positive integer exponents in `1..=65536`.
                            self.builder.switch_to_block(check_int);
                            let exp_minus_one = self.builder.ins().iadd_imm(exp_i32, -1);
                            let is_fast_int = self.builder.ins().icmp_imm(
                                IntCC::UnsignedLessThanOrEqual,
                                exp_minus_one,
                                65535,
                            );
                            self.builder.ins().brif(
                                is_fast_int,
                                int_pow_entry,
                                &[exp_i32.into()],
                                slow_block,
                                &[],
                            );
                            None
                        } else {
                            let exponent = self.number_typed(exponent, exp_ty, miss);
                            let two = self.builder.ins().f64const(2.0);
                            // Fast path 1: `(+0.0) ** y === +0.0` for every ordered `y > 0`.
                            let base_bits = self.builder.ins().bitcast(WORD, MemFlags::new(), base);
                            let base_is_pos_zero =
                                self.builder.ins().icmp_imm(IntCC::Equal, base_bits, 0);
                            let exp_pos =
                                self.builder
                                    .ins()
                                    .fcmp(FloatCC::GreaterThan, exponent, zero);
                            let fast_pos_zero = self.builder.ins().band(base_is_pos_zero, exp_pos);
                            let check_exp = self.builder.create_block();
                            self.builder.ins().brif(
                                fast_pos_zero,
                                done_block,
                                &[zero.into()],
                                check_exp,
                                &[],
                            );

                            // Fast path 2: `x ** 2 === x * x`.
                            self.builder.switch_to_block(check_exp);
                            let is_two = self.builder.ins().fcmp(FloatCC::Equal, exponent, two);
                            let check_int = self.builder.create_block();
                            self.builder
                                .ins()
                                .brif(is_two, sq_block, &[], check_int, &[]);

                            // Fast path 3: positive integer exponents in 1..=65536 via
                            // exponentiation by squaring (at most 16 iterations).
                            self.builder.switch_to_block(check_int);
                            let one = self.builder.ins().f64const(1.0);
                            let max_fast = self.builder.ins().f64const(65536.0);
                            let trunc_exp = self.builder.ins().trunc(exponent);
                            let is_int =
                                self.builder.ins().fcmp(FloatCC::Equal, trunc_exp, exponent);
                            let ge_one =
                                self.builder
                                    .ins()
                                    .fcmp(FloatCC::GreaterThanOrEqual, exponent, one);
                            let le_max = self.builder.ins().fcmp(
                                FloatCC::LessThanOrEqual,
                                exponent,
                                max_fast,
                            );
                            let in_range = self.builder.ins().band(ge_one, le_max);
                            let is_fast_int = self.builder.ins().band(is_int, in_range);
                            let conv_block = self.builder.create_block();
                            self.builder
                                .ins()
                                .brif(is_fast_int, conv_block, &[], slow_block, &[]);
                            self.builder.switch_to_block(conv_block);
                            let n_init = self.builder.ins().fcvt_to_uint_sat(types::I32, exponent);
                            self.builder.ins().jump(int_pow_entry, &[n_init.into()]);
                            Some(exponent)
                        };

                        self.builder.switch_to_block(sq_block);
                        let squared = self.builder.ins().fmul(base, base);
                        self.builder.ins().jump(done_block, &[squared.into()]);

                        self.builder.switch_to_block(int_pow_entry);
                        let n_init = self.builder.block_params(int_pow_entry)[0];
                        let one = self.builder.ins().f64const(1.0);
                        let loop_head = self.builder.create_block();
                        self.builder.append_block_param(loop_head, types::F64);
                        self.builder.append_block_param(loop_head, types::F64);
                        self.builder.append_block_param(loop_head, types::I32);
                        self.builder
                            .ins()
                            .jump(loop_head, &[one.into(), base.into(), n_init.into()]);

                        self.builder.switch_to_block(loop_head);
                        let acc = self.builder.block_params(loop_head)[0];
                        let cur = self.builder.block_params(loop_head)[1];
                        let n = self.builder.block_params(loop_head)[2];
                        let odd_bit = self.builder.ins().band_imm(n, 1);
                        let is_odd = self.builder.ins().icmp_imm(IntCC::NotEqual, odd_bit, 0);
                        let acc_mul = self.builder.ins().fmul(acc, cur);
                        let next_acc = self.builder.ins().select(is_odd, acc_mul, acc);
                        let next_n = self.builder.ins().ushr_imm(n, 1);
                        let cont = self.builder.create_block();
                        self.builder
                            .ins()
                            .brif(next_n, cont, &[], done_block, &[next_acc.into()]);

                        self.builder.switch_to_block(cont);
                        let next_cur = self.builder.ins().fmul(cur, cur);
                        self.builder.ins().jump(
                            loop_head,
                            &[next_acc.into(), next_cur.into(), next_n.into()],
                        );

                        self.builder.switch_to_block(slow_block);
                        let slow_exp = exponent_f64.unwrap_or_else(|| {
                            let exp_i32 = known_exp_i32.expect("known int32 exponent");
                            self.builder.ins().fcvt_from_sint(types::F64, exp_i32)
                        });
                        let slow_val = self.helper(
                            self.signatures.math_pow,
                            math_pow as *const () as usize,
                            &[base, slow_exp],
                        );
                        self.builder.ins().jump(done_block, &[slow_val.into()]);
                        self.builder.switch_to_block(done_block);
                        self.builder.block_params(done_block)[0]
                    }
                };
                Pair {
                    bits: self.float_bits(value),
                }
            }
            Intrinsic::ArrayPush => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let receiver_ty = frame.types.operand(op_index, first);
                let arg_ty = frame.types.operand(op_index, first + 2);
                let recv_class = frame.classes.operand(op_index, first);
                if let Some(va) = frame.virtual_array_of(recv_class) {
                    let meta = Box::new(ArrayProtoMeta::new(&frame.function.realm));
                    let fast_ptrs = meta.inline_fast_ptrs();
                    self.dependencies.array_proto_metas.push(meta);
                    self.emit_array_push_virtual(va, argument, arg_ty, fast_ptrs, miss)
                } else {
                    let recv_alias = self.alias_for_class(frame, recv_class);
                    let array_shape_inline = frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .jit_raw_shape(true);
                    let known_inline_array =
                        receiver_ty.as_object_shape() == Some(array_shape_inline);
                    let known_array = (recv_alias != 0)
                        .then(|| self.known_arrays.get(&recv_alias).copied())
                        .flatten()
                        .or(known_inline_array.then_some(KnownArray::Static));
                    let record_var = (recv_alias != 0 && known_array.is_none())
                        .then(|| self.builder.declare_var(types::I8));
                    let recv_facts = frame.class_facts.get(&recv_class).copied();
                    let meta = Box::new(ArrayProtoMeta::new(&frame.function.realm));
                    let fast_ptrs = meta.inline_fast_ptrs();
                    let meta_addr = std::ptr::from_ref(&*meta) as usize;
                    self.dependencies.array_proto_metas.push(meta);
                    let cached_len = (recv_alias != 0)
                        .then(|| {
                            self.slot_cache
                                .get(&(recv_alias, StaticJsStrings::LENGTH))
                                .filter(|entry| entry.non_owning)
                                .map(|entry| entry.value.bits)
                        })
                        .flatten();
                    let out = self.emit_array_push(
                        receiver,
                        receiver_ty,
                        known_array,
                        record_var,
                        recv_facts,
                        argument,
                        arg_ty,
                        fast_ptrs,
                        meta_addr,
                        cached_len,
                        miss,
                    );
                    if let Some(var) = record_var {
                        self.known_arrays
                            .insert(recv_alias, KnownArray::Guarded(var));
                    } else if known_inline_array && recv_alias != 0 {
                        self.known_arrays
                            .entry(recv_alias)
                            .or_insert(KnownArray::Static);
                    }
                    self.slot_cache_mutated.record_index_or_length();
                    self.slot_cache_allocated = true;
                    self.downgrade_hoisted_dense_arrays();
                    self.slot_cache.retain(|_, entry| {
                        entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                    });
                    out
                }
            }
            Intrinsic::ArrayPop => {
                let receiver = frame.operands[first].get(self.builder);
                let receiver_ty = frame.types.operand(op_index, first);
                let recv_class = frame.classes.operand(op_index, first);
                let no_gc_object = self.no_gc || frame.no_gc_object_loads.contains(&op.pc);
                if let Some(va) = frame.virtual_array_of(recv_class) {
                    self.emit_array_pop_virtual(va, no_gc_object, miss)
                } else {
                    let recv_alias = self.alias_for_class(frame, recv_class);
                    let array_shape = frame
                        .function
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape();
                    let array_shape_inline = array_shape.jit_raw_shape(true);
                    let known_inline_array =
                        receiver_ty.as_object_shape() == Some(array_shape_inline);
                    let known_array = (recv_alias != 0)
                        .then(|| self.known_arrays.get(&recv_alias).copied())
                        .flatten()
                        .or(known_inline_array.then_some(KnownArray::Static));
                    let record_var = (recv_alias != 0 && known_array.is_none())
                        .then(|| self.builder.declare_var(types::I8));
                    let recv_facts = frame.class_facts.get(&recv_class).copied();
                    let array_shape_addr = array_shape.to_addr_usize();
                    let cached_len = (recv_alias != 0)
                        .then(|| {
                            self.slot_cache
                                .get(&(recv_alias, StaticJsStrings::LENGTH))
                                .filter(|entry| entry.non_owning)
                                .map(|entry| entry.value.bits)
                        })
                        .flatten();
                    let out = self.emit_array_pop(
                        receiver,
                        receiver_ty,
                        known_array,
                        record_var,
                        recv_facts,
                        array_shape_addr,
                        cached_len,
                        no_gc_object,
                        miss,
                    );
                    if let Some(var) = record_var {
                        self.known_arrays
                            .insert(recv_alias, KnownArray::Guarded(var));
                    } else if known_inline_array && recv_alias != 0 {
                        self.known_arrays
                            .entry(recv_alias)
                            .or_insert(KnownArray::Static);
                    }
                    self.slot_cache_mutated.record_index_or_length();
                    self.slot_cache_allocated = true;
                    self.downgrade_hoisted_dense_arrays();
                    self.slot_cache.retain(|_, entry| {
                        entry.kind == SlotCacheKind::Rooted && !entry.is_index_or_length
                    });
                    out
                }
            }
            Intrinsic::StringCharCodeAt => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let bits = self.helper(
                    self.signatures.string_char_code_at,
                    string_char_code_at as *const () as usize,
                    &[receiver.bits, argument.bits],
                );
                let failed = self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    bits,
                    JsValue::null().jit_bits() as i64,
                );
                self.check(failed, miss);
                Pair { bits }
            }
            Intrinsic::StringCharAt => {
                let receiver = frame.operands[first].get(self.builder);
                let argument = frame.operands[first + 2].get(self.builder);
                let owner = self.helper(
                    self.signatures.string_char_at,
                    string_char_at as *const () as usize,
                    &[self.activation, receiver.bits, argument.bits],
                );
                self.require_nonzero(owner, miss);
                self.invalidate_slot_cache_gc();
                self.root_value(owner)
            }
            Intrinsic::String => {
                let arg = frame.operands[first + 2].get(self.builder);
                self.primitive_string::<false>(arg, miss)
            }
            Intrinsic::Sqrt
            | Intrinsic::Floor
            | Intrinsic::Ceil
            | Intrinsic::Trunc
            | Intrinsic::Abs
            | Intrinsic::Min
            | Intrinsic::Max => {
                let mut numbers = Vec::with_capacity(argc);
                for index in 0..argc {
                    let argument = frame.operands[first + 2 + index].get(self.builder);
                    let ty = frame.types.operand(op_index, first + 2 + index);
                    numbers.push(self.number_typed(argument, ty, miss));
                }
                let value = match kind {
                    Intrinsic::Sqrt => self.builder.ins().sqrt(numbers[0]),
                    Intrinsic::Floor => self.builder.ins().floor(numbers[0]),
                    Intrinsic::Ceil => self.builder.ins().ceil(numbers[0]),
                    Intrinsic::Trunc => self.builder.ins().trunc(numbers[0]),
                    Intrinsic::Abs => self.builder.ins().fabs(numbers[0]),
                    Intrinsic::Min => self.builder.ins().fmin(numbers[0], numbers[1]),
                    Intrinsic::Max => self.builder.ins().fmax(numbers[0], numbers[1]),
                    _ => unreachable!(),
                };
                if kind == Intrinsic::Sqrt {
                    Pair {
                        bits: self.float_bits(value),
                    }
                } else {
                    self.number_value(value)
                }
            }
        };
        frame.operands[first].set(self.builder, result);
    }

    /// Box a double. A value that is an int32 and not `-0` becomes an int32,
    /// so that an array index or a bitwise operation does not leave.
    pub(super) fn number_value(&mut self, value: Value) -> Pair {
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, value);
        let back = self.builder.ins().fcvt_from_sint(types::F64, integer);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, back, value);
        let raw = self.builder.ins().bitcast(WORD, MemFlags::new(), value);
        let negative_zero = self.builder.ins().icmp_imm(IntCC::Equal, raw, i64::MIN);
        let not_negative_zero = self.builder.ins().bxor_imm(negative_zero, 1);
        let as_integer = self.builder.ins().band(exact, not_negative_zero);
        let integer = self.integer_value(integer).bits;
        let double = self.float_bits(value);
        let bits = self.builder.ins().select(as_integer, integer, double);
        Pair { bits }
    }

    #[allow(clippy::large_types_passed_by_value)]
    pub(super) fn one_call(
        &mut self,
        target: &Call,
        entry: FrameEntry<'_>,
        saved: &Snapshot,
        miss: Block,
        is_tail_call: bool,
        callee_known_bits: Option<u64>,
    ) {
        let FrameEntry {
            inputs,
            depth: caller_depth,
            returns,
            callers,
            caller_exit,
            ..
        } = entry;
        let lean_native_contract = match target {
            Call::Native(function, _, false, Some(st), _)
                if self.has_lean_callees && st.is_lean_active() =>
            {
                st.lean_contract()
                    .filter(|lean| lean.arguments == function.key.arguments)
            }
            _ => None,
        };
        let depth = self.builder.ins().iadd_imm(caller_depth, 1);
        if !matches!(target, Call::Inline(..)) {
            let lean_inline_depth = if matches!(target, Call::SelfRecursive(_))
                && self.lean_self_entry
                && self.self_inline_depth > 1
            {
                self.self_inline_depth
            } else if let Some(lean) = lean_native_contract {
                lean.inline_depth.max(1)
            } else {
                1
            };
            if is_tail_call {
                self.emit_tail_call_depth_check(depth, miss);
                if lean_inline_depth > 1 {
                    let deepest = self
                        .builder
                        .ins()
                        .iadd_imm(depth, (lean_inline_depth - 1) as i64);
                    let max_depth = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        self.activation,
                        offset_of!(Activation, max_depth) as i32,
                    );
                    let overflow =
                        self.builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThan, deepest, max_depth);
                    self.check(overflow, miss);
                }
            } else {
                let check_depth = if lean_inline_depth > 1 {
                    self.builder
                        .ins()
                        .iadd_imm(depth, (lean_inline_depth - 1) as i64)
                } else {
                    depth
                };
                let max_depth = self.builder.ins().load(
                    WORD,
                    MemFlags::trusted(),
                    self.activation,
                    offset_of!(Activation, max_depth) as i32,
                );
                let overflow =
                    self.builder
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, check_depth, max_depth);
                self.check(overflow, miss);
            }
        }
        #[cfg(test)]
        if !self.no_gc
            && !matches!(target, Call::Inline(_, sub) if !sub.may_allocate_gc)
            && !matches!(target, Call::Native(_, _, _, _, true))
        {
            let marker = self.builder.ins().iconst(types::I8, 0);
            self.invoke(
                self.signatures.event,
                runtime::collect_at_call as *const () as usize,
                &[self.activation, marker],
            );
        }
        match target {
            Call::Inline(function, selected) => {
                self.dependencies.inlined_callers.push(function.key);
                self.event(0);
                let mut callers = callers.to_vec();
                callers.push(saved);
                self.function(
                    function,
                    selected,
                    FrameEntry {
                        depth,
                        callers: &callers,
                        ..entry
                    },
                );
            }
            Call::Native(function, target, callee_materializes, shape_target, callee_no_gc) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.dependencies.targets.push(Rc::clone(target));
                let (indirect_entry, lean_native, clobber, guarded_no_gc) =
                    if let Some(st) = shape_target {
                        self.dependencies.shape_targets.push(Rc::clone(st));
                        if let Some(lean) = lean_native_contract {
                            self.record_lean_callee(st, lean);
                            (
                                None,
                                Some((st.lean_entry_ptr(), lean, callee_known_bits)),
                                CallClobber::TargetShapePreserving(st.as_ref()),
                                false,
                            )
                        } else {
                            let entry_slot = self.word(st.entry_ptr() as usize);
                            let callee_entry =
                                self.builder
                                    .ins()
                                    .load(WORD, MemFlags::trusted(), entry_slot, 0);
                            self.require_nonzero(callee_entry, miss);
                            (
                                Some(callee_entry),
                                None,
                                CallClobber::TargetShapePreserving(st.as_ref()),
                                false,
                            )
                        }
                    } else {
                        let (entry_slot, clobber, guarded_no_gc) = if *callee_materializes {
                            (
                                self.word(target.entry_ptr() as usize),
                                CallClobber::Full,
                                false,
                            )
                        } else if *callee_no_gc {
                            self.dependencies.no_gc_targets.push(Rc::clone(target));
                            (
                                self.word(target.no_gc_entry_ptr() as usize),
                                CallClobber::Full,
                                true,
                            )
                        } else {
                            self.dependencies.pure_targets.push(Rc::clone(target));
                            (
                                self.word(target.pure_entry_ptr() as usize),
                                CallClobber::Full,
                                false,
                            )
                        };
                        let callee_entry =
                            self.builder
                                .ins()
                                .load(WORD, MemFlags::trusted(), entry_slot, 0);
                        self.require_nonzero(callee_entry, miss);
                        (Some(callee_entry), None, clobber, guarded_no_gc)
                    };
                let reclaim_roots = !self.no_gc
                    && (self.self_recursive
                        || self.reclaims_roots
                        || target.recursive.get()
                        || !target.is_active()
                        || saved.has_loop_count
                        || function.plan.has_loop_count);
                let return_ty = shape_target
                    .as_ref()
                    .map_or(KnownType::Any, |st| st.return_type.get());
                self.emit_native_call(
                    indirect_entry,
                    lean_native,
                    *callee_materializes,
                    reclaim_roots,
                    guarded_no_gc,
                    return_ty,
                    clobber,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    caller_exit,
                    miss,
                );
            }
            Call::SelfRecursive(function) => {
                self.dependencies.functions.push(Gc::clone(function));
                let clobber = if !self.self_materializes && self.self_preserves_shapes {
                    CallClobber::SelfShapePreserving
                } else {
                    CallClobber::Full
                };
                self.emit_native_call(
                    None,
                    None,
                    self.self_materializes,
                    !self.no_gc,
                    self.no_gc,
                    self.self_return_type,
                    clobber,
                    inputs,
                    caller_depth,
                    depth,
                    returns,
                    saved,
                    callers,
                    caller_exit,
                    miss,
                );
            }
            Call::NativeVmFrame(function, target) => {
                self.dependencies.functions.push(Gc::clone(function));
                self.dependencies.targets.push(Rc::clone(target));
                let entry_slot = self.word(target.entry_ptr() as usize);
                let callee_entry =
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), entry_slot, 0);
                self.require_nonzero(callee_entry, miss);
                let input_ptr = self.spill_call_inputs(inputs, miss);
                let (prev, prev_env) = self.push_active_frames(callers, saved, caller_depth, false);
                let object_base = self.root_count::<true>();
                let owned_base = self.root_count::<false>();
                let result = self.call_result.values(self.builder, 1);
                let argc_word = self.word(inputs.len().saturating_sub(2));
                self.event(1);
                let pre_call_gen = (self.const_mask_cache_addr != 0
                    || !self.captured_slots.is_empty()
                    || !self.captured_batch_vars.is_empty())
                .then(|| {
                    let gen_ptr = self.word(self.const_gen_addr);
                    self.builder
                        .ins()
                        .load(WORD, MemFlags::trusted(), gen_ptr, 0)
                });
                let helper = self.word(runtime::call_native_vm_frame as *const () as usize);
                let caller_stack = callers
                    .iter()
                    .map(|s| unsafe { (*s.function).frame_stack() })
                    .sum::<usize>()
                    + unsafe { (*saved.function).frame_stack() };
                let saved_remaining = self.subtract_remaining_stack(caller_stack);
                self.object_roots_emitted = self.object_roots_emitted.wrapping_add(1);
                self.owned_roots_emitted = self.owned_roots_emitted.wrapping_add(1);
                let call = self.builder.ins().call_indirect(
                    self.signatures.call_native_vm_frame,
                    helper,
                    &[
                        self.activation,
                        input_ptr,
                        argc_word,
                        callee_entry,
                        depth,
                        result,
                    ],
                );
                self.restore_remaining_stack(saved_remaining);
                self.mark_field_rep_dirty_any();
                self.mark_const_deps_dirty();
                self.builder.ins().store(
                    MemFlags::trusted(),
                    prev,
                    self.activation,
                    offset_of!(Activation, active_frame) as i32,
                );
                if let Some(prev_env) = prev_env {
                    self.builder.ins().store(
                        MemFlags::trusted(),
                        prev_env,
                        self.activation,
                        offset_of!(Activation, active_environments) as i32,
                    );
                }
                let status = self.builder.inst_results(call)[0];
                let ok = self.builder.ins().icmp_imm(IntCC::Equal, status, 1);
                let complete = self.builder.create_block();
                let not_ok = self.builder.create_block();
                self.builder.set_cold_block(not_ok);
                self.builder.ins().brif(ok, complete, &[], not_ok, &[]);

                self.builder.switch_to_block(not_ok);
                let zero_side_effects = self.builder.ins().icmp_imm(IntCC::Equal, status, 2);
                let failed = self.builder.create_block();
                self.builder.set_cold_block(failed);
                self.builder
                    .ins()
                    .brif(zero_side_effects, miss, &[], failed, &[]);

                self.builder.switch_to_block(failed);
                self.emit_materialize_vclosure_chain(false);
                self.finish_exit(caller_exit, &mut FxHashMap::default());

                self.builder.switch_to_block(complete);
                self.clobber_after_native_call_full(pre_call_gen);
                let value = Pair::load(self.builder, result, 0);
                let value =
                    self.release_call_roots(value, Some(object_base), owned_base, KnownType::Any);
                self.builder.ins().jump(returns, &[value.bits.into()]);
            }
        }
    }
}

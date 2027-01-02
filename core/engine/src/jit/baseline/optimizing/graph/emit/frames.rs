//! The state of one inlined frame, and the snapshots taken of it.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum RootBases {
    Static(Value, Value),
    Dynamic(Variable, Variable),
}

pub(super) struct SelfTailCallState {
    pub(super) pcs: FxHashSet<u32>,
    /// Mutable `inputs[0..argc+2]` (`input_slots[1]` stays invariant `callee`).
    pub(super) input_slots: Vec<Slot>,
    /// Stack buffer `[NativeValue; argc + 2]` kept in sync for `SnapshotInputs::Stack`
    /// on non-lean tail-recursive functions so wide functions don't keep all inputs live
    /// across every cold exit block.
    pub(super) input_buf: Option<StackSlot>,
    /// Root counts captured once before `blocks[&0]` for tail-call root compaction.
    pub(super) entry_root_bases: Option<(Value, Value)>,
    /// Stack buffer of `argc + 1` owner pointers for `compact_loop_roots`.
    pub(super) compact_buf: StackSlot,
}

pub(super) struct CapturedBatch {
    /// Holds `slots_addr` or `stack_addr(local_slots)` when validated for
    /// `frame.captured_callee` and current `const_gen`, or `0` before first use /
    /// after invalidation.
    pub(super) base_var: Variable,
    pub(super) cache_addr: usize,
    pub(super) slots_addr: usize,
    pub(super) local_slots: Option<StackSlot>,
    pub(super) function_word: usize,
    pub(super) count: usize,
    pub(super) indices: FxHashMap<usize, usize>,
}

#[derive(Clone)]
pub(super) struct LazyVmEnvState {
    pub(super) env_slot: StackSlot,
    pub(super) active: Variable,
    pub(super) init_mask: Variable,
    pub(super) own_count: usize,
    pub(super) args_slot: StackSlot,
    pub(super) values_slot: StackSlot,
    pub(super) out_slots_slot: StackSlot,
    pub(super) may_be_materialized: Vec<bool>,
}

#[derive(Clone, Copy)]
pub(super) struct VClosureDefState {
    pub(super) fn_index: usize,
    pub(super) own_binding_index: Option<u32>,
    pub(super) defining_function_ptr: usize,
    pub(super) defined_var: Variable,
    pub(super) stored_var: Variable,
    /// Single `[NativeValue; 1]` stack slot holding `(bits, owner)` once
    /// materialized on a cold deopt path (`owner == 0` while unmaterialized).
    pub(super) materialized_slot: StackSlot,
}

#[derive(Clone, Copy)]
pub(super) enum VClosureThisSource {
    Pair(Pair),
    Slot(Slot),
}

#[derive(Clone)]
pub(super) struct ActiveVClosureFrame {
    pub(super) vclosure_id: Option<u32>,
    pub(super) function_ptr: usize,
    pub(super) captured_callee: Pair,
    pub(super) own_scope_stack_idx: Option<u32>,
    pub(super) lazy_vm_env: Option<LazyVmEnvState>,
    pub(super) defined_vclosures: Vec<u32>,
    pub(super) is_lexical_this: bool,
    pub(super) is_strict: bool,
    pub(super) has_virtual_this: bool,
    pub(super) this_source: VClosureThisSource,
    pub(super) global_this_bits: u64,
}

pub(super) struct VClosureTailTarget {
    pub(super) entry_block: Block,
    pub(super) input_slots: Vec<Slot>,
    pub(super) depth_var: Variable,
    pub(super) has_sloppy_tail: bool,
    pub(super) frame_stack: usize,
    pub(super) inline_stack: usize,
    pub(super) entry_root_bases: Option<(Variable, Variable)>,
    pub(super) compact_buf: StackSlot,
    pub(super) vclosure_frame_depth: usize,
}

impl Frame<'_> {
    pub(super) fn current_depth(&self, builder: &mut FunctionBuilder<'_>) -> Value {
        self.vclosure_tail_depth_var
            .map_or(self.depth, |var| builder.use_var(var))
    }

    pub(super) fn in_loop(&self, pc: u32) -> bool {
        self.loop_max_pc
            .iter()
            .any(|(&start, &end)| (start..=end).contains(&pc))
    }

    pub(super) fn input(&self, builder: &mut FunctionBuilder<'_>, index: usize) -> Option<Pair> {
        if let Some(ref tco) = self.self_tail_call {
            tco.input_slots.get(index).map(|slot| slot.get(builder))
        } else if let Some(ref slots) = self.vclosure_tail_input_slots {
            slots.get(index).map(|slot| slot.get(builder))
        } else {
            self.inputs.get(index).copied()
        }
    }

    pub(super) fn root_bases_values(
        &self,
        builder: &mut FunctionBuilder<'_>,
    ) -> Option<(Value, Value)> {
        self.root_bases.map(|bases| match bases {
            RootBases::Static(objects, owned) => (objects, owned),
            RootBases::Dynamic(objects, owned) => {
                (builder.use_var(objects), builder.use_var(owned))
            }
        })
    }

    pub(super) fn lookup_alias(&self, class: u32) -> u32 {
        if class == 0 {
            return 0;
        }
        self.class_aliases
            .borrow()
            .get(&class)
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn reg_type(
        &self,
        op_index: usize,
        operand: crate::vm::opcode::RegisterOperand,
    ) -> KnownType {
        let ty = self.types.register(op_index, operand);
        if matches!(self.registers[usize::from(operand)], RegSlot::F64(_)) && !ty.is_float() {
            return KnownType::Float;
        }
        if !matches!(ty, KnownType::Const(_)) {
            let class = self.classes.register(op_index, operand);
            if class != 0
                && let Some(&const_ty) = self.const_types.borrow().get(&class)
            {
                return const_ty;
            }
        }
        ty
    }
}

pub(super) struct CallerExit {
    pub(super) block: Block,
    /// Unique virtual objects passed into the callee as inputs; `block` takes
    /// a word parameter for each entry in order.
    pub(super) shared_virtuals: Vec<(u32, VirtualObject)>,
    /// Unique virtual arrays passed into the callee (directly or via `deferred_array`);
    /// `block` takes a word parameter for each entry after `shared_virtuals`.
    pub(super) shared_virtual_arrays: Vec<(u32, VirtualArray)>,
}

/// State carried between visits to one inlined closure call site.
#[derive(Clone, Copy)]
pub(super) struct LoopCallee {
    pub(super) bits: Variable,
    pub(super) batch: Variable,
}

#[derive(Clone, Copy)]
pub(super) struct FrameEntry<'a> {
    /// Outer binding slots carried by the caller while the same closure is active.
    pub(super) loop_batch: Option<Variable>,
    pub(super) input_ptr: Option<Value>,
    pub(super) inputs: &'a [Pair],
    pub(super) depth: Value,
    pub(super) returns: Block,
    pub(super) callers: &'a [&'a Snapshot],
    pub(super) caller_exit: Option<&'a CallerExit>,
    pub(super) construct_miss: Option<Block>,
    pub(super) staged_init: Option<(&'a FxHashMap<u32, usize>, &'a [FieldSlot])>,
    pub(super) staged_deferred: Option<(u32, usize, usize, &'a DeferredField)>,
    pub(super) staged_deferred_array: Option<(u32, usize, Option<u64>, VirtualArray)>,
    /// The caller's facts about each input, for an inlined call.
    pub(super) input_facts: &'a [Option<ReceiverFacts>],
    /// Static value types known about each input, for an inlined call.
    pub(super) input_types: &'a [KnownType],
    /// Scalar-replaced virtual objects passed as inputs to an inlined call.
    pub(super) input_virtuals: &'a [Option<VirtualObject>],
    /// Non-escaping scratch-backed virtual arrays passed as inputs to an inlined call.
    pub(super) input_virtual_arrays: &'a [Option<VirtualArray>],
    /// Constant objects passed as inputs to an inlined call.
    pub(super) input_const_objects: &'a [Option<JsObject>],
    /// Canonical alias IDs passed from the caller for each input (0 if none).
    pub(super) input_aliases: &'a [u32],
    /// Caller-owned virtual object populated directly by a virtual-returning callee.
    pub(super) return_virtual: Option<&'a VirtualObject>,
    /// When `Some(mutated)`, the caller allows this inlined frame to return an
    /// unrooted transient shared/indexed load for any property not in `mutated`.
    pub(super) return_transient: Option<&'a WrittenProperties>,
    /// When `true`, the caller allows this inlined frame to return an unrooted
    /// `JsObject` loaded by a `no_gc_object` load (non-object owning values are
    /// still rooted).
    pub(super) return_no_gc_object: bool,
    /// Whether this frame was entered as a `[[Construct]]` call.
    pub(super) is_construct: bool,
    /// When `Some((vc_id, has_tail_calls, has_sloppy_tail_calls))`, this frame is an inlined virtual closure.
    pub(super) vclosure: Option<(u32, bool, bool)>,
    /// Caller float-demand hints propagated into this frame's `value_types`.
    pub(super) float_demand: FloatDemandHint,
}

impl Frame<'_> {
    pub(super) fn virtual_of(&self, class: u32) -> Option<&VirtualObject> {
        (class != 0).then(|| self.virtuals.get(&class)).flatten()
    }

    pub(super) fn virtual_array_of(&self, class: u32) -> Option<VirtualArray> {
        (class != 0)
            .then(|| self.virtual_arrays.get(&class).copied())
            .flatten()
    }

    pub(super) fn virtual_args_of(&self, class: u32) -> Option<VirtualArguments> {
        (class != 0)
            .then(|| self.virtual_args.get(&class).copied())
            .flatten()
    }

    pub(super) fn snapshot_location(
        &self,
        class: u32,
        vclosure_abs: VClosureAbs,
        concrete: impl FnOnce() -> SnapshotValue,
    ) -> SnapshotValue {
        if let Some(vc_id) = vclosure_abs.closure_id() {
            SnapshotValue::VirtualClosure(vc_id)
        } else if let Some(vobj) = self.virtual_of(class) {
            vobj.to_snapshot_value()
        } else if let Some(va) = self.virtual_array_of(class) {
            SnapshotValue::VirtualArray(va)
        } else if let Some(vargs) = self.virtual_args_of(class) {
            SnapshotValue::VirtualArguments(vargs.id, vargs.mapped)
        } else {
            concrete()
        }
    }

    pub(super) fn snapshot(
        &self,
        builder: &mut FunctionBuilder<'_>,
        op_index: usize,
        pc: u32,
        operands: usize,
    ) -> Snapshot {
        let live = self.function.plan.live_registers(pc);
        let class_state = self.classes.state(op_index);
        let vc_state = self
            .selected
            .vclosure_abs_states
            .as_ref()
            .and_then(|states| states.get(op_index));
        let mut state = Vec::with_capacity(self.registers.len() + operands + 1);
        state.extend(self.registers.iter().enumerate().map(|(index, slot)| {
            (live & (1_u64 << index) != 0).then(|| {
                let vc_abs = vc_state.map_or(VClosureAbs::Other, |s| s.regs[index]);
                self.snapshot_location(class_state[index], vc_abs, || slot.snapshot_value(builder))
            })
        }));
        state.extend((0..operands).map(|slot| {
            let vc_abs = vc_state.map_or(VClosureAbs::Other, |s| s.ops[slot]);
            Some(
                self.snapshot_location(class_state[MAX_REGISTERS + slot], vc_abs, || {
                    SnapshotValue::Concrete(self.operands[slot].get(builder))
                }),
            )
        }));
        let acc_vc_abs = vc_state.map_or(VClosureAbs::Other, |s| s.acc);
        state.push(Some(self.snapshot_location(
            class_state[ACCUMULATOR_LOCATION],
            acc_vc_abs,
            || SnapshotValue::Concrete(self.accumulator.get(builder)),
        )));
        let inputs = self.input_ptr.map_or_else(
            || {
                SnapshotInputs::Ssa(
                    (0..self.inputs.len())
                        .map(|index| {
                            if index == 1
                                && let Some(vc_id) = self.vclosure_id
                            {
                                return SnapshotValue::VirtualClosure(vc_id);
                            }
                            if let Some(vobj) =
                                self.input_virtuals.get(index).and_then(Option::as_ref)
                            {
                                vobj.to_snapshot_value()
                            } else {
                                SnapshotValue::Concrete(
                                    self.input(builder, index).expect("frame input"),
                                )
                            }
                        })
                        .collect(),
                )
            },
            SnapshotInputs::Stack,
        );
        let iter_slots = if op_index < self.function.plan.operations.len() {
            let depth = usize::from(self.function.plan.operations[op_index].iter_depth);
            self.for_of_slots[..depth]
                .iter()
                .map(|slot| {
                    (
                        slot.arr.get(builder).bits,
                        builder.use_var(slot.idx),
                        slot.val.get(builder).bits,
                        builder.use_var(slot.done),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Snapshot {
            function: std::ptr::from_ref::<Function>(&**self.function),
            inputs,
            pc,
            operands,
            has_loop_count: self.function.plan.has_loop_count,
            loop_iterations: self.loop_iterations.map(|count| builder.use_var(count)),
            live_registers: live,
            state,
            is_construct: self.is_construct,
            iter_slots,
        }
    }
}

pub(super) struct MethodDispatch<'a> {
    pub(super) selector: Variable,
    pub(super) targets: &'a [Call],
    pub(super) elided: Vec<Option<(u64, usize)>>,
    pub(super) all_paths_selected: Cell<bool>,
    pub(super) arm_shapes: Vec<Option<usize>>,
    pub(super) arm_known_shapes: Vec<Option<(usize, SharedShape)>>,
    pub(super) load_epoch: Cell<Option<u32>>,
    pub(super) verified_ordinary_writes: Cell<bool>,
}

/// Follow single-target and small polymorphic inlined calls inside a loop so
/// entry guards can hoist prototype checks for nested method lookups too.
pub(super) fn visit_inline_methods<'a>(
    function: &'a Gc<Function>,
    selected: &'a Selected,
    range: std::ops::RangeInclusive<u32>,
    visit: &mut impl FnMut(&'a Gc<Function>, super::super::MethodLoad, &[Call]),
) {
    for (&pc, site) in &selected.calls {
        if !range.contains(&pc) || site.boundary || site.fn_call.is_some() {
            continue;
        }
        if site.targets.is_empty()
            || site.targets.len() > 4
            || !site.targets.iter().all(|t| matches!(t, Call::Inline(..)))
        {
            continue;
        }
        if let Some(method) = site.method {
            visit(function, method, &site.targets);
        }
        for target in &site.targets {
            if let Call::Inline(callee, child) = target {
                visit_inline_methods(callee, child, 0..=u32::MAX, visit);
            }
        }
    }
}

pub(super) struct DirectMethodLoad {
    pub(super) load_pc: u32,
    pub(super) ic_index: usize,
    pub(super) receiver: Pair,
    pub(super) receiver_ty: KnownType,
    pub(super) facts: Option<ReceiverFacts>,
    pub(super) load_miss: Block,
}

#[derive(Clone, Copy)]
pub(super) enum LeafOperand {
    Reg(crate::vm::opcode::RegisterOperand),
    Literal(usize),
    ConstBits(u64),
}

#[derive(Clone, Copy)]
pub(super) enum TernaryCond {
    Equal {
        left: crate::vm::opcode::RegisterOperand,
        right: crate::vm::opcode::RegisterOperand,
        mode: Equality,
        /// `pick_a` is true when `(left == right) ^ pick_a_invert`.
        pick_a_invert: bool,
    },
    Bool {
        src: crate::vm::opcode::RegisterOperand,
        /// `pick_a` is true when `truth(src) ^ pick_a_invert`.
        pick_a_invert: bool,
    },
}

#[derive(Clone, Copy)]
pub(super) struct TernaryLoadFusion {
    pub(super) cond: TernaryCond,
    pub(super) a_load_idx: usize,
    pub(super) b_load_idx: usize,
    pub(super) uses_this: bool,
    pub(super) receiver_reg: crate::vm::opcode::RegisterOperand,
    pub(super) res_reg: crate::vm::opcode::RegisterOperand,
    pub(super) a_ic: usize,
    pub(super) b_ic: usize,
    pub(super) join_pc: u32,
}

pub(super) struct LeafObjectLiteralFusion {
    pub(super) end_index: usize,
    pub(super) obj_reg: crate::vm::opcode::RegisterOperand,
    pub(super) array_index: usize,
    pub(super) array_slot: u8,
    pub(super) concat_a: LeafOperand,
    pub(super) concat_b: LeafOperand,
    pub(super) concat_c: LeafOperand,
    pub(super) post_writes: Vec<(crate::vm::opcode::RegisterOperand, LeafOperand)>,
}

pub(super) struct DeferredObjectLiteralFusion {
    pub(super) template: Box<MaterializeTemplate>,
    pub(super) obj_reg: crate::vm::opcode::RegisterOperand,
    pub(super) end_index: usize,
}

#[derive(Clone, Copy)]
pub(super) struct DeferredLiteralExit {
    pub(super) frame_ptr: usize,
    pub(super) obj_reg: u32,
    pub(super) meta_ptr: usize,
    pub(super) function_ptr: usize,
    pub(super) fields: [Value; 8],
    pub(super) prefix_len: usize,
}

impl MethodDispatch<'_> {
    pub(super) fn has_elided(&self) -> bool {
        self.elided.iter().any(Option::is_some)
    }

    pub(super) fn elided_target(&self, index: usize, entry_bits: u64) -> bool {
        self.elided
            .get(index)
            .copied()
            .flatten()
            .is_some_and(|(bits, _)| bits == entry_bits)
    }
}

#[derive(Clone)]
pub(super) struct SnapshotVirtual {
    pub(super) id: u32,
    pub(super) template_ptr: usize,
    pub(super) fields: Rc<[FieldSlot]>,
    pub(super) deferred: Option<DeferredField>,
    pub(super) deferred_array: Option<DeferredArray>,
    pub(super) states: Option<(Variable, usize)>,
}

#[derive(Clone)]
pub(super) enum SnapshotValue {
    Concrete(Pair),
    I32(Value),
    F64(Value),
    Bool(Value),
    Virtual(Box<SnapshotVirtual>),
    VirtualArray(VirtualArray),
    VirtualArguments(u32, bool),
    VirtualClosure(u32),
}

#[derive(Clone)]
pub(super) struct Snapshot {
    pub(super) function: *const Function,
    pub(super) inputs: SnapshotInputs,
    pub(super) pc: u32,
    pub(super) operands: usize,
    pub(super) has_loop_count: bool,
    pub(super) loop_iterations: Option<Value>,
    pub(super) live_registers: u64,
    pub(super) state: Vec<Option<SnapshotValue>>,
    pub(super) is_construct: bool,
    pub(super) iter_slots: Vec<(Value, Value, Value, Value)>,
}

#[derive(Clone)]
pub(super) enum SnapshotInputs {
    Stack(Value),
    Ssa(Vec<SnapshotValue>),
}

#[derive(Clone, Copy)]
#[allow(variant_size_differences)]
pub(super) enum CallClobber<'a> {
    Full,
    SelfShapePreserving,
    TargetShapePreserving(&'a ShapeTarget),
}

#[derive(Clone, Copy)]
pub(super) struct ConstInstanceOfCacheEntry {
    pub(super) cache_ptr: usize,
    pub(super) slot_ptr: usize,
    pub(super) bit_entry: Option<(Variable, u64)>,
    pub(super) epoch_expected_proto_ptr: Option<usize>,
    pub(super) compile_hit_shape: usize,
    pub(super) compile_miss_shape: usize,
}

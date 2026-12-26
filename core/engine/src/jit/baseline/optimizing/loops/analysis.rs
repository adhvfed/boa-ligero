//! Representation of each register at every bytecode in a loop.

use arrayvec::ArrayVec;
use boa_gc::Gc;
use cranelift_codegen::ir::condcodes::IntCC;
use rustc_hash::FxHashMap;

use crate::{
    Context, JsObject, JsString,
    builtins::{Math, function::OrdinaryFunction, string::String as JsStringBuiltin},
    native_function::NativeFunctionObject,
    vm::CodeBlock,
};

use super::{
    Array, Binary, CalleeOperation, CalleePlan, CalleeStep, Input, Kind, LoopOperation, MAX_ARRAYS,
    MAX_CALL_ARGS, MAX_INLINE_DEPTH, MAX_INPUTS, MAX_LOOP_OPERANDS, MAX_MUTABLE_PROPS,
    MAX_REGISTERS, MutableProp, OptimizedLoopEnv, Site, Source, Step, Target, bit,
    read_mutable_own_data_optimized,
};

#[derive(Clone, Copy)]
enum Reader<'a> {
    Baseline(&'a Context),
    Optimized(&'a OptimizedLoopEnv<'a>),
}

/// A register that the kernel holds in place of the VM frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Held {
    pub(super) kind: Kind,
    /// Some path to this point leaves the register in the VM frame. Dirty
    /// bits tell the paths apart at run time.
    pub(super) partial: bool,
    /// The VM frame already holds the same value.
    pub(super) clean: bool,
}

/// `None` means that the register's value is still in the VM frame, or that
/// nothing can read it.
pub(super) type State = [Option<Held>; MAX_REGISTERS];

pub(super) type OperandState = ArrayVec<Kind, MAX_LOOP_OPERANDS>;

/// Action for a `Step::Call` inside an inlined callee or outer loop.
#[allow(variant_size_differences)]
pub(super) enum CalleeCall {
    Inlined(Box<InlinedCall>),
    MathMax,
    MathMin,
    MathFloor,
    StringCharCodeAt(u8),
    Deopt,
}

/// An ordinary JS function call inlined directly into a fast-entry loop kernel.
pub(super) struct InlinedCall {
    pub(super) callee_input: u8,
    pub(super) code_index: u16,
    pub(super) argc: u8,
    pub(super) receiver: Kind,
    pub(super) args: ArrayVec<Kind, MAX_CALL_ARGS>,
    pub(super) plan: CalleePlan,
    pub(super) states: Vec<Option<State>>,
    pub(super) acc_states: Vec<Option<Kind>>,
    pub(super) operand_states: Vec<Option<OperandState>>,
    pub(super) nested_calls: FxHashMap<usize, CalleeCall>,
    /// Reachable callee ops on cold branches (e.g. unseeded `Step::Named`) that deopt.
    pub(super) cold_deopts: Vec<bool>,
    pub(super) return_kind: Kind,
}

impl InlinedCall {
    pub(super) fn total_ops(&self) -> usize {
        let mut total = self.plan.operations.len();
        for nested in self.nested_calls.values() {
            if let CalleeCall::Inlined(inner) = nested {
                total += inner.total_ops();
            }
        }
        total
    }
}

/// Conservative upper bound on total outer (across phases) + recursively inlined
/// bytecode operations for a fast-entry loop kernel. Layouts beyond this bound
/// exceed `MAX_IR` during Cranelift emission, so rejecting them during analysis
/// avoids wasted layout retries and aborted IR construction.
pub(super) const MAX_TOTAL_INLINED_OPS: usize = 2_000;

enum Rejection {
    /// The loop reads this register from the VM frame.
    Input(u8),
    /// The loop mutates an own-data property recorded in `Layout::pending_mutable_prop`.
    MutableProp,
    /// Two paths merge different `Kind::Object` identities (e.g. `t = r; r = r2; r2 = t`).
    ObjectSwap,
    /// Recursive inlining exceeded `MAX_TOTAL_INLINED_OPS`.
    BudgetExceeded,
    Unsupported,
}

/// The types of a loop, specialized for the values in the current frame.
pub(super) struct Layout {
    pub(super) inputs: ArrayVec<Input, MAX_INPUTS>,
    pub(super) arrays: ArrayVec<Array, MAX_ARRAYS>,
    /// Speculative `(alias_input, canonical_array_index)` pairs observed equal at specialization.
    pub(super) array_aliases: ArrayVec<(u8, u8), MAX_ARRAYS>,
    /// Scalarized mutable own-data properties (`object.prop`) written in the outer loop or callees.
    pub(super) mutable_props: ArrayVec<MutableProp, MAX_MUTABLE_PROPS>,
    /// Maps `(object_input, code_index, ic)` to `mutable_props` index.
    named_to_mutable: FxHashMap<(u8, u16, u32), u8>,
    mutable_prop_names: ArrayVec<JsString, MAX_MUTABLE_PROPS>,
    pending_mutable_prop: Option<(u8, u16, u32, Kind)>,
    /// Number of unrolled object-identity phases (`1` normally, `2` for parity-unrolled swaps).
    pub(super) phase_count: u8,
    /// Destination phase (`0` or `1`) for each node's `op.next` (`Target::Inside`) edge.
    pub(super) next_phase: Vec<u8>,
    /// Destination phase (`0` or `1`) for each node's `op.branch` (`Target::Inside`) edge.
    pub(super) branch_phase: Vec<u8>,
    /// The state before each bytecode node (`phase * ops_len + op_idx`). Unreachable ones have none.
    pub(super) states: Vec<Option<State>>,
    /// The operand stack kinds before each outer bytecode node.
    pub(super) operand_states: Vec<Option<OperandState>>,
    /// `CodeBlock`s referenced by inlined callees (`code_index = 1 + pos`).
    pub(super) callee_codes: Vec<Gc<CodeBlock>>,
    /// `(input_index, expected_callee_object)` identity guards for inlined calls.
    pub(super) callee_checks: Vec<(u8, JsObject)>,
    /// Analyzed inlined call plans keyed by outer node (`phase * ops_len + op_idx`).
    pub(super) inlined_calls: FxHashMap<usize, InlinedCall>,
    /// Non-inlined outer `Step::Call` actions (native math builtins or cold-branch deopts).
    pub(super) outer_builtins: FxHashMap<usize, CalleeCall>,
    /// Outer nodes on cold branches (e.g. unseeded `Step::Named`) that unconditionally deopt.
    pub(super) outer_cold_deopts: Vec<bool>,
    values: ArrayVec<crate::JsValue, MAX_INPUTS>,
    equivalent_inputs: Vec<(Source, usize)>,
}

impl Layout {
    pub(super) fn new(site: &Site, context: &Context) -> Option<Self> {
        Self::build(site, Reader::Baseline(context))
    }

    pub(super) fn new_optimized(site: &Site, env: &OptimizedLoopEnv<'_>) -> Option<Self> {
        Self::build(site, Reader::Optimized(env))
    }

    #[inline]
    pub(super) fn ops_len(&self) -> usize {
        self.states.len() / usize::from(self.phase_count)
    }

    #[inline]
    pub(super) fn is_outer_deopt(&self, node: usize) -> bool {
        self.outer_cold_deopts[node]
            || matches!(self.outer_builtins.get(&node), Some(CalleeCall::Deopt))
    }

    #[inline]
    pub(super) fn target_node(
        &self,
        from_node: usize,
        is_branch: bool,
        target_op: usize,
    ) -> usize {
        if self.phase_count == 1 {
            target_op
        } else {
            let phase = if is_branch {
                self.branch_phase[from_node]
            } else {
                self.next_phase[from_node]
            };
            usize::from(phase) * self.ops_len() + target_op
        }
    }

    /// Visit every inlined call in this layout, including recursively nested callees.
    pub(super) fn for_each_inlined_call<'a>(&'a self, mut f: impl FnMut(&'a InlinedCall)) {
        fn walk<'a>(call: &'a InlinedCall, f: &mut impl FnMut(&'a InlinedCall)) {
            f(call);
            for nested in call.nested_calls.values() {
                if let CalleeCall::Inlined(inner) = nested {
                    walk(inner, f);
                }
            }
        }
        for call in self.inlined_calls.values() {
            walk(call, &mut f);
        }
    }

    /// Total outer (across phases) and recursively inlined bytecode operations.
    pub(super) fn total_inlined_ops(&self, site: &Site) -> usize {
        let mut total = site.operations.len() * usize::from(self.phase_count);
        self.for_each_inlined_call(|call| {
            total += call.plan.operations.len();
        });
        total
    }

    fn build(site: &Site, reader: Reader<'_>) -> Option<Self> {
        const MAX_TWO_PHASE_OPS: usize = 64;
        let mut registers = ArrayVec::<u8, MAX_INPUTS>::new();
        let mut mutable_targets = ArrayVec::<(JsObject, JsString, Kind), MAX_MUTABLE_PROPS>::new();
        let mut phase_count: u8 = 1;
        loop {
            let total_nodes = site.operations.len() * usize::from(phase_count);
            let mut layout = Self {
                inputs: ArrayVec::new(),
                arrays: ArrayVec::new(),
                array_aliases: ArrayVec::new(),
                mutable_props: ArrayVec::new(),
                named_to_mutable: FxHashMap::default(),
                mutable_prop_names: ArrayVec::new(),
                pending_mutable_prop: None,
                phase_count,
                next_phase: vec![0; total_nodes],
                branch_phase: vec![0; total_nodes],
                states: vec![None; total_nodes],
                operand_states: vec![None; total_nodes],
                callee_codes: Vec::new(),
                callee_checks: Vec::new(),
                inlined_calls: FxHashMap::default(),
                outer_builtins: FxHashMap::default(),
                outer_cold_deopts: vec![false; total_nodes],
                values: ArrayVec::new(),
                equivalent_inputs: Vec::new(),
            };
            match layout.infer(site, reader, &registers, &mutable_targets) {
                Ok(()) => {
                    let has_outer_deopt = layout.outer_cold_deopts.iter().any(|&d| d)
                        || layout
                            .outer_builtins
                            .values()
                            .any(|c| matches!(c, CalleeCall::Deopt));
                    if has_outer_deopt
                        && layout.inlined_calls.is_empty()
                        && layout.mutable_props.is_empty()
                        && !site
                            .operations
                            .iter()
                            .any(|op| matches!(op.step, Step::Store(..)))
                    {
                        return None;
                    }
                    return Some(layout);
                }
                Err(Rejection::Unsupported | Rejection::BudgetExceeded) => return None,
                Err(Rejection::ObjectSwap) => {
                    if phase_count == 1
                        && matches!(reader, Reader::Optimized(_))
                        && site.operations.len() <= MAX_TWO_PHASE_OPS
                    {
                        phase_count = 2;
                    } else {
                        return None;
                    }
                }
                // Keep the registers in order, so that every attempt gives
                // the same object the same input.
                Err(Rejection::Input(register)) => registers.try_push(register).ok()?,
                Err(Rejection::MutableProp) => {
                    let Some((object, code_index, ic, kind)) = layout.pending_mutable_prop else {
                        return None;
                    };
                    let Reader::Optimized(env) = reader else {
                        return None;
                    };
                    let obj = layout.values[usize::from(object)].as_object()?.clone();
                    let block = if code_index == 0 {
                        env.function.code()
                    } else {
                        &layout.callee_codes[usize::from(code_index - 1)]
                    };
                    let name = block.ic[ic as usize].name.clone();
                    if let Some(existing) =
                        mutable_targets
                            .iter_mut()
                            .find(|(existing_obj, existing_name, _)| {
                                JsObject::equals(existing_obj, &obj) && *existing_name == name
                            })
                    {
                        existing.2 = join(existing.2, kind)?;
                    } else {
                        mutable_targets.try_push((obj, name, kind)).ok()?;
                    }
                }
            }
        }
    }

    fn infer(
        &mut self,
        site: &Site,
        reader: Reader<'_>,
        registers: &[u8],
        mutable_targets: &[(JsObject, JsString, Kind)],
    ) -> Result<(), Rejection> {
        let ops_len = site.operations.len();
        let mut entry = [None; MAX_REGISTERS];
        for &register in registers {
            let kind = self.input(reader, Source::Register(register))?;
            entry[usize::from(register)] = Some(Held {
                kind,
                partial: false,
                clean: true,
            });
        }
        let mut pending = vec![0];
        let empty_operands = OperandState::new();
        self.merge(site, 0, 0, &entry, &empty_operands)?;
        let mut reached_backedge = false;
        while let Some(node) = pending.pop() {
            let op_idx = node % ops_len;
            let op = &site.operations[op_idx];
            let mut state = self.states[node].expect("reached bytecode");
            let mut operands = self.operand_states[node]
                .clone()
                .expect("reached operands");
            if self.transfer(
                site,
                node,
                reader,
                op,
                mutable_targets,
                &mut state,
                &mut operands,
            )? {
                continue;
            }
            let successors = [
                (op.next, false),
                (op.branch.unwrap_or(Target::Outside(0)), true),
            ];
            let succ_count = if op.branch.is_some() { 2 } else { 1 };
            for &(target, is_branch) in &successors[..succ_count] {
                if let Target::Inside(target_op) = target {
                    if target_op == 0 {
                        reached_backedge = true;
                    }
                    if let Some(target_node) = self.merge_edge(
                        site,
                        node,
                        is_branch,
                        target_op,
                        &state,
                        &operands,
                    )? {
                        pending.push(target_node);
                    }
                }
            }
        }
        if !reached_backedge {
            return Err(Rejection::Unsupported);
        }
        // A loop that turns an integer into a double also accepts a double.
        let header = self.states[0].as_ref().expect("loop header");
        for input in &mut self.inputs {
            if let Source::Register(register) = input.source
                && let Some(held) = header[usize::from(register)]
                && held.kind == Kind::Double
            {
                input.kind = Kind::Double;
            }
        }
        Ok(())
    }

    fn phase_compatible(
        &self,
        site: &Site,
        target_node: usize,
        target_op: usize,
        state: &State,
        operands: &OperandState,
    ) -> bool {
        let live = site.operations[target_op].live;
        if let Some(current) = &self.states[target_node] {
            for (register, (&cur, &inc)) in current.iter().zip(state.iter()).enumerate() {
                if live & bit(register) == 0 {
                    continue;
                }
                if let (Some(left), Some(right)) = (cur, inc)
                    && join(left.kind, right.kind).is_none()
                {
                    return false;
                }
            }
        }
        if let Some(current_ops) = &self.operand_states[target_node] {
            if current_ops.len() != operands.len() {
                return false;
            }
            for (&left, &right) in current_ops.iter().zip(operands.iter()) {
                if join(left, right).is_none() {
                    return false;
                }
            }
        }
        true
    }

    fn merge_edge(
        &mut self,
        site: &Site,
        from_node: usize,
        is_branch: bool,
        target_op: usize,
        state: &State,
        operands: &OperandState,
    ) -> Result<Option<usize>, Rejection> {
        let target_node = if self.phase_count == 1 {
            target_op
        } else {
            let ops_len = site.operations.len();
            let cur_phase = (from_node / ops_len) as u8;
            let cand0 = usize::from(cur_phase) * ops_len + target_op;
            let cand1 = usize::from(1 - cur_phase) * ops_len + target_op;
            let dest_phase = if self.phase_compatible(site, cand0, target_op, state, operands) {
                cur_phase
            } else if self.phase_compatible(site, cand1, target_op, state, operands) {
                1 - cur_phase
            } else {
                return Err(Rejection::Unsupported);
            };
            if is_branch {
                self.branch_phase[from_node] = dest_phase;
            } else {
                self.next_phase[from_node] = dest_phase;
            }
            usize::from(dest_phase) * ops_len + target_op
        };
        if self.merge(site, target_node, target_op, state, operands)? {
            Ok(Some(target_node))
        } else {
            Ok(None)
        }
    }

    /// Add the state of one predecessor to a bytecode node.
    fn merge(
        &mut self,
        site: &Site,
        target_node: usize,
        target_op: usize,
        state: &State,
        operands: &OperandState,
    ) -> Result<bool, Rejection> {
        let live = site.operations[target_op].live;
        let mut incoming = *state;
        for (register, held) in incoming.iter_mut().enumerate() {
            if live & bit(register) == 0 {
                *held = None;
            }
        }
        let mut changed = false;
        let mut saw_object_swap = false;
        let mut saw_hard_mismatch = false;
        if let Some(current) = &mut self.states[target_node] {
            for (current, incoming) in current.iter_mut().zip(incoming) {
                let merged = match (*current, incoming) {
                    (None, None) => None,
                    (Some(held), None) | (None, Some(held)) => Some(Held {
                        partial: true,
                        ..held
                    }),
                    (Some(left), Some(right)) => {
                        if let Some(kind) = join(left.kind, right.kind) {
                            Some(Held {
                                kind,
                                partial: left.partial || right.partial,
                                clean: left.clean && right.clean,
                            })
                        } else {
                            if matches!((left.kind, right.kind), (Kind::Object(_), Kind::Object(_)))
                            {
                                saw_object_swap = true;
                            } else {
                                saw_hard_mismatch = true;
                            }
                            continue;
                        }
                    }
                };
                changed |= merged != *current;
                *current = merged;
            }
        } else {
            self.states[target_node] = Some(incoming);
            changed = true;
        }

        if let Some(current_ops) = &mut self.operand_states[target_node] {
            if current_ops.len() != operands.len() {
                return Err(Rejection::Unsupported);
            }
            for (left, &right) in current_ops.iter_mut().zip(operands.iter()) {
                if let Some(merged) = join(*left, right) {
                    changed |= merged != *left;
                    *left = merged;
                } else if matches!((*left, right), (Kind::Object(_), Kind::Object(_))) {
                    saw_object_swap = true;
                } else {
                    saw_hard_mismatch = true;
                }
            }
        } else {
            self.operand_states[target_node] = Some(operands.clone());
            changed = true;
        }
        if saw_hard_mismatch {
            return Err(Rejection::Unsupported);
        }
        if saw_object_swap {
            return Err(if self.phase_count == 1 {
                Rejection::ObjectSwap
            } else {
                Rejection::Unsupported
            });
        }
        Ok(changed)
    }

    fn find_mutable_target(
        &self,
        mutable_targets: &[(JsObject, JsString, Kind)],
        object: u8,
        name: &JsString,
    ) -> Option<Kind> {
        let obj = self.values[usize::from(object)].as_object_borrowed()?;
        mutable_targets
            .iter()
            .find_map(|(target_obj, target_name, kind)| {
                (JsObject::equals(target_obj, &obj) && target_name == name).then_some(*kind)
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer(
        &mut self,
        site: &Site,
        index: usize,
        reader: Reader<'_>,
        op: &LoopOperation,
        mutable_targets: &[(JsObject, JsString, Kind)],
        state: &mut State,
        operands: &mut OperandState,
    ) -> Result<bool, Rejection> {
        let op_idx = index % site.operations.len();
        match op.step {
            Step::ColdDeopt => {
                self.outer_cold_deopts[index] = true;
                return Ok(true);
            }
            Step::Push(src) => {
                let kind = read(state, src, false)?;
                operands
                    .try_push(kind)
                    .map_err(|_| Rejection::Unsupported)?;
                return Ok(false);
            }
            Step::Pop(dst) => {
                let kind = operands.pop().ok_or(Rejection::Unsupported)?;
                if let Some(register) = dst {
                    write(state, register, kind);
                }
                return Ok(false);
            }
            Step::Call(argc) => {
                let needed = usize::from(argc) + 2;
                if operands.len() < needed {
                    return Err(Rejection::Unsupported);
                }
                let base = operands.len() - needed;
                let receiver = operands[base];
                let callee = operands[base + 1];
                let mut args = ArrayVec::<Kind, MAX_CALL_ARGS>::new();
                for &arg in &operands[base + 2..] {
                    args.try_push(arg).map_err(|_| Rejection::Unsupported)?;
                }
                let Some(return_kind) = self.analyze_outer_call(
                    site,
                    index,
                    op_idx,
                    reader,
                    mutable_targets,
                    receiver,
                    callee,
                    args,
                )?
                else {
                    return Ok(true);
                };
                operands.truncate(base);
                operands
                    .try_push(return_kind)
                    .map_err(|_| Rejection::Unsupported)?;
                return Ok(false);
            }
            Step::Named(_, object, ic, length) => {
                // Register inputs, `this` and bindings can all supply the object or string.
                let target_kind = read(state, object, false)?;
                if matches!(target_kind, Kind::String(_)) {
                    if !length {
                        let is_supported = matches!(reader, Reader::Optimized(env) if env.function.code().ic[ic as usize].name == crate::js_str!("charCodeAt"));
                        if is_supported {
                            match self.input(reader, Source::StringProto { code: 0, ic }) {
                                Ok(_) => {}
                                Err(Rejection::Unsupported)
                                    if site.use_deopt && site.can_loop_without(op_idx) =>
                                {
                                    self.outer_cold_deopts[index] = true;
                                    return Ok(true);
                                }
                                Err(err) => return Err(err),
                            }
                        } else if site.use_deopt && site.can_loop_without(op_idx) {
                            self.outer_cold_deopts[index] = true;
                            return Ok(true);
                        } else {
                            return Err(Rejection::Unsupported);
                        }
                    }
                } else {
                    let Kind::Object(object) = target_kind else {
                        if site.use_deopt && site.can_loop_without(op_idx) {
                            self.outer_cold_deopts[index] = true;
                            return Ok(true);
                        }
                        return Err(Rejection::Unsupported);
                    };
                    if !length
                        && let Reader::Optimized(env) = reader
                        && let Some(target_kind) = self.find_mutable_target(
                            mutable_targets,
                            object,
                            &env.function.code().ic[ic as usize].name,
                        )
                    {
                        self.mutable_prop(env, object, 0, ic, target_kind)?;
                    } else {
                        let src = Source::Named {
                            object,
                            code: 0,
                            ic,
                            length,
                        };
                        let already_known = self.find_input(src).is_some()
                            || self.equivalent_input(reader, src).is_some();
                        if !length
                            && !already_known
                            && site.use_deopt
                            && site.can_loop_without(op_idx)
                            && let Reader::Optimized(env) = reader
                        {
                            let ic_ref = &env.function.code().ic[ic as usize];
                            let seeded = !ic_ref.native_inherited_slots().is_empty()
                                || !ic_ref.native_own_snapshots().is_empty()
                                || !ic_ref.entries.borrow().is_empty();
                            if !seeded {
                                self.outer_cold_deopts[index] = true;
                                return Ok(true);
                            }
                        }
                        match self.input(reader, src) {
                            Ok(_) => {}
                            Err(Rejection::Unsupported)
                                if !length && site.use_deopt && site.can_loop_without(op_idx) =>
                            {
                                self.outer_cold_deopts[index] = true;
                                return Ok(true);
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }
            }
            Step::StoreNamed(object, value, ic) => {
                let Reader::Optimized(env) = reader else {
                    return Err(Rejection::Unsupported);
                };
                let Kind::Object(object) = read(state, object, false)? else {
                    return Err(Rejection::Unsupported);
                };
                let val_kind = match read(state, value, false)? {
                    kind @ (Kind::Int | Kind::Double) => kind,
                    _ => return Err(Rejection::Unsupported),
                };
                let name = &env.function.code().ic[ic as usize].name;
                if let Some(target_kind) = self.find_mutable_target(mutable_targets, object, name) {
                    let joined = join(target_kind, val_kind).ok_or(Rejection::Unsupported)?;
                    if joined != target_kind {
                        self.pending_mutable_prop = Some((object, 0, ic, joined));
                        return Err(Rejection::MutableProp);
                    }
                    self.mutable_prop(env, object, 0, ic, target_kind)?;
                } else {
                    self.pending_mutable_prop = Some((object, 0, ic, val_kind));
                    return Err(Rejection::MutableProp);
                }
            }
            Step::Hoisted(_, source) => {
                self.input(reader, source)?;
            }
            Step::Load(_, object, ..) => {
                let Kind::Object(object) = read(state, object, false)? else {
                    if site.use_deopt && site.can_loop_without(op_idx) {
                        self.outer_cold_deopts[index] = true;
                        return Ok(true);
                    }
                    return Err(Rejection::Unsupported);
                };
                let allow_holey = site.use_deopt && matches!(reader, Reader::Optimized(_));
                match self.array(reader, object, site.has_calls || site.use_deopt, allow_holey) {
                    Ok(()) => {}
                    Err(Rejection::Unsupported)
                        if site.use_deopt && site.can_loop_without(op_idx) =>
                    {
                        self.outer_cold_deopts[index] = true;
                        return Ok(true);
                    }
                    Err(err) => return Err(err),
                }
            }
            Step::Store(object, ..) => {
                let Kind::Object(object) = read(state, object, false)? else {
                    if site.use_deopt && site.can_loop_without(op_idx) {
                        self.outer_cold_deopts[index] = true;
                        return Ok(true);
                    }
                    return Err(Rejection::Unsupported);
                };
                self.array(reader, object, site.has_calls || site.use_deopt, false)?;
            }
            _ => {}
        }
        if let Some((register, kind)) = self.result_step(op.step, op.wide.get(), 0, None, state)? {
            write(state, register, kind);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_outer_call(
        &mut self,
        site: &Site,
        node: usize,
        op_idx: usize,
        reader: Reader<'_>,
        mutable_targets: &[(JsObject, JsString, Kind)],
        receiver: Kind,
        callee: Kind,
        args: ArrayVec<Kind, MAX_CALL_ARGS>,
    ) -> Result<Option<Kind>, Rejection> {
        let can_deopt = site.use_deopt && site.can_loop_without(op_idx);
        let Kind::Object(callee_input) = callee else {
            if can_deopt {
                self.outer_builtins.insert(node, CalleeCall::Deopt);
                return Ok(None);
            }
            return Err(Rejection::Unsupported);
        };
        if let Some(existing) = self.inlined_calls.get(&node)
            && existing.callee_input == callee_input
            && existing.receiver == receiver
            && existing.args == args
        {
            return Ok(Some(existing.return_kind));
        }
        if matches!(reader, Reader::Optimized(_))
            && let Some((builtin, obj)) = self.values[usize::from(callee_input)]
                .as_object()
                .and_then(|obj| {
                    if obj.try_borrow().is_err() {
                        return None;
                    }
                    let native = obj.downcast_ref::<NativeFunctionObject>()?;
                    if args.len() == 2 && args[0] == Kind::Int && args[1] == Kind::Int {
                        if native.f.is_pointer(Math::max) {
                            return Some((CalleeCall::MathMax, obj.clone()));
                        }
                        if native.f.is_pointer(Math::min) {
                            return Some((CalleeCall::MathMin, obj.clone()));
                        }
                    }
                    if args.len() == 1
                        && matches!(args[0], Kind::Int | Kind::Double)
                        && native.f.is_pointer(Math::floor)
                    {
                        return Some((CalleeCall::MathFloor, obj.clone()));
                    }
                    if args.len() == 1
                        && args[0] == Kind::Int
                        && let Kind::String(str_input) = receiver
                        && native.f.is_pointer(JsStringBuiltin::char_code_at)
                    {
                        return Some((CalleeCall::StringCharCodeAt(str_input), obj.clone()));
                    }
                    None
                })
        {
            if !self
                .callee_checks
                .iter()
                .any(|(inp, _)| *inp == callee_input)
            {
                self.callee_checks.push((callee_input, obj));
            }
            self.outer_builtins.insert(node, builtin);
            return Ok(Some(Kind::Int));
        }
        let reused_plan = self.inlined_calls.remove(&node).and_then(|prev| {
            (prev.callee_input == callee_input).then_some(prev.plan)
        });
        let mut active_codes = Vec::with_capacity(MAX_INLINE_DEPTH + 1);
        let mut budget_ops = self.total_inlined_ops(site);
        match self.analyze_inlined_call(
            site,
            reader,
            mutable_targets,
            receiver,
            callee_input,
            args,
            0,
            &mut active_codes,
            &mut budget_ops,
            reused_plan,
        ) {
            Ok(inlined) => {
                let return_kind = inlined.return_kind;
                self.inlined_calls.insert(node, inlined);
                Ok(Some(return_kind))
            }
            Err(Rejection::Unsupported) if can_deopt => {
                self.outer_builtins.insert(node, CalleeCall::Deopt);
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_inlined_call(
        &mut self,
        site: &Site,
        reader: Reader<'_>,
        mutable_targets: &[(JsObject, JsString, Kind)],
        receiver: Kind,
        callee_input: u8,
        args: ArrayVec<Kind, MAX_CALL_ARGS>,
        depth: usize,
        active_codes: &mut Vec<u64>,
        budget_ops: &mut usize,
        reused_plan: Option<CalleePlan>,
    ) -> Result<InlinedCall, Rejection> {
        let Reader::Optimized(env) = reader else {
            return Err(Rejection::Unsupported);
        };
        let callee_object = self.values[usize::from(callee_input)]
            .as_object()
            .ok_or(Rejection::Unsupported)?
            .clone();
        if !OrdinaryFunction::is_function_object(&callee_object)
            || callee_object.try_borrow().is_err()
        {
            return Err(Rejection::Unsupported);
        }
        let code = {
            let ordinary = callee_object
                .downcast_ref::<OrdinaryFunction>()
                .ok_or(Rejection::Unsupported)?;
            if ordinary.environments.len() != 0 || *ordinary.realm() != *env.function.realm {
                return Err(Rejection::Unsupported);
            }
            let code = ordinary.compiled_code_gc().ok_or(Rejection::Unsupported)?;
            if !code.strict() && !matches!(receiver, Kind::Object(_) | Kind::Undefined) {
                return Err(Rejection::Unsupported);
            }
            if code.register_count as usize + args.len() + 2 > super::super::graph::MAX_FRAME_STACK
            {
                return Err(Rejection::Unsupported);
            }
            if active_codes.contains(&code.debug_id) {
                return Err(Rejection::Unsupported);
            }
            code
        };

        let code_index = if let Some(pos) = self
            .callee_codes
            .iter()
            .position(|existing| Gc::ptr_eq(existing, &code))
        {
            (pos + 1) as u16
        } else {
            self.callee_codes.push(Gc::clone(&code));
            self.callee_codes.len() as u16
        };
        if !self
            .callee_checks
            .iter()
            .any(|(input, _)| *input == callee_input)
        {
            self.callee_checks.push((callee_input, callee_object));
        }

        let plan = if let Some(prev) = reused_plan {
            prev
        } else {
            CalleePlan::new(&code, &site.callee_wide.borrow()).ok_or(Rejection::Unsupported)?
        };
        *budget_ops = budget_ops.saturating_add(plan.operations.len());
        if *budget_ops > MAX_TOTAL_INLINED_OPS {
            return Err(Rejection::BudgetExceeded);
        }
        if !code.strict()
            && !matches!(receiver, Kind::Object(_))
            && plan
                .operations
                .iter()
                .any(|op| matches!(op.step, CalleeStep::Loop(Step::Hoisted(_, Source::This))))
        {
            return Err(Rejection::Unsupported);
        }

        active_codes.push(code.debug_id);
        let result = self.analyze_callee_body(
            site,
            env,
            reader,
            mutable_targets,
            receiver,
            callee_input,
            code_index,
            &code,
            args,
            plan,
            depth,
            active_codes,
            budget_ops,
        );
        active_codes.pop();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_callee_body(
        &mut self,
        site: &Site,
        env: &OptimizedLoopEnv<'_>,
        reader: Reader<'_>,
        mutable_targets: &[(JsObject, JsString, Kind)],
        receiver: Kind,
        callee_input: u8,
        code_index: u16,
        code: &CodeBlock,
        args: ArrayVec<Kind, MAX_CALL_ARGS>,
        plan: CalleePlan,
        depth: usize,
        active_codes: &mut Vec<u64>,
        budget_ops: &mut usize,
    ) -> Result<InlinedCall, Rejection> {
        let op_count = plan.operations.len();
        let mut states: Vec<Option<State>> = vec![None; op_count];
        let mut acc_states: Vec<Option<Kind>> = vec![None; op_count];
        let mut operand_states: Vec<Option<OperandState>> = vec![None; op_count];
        let mut nested_calls: FxHashMap<usize, CalleeCall> = FxHashMap::default();
        let mut cold_deopts: Vec<bool> = vec![false; op_count];

        let mut entry = [None; MAX_REGISTERS];
        let live0 = plan.operations[0].live;
        for register in 0..usize::from(plan.register_count) {
            if live0 & bit(register) != 0 {
                entry[register] = Some(Held {
                    kind: Kind::Undefined,
                    partial: false,
                    clean: false,
                });
            }
        }
        states[0] = Some(entry);
        acc_states[0] = Some(Kind::Undefined);
        operand_states[0] = Some(OperandState::new());

        let has_plan_backedge = plan.operations.iter().enumerate().any(|(ci, cop)| {
            cop.next.is_some_and(|t| t <= ci) || cop.branch.is_some_and(|t| t <= ci)
        });
        let mut reached_backedge = false;
        let mut pending = vec![0_usize];
        let mut return_kind: Option<Kind> = None;

        while let Some(ci) = pending.pop() {
            let cop = &plan.operations[ci];
            let mut state = states[ci].expect("reached callee bytecode");
            let mut acc = acc_states[ci].expect("reached callee accumulator");
            let mut operands = operand_states[ci]
                .clone()
                .expect("reached callee operands");
            match cop.step {
                CalleeStep::GetArgument(dst, arg_index) => {
                    let kind = args
                        .get(usize::from(arg_index))
                        .copied()
                        .unwrap_or(Kind::Undefined);
                    write(&mut state, dst, kind);
                }
                CalleeStep::SetAccumulator(src) => {
                    acc = read(&state, src, true)?;
                }
                CalleeStep::FromAccumulator(dst) => {
                    write(&mut state, dst, acc);
                }
                CalleeStep::CheckReturn => {}
                CalleeStep::Return => {
                    return_kind = Some(match return_kind {
                        None => acc,
                        Some(existing) => join(existing, acc).ok_or(Rejection::Unsupported)?,
                    });
                    continue;
                }
                CalleeStep::Loop(step) => {
                    match step {
                        Step::Push(src) => {
                            let kind = read(&state, src, true)?;
                            operands
                                .try_push(kind)
                                .map_err(|_| Rejection::Unsupported)?;
                        }
                        Step::Pop(dst) => {
                            let kind = operands.pop().ok_or(Rejection::Unsupported)?;
                            if let Some(register) = dst {
                                write(&mut state, register, kind);
                            }
                        }
                        Step::Call(argc) => {
                            let needed = usize::from(argc) + 2;
                            if operands.len() < needed {
                                return Err(Rejection::Unsupported);
                            }
                            let base = operands.len() - needed;
                            let call_recv = operands[base];
                            let call_callee = operands[base + 1];
                            let mut call_args = ArrayVec::<Kind, MAX_CALL_ARGS>::new();
                            for &arg in &operands[base + 2..] {
                                call_args.try_push(arg).map_err(|_| Rejection::Unsupported)?;
                            }
                            operands.truncate(base);

                            let mut resolved: Option<Kind> = None;
                            if let Kind::Object(nested_input) = call_callee {
                                if let Some(CalleeCall::Inlined(existing)) = nested_calls.get(&ci)
                                    && existing.callee_input == nested_input
                                    && existing.receiver == call_recv
                                    && existing.args == call_args
                                {
                                    resolved = Some(existing.return_kind);
                                } else {
                                    let math_kind = self.values[usize::from(nested_input)]
                                        .as_object()
                                        .and_then(|obj| {
                                            if obj.try_borrow().is_err() {
                                                return None;
                                            }
                                            let native =
                                                obj.downcast_ref::<NativeFunctionObject>()?;
                                            if argc == 2
                                                && call_args[0] == Kind::Int
                                                && call_args[1] == Kind::Int
                                            {
                                                if native.f.is_pointer(Math::max) {
                                                    return Some((CalleeCall::MathMax, obj.clone()));
                                                }
                                                if native.f.is_pointer(Math::min) {
                                                    return Some((CalleeCall::MathMin, obj.clone()));
                                                }
                                            }
                                            if argc == 1
                                                && matches!(call_args[0], Kind::Int | Kind::Double)
                                                && native.f.is_pointer(Math::floor)
                                            {
                                                return Some((CalleeCall::MathFloor, obj.clone()));
                                            }
                                            if argc == 1
                                                && call_args[0] == Kind::Int
                                                && let Kind::String(str_input) = call_recv
                                                && native.f.is_pointer(JsStringBuiltin::char_code_at)
                                            {
                                                return Some((
                                                    CalleeCall::StringCharCodeAt(str_input),
                                                    obj.clone(),
                                                ));
                                            }
                                            None
                                        });
                                    if let Some((builtin, obj)) = math_kind {
                                        if !self
                                            .callee_checks
                                            .iter()
                                            .any(|(inp, _)| *inp == nested_input)
                                        {
                                            self.callee_checks.push((nested_input, obj));
                                        }
                                        nested_calls.insert(ci, builtin);
                                        resolved = Some(Kind::Int);
                                    } else if depth < MAX_INLINE_DEPTH {
                                        let (reused_plan, prev_ops) =
                                            match nested_calls.remove(&ci) {
                                                Some(CalleeCall::Inlined(c)) => {
                                                    let ops = c.total_ops();
                                                    let plan = (c.callee_input == nested_input)
                                                        .then_some(c.plan);
                                                    (plan, ops)
                                                }
                                                _ => (None, 0),
                                            };
                                        *budget_ops = budget_ops.saturating_sub(prev_ops);
                                        let saved_budget = *budget_ops;
                                        match self.analyze_inlined_call(
                                            site,
                                            reader,
                                            mutable_targets,
                                            call_recv,
                                            nested_input,
                                            call_args,
                                            depth + 1,
                                            active_codes,
                                            budget_ops,
                                            reused_plan,
                                        ) {
                                            Ok(inner) => {
                                                let ret = inner.return_kind;
                                                nested_calls
                                                    .insert(ci, CalleeCall::Inlined(Box::new(inner)));
                                                resolved = Some(ret);
                                            }
                                            Err(
                                                err @ (Rejection::MutableProp
                                                | Rejection::Input(_)
                                                | Rejection::BudgetExceeded),
                                            ) => {
                                                return Err(err);
                                            }
                                            Err(
                                                Rejection::Unsupported | Rejection::ObjectSwap,
                                            ) => {
                                                *budget_ops = saved_budget;
                                            }
                                        }
                                    }
                                }
                            }

                            if let Some(ret_kind) = resolved {
                                operands
                                    .try_push(ret_kind)
                                    .map_err(|_| Rejection::Unsupported)?;
                            } else {
                                nested_calls.insert(ci, CalleeCall::Deopt);
                                continue;
                            }
                        }
                        Step::Named(_, object, ic, length) => {
                            let target_kind = read(&state, object, true)?;
                            if matches!(target_kind, Kind::String(_)) {
                                if !length {
                                    let is_supported =
                                        code.ic[ic as usize].name == crate::js_str!("charCodeAt");
                                    if is_supported {
                                        match self.input(
                                            reader,
                                            Source::StringProto {
                                                code: code_index,
                                                ic,
                                            },
                                        ) {
                                            Ok(_) => {}
                                            Err(Rejection::Unsupported)
                                                if can_return_without(&plan, ci) =>
                                            {
                                                cold_deopts[ci] = true;
                                                continue;
                                            }
                                            Err(err) => return Err(err),
                                        }
                                    } else if can_return_without(&plan, ci) {
                                        cold_deopts[ci] = true;
                                        continue;
                                    } else {
                                        return Err(Rejection::Unsupported);
                                    }
                                }
                            } else {
                                let Kind::Object(object) = target_kind else {
                                    return Err(Rejection::Unsupported);
                                };
                                if !length
                                    && let Some(target_kind) = self.find_mutable_target(
                                        mutable_targets,
                                        object,
                                        &code.ic[ic as usize].name,
                                    )
                                {
                                    self.mutable_prop(env, object, code_index, ic, target_kind)?;
                                } else {
                                    let src = Source::Named {
                                        object,
                                        code: code_index,
                                        ic,
                                        length,
                                    };
                                    let already_known = self.find_input(src).is_some()
                                        || self.equivalent_input(reader, src).is_some();
                                    if !length && !already_known {
                                        let ic_ref = &code.ic[ic as usize];
                                        let seeded = !ic_ref.native_inherited_slots().is_empty()
                                            || !ic_ref.native_own_snapshots().is_empty()
                                            || !ic_ref.entries.borrow().is_empty();
                                        if !seeded && can_return_without(&plan, ci) {
                                            cold_deopts[ci] = true;
                                            continue;
                                        }
                                    }
                                    self.input(reader, src)?;
                                }
                            }
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                        Step::StoreNamed(object, value, ic) => {
                            let Kind::Object(object) = read(&state, object, true)? else {
                                return Err(Rejection::Unsupported);
                            };
                            let val_kind = match read(&state, value, true)? {
                                kind @ (Kind::Int | Kind::Double) => kind,
                                _ => return Err(Rejection::Unsupported),
                            };
                            let name = &code.ic[ic as usize].name;
                            if let Some(target_kind) =
                                self.find_mutable_target(mutable_targets, object, name)
                            {
                                let joined =
                                    join(target_kind, val_kind).ok_or(Rejection::Unsupported)?;
                                if joined != target_kind {
                                    self.pending_mutable_prop =
                                        Some((object, code_index, ic, joined));
                                    return Err(Rejection::MutableProp);
                                }
                                self.mutable_prop(env, object, code_index, ic, target_kind)?;
                            } else {
                                self.pending_mutable_prop =
                                    Some((object, code_index, ic, val_kind));
                                return Err(Rejection::MutableProp);
                            }
                        }
                        Step::Hoisted(_, Source::This) => {
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                        Step::Hoisted(_, Source::Global { binding, ic, .. }) => {
                            self.input(
                                reader,
                                Source::Global {
                                    code: code_index,
                                    binding,
                                    ic,
                                },
                            )?;
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                        Step::Hoisted(_, _) => return Err(Rejection::Unsupported),
                        Step::Load(_, object, ..) => {
                            let Kind::Object(object) = read(&state, object, true)? else {
                                return Err(Rejection::Unsupported);
                            };
                            self.array(reader, object, true, true)?;
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                        Step::Store(object, ..) => {
                            let Kind::Object(object) = read(&state, object, true)? else {
                                return Err(Rejection::Unsupported);
                            };
                            self.array(reader, object, true, false)?;
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                        _ => {
                            if let Some((register, kind)) = self.result_step(
                                step,
                                cop.wide,
                                code_index,
                                Some(receiver),
                                &state,
                            )? {
                                write(&mut state, register, kind);
                            }
                        }
                    }
                }
            }

            for target in cop.next.into_iter().chain(cop.branch) {
                if target <= ci {
                    reached_backedge = true;
                }
                if merge_callee(
                    &plan,
                    &mut states,
                    &mut acc_states,
                    &mut operand_states,
                    target,
                    &state,
                    acc,
                    &operands,
                )? {
                    pending.push(target);
                }
            }
        }

        if has_plan_backedge && !reached_backedge {
            return Err(Rejection::Unsupported);
        }
        let return_kind = return_kind.ok_or(Rejection::Unsupported)?;
        let argc = args.len() as u8;
        Ok(InlinedCall {
            callee_input,
            code_index,
            argc,
            receiver,
            args,
            plan,
            states,
            acc_states,
            operand_states,
            nested_calls,
            cold_deopts,
            return_kind,
        })
    }

    /// The register that a bytecode writes, and its representation. The
    /// analysis and the emitter both use this function, so they agree.
    fn result_step(
        &self,
        step: Step,
        wide: bool,
        code: u16,
        receiver: Option<Kind>,
        state: &State,
    ) -> Result<Option<(u8, Kind)>, Rejection> {
        let is_callee = code != 0;
        let numeric = |register| match read(state, register, is_callee)? {
            kind @ (Kind::Int | Kind::Double) => Ok(kind),
            _ => Err(Rejection::Unsupported),
        };
        let arithmetic = |lhs, rhs| {
            Ok(
                if numeric(lhs)? == Kind::Int && numeric(rhs)? == Kind::Int && !wide {
                    Kind::Int
                } else {
                    numeric(rhs)?;
                    Kind::Double
                },
            )
        };
        let key = |register, exact: bool| match numeric(register)? {
            // The original bytecode replaces this key with an integer.
            Kind::Double if exact => Err(Rejection::Unsupported),
            _ => Ok(()),
        };
        Ok(Some(match step {
            Step::Constant(dst, kind, _) => (dst, kind),
            Step::Move(dst, src) => (dst, read(state, src, is_callee)?),
            Step::Update(dst, src, _) => (dst, arithmetic(src, src)?),
            Step::Remainder(dst, lhs, rhs) => (dst, arithmetic(lhs, rhs)?),
            Step::Negate(value) => (value, arithmetic(value, value)?),
            Step::Int32(dst, src) => {
                numeric(src)?;
                (dst, Kind::Int)
            }
            Step::Not(value) => {
                truthy(read(state, value, is_callee)?)?;
                (value, Kind::Bool)
            }
            Step::Binary(dst, lhs, rhs, operation) => {
                let kind = match operation {
                    Binary::Add | Binary::Sub | Binary::Mul => arithmetic(lhs, rhs)?,
                    Binary::Div => {
                        numeric(lhs)?;
                        numeric(rhs)?;
                        Kind::Double
                    }
                    Binary::UnsignedShiftRight => {
                        numeric(lhs)?;
                        numeric(rhs)?;
                        if wide { Kind::Double } else { Kind::Int }
                    }
                    Binary::Compare(condition) => {
                        comparable(
                            condition,
                            read(state, lhs, is_callee)?,
                            read(state, rhs, is_callee)?,
                        )?;
                        Kind::Bool
                    }
                    _ => {
                        numeric(lhs)?;
                        numeric(rhs)?;
                        Kind::Int
                    }
                };
                (dst, kind)
            }
            Step::Compare(lhs, rhs, condition) => {
                comparable(
                    condition,
                    read(state, lhs, is_callee)?,
                    read(state, rhs, is_callee)?,
                )?;
                return Ok(None);
            }
            Step::Test(value, _) => {
                truthy(read(state, value, is_callee)?)?;
                return Ok(None);
            }
            Step::Load(dst, object, index, exact) => {
                key(index, exact)?;
                (dst, self.element(state, object, is_callee)?.1)
            }
            Step::Store(object, index, value) => {
                key(index, false)?;
                numeric(value)?;
                self.element(state, object, is_callee)?;
                return Ok(None);
            }
            Step::Named(dst, object, ic, length) => match read(state, object, is_callee)? {
                Kind::Object(object) => {
                    if !length
                        && let Some(prop) = self.mutable_prop_of(object, code, ic)
                    {
                        (dst, self.mutable_props[usize::from(prop)].kind)
                    } else {
                        let input = self.find(Source::Named {
                            object,
                            code,
                            ic,
                            length,
                        });
                        (dst, self.input_kind(input))
                    }
                }
                Kind::String(_) => {
                    if length {
                        (dst, Kind::Int)
                    } else {
                        let input = self.find(Source::StringProto { code, ic });
                        (dst, self.input_kind(input))
                    }
                }
                _ => return Err(Rejection::Unsupported),
            },
            Step::StoreNamed(object, value, ic) => {
                let Kind::Object(object) = read(state, object, is_callee)? else {
                    return Err(Rejection::Unsupported);
                };
                numeric(value)?;
                self.mutable_prop_of(object, code, ic)
                    .ok_or(Rejection::Unsupported)?;
                return Ok(None);
            }
            Step::Hoisted(dst, source) => {
                if is_callee {
                    match source {
                        Source::This => (dst, receiver.expect("callee receiver")),
                        Source::Global { binding, ic, .. } => {
                            let input = self.find(Source::Global { code, binding, ic });
                            (dst, self.input_kind(input))
                        }
                        _ => return Err(Rejection::Unsupported),
                    }
                } else {
                    (dst, self.input_kind(self.find(source)))
                }
            }
            Step::Push(_)
            | Step::Pop(_)
            | Step::Call(_)
            | Step::Iteration
            | Step::Jump
            | Step::ColdDeopt => {
                return Ok(None);
            }
        }))
    }

    /// Apply an outer bytecode that the analysis accepted.
    pub(super) fn advance(&self, op: &LoopOperation, state: &mut State) -> Option<(u8, Kind)> {
        let result = self
            .result_step(op.step, op.wide.get(), 0, None, state)
            .ok()
            .expect("analyzed bytecode");
        if let Some((register, kind)) = result {
            write(state, register, kind);
        }
        result
    }

    /// Apply a callee bytecode that the analysis accepted.
    pub(super) fn advance_callee(
        &self,
        call: &InlinedCall,
        op: &CalleeOperation,
        state: &mut State,
        acc: &mut Kind,
    ) -> Option<(u8, Kind)> {
        match op.step {
            CalleeStep::GetArgument(dst, arg_index) => {
                let kind = call
                    .args
                    .get(usize::from(arg_index))
                    .copied()
                    .unwrap_or(Kind::Undefined);
                write(state, dst, kind);
                Some((dst, kind))
            }
            CalleeStep::SetAccumulator(src) => {
                *acc = read(state, src, true).ok().expect("analyzed accumulator");
                None
            }
            CalleeStep::FromAccumulator(dst) => {
                let kind = *acc;
                write(state, dst, kind);
                Some((dst, kind))
            }
            CalleeStep::CheckReturn | CalleeStep::Return => None,
            CalleeStep::Loop(step) => {
                let result = self
                    .result_step(step, op.wide, call.code_index, Some(call.receiver), state)
                    .ok()
                    .expect("analyzed callee bytecode");
                if let Some((register, kind)) = result {
                    write(state, register, kind);
                }
                result
            }
        }
    }

    /// The borrowed array in a register, and its element kind.
    pub(super) fn element_of(&self, state: &State, register: u8) -> (usize, Kind) {
        self.element(state, register, false)
            .ok()
            .expect("analyzed array")
    }

    fn element(
        &self,
        state: &State,
        register: u8,
        is_callee: bool,
    ) -> Result<(usize, Kind), Rejection> {
        let Kind::Object(input) = read(state, register, is_callee)? else {
            return Err(Rejection::Unsupported);
        };
        let position = self
            .arrays
            .iter()
            .position(|array| array.input == input)
            .or_else(|| {
                self.array_aliases
                    .iter()
                    .find_map(|&(alias, canon)| (alias == input).then_some(usize::from(canon)))
            })
            .ok_or(Rejection::Unsupported)?;
        Ok((position, self.arrays[position].element))
    }

    pub(super) fn mutable_prop_of(&self, object: u8, code: u16, ic: u32) -> Option<u8> {
        self.named_to_mutable.get(&(object, code, ic)).copied()
    }

    pub(super) fn sample_int(&self, index: usize) -> Option<i32> {
        self.values.get(index).and_then(crate::JsValue::as_i32)
    }

    fn mutable_prop(
        &mut self,
        env: &OptimizedLoopEnv<'_>,
        object: u8,
        code_index: u16,
        ic: u32,
        target_kind: Kind,
    ) -> Result<u8, Rejection> {
        if let Some(&index) = self.named_to_mutable.get(&(object, code_index, ic)) {
            return Ok(index);
        }
        let code = if code_index == 0 {
            env.function.code()
        } else {
            &self.callee_codes[usize::from(code_index - 1)]
        };
        let name = &code.ic[ic as usize].name;
        if let Some(pos) = self
            .mutable_props
            .iter()
            .zip(&self.mutable_prop_names)
            .position(|(prop, existing_name)| prop.object == object && existing_name == name)
        {
            let idx = pos as u8;
            self.named_to_mutable.insert((object, code_index, ic), idx);
            return Ok(idx);
        }
        let obj = self.values[usize::from(object)]
            .as_object_borrowed()
            .ok_or(Rejection::Unsupported)?;
        let value =
            read_mutable_own_data_optimized(code, &obj, ic).ok_or(Rejection::Unsupported)?;
        let initial_kind = Kind::of_primitive(&value).ok_or(Rejection::Unsupported)?;
        let joined = join(initial_kind, target_kind).ok_or(Rejection::Unsupported)?;
        if joined != target_kind {
            self.pending_mutable_prop = Some((object, code_index, ic, joined));
            return Err(Rejection::MutableProp);
        }
        let idx = self.mutable_props.len() as u8;
        self.mutable_props
            .try_push(MutableProp {
                object,
                code: code_index,
                ic,
                kind: joined,
            })
            .map_err(|_| Rejection::Unsupported)?;
        self.mutable_prop_names
            .try_push(name.clone())
            .map_err(|_| Rejection::Unsupported)?;
        self.named_to_mutable.insert((object, code_index, ic), idx);
        Ok(idx)
    }

    fn find_input(&self, source: Source) -> Option<usize> {
        self.inputs
            .iter()
            .position(|input| input.source == source)
            .or_else(|| {
                self.equivalent_inputs
                    .iter()
                    .find_map(|&(alias, index)| (alias == source).then_some(index))
            })
    }

    pub(super) fn find(&self, source: Source) -> usize {
        self.find_input(source).expect("analyzed input")
    }

    /// Distinct inline caches can read the same invariant property or global.
    /// Reuse the first guarded source so the prologue loads it once and the
    /// body shares the resulting representation and array view.
    fn equivalent_input(&self, reader: Reader<'_>, source: Source) -> Option<usize> {
        let Reader::Optimized(env) = reader else {
            return None;
        };
        let resolve_block = |c: u16| -> &CodeBlock {
            if c == 0 {
                env.function.code()
            } else {
                &self.callee_codes[usize::from(c - 1)]
            }
        };
        match source {
            Source::Named {
                object,
                code,
                ic,
                length,
            } => {
                let name = &resolve_block(code).ic[ic as usize].name;
                self.inputs.iter().position(|input| {
                    matches!(input.source, Source::Named {
                        object: other_object, code: other_code, ic: other_ic, length: other_length,
                    } if object == other_object && length == other_length
                        && *name == resolve_block(other_code).ic[other_ic as usize].name)
                })
            }
            Source::Global { code, ic, .. } => {
                let name = &resolve_block(code).ic[ic as usize].name;
                self.inputs.iter().position(|input| {
                    matches!(input.source, Source::Global {
                        code: other_code, ic: other_ic, ..
                    } if *name == resolve_block(other_code).ic[other_ic as usize].name)
                })
            }
            Source::StringProto { code, ic } => {
                let name = &resolve_block(code).ic[ic as usize].name;
                self.inputs.iter().position(|input| {
                    matches!(input.source, Source::StringProto {
                        code: other_code, ic: other_ic,
                    } if *name == resolve_block(other_code).ic[other_ic as usize].name)
                })
            }
            _ => None,
        }
    }

    fn input_kind(&self, input: usize) -> Kind {
        self.inputs[input].kind
    }

    fn input(&mut self, reader: Reader<'_>, source: Source) -> Result<Kind, Rejection> {
        if let Some(index) = self.find_input(source) {
            return Ok(self.input_kind(index));
        }
        if let Some(index) = self.equivalent_input(reader, source) {
            self.equivalent_inputs.push((source, index));
            return Ok(self.input_kind(index));
        }
        let value = match reader {
            Reader::Baseline(context) => source.read(context, &self.values),
            Reader::Optimized(env) => {
                source.read_optimized_value(env, &self.values, &self.callee_codes)
            }
        }
        .ok_or(Rejection::Unsupported)?;
        let kind = if value.is_object() {
            Kind::Object(self.inputs.len() as u8)
        } else if value.is_string() && matches!(reader, Reader::Optimized(_)) {
            Kind::String(self.inputs.len() as u8)
        } else {
            Kind::of_primitive(&value).ok_or(Rejection::Unsupported)?
        };
        self.inputs
            .try_push(Input { source, kind })
            .map_err(|_| Rejection::Unsupported)?;
        self.values.push(value);
        Ok(kind)
    }

    fn array(
        &mut self,
        reader: Reader<'_>,
        input: u8,
        allow_aliases: bool,
        allow_read_only_holey: bool,
    ) -> Result<(), Rejection> {
        if let Some(pos) = self.arrays.iter().position(|array| array.input == input) {
            if !allow_read_only_holey && self.arrays[pos].read_only_holey {
                return Err(Rejection::Unsupported);
            }
            return Ok(());
        }
        if let Some(pos) = self
            .array_aliases
            .iter()
            .find_map(|&(alias, canon)| (alias == input).then_some(usize::from(canon)))
        {
            if !allow_read_only_holey && self.arrays[pos].read_only_holey {
                return Err(Rejection::Unsupported);
            }
            return Ok(());
        }
        let obj = self.values[usize::from(input)]
            .as_object_borrowed()
            .ok_or(Rejection::Unsupported)?;
        let (element, read_only_holey) = if let Some(element) = Array::element(&obj) {
            (element, false)
        } else if allow_read_only_holey
            && matches!(reader, Reader::Optimized(_))
            && Array::is_read_only_holey(&obj)
        {
            (Kind::Int, true)
        } else {
            return Err(Rejection::Unsupported);
        };
        if !read_only_holey
            && allow_aliases
            && matches!(reader, Reader::Optimized(_))
            && let Some(canon) = self.arrays.iter().position(|existing| {
                !existing.read_only_holey
                    && existing.element == element
                    && self.values[usize::from(existing.input)]
                        .as_object_borrowed()
                        .is_some_and(|existing_obj| JsObject::equals(&existing_obj, &obj))
            })
        {
            self.array_aliases
                .try_push((input, canon as u8))
                .map_err(|_| Rejection::Unsupported)?;
            return Ok(());
        }
        self.arrays
            .try_push(Array {
                input,
                element,
                read_only_holey,
            })
            .map_err(|_| Rejection::Unsupported)
    }
}

fn can_return_without(plan: &CalleePlan, skip: usize) -> bool {
    if skip == 0 {
        return false;
    }
    let mut visited = vec![false; plan.operations.len()];
    visited[0] = true;
    let mut work = vec![0_usize];
    while let Some(idx) = work.pop() {
        let op = &plan.operations[idx];
        if matches!(op.step, CalleeStep::Return) {
            return true;
        }
        for succ in op.next.into_iter().chain(op.branch) {
            if succ != skip && !visited[succ] {
                visited[succ] = true;
                work.push(succ);
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn merge_callee(
    plan: &CalleePlan,
    states: &mut [Option<State>],
    acc_states: &mut [Option<Kind>],
    operand_states: &mut [Option<OperandState>],
    target: usize,
    state: &State,
    acc: Kind,
    operands: &OperandState,
) -> Result<bool, Rejection> {
    let live = plan.operations[target].live;
    let mut incoming = *state;
    for (register, held) in incoming.iter_mut().enumerate() {
        if live & bit(register) == 0 {
            *held = None;
        }
    }
    let mut changed = false;
    if let Some(current) = &mut states[target] {
        for (current, incoming) in current.iter_mut().zip(incoming) {
            let merged = match (*current, incoming) {
                (None, None) => None,
                (Some(_), None) | (None, Some(_)) => return Err(Rejection::Unsupported),
                (Some(left), Some(right)) => Some(Held {
                    kind: join(left.kind, right.kind).ok_or(Rejection::Unsupported)?,
                    partial: false,
                    clean: false,
                }),
            };
            changed |= merged != *current;
            *current = merged;
        }
    } else {
        states[target] = Some(incoming);
        changed = true;
    }

    if let Some(current_acc) = &mut acc_states[target] {
        let merged = join(*current_acc, acc).ok_or(Rejection::Unsupported)?;
        changed |= merged != *current_acc;
        *current_acc = merged;
    } else {
        acc_states[target] = Some(acc);
        changed = true;
    }

    if let Some(current_ops) = &mut operand_states[target] {
        if current_ops.len() != operands.len() {
            return Err(Rejection::Unsupported);
        }
        for (left, &right) in current_ops.iter_mut().zip(operands.iter()) {
            let merged = join(*left, right).ok_or(Rejection::Unsupported)?;
            changed |= merged != *left;
            *left = merged;
        }
    } else {
        operand_states[target] = Some(operands.clone());
        changed = true;
    }
    Ok(changed)
}

fn read(state: &State, register: u8, is_callee: bool) -> Result<Kind, Rejection> {
    match state[usize::from(register)] {
        Some(held) if !held.partial => Ok(held.kind),
        _ if is_callee => Err(Rejection::Unsupported),
        _ => Err(Rejection::Input(register)),
    }
}

pub(super) fn write(state: &mut State, register: u8, kind: Kind) {
    state[usize::from(register)] = Some(Held {
        kind,
        partial: false,
        clean: false,
    });
}

fn truthy(kind: Kind) -> Result<(), Rejection> {
    match kind {
        // An object can be the exception that `document.all` needs.
        Kind::Object(_) => Err(Rejection::Unsupported),
        _ => Ok(()),
    }
}

fn comparable(condition: IntCC, lhs: Kind, rhs: Kind) -> Result<(), Rejection> {
    match (lhs, rhs) {
        (Kind::Int | Kind::Double, Kind::Int | Kind::Double) => Ok(()),
        (Kind::Bool, Kind::Bool) if matches!(condition, IntCC::Equal | IntCC::NotEqual) => Ok(()),
        (
            Kind::Null | Kind::Undefined,
            Kind::Null | Kind::Undefined | Kind::Int | Kind::Double | Kind::Bool | Kind::String(_),
        )
        | (
            Kind::Int | Kind::Double | Kind::Bool | Kind::String(_),
            Kind::Null | Kind::Undefined,
        ) if matches!(condition, IntCC::Equal | IntCC::NotEqual) => Ok(()),
        _ => Err(Rejection::Unsupported),
    }
}

/// The narrowest representation of both values.
fn join(left: Kind, right: Kind) -> Option<Kind> {
    match (left, right) {
        _ if left == right => Some(left),
        (Kind::Int, Kind::Double) | (Kind::Double, Kind::Int) => Some(Kind::Double),
        _ => None,
    }
}

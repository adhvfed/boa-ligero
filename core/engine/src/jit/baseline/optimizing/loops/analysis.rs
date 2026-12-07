//! Representation of each register at every bytecode in a loop.

use arrayvec::ArrayVec;
use boa_gc::Gc;
use cranelift_codegen::ir::condcodes::IntCC;
use rustc_hash::FxHashMap;

use crate::{Context, JsObject, builtins::function::OrdinaryFunction, vm::CodeBlock};

use super::{
    Array, Binary, CalleeOperation, CalleePlan, CalleeStep, Input, Kind, LoopOperation, MAX_ARRAYS,
    MAX_CALL_ARGS, MAX_INPUTS, MAX_LOOP_OPERANDS, MAX_REGISTERS, OptimizedLoopEnv, Site, Source,
    Step, Target, bit,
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
    pub(super) return_kind: Kind,
}

enum Rejection {
    /// The loop reads this register from the VM frame.
    Input(u8),
    Unsupported,
}

/// The types of a loop, specialized for the values in the current frame.
pub(super) struct Layout {
    pub(super) inputs: ArrayVec<Input, MAX_INPUTS>,
    pub(super) arrays: ArrayVec<Array, MAX_ARRAYS>,
    /// The state before each bytecode. Unreachable ones have none.
    pub(super) states: Vec<Option<State>>,
    /// The operand stack kinds before each outer bytecode.
    pub(super) operand_states: Vec<Option<OperandState>>,
    /// `CodeBlock`s referenced by inlined callees (`code_index = 1 + pos`).
    pub(super) callee_codes: Vec<Gc<CodeBlock>>,
    /// `(input_index, expected_callee_object)` identity guards for inlined calls.
    pub(super) callee_checks: Vec<(u8, JsObject)>,
    /// Analyzed inlined call plans keyed by outer `LoopOperation` index.
    pub(super) inlined_calls: FxHashMap<usize, InlinedCall>,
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

    fn build(site: &Site, reader: Reader<'_>) -> Option<Self> {
        let mut registers = ArrayVec::<u8, MAX_INPUTS>::new();
        loop {
            let mut layout = Self {
                inputs: ArrayVec::new(),
                arrays: ArrayVec::new(),
                states: vec![None; site.operations.len()],
                operand_states: vec![None; site.operations.len()],
                callee_codes: Vec::new(),
                callee_checks: Vec::new(),
                inlined_calls: FxHashMap::default(),
                values: ArrayVec::new(),
                equivalent_inputs: Vec::new(),
            };
            match layout.infer(site, reader, &registers) {
                Ok(()) => return Some(layout),
                Err(Rejection::Unsupported) => return None,
                // Keep the registers in order, so that every attempt gives
                // the same object the same input.
                Err(Rejection::Input(register)) => registers.try_push(register).ok()?,
            }
        }
    }

    fn infer(
        &mut self,
        site: &Site,
        reader: Reader<'_>,
        registers: &[u8],
    ) -> Result<(), Rejection> {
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
        self.merge(site, 0, &entry, &empty_operands)?;
        while let Some(index) = pending.pop() {
            let op = &site.operations[index];
            let mut state = self.states[index].expect("reached bytecode");
            let mut operands = self.operand_states[index]
                .clone()
                .expect("reached operands");
            self.transfer(site, index, reader, op, &mut state, &mut operands)?;
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(target) = target
                    && self.merge(site, target, &state, &operands)?
                {
                    pending.push(target);
                }
            }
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

    /// Add the state of one predecessor to a bytecode.
    fn merge(
        &mut self,
        site: &Site,
        target: usize,
        state: &State,
        operands: &OperandState,
    ) -> Result<bool, Rejection> {
        let live = site.operations[target].live;
        let mut incoming = *state;
        for (register, held) in incoming.iter_mut().enumerate() {
            if live & bit(register) == 0 {
                *held = None;
            }
        }
        let mut changed = false;
        if let Some(current) = &mut self.states[target] {
            for (current, incoming) in current.iter_mut().zip(incoming) {
                let merged = match (*current, incoming) {
                    (None, None) => None,
                    (Some(held), None) | (None, Some(held)) => Some(Held {
                        partial: true,
                        ..held
                    }),
                    (Some(left), Some(right)) => Some(Held {
                        kind: join(left.kind, right.kind).ok_or(Rejection::Unsupported)?,
                        partial: left.partial || right.partial,
                        clean: left.clean && right.clean,
                    }),
                };
                changed |= merged != *current;
                *current = merged;
            }
        } else {
            self.states[target] = Some(incoming);
            changed = true;
        }

        if let Some(current_ops) = &mut self.operand_states[target] {
            if current_ops.len() != operands.len() {
                return Err(Rejection::Unsupported);
            }
            for (left, &right) in current_ops.iter_mut().zip(operands.iter()) {
                let merged = join(*left, right).ok_or(Rejection::Unsupported)?;
                changed |= merged != *left;
                *left = merged;
            }
        } else {
            self.operand_states[target] = Some(operands.clone());
            changed = true;
        }
        Ok(changed)
    }

    fn transfer(
        &mut self,
        site: &Site,
        index: usize,
        reader: Reader<'_>,
        op: &LoopOperation,
        state: &mut State,
        operands: &mut OperandState,
    ) -> Result<(), Rejection> {
        match op.step {
            Step::Push(src) => {
                let kind = read(state, src, false)?;
                operands
                    .try_push(kind)
                    .map_err(|_| Rejection::Unsupported)?;
                return Ok(());
            }
            Step::Pop(dst) => {
                let kind = operands.pop().ok_or(Rejection::Unsupported)?;
                if let Some(register) = dst {
                    write(state, register, kind);
                }
                return Ok(());
            }
            Step::Call(argument_count) => {
                let needed = usize::from(argument_count) + 2;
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
                operands.truncate(base);
                let return_kind = self.analyze_call(site, index, reader, receiver, callee, args)?;
                operands
                    .try_push(return_kind)
                    .map_err(|_| Rejection::Unsupported)?;
                return Ok(());
            }
            Step::Named(_, object, ic, length) => {
                // Register inputs, `this` and bindings can all supply the object.
                let Kind::Object(object) = read(state, object, false)? else {
                    return Err(Rejection::Unsupported);
                };
                self.input(
                    reader,
                    Source::Named {
                        object,
                        code: 0,
                        ic,
                        length,
                    },
                )?;
            }
            Step::Hoisted(_, source) => {
                self.input(reader, source)?;
            }
            Step::Load(_, object, ..) | Step::Store(object, ..) => {
                let Kind::Object(object) = read(state, object, false)? else {
                    return Err(Rejection::Unsupported);
                };
                self.array(object)?;
            }
            _ => {}
        }
        if let Some((register, kind)) = self.result_step(op.step, op.wide.get(), 0, None, state)? {
            write(state, register, kind);
        }
        Ok(())
    }

    fn analyze_call(
        &mut self,
        site: &Site,
        op_index: usize,
        reader: Reader<'_>,
        receiver: Kind,
        callee: Kind,
        args: ArrayVec<Kind, MAX_CALL_ARGS>,
    ) -> Result<Kind, Rejection> {
        let Reader::Optimized(env) = reader else {
            return Err(Rejection::Unsupported);
        };
        let Kind::Object(callee_input) = callee else {
            return Err(Rejection::Unsupported);
        };
        if let Some(existing) = self.inlined_calls.get(&op_index)
            && existing.callee_input == callee_input
            && existing.receiver == receiver
            && existing.args == args
        {
            return Ok(existing.return_kind);
        }

        let callee_object = self.values[usize::from(callee_input)]
            .as_object()
            .ok_or(Rejection::Unsupported)?;
        if !OrdinaryFunction::is_function_object(&callee_object)
            || callee_object.try_borrow().is_err()
        {
            return Err(Rejection::Unsupported);
        }
        let code = {
            let ordinary = callee_object
                .downcast_ref::<OrdinaryFunction>()
                .ok_or(Rejection::Unsupported)?;
            if ordinary.environments.len() != 0 || *ordinary.realm() != env.function.realm {
                return Err(Rejection::Unsupported);
            }
            let code = ordinary.compiled_code_gc().ok_or(Rejection::Unsupported)?;
            if !code.strict() && !matches!(receiver, Kind::Object(_)) {
                return Err(Rejection::Unsupported);
            }
            if code.register_count as usize + args.len() + 2 > super::super::graph::MAX_FRAME_STACK
            {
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
            self.callee_checks
                .push((callee_input, callee_object.clone()));
        }

        let plan = if let Some(prev) = self.inlined_calls.remove(&op_index)
            && prev.callee_input == callee_input
        {
            prev.plan
        } else {
            CalleePlan::new(&code, &site.callee_wide.borrow()).ok_or(Rejection::Unsupported)?
        };

        let op_count = plan.operations.len();
        let mut states: Vec<Option<State>> = vec![None; op_count];
        let mut acc_states: Vec<Option<Kind>> = vec![None; op_count];
        let mut entry = [None; MAX_REGISTERS];
        let live0 = plan.operations[0].live;
        for (register, held) in entry
            .iter_mut()
            .enumerate()
            .take(usize::from(plan.register_count))
        {
            if live0 & bit(register) != 0 {
                *held = Some(Held {
                    kind: Kind::Undefined,
                    partial: false,
                    clean: false,
                });
            }
        }
        states[0] = Some(entry);
        acc_states[0] = Some(Kind::Undefined);

        let mut pending = vec![0_usize];
        let mut return_kind: Option<Kind> = None;

        while let Some(ci) = pending.pop() {
            let cop = &plan.operations[ci];
            let mut state = states[ci].expect("reached callee bytecode");
            let mut acc = acc_states[ci].expect("reached callee accumulator");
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
                        Step::Named(_, object, ic, length) => {
                            let Kind::Object(object) = read(&state, object, true)? else {
                                return Err(Rejection::Unsupported);
                            };
                            self.input(
                                reader,
                                Source::Named {
                                    object,
                                    code: code_index,
                                    ic,
                                    length,
                                },
                            )?;
                        }
                        Step::Hoisted(_, Source::This) => {}
                        Step::Hoisted(_, Source::Global { binding, ic, .. }) => {
                            self.input(
                                reader,
                                Source::Global {
                                    code: code_index,
                                    binding,
                                    ic,
                                },
                            )?;
                        }
                        Step::Hoisted(_, _) => return Err(Rejection::Unsupported),
                        Step::Load(_, object, ..) | Step::Store(object, ..) => {
                            let Kind::Object(object) = read(&state, object, true)? else {
                                return Err(Rejection::Unsupported);
                            };
                            self.array(object)?;
                        }
                        _ => {}
                    }
                    if let Some((register, kind)) =
                        self.result_step(step, cop.wide, code_index, Some(receiver), &state)?
                    {
                        write(&mut state, register, kind);
                    }
                }
            }

            for target in cop.next.into_iter().chain(cop.branch) {
                if merge_callee(&plan, &mut states, &mut acc_states, target, &state, acc)? {
                    pending.push(target);
                }
            }
        }

        let return_kind = return_kind.ok_or(Rejection::Unsupported)?;
        self.inlined_calls.insert(
            op_index,
            InlinedCall {
                callee_input,
                code_index,
                argc: args.len() as u8,
                receiver,
                args,
                plan,
                states,
                acc_states,
                return_kind,
            },
        );
        Ok(return_kind)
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
            Step::Named(dst, object, ic, length) => {
                let Kind::Object(object) = read(state, object, is_callee)? else {
                    return Err(Rejection::Unsupported);
                };
                let input = self.find(Source::Named {
                    object,
                    code,
                    ic,
                    length,
                });
                (dst, self.input_kind(input))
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
            Step::Push(_) | Step::Pop(_) | Step::Call(_) | Step::Iteration | Step::Jump => {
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
        let position = self.arrays.iter().position(|array| array.input == input);
        let position = position.ok_or(Rejection::Unsupported)?;
        Ok((position, self.arrays[position].element))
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

    /// Distinct inline caches can read the same invariant property. Reuse the
    /// first guarded source so the prologue loads it once and the body shares
    /// the resulting representation and array view.
    fn equivalent_input(&self, reader: Reader<'_>, source: Source) -> Option<usize> {
        let Reader::Optimized(env) = reader else {
            return None;
        };
        let Source::Named {
            object,
            code,
            ic,
            length,
        } = source
        else {
            return None;
        };
        let block = if code == 0 {
            env.function.code()
        } else {
            &self.callee_codes[usize::from(code - 1)]
        };
        let name = &block.ic[ic as usize].name;
        self.inputs.iter().position(|input| {
            matches!(input.source, Source::Named {
                object: other_object, code: other_code, ic: other_ic, length: other_length,
            } if object == other_object && code == other_code && length == other_length
                && *name == block.ic[other_ic as usize].name)
        })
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
        } else {
            Kind::of_primitive(&value).ok_or(Rejection::Unsupported)?
        };
        self.inputs
            .try_push(Input { source, kind })
            .map_err(|_| Rejection::Unsupported)?;
        self.values.push(value);
        Ok(kind)
    }

    fn array(&mut self, input: u8) -> Result<(), Rejection> {
        if self.arrays.iter().any(|array| array.input == input) {
            return Ok(());
        }
        let element = self.values[usize::from(input)]
            .as_object_borrowed()
            .and_then(|object| Array::element(&object))
            .ok_or(Rejection::Unsupported)?;
        self.arrays
            .try_push(Array { input, element })
            .map_err(|_| Rejection::Unsupported)
    }
}

fn merge_callee(
    plan: &CalleePlan,
    states: &mut [Option<State>],
    acc_states: &mut [Option<Kind>],
    target: usize,
    state: &State,
    acc: Kind,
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

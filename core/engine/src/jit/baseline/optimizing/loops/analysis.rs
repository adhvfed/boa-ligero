//! Representation of each register at every bytecode in a loop.

use arrayvec::ArrayVec;
use cranelift_codegen::ir::condcodes::IntCC;

use crate::Context;

use super::{
    Array, Binary, Input, Kind, LoopOperation, MAX_ARRAYS, MAX_INPUTS, MAX_REGISTERS,
    OptimizedLoopEnv, Site, Source, Step, Target, bit,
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
    values: ArrayVec<crate::JsValue, MAX_INPUTS>,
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
                values: ArrayVec::new(),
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
        self.merge(site, 0, &entry)?;
        while let Some(index) = pending.pop() {
            let op = &site.operations[index];
            let mut state = self.states[index].expect("reached bytecode");
            self.transfer(reader, op, &mut state)?;
            for target in std::iter::once(op.next).chain(op.branch) {
                if let Target::Inside(target) = target
                    && self.merge(site, target, &state)?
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
    fn merge(&mut self, site: &Site, target: usize, state: &State) -> Result<bool, Rejection> {
        let live = site.operations[target].live;
        let mut incoming = *state;
        for (register, held) in incoming.iter_mut().enumerate() {
            if live & bit(register) == 0 {
                *held = None;
            }
        }
        let Some(current) = &mut self.states[target] else {
            self.states[target] = Some(incoming);
            return Ok(true);
        };
        let mut changed = false;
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
        Ok(changed)
    }

    fn transfer(
        &mut self,
        reader: Reader<'_>,
        op: &LoopOperation,
        state: &mut State,
    ) -> Result<(), Rejection> {
        if let Step::Named(_, object, ic, length) = op.step {
            // Register inputs, `this` and bindings can all supply the object.
            let Kind::Object(object) = read(state, object)? else {
                return Err(Rejection::Unsupported);
            };
            self.input(reader, Source::Named(object, ic, length))?;
        }
        if let Step::Hoisted(_, source) = op.step {
            self.input(reader, source)?;
        }
        if let Step::Load(_, object, ..) | Step::Store(object, ..) = op.step {
            let Kind::Object(object) = read(state, object)? else {
                return Err(Rejection::Unsupported);
            };
            self.array(object)?;
        }
        if let Some((register, kind)) = self.result(op, state)? {
            write(state, register, kind);
        }
        Ok(())
    }

    /// The register that a bytecode writes, and its representation. The
    /// analysis and the emitter both use this function, so they agree.
    fn result(&self, op: &LoopOperation, state: &State) -> Result<Option<(u8, Kind)>, Rejection> {
        let numeric = |register| match read(state, register)? {
            kind @ (Kind::Int | Kind::Double) => Ok(kind),
            _ => Err(Rejection::Unsupported),
        };
        let wide = op.wide.get();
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
        Ok(Some(match op.step {
            Step::Constant(dst, kind, _) => (dst, kind),
            Step::Move(dst, src) => (dst, read(state, src)?),
            Step::Update(dst, src, _) => (dst, arithmetic(src, src)?),
            Step::Remainder(dst, lhs, rhs) => (dst, arithmetic(lhs, rhs)?),
            Step::Negate(value) => (value, arithmetic(value, value)?),
            Step::Int32(dst, src) => {
                numeric(src)?;
                (dst, Kind::Int)
            }
            Step::Not(value) => {
                truthy(read(state, value)?)?;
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
                        comparable(condition, read(state, lhs)?, read(state, rhs)?)?;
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
                comparable(condition, read(state, lhs)?, read(state, rhs)?)?;
                return Ok(None);
            }
            Step::Test(value, _) => {
                truthy(read(state, value)?)?;
                return Ok(None);
            }
            Step::Load(dst, object, index, exact) => {
                key(index, exact)?;
                (dst, self.element(state, object)?.1)
            }
            Step::Store(object, index, value) => {
                key(index, false)?;
                numeric(value)?;
                self.element(state, object)?;
                return Ok(None);
            }
            Step::Named(dst, object, ic, length) => {
                let Kind::Object(object) = read(state, object)? else {
                    return Err(Rejection::Unsupported);
                };
                let input = self.find(Source::Named(object, ic, length));
                (dst, self.input_kind(input))
            }
            Step::Hoisted(dst, source) => (dst, self.input_kind(self.find(source))),
            Step::Iteration | Step::Jump => return Ok(None),
        }))
    }

    /// Apply a bytecode that the analysis accepted.
    pub(super) fn advance(&self, op: &LoopOperation, state: &mut State) -> Option<(u8, Kind)> {
        let result = self.result(op, state).ok().expect("analyzed bytecode");
        if let Some((register, kind)) = result {
            write(state, register, kind);
        }
        result
    }

    /// The borrowed array in a register, and its element kind.
    pub(super) fn element_of(&self, state: &State, register: u8) -> (usize, Kind) {
        self.element(state, register).ok().expect("analyzed array")
    }

    fn element(&self, state: &State, register: u8) -> Result<(usize, Kind), Rejection> {
        let Kind::Object(input) = read(state, register)? else {
            return Err(Rejection::Unsupported);
        };
        let position = self.arrays.iter().position(|array| array.input == input);
        let position = position.ok_or(Rejection::Unsupported)?;
        Ok((position, self.arrays[position].element))
    }

    pub(super) fn find(&self, source: Source) -> usize {
        self.inputs
            .iter()
            .position(|input| input.source == source)
            .expect("analyzed input")
    }

    fn input_kind(&self, input: usize) -> Kind {
        self.inputs[input].kind
    }

    fn input(&mut self, reader: Reader<'_>, source: Source) -> Result<Kind, Rejection> {
        if let Some(input) = self.inputs.iter().find(|input| input.source == source) {
            return Ok(input.kind);
        }
        let value = match reader {
            Reader::Baseline(context) => source.read(context, &self.values),
            Reader::Optimized(env) => source.read_optimized_value(env, &self.values),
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

fn read(state: &State, register: u8) -> Result<Kind, Rejection> {
    match state[usize::from(register)] {
        Some(held) if !held.partial => Ok(held.kind),
        _ => Err(Rejection::Input(register)),
    }
}

fn write(state: &mut State, register: u8, kind: Kind) {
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

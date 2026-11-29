//! On-stack entry for leaf loop regions over numeric dense storage.

use std::{
    cell::{Cell, OnceCell},
    mem::offset_of,
    ptr,
};

use arrayvec::ArrayVec;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, SigRef, Type, Value, condcodes::IntCC, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{Linkage, Module};
use rustc_hash::FxHashSet;

use crate::{
    Context, JsObject, JsValue,
    jit::{JitExit, JitExitKind, JitExitReason, compile_clock::CompileClock, with_native_backend},
    object::{IndexedProperties, shape::WeakShape},
    vm::{
        CodeBlock,
        opcode::{GetName, IndexOperand, Instruction},
    },
};

use super::{
    super::{
        Operation,
        primitive::{Binary, Primitive, checked_integer_arithmetic},
    },
    HOT_LOOP_ITERATIONS, MAX_CODE_BYTES, MAX_WORK,
};

const MAX_REGISTERS: usize = 32;
const MAX_ARRAYS: usize = 4;
const MAX_BINDINGS: usize = 4;
const MAX_OPERATIONS: usize = 48;
const MAX_SITES: usize = 64;
const MAX_IR: usize = 8_192;
const DISABLED: u32 = u32::MAX;

type Entry = extern "C" fn(*mut Activation) -> u64;

pub(in crate::jit::baseline) struct Tier {
    pub(in crate::jit::baseline) sites: Vec<Box<[Site]>>,
    #[cfg(test)]
    pub(super) threshold: u32,
    pub(super) enabled: bool,
}

impl Tier {
    pub(super) fn from_env() -> Self {
        Self {
            sites: Vec::new(),
            #[cfg(test)]
            threshold: HOT_LOOP_ITERATIONS as u32,
            enabled: std::env::var_os("BOA_JIT_OPTIMIZING_LOOPS").as_deref() == Some("1".as_ref()),
        }
    }

    pub(in crate::jit::baseline) fn collect(
        &self,
        code: &CodeBlock,
        ops: &[Operation],
    ) -> Box<[Site]> {
        if !self.enabled || code.register_count as usize > MAX_REGISTERS {
            return Box::default();
        }
        let capacity = MAX_SITES.saturating_sub(self.sites.iter().map(|sites| sites.len()).sum());
        #[cfg(test)]
        let threshold = self.threshold;
        #[cfg(not(test))]
        let threshold = HOT_LOOP_ITERATIONS as u32;
        ops.iter()
            .enumerate()
            .filter_map(|(index, op)| {
                let Instruction::Jump { address } = op.instruction else {
                    return None;
                };
                let header = address.as_u32();
                let first = ops[..index]
                    .binary_search_by_key(&header, |operation| operation.pc)
                    .ok()?;
                if index - first > MAX_OPERATIONS {
                    return None;
                }
                Site::new(&ops[first..index], header, op.pc, op.next, threshold)
            })
            .take(capacity)
            .collect()
    }
}

#[derive(Clone, Copy)]
enum Op {
    Constant(usize, Number, u64),
    Move(usize, usize),
    ReadBinding(usize, usize),
    Update(usize, usize, i32),
    Arithmetic(usize, usize, usize, Binary),
    Compare(usize, usize, IntCC),
    Load(usize, usize, usize),
    Store(usize, usize, usize),
    Charge,
}

pub(in crate::jit::baseline) struct Site {
    countdown: Cell<u32>,
    pub(in crate::jit::baseline) header: u32,
    pub(in crate::jit::baseline) backedge: u32,
    pub(in crate::jit::baseline) exit: u32,
    ops: Box<[(u32, Op)]>,
    bindings: ArrayVec<IndexOperand, MAX_BINDINGS>,
    kernel: OnceCell<Kernel>,
}

impl Site {
    fn new(
        ops: &[Operation],
        header: u32,
        backedge: u32,
        exit: u32,
        threshold: u32,
    ) -> Option<Self> {
        let mut bindings = ArrayVec::new();
        let mut charge = false;
        let mut compare = false;
        let mut indexed = false;
        let mut linear = Vec::new();
        for operation in ops {
            use Instruction as I;
            let op = match operation.instruction {
                I::IncrementLoopIteration if compare && !charge => {
                    charge = true;
                    Op::Charge
                }
                I::GetName { dst, binding_index } => {
                    let index = if let Some(index) = bindings
                        .iter()
                        .position(|binding| u32::from(*binding) == u32::from(binding_index))
                    {
                        index
                    } else {
                        let index = bindings.len();
                        bindings.try_push(binding_index).ok()?;
                        index
                    };
                    Op::ReadBinding(dst.into(), index)
                }
                I::GetPropertyByValue {
                    dst,
                    object,
                    receiver,
                    key,
                    ..
                } if u32::from(object) == u32::from(receiver) && charge => {
                    indexed = true;
                    Op::Load(dst.into(), object.into(), key.into())
                }
                I::SetPropertyByValue {
                    object,
                    receiver,
                    key,
                    value,
                    ..
                } if u32::from(object) == u32::from(receiver) && charge => {
                    indexed = true;
                    Op::Store(object.into(), key.into(), value.into())
                }
                _ => match Primitive::from_instruction(&operation.instruction)? {
                    Primitive::Constant(dst, bits) => {
                        // Primitive::Constant owns no pointer. Decode its numeric tag
                        // using the same representation used by the boxed lowering.
                        let value = unsafe { JsValue::from_jit_primitive(bits) };
                        let (kind, bits) = Number::read(&value)?;
                        Op::Constant(dst.into(), kind, bits)
                    }
                    Primitive::Move(dst, src) => Op::Move(dst.into(), src.into()),
                    Primitive::Update(dst, src, delta) => Op::Update(dst.into(), src.into(), delta),
                    Primitive::Binary(
                        dst,
                        lhs,
                        rhs,
                        arithmetic @ (Binary::Add | Binary::Sub | Binary::Mul),
                    ) => Op::Arithmetic(dst.into(), lhs.into(), rhs.into(), arithmetic),
                    Primitive::IntegerBranch(lhs, rhs, condition)
                        if !compare && operation.targets == [exit] =>
                    {
                        compare = true;
                        Op::Compare(lhs.into(), rhs.into(), condition)
                    }
                    _ => return None,
                },
            };
            linear.push((operation.pc, op));
        }
        (charge && indexed).then(|| Self {
            countdown: Cell::new(threshold),
            header,
            backedge,
            exit,
            ops: linear.into_boxed_slice(),
            bindings,
            kernel: OnceCell::new(),
        })
    }

    pub(in crate::jit::baseline) fn signature(
        builder: &mut FunctionBuilder<'_>,
        module: &impl Module,
    ) -> SigRef {
        let ptr = module.target_config().pointer_type();
        let mut signature = module.make_signature();
        signature.params.extend([AbiParam::new(ptr); 2]);
        signature.returns.push(AbiParam::new(types::I64));
        builder.import_signature(signature)
    }

    /// Count completed bytecode backedges in the boxed tier.
    pub(in crate::jit::baseline) fn emit_backedge(&self, builder: &mut FunctionBuilder<'_>) {
        let skip = builder.create_block();
        let tick = builder.create_block();
        let counter = self.counter_address(builder);
        let remaining = builder
            .ins()
            .load(types::I32, MemFlags::trusted(), counter, 0);
        let remaining = builder.ins().iadd_imm(remaining, -1);
        let counting =
            builder
                .ins()
                .icmp_imm(IntCC::UnsignedLessThan, remaining, i64::from(DISABLED - 1));
        builder.ins().brif(counting, tick, &[], skip, &[]);
        builder.switch_to_block(tick);
        builder
            .ins()
            .store(MemFlags::trusted(), remaining, counter, 0);
        builder.ins().jump(skip, &[]);
        builder.switch_to_block(skip);
    }

    fn counter_address(&self, builder: &mut FunctionBuilder<'_>) -> Value {
        builder
            .ins()
            .iconst(types::I64, self.countdown.as_ptr() as usize as i64)
    }

    /// Both a boxed jump and interpreter OSR can reach this loop header.
    pub(in crate::jit::baseline) fn emit(
        &self,
        builder: &mut FunctionBuilder<'_>,
        signature: SigRef,
        context: Value,
        normal_exit: Block,
        native_exit: Block,
    ) {
        let slow = builder.create_block();
        let attempt = builder.create_block();
        let check = builder.create_block();
        let ptr = builder.func.dfg.value_type(context);
        let counter = self.counter_address(builder);
        let remaining = builder
            .ins()
            .load(types::I32, MemFlags::trusted(), counter, 0);
        let warm = builder.ins().icmp_imm(IntCC::Equal, remaining, 0);
        builder.ins().brif(warm, attempt, &[], slow, &[]);
        builder.switch_to_block(attempt);
        let site = builder
            .ins()
            .iconst(ptr, ptr::from_ref(self) as usize as i64);
        let entry = builder
            .ins()
            .iconst(ptr, enter as *const () as usize as i64);
        let call = builder
            .ins()
            .call_indirect(signature, entry, &[context, site]);
        let status = builder.inst_results(call)[0];
        let missed = builder.ins().icmp_imm(IntCC::Equal, status, 0);
        builder.ins().brif(missed, slow, &[], check, &[]);
        builder.switch_to_block(check);
        let done = builder
            .ins()
            .icmp_imm(IntCC::Equal, status, i64::from(self.exit));
        builder
            .ins()
            .brif(done, normal_exit, &[], native_exit, &[status.into()]);
        builder.switch_to_block(slow);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Number {
    Int,
    Double,
}

impl Number {
    fn read(value: &JsValue) -> Option<(Self, u64)> {
        if let Some(value) = value.as_integer32() {
            Some((Self::Int, u64::from(value as u32)))
        } else {
            Some((Self::Double, value.as_number()?.to_bits()))
        }
    }

    fn boxed(self, bits: u64) -> JsValue {
        match self {
            Self::Int => JsValue::new(bits as i32),
            Self::Double => JsValue::new(f64::from_bits(bits)),
        }
    }

    const fn ty(self) -> Type {
        match self {
            Self::Int => types::I32,
            Self::Double => types::F64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Number(Number),
    Array(u8),
}

impl Kind {
    fn number(self) -> Option<Number> {
        match self {
            Self::Number(number) => Some(number),
            Self::Array(_) => None,
        }
    }

    fn array(self) -> Option<usize> {
        match self {
            Self::Array(index) => Some(usize::from(index)),
            Self::Number(_) => None,
        }
    }
}

struct Array {
    register: usize,
    number: Number,
    shape: WeakShape,
}

struct Layout {
    inputs: [Option<Kind>; MAX_REGISTERS],
    outputs: [Option<Kind>; MAX_REGISTERS],
    arrays: ArrayVec<Array, MAX_ARRAYS>,
    bindings: ArrayVec<Number, MAX_BINDINGS>,
}

impl Layout {
    fn read(&mut self, context: &Context, register: usize) -> Option<Kind> {
        if let Some(kind) = self.outputs[register].or(self.inputs[register]) {
            return Some(kind);
        }
        let value = context.vm.get_register(register);
        let kind = if let Some((kind, _)) = Number::read(value) {
            Kind::Number(kind)
        } else {
            let object = value.as_object_borrowed()?;
            if !object.is_array() {
                return None;
            }
            let object = object.try_borrow().ok()?;
            let number = match object.properties().indexed_properties {
                IndexedProperties::DenseI32(_) => Number::Int,
                IndexedProperties::DenseF64(_) => Number::Double,
                _ => return None,
            };
            let index = self.arrays.len();
            self.arrays
                .try_push(Array {
                    register,
                    number,
                    shape: object.shape().into(),
                })
                .ok()?;
            Kind::Array(index as u8)
        };
        self.inputs[register] = Some(kind);
        Some(kind)
    }

    fn specialize(context: &Context, site: &Site) -> Option<Self> {
        let mut layout = Self {
            inputs: [None; MAX_REGISTERS],
            outputs: [None; MAX_REGISTERS],
            arrays: ArrayVec::new(),
            bindings: ArrayVec::new(),
        };
        for &index in &site.bindings {
            layout
                .bindings
                .push(Number::read(&GetName::try_read(index, context)?)?.0);
        }
        for &(_, op) in &site.ops {
            let (dst, kind) = match op {
                Op::Constant(dst, kind, _) => (dst, Kind::Number(kind)),
                Op::Move(dst, src) => (dst, layout.read(context, src)?),
                Op::ReadBinding(dst, index) => (dst, Kind::Number(layout.bindings[index])),
                Op::Update(dst, src, _) => {
                    (dst, Kind::Number(layout.read(context, src)?.number()?))
                }
                Op::Arithmetic(dst, lhs, rhs, _) => {
                    let lhs = layout.read(context, lhs)?.number()?;
                    let rhs = layout.read(context, rhs)?.number()?;
                    let kind = if lhs == Number::Int && rhs == Number::Int {
                        Number::Int
                    } else {
                        Number::Double
                    };
                    (dst, Kind::Number(kind))
                }
                Op::Compare(lhs, rhs, _) => {
                    if layout.read(context, lhs)?.number()? != Number::Int
                        || layout.read(context, rhs)?.number()? != Number::Int
                    {
                        return None;
                    }
                    continue;
                }
                Op::Load(dst, object, key) => {
                    let object = layout.read(context, object)?.array()?;
                    if layout.read(context, key)?.number()? != Number::Int {
                        return None;
                    }
                    (dst, Kind::Number(layout.arrays[object].number))
                }
                Op::Store(object, key, src) => {
                    let object = layout.read(context, object)?.array()?;
                    let src = layout.read(context, src)?.number()?;
                    if layout.read(context, key)?.number()? != Number::Int
                        || (layout.arrays[object].number == Number::Int && src != Number::Int)
                    {
                        return None;
                    }
                    continue;
                }
                Op::Charge => continue,
            };
            layout.outputs[dst] = Some(kind);
        }
        if layout
            .inputs
            .iter()
            .zip(&layout.outputs)
            .any(|(&input, &output)| {
                matches!(input, Some(Kind::Array(_))) && output.is_some()
                    || input.is_some() && output.is_some() && input != output
            })
        {
            return None;
        }
        Some(layout)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    data: *mut u8,
    len: u32,
}

#[repr(C)]
struct Activation {
    views: [View; MAX_ARRAYS],
    bindings: [u64; MAX_BINDINGS],
    numbers: [u64; MAX_REGISTERS],
    iterations: u64,
    completed: u32,
}

struct Exit {
    status: u64,
    writes: [Option<Kind>; MAX_REGISTERS],
}

struct Kernel {
    layout: Layout,
    entry: Entry,
    exits: Vec<Exit>,
    misses: Cell<u8>,
}

impl Kernel {
    fn run(&self, context: &mut Context, site: &Site) -> Option<(u64, u64)> {
        let mut activation = Activation {
            views: [View {
                data: ptr::null_mut(),
                len: 0,
            }; MAX_ARRAYS],
            bindings: [0; MAX_BINDINGS],
            numbers: [0; MAX_REGISTERS],
            iterations: 0,
            completed: 0,
        };
        for (slot, (&index, &expected)) in
            site.bindings.iter().zip(&self.layout.bindings).enumerate()
        {
            let (number, bits) = Number::read(&GetName::try_read(index, context)?)?;
            if number != expected {
                return None;
            }
            activation.bindings[slot] = bits;
        }
        for (register, kind) in self.layout.inputs.iter().enumerate() {
            if let Some(Kind::Number(expected)) = kind {
                let (number, bits) = Number::read(context.vm.get_register(register))?;
                if number != *expected {
                    return None;
                }
                activation.numbers[register] = bits;
            }
        }
        let exit = {
            let mut objects = ArrayVec::<_, MAX_ARRAYS>::new();
            for array in &self.layout.arrays {
                let object = context
                    .vm
                    .get_register(array.register)
                    .as_object_borrowed()?;
                if !object.is_array() {
                    return None;
                }
                objects.push(object);
            }
            let mut borrows = ArrayVec::<_, MAX_ARRAYS>::new();
            for (index, (array, object)) in self.layout.arrays.iter().zip(&objects).enumerate() {
                if let Some(previous) = objects[..index]
                    .iter()
                    .position(|other| JsObject::equals(other, object))
                {
                    // A second register can name the same backing store. Reuse
                    // its live borrow and preserve load/store order in the IR.
                    let previous_array = &self.layout.arrays[previous];
                    if array.number != previous_array.number || array.shape != previous_array.shape
                    {
                        return None;
                    }
                    activation.views[index] = activation.views[previous];
                    continue;
                }
                let mut object = object.try_borrow_mut().ok()?;
                if !array.shape.points_to(object.shape()) {
                    return None;
                }
                let (data, len) = match (
                    &mut object.properties_mut().indexed_properties,
                    array.number,
                ) {
                    (IndexedProperties::DenseI32(values), Number::Int) => {
                        (values.as_mut_ptr().cast(), values.len())
                    }
                    (IndexedProperties::DenseF64(values), Number::Double) => {
                        (values.as_mut_ptr().cast(), values.len())
                    }
                    _ => return None,
                };
                activation.views[index] = View {
                    data,
                    len: u32::try_from(len).ok()?,
                };
                borrows.push(object);
            }
            // The object and environment guards remain valid through the
            // kernel: it only accesses in-bounds numeric storage and cannot
            // call, resize an array, collect, or mutate a binding.
            (self.entry)(&raw mut activation)
        };

        let exit = &self.exits[exit as usize];
        for (register, &kind) in exit.writes.iter().enumerate() {
            let prior = if activation.completed == 0 {
                None
            } else {
                self.layout.outputs[register]
            };
            let Some(kind) = kind.or(prior) else {
                continue;
            };
            let value = match kind {
                Kind::Number(number) => number.boxed(activation.numbers[register]),
                Kind::Array(index) => context
                    .vm
                    .get_register(self.layout.arrays[usize::from(index)].register)
                    .clone(),
            };
            context.vm.set_register(register, value);
        }
        let frame = context.vm.frame_mut();
        frame.loop_iteration_count = frame
            .loop_iteration_count
            .wrapping_add(activation.iterations);
        Some((exit.status, activation.iterations))
    }
}

extern "C" fn enter(context: *mut Context, site: *const Site) -> u64 {
    // SAFETY: the boxed caller owns an exclusive Context and the backend
    // retains the site in a boxed slice for the lifetime of that caller.
    let (context, site) = unsafe { (&mut *context, &*site) };
    if context.requires_execution_checkpoints()
        || context.vm.runtime_limits.loop_iteration_limit() != u64::MAX
    {
        return 0;
    }
    with_native_backend(context, |context, backend| {
        let tier = backend.optimizing.as_deref_mut()?;
        if site.kernel.get().is_none() {
            // Do not retry compiler failures at every subsequent header.
            site.countdown.set(DISABLED);
            let layout = Layout::specialize(context, site)?;
            let clock = CompileClock::start();
            let kernel = compile(tier, site, layout);
            super::Tier::record_compile_time(&mut tier.stats, clock);
            site.kernel.set(kernel?).ok()?;
            tier.stats.loop_compiled += 1;
            site.countdown.set(0);
        }
        let kernel = site.kernel.get()?;
        let outcome = kernel.run(context, site);
        if let Some((status, iterations)) = outcome {
            tier.stats.loop_entries += 1;
            tier.stats.loop_iterations = tier.stats.loop_iterations.saturating_add(iterations);
            tier.stats.loop_exits += u64::from(status != u64::from(site.exit));
            if iterations != 0 || status == u64::from(site.exit) {
                kernel.misses.set(0);
                return Some(status);
            }
        }
        let misses = kernel.misses.get() + 1;
        kernel.misses.set(misses);
        // Avoid adding a helper call to each iteration of a different loop
        // layout. A cold countdown leaves room for inputs to change again.
        site.countdown.set(if misses == 8 { DISABLED } else { 512 });
        outcome.map(|(status, _)| status)
    })
    .flatten()
    .unwrap_or(0)
}

struct Lowering<'a> {
    layout: &'a Layout,
    registers: [Option<Variable>; MAX_REGISTERS],
    writes: [Option<Kind>; MAX_REGISTERS],
    views: ArrayVec<(Value, Value), MAX_ARRAYS>,
    bindings: ArrayVec<Value, MAX_BINDINGS>,
    iterations: Variable,
    completed: Variable,
    exits: Vec<Exit>,
    exit_block: Block,
    checked_indices: FxHashSet<(usize, Value)>,
}

impl Lowering<'_> {
    fn kind(&self, register: usize) -> Kind {
        self.writes[register]
            .or(self.layout.inputs[register])
            .expect("validated operand")
    }

    fn number(&self, builder: &mut FunctionBuilder<'_>, register: usize) -> (Number, Value) {
        let kind = self
            .kind(register)
            .number()
            .expect("validated numeric operand");
        (
            kind,
            builder.use_var(self.registers[register].expect("numeric lane")),
        )
    }

    fn assign(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        register: usize,
        kind: Kind,
        raw: Option<Value>,
    ) {
        self.writes[register] = Some(kind);
        if let Some(raw) = raw {
            builder.def_var(self.registers[register].expect("numeric lane"), raw);
        }
    }

    fn branch(&mut self, builder: &mut FunctionBuilder<'_>, condition: Value, status: u64) {
        let next = builder.create_block();
        let exit = builder.ins().iconst(types::I64, self.exits.len() as i64);
        self.exits.push(Exit {
            status,
            writes: self.writes,
        });
        builder
            .ins()
            .brif(condition, self.exit_block, &[exit.into()], next, &[]);
        builder.switch_to_block(next);
    }

    fn element(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        object: usize,
        key: usize,
        pc: u32,
    ) -> (Number, Value) {
        let array = self.kind(object).array().expect("validated array");
        let kind = self.layout.arrays[array].number;
        let (data, len) = self.views[array];
        let (_, raw) = self.number(builder, key);
        let index = builder.ins().ireduce(types::I32, raw);
        if self.checked_indices.insert((array, raw)) {
            // The unsigned comparison also rejects negative indices. The
            // same SSA index into this pinned view needs only one check.
            let outside = builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, index, len);
            self.branch(
                builder,
                outside,
                JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::DenseElement, pc),
            );
        }
        let index = builder.ins().uextend(types::I64, index);
        let offset = builder
            .ins()
            .ishl_imm(index, i64::from(kind.ty().bytes().trailing_zeros()));
        (kind, builder.ins().iadd(data, offset))
    }

    fn update(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        arithmetic: Binary,
        (lhs_kind, lhs): (Number, Value),
        (rhs_kind, rhs): (Number, Value),
        pc: u32,
    ) -> (Kind, Value) {
        if lhs_kind == Number::Int && rhs_kind == Number::Int {
            let lhs = builder.ins().ireduce(types::I32, lhs);
            let rhs = builder.ins().ireduce(types::I32, rhs);
            let (result, miss) = checked_integer_arithmetic(builder, arithmetic, lhs, rhs);
            self.branch(
                builder,
                miss,
                JitExit::encode_with_reason(JitExitKind::Deopt, JitExitReason::IntegerOverflow, pc),
            );
            (
                Kind::Number(Number::Int),
                builder.ins().uextend(types::I64, result),
            )
        } else {
            let lhs = as_double(builder, lhs_kind, lhs);
            let rhs = as_double(builder, rhs_kind, rhs);
            let result = match arithmetic {
                Binary::Add => builder.ins().fadd(lhs, rhs),
                Binary::Sub => builder.ins().fsub(lhs, rhs),
                Binary::Mul => builder.ins().fmul(lhs, rhs),
                _ => unreachable!("validated arithmetic"),
            };
            (
                Kind::Number(Number::Double),
                raw_number(builder, Number::Double, result),
            )
        }
    }

    fn emit(&mut self, builder: &mut FunctionBuilder<'_>, site: &Site) {
        for &(pc, op) in &site.ops {
            let (dst, kind, value) = match op {
                Op::Constant(dst, kind, bits) => (
                    dst,
                    Kind::Number(kind),
                    Some(builder.ins().iconst(types::I64, bits as i64)),
                ),
                Op::Move(dst, src) => {
                    let kind = self.kind(src);
                    let value = kind.number().map(|_| self.number(builder, src).1);
                    (dst, kind, value)
                }
                Op::ReadBinding(dst, index) => (
                    dst,
                    Kind::Number(self.layout.bindings[index]),
                    Some(self.bindings[index]),
                ),
                Op::Update(dst, src, delta) => {
                    let (kind, src) = self.number(builder, src);
                    let bits = match kind {
                        Number::Int => i64::from(delta as u32),
                        Number::Double => f64::from(delta).to_bits() as i64,
                    };
                    let delta = builder.ins().iconst(types::I64, bits);
                    let (kind, value) =
                        self.update(builder, Binary::Add, (kind, src), (kind, delta), pc);
                    (dst, kind, Some(value))
                }
                Op::Arithmetic(dst, lhs, rhs, arithmetic) => {
                    let lhs = self.number(builder, lhs);
                    let rhs = self.number(builder, rhs);
                    let (kind, value) = self.update(builder, arithmetic, lhs, rhs, pc);
                    (dst, kind, Some(value))
                }
                Op::Compare(lhs, rhs, condition) => {
                    let (_, lhs) = self.number(builder, lhs);
                    let (_, rhs) = self.number(builder, rhs);
                    let lhs = builder.ins().ireduce(types::I32, lhs);
                    let rhs = builder.ins().ireduce(types::I32, rhs);
                    let done = builder.ins().icmp(condition, lhs, rhs);
                    self.branch(builder, done, u64::from(site.exit));
                    continue;
                }
                Op::Load(dst, object, key) => {
                    let (kind, address) = self.element(builder, object, key, pc);
                    let value = builder
                        .ins()
                        .load(kind.ty(), MemFlags::trusted(), address, 0);
                    (
                        dst,
                        Kind::Number(kind),
                        Some(raw_number(builder, kind, value)),
                    )
                }
                Op::Store(object, key, src) => {
                    let (kind, address) = self.element(builder, object, key, pc);
                    let (src, value) = self.number(builder, src);
                    let value = match kind {
                        Number::Int => builder.ins().ireduce(types::I32, value),
                        Number::Double => as_double(builder, src, value),
                    };
                    builder.ins().store(MemFlags::trusted(), value, address, 0);
                    continue;
                }
                Op::Charge => {
                    let iterations = builder.use_var(self.iterations);
                    let iterations = builder.ins().iadd_imm(iterations, 1);
                    builder.def_var(self.iterations, iterations);
                    continue;
                }
            };
            self.assign(builder, dst, kind, value);
        }
    }
}

fn raw_number(builder: &mut FunctionBuilder<'_>, kind: Number, value: Value) -> Value {
    match kind {
        Number::Int => builder.ins().uextend(types::I64, value),
        Number::Double => builder.ins().bitcast(types::I64, MemFlags::new(), value),
    }
}

fn as_double(builder: &mut FunctionBuilder<'_>, kind: Number, raw: Value) -> Value {
    match kind {
        Number::Int => {
            let integer = builder.ins().ireduce(types::I32, raw);
            builder.ins().fcvt_from_sint(types::F64, integer)
        }
        Number::Double => builder.ins().bitcast(types::F64, MemFlags::new(), raw),
    }
}

fn compile(tier: &mut super::Tier, site: &Site, layout: Layout) -> Option<Kernel> {
    if tier.work >= MAX_WORK || tier.code_bytes >= MAX_CODE_BYTES {
        return None;
    }
    let mut context = tier.module.make_context();
    let mut frontend = FunctionBuilderContext::new();
    context
        .func
        .signature
        .params
        .push(AbiParam::new(types::I64));
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I64));
    let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
    let entry = builder.create_block();
    let header = builder.create_block();
    let exit_block = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.append_block_param(exit_block, types::I64);
    builder.switch_to_block(entry);
    let activation = builder.block_params(entry)[0];
    let zero = builder.ins().iconst(types::I64, 0);
    let mut lower = Lowering {
        layout: &layout,
        registers: [None; MAX_REGISTERS],
        writes: [None; MAX_REGISTERS],
        views: ArrayVec::new(),
        bindings: ArrayVec::new(),
        iterations: builder.declare_var(types::I64),
        completed: builder.declare_var(types::I32),
        exits: Vec::new(),
        exit_block,
        checked_indices: FxHashSet::default(),
    };
    let incomplete = builder.ins().iconst(types::I32, 0);
    builder.def_var(lower.completed, incomplete);
    builder.def_var(lower.iterations, zero);
    for index in 0..layout.arrays.len() {
        let base = offset_of!(Activation, views) + index * size_of::<View>();
        let data = builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            activation,
            (base + offset_of!(View, data)) as i32,
        );
        let len = builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            activation,
            (base + offset_of!(View, len)) as i32,
        );
        lower.views.push((data, len));
    }
    for index in 0..layout.bindings.len() {
        let offset = offset_of!(Activation, bindings) + index * size_of::<u64>();
        lower.bindings.push(builder.ins().load(
            types::I64,
            MemFlags::trusted(),
            activation,
            offset as i32,
        ));
    }
    // A register can be reused for values with different representations.
    // Its carrier holds unboxed bits, and each operation uses its SSA type
    // at that point. Exit maps, never the raw bits, determine how to box it.
    for (register, input) in layout.inputs.iter().enumerate() {
        let offset = offset_of!(Activation, numbers) + register * size_of::<u64>();
        let variable = builder.declare_var(types::I64);
        let initial = if matches!(input, Some(Kind::Number(_))) {
            builder
                .ins()
                .load(types::I64, MemFlags::trusted(), activation, offset as i32)
        } else {
            zero
        };
        builder.def_var(variable, initial);
        lower.registers[register] = Some(variable);
    }
    builder.ins().jump(header, &[]);
    builder.switch_to_block(header);
    lower.emit(&mut builder, site);
    let complete = builder.ins().iconst(types::I32, 1);
    builder.def_var(lower.completed, complete);
    builder.ins().jump(header, &[]);
    builder.switch_to_block(exit_block);
    for (register, variable) in lower.registers.iter().enumerate() {
        if layout.outputs[register].is_some()
            || lower
                .exits
                .iter()
                .any(|exit| exit.writes[register].is_some())
        {
            let raw = builder.use_var(variable.expect("register carrier"));
            let offset = offset_of!(Activation, numbers) + register * size_of::<u64>();
            builder
                .ins()
                .store(MemFlags::trusted(), raw, activation, offset as i32);
        }
    }
    let iterations = builder.use_var(lower.iterations);
    builder.ins().store(
        MemFlags::trusted(),
        iterations,
        activation,
        offset_of!(Activation, iterations) as i32,
    );
    let completed = builder.use_var(lower.completed);
    builder.ins().store(
        MemFlags::trusted(),
        completed,
        activation,
        offset_of!(Activation, completed) as i32,
    );
    let exit = builder.block_params(exit_block)[0];
    builder.ins().return_(&[exit]);
    builder.seal_all_blocks();
    builder.finalize();

    let work = context
        .func
        .layout
        .blocks()
        .map(|block| context.func.layout.block_insts(block).count())
        .sum::<usize>();
    if work > MAX_IR || work > MAX_WORK - tier.work {
        return None;
    }
    // Count rejected machine-code attempts as work, too.
    tier.work += work;
    let serial = tier.serial;
    tier.serial += 1;
    let id = tier
        .module
        .declare_function(
            &format!("jit_loop_{serial}"),
            Linkage::Local,
            &context.func.signature,
        )
        .ok()?;
    tier.module.define_function(id, &mut context).ok()?;
    let code_bytes = context.compiled_code()?.code_buffer().len();
    tier.code_bytes += code_bytes;
    tier.module.finalize_definitions().ok()?;
    // SAFETY: the function above accepts a pointer to Activation and
    // returns the index of an exit map retained alongside the entry.
    let entry =
        unsafe { std::mem::transmute::<*const u8, Entry>(tier.module.get_finalized_function(id)) };
    let exits = lower.exits;
    Some(Kernel {
        layout,
        entry,
        exits,
        misses: Cell::new(0),
    })
}

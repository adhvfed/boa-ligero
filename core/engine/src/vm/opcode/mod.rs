#![allow(clippy::inline_always)]
#![allow(clippy::doc_markdown)]
//! Boa's VM opcode definitions and bytecode dispatch.
//!
//! The bytecompiler lowers ECMAScript runtime semantics into these opcode families, which are then
//! executed by the virtual machine. Most opcode submodules mirror a part of the specification,
//! such as function calls, environment records, iteration, property access, or class evaluation.
//! See the general runtime semantics overview in the [specification][spec].
//!
//! When the specification marks an abstract operation as infallible with `!`, Boa treats the
//! corresponding condition as an internal bytecode invariant. In those cases, malformed
//! bytecode is treated as an engine bug and may trip an assertion instead of returning a
//! recoverable JavaScript exception.
//!
//! [spec]: https://tc39.es/ecma262/#sec-runtime-semantics-evaluation
use crate::{
    Context,
    vm::{
        ResultPlace, completion_record::CompletionRecord, completion_record::IntoCompletionRecord,
    },
};
use args::{Argument, read};
use std::ops::ControlFlow;
#[cfg(not(feature = "trace"))]
use std::{
    cell::{Cell, OnceCell},
    ptr::NonNull,
};
use thin_vec::ThinVec;

mod args;

#[cfg(not(feature = "trace"))]
mod apply_forward;
#[cfg(all(
    feature = "jit",
    not(feature = "trace"),
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) use apply_forward::ReceiverApplyForward;
#[cfg(all(feature = "jit", not(feature = "trace")))]
pub(crate) use apply_forward::enter_native as enter_forwarded_apply;

#[cfg(not(feature = "trace"))]
mod call_operands;

#[cfg(not(feature = "trace"))]
mod planned_calls;
#[cfg(not(feature = "trace"))]
pub(crate) use planned_calls::ResultCollector;

#[cfg(not(feature = "trace"))]
mod lean;

#[cfg(not(feature = "trace"))]
mod register_blocks;
#[cfg(all(feature = "jit", not(feature = "trace")))]
pub(crate) use register_blocks::RegisterRun;

#[cfg(not(feature = "trace"))]
mod initializer;
#[cfg(not(feature = "trace"))]
pub(crate) use initializer::try_forwarded_initializer;

#[cfg(not(feature = "trace"))]
mod short_methods;

#[cfg(not(feature = "trace"))]
mod forward_calls;

#[cfg(not(feature = "trace"))]
mod transfers;

#[cfg(all(test, not(feature = "trace")))]
mod metering_tests;

#[cfg(all(test, not(feature = "trace")))]
mod clock_read_tests;

#[cfg(all(test, not(feature = "trace")))]
mod prepaid_tests;

// Operation modules
mod arguments;
mod r#await;
mod binary_ops;
mod call;
mod concat;
mod control_flow;
mod copy;
mod define;
mod delete;
mod environment;
mod function;
mod generator;
mod get;
mod iteration;
mod meta;
mod new;
mod nop;
mod object;
mod pop;
mod push;
mod resource_management;
mod rest_parameter;
mod set;
mod switch;
mod templates;
mod to;
mod unary_ops;
mod value;

// Operation structs
#[doc(inline)]
pub(crate) use arguments::*;
#[doc(inline)]
pub(crate) use r#await::*;
#[doc(inline)]
pub(crate) use binary_ops::*;
#[doc(inline)]
pub(crate) use call::*;
#[doc(inline)]
pub(crate) use concat::*;
#[doc(inline)]
pub(crate) use control_flow::*;
#[doc(inline)]
pub(crate) use copy::*;
#[doc(inline)]
pub(crate) use define::*;
#[doc(inline)]
pub(crate) use delete::*;
#[doc(inline)]
pub(crate) use environment::*;
#[doc(inline)]
pub(crate) use function::*;
#[doc(inline)]
pub(crate) use generator::*;
#[doc(inline)]
pub(crate) use get::*;
#[doc(inline)]
pub(crate) use iteration::*;
#[doc(inline)]
pub(crate) use meta::*;
#[doc(inline)]
pub(crate) use new::*;
#[doc(inline)]
pub(crate) use nop::*;
#[doc(inline)]
pub(crate) use object::*;
#[doc(inline)]
pub(crate) use pop::*;
#[doc(inline)]
pub(crate) use push::*;
#[doc(inline)]
pub(crate) use resource_management::*;
#[doc(inline)]
pub(crate) use rest_parameter::*;
#[doc(inline)]
pub(crate) use set::*;
#[doc(inline)]
pub(crate) use switch::*;
#[doc(inline)]
pub(crate) use templates::*;
#[doc(inline)]
pub(crate) use to::*;
#[doc(inline)]
pub(crate) use unary_ops::*;
#[doc(inline)]
pub(crate) use value::*;

/// Specific opcodes for bindings.
///
/// This separate enum exists to make matching exhaustive where needed.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BindingOpcode {
    Var,
    InitVar,
    InitLexical,
    SetName,
}

/// The `Operation` trait implements the execution code along with the
/// identifying Name and Instruction value for an Boa Opcode.
///
/// This trait should be implemented for a struct that corresponds with
/// any arm of the `OpCode` enum.
pub(crate) trait Operation {
    const NAME: &'static str;
    #[allow(unused)] // TODO: need to double check usage.
    const INSTRUCTION: &'static str;
    const COST: u8;
}

/// The compile time representation of bytecode instructions.
#[derive(Debug)]
pub(crate) struct BytecodeEmitter {
    bytes: Vec<u8>,
    /// One more than the highest register that any emitted instruction names.
    register_bound: u32,
    #[cfg(not(feature = "trace"))]
    transfers: ThinVec<(usize, Opcode)>,
    /// The offset of the latest instruction.
    #[cfg(not(feature = "trace"))]
    latest_instruction: usize,
    /// The offset of the instruction before the latest one.
    #[cfg(not(feature = "trace"))]
    previous_instruction: usize,
    /// The interpreter opcode of the latest call operand, and its start and end.
    #[cfg(not(feature = "trace"))]
    latest_operand: Option<(Opcode, usize, usize)>,
    /// The offset of the latest `Call` or `New` instruction.
    #[cfg(not(feature = "trace"))]
    latest_call: Option<usize>,
}

impl BytecodeEmitter {
    /// Create a new [`BytecodeEmitter`] instance.
    pub(crate) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            register_bound: 0,
            #[cfg(not(feature = "trace"))]
            transfers: ThinVec::new(),
            #[cfg(not(feature = "trace"))]
            latest_instruction: 0,
            #[cfg(not(feature = "trace"))]
            previous_instruction: 0,
            #[cfg(not(feature = "trace"))]
            latest_operand: None,
            #[cfg(not(feature = "trace"))]
            latest_call: None,
        }
    }

    /// Convert the [`BytecodeEmitter`] into a [`Bytecode`] instance.
    pub(crate) fn into_bytecode(self) -> Bytecode {
        #[cfg(not(feature = "trace"))]
        let canonical: std::sync::Arc<[u8]> = self.bytes.into();
        #[cfg(feature = "trace")]
        let canonical = self.bytes.into_boxed_slice();

        #[cfg(not(feature = "trace"))]
        let transfer_image = (!self.transfers.is_empty()).then(|| {
            let mut bytes: Box<[u8]> = canonical.as_ref().into();
            for (pc, opcode) in self.transfers {
                bytes[pc] = opcode.encode();
            }
            std::sync::Arc::<[u8]>::from(bytes)
        });
        Bytecode {
            register_bound: self.register_bound,
            #[cfg(not(feature = "trace"))]
            interpreter_bytes: Cell::new(NonNull::from(
                transfer_image.as_deref().unwrap_or(&canonical),
            )),
            #[cfg(not(feature = "trace"))]
            transfer_image,
            canonical,
            #[cfg(not(feature = "trace"))]
            register_blocks: OnceCell::new(),
            #[cfg(not(feature = "trace"))]
            short_method: OnceCell::new(),
        }
    }

    /// Continue a run of call operands if the latest one ends at `start`.
    #[cfg(not(feature = "trace"))]
    fn continue_operands(&mut self, start: usize) {
        if let Some((operand, operand_start, end)) = self.latest_operand
            && end == start
            && let Some(opcode) = call_operands::run_start(operand)
        {
            self.transfers.push((operand_start, opcode));
        }
    }

    /// Copy a register to the stack.
    pub(crate) fn emit_copy_register_to_stack(&mut self, src: RegisterOperand) {
        #[cfg(not(feature = "trace"))]
        let start = self.bytes.len();
        self.emit_push_from_register(src);
        #[cfg(not(feature = "trace"))]
        {
            self.continue_operands(start);
            self.latest_operand = Some((Opcode::PushFromRegister, start, self.bytes.len()));
        }
    }

    /// Transfer a temporary to the stack at its final use.
    pub(crate) fn emit_take_register_to_stack(&mut self, src: RegisterOperand) {
        #[cfg(not(feature = "trace"))]
        let (producer, transfer) = (self.latest_instruction, self.bytes.len());
        self.emit_push_from_register(src);
        #[cfg(not(feature = "trace"))]
        {
            self.transfers.push((transfer, transfers::TAKE_TO_STACK));
            // Append the producer's result directly if it only passes through
            // the temporary. A jump can still enter at the transfer.
            let (opcode, start) = if let Some(marker) =
                call_operands::marker(Opcode::decode(self.bytes[producer]))
                && read::<u32>(&self.bytes, producer + 1).0 == u32::from(src)
            {
                self.transfers.push((producer, marker));
                (marker, producer)
            } else {
                (transfers::TAKE_TO_STACK, transfer)
            };
            self.continue_operands(start);
            self.latest_operand = Some((opcode, start, self.bytes.len()));
        }
    }

    /// Transfer a method call's receiver and function to the stack.
    pub(crate) fn emit_take_method_to_stack(
        &mut self,
        receiver: RegisterOperand,
        function: RegisterOperand,
    ) {
        #[cfg(not(feature = "trace"))]
        let (object, load, transfer) = (
            self.previous_instruction,
            self.latest_instruction,
            self.bytes.len(),
        );
        self.emit_push_from_register(receiver);
        self.emit_push_from_register(function);
        #[cfg(not(feature = "trace"))]
        {
            self.transfers.push((transfer, transfers::TAKE_TO_STACK));
            self.transfers.push((
                transfer + REGISTER_INSTRUCTION_WIDTH as usize,
                transfers::TAKE_TO_STACK,
            ));
            let operand = |instruction: usize, index: usize| {
                read::<u32>(&self.bytes, instruction + 1 + index * size_of::<u32>()).0
            };
            let mut start = transfer;
            let mut opcode = transfers::TAKE_TO_STACK;
            if Opcode::decode(self.bytes[load]) == Opcode::GetPropertyByName
                && operand(load, 0) == u32::from(function)
                && operand(load, 1) == u32::from(receiver)
            {
                (start, opcode) = (load, call_operands::PUSH_METHOD);
                if object < load
                    && let Some(marker) =
                        call_operands::method_marker(Opcode::decode(self.bytes[object]))
                    && operand(object, 0) == u32::from(receiver)
                {
                    self.transfers.push((load, opcode));
                    (start, opcode) = (object, marker);
                }
                self.transfers.push((start, opcode));
            }
            self.continue_operands(start);
            // The two transfers form a run even without a marked read.
            if opcode == transfers::TAKE_TO_STACK {
                self.transfers
                    .push((transfer, call_operands::START_WITH_TRANSFER));
                start = transfer + REGISTER_INSTRUCTION_WIDTH as usize;
            }
            self.latest_operand = Some((opcode, start, self.bytes.len()));
        }
    }

    /// Transfer a temporary to the return accumulator at its final use.
    pub(crate) fn emit_take_register_to_accumulator(&mut self, src: RegisterOperand) {
        #[cfg(not(feature = "trace"))]
        self.transfers
            .push((self.bytes.len(), transfers::TAKE_TO_ACCUMULATOR));
        self.emit_set_accumulator(src);
    }

    /// Emit a call whose result the compiler can plan.
    pub(crate) fn emit_planned_call(&mut self, construct: bool, argument_count: IndexOperand) {
        #[cfg(not(feature = "trace"))]
        {
            self.latest_call = Some(self.bytes.len());
            self.continue_operands(self.bytes.len());
        }
        if construct {
            self.emit_new(argument_count);
        } else {
            self.emit_call(argument_count);
        }
    }

    /// Plan the latest call with the instructions that collect its result.
    /// The caller emits those instructions next.
    #[cfg(not(feature = "trace"))]
    fn plan_call_result(&mut self, collector: ResultCollector) {
        if let Some(pc) = self.latest_call.take()
            && pc + REGISTER_INSTRUCTION_WIDTH as usize == self.bytes.len()
        {
            let construct = Opcode::decode(self.bytes[pc]) == Opcode::New;
            self.transfers
                .push((pc, planned_calls::marker(construct, collector)));
        }
    }

    /// Store the result of the latest planned call in a register.
    pub(crate) fn emit_call_result(&mut self, dst: RegisterOperand) {
        #[cfg(not(feature = "trace"))]
        self.plan_call_result(ResultCollector::PopIntoRegister);
        self.emit_pop_into_register(dst);
    }

    /// Discard the result of the latest planned call.
    pub(crate) fn emit_discard_call_result(&mut self) {
        #[cfg(not(feature = "trace"))]
        self.plan_call_result(ResultCollector::Pop);
        self.emit_pop();
    }

    /// Return an operand-stack value through the accumulator.
    pub(crate) fn emit_pop_to_accumulator(&mut self, temporary: RegisterOperand) {
        #[cfg(not(feature = "trace"))]
        {
            self.plan_call_result(ResultCollector::PopToAccumulator);
            self.transfers
                .push((self.bytes.len(), transfers::POP_TO_ACCUMULATOR));
        }
        self.emit_pop_into_register(temporary);
        self.emit_set_accumulator(temporary);
    }

    /// Check constructor completion and return at a single interpreter entry.
    pub(crate) fn emit_checked_return(&mut self) {
        #[cfg(not(feature = "trace"))]
        {
            // A return of a register starts at the instruction that copies it.
            let start = self.latest_instruction;
            if start + REGISTER_INSTRUCTION_WIDTH as usize == self.bytes.len()
                && Opcode::decode(self.bytes[start]) == Opcode::SetAccumulator
            {
                match self.transfers.last_mut() {
                    Some((pc, marker)) if *pc == start => {
                        if *marker == transfers::TAKE_TO_ACCUMULATOR {
                            *marker = transfers::RETURN_TAKE;
                        }
                    }
                    _ => self.transfers.push((start, transfers::RETURN_COPY)),
                }
            }
            self.transfers
                .push((self.bytes.len(), transfers::CHECKED_RETURN));
        }
        self.emit_check_return();
        self.emit_return();
    }

    /// Get the location of the next opcode in the bytecode.
    pub(crate) fn next_opcode_location(&self) -> Address {
        Address::new(self.bytes.len() as u32)
    }

    /// Patch the jump instruction at the given label with the given address.
    pub(crate) fn patch_jump(&mut self, label: Address, patch: Address) {
        let pos = u32::from(label) as usize;
        let bytes = u32::from(patch).to_le_bytes();
        self.bytes[pos + 1] = bytes[0];
        self.bytes[pos + 2] = bytes[1];
        self.bytes[pos + 3] = bytes[2];
        self.bytes[pos + 4] = bytes[3];
    }

    /// Patch the jump instruction at the given label with jump table addresses.
    pub(crate) fn patch_jump_table(&mut self, label: Address, patch: &[Address]) {
        let length_offset = u32::from(label) as usize + 1;

        let (length, first_offset) = read::<u32>(&self.bytes, length_offset);
        assert_eq!(length as usize, patch.len());

        // Write patched address values.
        for (i, value) in patch.iter().enumerate() {
            let offset = first_offset + i * size_of::<u32>();
            self.bytes[offset..offset + size_of::<u32>()]
                .copy_from_slice(&u32::from(*value).to_le_bytes());
        }
    }
}

/// Thread-safe shared bytecode buffers exported for [`crate::CompiledScript`].
pub(crate) struct BytecodeSnapshot {
    pub(crate) register_bound: u32,
    pub(crate) canonical: std::sync::Arc<[u8]>,
    pub(crate) transfer_image: Option<std::sync::Arc<[u8]>>,
}

#[derive(Clone, Debug)]
/// The bytecode representation of a codeblock.
pub(crate) struct Bytecode {
    /// One more than the highest register that any instruction names.
    register_bound: u32,
    #[cfg(not(feature = "trace"))]
    canonical: std::sync::Arc<[u8]>,
    #[cfg(feature = "trace")]
    canonical: Box<[u8]>,
    #[cfg(not(feature = "trace"))]
    interpreter_bytes: Cell<NonNull<[u8]>>,
    #[cfg(not(feature = "trace"))]
    transfer_image: Option<std::sync::Arc<[u8]>>,
    #[cfg(not(feature = "trace"))]
    register_blocks: OnceCell<Option<Box<register_blocks::RegisterBlocks>>>,
    #[cfg(not(feature = "trace"))]
    short_method: OnceCell<Option<Box<short_methods::Plan>>>,
}

impl Default for Bytecode {
    fn default() -> Self {
        BytecodeEmitter::new().into_bytecode()
    }
}

#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegisterTransfer {
    Stack,
    Accumulator,
    PopAccumulator,
}

impl Bytecode {
    /// One more than the highest register that any instruction names. The code block that owns
    /// this bytecode has at least that many registers.
    pub(crate) const fn register_bound(&self) -> u32 {
        self.register_bound
    }

    /// Read the instruction stream used by decoding, tracing, and native lowering.
    pub(crate) fn canonical_bytes(&self) -> &[u8] {
        &self.canonical
    }

    /// Read a compiler-marked final use independently of interpreter quickening.
    #[cfg(feature = "jit")]
    pub(crate) fn register_transfer_at(&self, pc: u32) -> Option<RegisterTransfer> {
        #[cfg(not(feature = "trace"))]
        {
            let opcode = self.transfer_image.as_deref()?.get(pc as usize).copied()?;
            match Opcode::decode(opcode) {
                transfers::TAKE_TO_STACK | call_operands::START_WITH_TRANSFER => {
                    Some(RegisterTransfer::Stack)
                }
                transfers::TAKE_TO_ACCUMULATOR | transfers::RETURN_TAKE => {
                    Some(RegisterTransfer::Accumulator)
                }
                transfers::POP_TO_ACCUMULATOR => Some(RegisterTransfer::PopAccumulator),
                _ => None,
            }
        }
        #[cfg(feature = "trace")]
        {
            let _ = (pc, self);
            None
        }
    }

    /// Exports thread-safe shared bytecode buffers for [`crate::CompiledScript`].
    pub(crate) fn snapshot_parts(&self) -> BytecodeSnapshot {
        #[cfg(not(feature = "trace"))]
        {
            BytecodeSnapshot {
                register_bound: self.register_bound,
                canonical: std::sync::Arc::clone(&self.canonical),
                transfer_image: self.transfer_image.clone(),
            }
        }
        #[cfg(feature = "trace")]
        {
            BytecodeSnapshot {
                register_bound: self.register_bound,
                canonical: std::sync::Arc::from(self.canonical.as_ref()),
                transfer_image: None,
            }
        }
    }

    /// Reconstructs a [`Bytecode`] from thread-safe shared buffers.
    pub(crate) fn from_snapshot_parts(snapshot: BytecodeSnapshot) -> Self {
        let BytecodeSnapshot {
            register_bound,
            canonical,
            transfer_image,
        } = snapshot;
        #[cfg(not(feature = "trace"))]
        {
            let interpreter_bytes = Cell::new(NonNull::from(
                transfer_image.as_deref().unwrap_or(&canonical),
            ));
            Self {
                register_bound,
                canonical,
                interpreter_bytes,
                transfer_image,
                register_blocks: OnceCell::new(),
                short_method: OnceCell::new(),
            }
        }
        #[cfg(feature = "trace")]
        {
            drop(transfer_image);
            Self {
                register_bound,
                canonical: canonical.as_ref().into(),
            }
        }
    }

    /// Replace an opcode of the same width while the compiler owns this bytecode.
    pub(crate) fn patch_opcode(&mut self, pc: usize, opcode: Opcode) {
        #[cfg(not(feature = "trace"))]
        {
            assert!(self.register_blocks.get().is_none());
            let bytes = std::sync::Arc::get_mut(&mut self.canonical)
                .expect("the compiler owns this bytecode");
            bytes[pc] = opcode.encode();
            let active = if let Some(image) = self.transfer_image.as_mut() {
                let image = std::sync::Arc::get_mut(image)
                    .expect("the compiler owns the interpreter image");
                image[pc] = opcode.encode();
                image
            } else {
                bytes
            };
            self.interpreter_bytes.set(NonNull::from(&*active));
        }
        #[cfg(feature = "trace")]
        {
            self.canonical[pc] = opcode.encode();
        }
    }
}

#[cfg(not(feature = "trace"))]
impl Bytecode {
    fn install_apply_forwarding(&mut self, plan: apply_forward::ApplyForward) {
        self.short_method
            .set(Some(Box::new(short_methods::Plan::Apply(plan))))
            .expect("compiled forwarding plan");
        let image = self
            .transfer_image
            .get_or_insert_with(|| std::sync::Arc::from(self.canonical.as_ref()));
        if image.first().copied() != Some(apply_forward::ENTRY.encode()) {
            if std::sync::Arc::strong_count(image) > 1 {
                *image = std::sync::Arc::from(image.as_ref());
            }
            let bytes =
                std::sync::Arc::get_mut(image).expect("the compiler owns the interpreter image");
            bytes[0] = apply_forward::ENTRY.encode();
        }
        self.interpreter_bytes.set(NonNull::from(&**image));
    }

    fn apply_forwarding(&self) -> Option<&apply_forward::ApplyForward> {
        match self.short_method.get().and_then(Option::as_deref)? {
            short_methods::Plan::Apply(plan) => Some(plan),
            _ => None,
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn apply_forward_call_pc(&self) -> Option<u32> {
        self.apply_forwarding().map(|plan| plan.call_pc)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn receiver_apply_forward(&self) -> Option<ReceiverApplyForward> {
        self.apply_forwarding()
            .and_then(apply_forward::ApplyForward::receiver_method)
    }

    pub(crate) fn warm_register_blocks(&self, argument_prologue_end: u32) {
        if let Some(blocks) = self
            .register_blocks
            .get_or_init(|| register_blocks::RegisterBlocks::prepare(self, argument_prologue_end))
        {
            self.interpreter_bytes
                .set(NonNull::from(blocks.bytes.as_ref()));
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn register_run_at(
        &self,
        pc: u32,
        argument_prologue_end: u32,
    ) -> Option<&RegisterRun> {
        self.register_blocks
            .get_or_init(|| register_blocks::RegisterBlocks::prepare(self, argument_prologue_end))
            .as_ref()?
            .run_at(pc)
    }

    #[inline]
    pub(crate) fn interpreter_bytes(&self) -> &[u8] {
        // SAFETY: the canonical allocation is stable after compilation and an
        // installed execution image is retained for the lifetime of the bytecode.
        // Cloning a Bytecode retains each source allocation through Rc.
        unsafe { self.interpreter_bytes.get().as_ref() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
/// An address is a bytecode offset, displayed as hexadecimal.
pub(crate) struct Address(u32);

impl Address {
    /// Create a new [`Address`] from a u32 value.
    pub(crate) const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the inner `u32` value.
    pub(crate) const fn as_u32(self) -> u32 {
        self.0
    }
}

impl From<Address> for u32 {
    fn from(addr: Address) -> Self {
        addr.0
    }
}

impl From<u32> for Address {
    fn from(value: u32) -> Self {
        Self::new(value)
    }
}

impl std::ops::Add<u32> for Address {
    type Output = Self;

    fn add(self, rhs: u32) -> Self {
        Self::new(self.0 + rhs)
    }
}

impl std::fmt::Display for Address {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:06x}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// A register operand is a register index used in bytecode instructions.
pub(crate) struct RegisterOperand(u32);

impl RegisterOperand {
    /// Create a new [`RegisterOperand`] from a u32 value.
    pub(crate) fn new(value: u32) -> Self {
        Self(value)
    }
}

impl From<RegisterOperand> for u32 {
    #[inline]
    fn from(value: RegisterOperand) -> Self {
        value.0
    }
}

impl From<RegisterOperand> for usize {
    #[inline]
    fn from(value: RegisterOperand) -> Self {
        value.0 as usize
    }
}

impl From<u8> for RegisterOperand {
    fn from(value: u8) -> Self {
        Self::new(value.into())
    }
}

impl From<u16> for RegisterOperand {
    fn from(value: u16) -> Self {
        Self::new(value.into())
    }
}

impl From<u32> for RegisterOperand {
    fn from(value: u32) -> Self {
        Self::new(value)
    }
}

impl std::fmt::Display for RegisterOperand {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "r{:02}", self.0)
    }
}

#[derive(Debug, Clone, Copy)]
/// An index into a bytecode table such as the constant pool.
pub(crate) struct IndexOperand(u32);

impl IndexOperand {
    /// Create a new [`IndexOperand`] from a u32 value.
    pub(crate) fn new(value: u32) -> Self {
        Self(value)
    }
}

impl From<IndexOperand> for u32 {
    #[inline]
    fn from(value: IndexOperand) -> Self {
        value.0
    }
}

impl From<IndexOperand> for usize {
    #[inline]
    fn from(value: IndexOperand) -> Self {
        value.0 as usize
    }
}

impl From<bool> for IndexOperand {
    fn from(value: bool) -> Self {
        Self::new(value.into())
    }
}

impl From<u8> for IndexOperand {
    fn from(value: u8) -> Self {
        Self::new(value.into())
    }
}

impl From<u16> for IndexOperand {
    fn from(value: u16) -> Self {
        Self::new(value.into())
    }
}

impl From<u32> for IndexOperand {
    fn from(value: u32) -> Self {
        Self::new(value)
    }
}

impl std::fmt::Display for IndexOperand {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The width of an instruction with one register or index operand.
const REGISTER_INSTRUCTION_WIDTH: u32 = 1 + size_of::<u32>() as u32;

impl ResultPlace {
    /// The width of the instructions that collect a result for this place.
    pub(crate) const fn collector_width(self) -> u32 {
        match self {
            Self::STACK => 0,
            Self::DISCARD => 1,
            Self::ACCUMULATOR => 2 * REGISTER_INSTRUCTION_WIDTH,
            _ => REGISTER_INSTRUCTION_WIDTH,
        }
    }
}

impl Opcode {
    #[inline]
    pub(crate) const fn encode(self) -> u8 {
        self as u8
    }

    /// Whether executing this opcode from the interpreter scheduler should
    /// expose the checked-out JIT backend as the ambient native runtime (for
    /// calls such as `eval`, built-in higher-order array callbacks, or `new`).
    ///
    /// Non-call opcodes — in particular property reads/writes that may invoke
    /// JS getters or setters — keep `NATIVE_RUNTIME` clear so property
    /// accessors stay on the interpreter path without re-entering JIT.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) const fn exposes_native_runtime(self) -> bool {
        #[cfg(not(feature = "trace"))]
        if planned_calls::calls(self) || matches!(self, apply_forward::ENTRY) {
            return true;
        }
        #[cfg(not(feature = "trace"))]
        {
            let mut i = 0;
            while i < call_operands::OPCODES.len() {
                if self as u8 == call_operands::OPCODES[i] as u8 {
                    return true;
                }
                i += 1;
            }
        }
        matches!(
            self,
            Self::Call
                | Self::CallSpread
                | Self::CallEval
                | Self::CallEvalSpread
                | Self::CallTail
                | Self::CallTailSpread
                | Self::CallTailEval
                | Self::CallTailEvalSpread
                | Self::New
                | Self::NewSpread
                | Self::SuperCall
                | Self::SuperCallSpread
                | Self::SuperCallDerived
        )
    }

    /// Dispatch an interpreter opcode. Only a stopped opcode writes a completion record.
    ///
    /// # Safety
    /// `pc` must identify this opcode in the current frame. `operands` must be
    /// the bytecode suffix after that opcode and remain valid through decoding.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) unsafe fn dispatch_interpreter(
        self,
        context: &mut Context,
        pc: u32,
        operands: NonNull<[u8]>,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        // SAFETY: The caller supplies the live operand bytes.
        unsafe { INTERPRETER_HANDLERS[self as usize](context, pc, operands, completion) }
    }

    #[cfg(not(feature = "trace"))]
    fn dispatch_canonical(
        context: &mut Context,
        pc: u32,
        completion: &mut Option<CompletionRecord>,
    ) -> bool {
        let bytes = &context.vm.frame().code_block.bytecode.canonical_bytes()[pc as usize..];
        let opcode = Self::decode(bytes[0]);
        let operands = NonNull::from(&bytes[1..]);
        // SAFETY: The current frame owns these canonical instruction bytes.
        unsafe { opcode.dispatch_interpreter(context, pc, operands, completion) }
    }
}

fn encode_instruction<A: Argument>(opcode: Opcode, args: A, bytes: &mut Vec<u8>) {
    bytes.push(opcode.encode());
    args.encode(bytes);
}

#[cfg(feature = "jit")]
type JitBaselineOp = unsafe extern "C" fn(*mut Context, u32, *mut *mut crate::JsValue) -> u64;

macro_rules! generate_opcodes {
    (
        $(
            $(#[$comment:ident $($args:tt)*])*
            $Variant:ident $({
                $(
                    $(#[$fieldinner:ident $($fieldargs:tt)*])*
                    $FieldName:ident : $FieldType:ty
                ),*
                $(,)?
            })? $(=> $mapping:ident)?
        ),*
        $(,)?
    ) => {
        /// The opcodes of the vm.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        pub(crate) enum Opcode {
            $(
                $(#[$comment $($args)*])*
                $Variant
            ),*
        }

        impl Opcode {
            // Every byte names a variant, including the interpreter's reserved
            // opcodes. Keep the exhaustive conversion in the dispatch loop.
            #[inline]
            #[allow(non_upper_case_globals)]
            pub(crate) const fn decode(value: u8) -> Self {
                $(
                    const $Variant: u8 = Opcode::$Variant.encode();
                )*
                match value {
                    $($Variant => Self::$Variant),*
                }
            }

            pub(crate) fn as_str(&self) -> &'static str {
                match self {
                    $(Self::$Variant => $Variant::NAME),*
                }
            }
        }

        impl BytecodeEmitter {
            $(
                pastey::paste! {
                    #[allow(unused)]
                    pub(crate) fn [<emit_ $Variant:snake>](&mut self $( $(, $FieldName: $FieldType)* )? ) {
                        #[cfg(not(feature = "trace"))]
                        {
                            self.previous_instruction = self.latest_instruction;
                            self.latest_instruction = self.bytes.len();
                        }
                        let args = ($($($FieldName),*)?);
                        self.register_bound = self.register_bound.max(args.register_bound());
                        encode_instruction(Opcode::$Variant, args, &mut self.bytes);
                    }
                }
            )*
        }

        #[cfg(any(feature = "jit", feature = "trace"))]
        type OpcodeHandler = fn(&mut Context, usize) -> ControlFlow<CompletionRecord>;

        #[cfg(any(feature = "jit", feature = "trace"))]
        pub(crate) const OPCODE_HANDLERS: [OpcodeHandler; 256] = {
            [
                $(
                    pastey::paste! { [<handle_ $Variant:snake>] },
                )*
            ]
        };

        #[cfg(not(feature = "trace"))]
        type InterpreterHandler =
            unsafe fn(&mut Context, u32, NonNull<[u8]>, &mut Option<CompletionRecord>) -> bool;

        #[cfg(not(feature = "trace"))]
        const INTERPRETER_HANDLERS: [InterpreterHandler; 256] = {
            let mut handlers: [InterpreterHandler; 256] = [
                $(pastey::paste! { [<interpret_ $Variant:snake>] },)*
            ];
            // The arithmetic opportunity counters live in the ordinary handlers.
            if !cfg!(feature = "arith-instrument") {
                lean::install(&mut handlers);
            }
            handlers[register_blocks::MARKER as usize] = register_blocks::enter;
            handlers[Opcode::Call as usize] = call::interpret_method_call;
            handlers[transfers::TAKE_TO_STACK as usize] = transfers::take_register::<true>;
            let mut index = 0;
            while index < call_operands::OPCODES.len() {
                handlers[call_operands::OPCODES[index] as usize] = call_operands::evaluate;
                index += 1;
            }
            handlers[transfers::TAKE_TO_ACCUMULATOR as usize] = transfers::take_register::<false>;
            handlers[transfers::POP_TO_ACCUMULATOR as usize] = transfers::pop_to_accumulator;
            let mut index = 0;
            while index < planned_calls::HANDLERS.len() {
                let (opcode, handler) = planned_calls::HANDLERS[index];
                handlers[opcode as usize] = handler;
                index += 1;
            }
            handlers[apply_forward::ENTRY as usize] = apply_forward::enter;
            handlers[transfers::CHECKED_RETURN as usize] = transfers::checked_return;
            handlers[transfers::RETURN_COPY as usize] = transfers::return_register::<false>;
            handlers[transfers::RETURN_TAKE as usize] = transfers::return_register::<true>;
            handlers
        };

        $(
            #[cfg(not(feature = "trace"))]
            pastey::paste! {
                #[allow(unused_parens)]
                unsafe fn [<interpret_ $Variant:snake>](
                    context: &mut Context,
                    pc: u32,
                    operands: NonNull<[u8]>,
                    completion: &mut Option<CompletionRecord>,
                ) -> bool {
                    // SAFETY: The dispatcher guarantees that these bytes stay live
                    // through decoding. The operation only receives owned operands.
                    let (args, width) = <($($($FieldType),*)?)>::decode(unsafe { operands.as_ref() }, 0);
                    context.vm.frame_mut().pc = (pc as usize + 1 + width) as u32;
                    let result = $Variant::operation(args, context);
                    if let ControlFlow::Break(record) = IntoCompletionRecord::into_completion_record(result, context) {
                        *completion = Some(record);
                        return true;
                    }
                    if Opcode::$Variant == Opcode::IncrementLoopIteration {
                        register_blocks::observe_loop_iteration(context);
                    }
                    false
                }
            }
        )*

        type OpcodeHandlerBudget = fn(&mut Context, usize, &mut u32) -> ControlFlow<CompletionRecord>;

        pub(crate) const OPCODE_HANDLERS_BUDGET: [OpcodeHandlerBudget; 256] = {
            [
                $(
                    pastey::paste! { [<handle_ $Variant:snake _budget>] },
                )*
            ]
        };

        $(
            #[cfg(any(feature = "jit", feature = "trace"))]
            pastey::paste! {
                #[inline(always)]
                #[allow(unused_parens)]
                fn [<handle_ $Variant:snake>](context: &mut Context, pc: usize) -> ControlFlow<CompletionRecord> {
                    let bytes = context.vm.frame().code_block.bytecode.canonical_bytes();
                    let (args, next_pc) = <($($($FieldType),*)?)>::decode(bytes, pc + 1);
                    context.vm.frame_mut().pc = next_pc as u32;
                    let result = $Variant::operation(args, context);
                    IntoCompletionRecord::into_completion_record(result, context)
                }
            }
        )*

        $(
            pastey::paste! {
                #[inline(always)]
                #[allow(unused_parens)]
                fn [<handle_ $Variant:snake _budget>](context: &mut Context, pc: usize, budget: &mut u32) -> ControlFlow<CompletionRecord> {
                    *budget = budget.saturating_sub(u32::from($Variant::COST));
                    let bytes = context.vm.frame().code_block.bytecode.canonical_bytes();
                    let (args, next_pc) = <($($($FieldType),*)?)>::decode(bytes, pc + 1);
                    context.vm.frame_mut().pc = next_pc as u32;
                    let result = $Variant::operation(args, context);
                    IntoCompletionRecord::into_completion_record(result, context)
                }
            }
        )*

        // `extern "C"` shims wrapping each opcode handler, so the Cranelift JIT
        // can call a specific handler directly (the `ControlFlow<CompletionRecord>`
        // return value can't cross the C ABI).
        //
        // Encoding of the returned `u64` (see `jit::JIT_BREAK_BIT`):
        // - high bit set  => the op broke; the `CompletionRecord` is stashed in
        //   `vm.jit_pending` for the JIT trampoline to retrieve.
        // - high bit clear => continue; the low bits are the new `frame.pc`. The
        //   compiler compares this to the statically-known linear-next pc: equal =>
        //   fall through; different (a jump was taken, or a Call/New pushed a frame,
        //   making the current frame's pc 0) => safely deopt to the interpreter.
        $(
            // The cfg must sit *inside* the repetition: an attribute placed
            // before `$(...)*` only attaches to the first expansion, leaving the
            // remaining shims (which reference the jit-gated `jit_pending` /
            // `crate::jit`) compiled in non-jit builds.
            #[cfg(feature = "jit")]
            pastey::paste! {
                /// # Safety
                /// `context` must be a valid pointer to an exclusively-borrowed `Context`.
                #[allow(dead_code, reason = "consumed by the JIT compiler (JIT-1, in progress)")]
                pub(crate) unsafe extern "C" fn [<jit_shim_ $Variant:snake>](
                    context: *mut Context,
                    pc: u32,
                ) -> u64 {
                    // SAFETY: upheld by the JIT trampoline calling this shim.
                    let context = unsafe { &mut *context };
                    if let Err(error) = context.consume_instruction_budget() {
                        let mut error = crate::JsError::from(error);
                        context.capture_error_backtrace(&mut error);
                        context.vm.jit_pending = Some(CompletionRecord::Throw(error));
                        return crate::jit::JIT_BREAK_BIT;
                    }
                    match [<handle_ $Variant:snake>](context, pc as usize) {
                        ControlFlow::Continue(()) => u64::from(context.vm.frame().pc),
                        ControlFlow::Break(record) => {
                            context.vm.jit_pending = Some(record);
                            crate::jit::JIT_BREAK_BIT
                        }
                    }
                }
            }
        )*

        /// Table of `extern "C"` opcode shims, indexed by opcode, for the JIT.
        #[cfg(feature = "jit")]
        #[allow(dead_code, reason = "consumed by the JIT compiler (JIT-1, in progress)")]
        pub(crate) const JIT_OP_SHIMS: [unsafe extern "C" fn(*mut Context, u32) -> u64; 256] = {
            [
                $(
                    pastey::paste! { [<jit_shim_ $Variant:snake>] },
                )*
            ]
        };

        $(
            #[cfg(feature = "jit")]
            pastey::paste! {
                unsafe extern "C" fn [<jit_baseline_ $Variant:snake>]<const CHECK_BUDGET: bool>(
                    context: *mut Context,
                    pc: u32,
                    register_slot: *mut *mut crate::JsValue,
                ) -> u64 {
                    // SAFETY: the native entry exclusively borrows the context.
                    let context = unsafe { &mut *context };
                    let status = context.jit_execute_operation::<CHECK_BUDGET>(
                        pc,
                        Opcode::$Variant,
                        [<handle_ $Variant:snake>],
                    );
                    if let Ok(next_pc) = u32::try_from(status) {
                        if context.active_jit_backend_id == 0 || boa_gc::jit::has_active_borrows() {
                            return crate::jit::JitExit::encode_with_reason(
                                crate::jit::JitExitKind::Deopt,
                                crate::jit::JitExitReason::EntryGuard,
                                next_pc,
                            );
                        }
                        if !CHECK_BUDGET {
                            // An embedder callback can start an instruction budget
                            // while an unmetered native frame is running.
                            if context.requires_exact_instruction_budget() {
                                return crate::jit::JitExit::encode_with_reason(
                                    crate::jit::JitExitKind::Deopt,
                                    crate::jit::JitExitReason::EntryGuard,
                                    next_pc,
                                );
                            }
                            if context.preemption_countdown <= 0
                                && let Err(error) = context.check_jit_preemption()
                            {
                                return context.jit_handle_preemption(error, next_pc);
                            }
                            // SAFETY: an unmetered activation supplies a live,
                            // aligned register slot and is its sole reader.
                            unsafe { register_slot.write(context.vm.jit_registers()) };
                        }
                    }
                    status
                }
            }
        )*

        #[cfg(feature = "jit")]
        pub(crate) const JIT_BASELINE_OPS: [JitBaselineOp; 256] = [
            $(pastey::paste! { [<jit_baseline_ $Variant:snake>]::<true> },)*
        ];

        #[cfg(feature = "jit")]
        pub(crate) const JIT_BASELINE_UNMETERED_OPS: [JitBaselineOp; 256] = [
            $(pastey::paste! { [<jit_baseline_ $Variant:snake>]::<false> },)*
        ];

        $(
            $(
                struct $Variant {}
                impl $Variant {
                    #[allow(unused_parens)]
                    #[allow(unused_variables)]
                    #[inline(always)]
                    fn operation(args: (), context: &mut Context) {
                        $mapping::operation(args, context)
                    }
                }

                impl Operation for $Variant {
                    const NAME: &'static str = "Reserved";
                    const INSTRUCTION: &'static str = "INST - Reserved";
                    const COST: u8 = 0;
                }
            )?
        )*

        #[derive(Clone)]
        pub(crate) enum Instruction {
            $(
                $Variant $({
                    $(
                        $(#[$fieldinner $($fieldargs)*])*
                        $FieldName : $FieldType
                    ),*
                })?
            ),*
        }

        impl Bytecode {
            #[allow(unused_parens)]
            pub(crate) fn next_instruction(&self, pc: usize) -> (Instruction, usize) {
                let bytes = self.canonical_bytes();
                let opcode = Opcode::decode(bytes[pc]);

                match opcode {
                    $(
                        Opcode::$Variant => {
                            let (($($($FieldName),*)?), read_size) = <($($($FieldType),*)?)>::decode(bytes, pc + 1);
                            (Instruction::$Variant $({
                                $(
                                    $FieldName: $FieldName
                                ),*
                            })?, read_size)
                        }
                    ),*
                }
            }
        }
    }
}

/// Iterator over the instructions in the compact bytecode.
// #[derive(Debug, Clone)]
pub(crate) struct InstructionIterator<'bytecode> {
    bytes: &'bytecode Bytecode,
    pc: usize,
}

// TODO: see if this can be exposed on all features.
// #[allow(unused)]
impl<'bytecode> InstructionIterator<'bytecode> {
    /// Create a new [`InstructionIterator`] from bytecode array.
    #[inline]
    #[must_use]
    pub(crate) const fn new(bytes: &'bytecode Bytecode) -> Self {
        Self { bytes, pc: 0 }
    }

    /// Get the current program counter.
    #[inline]
    #[must_use]
    pub(crate) const fn pc(&self) -> usize {
        self.pc
    }
}

impl Iterator for InstructionIterator<'_> {
    type Item = (usize, Opcode, Instruction);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let start_pc = self.pc;
        let bytes = self.bytes.canonical_bytes();
        if self.pc >= bytes.len() {
            return None;
        }

        let opcode = Opcode::decode(bytes[self.pc]);
        // Get instruction and determine how much to advance pc
        let (instruction, read_size) = self.bytes.next_instruction(self.pc);
        self.pc = read_size;
        Some((start_pc, opcode, instruction))
    }
}

generate_opcodes! {
    /// Pop the top value from the stack.
    ///
    /// - Stack: value **=>**
    Pop,

    /// Store integer `0` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreZero { dst: RegisterOperand },

    /// Store integer `1` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreOne { dst: RegisterOperand },

    /// Store `i8` value in dst.
    ///
    /// - Operands:
    ///   - value: `i8`
    /// - Registers:
    ///   - Output: dst
    StoreInt8 { dst: RegisterOperand, value: i8 },

    /// Store `i16` value in dst.
    ///
    /// - Operands:
    ///   - value: `i16`
    /// - Registers:
    ///   - Output: dst
    StoreInt16 { dst: RegisterOperand, value: i16 },

    /// Store `i32` value in dst.
    ///
    /// - Operands:
    ///   - value: `i32`
    /// - Registers:
    ///   - Output: dst
    StoreInt32 { dst: RegisterOperand, value: i32 },

    /// Store `f32` value in dst.
    ///
    /// - Operands:
    ///   - value: `f32`
    /// - Registers:
    ///   - Output: dst
    StoreFloat { dst: RegisterOperand, value: f32 },

    /// Store `f64` value in dst.
    ///
    /// - Operands:
    ///   - value: `f64`
    /// - Registers:
    ///   - Output: dst
    StoreDouble { dst: RegisterOperand, value: f64 },

    /// Store `NaN` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreNan { dst: RegisterOperand },

    /// Store `Infinity` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StorePositiveInfinity { dst: RegisterOperand },

    /// Store `-Infinity` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreNegativeInfinity { dst: RegisterOperand },

    /// Store `null` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreNull { dst: RegisterOperand },

    /// Store `true` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreTrue { dst: RegisterOperand },

    /// Store `false` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreFalse { dst: RegisterOperand },

    /// Store `undefined` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreUndefined { dst: RegisterOperand },

    /// Store literal value in dst.
    ///
    /// Like strings and bigints. The index operand is used to index into the `literals`
    /// array to get the value.
    ///
    /// - Operands:
    ///   - index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    StoreLiteral { dst: RegisterOperand, index: IndexOperand },

    /// Store regexp value in dst.
    ///
    /// - Operands:
    ///   - pattern_index: `IndexOperand`
    ///   - flags: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    StoreRegexp { dst: RegisterOperand, pattern_index: IndexOperand, flags_index: IndexOperand },

    /// Store empty object `{}` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreEmptyObject { dst: RegisterOperand },

    /// Get the prototype of a superclass and store it in dst.
    ///
    /// Additionally this sets the `[[prototype]]` of the class and the `DERIVED` flag.
    ///
    /// - Registers:
    ///   - Input: class, superclass
    ///   - Output: dst
    StoreClassPrototype {
        dst: RegisterOperand,
        class: RegisterOperand,
        superclass: RegisterOperand
    },

    /// Set the prototype of a class object.
    ///
    /// - Registers:
    ///   - Input: class, prototype
    ///   - Output: dst
    SetClassPrototype {
        dst: RegisterOperand,
        prototype: RegisterOperand,
        class: RegisterOperand
    },

    /// Set home object internal slot of an object literal method.
    ///
    /// - Registers:
    ///   - Input: function, home
    SetHomeObject {
        function: RegisterOperand,
        home: RegisterOperand
    },

    /// Get home object internal slot of an object literal method.
    ///
    /// - Registers (inout):
    ///   - function:
    ///     - in: `JsObject<OrdinaryFunction>`.
    ///     - out: `JsObject` or `null` if the home object is not set.
    GetHomeObject {
        function: RegisterOperand,
    },

    /// Set the prototype of an object if the value is an object or null.
    ///
    /// - Registers (in):
    ///   - object: `JsObject`.
    ///   - prototype: `JsObject` or `null`
    SetPrototype {
        object: RegisterOperand,
        prototype: RegisterOperand
    },

    /// Get the prototype of an object.
    ///
    /// - Registers (inout):
    ///   - object:
    ///     - in: `JsObject`.
    ///     - out: `JsObject` or `null`.
    GetPrototype {
        object: RegisterOperand,
    },

    /// Store an empty array in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    StoreNewArray { dst: RegisterOperand },

    /// Push a value to an array.
    ///
    /// - Registers:
    ///   - Input: array, value
    PushValueToArray { value: RegisterOperand, array: RegisterOperand },

    /// Push an empty element/hole to an array.
    ///
    /// - Registers:
    ///   - Input: array
    PushElisionToArray { array: RegisterOperand },

    /// Push all iterator values to an array.
    ///
    /// - Registers:
    ///   - Input: array
    PushIteratorToArray { array: RegisterOperand },

    /// Binary `+` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Add { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `-` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Sub { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `/` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Div { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `*` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Mul { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `%` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Mod { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `**` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Pow { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `>>` operator.
    ///
    /// - Registers
    ///   - Input: lhs, rhs
    ///   - Output: dst
    ShiftRight { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `<<` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    ShiftLeft { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `>>>` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    UnsignedShiftRight { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary bitwise `|` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    BitOr { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary bitwise `&` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    BitAnd { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary bitwise `^` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    BitXor { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Unary bitwise `~` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    BitNot { value: RegisterOperand },

    /// Binary `in` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    In { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `in` operator for private names.
    ///
    /// - Operands: index: `u32`
    /// - Registers:
    ///   - Input: rhs
    ///   - Output: dst
    InPrivate { dst: RegisterOperand, index: IndexOperand, rhs: RegisterOperand },

    /// Binary `==` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    Eq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `===` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    StrictEq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `!=` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    NotEq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `!==` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    StrictNotEq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `>` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    GreaterThan { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `>=` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    GreaterThanOrEq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `<` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    LessThan { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `<=` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    LessThanOrEq { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary `instanceof` operator.
    ///
    /// - Registers:
    ///   - Input: lhs, rhs
    ///   - Output: dst
    InstanceOf { dst: RegisterOperand, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Binary logical `&&` operator.
    ///
    /// This is a short-circuit operator, if the `lhs` value is `false`, then it jumps to `exit` address.
    ///
    /// - Operands:
    ///   - address: `u32`
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    LogicalAnd { address: Address, value: RegisterOperand },

    /// Binary logical `||` operator.
    ///
    /// This is a short-circuit operator, if the `lhs` value is `true`, then it jumps to `exit` address.
    ///
    /// - Operands:
    ///   - address: `Address`
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    LogicalOr { address: Address, value: RegisterOperand },

    /// Binary `??` operator.
    ///
    /// This is a short-circuit operator, if the `lhs` value is **not** `null` or `undefined`,
    /// then it jumps to `exit` address.
    ///
    /// - Operands:
    ///   - address: `Address`
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    Coalesce { address: Address, value: RegisterOperand },

    /// Unary `typeof` operator.
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    TypeOf { value: RegisterOperand },

    /// Unary logical `!` operator.
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    LogicalNot { value: RegisterOperand },

    /// Unary `+` operator.
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    Pos { value: RegisterOperand },

    /// Unary `-` operator.
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    Neg { value: RegisterOperand },

    /// Unary `++` operator.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: dst
    Inc { dst: RegisterOperand, src: RegisterOperand },

    /// Unary `--` operator.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: dst
    Dec { dst: RegisterOperand, src: RegisterOperand },

    /// Declare `var` type variable.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    DefVar { binding_index: IndexOperand },

    /// Declare and initialize `var` type variable.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Input: src
    DefInitVar { src: RegisterOperand, binding_index: IndexOperand },

    /// Initialize a lexical binding.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Input: src
    PutLexicalValue { src: RegisterOperand, binding_index: IndexOperand },

    /// Throws an error because the binding access is illegal.
    ///
    /// - Operands:
    ///   -index: `IndexOperand`
    ThrowMutateImmutable { index: IndexOperand },

    /// Get i-th argument of the current frame.
    ///
    /// Returns `undefined` if `arguments.len()` < `index`.
    ///
    /// - Operands:
    ///   - index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetArgument { index: IndexOperand, dst: RegisterOperand },

    /// Find a binding on the environment chain and store its value in dst.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetName { dst: RegisterOperand, binding_index: IndexOperand },

    /// Find a binding in the global object and store its value in dst.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetNameGlobal { dst: RegisterOperand, binding_index: IndexOperand, ic_index: IndexOperand },

    /// Find a binding in the global object, store its value in dst, and save
    /// the global reference for the matching assignment.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetNameGlobalAndLocator {
        dst: RegisterOperand,
        binding_index: IndexOperand,
        ic_index: IndexOperand
    },

    /// Find a binding on the environment and set the `current_binding` of the current frame.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    GetLocator { binding_index: IndexOperand },

    /// Save a global-object binding reference using an inline cache.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    ///   - ic_index: `IndexOperand`
    GetLocatorGlobal { binding_index: IndexOperand, ic_index: IndexOperand },

    /// Find a binding on the environment chain and store its value in dst, and push its
    /// `BindingLocator` to the `bindings_stack`.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetNameAndLocator { dst: RegisterOperand, binding_index: IndexOperand },

    /// Find a binding on the environment chain and store its value in dst. If the binding does not exist, store undefined.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetNameOrUndefined { dst: RegisterOperand, binding_index: IndexOperand },

    /// Find a binding on the environment chain and assign its value.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Input: src
    SetName { src: RegisterOperand, binding_index: IndexOperand },

    /// Assign to a binding on the global object using an inline cache.
    ///
    /// Mirrors [`GetNameGlobal`] for the write path: once the IC has cached a
    /// `(shape, slot)` pair for this access site, the value is written directly
    /// into the global object's property storage without traversing the
    /// scope chain or going through the ordinary `[[Set]]` internal method.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: src
    SetNameGlobal { src: RegisterOperand, binding_index: IndexOperand, ic_index: IndexOperand },

    /// Assigns a value to the binding pointed by the top of the `bindings_stack`.
    ///
    /// - Registers:
    ///   - Input: src
    SetNameByLocator { src: RegisterOperand },

    /// Deletes a property of the global object.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    DeleteName { dst: RegisterOperand, binding_index: IndexOperand },

    /// Gets a method from an object, or `undefined` if the method does not exist.
    ///
    /// Operands:
    ///  - name_index: constant `JsString`.
    ///
    /// Registers (inout)
    ///  - object: `JsObject` as input, `JsObject` or `undefined` as output.
    GetMethod { object: RegisterOperand, name_index: IndexOperand },

    /// Get the length property by name from an object.
    ///
    /// Like `object.name`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: value
    ///   - Output: dst
    GetLengthProperty {
        dst: RegisterOperand,
        value: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Get a property by name from an object.
    ///
    /// Like `object.name`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: value
    ///   - Output: dst
    GetPropertyByName {
        dst: RegisterOperand,
        value: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Get a property by name from an object.
    ///
    /// Like `object.name`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: receiver, value
    ///   - Output: dst
    GetPropertyByNameWithThis {
        dst: RegisterOperand,
        receiver: RegisterOperand,
        value: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Get a property by value from an object.
    ///
    /// Like `object[key]`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand` — index into `CodeBlock::element_ic`
    /// - Registers:
    ///   - Input: object, receiver, key
    ///   - Output: dst
    GetPropertyByValue {
        dst: RegisterOperand,
        key: RegisterOperand,
        receiver: RegisterOperand,
        object: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Get a property by value from an object.
    ///
    /// Like `object[key]`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand` — index into `CodeBlock::element_ic`
    /// - Registers:
    ///   - Input: object, receiver
    ///   - Output: dst, key
    GetPropertyByValuePush {
        dst: RegisterOperand,
        key: RegisterOperand,
        receiver: RegisterOperand,
        object: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Sets a property by name of an object.
    ///
    /// Like `object.name = value`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPropertyByName {
        value: RegisterOperand,
        object: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Sets a property by name of an object.
    ///
    /// Like `object.name = value`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object,receiver, value
    SetPropertyByNameWithThis {
        value: RegisterOperand,
        receiver: RegisterOperand,
        object: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Sets the name of a function object.
    ///
    /// This operation is corresponds to the `SetFunctionName` abstract operation in the [spec].
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-setfunctionname
    ///
    /// - Operands:
    ///   - prefix
    ///     - 0: no prefix
    ///     - 1: "get "
    ///     - 2: "set "
    /// - Registers:
    ///   - Input: function, name
    SetFunctionName { function: RegisterOperand, name: RegisterOperand, prefix: IndexOperand },

    /// Defines a own property of an object by name.
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand` — index into `CodeBlock::ic`. The cache
    ///     holds the name and the shape change that this site made last.
    /// - Registers:
    ///   - Input: object, value
    DefineOwnPropertyByName { object: RegisterOperand, value: RegisterOperand, ic_index: IndexOperand },

    /// Defines a static class method by name.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassStaticMethodByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Defines a class method by name.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassMethodByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Sets a property by value of an object.
    ///
    /// Like `object[key] = value`
    ///
    /// - Operands:
    ///   - ic_index: `IndexOperand` — index into `CodeBlock::element_ic`
    /// - Registers:
    ///   - Input: value, key, receiver, object
    SetPropertyByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        receiver: RegisterOperand,
        object: RegisterOperand,
        ic_index: IndexOperand
    },

    /// Defines a own property of an object by value.
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineOwnPropertyByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a static class method by value.
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassStaticMethodByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a class method by value.
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassMethodByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Sets a getter property by name of an object.
    ///
    /// Like `get name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPropertyGetterByName { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Defines a static getter class method by name.
    ///
    /// Like `static get name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassStaticGetterByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Defines a getter class method by name.
    ///
    /// Like `get name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassGetterByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Sets a getter property by value of an object.
    ///
    /// Like `get [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    SetPropertyGetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a static getter class method by value.
    ///
    /// Like `static get [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassStaticGetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a getter class method by value.
    ///
    /// Like `get [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassGetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Sets a setter property by name of an object.
    ///
    /// Like `set name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPropertySetterByName { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Defines a static setter class method by name.
    ///
    /// Like `static set name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassStaticSetterByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Defines a setter class method by name.
    ///
    /// Like `set name() value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefineClassSetterByName {
        value: RegisterOperand,
        object: RegisterOperand,
        name_index: IndexOperand
    },

    /// Sets a setter property by value of an object.
    ///
    /// Like `set [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    SetPropertySetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a static setter class method by value.
    ///
    /// Like `static set [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassStaticSetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Defines a setter class method by value.
    ///
    /// Like `set [key]() value`
    ///
    /// - Registers:
    ///   - Input: object, key, value
    DefineClassSetterByValue {
        value: RegisterOperand,
        key: RegisterOperand,
        object: RegisterOperand
    },

    /// Set the value of a private property of an object by it's name.
    ///
    /// Like `obj.#name = value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPrivateField { value: RegisterOperand, object: RegisterOperand, name_index: IndexOperand },

    /// Define a private property of a class constructor by it's name.
    ///
    /// Like `#name = value`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    DefinePrivateField { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Set a private method of a class constructor by it's name.
    ///
    /// Like `#name() {}`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPrivateMethod { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Set a private setter property of a class constructor by it's name.
    ///
    /// Like `set #name() {}`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPrivateSetter { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Set a private getter property of a class constructor by it's name.
    ///
    /// Like `get #name() {}`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    SetPrivateGetter { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Get a private property by name from an object and store it in dst.
    ///
    /// Like `object.#name`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object
    ///   - Output: dst
    GetPrivateField { dst: RegisterOperand, object: RegisterOperand, name_index: IndexOperand },

    /// Push a field to a class.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    ///   - is_anonymous_function: `bool`
    /// - Registers:
    ///   - Input: object, value
    PushClassField { object: RegisterOperand, name: RegisterOperand, value: RegisterOperand, is_anonymous_function: IndexOperand },

    /// Push a private field to the class.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    PushClassFieldPrivate { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Push a private getter to the class.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    PushClassPrivateGetter { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Push a private setter to the class.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, value
    PushClassPrivateSetter { object: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Push a private method to the class.
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object, proto, value
    PushClassPrivateMethod { object: RegisterOperand, proto: RegisterOperand, value: RegisterOperand, name_index: IndexOperand },

    /// Deletes a property by name of an object.
    ///
    /// Like `delete object.key`
    ///
    /// - Operands:
    ///   - name_index: `IndexOperand`
    /// - Registers:
    ///   - Input: object
    DeletePropertyByName { object: RegisterOperand, name_index: IndexOperand },

    /// Deletes a property by value of an object.
    ///
    /// Like `delete object[key]`
    ///
    /// - Registers:
    ///   - Input: object, key
    DeletePropertyByValue { object: RegisterOperand, key: RegisterOperand },

    /// Throws an error when trying to delete a property of `super`
    DeleteSuperThrow,

    /// Copy all properties of one object to another object.
    ///
    /// - Registers:
    ///   - Input: object, source, excluded_keys
    CopyDataProperties { object: RegisterOperand, source: RegisterOperand, excluded_keys: ThinVec<RegisterOperand> },

    /// Call ToPropertyKey on the value on the stack.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: dst
    ToPropertyKey { src: RegisterOperand, dst: RegisterOperand },

    /// Unconditional jump to address.
    ///
    /// - Operands:
    ///   - address: `u32`
    Jump { address: Address },

    /// Conditional jump to address.
    ///
    /// If the value popped is [`truthy`][truthy] then jump to `address`.
    ///
    /// - Operands:
    ///   - address: `Address`
    /// - Registers (in):
    ///   - `value`: `JsValue`
    ///
    /// [truthy]: https://developer.mozilla.org/en-US/docs/Glossary/Truthy
    JumpIfTrue { address: Address, value: RegisterOperand },

    /// Conditional jump to address.
    ///
    /// If the value popped is [`falsy`][falsy] then jump to `address`.
    ///
    /// - Operands:
    ///   - address: `Address`
    /// - Registers (in):
    ///   - `value`: `JsValue`
    ///
    /// [falsy]: https://developer.mozilla.org/en-US/docs/Glossary/Falsy
    JumpIfFalse { address: Address, value: RegisterOperand },

    /// Conditional jump to address.
    ///
    /// If the value popped is not undefined jump to `address`.
    ///
    /// - Operands:
    ///   - address: `Address`.
    /// - Registers (in):
    ///   - value: `JsValue`
    JumpIfNotUndefined { address: Address, value: RegisterOperand },

    /// Conditional jump to address.
    ///
    /// If the value popped is undefined jump to `address`.
    ///
    /// - Operands:
    ///   - address: `Address`.
    /// - Registers (in):
    ///   - value: `JsValue`.
    JumpIfNullOrUndefined { address: Address, value: RegisterOperand },

    /// Fused `<` comparison + conditional jump.
    ///
    /// Jumps to `address` if `!(lhs < rhs)`.
    ///
    /// - Operands:
    ///   - address: `u32`
    /// - Registers:
    ///   - Input: lhs, rhs
    JumpIfNotLessThan { address: Address, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Fused `<=` comparison + conditional jump.
    ///
    /// Jumps to `address` if `!(lhs <= rhs)`.
    ///
    /// - Operands:
    ///   - address: `u32`
    /// - Registers:
    ///   - Input: lhs, rhs
    JumpIfNotLessThanOrEqual { address: Address, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Fused `>` comparison + conditional jump.
    ///
    /// Jumps to `address` if `!(lhs > rhs)`.
    ///
    /// - Operands:
    ///   - address: `u32`
    /// - Registers:
    ///   - Input: lhs, rhs
    JumpIfNotGreaterThan { address: Address, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Fused `>=` comparison + conditional jump.
    ///
    /// Jumps to `address` if `!(lhs >= rhs)`.
    ///
    /// - Operands:
    ///   - address: `u32`
    /// - Registers:
    ///   - Input: lhs, rhs
    JumpIfNotGreaterThanOrEqual { address: Address, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Conditional jump to address.
    ///
    /// Jump to `address` if two values are not equal.
    ///
    /// - Operands:
    ///   - address: `Address`
    /// - Registers (in):
    ///   - lhs: `JsValue`.
    ///   - rhs: `JsValue`.
    JumpIfNotEqual { address: Address, lhs: RegisterOperand, rhs: RegisterOperand },

    /// Jump table that jumps depending on top value of the stack.
    ///
    /// This is used to handle special cases when we call `continue`, `break` or `return` in a try block,
    /// that has finally block.
    ///
    /// Operands: index: Register, count: `u32`, address: `Address` * count
    JumpTable { index: u32, addresses: ThinVec<Address> },

    /// Throw exception.
    ///
    /// This sets pending exception and searches for an exception handler.
    ///
    /// - Registers:
    ///   - Input: src
    Throw { src: RegisterOperand },

    /// Rethrow thrown exception.
    ///
    /// This is also used to handle generator `return()` call, we throw an empty exception, by setting pending exception to [`None`],
    /// propagating it and calling finally code until there is no exception handler left, in that case we consume the empty exception and return
    /// from the generator.
    ReThrow,

    /// Get the thrown pending exception (if it's set) and store it in dst.
    ///
    /// If there is no pending exception, which can happen if we are handling `return()` call on generator,
    /// then we rethrow the empty exception. See [`Opcode::ReThrow`].
    ///
    /// - Registers:
    ///   - Output: dst
    Exception { dst: RegisterOperand },

    /// Get the thrown pending exception if it's set and store `true` in `has_exception`, otherwise store `false`.
    ///
    /// - Registers:
    ///   - Output: exception, has_exception
    MaybeException { has_exception: RegisterOperand, exception: RegisterOperand },

    /// Throw a new `TypeError` exception
    ///
    /// - Operands:
    ///   - message: `IndexOperand`
    ThrowNewTypeError { message: IndexOperand },

    /// Throw a new `ReferenceError` exception
    ///
    /// - Operands:
    ///   - message: `IndexOperand`
    ThrowNewReferenceError { message: IndexOperand },

    /// Gets the function object of the current function environment
    ///
    /// - Registers (out):
    ///   - function_object: `JsObject`.
    GetFunctionObject { function_object: RegisterOperand },

    /// Pushes `this` value
    ///
    /// - Registers:
    ///   - Output: dst
    This { dst: RegisterOperand },

    /// Pushes `this` value that is related to the object environment of the given binding
    ///
    /// - Registers:
    ///   - Output: dst
    ThisForObjectEnvironmentName { dst: RegisterOperand },

    /// Execute the `super()` method.
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    /// - Stack: super_constructor, argument_1, ... argument_n **=>**
    SuperCall { argument_count: IndexOperand },

    /// Execute the `super()` method where the arguments contain spreads.
    ///
    /// Operands:
    ///
    /// Stack: super_constructor, arguments_array **=>**
    SuperCallSpread,

    /// Execute the `super()` method when no constructor of the class is defined.
    ///
    /// Operands:
    ///
    /// Stack: argument_n, ... argument_1 **=>**
    SuperCallDerived,

    /// Binds `this` value and initializes the instance elements.
    ///
    /// Performs steps 7-12 of [`SuperCall: super Arguments`][spec]
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-super-keyword-runtime-semantics-evaluation
    BindThisValue { value: RegisterOperand },

    /// Dynamically import a module.
    ///
    /// - Operands:
    ///   - phase: `IndexOperand` (0 = evaluation, 1 = defer, 2 = source)
    /// - Registers:
    ///   - Input: specifier, options
    ///   - Output: specifier
    ImportCall { specifier: RegisterOperand, options: RegisterOperand, phase: IndexOperand },

    /// Strict equal compare two register values,
    /// if true jumps to address.
    /// - Operands:
    ///   - address: `Address`
    /// - Registers:
    ///   - Input: value, condition
    Case { address: Address, value: RegisterOperand, condition: RegisterOperand },

    /// Get function from the pre-compiled inner functions.
    ///
    /// - Operands:
    ///   - index: `IndexOperand`
    /// - Registers:
    ///   - Output: dst
    GetFunction { dst: RegisterOperand, index: IndexOperand },

    /// Call a function named "eval".
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    ///   - scope_index: `IndexOperand`
    /// - Stack: this, func, argument_1, ... argument_n **=>** result
    CallEval { argument_count: IndexOperand, scope_index: IndexOperand },

    /// Call a function named "eval" where the arguments contain spreads.
    ///
    /// - Operands:
    ///   - scope_index: `IndexOperand`
    /// - Stack: Stack: this, func, arguments_array **=>** result
    CallEvalSpread { scope_index: IndexOperand },

    /// Call a function.
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    /// - Stack: this, func, argument_1, ... argument_n **=>** result
    Call { argument_count: IndexOperand },

    /// Call a function where the arguments contain spreads.
    ///
    /// Operands:
    ///
    /// Stack: this, func, arguments_array **=>** result
    CallSpread,

    /// Call construct on a function.
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    /// - Stack: this, func, argument_1, ... argument_n **=>** result
    New { argument_count: IndexOperand },

    /// Call construct on a function where the arguments contain spreads.
    ///
    /// Operands:
    ///
    /// Stack: arguments_array, func **=>** result
    NewSpread,

    /// Check return from a function.
    CheckReturn,

    /// Return from a function.
    Return,

    /// Close an async generator function.
    AsyncGeneratorClose,

    /// Creates the Generator object and yields.
    ///
    /// - Stack: **=>** resume_kind
    Generator,

    /// Creates the AsyncGenerator object and yields.
    ///
    /// - Stack: **=>** resume_kind
    AsyncGenerator,

    /// Set return value of a function.
    ///
    /// - Registers:
    ///   - Input: src
    SetAccumulator { src: RegisterOperand },

    // Set return value of a function.
    ///
    /// - Registers:
    ///   - Output: dst
    SetRegisterFromAccumulator { dst: RegisterOperand },

    /// Move value of operand `src` to register `dst`.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: dst
    Move { dst: RegisterOperand, src: RegisterOperand },

    /// Pop value from the stack and push to register `dst`
    ///
    /// - Registers:
    ///   - Output: dst
    PopIntoRegister { dst: RegisterOperand },

    /// Copy value at register `src` and push it on the stack.
    ///
    /// - Registers:
    ///   - Input: src
    PushFromRegister { src: RegisterOperand },

    /// Push a declarative environment.
    ///
    /// - Operands:
    ///   - scope_index: `IndexOperand`
    PushScope { scope_index: IndexOperand },

    /// Push an object environment.
    ///
    /// - Registers:
    ///   - Input: src
    PushObjectEnvironment { src: RegisterOperand },

    /// Pop the current environment.
    PopEnvironment,

    /// Increment loop iteration count.
    ///
    /// Used for limiting the loop iteration.
    IncrementLoopIteration,

    /// Creates the ForInIterator of an object.
    ///
    /// - Registers:
    ///   - Input: src
    CreateForInIterator { src: RegisterOperand },

    /// Gets the iterator of an object.
    ///
    /// - Registers:
    ///   - Input: src
    /// - Iterator Stack: **=>** `iterator`
    GetIterator { src: RegisterOperand },

    /// Gets the async iterator of an object.
    ///
    /// - Registers:
    ///   - Input: src
    /// - Iterator Stack: **=>** `iterator`
    GetAsyncIterator { src: RegisterOperand },

    /// Pop an iterator from the iterators stack
    /// - Registers (out)
    ///   - iterator: `JsObject`.
    ///   - next: `JsValue`.
    IteratorPop { iterator: RegisterOperand, next: RegisterOperand },

    /// Pushes an iterator on the iterators stack
    /// - Registers (in)
    ///   - iterator: `JsObject`.
    ///   - next: `JsValue`.
    IteratorPush { iterator: RegisterOperand, next: RegisterOperand },

    /// Calls the `next` method of `iterator`, updating its record with the next value.
    ///
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorNext,

    /// Updates the result of the currently active iterator.
    /// - Registers (inout)
    ///  - result: `JsValue` (in), `bool` (out) with the `done` value of the iterator.
    IteratorUpdateResult { result: RegisterOperand },

    /// Returns `true` if the current iterator is done, or `false` otherwise
    ///
    /// - Registers:
    ///   - Output: dst
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorDone { dst: RegisterOperand },

    /// Finishes the call to `Opcode::IteratorNext` within a `for await` loop by setting the current
    /// result of the current iterator.
    ///
    /// - Registers:
    ///   - Input: resume_kind, value
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorFinishAsyncNext { resume_kind: RegisterOperand, value: RegisterOperand },

    /// Gets the `value` property of the current iterator record.
    ///
    /// - Registers:
    ///   - Output: dst
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorValue { dst: RegisterOperand },

    /// Gets the last iteration result of the current iterator record.
    ///
    /// - Registers:
    ///   - Output: dst
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorResult { dst: RegisterOperand },

    /// Consume the iterator and construct and array with all the values.
    ///
    /// - Registers:
    ///   - Output: dst
    /// - Iterator Stack: `iterator` **=>** `iterator`
    IteratorToArray { dst: RegisterOperand },

    /// Store `true` in dst if the iterator stack is empty.
    ///
    /// - Registers:
    ///   - Output: dst
    /// - Iterator Stack: **=>**
    IteratorStackEmpty { dst: RegisterOperand },

    /// Creates a new iterator result object.
    ///
    /// - Operands:
    ///   - done: `bool` (codified as u8 with `0` -> `false` and `!0` -> `true`)
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    CreateIteratorResult { value: RegisterOperand, done: IndexOperand },

    /// Calls `return` on the current iterator and returns the result.
    ///
    /// - Registers:
    ///   - Output: value, called
    /// - Iterator Stack: `iterator` **=>**
    IteratorReturn { value: RegisterOperand, called: RegisterOperand },

    /// Concatenate the strings in the inclusive register range `first..=last`.
    ///
    /// - Registers:
    ///   - Input: first through last
    ///   - Output: dst
    ConcatStrings { dst: RegisterOperand, first: RegisterOperand, last: RegisterOperand },

    /// Require the stack value to be neither null nor undefined.
    ///
    /// - Registers:
    ///   - Input: src
    ValueNotNullOrUndefined { src: RegisterOperand },

    /// Initialize the rest parameter value of a function from the remaining arguments.
    ///
    /// - Stack: `argument_1` .. `argument_n` **=>**
    /// - Registers:
    ///   - Output: dst
    RestParameterInit { dst: RegisterOperand },

    /// Yields from the current generator execution.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: resume_kind, received
    GeneratorYield { src: RegisterOperand },

    /// Yields from the current async generator execution.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: resume_kind, received
    AsyncGeneratorYield { src: RegisterOperand },

    /// Create a promise capacity for an async function, if not already set.
    CreatePromiseCapability,

    /// Stops the current async function and schedules it to resume later.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: resume_kind, received
    Await { src: RegisterOperand },

    /// Store the current new target in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    NewTarget { dst: RegisterOperand },

    /// Store the current `import.meta` in dst.
    ///
    /// - Registers:
    ///   - Output: dst
    ImportMeta { dst: RegisterOperand },

    /// Store `true` in the register if the value is an object, or `false` otherwise.
    ///
    /// - Registers:
    ///   - Input: value
    ///   - Output: value
    IsObject { value: RegisterOperand },

    /// Lookup if a tagged template object is cached and skip the creation if it is.
    ///
    /// - Operands:
    ///   - address: `u32`
    ///   - site: `u64`
    /// - Registers:
    ///   - Output: dst
    TemplateLookup { address: Address, site: u64, dst: RegisterOperand },

    /// Create a new tagged template object and cache it.
    ///
    /// - Operands:
    ///   - site: `u64`
    /// - Registers:
    ///   - Inputs: values
    ///   - Output: dst
    TemplateCreate { site: u64, dst: RegisterOperand, values: ThinVec<u32> },

    /// Push a private environment.
    ///
    /// Operands: count: `u32`, count * name_index: `u32`
    ///
    /// - Registers:
    ///   - Input: class, name_indices
    PushPrivateEnvironment { class: RegisterOperand, name_indices: ThinVec<u32> },

    /// Pop a private environment.
    PopPrivateEnvironment,

    /// Creates a mapped `arguments` object.
    ///
    /// Performs [`10.4.4.7 CreateMappedArgumentsObject ( func, formals, argumentsList, env )`]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createunmappedargumentsobject
    ///
    /// - Registers:
    ///   - Output: dst
    CreateMappedArgumentsObject { dst: RegisterOperand },

    /// Creates an unmapped `arguments` object.
    ///
    /// Performs: [`10.4.4.6 CreateUnmappedArgumentsObject ( argumentsList )`]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createmappedargumentsobject
    ///
    /// - Registers:
    ///   - Output: dst
    CreateUnmappedArgumentsObject { dst: RegisterOperand },

    /// Starts a nested lexical resource scope.
    CreateDisposableResourceScope,

    /// Adds a synchronous disposable resource to the innermost scope.
    ///
    /// - Registers:
    ///   - Input: value
    AddDisposableResource { value: RegisterOperand },

    /// Disposes the innermost resource scope and combines failures with an
    /// existing abrupt completion.
    ///
    /// - Registers:
    ///   - Input: has_error, error
    DisposeResources { has_error: RegisterOperand, error: RegisterOperand },

    /// Adds an asynchronous disposable resource to the innermost scope.
    ///
    /// - Registers:
    ///   - Input: value
    AddAsyncDisposableResource { value: RegisterOperand },

    /// Begins disposing an asynchronous resource scope.
    ///
    /// - Registers:
    ///   - Input: has_error, error
    ///   - Output: result, needs_await
    DisposeResourcesAsync {
        has_error: RegisterOperand,
        error: RegisterOperand,
        result: RegisterOperand,
        needs_await: RegisterOperand,
    },
    /// Execute loop maintenance with a cached pure-reader range proof.
    PureReaderLoopIteration,
    /// Execute loop maintenance with a cached pure-affine range proof.
    PureAffineLoopIteration,
    /// Execute loop maintenance with a cached property-write range proof.
    PurePropertyWriteLoopIteration,
    /// Execute loop maintenance with a cached affine-method range proof.
    PureMethodLoopIteration,
    /// Execute loop maintenance with a cached global-affine range proof.
    PureGlobalAffineLoopIteration,
    /// Execute loop maintenance with a cached periodic indexed-reader proof.
    PureIndexedReaderLoopIteration,
    /// Execute loop maintenance with a cached captured-affine closure proof.
    PureClosureAffineLoopIteration,
    /// Execute loop maintenance with a cached numeric recurrence proof.
    PureNumericLoopIteration,
    /// Reserved [`Opcode`].
    Reserved14 => Reserved,
    /// Reserved [`Opcode`].
    Reserved15 => Reserved,
    /// Reserved [`Opcode`].
    Reserved16 => Reserved,
    /// Reserved [`Opcode`].
    Reserved17 => Reserved,
    /// Reserved [`Opcode`].
    Reserved18 => Reserved,
    /// Reserved [`Opcode`].
    Reserved19 => Reserved,
    /// Reserved [`Opcode`].
    Reserved20 => Reserved,
    /// Reserved [`Opcode`].
    Reserved21 => Reserved,
    /// Reserved [`Opcode`].
    Reserved22 => Reserved,
    /// Reserved [`Opcode`].
    Reserved23 => Reserved,
    /// Reserved [`Opcode`].
    Reserved24 => Reserved,
    /// Reserved [`Opcode`].
    Reserved25 => Reserved,
    /// Reserved [`Opcode`].
    Reserved26 => Reserved,
    /// Reserved [`Opcode`].
    Reserved27 => Reserved,
    /// Reserved [`Opcode`].
    Reserved28 => Reserved,
    /// Reserved [`Opcode`].
    Reserved29 => Reserved,
    /// Reserved [`Opcode`].
    Reserved30 => Reserved,
    /// Reserved [`Opcode`].
    Reserved31 => Reserved,
    /// Reserved [`Opcode`].
    Reserved32 => Reserved,
    /// Reserved [`Opcode`].
    Reserved33 => Reserved,
    /// Reserved [`Opcode`].
    Reserved34 => Reserved,
    /// Reserved [`Opcode`].
    Reserved35 => Reserved,
    /// Reserved [`Opcode`].
    Reserved36 => Reserved,
    /// Reserved [`Opcode`].
    Reserved37 => Reserved,
    /// Reserved [`Opcode`].
    Reserved38 => Reserved,
    /// Reserved [`Opcode`].
    Reserved39 => Reserved,
    /// Reserved [`Opcode`].
    Reserved40 => Reserved,
    /// Reserved [`Opcode`].
    Reserved41 => Reserved,
    /// Reserved [`Opcode`].
    Reserved42 => Reserved,
    /// Reserved [`Opcode`].
    Reserved43 => Reserved,
    /// Reserved [`Opcode`].
    Reserved44 => Reserved,
    /// Reserved [`Opcode`].
    Reserved45 => Reserved,
    /// Tail-call a function, reusing the current call frame when not constructing.
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    /// - Stack: this, func, argument_1, ... argument_n **=>** result
    CallTail { argument_count: IndexOperand },
    /// Tail-call a function where the arguments contain spreads.
    ///
    /// - Stack: this, func, arguments_array **=>** result
    CallTailSpread,
    /// Tail-call a function named "eval" (falls back to direct eval if callee is `%eval%`).
    ///
    /// - Operands:
    ///   - argument_count: `IndexOperand`
    ///   - scope_index: `IndexOperand`
    /// - Stack: this, func, argument_1, ... argument_n **=>** result
    CallTailEval { argument_count: IndexOperand, scope_index: IndexOperand },
    /// Tail-call a function named "eval" with spread arguments.
    ///
    /// - Operands:
    ///   - scope_index: `IndexOperand`
    /// - Stack: this, func, arguments_array **=>** result
    CallTailEvalSpread { scope_index: IndexOperand },
    /// Apply a class decorator to a class constructor.
    ///
    /// - Registers:
    ///   - Input/Output: class
    ///   - Input: decorator, name, state
    ApplyClassDecorator {
        class: RegisterOperand,
        decorator: RegisterOperand,
        name: RegisterOperand,
        state: RegisterOperand,
    },
    /// Apply a class element decorator to a class element target.
    ///
    /// - Registers:
    ///   - Input/Output: target
    ///   - Input: decorator, name
    /// - Operands:
    ///   - flags: `IndexOperand`
    /// - Stack: state **=>**
    ApplyElementDecorator {
        target: RegisterOperand,
        decorator: RegisterOperand,
        name: RegisterOperand,
        flags: IndexOperand,
    },
    /// Apply ToString to src and write the result to dst.
    CoerceToString { src: RegisterOperand, dst: RegisterOperand },
    /// Reserved [`Opcode`].
    Reserved53 => Reserved,
    /// Drop the binding reference on top of the `bindings_stack` without assigning it.
    ///
    /// A logical assignment (`&&=`, `||=`, `??=`) that short-circuits uses it, because it
    /// captured the reference of its target and then assigns nothing.
    PopBindingReference,
    /// Push to a class the function that initializes a run of its fields.
    ///
    /// - Registers:
    ///   - Input: object, value
    PushClassFieldInitializer { object: RegisterOperand, value: RegisterOperand },
    /// Coerce a number or numeric value to a signed 32-bit integer.
    ///
    /// - Registers:
    ///   - Input: src
    ///   - Output: dst
    ToInt32 { dst: RegisterOperand, src: RegisterOperand },
    /// Declare `var` type variable during eval declaration instantiation.
    ///
    /// - Operands:
    ///   - binding_index: `IndexOperand`
    DefEvalVar { binding_index: IndexOperand },
}

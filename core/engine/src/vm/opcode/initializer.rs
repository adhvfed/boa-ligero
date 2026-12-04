//! Stage short, data-only initializers before changing a new receiver.

use arrayvec::ArrayVec;

use super::{
    Instruction, InstructionIterator,
    short_methods::{BYTECODE_LIMIT, INSTRUCTION_LIMIT, Plan, REGISTER_LIMIT},
};
use crate::{
    Context, JsObject, JsValue,
    builtins::function::OrdinaryFunction,
    object::{ErasedObject, ObjectStorage},
    vm::CodeBlock,
};

const WRITE_LIMIT: usize = 8;

#[derive(Clone, Debug)]
enum Step {
    Receiver(usize),
    Argument(usize, usize),
    Copy(usize, usize),
    Literal(usize, JsValue),
    Not(usize),
    Branch(usize, bool, usize),
    Jump(usize),
    Write {
        object: usize,
        value: usize,
        ic: usize,
    },
    Return,
    CheckReturn,
}

/// A straight-line or forward-branching function with only primitive
/// literals, argument reads and receiver writes. Every write must be an
/// addition through a cached ordinary-property transition.
#[derive(Clone, Debug)]
pub(super) struct Initializer(Box<[Step]>);

impl Initializer {
    pub(super) fn compile(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || code.has_function_scope()
            || code.has_binding_identifier()
            || code.this_mode.is_lexical()
            || !code.handlers.is_empty()
            || code.register_count as usize > REGISTER_LIMIT
        {
            return None;
        }

        let instructions = InstructionIterator::new(&code.bytecode)
            .take(INSTRUCTION_LIMIT + 1)
            .collect::<Vec<_>>();
        if instructions.len() > INSTRUCTION_LIMIT {
            return None;
        }
        let mut steps = Vec::with_capacity(instructions.len());
        let mut writes = 0;
        for (pc, _, instruction) in &instructions {
            let forward = |address: super::Address| {
                let target = address.as_u32() as usize;
                if target <= *pc {
                    return None;
                }
                instructions
                    .binary_search_by_key(&target, |(pc, _, _)| *pc)
                    .ok()
            };
            steps.push(match *instruction {
                Instruction::This { dst } => Step::Receiver(dst.into()),
                Instruction::GetArgument { dst, index } => Step::Argument(dst.into(), index.into()),
                Instruction::Move { dst, src } => Step::Copy(dst.into(), src.into()),
                Instruction::StoreUndefined { dst } => {
                    Step::Literal(dst.into(), JsValue::undefined())
                }
                Instruction::StoreNull { dst } => Step::Literal(dst.into(), JsValue::null()),
                Instruction::StoreZero { dst } => Step::Literal(dst.into(), 0.into()),
                Instruction::StoreOne { dst } => Step::Literal(dst.into(), 1.into()),
                Instruction::StoreInt8 { dst, value } => {
                    Step::Literal(dst.into(), i32::from(value).into())
                }
                Instruction::StoreInt16 { dst, value } => {
                    Step::Literal(dst.into(), i32::from(value).into())
                }
                Instruction::StoreInt32 { dst, value } => Step::Literal(dst.into(), value.into()),
                Instruction::StoreFloat { dst, value } => {
                    Step::Literal(dst.into(), f64::from(value).into())
                }
                Instruction::StoreDouble { dst, value } => Step::Literal(dst.into(), value.into()),
                Instruction::StoreTrue { dst } => Step::Literal(dst.into(), true.into()),
                Instruction::StoreFalse { dst } => Step::Literal(dst.into(), false.into()),
                Instruction::LogicalNot { value } => Step::Not(value.into()),
                Instruction::JumpIfFalse { address, value } => {
                    Step::Branch(value.into(), false, forward(address)?)
                }
                Instruction::JumpIfTrue { address, value } => {
                    Step::Branch(value.into(), true, forward(address)?)
                }
                Instruction::Jump { address } => Step::Jump(forward(address)?),
                Instruction::SetPropertyByName {
                    object,
                    value,
                    ic_index,
                } => {
                    writes += 1;
                    Step::Write {
                        object: object.into(),
                        value: value.into(),
                        ic: ic_index.into(),
                    }
                }
                Instruction::CheckReturn => Step::CheckReturn,
                Instruction::Return => Step::Return,
                _ => return None,
            });
        }
        (1..=WRITE_LIMIT)
            .contains(&writes)
            .then(|| Self(steps.into_boxed_slice()))
    }

    /// Stages the writes and commits them when the initializer returns.
    /// Returns the number of canonical instructions it replaces.
    fn apply(
        &self,
        code: &CodeBlock,
        receiver: &JsValue,
        object: &mut ErasedObject,
        args: &[JsValue],
    ) -> Option<u8> {
        if !object.extensible || !object.properties().storage.is_empty() {
            return None;
        }

        let mut pc = 0;
        let mut executed = 0u8;
        let mut shape = object.shape().clone();
        let undefined = JsValue::undefined();
        let yes = JsValue::from(true);
        let no = JsValue::from(false);
        let mut writes = ArrayVec::<_, WRITE_LIMIT>::new();
        let mut locals = [&undefined; REGISTER_LIMIT];
        while let Some(step) = self.0.get(pc) {
            pc += 1;
            // Every step is one canonical instruction.
            executed += 1;
            match *step {
                Step::Receiver(dst) => locals[dst] = receiver,
                Step::Argument(dst, index) => locals[dst] = args.get(index).unwrap_or(&undefined),
                Step::Copy(dst, src) => locals[dst] = locals[src],
                Step::Literal(dst, ref value) => locals[dst] = value,
                Step::Not(value) => {
                    locals[value] = if locals[value].to_boolean() {
                        &no
                    } else {
                        &yes
                    };
                }
                Step::Branch(src, condition, target) => {
                    if locals[src].to_boolean() == condition {
                        pc = target;
                    }
                }
                Step::Jump(target) => pc = target,
                Step::Write { object, value, ic } => {
                    if !std::ptr::eq(locals[object], receiver) {
                        return None;
                    }
                    shape = code.ic[ic].addition_shape(&shape)?;
                    writes.push(locals[value]);
                }
                Step::CheckReturn => {}
                Step::Return => {
                    // No guarded operation has changed the receiver. An exit
                    // before here leaves every assignment to the ordinary VM.
                    let properties = object.properties_mut();
                    properties.storage = ObjectStorage::from_values(writes.into_iter().cloned());
                    properties.shape = shape;
                    return Some(executed);
                }
            }
        }
        None
    }
}

/// Runs a forwarded constructor-style initializer without a frame. Returns the
/// number of canonical instructions it replaced, which the caller must charge
/// with [`Context::charge_fused_instructions`].
pub(crate) fn try_forwarded_initializer(
    callee: &JsObject,
    receiver: &JsValue,
    context: &Context,
) -> Option<u8> {
    let frame = context.vm.frame();
    if !frame.construct() {
        return None;
    }
    let receiver_object = receiver.as_object_borrowed()?;
    let constructor_receiver = context.vm.stack.stack[frame.this_index()].as_object_borrowed()?;
    if !JsObject::equals(&receiver_object, &constructor_receiver) || !receiver_object.is_ordinary()
    {
        return None;
    }
    let function = callee.downcast_ref::<OrdinaryFunction>()?;
    let code = function.compiled_codeblock()?;
    if code.bytecode.canonical_bytes().len() > BYTECODE_LIMIT
        || function.realm() != context.realm()
        || context.observes_interpreter_instructions()
        || cfg!(feature = "arith-instrument")
        // The initializer cannot start unless every instruction it can run
        // fits before the instruction limit and the next deadline check.
        || (context.requires_execution_checkpoints()
            && usize::from(context.fused_instruction_allowance()) < INSTRUCTION_LIMIT)
    {
        return None;
    }
    let Plan::Initializer(plan) = code
        .bytecode
        .short_method
        .get_or_init(|| Plan::parse(code))
        .as_deref()?
    else {
        return None;
    };
    let args = context.vm.stack.get_arguments(frame);
    if context
        .vm
        .stack
        .len()
        .saturating_add(2)
        .saturating_add(args.len())
        >= context.runtime_limits().stack_size_limit()
        || context.check_runtime_limits().is_err()
    {
        return None;
    }

    let mut object = receiver_object.try_borrow_mut().ok()?;
    plan.apply(code, receiver, &mut object, args)
}

#[cfg(all(test, not(feature = "arith-instrument")))]
mod tests {
    use indoc::indoc;

    use crate::{Context, JsValue, Source, js_string};

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("evaluate initializer")
    }

    #[test]
    fn forwarded_initializer_defers_writes_until_prototype_guards_pass() {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        eval(
            &mut context,
            indoc! {r#"
                function Wrapper() { this.initialize.apply(this, arguments); }
                Wrapper.prototype = {
                    first: 0,
                    second: null,
                    initialize(first, second) {
                        this.first = first ? first : 0;
                        this.second = second;
                    },
                };
                const seed = new Wrapper(1, {});
            "#},
        );
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    const item = new Wrapper(-0, { label: "kept" });
                    [Object.is(item.first, 0), item.second.label, Object.keys(item).join(",")].join("|")
                "#},
            ),
            js_string!("true|kept|first,second").into()
        );
        let hits = context.vm.forwarded_initializer_calls;
        assert!(hits > 0);

        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    const events = [];
                    Object.defineProperty(Wrapper.prototype, "second", {
                        set(value) { events.push(this.first, Object.keys(this).join(","), value.label); },
                    });
                    const changed = new Wrapper(9, { label: "setter" });
                    [events.join(","), Object.keys(changed).join(",")].join("|")
                "#},
            ),
            js_string!("9,first,setter|first").into()
        );
        assert_eq!(context.vm.forwarded_initializer_calls, hits);
    }
}

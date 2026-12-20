//! Stage short, data-only initializers before changing a new receiver.

use arrayvec::ArrayVec;

use super::{
    Instruction, InstructionIterator,
    short_methods::{BYTECODE_LIMIT, INSTRUCTION_LIMIT, Plan, REGISTER_LIMIT},
};
use crate::{
    Context, JsObject, JsValue, builtins::function::OrdinaryFunction, object::ErasedObject,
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

#[derive(Clone, Debug)]
enum DirectValue {
    Literal(JsValue),
    Arg(usize),
    ArgOrDefault {
        arg: usize,
        default: JsValue,
        truthy_delta: i8,
    },
}

#[derive(Clone, Debug)]
struct DirectWrite {
    value: DirectValue,
    ic: usize,
}

#[derive(Clone, Debug)]
struct DirectPlan {
    writes: Box<[DirectWrite]>,
    base_executed: u8,
}

#[derive(Clone, Debug)]
enum InitializerPlan {
    Direct(DirectPlan),
    Steps(Box<[Step]>),
}

/// A straight-line or forward-branching function with only primitive
/// literals, argument reads and receiver writes. Every write must be an
/// addition through a cached ordinary-property transition.
#[derive(Clone, Debug)]
pub(super) struct Initializer(InitializerPlan);

impl Initializer {
    fn try_compile_direct(steps: &[Step]) -> Option<DirectPlan> {
        #[derive(Clone)]
        enum SymVal {
            Unknown,
            Undefined,
            Receiver,
            Literal(JsValue),
            Arg(usize),
            NotArg(usize),
            ArgOrDefault {
                arg: usize,
                default: JsValue,
                branch_id: usize,
            },
        }

        fn sym_eq(lhs: &SymVal, rhs: &SymVal) -> bool {
            match (lhs, rhs) {
                (SymVal::Undefined, SymVal::Undefined) | (SymVal::Receiver, SymVal::Receiver) => {
                    true
                }
                (SymVal::Arg(a), SymVal::Arg(b)) | (SymVal::NotArg(a), SymVal::NotArg(b)) => a == b,
                (SymVal::Literal(a), SymVal::Literal(b)) => JsValue::same_value(a, b),
                (
                    SymVal::ArgOrDefault {
                        arg: a1,
                        default: d1,
                        branch_id: b1,
                    },
                    SymVal::ArgOrDefault {
                        arg: a2,
                        default: d2,
                        branch_id: b2,
                    },
                ) => a1 == a2 && b1 == b2 && JsValue::same_value(d1, d2),
                _ => false,
            }
        }

        fn sim_arm(
            steps: &[Step],
            start: usize,
            end: usize,
            regs: &mut [SymVal; REGISTER_LIMIT],
        ) -> Option<usize> {
            let mut count = 0usize;
            for step in steps.get(start..end)? {
                count += 1;
                match *step {
                    Step::Receiver(dst) => regs[dst] = SymVal::Receiver,
                    Step::Argument(dst, index) => regs[dst] = SymVal::Arg(index),
                    Step::Copy(dst, src) => regs[dst] = regs[src].clone(),
                    Step::Literal(dst, ref value) => regs[dst] = SymVal::Literal(value.clone()),
                    Step::Not(value) => {
                        regs[value] = match &regs[value] {
                            SymVal::Literal(lit) => {
                                SymVal::Literal(JsValue::from(!lit.to_boolean()))
                            }
                            SymVal::Arg(arg) => SymVal::NotArg(*arg),
                            _ => return None,
                        };
                    }
                    Step::Branch(..)
                    | Step::Jump(_)
                    | Step::Write { .. }
                    | Step::Return
                    | Step::CheckReturn => {
                        return None;
                    }
                }
            }
            Some(count)
        }

        let mut regs: [SymVal; REGISTER_LIMIT] = std::array::from_fn(|_| SymVal::Undefined);
        let mut branch_deltas: Vec<Option<i8>> = Vec::new();
        let mut writes = Vec::with_capacity(WRITE_LIMIT);
        let mut base_executed: usize = 0;
        let mut pc = 0usize;

        while let Some(step) = steps.get(pc) {
            match *step {
                Step::Receiver(dst) => {
                    regs[dst] = SymVal::Receiver;
                    base_executed += 1;
                    pc += 1;
                }
                Step::Argument(dst, index) => {
                    regs[dst] = SymVal::Arg(index);
                    base_executed += 1;
                    pc += 1;
                }
                Step::Copy(dst, src) => {
                    regs[dst] = regs[src].clone();
                    base_executed += 1;
                    pc += 1;
                }
                Step::Literal(dst, ref value) => {
                    regs[dst] = SymVal::Literal(value.clone());
                    base_executed += 1;
                    pc += 1;
                }
                Step::Not(value) => {
                    regs[value] = match &regs[value] {
                        SymVal::Literal(lit) => SymVal::Literal(JsValue::from(!lit.to_boolean())),
                        SymVal::Arg(arg) => SymVal::NotArg(*arg),
                        _ => return None,
                    };
                    base_executed += 1;
                    pc += 1;
                }
                Step::Branch(cond, branch_on, target_pc) => {
                    // Match a pure register-only forward diamond controlled by `Arg(i)` or `!Arg(i)`:
                    //   Branch(cond, branch_on, target_pc)
                    //   [fallthrough arm; optional trailing Jump(join_pc)]
                    // target_pc:
                    //   [taken arm up to join_pc]
                    // join_pc:
                    let (arg, fallthrough_is_truthy) = match regs[cond] {
                        SymVal::Arg(arg) => (arg, !branch_on),
                        SymVal::NotArg(arg) => (arg, branch_on),
                        _ => return None,
                    };
                    if target_pc <= pc || target_pc > steps.len() {
                        return None;
                    }
                    let (fall_end, fall_jump, join_pc) = if target_pc > pc + 1
                        && let Some(&Step::Jump(join)) = steps.get(target_pc - 1)
                    {
                        if join < target_pc || join > steps.len() {
                            return None;
                        }
                        (target_pc - 1, 1usize, join)
                    } else {
                        (target_pc, 0usize, target_pc)
                    };

                    let mut regs_fall = regs.clone();
                    let mut regs_taken = regs.clone();
                    let fall_count = sim_arm(steps, pc + 1, fall_end, &mut regs_fall)? + fall_jump;
                    let taken_count = sim_arm(steps, target_pc, join_pc, &mut regs_taken)?;

                    let (regs_truthy, truthy_count, regs_falsy, falsy_count) =
                        if fallthrough_is_truthy {
                            (&regs_fall, fall_count, &regs_taken, taken_count)
                        } else {
                            (&regs_taken, taken_count, &regs_fall, fall_count)
                        };

                    let delta =
                        isize::try_from(truthy_count).ok()? - isize::try_from(falsy_count).ok()?;
                    let truthy_delta = i8::try_from(delta).ok()?;
                    let branch_id = branch_deltas.len();
                    let mut produced_arg_or_default = false;

                    for i in 0..REGISTER_LIMIT {
                        if sym_eq(&regs_truthy[i], &regs_falsy[i]) {
                            regs[i] = regs_truthy[i].clone();
                        } else if matches!(regs_truthy[i], SymVal::Arg(a) if a == arg)
                            && let SymVal::Literal(ref default) = regs_falsy[i]
                        {
                            regs[i] = SymVal::ArgOrDefault {
                                arg,
                                default: default.clone(),
                                branch_id,
                            };
                            produced_arg_or_default = true;
                        } else {
                            regs[i] = SymVal::Unknown;
                        }
                    }

                    if !produced_arg_or_default {
                        return None;
                    }
                    branch_deltas.push(Some(truthy_delta));
                    base_executed += 1 + falsy_count;
                    pc = join_pc;
                }
                Step::Jump(_) => return None,
                Step::Write { object, value, ic } => {
                    if !matches!(regs[object], SymVal::Receiver) {
                        return None;
                    }
                    let direct_val = match &regs[value] {
                        SymVal::Undefined => DirectValue::Literal(JsValue::undefined()),
                        SymVal::Literal(v) => DirectValue::Literal(v.clone()),
                        SymVal::Arg(index) => DirectValue::Arg(*index),
                        SymVal::ArgOrDefault {
                            arg,
                            default,
                            branch_id,
                        } => {
                            let truthy_delta = branch_deltas[*branch_id].take().unwrap_or(0);
                            DirectValue::ArgOrDefault {
                                arg: *arg,
                                default: default.clone(),
                                truthy_delta,
                            }
                        }
                        SymVal::Unknown | SymVal::Receiver | SymVal::NotArg(_) => return None,
                    };
                    writes.push(DirectWrite {
                        value: direct_val,
                        ic,
                    });
                    base_executed += 1;
                    pc += 1;
                }
                Step::CheckReturn => {
                    base_executed += 1;
                    pc += 1;
                }
                Step::Return => {
                    base_executed += 1;
                    // Every branch delta must have been accounted for on a write so `executed`
                    // matches the canonical VM instruction count identically.
                    if writes.is_empty()
                        || writes.len() > WRITE_LIMIT
                        || branch_deltas.iter().any(Option::is_some)
                    {
                        return None;
                    }
                    let base_executed = u8::try_from(base_executed).ok()?;
                    return Some(DirectPlan {
                        writes: writes.into_boxed_slice(),
                        base_executed,
                    });
                }
            }
        }
        None
    }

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
        if !(1..=WRITE_LIMIT).contains(&writes) {
            return None;
        }
        if let Some(direct) = Self::try_compile_direct(&steps) {
            return Some(Self(InitializerPlan::Direct(direct)));
        }
        Some(Self(InitializerPlan::Steps(steps.into_boxed_slice())))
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
        if !object.extensible() || !object.properties().storage.is_empty() {
            return None;
        }

        let undefined = JsValue::undefined();
        match &self.0 {
            InitializerPlan::Direct(plan) => {
                let mut shape = None;
                let mut executed = plan.base_executed;
                let mut writes = ArrayVec::<&JsValue, WRITE_LIMIT>::new();
                for write in &plan.writes {
                    let current = shape.as_ref().unwrap_or_else(|| object.shape());
                    shape = Some(code.ic[write.ic].addition_shape(current)?);
                    let value = match &write.value {
                        DirectValue::Literal(lit) => lit,
                        DirectValue::Arg(index) => args.get(*index).unwrap_or(&undefined),
                        DirectValue::ArgOrDefault {
                            arg,
                            default,
                            truthy_delta,
                        } => {
                            let candidate = args.get(*arg).unwrap_or(&undefined);
                            if candidate.to_boolean() {
                                executed = executed.wrapping_add_signed(*truthy_delta);
                                candidate
                            } else {
                                default
                            }
                        }
                    };
                    writes.push(value);
                }
                let properties = object.properties_mut();
                properties.storage.init_empty_from_slice_cloned(&writes);
                if let Some(shape) = shape {
                    properties.set_shape(shape);
                } else {
                    properties.sync_inline_storage_bit();
                }
                Some(executed)
            }
            InitializerPlan::Steps(steps) => {
                let mut pc = 0;
                let mut executed = 0u8;
                let mut shape = None;
                let yes = JsValue::from(true);
                let no = JsValue::from(false);
                let mut writes = ArrayVec::<_, WRITE_LIMIT>::new();
                let mut locals = [&undefined; REGISTER_LIMIT];
                while let Some(step) = steps.get(pc) {
                    pc += 1;
                    // Every step is one canonical instruction.
                    executed += 1;
                    match *step {
                        Step::Receiver(dst) => locals[dst] = receiver,
                        Step::Argument(dst, index) => {
                            locals[dst] = args.get(index).unwrap_or(&undefined);
                        }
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
                        Step::Write {
                            object: obj,
                            value,
                            ic,
                        } => {
                            if !std::ptr::eq(locals[obj], receiver) {
                                return None;
                            }
                            let current = shape.as_ref().unwrap_or_else(|| object.shape());
                            shape = Some(code.ic[ic].addition_shape(current)?);
                            writes.push(locals[value]);
                        }
                        Step::CheckReturn => {}
                        Step::Return => {
                            // No guarded operation has changed the receiver. An exit
                            // before here leaves every assignment to the ordinary VM.
                            let properties = object.properties_mut();
                            properties.storage.init_empty_from_slice_cloned(&writes);
                            if let Some(shape) = shape {
                                properties.set_shape(shape);
                            } else {
                                properties.sync_inline_storage_bit();
                            }
                            return Some(executed);
                        }
                    }
                }
                None
            }
        }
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

    #[test]
    fn forwarded_initializer_handles_negated_default_branches() {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        eval(
            &mut context,
            indoc! {r#"
                function Color() { this.initialize.apply(this, arguments); }
                Color.prototype = {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    initialize(r, g, b) {
                        if (!r) r = 0.0;
                        if (!g) g = 0.0;
                        if (!b) b = 0.0;
                        this.red = r;
                        this.green = g;
                        this.blue = b;
                    },
                };
                const seed = new Color(1, 2, 3);
            "#},
        );
        let before = context.vm.forwarded_initializer_calls;
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    const a = new Color(0.25, 0.5, 0.75);
                    const b = new Color(-0, undefined, "");
                    const c = new Color(NaN, null, false);
                    [
                        a.red, a.green, a.blue,
                        Object.is(b.red, 0), b.green, b.blue,
                        c.red, c.green, c.blue,
                        Object.keys(b).join(",")
                    ].join("|")
                "#},
            ),
            js_string!("0.25|0.5|0.75|true|0|0|0|0|0|red,green,blue").into()
        );
        assert!(
            context.vm.forwarded_initializer_calls >= before + 3,
            "expected DirectPlan fast path for negated default branches"
        );
    }
}

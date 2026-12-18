//! Guarded interpreter execution of short method bodies.

use crate::builtins::typed_array::typed_array_get_index;
use crate::{
    Context, JsValue,
    builtins::function::{OrdinaryFunction, ThisMode},
    object::{ErasedObject, shape::slot::SlotAttributes},
    vm::CodeBlock,
};

use super::{Bytecode, Instruction, InstructionIterator};

pub(super) const BYTECODE_LIMIT: usize = 240;
pub(super) const REGISTER_LIMIT: usize = 12;
pub(super) const INSTRUCTION_LIMIT: usize = 32;
const SLOT_GROUP_LIMIT: usize = INSTRUCTION_LIMIT / 4;

#[derive(Clone, Copy, Debug)]
pub(super) enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
    And,
    Or,
    Xor,
    Eq,
    NotEq,
    StrictEq,
    StrictNotEq,
    Gt,
    Ge,
    Lt,
    Le,
}

impl Arithmetic {
    pub(super) fn execute(self, lhs: &JsValue, rhs: &JsValue) -> Option<JsValue> {
        Some(match self {
            Self::Add => lhs.add_fast(rhs)?,
            Self::Sub => lhs.sub_fast(rhs)?,
            Self::Mul => lhs.mul_fast(rhs)?,
            Self::Div => lhs.div_fast(rhs)?,
            Self::And => lhs.bitand_fast(rhs)?,
            Self::Or => lhs.bitor_fast(rhs)?,
            Self::Xor => lhs.bitxor_fast(rhs)?,
            Self::Eq => lhs.equals_fast(rhs)?,
            Self::NotEq => lhs.not_equals_fast(rhs)?,
            Self::StrictEq => lhs.strict_equals(rhs).into(),
            Self::StrictNotEq => (!lhs.strict_equals(rhs)).into(),
            Self::Gt => lhs.gt_fast(rhs)?.into(),
            Self::Ge => lhs.ge_fast(rhs)?.into(),
            Self::Lt => lhs.lt_fast(rhs)?.into(),
            Self::Le => lhs.le_fast(rhs)?.into(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Receiver(usize),
    Argument(usize, usize),
    Copy(usize, usize),
    Integer(usize, i32),
    Number(usize, f64),
    Boolean(usize, bool),
    Null(usize),
    Undefined(usize),
    Read(usize, usize, usize, bool),
    ReadReceiver {
        dst: usize,
        receiver: usize,
        ic: usize,
        group: Option<usize>,
    },
    Index(usize, usize, usize, usize),
    Global(usize, usize),
    Binary(usize, Arithmetic, usize, usize),
    Not(usize),
    Branch(usize, bool, usize),
    Jump(usize),
    Result(usize),
    ReturnRegister(usize),
    Return,
    Nop,
}

#[derive(Clone, Debug)]
pub(super) struct ShortMethod {
    steps: Box<[Step]>,
    reads_global: bool,
}

#[derive(Clone)]
pub(super) enum Local<'a> {
    Undefined,
    Borrowed(&'a JsValue),
    Owned(JsValue),
}

impl Local<'_> {
    #[inline]
    pub(super) fn value<'a>(&'a self, undefined: &'a JsValue) -> &'a JsValue {
        match self {
            Self::Undefined => undefined,
            Self::Borrowed(value) => value,
            Self::Owned(value) => value,
        }
    }
}

impl ShortMethod {
    fn parse(code: &CodeBlock) -> Option<Self> {
        use Arithmetic as A;

        if code.register_count as usize > REGISTER_LIMIT
            || !code.is_ordinary()
            || code.is_class_constructor()
            || code.has_function_scope()
            || code.has_binding_identifier()
            || code.this_mode == ThisMode::Lexical
            || !code.handlers.is_empty()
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
        let mut reads_global = false;
        let mut reads_this = false;
        for (pc, _, instruction) in &instructions {
            let jump = |address: super::Address| {
                let target = address.as_u32() as usize;
                if target <= *pc {
                    return None;
                }
                instructions
                    .binary_search_by_key(&target, |(pc, _, _)| *pc)
                    .ok()
            };
            let binary = |a,
                          dst: super::RegisterOperand,
                          lhs: super::RegisterOperand,
                          rhs: super::RegisterOperand| {
                Step::Binary(dst.into(), a, lhs.into(), rhs.into())
            };
            let step = match *instruction {
                Instruction::This { dst } => {
                    reads_this = true;
                    Step::Receiver(dst.into())
                }
                Instruction::GetArgument { dst, index } => Step::Argument(dst.into(), index.into()),
                Instruction::Move { dst, src } => Step::Copy(dst.into(), src.into()),
                Instruction::StoreZero { dst } => Step::Integer(dst.into(), 0),
                Instruction::StoreOne { dst } => Step::Integer(dst.into(), 1),
                Instruction::StoreInt8 { dst, value } => Step::Integer(dst.into(), value.into()),
                Instruction::StoreInt16 { dst, value } => Step::Integer(dst.into(), value.into()),
                Instruction::StoreInt32 { dst, value } => Step::Integer(dst.into(), value),
                Instruction::StoreFloat { dst, value } => Step::Number(dst.into(), value.into()),
                Instruction::StoreDouble { dst, value } => Step::Number(dst.into(), value),
                Instruction::StoreTrue { dst } => Step::Boolean(dst.into(), true),
                Instruction::StoreFalse { dst } => Step::Boolean(dst.into(), false),
                Instruction::StoreNull { dst } => Step::Null(dst.into()),
                Instruction::StoreUndefined { dst } => Step::Undefined(dst.into()),
                Instruction::GetPropertyByName {
                    dst,
                    value,
                    ic_index,
                } => Step::Read(dst.into(), value.into(), ic_index.into(), false),
                Instruction::GetLengthProperty {
                    dst,
                    value,
                    ic_index,
                } => Step::Read(dst.into(), value.into(), ic_index.into(), true),
                Instruction::GetPropertyByValue {
                    dst,
                    object,
                    key,
                    ic_index,
                    ..
                } => Step::Index(dst.into(), object.into(), key.into(), ic_index.into()),
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } if code.bindings[usize::from(binding_index)].is_global() => {
                    reads_global = true;
                    Step::Global(dst.into(), ic_index.into())
                }
                Instruction::Add { dst, lhs, rhs } => binary(A::Add, dst, lhs, rhs),
                Instruction::Sub { dst, lhs, rhs } => binary(A::Sub, dst, lhs, rhs),
                Instruction::Mul { dst, lhs, rhs } => binary(A::Mul, dst, lhs, rhs),
                Instruction::Div { dst, lhs, rhs } => binary(A::Div, dst, lhs, rhs),
                Instruction::BitAnd { dst, lhs, rhs } => binary(A::And, dst, lhs, rhs),
                Instruction::BitOr { dst, lhs, rhs } => binary(A::Or, dst, lhs, rhs),
                Instruction::BitXor { dst, lhs, rhs } => binary(A::Xor, dst, lhs, rhs),
                Instruction::Eq { dst, lhs, rhs } => binary(A::Eq, dst, lhs, rhs),
                Instruction::NotEq { dst, lhs, rhs } => binary(A::NotEq, dst, lhs, rhs),
                Instruction::StrictEq { dst, lhs, rhs } => binary(A::StrictEq, dst, lhs, rhs),
                Instruction::StrictNotEq { dst, lhs, rhs } => binary(A::StrictNotEq, dst, lhs, rhs),
                Instruction::GreaterThan { dst, lhs, rhs } => binary(A::Gt, dst, lhs, rhs),
                Instruction::GreaterThanOrEq { dst, lhs, rhs } => binary(A::Ge, dst, lhs, rhs),
                Instruction::LessThan { dst, lhs, rhs } => binary(A::Lt, dst, lhs, rhs),
                Instruction::LessThanOrEq { dst, lhs, rhs } => binary(A::Le, dst, lhs, rhs),
                Instruction::LogicalNot { value } => Step::Not(value.into()),
                Instruction::JumpIfTrue { address, value }
                | Instruction::LogicalOr { address, value } => {
                    Step::Branch(value.into(), true, jump(address)?)
                }
                Instruction::JumpIfFalse { address, value }
                | Instruction::LogicalAnd { address, value } => {
                    Step::Branch(value.into(), false, jump(address)?)
                }
                Instruction::Jump { address } => Step::Jump(jump(address)?),
                Instruction::SetAccumulator { src } => Step::Result(src.into()),
                Instruction::CheckReturn => Step::Nop,
                Instruction::Return => Step::Return,
                _ => return None,
            };
            steps.push(step);
        }

        // Fuse a receiver load with its adjacent read when control cannot
        // enter the read directly. The receiver register remains available.
        let mut branch_targets = [false; INSTRUCTION_LIMIT];
        for step in &steps {
            if let Step::Branch(_, _, target) | Step::Jump(target) = *step {
                branch_targets[target] = true;
            }
        }
        for index in 1..steps.len() {
            if !branch_targets[index]
                && let (Step::Receiver(receiver), Step::Read(dst, src, ic, false)) =
                    (steps[index - 1], steps[index])
                && receiver == src
            {
                steps[index - 1] = Step::ReadReceiver {
                    dst,
                    receiver,
                    ic,
                    group: None,
                };
                steps[index] = Step::Nop;
            }
        }
        // Calls can share an own-slot guard for repeated reads of the same
        // key while the receiver remains immutably borrowed.
        let mut next_group = 0;
        for index in 0..steps.len() {
            let Step::ReadReceiver {
                ic, group: None, ..
            } = steps[index]
            else {
                continue;
            };
            let mut matched = false;
            for later in &mut steps[index + 1..] {
                if let Step::ReadReceiver {
                    ic: other_ic,
                    group: group @ None,
                    ..
                } = later
                    && code.ic[ic].name == code.ic[*other_ic].name
                {
                    *group = Some(next_group);
                    matched = true;
                }
            }
            if matched {
                let Step::ReadReceiver { group, .. } = &mut steps[index] else {
                    unreachable!()
                };
                *group = Some(next_group);
                next_group += 1;
            }
        }

        for index in 0..steps.len().saturating_sub(2) {
            if let [Step::Result(src), Step::Nop, Step::Return] = steps[index..index + 3] {
                steps[index] = Step::ReturnRegister(src);
            }
        }

        reads_this.then(|| Self {
            steps: steps.into_boxed_slice(),
            reads_global,
        })
    }

    /// Runs the body without changing any state. Returns the result and the
    /// number of canonical instructions the call replaces, or `None` when a
    /// guard fails and the call must run as an ordinary frame.
    pub(super) fn execute(
        &self,
        code: &CodeBlock,
        function: &OrdinaryFunction,
        argument_count: usize,
        context: &Context,
        receiver: &JsValue,
        receiver_object: &ErasedObject,
    ) -> Option<(JsValue, u8)> {
        let global = if self.reads_global {
            let realm = function.realm();
            let env = function
                .environments
                .current_declarative_ref(realm.environment())?;
            if realm.environment().poisoned()
                || env.with()
                || env.poisoned()
                || !realm.global_object().uses_ordinary_property_reads()
            {
                return None;
            }
            Some(realm.global_object().borrow())
        } else {
            None
        };
        let mut slots = [None; SLOT_GROUP_LIMIT];
        let undefined = JsValue::undefined();
        let mut locals: [Local<'_>; REGISTER_LIMIT] = std::array::from_fn(|_| Local::Undefined);
        let mut pc = 0;
        let mut executed = 0u8;
        let mut result = Local::Undefined;
        while let Some(step) = self.steps.get(pc) {
            pc += 1;
            // Every step is one canonical instruction. A fused step counts
            // the instructions it absorbed below.
            executed += 1;
            let (dst, value) =
                match *step {
                    Step::Receiver(dst) => (dst, Local::Borrowed(receiver)),
                    Step::Argument(dst, index) => (
                        dst,
                        context
                            .vm
                            .stack
                            .calling_convention_get_argument(argument_count, index)
                            .map_or(Local::Undefined, Local::Borrowed),
                    ),
                    Step::Copy(dst, src) => (dst, locals[src].clone()),
                    Step::Integer(dst, value) => (dst, Local::Owned(value.into())),
                    Step::Number(dst, value) => (dst, Local::Owned(value.into())),
                    Step::Boolean(dst, value) => (dst, Local::Owned(value.into())),
                    Step::Null(dst) => (dst, Local::Owned(JsValue::null())),
                    Step::Undefined(dst) => (dst, Local::Undefined),

                    Step::ReadReceiver {
                        dst,
                        receiver: local,
                        ic,
                        group,
                    } => {
                        let cache = &code.ic[ic];
                        let loaded = if let Some(group) = group {
                            let slot = &mut slots[group];
                            if slot.is_none() {
                                *slot = cache
                                    .get(receiver_object.shape())
                                    .filter(|entry| {
                                        !entry.attributes.contains(SlotAttributes::PROTOTYPE)
                                            && !entry.attributes.is_accessor_descriptor()
                                    })
                                    .map(|entry| entry.index as usize);
                            }
                            if let Some(index) = *slot {
                                receiver_object.properties().storage.get(index).cloned()?
                            } else {
                                cache.read_data(receiver_object)?
                            }
                        } else {
                            cache.read_data(receiver_object)?
                        };
                        locals[local] = Local::Borrowed(receiver);
                        // The read that follows the receiver load.
                        pc += 1;
                        executed += 1;
                        (dst, Local::Owned(loaded))
                    }
                    Step::Read(dst, src, ic, length) => {
                        let value = locals[src].value(&undefined);
                        let object = value.as_object_borrowed()?;
                        let loaded = if std::ptr::eq(value, receiver) {
                            if length && object.is_array() {
                                receiver_object.properties().storage[0].clone()
                            } else {
                                code.ic[ic].read_data(receiver_object)?
                            }
                        } else if length && object.is_array() {
                            object.borrow().properties().storage[0].clone()
                        } else if object.uses_ordinary_named_reads() {
                            code.ic[ic].read_data(&object.borrow())?
                        } else {
                            return None;
                        };
                        (dst, Local::Owned(loaded))
                    }
                    Step::Index(dst, src, index, ic) => {
                        let index =
                            u32::try_from(locals[index].value(&undefined).as_integer32()?).ok()?;
                        let object = locals[src].value(&undefined).as_object_borrowed()?;
                        let loaded = if object.is_array() {
                            if context.collects_jit_feedback()
                                && code.element_ic[ic].indexed_kind().is_none()
                            {
                                return None;
                            }
                            object
                                .borrow()
                                .properties()
                                .get_indexed_data_property(index)?
                        } else {
                            typed_array_get_index(&object, index)?
                        };
                        (dst, Local::Owned(loaded))
                    }
                    Step::Global(dst, ic) => {
                        if function.realm().is_global_lex_shadowed(&code.ic[ic].name) {
                            return None;
                        }
                        (dst, Local::Owned(code.ic[ic].read_data(global.as_ref()?)?))
                    }
                    Step::Binary(dst, operation, lhs, rhs) => (
                        dst,
                        Local::Owned(operation.execute(
                            locals[lhs].value(&undefined),
                            locals[rhs].value(&undefined),
                        )?),
                    ),
                    Step::Not(dst) => (
                        dst,
                        Local::Owned((!locals[dst].value(&undefined).to_boolean()).into()),
                    ),
                    Step::Branch(src, expected, target) => {
                        if locals[src].value(&undefined).to_boolean() == expected {
                            pc = target;
                        }
                        continue;
                    }
                    Step::Jump(target) => {
                        pc = target;
                        continue;
                    }
                    Step::Result(index) => {
                        result = locals[index].clone();
                        continue;
                    }
                    Step::ReturnRegister(index) => {
                        // This step stands for the result transfer, the
                        // return check and the return.
                        return Some((locals[index].value(&undefined).clone(), executed + 2));
                    }
                    Step::Return => {
                        let value = match result {
                            Local::Owned(value) => value,
                            Local::Borrowed(value) => value.clone(),
                            Local::Undefined => undefined,
                        };
                        return Some((value, executed));
                    }
                    Step::Nop => continue,
                };
            locals[dst] = value;
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(super) enum Plan {
    Body(ShortMethod),
    Forward(super::forward_calls::ForwardCall),
    Apply(super::apply_forward::ApplyForward),
    Initializer(super::initializer::Initializer),
}

impl Plan {
    pub(super) fn parse(code: &CodeBlock) -> Option<Box<Self>> {
        ShortMethod::parse(code)
            .map(|body| Box::new(Self::Body(body)))
            .or_else(|| {
                super::forward_calls::ForwardCall::parse(code)
                    .map(|call| Box::new(Self::Forward(call)))
            })
            .or_else(|| {
                super::initializer::Initializer::compile(code)
                    .map(|plan| Box::new(Self::Initializer(plan)))
            })
    }
}

impl Bytecode {
    fn short_method(&self, code: &CodeBlock) -> Option<&Plan> {
        self.short_method
            .get_or_init(|| Plan::parse(code))
            .as_deref()
    }

    /// Whether calls to this code can use a short method plan.
    pub(crate) fn has_short_method(&self, code: &CodeBlock) -> bool {
        self.canonical_bytes().len() <= BYTECODE_LIMIT && self.short_method(code).is_some()
    }
}

pub(super) struct Invocation<'a> {
    pub(super) plan: &'a Plan,
    pub(super) code: &'a CodeBlock,
    pub(super) receiver: &'a JsValue,
    pub(super) object: crate::value::JsObjectBorrow<'a>,
}

pub(super) fn invocation<'a>(
    function: &'a OrdinaryFunction,
    count: usize,
    context: &'a Context,
) -> Option<Invocation<'a>> {
    let code = function.compiled_codeblock()?;
    if code.bytecode.canonical_bytes().len() > BYTECODE_LIMIT {
        return None;
    }
    let receiver = context.vm.stack.calling_convention_get_this(count);
    let object = receiver.as_object_borrowed()?;
    let plan = code.bytecode.short_method(code)?;
    if !object.uses_ordinary_named_reads()
        || context.observes_interpreter_instructions()
        || cfg!(feature = "arith-instrument")
    {
        return None;
    }
    Some(Invocation {
        plan,
        code,
        receiver,
        object,
    })
}

#[cfg(all(test, not(feature = "arith-instrument")))]
mod tests {
    use indoc::indoc;

    use crate::{Context, JsValue, Source, js_string};

    fn interpreter() -> Context {
        let mut context = crate::interpreter();
        context.set_lazy_functions(true);
        context
    }

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("test script evaluates")
    }

    #[test]
    fn shared_own_slots_fall_back_for_accessors_and_proxies() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
            function sum(other) {
                return this.x + other.x + this.x;
            }
            const receiver = { x: 2, sum };
            const other = { x: 5, sum };
        "#},
        );
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "receiver.sum(other)"), JsValue::new(9));
        }
        let hits = context.vm.short_method_calls;
        assert!(hits > 0);

        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            let effects = [];
            Object.defineProperty(other, "x", {
                configurable: true,
                get() { effects.push("other"); return 5; },
            });
            Object.defineProperty(receiver, "x", {
                get() { effects.push("this"); return effects.length; },
            });
            const proxy = new Proxy(receiver, {
                get(target, key, self) {
                    effects.push(key);
                    return Reflect.get(target, key, self);
                },
            });
            [
                receiver.sum(other), effects.join(" "),
                (effects = [], proxy.sum(other)), effects.join(" "),
            ].join("|")
        "#}
            ),
            JsValue::from(js_string!("9|this other this|14|sum x this other x this"))
        );
        assert_eq!(context.vm.short_method_calls, hits);
    }

    #[test]
    fn indexed_reads_and_arithmetic_fall_back_before_user_code() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
            const source = {
                values: [3, 4],
                sum(index) {
                    return this.values[index] + this.values.length;
                },
            };
        "#},
        );
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "source.sum(0)"), JsValue::new(5));
        }
        let hits = context.vm.short_method_calls;
        assert!(hits > 0);

        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
            delete source.values[0];
            Object.setPrototypeOf(source.values, { 0: 10 });
            const inherited = source.sum(0);

            let conversions = 0;
            const marker = {};
            source.values[0] = { valueOf() { ++conversions; throw marker; } };
            let exactError = false;
            try {
                source.sum(0);
            } catch (error) {
                exactError = error === marker;
            }
            [inherited, exactError, conversions].join("|")
        "#}
            ),
            JsValue::from(js_string!("12|true|1"))
        );
        assert_eq!(context.vm.short_method_calls, hits);
    }

    #[test]
    fn short_calls_preserve_metering_and_stack_limits() {
        let mut context = interpreter();
        eval(
            &mut context,
            "var bias = 2; const o = { x: 9, read() { return this.x + bias; } };",
        );
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "o.read()"), JsValue::new(11));
        }
        let hits = context.vm.short_method_calls;
        assert!(hits > 0);

        context.set_instruction_budget(1_000);
        assert_eq!(eval(&mut context, "o.read()"), JsValue::new(11));
        let hits = hits + 1;
        assert_eq!(context.vm.short_method_calls, hits);
        context.clear_instruction_budget();
        context.runtime_limits_mut().set_recursion_limit(1);
        assert_eq!(
            eval(
                &mut context,
                "try { o.read(); false } catch (error) { error.name === \"RangeError\" }"
            ),
            JsValue::new(true),
        );
        assert_eq!(context.vm.short_method_calls, hits);
    }

    #[test]
    fn branching_short_call_falls_back_for_a_global_accessor() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
                globalThis.bias = 2;
                const o = { x: 2, read() { return this.x === bias ? this.x : 7; } };
            "#},
        );
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "o.read()"), JsValue::new(2));
        }
        let hits = context.vm.short_method_calls;
        assert!(hits > 0);

        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    let gets = 0;
                    Object.defineProperty(globalThis, "bias", {
                        get() { ++gets; return 3; },
                    });
                    [o.read(), gets].join("|")
                "#},
            ),
            JsValue::from(js_string!("7|1")),
        );
        assert_eq!(context.vm.short_method_calls, hits);
    }

    const METHODS: &str = indoc! {r#"
        globalThis.bias = 2;
        const point = {
            x: 3,
            y: 4,
            list: [5, 6, 7],
            norm(scale) { return this.x * this.x + this.y * this.y + scale; },
            pick(flag) { return flag ? this.x : this.y; },
            nested(a, b) {
                if (a > b) { return a - b; }
                return this.list[1] + bias;
            },
            twice() { return this.x + this.x; },
            nothing() { },
            forward(a, b) { return this.norm(a + b); },
            forwardGlobal(a) { return point.pick(a); },
        };
        function drive(n) {
            let out = 0;
            for (let i = 0; i < n; i++) {
                out += point.norm(i) + point.pick(i & 1) + point.nested(i, 3);
                out += point.twice() + point.forward(i, 1) + point.forwardGlobal(i);
                out += point.nothing() === undefined ? 1 : 0;
            }
            return out;
        }
    "#};

    #[test]
    fn metered_short_methods_run_without_frames() {
        let mut context = interpreter();
        eval(&mut context, METHODS);
        context.set_instruction_budget(1_000_000);
        context.replace_execution_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        eval(&mut context, "drive(10)");
        assert!(context.vm.short_method_calls > 20);
        assert!(context.vm.prepared_forward_calls > 5);
    }

    #[test]
    fn short_methods_stop_at_the_canonical_instruction_under_metering() {
        super::super::metering_tests::assert_fused_matches_canonical(METHODS, "drive(4)");
    }

    #[test]
    fn short_methods_that_miss_their_guards_keep_canonical_accounting() {
        super::super::metering_tests::assert_fused_matches_canonical(
            indoc! {r#"
                const plain = { x: 3, get y() { return 4; }, norm() { return this.x + this.y; } };
                const proxied = new Proxy({ x: 1, y: 2, norm: plain.norm }, {});
                function drive() {
                    let out = 0;
                    plain.x = 3;
                    for (let i = 0; i < 3; i++) {
                        out += plain.norm() + proxied.norm();
                        plain.x = i % 2 ? "a" : i;
                        out += String(plain.norm()).length;
                    }
                    return out;
                }
            "#},
            "drive()",
        );
    }
}

//! Guarded operands for a single terminal call on an ordinary frame.

use arrayvec::ArrayVec;

use super::{
    Instruction, InstructionIterator,
    short_methods::{Arithmetic, Local},
};
use crate::{
    Context, JsValue,
    builtins::function::{OrdinaryFunction, ThisMode},
    object::ErasedObject,
    vm::CodeBlock,
};

const REGISTER_LIMIT: usize = 12;
const NODE_LIMIT: usize = 24;
const OPERAND_LIMIT: usize = 6;

#[derive(Clone, Copy, Debug)]
enum Node {
    Undefined,
    Receiver,
    Argument(usize),
    Integer(i32),
    Number(f64),
    Global(usize),
    Property(usize, usize),
    Binary(Arithmetic, usize, usize),
}

#[derive(Clone, Debug)]
pub(super) struct ForwardCall {
    nodes: Box<[Node]>,
    operands: Box<[(usize, bool)]>,
    direct: Option<Box<DirectForward>>,
    pc: u32,
    /// The canonical instructions that run before the terminal call.
    skipped: u8,
}

#[derive(Clone, Debug)]
struct DirectForward {
    base: Option<usize>,
    method: usize,
    arguments: Box<[Option<usize>]>,
}

impl DirectForward {
    fn parse(nodes: &[Node], operands: &[usize]) -> Option<Box<Self>> {
        let receiver = operands[0];
        let target = operands[1];
        let Node::Property(source, method) = nodes[target] else {
            return None;
        };
        if source != receiver {
            return None;
        }
        let base = if receiver == 1 {
            None
        } else if let Node::Property(1, index) = nodes[receiver] {
            Some(index)
        } else {
            return None;
        };
        if nodes.iter().enumerate().any(|(index, node)| {
            !matches!(node, Node::Undefined | Node::Receiver | Node::Argument(_))
                && index != receiver
                && index != target
        }) {
            return None;
        }
        let arguments = operands[2..]
            .iter()
            .map(|&source| match nodes[source] {
                Node::Undefined => Some(None),
                Node::Argument(index) => Some(Some(index)),
                _ => None,
            })
            .collect::<Option<Box<[_]>>>()?;
        Some(Box::new(Self {
            base,
            method,
            arguments,
        }))
    }

    fn prepare(
        &self,
        code: &CodeBlock,
        count: usize,
        context: &Context,
        receiver: &JsValue,
        receiver_object: &ErasedObject,
    ) -> Option<ArrayVec<JsValue, OPERAND_LIMIT>> {
        let (base, method) = if let Some(index) = self.base {
            let value = code.ic[index].read_data(receiver_object)?;
            let object = value.as_object_borrowed()?;
            if !object.uses_ordinary_named_reads() {
                return None;
            }
            let method = {
                let object = object.try_borrow().ok()?;
                code.ic[self.method].read_data(&object)?
            };
            (value, method)
        } else {
            (
                receiver.clone(),
                code.ic[self.method].read_data(receiver_object)?,
            )
        };
        let mut values = ArrayVec::new();
        values.push(base);
        values.push(method);
        for &index in &self.arguments {
            values.push(
                index
                    .and_then(|index| {
                        context
                            .vm
                            .stack
                            .calling_convention_get_argument(count, index)
                    })
                    .cloned()
                    .unwrap_or_else(JsValue::undefined),
            );
        }
        Some(values)
    }
}

pub(super) struct PreparedCall {
    values: ArrayVec<JsValue, OPERAND_LIMIT>,
    pc: u32,
}

impl PreparedCall {
    pub(super) fn install(self, context: &mut Context) {
        context.vm.frame_mut().pc = self.pc;
        context.vm.stack.stack.extend(self.values);
    }
}

impl ForwardCall {
    /// The number of canonical instructions that a prepared call skips.
    pub(super) const fn skipped_instructions(&self) -> u8 {
        self.skipped
    }

    pub(super) fn parse(code: &CodeBlock) -> Option<Self> {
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
        let mut nodes = vec![Node::Undefined, Node::Receiver];
        let mut registers = [0usize; REGISTER_LIMIT];
        let mut operands = Vec::new();
        let mut iter = InstructionIterator::new(&code.bytecode);
        let mut skipped = 0usize;
        while let Some((pc, _, instruction)) = iter.next() {
            let before = skipped;
            skipped += 1;
            let binary = |dst, lhs: super::RegisterOperand, rhs: super::RegisterOperand, op| {
                (
                    dst,
                    Node::Binary(op, registers[usize::from(lhs)], registers[usize::from(rhs)]),
                )
            };
            let (dst, node) = match instruction {
                Instruction::This { dst } => {
                    registers[usize::from(dst)] = 1;
                    continue;
                }
                Instruction::Move { dst, src } => {
                    registers[usize::from(dst)] = registers[usize::from(src)];
                    continue;
                }
                Instruction::PushFromRegister { src } => {
                    if operands.len() == OPERAND_LIMIT {
                        return None;
                    }
                    operands.push(registers[usize::from(src)]);
                    continue;
                }
                Instruction::Call { argument_count }
                | Instruction::CallTail { argument_count }
                | Instruction::New { argument_count } => {
                    let direct = if matches!(
                        instruction,
                        Instruction::Call { .. } | Instruction::CallTail { .. }
                    ) && operands.len() >= 2
                    {
                        DirectForward::parse(&nodes, &operands)
                    } else {
                        None
                    };
                    if operands.len() != usize::from(argument_count) + 2 {
                        return None;
                    }
                    // Only the result transfer and return can follow the
                    // invocation. No prefix register is needed across it.
                    let Some((_, _, Instruction::PopIntoRegister { dst })) = iter.next() else {
                        return None;
                    };
                    let Some((_, _, Instruction::SetAccumulator { src })) = iter.next() else {
                        return None;
                    };
                    if u32::from(dst) != u32::from(src)
                        || !matches!(iter.next(), Some((_, _, Instruction::CheckReturn)))
                        || !matches!(iter.next(), Some((_, _, Instruction::Return)))
                    {
                        return None;
                    }
                    return Some(Self {
                        nodes: nodes.into_boxed_slice(),
                        operands: operands
                            .iter()
                            .enumerate()
                            .map(|(index, &source)| {
                                (source, !operands[index + 1..].contains(&source))
                            })
                            .collect(),
                        direct,
                        pc: pc as u32,
                        skipped: u8::try_from(before).ok()?,
                    });
                }
                Instruction::GetArgument { dst, index } => (dst, Node::Argument(index.into())),
                Instruction::StoreZero { dst } => (dst, Node::Integer(0)),
                Instruction::StoreOne { dst } => (dst, Node::Integer(1)),
                Instruction::StoreInt8 { dst, value } => (dst, Node::Integer(value.into())),
                Instruction::StoreInt16 { dst, value } => (dst, Node::Integer(value.into())),
                Instruction::StoreInt32 { dst, value } => (dst, Node::Integer(value)),
                Instruction::StoreFloat { dst, value } => (dst, Node::Number(value.into())),
                Instruction::StoreDouble { dst, value } => (dst, Node::Number(value)),
                Instruction::StoreUndefined { dst } => (dst, Node::Undefined),
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } if code.bindings[usize::from(binding_index)].is_global() => {
                    (dst, Node::Global(ic_index.into()))
                }
                Instruction::GetPropertyByName {
                    dst,
                    value,
                    ic_index,
                } => {
                    let src = registers[usize::from(value)];
                    let ic = usize::from(ic_index);
                    if let Some(reused) = nodes.iter().position(|node| {
                        matches!(*node, Node::Property(base, previous) if base == src && code.ic[ic].name == code.ic[previous].name)
                    }) {
                        registers[usize::from(dst)] = reused;
                        continue;
                    }
                    (dst, Node::Property(src, ic))
                }
                Instruction::Add { dst, lhs, rhs } => binary(dst, lhs, rhs, Arithmetic::Add),
                Instruction::Sub { dst, lhs, rhs } => binary(dst, lhs, rhs, Arithmetic::Sub),
                Instruction::Mul { dst, lhs, rhs } => binary(dst, lhs, rhs, Arithmetic::Mul),
                Instruction::Div { dst, lhs, rhs } => binary(dst, lhs, rhs, Arithmetic::Div),
                _ => return None,
            };
            if nodes.len() == NODE_LIMIT {
                return None;
            }
            registers[usize::from(dst)] = nodes.len();
            nodes.push(node);
        }
        None
    }

    pub(super) fn prepare(
        &self,
        code: &CodeBlock,
        function: &OrdinaryFunction,
        argument_count: usize,
        context: &Context,
        receiver: &JsValue,
        receiver_object: &ErasedObject,
    ) -> Option<PreparedCall> {
        if let Some(direct) = &self.direct {
            let values =
                direct.prepare(code, argument_count, context, receiver, receiver_object)?;
            return Some(PreparedCall {
                values,
                pc: self.pc,
            });
        }
        let undefined = JsValue::undefined();
        let mut evaluated = ArrayVec::<Local<'_>, NODE_LIMIT>::new();
        for node in self.nodes.iter().copied() {
            let operand = match node {
                Node::Undefined => Local::Undefined,
                Node::Receiver => Local::Borrowed(receiver),
                Node::Argument(index) => context
                    .vm
                    .stack
                    .calling_convention_get_argument(argument_count, index)
                    .map_or(Local::Undefined, Local::Borrowed),
                Node::Integer(value) => Local::Owned(value.into()),
                Node::Number(value) => Local::Owned(value.into()),
                Node::Global(ic) => {
                    let realm = function.realm();
                    let env = function
                        .environments
                        .current_declarative_ref(realm.environment())?;
                    let global = realm.global_object();
                    if realm.environment().poisoned()
                        || env.with()
                        || env.poisoned()
                        || !global.uses_ordinary_property_reads()
                        || realm.is_global_lex_shadowed(&code.ic[ic].name)
                    {
                        return None;
                    }
                    let global = global.try_borrow().ok()?;
                    Local::Owned(code.ic[ic].read_data(&global)?)
                }
                Node::Property(src, ic) => {
                    if src == 1 {
                        Local::Owned(code.ic[ic].read_data(receiver_object)?)
                    } else {
                        let object = evaluated[src].value(&undefined).as_object_borrowed()?;
                        if !object.uses_ordinary_named_reads() {
                            return None;
                        }
                        let object = object.try_borrow().ok()?;
                        Local::Owned(code.ic[ic].read_data(&object)?)
                    }
                }
                Node::Binary(op, lhs, rhs) => Local::Owned(op.execute(
                    evaluated[lhs].value(&undefined),
                    evaluated[rhs].value(&undefined),
                )?),
            };
            evaluated.push(operand);
        }
        let mut values = ArrayVec::new();
        for &(value, take) in &self.operands {
            let operand = if take {
                match std::mem::replace(&mut evaluated[value], Local::Undefined) {
                    Local::Owned(value) => value,
                    Local::Borrowed(value) => value.clone(),
                    Local::Undefined => JsValue::undefined(),
                }
            } else {
                evaluated[value].value(&undefined).clone()
            };
            values.push(operand);
        }
        Some(PreparedCall {
            values,
            pc: self.pc,
        })
    }
}

#[cfg(all(test, not(feature = "arith-instrument")))]
mod tests {
    use indoc::indoc;

    use crate::{Context, JsValue, Source, js_string, property::Attribute};

    fn interpreter() -> Context {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        context.set_lazy_functions(true);
        context
    }

    fn eval(context: &mut Context, source: &str) -> JsValue {
        context
            .eval(Source::from_bytes(source))
            .expect("test script evaluates")
    }

    const FORWARDER: &str = indoc! {r#"
        const receiver = {
            bias: 5,
            target(value) { return this.bias + value; },
        };
        const wrapper = {
            receiver,
            relay(value) { return this.receiver.target(value); },
        };
    "#};

    fn warm(context: &mut Context) {
        eval(context, FORWARDER);
        for _ in 0..3 {
            assert_eq!(eval(context, "wrapper.relay(2)"), JsValue::new(7));
        }
        assert!(context.vm.prepared_forward_calls > 0);
    }

    #[test]
    fn nested_calls_preserve_the_return_site_and_recursion_limit() {
        let mut fast = interpreter();
        let mut canonical = interpreter();
        warm(&mut fast);
        warm(&mut canonical);
        canonical.set_instruction_budget(10_000);

        let script = indoc! {r#"
            receiver.target = function throwsInside() { throw new Error("inside"); };
            try {
                wrapper.relay(2);
            } catch (error) {
                error.stack
            }
        "#};
        let before = fast.vm.prepared_forward_calls;
        let observed = eval(&mut fast, script);
        assert!(fast.vm.prepared_forward_calls > before);
        assert_eq!(observed, eval(&mut canonical, script));
        let stack = observed.as_string().expect("JavaScript error stack");
        let stack = stack.to_std_string_escaped();
        assert!(stack.contains("throwsInside") && stack.contains("relay"));

        fast.runtime_limits_mut().set_recursion_limit(2);
        assert_eq!(
            eval(
                &mut fast,
                "try { wrapper.relay(2); false } catch (error) { error.name === \"RangeError\" }",
            ),
            JsValue::new(true),
        );
    }

    #[test]
    fn a_failed_nested_call_uses_the_forwarders_realm() {
        let mut context = interpreter();
        let foreign = context.create_realm().expect("foreign realm");
        let home = context.enter_realm(foreign);
        eval(&mut context, FORWARDER);
        let wrapper = eval(&mut context, "wrapper");
        let error_class = eval(&mut context, "TypeError");
        context.enter_realm(home);
        context
            .register_global_property(js_string!("foreign"), wrapper, Attribute::all())
            .expect("publish wrapper");
        context
            .register_global_property(
                js_string!("ForeignTypeError"),
                error_class,
                Attribute::all(),
            )
            .expect("publish error class");
        for _ in 0..3 {
            assert_eq!(eval(&mut context, "foreign.relay(2)"), JsValue::new(7));
        }
        let hits = context.vm.prepared_forward_calls;
        assert!(hits > 0);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    foreign.receiver.target = 1;
                    try {
                        foreign.relay(2);
                        false;
                    } catch (error) {
                        error instanceof ForeignTypeError && !(error instanceof TypeError)
                    }
                "#},
            ),
            JsValue::new(true),
        );
        assert!(context.vm.prepared_forward_calls > hits);
    }

    #[test]
    fn a_proxy_receiver_runs_one_ordinary_lookup() {
        let mut context = interpreter();
        warm(&mut context);
        let hits = context.vm.prepared_forward_calls;
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    const reads = [];
                    wrapper.receiver = new Proxy(receiver, {
                        get(target, key, self) {
                            reads.push(key);
                            return Reflect.get(target, key, self);
                        },
                    });
                    [wrapper.relay(2), reads.join(",")].join("|")
                "#},
            ),
            JsValue::from(js_string!("7|target,bias")),
        );
        assert_eq!(context.vm.prepared_forward_calls, hits);
    }

    #[test]
    fn constructor_arguments_fall_back_for_numeric_coercion() {
        let mut context = interpreter();
        eval(
            &mut context,
            indoc! {r#"
                function Product(total) {
                    this.total = total;
                    this.target = new.target;
                }
                const factory = {
                    base: 4,
                    make(input) { return new Product(this.base + input); },
                };
            "#},
        );
        for _ in 0..3 {
            assert_eq!(
                eval(
                    &mut context,
                    "{ const result = factory.make(3); result.target === Product && result.total === 7; }"
                ),
                JsValue::new(true),
            );
        }
        let hits = context.vm.prepared_forward_calls;
        assert!(hits > 0);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    let conversions = 0;
                    const input = { valueOf() { ++conversions; return 3; } };
                    [factory.make(input).total, conversions].join("|")
                "#},
            ),
            JsValue::from(js_string!("7|1")),
        );
        assert_eq!(context.vm.prepared_forward_calls, hits);
    }
}

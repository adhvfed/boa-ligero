//! Straight-line interpreter blocks for leaf instructions on a single frame.
//!
//! An execution image marks block entries after warmup. Register operands in
//! each block are decoded once, and a guard failure resumes at the canonical
//! bytecode offset of the failing instruction.

use std::{cell::Cell, ptr::NonNull, rc::Rc};

use super::{Bytecode, Instruction, InstructionIterator, Opcode, RegisterOperand, read};
use crate::{
    Context, JsValue,
    vm::{CodeBlock, CompletionRecord},
};

pub(super) const MARKER: Opcode = Opcode::Reserved14;

const WARMUP_ITERATIONS: u64 = 8;
const MIN_RUN_LENGTH: usize = 4;
const MAX_RUN_LENGTH: usize = 32;
const ENTRY_MISS_LIMIT: u8 = 8;

#[derive(Clone, Debug)]
pub(super) struct RegisterBlocks {
    pub(super) bytes: Rc<[u8]>,
    runs: Box<[RegisterRun]>,
}

#[derive(Clone, Debug)]
struct RegisterRun {
    steps: Box<[Step]>,
    entry_misses: Cell<u8>,
    end: u32,
}

#[derive(Clone, Debug)]
struct Step {
    pc: u32,
    dst: usize,
    action: Action,
}

#[derive(Clone, Copy, Debug)]
enum Constant {
    Integer(i32),
    Number(f64),
    Boolean(bool),
    Null,
    Undefined,
}

impl Constant {
    fn value(self) -> JsValue {
        match self {
            Self::Integer(value) => value.into(),
            Self::Number(value) => value.into(),
            Self::Boolean(value) => value.into(),
            Self::Null => JsValue::null(),
            Self::Undefined => JsValue::undefined(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Ushr,
}

impl Binary {
    #[inline]
    fn eval(self, lhs: &JsValue, rhs: &JsValue) -> Option<JsValue> {
        match self {
            Self::Add => lhs.add_fast(rhs),
            Self::Sub => lhs.sub_fast(rhs),
            Self::Mul => lhs.mul_fast(rhs),
            Self::Div => lhs.div_fast(rhs),
            Self::Mod => lhs.rem_fast(rhs),
            Self::And => lhs.bitand_fast(rhs),
            Self::Or => lhs.bitor_fast(rhs),
            Self::Xor => lhs.bitxor_fast(rhs),
            Self::Shl => lhs.shl_fast(rhs),
            Self::Shr => lhs.shr_fast(rhs),
            Self::Ushr => lhs.ushr_fast(rhs),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Store(Constant),
    Copy(usize),
    Binary(Binary, usize, usize),
    Update(usize, i32),
    ReadNamed(usize, usize),
    ReadIndexed(usize, usize),
}

impl Step {
    fn from_instruction(pc: u32, instruction: &Instruction) -> Option<Self> {
        use Constant::{Boolean, Integer, Null, Number, Undefined};

        let store = |dst: RegisterOperand, value| (dst, Action::Store(value));
        let binary = |dst, lhs: RegisterOperand, rhs: RegisterOperand, op| {
            (dst, Action::Binary(op, lhs.into(), rhs.into()))
        };

        let (dst, action) = match *instruction {
            Instruction::StoreZero { dst } => store(dst, Integer(0)),
            Instruction::StoreOne { dst } => store(dst, Integer(1)),
            Instruction::StoreInt8 { dst, value } => store(dst, Integer(value.into())),
            Instruction::StoreInt16 { dst, value } => store(dst, Integer(value.into())),
            Instruction::StoreInt32 { dst, value } => store(dst, Integer(value)),
            Instruction::StoreFloat { dst, value } => store(dst, Number(value.into())),
            Instruction::StoreDouble { dst, value } => store(dst, Number(value)),
            Instruction::StoreTrue { dst } => store(dst, Boolean(true)),
            Instruction::StoreFalse { dst } => store(dst, Boolean(false)),
            Instruction::StoreNull { dst } => store(dst, Null),
            Instruction::StoreUndefined { dst } => store(dst, Undefined),
            Instruction::Move { dst, src } => (dst, Action::Copy(src.into())),
            Instruction::Add { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Add),
            Instruction::Sub { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Sub),
            Instruction::Mul { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Mul),
            Instruction::Div { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Div),
            Instruction::Mod { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Mod),
            Instruction::BitAnd { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::And),
            Instruction::BitOr { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Or),
            Instruction::BitXor { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Xor),
            Instruction::ShiftLeft { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Shl),
            Instruction::ShiftRight { dst, lhs, rhs } => binary(dst, lhs, rhs, Binary::Shr),
            Instruction::UnsignedShiftRight { dst, lhs, rhs } => {
                binary(dst, lhs, rhs, Binary::Ushr)
            }
            Instruction::Inc { dst, src } => (dst, Action::Update(src.into(), 1)),
            Instruction::Dec { dst, src } => (dst, Action::Update(src.into(), -1)),
            Instruction::GetPropertyByName {
                dst,
                value: object,
                ic_index,
            } => (dst, Action::ReadNamed(object.into(), ic_index.into())),
            Instruction::GetPropertyByValue {
                dst, key, object, ..
            } => (dst, Action::ReadIndexed(object.into(), key.into())),
            _ => return None,
        };
        Some(Self {
            pc,
            dst: dst.into(),
            action,
        })
    }

    #[inline]
    fn execute(&self, registers: &mut [JsValue], code: &CodeBlock) -> Option<()> {
        let value = match self.action {
            Action::Store(value) => value.value(),
            Action::Copy(src) => registers[src].clone(),
            Action::Binary(op, lhs, rhs) => op.eval(&registers[lhs], &registers[rhs])?,
            Action::Update(src, delta) => registers[src].as_integer32()?.checked_add(delta)?.into(),
            Action::ReadNamed(object, ic_index) => {
                let object = registers[object].as_object_borrowed()?;
                if !object.uses_ordinary_property_reads() {
                    return None;
                }
                code.ic[ic_index].read_data(&object.borrow())?
            }
            Action::ReadIndexed(object, key) => {
                let index = u32::try_from(registers[key].as_integer32()?).ok()?;
                let object = registers[object].as_object_borrowed()?;
                if !object.is_array() {
                    return None;
                }
                object
                    .borrow()
                    .properties()
                    .get_indexed_data_property(index)?
            }
        };
        registers[self.dst].overwrite(value);
        Some(())
    }
}

impl RegisterRun {
    fn execute(&self, registers: &mut [JsValue], code: &CodeBlock) -> u32 {
        for step in &self.steps {
            if step.execute(registers, code).is_none() {
                return step.pc;
            }
        }
        self.end
    }
}

impl RegisterBlocks {
    pub(super) fn prepare(code: &Bytecode) -> Option<Box<Self>> {
        let mut bytes: Option<Box<[u8]>> = None;
        let mut runs = Vec::new();
        let mut steps = Vec::new();
        let mut finish = |steps: &mut Vec<Step>, end: usize| {
            if steps.len() >= MIN_RUN_LENGTH {
                let start = steps[0].pc as usize;
                let execution_bytes = bytes.get_or_insert_with(|| code.canonical_bytes().into());
                // The first operand of every block entry is a four-byte
                // register. The execution image holds the block index there.
                execution_bytes[start] = MARKER.encode();
                execution_bytes[start + 1..start + 5]
                    .copy_from_slice(&(runs.len() as u32).to_le_bytes());
                runs.push(RegisterRun {
                    steps: steps.clone().into_boxed_slice(),
                    end: end as u32,
                    entry_misses: Cell::new(0),
                });
            }
            steps.clear();
        };

        let mut iter = InstructionIterator::new(code);
        while let Some((pc, _, instruction)) = iter.next() {
            if let Some(step) = Step::from_instruction(pc as u32, &instruction) {
                steps.push(step);
                if steps.len() == MAX_RUN_LENGTH {
                    finish(&mut steps, iter.pc());
                }
            } else {
                finish(&mut steps, pc);
            }
        }
        finish(&mut steps, iter.pc());

        Some(Box::new(Self {
            bytes: bytes?.into(),
            runs: runs.into_boxed_slice(),
        }))
    }
}

#[inline]
pub(super) fn observe_loop_iteration(context: &Context) {
    let frame = context.vm.frame();
    // Arithmetic opportunity reports count executions in the opcode handlers.
    if !cfg!(feature = "arith-instrument")
        && frame.loop_iteration_count == WARMUP_ITERATIONS
        && !context.collects_jit_feedback()
        && !context.requires_execution_checkpoints()
    {
        frame.code_block.bytecode.warm_register_blocks();
    }
}

/// Enter a block from the interpreter execution image.
///
/// # Safety
/// The operands must start at the encoded block index for `pc` in the current
/// frame's execution image.
pub(super) unsafe fn enter(
    context: &mut Context,
    pc: u32,
    operands: NonNull<[u8]>,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    if !context.requires_execution_checkpoints() && !context.collects_jit_feedback() {
        // SAFETY: the interpreter owns this instruction's operand stream.
        let (index, _) = read::<u32>(unsafe { operands.as_ref() }, 0);
        let vm = &mut context.vm;
        let frame = vm.frames.last_mut().expect("active frame");
        let code = frame.code_block.as_ref();
        let run = &code
            .bytecode
            .register_blocks
            .get()
            .and_then(Option::as_ref)
            .expect("execution image")
            .runs[u32::from_le(index) as usize];
        let misses = run.entry_misses.get();
        if misses < ENTRY_MISS_LIMIT {
            let next = run.execute(&mut vm.stack.stack[frame.rp as usize..], code);
            if next != pc {
                if misses != 0 {
                    run.entry_misses.set(0);
                }
                frame.pc = next;
                return false;
            }
            run.entry_misses.set(misses + 1);
        }
    }

    let bytes = &context.vm.frame().code_block.bytecode.canonical_bytes()[pc as usize..];
    let opcode = Opcode::decode(bytes[0]);
    let operands = NonNull::from(&bytes[1..]);
    // SAFETY: these are the canonical operands for the current frame.
    unsafe { opcode.dispatch_interpreter(context, pc, operands, completion) }
}

#[cfg(all(test, not(feature = "arith-instrument")))]
mod tests {
    use boa_gc::Gc;
    use indoc::indoc;

    use super::*;
    use crate::{Source, builtins::function::OrdinaryFunction, js_string};

    const COMPUTE: &str = indoc! {r#"
        globalThis.compute = function (value, factor) {
            let sum = 0;
            for (let left = 30; left > 0; --left) {
                const product = value * factor;
                const difference = product - left;
                const mixed = (difference << 1) ^ 5;
                sum += mixed;
            }
            return sum;
        };
    "#};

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
            .expect("test script must evaluate")
    }

    fn function_code(context: &mut Context, name: &str) -> Gc<CodeBlock> {
        let value = context
            .global_object()
            .get(crate::JsString::from(name), context)
            .expect("global function lookup");
        let function = value.as_object().expect("global is a function");
        let ordinary = function
            .downcast_ref::<OrdinaryFunction>()
            .expect("ordinary function");
        ordinary.code.clone()
    }

    #[test]
    fn hot_lazy_function_routes_coercion_through_the_canonical_opcode() {
        let mut context = interpreter();
        eval(&mut context, COMPUTE);
        assert!(function_code(&mut context, "compute").is_lazy());

        assert_eq!(eval(&mut context, "compute(7, 3)"), JsValue::new(360));
        let code = function_code(&mut context, "compute");
        let blocks = code
            .bytecode
            .register_blocks
            .get()
            .and_then(Option::as_ref)
            .expect("the hot loop has register blocks");
        assert!(!code.is_lazy());

        let product_run = blocks
            .runs
            .iter()
            .find(|run| matches!(run.steps[0].action, Action::Binary(Binary::Mul, _, _)))
            .expect("loop body starts with a multiply");
        assert_eq!(product_run.entry_misses.get(), 0);
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    let conversions = 0;
                    const value = { valueOf() { ++conversions; return 7; } };
                    compute(value, 3) === 360 && conversions === 30
                "#},
            ),
            JsValue::new(true),
        );
        assert_eq!(product_run.entry_misses.get(), ENTRY_MISS_LIMIT);
        assert_eq!(eval(&mut context, "compute(7, 3)"), JsValue::new(360));
    }

    #[test]
    fn register_block_property_misses_preserve_lookup_and_errors() {
        let mut context = interpreter();
        assert_eq!(
            eval(
                &mut context,
                indoc! {r#"
                    function sum(source, index) {
                        let result = 0;
                        for (let count = 0; count < 20; ++count) {
                            const offset = count + 11;
                            const value = source.value;
                            const item = source[index];
                            result += value * 2 + item + offset;
                        }
                        return result;
                    }

                    const data = [9, 4];
                    data.value = 6;
                    const dense = sum(data, 1);
                    delete data[1];
                    Object.setPrototypeOf(data, { 1: 4 });
                    const inherited = sum(data, 1);

                    const effects = [];
                    const proxy = new Proxy(data, {
                        get(target, key, receiver) {
                            effects.push(key);
                            return Reflect.get(target, key, receiver);
                        }
                    });
                    const proxied = sum(proxy, 1);

                    const sentinel = {};
                    Object.defineProperty(data, "value", { get() { throw sentinel; } });
                    let caught = false;
                    try {
                        sum(data, 1);
                    } catch (error) {
                        caught = error === sentinel;
                    }

                    [
                        dense, inherited, proxied,
                        effects.join(",") === "value,1,".repeat(19) + "value,1",
                        caught,
                    ].join("|")
                "#},
            ),
            JsValue::from(js_string!("730|730|730|true|true")),
        );
        let code = function_code(&mut context, "sum");
        assert!(
            code.bytecode
                .register_blocks
                .get()
                .is_some_and(Option::is_some)
        );
    }

    #[test]
    fn installed_blocks_preserve_instruction_budget_accounting() {
        let mut warm = interpreter();
        eval(&mut warm, COMPUTE);
        eval(&mut warm, "compute(7, 3)");
        warm.set_instruction_budget(10_000);

        let mut cold = interpreter();
        eval(&mut cold, COMPUTE);
        cold.set_instruction_budget(10_000);

        assert_eq!(
            eval(&mut warm, "compute(7, 3)"),
            eval(&mut cold, "compute(7, 3)")
        );
        assert_eq!(
            warm.instruction_budget_remaining(),
            cold.instruction_budget_remaining(),
        );
        assert!(
            function_code(&mut cold, "compute")
                .bytecode
                .register_blocks
                .get()
                .is_none()
        );
    }

    #[cfg(feature = "jit")]
    #[test]
    fn native_lowering_reads_canonical_bytecode_after_block_installation() {
        let mut context = interpreter();
        eval(&mut context, COMPUTE);
        eval(&mut context, "compute(7, 3)");

        context.enable_jit();
        if !context.jit_enabled() {
            return;
        }
        context.set_jit_thresholds(crate::jit::JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        for _ in 0..4 {
            assert_eq!(eval(&mut context, "compute(7, 3)"), JsValue::new(360));
        }
        assert!(
            context
                .jit_stats()
                .is_some_and(|stats| stats.native_entries != 0)
        );
    }
}

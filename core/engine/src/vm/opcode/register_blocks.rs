//! Straight-line interpreter blocks for leaf instructions on a single frame.
//!
//! An execution image marks block entries after warmup. Register operands in
//! each block are decoded once, and a guard failure resumes at the canonical
//! bytecode offset of the failing instruction.

use std::{cell::Cell, ptr::NonNull, rc::Rc};

use super::{Bytecode, Instruction, InstructionIterator, Opcode, RegisterOperand, read};
use crate::builtins::typed_array::typed_array_get_index;
use crate::{
    Context, JsValue,
    vm::{CodeBlock, CompletionRecord},
};

pub(super) const MARKER: Opcode = Opcode::Reserved14;

pub(super) const WARMUP_ITERATIONS: u64 = 8;
const MIN_RUN_LENGTH: usize = 4;
const MAX_RUN_LENGTH: usize = 32;
const ENTRY_MISS_LIMIT: u8 = 8;

#[derive(Clone, Debug)]
pub(super) struct RegisterBlocks {
    pub(super) bytes: Rc<[u8]>,
    runs: Box<[RegisterRun]>,
}

#[derive(Clone, Debug)]
pub(crate) struct RegisterRun {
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
                if !object.uses_ordinary_named_reads() {
                    return None;
                }
                code.ic[ic_index].read_data(&object.borrow())?
            }
            Action::ReadIndexed(object, key) => {
                let index = u32::try_from(registers[key].as_integer32()?).ok()?;
                let object = registers[object].as_object_borrowed()?;
                if object.is_array() {
                    object
                        .borrow()
                        .properties()
                        .get_indexed_data_property(index)?
                } else {
                    typed_array_get_index(&object, index)?
                }
            }
        };
        registers[self.dst].overwrite(value);
        Some(())
    }
}

impl RegisterRun {
    #[cfg(feature = "jit")]
    #[inline]
    fn execute(&self, registers: &mut [JsValue], code: &CodeBlock) -> u32 {
        self.execute_counted(registers, code).0
    }

    /// Runs the steps until one fails its guard. Returns the next offset and
    /// the number of steps that completed.
    #[inline]
    fn execute_counted(&self, registers: &mut [JsValue], code: &CodeBlock) -> (u32, usize) {
        for (completed, step) in self.steps.iter().enumerate() {
            if step.execute(registers, code).is_none() {
                return (step.pc, completed);
            }
        }
        (self.end, self.steps.len())
    }

    #[cfg(feature = "jit")]
    pub(crate) fn benefits_from_boxed_dispatch(&self) -> bool {
        let mut reads = 0;
        let mut arithmetic = false;
        for step in &self.steps {
            match step.action {
                Action::ReadIndexed(..) => reads += 1,
                Action::Binary(
                    Binary::Add | Binary::Sub | Binary::Mul | Binary::Div | Binary::Mod,
                    ..,
                ) => {
                    arithmetic = true;
                }
                // Keep integer and bitwise runs in the native primitive tier.
                Action::Binary(..) => return false,
                _ => {}
            }
        }
        reads >= 2 && arithmetic
    }

    #[cfg(feature = "jit")]
    pub(crate) const fn end(&self) -> u32 {
        self.end
    }

    #[cfg(feature = "jit")]
    pub(crate) fn guard_pcs(&self) -> impl Iterator<Item = u32> + '_ {
        self.steps.iter().filter_map(|step| {
            (!matches!(step.action, Action::Store(_) | Action::Copy(_))).then_some(step.pc)
        })
    }

    #[cfg(feature = "jit")]
    fn execute_on_frame(&self, context: &mut Context) -> u32 {
        let start = self.steps[0].pc;
        let misses = self.entry_misses.get();
        if misses >= ENTRY_MISS_LIMIT {
            return start;
        }
        let vm = &mut context.vm;
        let frame = vm.frames.last().expect("active frame");
        let code = frame.code_block.as_ref();
        let next = self.execute(&mut vm.stack.stack[frame.rp as usize..], code);
        self.entry_misses
            .set(if next == start { misses + 1 } else { 0 });
        next
    }

    #[cfg(feature = "jit")]
    pub(crate) extern "C" fn enter_native(context: *mut Context, run: *const Self) -> u32 {
        // SAFETY: the native activation owns the context. Its active code
        // block retains the immutable register run until the activation exits.
        let (run, context) = unsafe { (&*run, &mut *context) };
        let next = run.execute_on_frame(context);
        #[cfg(test)]
        if next == run.end {
            context.vm.boxed_register_hits += 1;
        } else {
            context.vm.boxed_register_misses += 1;
        }
        next
    }
}

impl RegisterBlocks {
    #[cfg(feature = "jit")]
    pub(super) fn run_at(&self, pc: u32) -> Option<&RegisterRun> {
        let index = self
            .runs
            .binary_search_by_key(&pc, |run| run.steps[0].pc)
            .ok()?;
        self.runs.get(index)
    }

    pub(super) fn prepare(code: &Bytecode, argument_prologue_end: u32) -> Option<Box<Self>> {
        let mut bytes: Option<Box<[u8]>> = None;
        let mut runs = Vec::new();
        let mut steps = Vec::new();
        let mut finish = |steps: &mut Vec<Step>, end: usize| {
            if steps.len() >= MIN_RUN_LENGTH {
                let start = steps[0].pc as usize;
                let execution_bytes = bytes.get_or_insert_with(|| code.interpreter_bytes().into());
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

        let interpreter = code.interpreter_bytes();
        let mut iter = InstructionIterator::new(code);
        while let Some((pc, _, instruction)) = iter.next() {
            // The VM can enter directly after installing the arguments.
            if pc == argument_prologue_end as usize {
                finish(&mut steps, pc);
            }
            // Leave method reads to `call_operands`, which pushes the receiver
            // and method directly onto the stack and enters the call in one run.
            if super::call_operands::is_method_read(Opcode::decode(interpreter[pc])) {
                finish(&mut steps, pc);
                continue;
            }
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
        && !context.observes_interpreter_instructions()
    {
        frame
            .code_block
            .bytecode
            .warm_register_blocks(frame.code_block.argument_prologue_end);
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
    if !context.observes_interpreter_instructions() {
        // SAFETY: the interpreter owns this instruction's operand stream.
        let (index, _) = read::<u32>(unsafe { operands.as_ref() }, 0);
        // The interpreter loop charged the first instruction of the run. The
        // others are charged below, and only when all of them fit before the
        // instruction limit and the next deadline check. Otherwise the run
        // does not start, so the canonical instructions stop at the same
        // point as with one dispatch per instruction.
        let metered = context.requires_execution_checkpoints();
        let allowance = if metered {
            usize::from(context.fused_instruction_allowance())
        } else {
            usize::MAX
        };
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
        if misses < ENTRY_MISS_LIMIT && (!metered || run.steps.len() - 1 <= allowance) {
            let (next, completed) =
                run.execute_counted(&mut vm.stack.stack[frame.rp as usize..], code);
            if next != pc {
                if misses != 0 {
                    run.entry_misses.set(0);
                }
                frame.pc = next;
                if metered {
                    // `completed` is at least one: a failure of the first
                    // step leaves the offset at `pc`.
                    context.charge_fused_instructions((completed - 1) as u8);
                }
                return false;
            }
            run.entry_misses.set(misses + 1);
        }
    }

    Opcode::dispatch_canonical(context, pc, completion)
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
    fn metered_blocks_install_and_run_when_the_loop_gets_hot() {
        let mut context = interpreter();
        eval(&mut context, COMPUTE);
        context.set_instruction_budget(10_000);
        context.replace_execution_deadline(Some(
            std::time::Instant::now() + std::time::Duration::from_secs(3600),
        ));
        assert_eq!(eval(&mut context, "compute(7, 3)"), JsValue::new(360));
        assert!(
            function_code(&mut context, "compute")
                .bytecode
                .register_blocks
                .get()
                .is_some()
        );
    }

    #[test]
    fn blocks_stop_at_the_canonical_instruction_under_metering() {
        super::super::metering_tests::assert_fused_matches_canonical(
            COMPUTE,
            "compute(7, 3) + compute(2, 'x')",
        );
    }

    #[test]
    fn blocks_with_failing_guards_keep_canonical_accounting() {
        super::super::metering_tests::assert_fused_matches_canonical(
            indoc! {r#"
                globalThis.mixed = function (list) {
                    let sum = 0;
                    for (let i = 0; i < list.length; ++i) {
                        const item = list[i];
                        const doubled = item * 2;
                        const shifted = (doubled + i) | 1;
                        sum += shifted - 1;
                    }
                    return sum;
                };
            "#},
            "mixed([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1.5, 2147483647, 3, 4, 'a', 5]) + mixed([1,2,3,4,5,6,7,8,9,10])",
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

    #[test]
    fn register_blocks_stop_before_method_call_operands() {
        let setup = indoc! {r#"
            globalThis.runLocalMethod = function () {
                const holder = {
                    k: 3,
                    m(a) { return (this.k + a) | 0; },
                };
                const list = [holder];
                let sum = 1;
                let mix = 1;
                for (let i = 0; i < 12; ++i) {
                    mix = ((mix << 1) ^ i) | 0;
                    sum = (sum + i) | 0;
                    sum = (sum + holder.m(sum)) | 0;
                    sum = (sum + list[0].m(mix)) | 0;
                }
                return sum ^ mix;
            };
        "#};
        let mut context = interpreter();
        eval(&mut context, setup);
        let result = eval(&mut context, "runLocalMethod()");
        let code = function_code(&mut context, "runLocalMethod");
        let blocks = code
            .bytecode
            .register_blocks
            .get()
            .and_then(Option::as_ref)
            .expect("the hot loop installs register blocks");
        let interpreter_bytes = code.bytecode.interpreter_bytes();
        let mut method_reads = 0;
        for (pc, _, _) in InstructionIterator::new(&code.bytecode) {
            if super::super::call_operands::is_method_read(Opcode::decode(interpreter_bytes[pc])) {
                method_reads += 1;
                for run in &blocks.runs {
                    assert!(
                        run.steps.iter().all(|step| step.pc as usize != pc),
                        "register block swallowed method read at pc={pc}"
                    );
                }
            }
        }
        assert!(
            method_reads >= 2,
            "expected preserved method reads in interpreter image, found {method_reads}"
        );
        assert!(result.as_i32().is_some());

        super::super::metering_tests::assert_fused_matches_canonical(setup, "runLocalMethod()");
    }
}

//! Experimental read-only regions. Registers are SSA names until the exit.
//! A guard miss runs the original bytecodes with the entry state intact.

use std::{cell::Cell, mem::offset_of};

use arrayvec::ArrayVec;
use cranelift_codegen::ir::{
    AbiParam, Block, InstBuilder, MemFlags, StackSlotData, StackSlotKind, Value, condcodes::IntCC,
    types,
};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;
use rustc_hash::FxHashMap;

use crate::{
    JsValue,
    jit::JitStats,
    vm::{
        CodeBlock, NativeOwnCache,
        opcode::{IndexOperand, Instruction, RegisterOperand},
    },
};

use super::{
    Operation,
    primitive::{Binary, Primitive, checked_integer_arithmetic, register_offset},
    property::{ReadReceiver, may_contain_pointer},
};

const MAX_BYTECODES: usize = 12;

#[derive(Default)]
pub(in crate::jit) struct Prototype {
    profile: bool,
    regions: Cell<u64>,
    hits: Cell<u64>,
    misses: Cell<u64>,
    bytecodes: Cell<u64>,
    owned_commits: Cell<u64>,
}

impl Prototype {
    pub(in crate::jit) fn from_env() -> Option<Box<Self>> {
        let mode = std::env::var_os("BOA_JIT_SSA_PROTOTYPE")?;
        (mode == "1" || mode == "profile").then(|| {
            Box::new(Self {
                profile: mode == "profile",
                ..Self::default()
            })
        })
    }

    pub(in crate::jit) const fn stats(&self, mut stats: JitStats) -> JitStats {
        stats.ssa_regions = self.regions.get();
        stats.ssa_region_hits = self.hits.get();
        stats.ssa_region_misses = self.misses.get();
        stats.ssa_bytecodes = self.bytecodes.get();
        stats.ssa_owned_commits = self.owned_commits.get();
        stats
    }

    fn increment(builder: &mut FunctionBuilder<'_>, counter: &Cell<u64>, delta: i64) {
        let address = builder.ins().iconst(types::I64, counter.as_ptr() as i64);
        let value = builder
            .ins()
            .load(types::I64, MemFlags::trusted(), address, 0);
        let value = builder.ins().iadd_imm(value, delta);
        builder.ins().store(MemFlags::trusted(), value, address, 0);
    }
}

#[derive(Clone, Copy)]
enum Step {
    Read(RegisterOperand, RegisterOperand, IndexOperand),
    Primitive(Primitive),
}

impl Step {
    fn decode(instruction: &Instruction) -> Option<Self> {
        if let Instruction::GetPropertyByName {
            dst,
            value,
            ic_index,
        }
        | Instruction::GetPropertyByNameWithThis {
            dst,
            value,
            ic_index,
            ..
        } = *instruction
        {
            return Some(Self::Read(dst, value, ic_index));
        }
        let primitive = Primitive::from_instruction(instruction)?;
        if matches!(primitive, Primitive::Binary(_, _, _, Binary::Div)) {
            return None;
        }
        Some(Self::Primitive(primitive))
    }

    fn is_branch(self) -> bool {
        matches!(
            self,
            Self::Primitive(
                Primitive::IntegerBranch(..)
                    | Primitive::BooleanBranch(..)
                    | Primitive::NullishBranch(..)
            )
        )
    }
}

pub(super) struct Region {
    steps: ArrayVec<Step, MAX_BYTECODES>,
    next: u32,
    target: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct Boundary<'a> {
    pub(super) code: &'a CodeBlock,
    pub(super) registers: Value,
    pub(super) slow: Block,
    pub(super) next: Block,
    pub(super) target: Option<Block>,
}

impl Region {
    pub(super) fn collect(operations: &[Operation]) -> Option<Self> {
        let mut steps = ArrayVec::new();
        let mut next = operations.first()?.pc;
        let mut target = None;
        for operation in operations.iter().take(MAX_BYTECODES) {
            let Some(step) = Step::decode(&operation.instruction) else {
                break;
            };
            steps.push(step);
            next = operation.next;
            if step.is_branch() {
                target = Some(*operation.targets.first()?);
                break;
            }
        }
        (steps.len() >= 3 && steps.iter().any(|step| matches!(step, Step::Read(..)))).then_some(
            Self {
                steps,
                next,
                target,
            },
        )
    }

    pub(super) fn len(&self) -> usize {
        self.steps.len()
    }

    pub(super) fn next_pc(&self) -> u32 {
        self.next
    }

    pub(super) fn target(&self) -> Option<u32> {
        self.target
    }

    pub(super) fn emit(
        self,
        builder: &mut FunctionBuilder<'_>,
        module: &impl Module,
        boundary: Boundary<'_>,
        prototype: &Prototype,
    ) -> ArrayVec<boa_gc::Gc<NativeOwnCache>, MAX_BYTECODES> {
        let miss = if prototype.profile {
            builder.create_block()
        } else {
            boundary.slow
        };
        let mut region = Emitter {
            builder,
            registers: boundary.registers,
            miss,
            values: FxHashMap::default(),
            writes: ArrayVec::new(),
            integers: FxHashMap::default(),
            receivers: FxHashMap::default(),
        };
        let mut caches = ArrayVec::new();
        let mut branch = None;
        let len = self.len();
        for step in self.steps {
            match step {
                Step::Read(dst, source, index) => {
                    let value = region.register(source).boxed(region.builder);
                    let receiver = *region
                        .receivers
                        .entry(value)
                        .or_insert_with(|| ReadReceiver::emit(region.builder, miss, value));
                    let cache = boundary.code.ic[usize::from(index)].native_own_slot();
                    let slot = receiver.slot(region.builder, miss, &cache);
                    let value = region.borrow(slot);
                    region.define(dst, value);
                    caches.push(cache);
                }
                Step::Primitive(primitive) => branch = region.primitive(primitive),
            }
        }
        region.commit(module, prototype);
        prototype.regions.set(prototype.regions.get() + 1);
        if prototype.profile {
            Prototype::increment(builder, &prototype.hits, 1);
            Prototype::increment(builder, &prototype.bytecodes, len as i64);
        }
        if let (Some(condition), Some(target)) = (branch, boundary.target) {
            builder
                .ins()
                .brif(condition, target, &[], boundary.next, &[]);
        } else {
            builder.ins().jump(boundary.next, &[]);
        }
        if prototype.profile {
            builder.switch_to_block(miss);
            Prototype::increment(builder, &prototype.misses, 1);
            builder.ins().jump(boundary.slow, &[]);
        }
        caches
    }
}

#[derive(Clone, Copy)]
enum SsaValue {
    Integer(Value),
    Boxed { bits: Value, owner: Option<Value> },
}

impl SsaValue {
    fn boxed(self, builder: &mut FunctionBuilder<'_>) -> Value {
        match self {
            Self::Integer(value) => {
                let payload = builder.ins().uextend(types::I64, value);
                builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64)
            }
            Self::Boxed { bits, .. } => bits,
        }
    }

    fn owner(self) -> Option<Value> {
        match self {
            Self::Boxed { owner, .. } => owner,
            Self::Integer(_) => None,
        }
    }
}

struct Emitter<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    registers: Value,
    miss: Block,
    values: FxHashMap<usize, SsaValue>,
    writes: ArrayVec<RegisterOperand, MAX_BYTECODES>,
    integers: FxHashMap<Value, Value>,
    receivers: FxHashMap<Value, ReadReceiver>,
}

impl Emitter<'_, '_> {
    fn borrow(&mut self, owner: Value) -> SsaValue {
        let bits = self
            .builder
            .ins()
            .load(types::I64, MemFlags::trusted(), owner, 0);
        SsaValue::Boxed {
            bits,
            owner: Some(owner),
        }
    }

    fn register(&mut self, register: RegisterOperand) -> SsaValue {
        let index = usize::from(register);
        if let Some(&value) = self.values.get(&index) {
            return value;
        }
        let address = self
            .builder
            .ins()
            .iadd_imm(self.registers, i64::from(register_offset(register)));
        let value = self.borrow(address);
        self.values.insert(index, value);
        value
    }

    fn define(&mut self, register: RegisterOperand, value: SsaValue) {
        if !self
            .writes
            .iter()
            .any(|&dst| u32::from(dst) == u32::from(register))
        {
            self.writes.push(register);
        }
        self.values.insert(usize::from(register), value);
    }

    fn guard_unless(&mut self, failed: Value) {
        let passed = self.builder.create_block();
        self.builder.ins().brif(failed, self.miss, &[], passed, &[]);
        self.builder.switch_to_block(passed);
    }

    fn integer(&mut self, register: RegisterOperand) -> Value {
        match self.register(register) {
            SsaValue::Integer(value) => value,
            SsaValue::Boxed { bits, .. } => {
                if let Some(&value) = self.integers.get(&bits) {
                    return value;
                }
                let kind = self
                    .builder
                    .ins()
                    .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                let wrong_kind = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    kind,
                    JsValue::JIT_INT32_TAG as i64,
                );
                self.guard_unless(wrong_kind);
                let value = self.builder.ins().ireduce(types::I32, bits);
                self.integers.insert(bits, value);
                value
            }
        }
    }

    fn primitive(&mut self, primitive: Primitive) -> Option<Value> {
        let (dst, value) = match primitive {
            Primitive::Constant(dst, bits)
                if bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG =>
            {
                let value = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(bits as i32));
                (dst, SsaValue::Integer(value))
            }
            Primitive::Constant(dst, bits) => {
                let bits = self.builder.ins().iconst(types::I64, bits as i64);
                (dst, SsaValue::Boxed { bits, owner: None })
            }
            Primitive::Move(dst, src) => (dst, self.register(src)),
            Primitive::Update(dst, src, delta) => {
                let src = self.integer(src);
                let delta = self.builder.ins().iconst(types::I32, i64::from(delta));
                let (value, overflow) = self.builder.ins().sadd_overflow(src, delta);
                self.guard_unless(overflow);
                (dst, SsaValue::Integer(value))
            }
            Primitive::Binary(dst, lhs, rhs, op) => {
                let lhs = self.integer(lhs);
                let rhs = self.integer(rhs);
                (dst, self.binary(op, lhs, rhs))
            }
            Primitive::IntegerBranch(lhs, rhs, cc) => {
                let lhs = self.integer(lhs);
                let rhs = self.integer(rhs);
                return Some(self.builder.ins().icmp(cc, lhs, rhs));
            }
            Primitive::BooleanBranch(src, sense) => {
                let bits = self.register(src).boxed(self.builder);
                let kind = self
                    .builder
                    .ins()
                    .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                let wrong_kind = self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    kind,
                    JsValue::from(false).jit_bits() as i64,
                );
                self.guard_unless(wrong_kind);
                return Some(self.builder.ins().icmp_imm(
                    IntCC::Equal,
                    bits,
                    JsValue::from(sense).jit_bits() as i64,
                ));
            }
            Primitive::NullishBranch(src, include_null) => {
                let bits = self.register(src).boxed(self.builder);
                if include_null {
                    let kind = self
                        .builder
                        .ins()
                        .band_imm(bits, JsValue::JIT_KIND_MASK as i64);
                    return Some(self.builder.ins().icmp_imm(
                        IntCC::Equal,
                        kind,
                        JsValue::null().jit_bits() as i64,
                    ));
                }
                return Some(self.builder.ins().icmp_imm(
                    IntCC::NotEqual,
                    bits,
                    JsValue::undefined().jit_bits() as i64,
                ));
            }
        };
        self.define(dst, value);
        None
    }

    fn binary(&mut self, op: Binary, lhs: Value, rhs: Value) -> SsaValue {
        let result = match op {
            Binary::Add | Binary::Sub | Binary::Mul => {
                let (result, failed) = checked_integer_arithmetic(self.builder, op, lhs, rhs);
                self.guard_unless(failed);
                result
            }
            Binary::And => self.builder.ins().band(lhs, rhs),
            Binary::Or => self.builder.ins().bor(lhs, rhs),
            Binary::Xor => self.builder.ins().bxor(lhs, rhs),
            Binary::ShiftLeft => self.builder.ins().ishl(lhs, rhs),
            Binary::ShiftRight => self.builder.ins().sshr(lhs, rhs),
            Binary::UnsignedShiftRight => {
                let result = self.builder.ins().ushr(lhs, rhs);
                let wide = self
                    .builder
                    .ins()
                    .icmp_imm(IntCC::SignedLessThan, result, 0);
                self.guard_unless(wide);
                result
            }
            Binary::Compare(cc) => {
                let truth = self.builder.ins().icmp(cc, lhs, rhs);
                let truth = self.builder.ins().uextend(types::I64, truth);
                let bits = self
                    .builder
                    .ins()
                    .bor_imm(truth, JsValue::from(false).jit_bits() as i64);
                return SsaValue::Boxed { bits, owner: None };
            }
            Binary::Div => unreachable!("division is outside the region"),
        };
        SsaValue::Integer(result)
    }

    fn commit(&mut self, module: &impl Module, prototype: &Prototype) {
        let builder = &mut *self.builder;
        let mut writes = ArrayVec::<_, MAX_BYTECODES>::new();
        let mut combined = builder.ins().iconst(types::I64, 0);
        for &register in &self.writes {
            let offset = register_offset(register);
            let value = self.values[&usize::from(register)];
            let bits = value.boxed(builder);
            let owner = value.owner();
            let previous =
                builder
                    .ins()
                    .load(types::I64, MemFlags::trusted(), self.registers, offset);
            combined = builder.ins().bor(combined, previous);
            if owner.is_some() {
                combined = builder.ins().bor(combined, bits);
            }
            writes.push((offset, bits, owner));
        }
        let owned = builder.create_block();
        let primitive = builder.create_block();
        let done = builder.create_block();
        let has_owner = may_contain_pointer(builder, combined);
        builder.ins().brif(has_owner, owned, &[], primitive, &[]);
        builder.switch_to_block(primitive);
        for &(offset, bits, _) in &writes {
            builder
                .ins()
                .store(MemFlags::trusted(), bits, self.registers, offset);
        }
        builder.ins().jump(done, &[]);

        builder.switch_to_block(owned);
        if prototype.profile {
            Prototype::increment(builder, &prototype.owned_commits, 1);
        }
        let slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (writes.len() * size_of::<Writeback>()) as u32,
            align_of::<Writeback>().trailing_zeros() as u8,
        ));
        let null = builder.ins().iconst(types::I64, 0);
        for (index, &(offset, bits, owner)) in writes.iter().enumerate() {
            let base = (index * size_of::<Writeback>()) as i32;
            let register = builder
                .ins()
                .iconst(types::I64, i64::from(offset) / size_of::<JsValue>() as i64);
            builder.ins().stack_store(
                register,
                slot,
                base + offset_of!(Writeback, register) as i32,
            );
            builder
                .ins()
                .stack_store(bits, slot, base + offset_of!(Writeback, bits) as i32);
            builder.ins().stack_store(
                owner.unwrap_or(null),
                slot,
                base + offset_of!(Writeback, owner) as i32,
            );
        }
        let mut signature = module.make_signature();
        signature.params.extend([AbiParam::new(types::I64); 3]);
        let signature = builder.import_signature(signature);
        let helper = builder
            .ins()
            .iconst(types::I64, commit_owned as *const () as i64);
        let writes_ptr = builder.ins().stack_addr(types::I64, slot, 0);
        let count = builder.ins().iconst(types::I64, writes.len() as i64);
        builder
            .ins()
            .call_indirect(signature, helper, &[self.registers, writes_ptr, count]);
        builder.ins().jump(done, &[]);
        builder.switch_to_block(done);
    }
}

#[repr(C)]
struct Writeback {
    register: usize,
    bits: u64,
    owner: *const JsValue,
}

extern "C" fn commit_owned(registers: *mut JsValue, writes: *const Writeback, count: usize) {
    let mut staged = ArrayVec::<_, MAX_BYTECODES>::new();
    // SAFETY: generated code writes an aligned, bounded array of records. Each
    // owner points to an initialized VM register or ordinary data slot. The
    // region cannot allocate, run JS, or change the heap. Clone every borrowed
    // value before overwriting a register that could keep its source alive.
    for write in unsafe { std::slice::from_raw_parts(writes, count) } {
        let value = match unsafe { write.owner.as_ref() } {
            Some(owner) => owner.clone(),
            None => unsafe { JsValue::from_jit_primitive(write.bits) },
        };
        staged.push((write.register, value));
    }
    for (register, value) in staged {
        // SAFETY: the planner only emits initialized destinations in this frame.
        unsafe { (&mut *registers.add(register)).overwrite(value) };
    }
}

#[cfg(all(test, not(feature = "trace")))]
mod tests {
    use crate::{Context, JsValue, Source, jit::JitThresholds};

    use super::Prototype;

    fn run(context: &mut Context, source: &str) -> JsValue {
        context.eval(Source::from_bytes(source)).expect(source)
    }

    fn compare(source: &str, inputs: &[(&str, bool)]) {
        let mut interpreter = Context::builder().jit(false).build().expect("interpreter");
        let mut optimized = Context::default();
        optimized.set_jit_thresholds(JitThresholds {
            function_entries: 1,
            loop_backedges: 1,
        });
        optimized
            .with_jit_backend_mut(|backend| {
                backend.ssa_prototype = Some(Box::new(Prototype {
                    profile: true,
                    ..Prototype::default()
                }));
            })
            .expect("native backend");
        run(&mut interpreter, source);
        run(&mut optimized, source);

        for &(input, expect_miss) in inputs {
            let before = optimized.jit_stats().expect("JIT stats");
            assert_eq!(
                run(&mut interpreter, input),
                run(&mut optimized, input),
                "{input}"
            );
            let after = optimized.jit_stats().expect("JIT stats");
            if expect_miss {
                assert!(
                    after.ssa_region_misses > before.ssa_region_misses,
                    "{input}: {after:?}"
                );
            } else {
                assert!(
                    after.ssa_region_hits > before.ssa_region_hits,
                    "{input}: {after:?}"
                );
                assert!(
                    after.ssa_bytecodes >= 3 * after.ssa_region_hits,
                    "{after:?}"
                );
            }
        }
    }

    #[test]
    fn integer_regions_restart_on_type_overflow_and_negative_zero() {
        compare(
            r#"
            let finished = 0;
            function add(o) { try { return (o.x + o.y) * 3 - 2; } finally { ++finished; } }
            function product(o) { try { return o.x * o.y; } finally { ++finished; } }
            const numbers = { x: 6, y: 2 };
            for (let i = 0; i < 20; i++) { add(numbers); product(numbers); }
            "#,
            &[
                ("add(numbers) + product(numbers)", false),
                ("numbers.x = 2147483647; add(numbers)", true),
                ("numbers.x = 0; numbers.y = -2; 1 / product(numbers)", true),
                ("numbers.x = 1.5; add(numbers)", true),
                ("numbers.x = NaN; String(add(numbers))", true),
                (
                    "numbers.x = 2n; numbers.y = 3n; try { add(numbers) } catch (e) { e.name }",
                    true,
                ),
                (
                    "let calls = 0; numbers.y = 2; numbers.x = { valueOf() { calls++; return 9; } }; [add(numbers), calls].join()",
                    true,
                ),
            ],
        );
    }

    #[test]
    fn bitwise_and_comparison_regions_deopt_before_coercion() {
        for op in [
            "&", "|", "^", "<<", ">>", ">>>", "===", "!==", "<", "<=", ">", ">=",
        ] {
            let source = format!(
                "let finished = 0;
                 function run(o) {{ try {{ return o.x {op} o.y; }} finally {{ ++finished; }} }}
                 const pair = {{ x: 9, y: 2 }};
                 for (let i = 0; i < 20; i++) run(pair);"
            );
            compare(
                &source,
                &[("run(pair)", false), ("pair.x = 1.5; run(pair)", true)],
            );
            if op == ">>>" {
                compare(&source, &[("pair.x = -1; pair.y = 0; run(pair)", true)]);
            }
        }
    }

    #[test]
    fn increment_and_decrement_restart_before_the_property_write() {
        for (op, limit) in [("++", i32::MAX), ("--", i32::MIN)] {
            let source = format!(
                "let finished = 0;
                 function run(o) {{ try {{ return {op}o.child.x; }} finally {{ ++finished; }} }}
                 const data = {{ child: {{ x: 0 }} }};
                 for (let i = 0; i < 20; i++) run(data);"
            );
            let overflow = format!("data.child.x = {limit}; [run(data), data.child.x].join()");
            compare(&source, &[("run(data)", false), (&overflow, true)]);
        }
    }

    #[test]
    fn slot_owners_survive_writeback_and_shape_changes_take_the_baseline() {
        compare(
            r#"
            let finished = 0;
            function read(o) {
                try { return o.child.child.payload; } finally { ++finished; }
            }
            const root = { child: { child: { payload: 'alive' } } };
            for (let i = 0; i < 20; i++) read(root);
            "#,
            &[
                ("read(root)", false),
                (
                    "root.child.child.payload = Symbol.for('same string'); read(root) === Symbol.for('same string')",
                    false,
                ),
                (
                    "root.child.child.payload = 90000000000000000000n; String(read(root))",
                    false,
                ),
                (
                    "root.child.child.payload = root; read(root) === root",
                    false,
                ),
                ("read({ child: root.child, extra: 0 }) === root", true),
                (
                    "let hits = 0; let exotic = new Proxy(root, { get(t, k) { ++hits; return t[k]; } }); [read(exotic) === root, hits].join()",
                    true,
                ),
                (
                    "let thrown = 0; let result; Object.defineProperty(root.child, 'child', { get() { ++thrown; throw 'accessor'; } }); try { read(root) } catch (e) { result = e } finally { ++thrown } [result, thrown].join()",
                    true,
                ),
            ],
        );
    }

    #[test]
    fn branching_regions_preserve_both_successors() {
        compare(
            r#"
            let finished = 0;
            function branch(o) {
                try {
                    if (o.a < o.b) return 1;
                    if (o.c < o.d) return 2;
                    return 3;
                } finally { ++finished; }
            }
            const data = { a: 0, b: 0, c: 0, d: 0 };
            for (let i = 0; i < 20; i++) branch(data);
            "#,
            &[
                ("data.b = 1; branch(data)", false),
                ("data.a = 2; data.d = 1; branch(data)", false),
                ("data.c = 2; branch(data)", false),
                ("data.a = 0.5; branch(data)", true),
            ],
        );
    }

    #[test]
    fn boolean_guards_and_nullish_branches_preserve_javascript_truthiness() {
        compare(
            r#"
            let finished = 0;
            function truth(o) {
                try { return o.child.value ? 'yes' : 'no'; } finally { ++finished; }
            }
            function optional(o) {
                try { return o.child.value?.result; } finally { ++finished; }
            }
            const flag = { child: { value: true } };
            const nested = { child: { value: { result: 42 } } };
            for (let i = 0; i < 20; i++) { truth(flag); optional(nested); }
            "#,
            &[
                ("flag.child.value = false; truth(flag)", false),
                ("flag.child.value = 'yes'; truth(flag)", true),
                ("optional(nested)", false),
                ("nested.child.value = null; optional(nested)", false),
            ],
        );
    }
}

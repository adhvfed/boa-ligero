//! Batch the equal path of a length-prefixed record scan. The loop kernel
//! proves the inner comparison. Here we prove that a complete match only
//! advances two cursors and increments a writable data property.

use super::*;
use crate::{
    builtins::typed_array::{TypedArray, TypedArrayKind},
    vm::opcode::RegisterOperand as Reg,
};

#[cfg(test)]
thread_local! {
    pub(in super::super::super) static REPEATED_PREFIXES: Cell<usize> = const { Cell::new(0) };
}

struct RepeatedPrefix {
    binding: usize,
    index: Reg,
    cursor: Reg,
    reference: Reg,
    array: Reg,
    header: i32,
    length_offset: i32,
    slot: NativeOwnSnapshot,
}

/// Symbolic values on the single, non-allocating path that we can skip.
/// An input plus a nonnegative offset is also the form of a view index.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Term {
    Unknown,
    Input(Reg, i32),
    Const(i32),
    View,
    Bound,
    Word(Reg, i32),
    End(Reg, i32, i32),
    Width(Reg, i32, i32),
    Matched,
    Equal,
    Length(Reg),
    LastIndex(Reg),
    Last(Reg),
    Field(Reg, usize),
    Increment(Reg, usize),
}

impl RepeatedPrefix {
    fn analyze(
        frame: &Frame<'_>,
        start: usize,
        sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) -> Option<Self> {
        use Primitive as P;
        use Step as S;
        use Term as T;
        let ops = &frame.function.plan.operations;
        let update = ops.get(start.checked_sub(1)?)?;
        let S::Primitive(P::Update(index, source, 1)) = update.step else {
            return None;
        };
        let S::Global(_, binding, None) = ops[start].step else {
            return None;
        };
        if index != source
            || update.next != ops[start].pc
            || update.depth != 0
            || !update.bindings.is_empty()
            || sites.is_empty()
        {
            return None;
        }
        let code = frame.function.code();
        let mut state: [Term; MAX_REGISTERS] =
            std::array::from_fn(|i| T::Input(Reg::new(i as u32), 0));
        let mut pc = ops[start].pc;
        let mut compared = None;
        let mut bound = false;
        let mut previous = None;
        let mut matched = false;
        let mut increment = None;
        let mut iterations = 0;
        let mut fields = Vec::new();
        let mut reads = Vec::new();
        let mut updates = Vec::new();
        let mut arrays = Vec::new();
        // Only follow fallthroughs and forward jumps until the outer latch.
        for _ in 0..80 {
            let pos = ops.binary_search_by_key(&pc, |op| op.pc).ok()?;
            let op = &ops[pos];
            if op.depth != 0 || !op.bindings.is_empty() || !frame.can_return[pos] {
                return None;
            }
            if let Some(site) = sites.get(&pc) {
                if compared.is_some() || !bound {
                    return None;
                }
                let scan = frame.prefix_scan(site)?;
                let [first, second] = scan.bases.map(|r| state[usize::from(r)]);
                let T::Input(reference, 0) = first else {
                    return None;
                };
                let T::Input(cursor, 0) = second else {
                    return None;
                };
                let T::Word(base, offset) = state[usize::from(scan.limit)] else {
                    return None;
                };
                if base != cursor
                    || scan.binding != binding
                    || previous != Some(reference)
                    || state[usize::from(scan.cursor)] != T::Const(0)
                    || offset >= scan.extra
                    || scan.extra <= 0
                {
                    return None;
                }
                compared = Some((reference, cursor, offset, scan.extra));
                let written = site.written_registers();
                for (i, t) in state.iter_mut().enumerate() {
                    if written & (1u64 << i) != 0 {
                        *t = T::Unknown;
                    }
                }
                state[usize::from(scan.cursor)] = T::Matched;
                pc = scan.exit;
                continue;
            }
            let get = |r: Reg| state[usize::from(r)];
            let (dst, value) = match op.step {
                S::Global(dst, b, None) if b == binding => (dst, T::View),
                S::Primitive(P::Constant(dst, bits))
                    if bits & JsValue::JIT_KIND_MASK == JsValue::JIT_INT32_TAG =>
                {
                    (dst, T::Const(bits as i32))
                }
                S::Primitive(P::Move(dst, src)) => (dst, get(src)),
                S::Primitive(P::Update(dst, src, 1)) => (
                    dst,
                    match get(src) {
                        T::Input(r, k) => {
                            updates.push(r);
                            T::Input(r, k + 1)
                        }
                        T::Field(r, name) => T::Increment(r, name),
                        _ => return None,
                    },
                ),
                S::LoadIndexed(dst, obj, key, _) => (
                    dst,
                    match (get(obj), get(key)) {
                        (T::View, T::Const(0)) => T::Bound,
                        (T::View, T::Input(r, k)) => {
                            reads.push((r, k));
                            T::Word(r, k)
                        }
                        (T::Input(r, 0), T::LastIndex(a)) if r == a => T::Last(a),
                        _ => return None,
                    },
                ),
                S::Primitive(P::IntegerBranch(lhs, rhs, IntCC::SignedGreaterThanOrEqual))
                    if get(lhs) == T::Input(index, 0) && get(rhs) == T::Bound && !bound =>
                {
                    bound = true;
                    pc = op.next;
                    continue;
                }
                S::LoopIteration => {
                    iterations += 1;
                    pc = op.next;
                    continue;
                }
                S::Primitive(P::Binary(dst, lhs, rhs, Binary::Add)) => (
                    dst,
                    match (get(lhs), get(rhs)) {
                        (T::Input(a, k), T::Word(b, n)) if a == b => T::End(a, n, k),
                        (T::Word(a, n), T::Const(k)) => T::Width(a, n, k),
                        _ => return None,
                    },
                ),
                S::Equal(dst, l, r, Equality::Strict, false) if get(l) == T::Matched => {
                    let (_, base, n, k) = compared?;
                    if get(r) != T::Width(base, n, k) {
                        return None;
                    }
                    (dst, T::Equal)
                }
                S::Primitive(P::BooleanBranch(test, false)) => {
                    match get(test) {
                        T::Input(r, 0) if previous.is_none() => previous = Some(r),
                        T::Equal if !matched => matched = true,
                        _ => return None,
                    }
                    pc = op.next;
                    continue;
                }
                S::Length(dst, arr, _) => {
                    let T::Input(r, 0) = get(arr) else {
                        return None;
                    };
                    arrays.push(r);
                    (dst, T::Length(r))
                }
                S::Primitive(P::Binary(dst, l, r, Binary::Sub)) if get(r) == T::Const(1) => {
                    let T::Length(a) = get(l) else { return None };
                    (dst, T::LastIndex(a))
                }
                S::Load(dst, receiver, ic) => {
                    let T::Last(a) = get(receiver) else {
                        return None;
                    };
                    fields.push(ic);
                    (dst, T::Field(a, ic))
                }
                S::Store(obj, src, ic) if matched && increment.is_none() => {
                    let T::Increment(a, read) = get(src) else {
                        return None;
                    };
                    if get(obj) != T::Last(a) || code.ic[ic].name != code.ic[read].name {
                        return None;
                    }
                    increment = Some((a, ic));
                    pc = op.next;
                    continue;
                }
                S::Jump if op.target == Some(update.pc) => {
                    let (reference, cursor, length_offset, header) = compared?;
                    let (array, ic) = increment?;
                    // No changed temporary may escape to the next iteration
                    // or to a side exit on its first condition.
                    if reads.iter().any(|&(r, k)| r != cursor || k >= header)
                        || updates.iter().any(|&r| r != cursor)
                        || fields
                            .iter()
                            .any(|&read| code.ic[read].name != code.ic[ic].name)
                        || arrays.iter().any(|&r| r != array)
                        || code.ic[ic].name == PROTOTYPE
                        || iterations != 1
                        || get(cursor) != T::End(cursor, length_offset, header)
                        || [index, reference, array].contains(&cursor)
                        || [reference, array].contains(&index)
                        || reference == array
                        || state.iter().enumerate().any(|(i, t)| {
                            let r = Reg::new(i as u32);
                            update.live & (1u64 << i) != 0 && r != cursor && *t != T::Input(r, 0)
                        })
                    {
                        return None;
                    }
                    let slot = code.ic[ic].native_own_snapshots().into_iter().find(|s| {
                        s.writable
                            && s.is_ordinary_vtable()
                            && s.slot_rep() == crate::object::shape::shared_shape::SlotRep::Int32
                    })?;
                    return Some(Self {
                        binding,
                        index,
                        cursor,
                        reference,
                        array,
                        header,
                        length_offset,
                        slot,
                    });
                }
                S::Jump if op.target? > pc => {
                    pc = op.target?;
                    continue;
                }
                _ => return None,
            };
            state[usize::from(dst)] = value;
            pc = op.next;
        }
        None
    }
}

impl Emitter<'_, '_> {
    pub(super) fn emit_repeated_prefix(
        &mut self,
        frame: &Frame<'_>,
        start: usize,
        sites: &FxHashMap<u32, &runtime::loops::Site>,
    ) {
        if self.preemption_checks || !self.allow_speculate_ic {
            return;
        }
        let Some(plan) = RepeatedPrefix::analyze(frame, start, sites) else {
            return;
        };
        let reg = |r: Reg| frame.registers[usize::from(r)];
        if ![plan.cursor, plan.index]
            .iter()
            .all(|&r| matches!(reg(r), RegSlot::Boxed(_) | RegSlot::I32(_)))
            || frame
                .virtual_array_of(frame.classes.register(start, plan.array))
                .is_some()
            || Self::binding_view(frame, plan.binding) != Some(TypedArrayKind::Int32)
            || self.const_shared_shapes.contains(&plan.slot.shape())
        {
            return;
        }
        #[cfg(test)]
        REPEATED_PREFIXES.set(REPEATED_PREFIXES.get() + 1);
        // Retry the ordinary condition after any guard failure or after
        // committing a complete batch. No references escape this block.
        let resume = self.builder.create_block();
        let i = self.read_i32(reg(plan.index), KnownType::Any, resume);
        let next = self.read_i32(reg(plan.cursor), KnownType::Any, resume);
        let previous = self.read_i32(reg(plan.reference), KnownType::Any, resume);
        let empty = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, previous, 0);
        self.check(empty, resume);
        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, i, 0);
        self.check(negative, resume);
        let offset = self
            .builder
            .ins()
            .iconst(types::I32, i64::from(plan.length_offset));
        let (last, overflow) = self.builder.ins().sadd_overflow(previous, offset);
        self.check(overflow, resume);
        let ptr = self.checked_lexical_slot(frame, plan.binding, resume);
        let view = self.builder.ins().load(WORD, MemFlags::trusted(), ptr, 0);
        let (base, key, tag, length) = self.typed_array_access(view, false, last, resume, None);
        let changed = self.builder.ins().icmp_imm(
            IntCC::NotEqual,
            tag,
            i64::from(TypedArray::jit_kind_for(TypedArrayKind::Int32)),
        );
        self.check(changed, resume);
        let bound = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), base, 0);
        let finished = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, i, bound);
        self.check(finished, resume);
        let extra = self.builder.ins().isub(bound, i);
        let bytes = self.builder.ins().ishl_imm(key, 2);
        let addr = self.builder.ins().iadd(base, bytes);
        let count = self
            .builder
            .ins()
            .load(types::I32, MemFlags::trusted(), addr, 0);
        let negative = self.builder.ins().icmp_imm(IntCC::SignedLessThan, count, 0);
        self.check(negative, resume);
        let width = self.builder.ins().iadd_imm(count, i64::from(plan.header));
        let previous = self.builder.ins().uextend(WORD, previous);
        let range = self.builder.ins().uextend(WORD, width);
        let end = self.builder.ins().iadd(previous, range);
        let too_long =
            self.builder
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThan, end, i64::from(i32::MAX));
        self.check(too_long, resume);
        let truncated = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, end, length);
        self.check(truncated, resume);
        let bytes = self.builder.ins().ishl_imm(previous, 2);
        let reference = self.builder.ins().iadd(base, bytes);
        let array = reg(plan.array).get_pair(self.builder);
        let receiver = self.last_dense_element(array.bits, resume);
        let target = WriteReceiver::emit(self.builder, resume, receiver, false, true);
        let shape = self
            .builder
            .ins()
            .band_imm(target.shape, !(Shape::JIT_INLINE_STORAGE_BIT as i64));
        let entry = &plan.slot;
        let changed = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, shape, entry.shape() as i64);
        self.check(changed, resume);
        let slot = target.indexed_slot(self.builder, entry.index);
        let old = self.builder.ins().load(WORD, MemFlags::trusted(), slot, 0);
        let old = self.integer(Pair { bits: old }, resume);
        let (end, copies) = self.count_copies(base, length, reference, next, width, extra);
        self.require_nonzero(copies, resume);
        let (count, overflow) = self.builder.ins().sadd_overflow(old, copies);
        self.check(overflow, resume);
        let count = self.integer_value(count);
        // This is an own writable int32-to-int32 overwrite. It cannot
        // replace an owning value, create an old-to-young edge or widen
        // the field representation. Keep the shape alive in the artifact.
        self.record_field_rep(entry.shared_shape(), entry.index, entry.slot_rep());
        self.spec_written_shapes.push(entry.shape());
        self.clobber_shared_global_values_for(entry.shape(), entry.index);
        self.invalidate_slot_cache_all();
        self.builder
            .ins()
            .store(MemFlags::trusted(), count.bits, slot, 0);
        let index = self.builder.ins().iadd(i, copies);
        reg(plan.index).set_i32(self.builder, index);
        reg(plan.cursor).set_i32(self.builder, end);
        if let Some(iterations) = frame.loop_iterations {
            let old = self.builder.use_var(iterations);
            let width = self.builder.ins().uextend(WORD, width);
            let trips = self.builder.ins().iadd_imm(width, 1);
            let n = self.builder.ins().uextend(WORD, copies);
            let extra = self.builder.ins().imul(trips, n);
            let total = self.builder.ins().iadd(old, extra);
            self.builder.def_var(iterations, total);
        }
        self.builder.ins().jump(resume, &[]);
        self.builder.switch_to_block(resume);
    }
    /// Count complete copies starting at `next`. The reference range and
    /// the full view are already checked. Hoist the upper bound for each
    /// record and stop *before* a different or truncated record.
    fn count_copies(
        &mut self,
        base: Value,
        length: Value,
        reference: Value,
        next: Value,
        width: Value,
        maximum: Value,
    ) -> (Value, Value) {
        let outer = self.builder.create_block();
        let inner = self.builder.create_block();
        let advance = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(outer, WORD);
        self.builder.append_block_param(outer, types::I32);
        self.builder.append_block_param(inner, WORD);
        let ceiling = self.word(i32::MAX as usize);
        let ceiling = self.builder.ins().umin(length, ceiling);
        let width = self.builder.ins().uextend(WORD, width);
        let offset = self.builder.ins().uextend(WORD, next);
        let zero = self.word(0);
        let count = self.builder.ins().iconst(types::I32, 0);
        self.builder
            .ins()
            .jump(outer, &[offset.into(), count.into()]);
        self.builder.switch_to_block(outer);
        let pos = self.builder.block_params(outer)[0];
        let copies = self.builder.block_params(outer)[1];
        let enough = self.builder.ins().icmp(IntCC::Equal, copies, maximum);
        self.check(enough, done);
        let end = self.builder.ins().iadd(pos, width);
        let truncated = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, end, ceiling);
        self.check(truncated, done);
        let bytes = self.builder.ins().ishl_imm(pos, 2);
        let record = self.builder.ins().iadd(base, bytes);
        self.builder.ins().jump(inner, &[zero.into()]);
        self.builder.switch_to_block(inner);
        let j = self.builder.block_params(inner)[0];
        let bytes = self.builder.ins().ishl_imm(j, 2);
        let [lhs, rhs] = [reference, record].map(|p| {
            let addr = self.builder.ins().iadd(p, bytes);
            self.builder
                .ins()
                .load(types::I32, MemFlags::trusted(), addr, 0)
        });
        let different = self.builder.ins().icmp(IntCC::NotEqual, lhs, rhs);
        self.check(different, done);
        let j = self.builder.ins().iadd_imm(j, 1);
        let more = self.builder.ins().icmp(IntCC::UnsignedLessThan, j, width);
        self.builder
            .ins()
            .brif(more, inner, &[j.into()], advance, &[]);
        self.builder.switch_to_block(advance);
        let inc = self.builder.ins().iadd_imm(copies, 1);
        self.builder.ins().jump(outer, &[end.into(), inc.into()]);
        self.builder.switch_to_block(done);
        (self.builder.ins().ireduce(types::I32, pos), copies)
    }
}

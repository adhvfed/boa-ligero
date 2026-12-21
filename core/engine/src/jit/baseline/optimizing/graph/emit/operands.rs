//! Small operand helpers, preemption checks and spilling.

use super::*;

fn stack_slot(builder: &mut FunctionBuilder<'_>, size: u32) -> StackSlot {
    builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3))
}

/// A single machine-frame buffer for mutually exclusive uses. Cranelift
/// assigns stack offsets after emission, so each use can grow the same slot.
#[derive(Default)]
pub(super) struct ScratchSlot(Option<StackSlot>);

impl ScratchSlot {
    pub(super) fn address(&mut self, builder: &mut FunctionBuilder<'_>, bytes: usize) -> Value {
        let size = u32::try_from(bytes).expect("bounded JIT stack buffer");
        let slot = *self.0.get_or_insert_with(|| stack_slot(builder, size));
        let data = &mut builder.func.sized_stack_slots[slot];
        data.size = data.size.max(size);
        builder.ins().stack_addr(WORD, slot, 0)
    }

    /// Only for synchronous consumers. The activation or caller retains
    /// ownership while the helper borrows the raw NaN-boxed words.
    pub(super) fn borrowed_values(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        count: usize,
    ) -> Value {
        self.address(builder, count * size_of::<JsValue>())
    }

    pub(super) fn values(&mut self, builder: &mut FunctionBuilder<'_>, count: usize) -> Value {
        self.address(builder, count * size_of::<NativeValue>())
    }
}

#[derive(Default)]
pub(super) struct ActiveFrameSlots {
    pub(super) record: ScratchSlot,
    pub(super) inputs: ScratchSlot,
}

impl Emitter<'_, '_> {
    pub(super) fn word(&mut self, value: usize) -> Value {
        self.builder.ins().iconst(WORD, value as i64)
    }

    pub(super) fn emit_preemption_check(&mut self, miss: Block) {
        if !self.preemption_checks {
            return;
        }
        let countdown_offset = offset_of!(Context, preemption_countdown) as i32;
        let remaining = self.builder.ins().load(
            types::I32,
            MemFlags::trusted(),
            self.context,
            countdown_offset,
        );
        let decremented = self.builder.ins().iadd_imm(remaining, -1);
        self.builder.ins().store(
            MemFlags::trusted(),
            decremented,
            self.context,
            countdown_offset,
        );
        let expired = self
            .builder
            .ins()
            .icmp_imm(IntCC::SignedLessThanOrEqual, decremented, 0);
        let slow = self.builder.create_block();
        let passed = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.ins().brif(expired, slow, &[], passed, &[]);

        self.builder.switch_to_block(slow);
        let preempted = self.helper(
            self.signatures.preemption,
            runtime::check_preemption as *const () as usize,
            &[self.activation],
        );
        self.builder.ins().brif(preempted, miss, &[], passed, &[]);

        self.builder.switch_to_block(passed);
    }

    pub(super) fn immediate(&mut self, value: u64) -> Pair {
        Pair {
            bits: self.word(value as usize),
        }
    }

    pub(super) fn stack(&mut self, size: usize) -> StackSlot {
        stack_slot(
            self.builder,
            u32::try_from(size).expect("bounded JIT stack slot"),
        )
    }

    /// Spill borrowed inputs for a synchronous helper. The next call can reuse the slot.
    pub(super) fn spill_borrowed_values<T: Copy>(
        &mut self,
        inputs: &[T],
        load: impl Fn(T, &mut FunctionBuilder<'_>) -> Pair,
    ) -> Value {
        let address = self.call_inputs.borrowed_values(self.builder, inputs.len());
        for (index, &input) in inputs.iter().enumerate() {
            load(input, self.builder).store_bits(self.builder, address, index);
        }
        address
    }

    /// Check stack headroom before any observable effects of the call.
    /// The location of a reused input slot within the frame is arbitrary.
    pub(super) fn check_stack_floor(&mut self, miss: Block) {
        // The floor is fixed when the native activation is created.
        let limit = self.builder.ins().load(
            WORD,
            IMMUTABLE_WORD,
            self.activation,
            offset_of!(Activation, stack_floor) as i32,
        );
        let sp = self.builder.ins().get_stack_pointer(WORD);
        let overflow = self.builder.ins().icmp(IntCC::UnsignedLessThan, sp, limit);
        self.check(overflow, miss);
    }

    pub(super) fn call_input_area(&mut self, count: usize, miss: Block) -> Value {
        self.check_stack_floor(miss);
        self.call_inputs.values(self.builder, count)
    }

    pub(super) fn spill_call_inputs(&mut self, values: &[Pair], miss: Block) -> Value {
        let address = self.call_input_area(values.len(), miss);
        for (index, value) in values.iter().copied().enumerate() {
            value.store(self.builder, address, index);
        }
        address
    }

    /// The caller owns the immutable input record until this entry returns.
    /// Tail calls rewrite a separate local copy. Only the words in the record
    /// are immutable, not the objects or slots they reference.
    pub(super) fn inputs(&mut self, input: Value, fast: &[Value; 3], argc: usize) -> Vec<Pair> {
        (0..argc + 2)
            .map(|index| {
                let fast_bits = match index {
                    0 => Some(fast[0]),
                    2 => Some(fast[1]),
                    3 => Some(fast[2]),
                    _ => None,
                };
                Pair::load_record(self.builder, input, index, IMMUTABLE_WORD, fast_bits)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_space_tracks_peak_size_and_keeps_live_buffers_separate() {
        let mut function = cranelift_codegen::ir::Function::new();
        let mut context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut function, &mut context);
        let entry = builder.create_block();
        builder.switch_to_block(entry);
        let mut state = ScratchSlot::default();
        let mut inputs = ScratchSlot::default();
        state.values(&mut builder, 2);
        inputs.values(&mut builder, 5);
        state.address(&mut builder, 27 * size_of::<*const JsValue>());
        state.values(&mut builder, 3);
        builder.ins().return_(&[]);
        builder.seal_all_blocks();
        builder.finalize();
        assert_eq!(function.sized_stack_slots.len(), 2);
        assert_eq!(
            function.sized_stack_slots[state.0.expect("state slot")].size as usize,
            27 * size_of::<*const JsValue>()
        );
        assert_eq!(
            function.sized_stack_slots[inputs.0.expect("input slot")].size as usize,
            5 * size_of::<NativeValue>()
        );
    }
}

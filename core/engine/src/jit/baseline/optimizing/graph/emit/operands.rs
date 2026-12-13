//! Small operand helpers, preemption checks and spilling.

use super::*;

impl Emitter<'_, '_> {
    pub(super) fn word(&mut self, value: usize) -> Value {
        self.builder.ins().iconst(WORD, value as i64)
    }

    pub(super) fn emit_preemption_check(&mut self, miss: Block) {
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
            owner: self.word(0),
        }
    }

    pub(super) fn stack(&mut self, size: usize) -> StackSlot {
        self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size as u32,
            3,
        ))
    }

    pub(super) fn values(&mut self, count: usize) -> Value {
        let slot = self.stack(count * size_of::<NativeValue>());
        self.builder.ins().stack_addr(WORD, slot, 0)
    }

    pub(super) fn exit_virtual_values_ptr(&mut self, count: usize) -> Value {
        let slot = if let Some(&slot) = self.exit_virtual_slots.get(&count) {
            slot
        } else {
            let slot = self.stack(count * size_of::<NativeValue>());
            self.exit_virtual_slots.insert(count, slot);
            slot
        };
        self.builder.ins().stack_addr(WORD, slot, 0)
    }

    pub(super) fn spill_values(&mut self, values: &[Pair]) -> Value {
        let address = self.values(values.len());
        for (index, value) in values.iter().copied().enumerate() {
            value.store(self.builder, address, index);
        }
        address
    }

    pub(super) fn inputs(&mut self, input: Value, fast: &[Value; 3], argc: usize) -> Vec<Pair> {
        (0..argc + 2)
            .map(|index| {
                let fast_bits = match index {
                    0 => Some(fast[0]),
                    2 => Some(fast[1]),
                    3 => Some(fast[2]),
                    _ => None,
                };
                if let Some(bits) = fast_bits {
                    let offset = (index * size_of::<NativeValue>()) as i32;
                    let owner = self.builder.ins().load(
                        WORD,
                        MemFlags::trusted(),
                        input,
                        offset + offset_of!(NativeValue, owner) as i32,
                    );
                    Pair { bits, owner }
                } else {
                    Pair::load(self.builder, input, index)
                }
            })
            .collect()
    }
}

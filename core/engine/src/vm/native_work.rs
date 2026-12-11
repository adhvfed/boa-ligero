//! Work that a built-in does without running bytecode.
//!
//! The interpreter checks the instruction budget and the execution deadline
//! between two bytecode instructions. A built-in that loops over data that a
//! page controls, such as a long string, a long array or a regular expression
//! that backtracks, can run far longer than one instruction. It charges that
//! work with [`Context::charge_native_work`], in units of one element, one
//! code unit or one step of the regular expression engine. The charge spends
//! the budget at [`WORK_UNITS_PER_INSTRUCTION`] units per instruction, and
//! counts down to the next read of the clock like that many instructions.
//!
//! JavaScript that a built-in calls charges its own instructions. Only the
//! work of the built-in itself is charged here.

use crate::{Context, JsResult, error::EngineError};

/// The units of native work that cost one instruction of the budget.
///
/// An instruction of the interpreter takes about 5 nanoseconds on the machines
/// this was measured on. Copying or scanning one code unit takes about 0.05,
/// writing one array element about 1.5, and one backtrack of the regular
/// expression engine, which counts as 16 units, about 15. So a budget limits
/// the time of native work at most a few times less than the time of bytecode,
/// and usually more.
pub(crate) const WORK_UNITS_PER_INSTRUCTION: u64 = 16;

/// The most units that a built-in does between two charges, when it can split
/// its work freely, like a copy of memory. This is well under a millisecond of
/// work, so the deadline is checked often enough, and a charge costs nothing
/// in comparison.
pub(crate) const NATIVE_WORK_CHUNK: usize = 1 << 20;

impl Context {
    /// Charges `units` of work that a native function of the host has done
    /// without running bytecode, like [`Self::charge_native_work`] does for a
    /// built-in. A host calls this for work whose length a page controls, such
    /// as `WebAssembly` code that it runs. One unit is work of about a twentieth
    /// of a nanosecond to a nanosecond: one byte copied, or one instruction of
    /// that code.
    ///
    /// Fails when the instruction budget does not cover the work, when the
    /// execution deadline has passed, and after
    /// [`InterruptHandle::interrupt`](crate::context::InterruptHandle::interrupt).
    /// The host then stops the work and returns the error from its native
    /// function. A script cannot catch it.
    ///
    /// The clock and the interrupt flag are read when the charge is worth
    /// more than 128 instructions. A host that does not know yet how much
    /// work it has done calls [`Self::check_deadline_and_interrupt`] while it
    /// works.
    ///
    /// # Errors
    ///
    /// Returns the error that stops the script.
    #[inline]
    pub fn charge_host_work(&mut self, units: u64) -> Result<(), EngineError> {
        self.charge_native_work(units)
    }

    /// Reads the clock and the interrupt flag now, and charges nothing. A
    /// host calls this from time to time while a native function of its own
    /// does long work, so that the work stops at the execution deadline and
    /// after [`InterruptHandle::interrupt`](crate::context::InterruptHandle::interrupt).
    ///
    /// Costs one check of a flag when there is no deadline and no interrupt
    /// handle.
    ///
    /// # Errors
    ///
    /// Returns the error that stops the script.
    pub fn check_deadline_and_interrupt(&mut self) -> Result<(), EngineError> {
        if !self.requires_execution_checkpoints() {
            return Ok(());
        }
        // The countdown to the next read counts the prepaid instructions.
        self.give_back_prepaid_instructions();
        self.execution_deadline_check_countdown = 0;
        self.check_execution_deadline()
    }

    /// The units of host work that the remaining instruction budget covers, or
    /// `None` without a budget. A charge of this many units with
    /// [`Self::charge_host_work`] leaves a budget of zero.
    #[inline]
    #[must_use]
    pub const fn host_work_remaining(&self) -> Option<u64> {
        match self.instruction_budget_remaining() {
            Some(instructions) => Some(
                (instructions as u64)
                    .saturating_mul(WORK_UNITS_PER_INSTRUCTION)
                    .saturating_sub(self.native_work_carry as u64),
            ),
            None => None,
        }
    }

    /// Charges `units` of work that a built-in does, or is about to do,
    /// without running bytecode. Fails with the error of the interpreter when
    /// the deadline has passed or the budget does not cover the work. Then the
    /// built-in stops and returns the error, and the remaining budget is zero.
    ///
    /// Costs one check of a flag when there is no budget and no deadline.
    #[inline]
    pub(crate) fn charge_native_work(&mut self, units: u64) -> Result<(), EngineError> {
        if !self.requires_execution_checkpoints() {
            return Ok(());
        }
        // Work worth less than an instruction only adds to the carry.
        let total = u64::from(self.native_work_carry) + units.min(WORK_UNITS_PER_INSTRUCTION);
        if total < WORK_UNITS_PER_INSTRUCTION {
            // The total is below the rate, which fits a `u8`.
            self.native_work_carry = total as u8;
            return Ok(());
        }
        self.charge_native_work_with_checkpoints(units)
    }

    #[inline(never)]
    fn charge_native_work_with_checkpoints(&mut self, units: u64) -> Result<(), EngineError> {
        let total = u64::from(self.native_work_carry).saturating_add(units);
        // The remainder is below the rate, which fits a `u8`.
        self.native_work_carry = (total % WORK_UNITS_PER_INSTRUCTION) as u8;
        self.charge_native_instructions_with_checkpoints(total / WORK_UNITS_PER_INSTRUCTION)
    }

    /// Counts `count` iterations of a loop in a built-in toward the loop limit,
    /// like [`Self::consume_loop_iterations`], and charges one instruction for
    /// each. An iteration of such a loop reads or writes a property or converts
    /// a value, which costs about as much as the instruction that would do it.
    #[inline]
    pub(crate) fn consume_native_loop_iterations(&mut self, count: u64) -> JsResult<()> {
        self.consume_loop_iterations(count)?;
        if self.requires_execution_checkpoints() {
            self.charge_native_instructions_with_checkpoints(count)?;
        }
        Ok(())
    }

    /// Charges `count` instructions for work that a built-in does without
    /// running bytecode, in steps that each cost about one instruction, like
    /// a comparison in a sort.
    #[inline]
    pub(crate) fn charge_native_instructions(&mut self, count: u64) -> Result<(), EngineError> {
        if !self.requires_execution_checkpoints() {
            return Ok(());
        }
        self.charge_native_instructions_with_checkpoints(count)
    }

    #[inline(never)]
    fn charge_native_instructions_with_checkpoints(
        &mut self,
        instructions: u64,
    ) -> Result<(), EngineError> {
        if instructions == 0 {
            return Ok(());
        }
        self.give_back_prepaid_instructions();
        if self.execution_deadline.is_some() {
            let countdown = u64::from(self.execution_deadline_check_countdown);
            if instructions > countdown {
                // A dispatch would have read the clock during this work.
                self.execution_deadline_check_countdown = 0;
                self.check_execution_deadline()?;
            } else {
                // `instructions` is at most the countdown, which is a `u8`.
                self.execution_deadline_check_countdown -= instructions as u8;
            }
        }
        // The instructions that the interpreter loop paid for in advance stay
        // paid, unless the budget needs them to cover this work.
        if self
            .instruction_budget_remaining
            .is_some_and(|remaining| (remaining as u64) < instructions)
        {
            self.give_back_prepaid_instructions();
        }
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            let Some(left) = (*remaining as u64).checked_sub(instructions) else {
                *remaining = 0;
                return Err(EngineError::NoInstructionsRemain);
            };
            *remaining = left as usize;
        }
        Ok(())
    }
}

const _: () = assert!(WORK_UNITS_PER_INSTRUCTION <= u8::MAX as u64);

//! Instructions that the metered interpreter loop pays for in advance.
//!
//! With an instruction budget or an execution deadline, every dispatch has to
//! spend one instruction of the budget and one tick of the deadline countdown.
//! The metered copy of the interpreter loop does it for a batch of dispatches
//! at once. It keeps the dispatches that it has paid for but not run in
//! [`Context::prepaid_instructions`] and spends them one at a time.
//!
//! The budget that remains is the budget in `instruction_budget_remaining`
//! plus the prepaid instructions. The loop pays only for instructions that the
//! budget has and that end before the next clock read, so it stops at the same
//! instruction and reads the clock at the same instruction as one charge for
//! each dispatch. The prepaid instructions that the loop has not run go back
//! to the budget and the countdown when the loop ends, when other code runs
//! that changes or reads them directly, and when the deadline or the budget
//! changes.

use crate::Context;

/// The most dispatches that one payment covers.
#[cfg(not(feature = "trace"))]
const BATCH: u32 = 32;

impl Context {
    /// Charges this dispatch like [`Context::consume_instruction_budget`], and
    /// pays for the next dispatches in advance. Only called with nothing
    /// prepaid.
    #[cfg(not(feature = "trace"))]
    #[inline(never)]
    pub(crate) fn refill_prepaid_instructions(&mut self) -> Result<(), crate::error::EngineError> {
        debug_assert_eq!(self.prepaid_instructions, 0);
        self.consume_instruction_budget()?;
        if !self.requires_execution_checkpoints() {
            return Ok(());
        }
        let mut batch = BATCH;
        if let Some(remaining) = self.instruction_budget_remaining {
            batch = batch.min(u32::try_from(remaining).unwrap_or(u32::MAX));
        }
        if self.execution_deadline.is_some() {
            batch = batch.min(u32::from(self.execution_deadline_check_countdown));
        }
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            *remaining -= batch as usize;
        }
        if self.execution_deadline.is_some() {
            // The batch is at most the countdown, which is a `u8`.
            self.execution_deadline_check_countdown -= batch as u8;
        }
        self.prepaid_instructions = batch;
        #[cfg(test)]
        super::clock_probe::refill();
        Ok(())
    }

    /// Returns the prepaid instructions that have not run to the budget and to
    /// the deadline countdown.
    #[inline]
    pub(crate) fn give_back_prepaid_instructions(&mut self) {
        if self.prepaid_instructions == 0 {
            return;
        }
        let unspent = std::mem::take(&mut self.prepaid_instructions);
        #[cfg(test)]
        super::clock_probe::give_back(unspent);
        if let Some(remaining) = &mut self.instruction_budget_remaining {
            *remaining += unspent as usize;
        }
        if self.execution_deadline.is_some() {
            // The countdown was at least this large before the payment.
            self.execution_deadline_check_countdown += unspent as u8;
        }
    }
}

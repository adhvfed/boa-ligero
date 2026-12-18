use super::RegisterOperand;
use crate::{Context, JsResult, vm::opcode::Operation};

/// `ToPropertyKey` implements the Opcode Operation for `Opcode::ToPropertyKey`
///
/// Operation:
///  - Call `ToPropertyKey` on the value on the stack.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ToPropertyKey;

impl ToPropertyKey {
    #[inline(always)]
    pub(super) fn operation(
        (value, dst): (RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(value.into()).clone();
        let key = value.to_property_key(context)?;
        context.vm.set_register(dst.into(), key.into());
        Ok(())
    }
}

impl Operation for ToPropertyKey {
    const NAME: &'static str = "ToPropertyKey";
    const INSTRUCTION: &'static str = "INST - ToPropertyKey";
    const COST: u8 = 2;
}

/// Apply ECMAScript `ToString` at the point a template substitution is evaluated.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CoerceToString;

impl CoerceToString {
    #[inline(always)]
    pub(super) fn operation(
        (src, dst): (RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let value = context.vm.get_register(src.into());
        if u32::from(src) == u32::from(dst) && value.is_string() {
            return Ok(());
        }
        let string = value.clone().to_string(context)?;
        context.vm.set_register(dst.into(), string.into());
        Ok(())
    }
}

impl Operation for CoerceToString {
    const NAME: &'static str = "CoerceToString";
    const INSTRUCTION: &'static str = "INST - CoerceToString";
    const COST: u8 = 2;
}

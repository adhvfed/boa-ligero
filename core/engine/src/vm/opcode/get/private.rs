use crate::{
    Context, JsExpect, JsResult,
    environments::ResolvedPrivateName,
    vm::opcode::{IndexOperand, Operation, RegisterOperand},
};

/// Resolve a private name that the running code block uses, with its cache.
///
/// `index` is the position of the name's cache in the code block.
#[inline(always)]
pub(crate) fn resolve_private_name_reference(
    index: IndexOperand,
    context: &Context,
) -> JsResult<ResolvedPrivateName> {
    let frame = context.vm.frame();
    let code = frame.code_block();
    let cache = &code.private_name_caches[usize::from(index)];
    Ok(frame
        .environments
        .resolve_private_identifier_cached(code.constant_string_ref(cache.name as usize), cache)
        .js_expect("private name must be in environment")?)
}

/// `GetPrivateField` implements the Opcode Operation for `Opcode::GetPrivateField`
///
/// Operation:
///  - Get a private property by name from an object and store it in dst.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GetPrivateField;

impl GetPrivateField {
    #[inline(always)]
    pub(crate) fn operation(
        (dst, object, index): (RegisterOperand, RegisterOperand, IndexOperand),
        context: &mut Context,
    ) -> JsResult<()> {
        let object = context.vm.get_register(object.into()).clone();
        let object = object.to_object(context)?;
        let name = resolve_private_name_reference(index, context)?;

        let result = object.private_get(&name, context)?;
        context.vm.set_register(dst.into(), result);
        Ok(())
    }
}

impl Operation for GetPrivateField {
    const NAME: &'static str = "GetPrivateField";
    const INSTRUCTION: &'static str = "INST - GetPrivateField";
    const COST: u8 = 4;
}

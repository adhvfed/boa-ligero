use super::RegisterOperand;
use crate::{Context, JsString, vm::opcode::Operation};
use arrayvec::ArrayVec;

/// Concatenate an inclusive range of string registers without running user code.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConcatStrings;

impl ConcatStrings {
    #[inline(always)]
    pub(super) fn operation(
        (dst, first, last): (RegisterOperand, RegisterOperand, RegisterOperand),
        context: &mut Context,
    ) {
        const INLINE: usize = 8;
        let first = usize::from(first);
        let last = usize::from(last);
        debug_assert!(first < last);
        // The compiler converts substitutions before this instruction. All
        // registers stay live and unchanged until the result is complete.
        let borrow = |index| {
            context
                .vm
                .get_register(index)
                .as_string_borrowed()
                .expect("template part must be a string")
        };
        let result = match last - first {
            1 => JsString::concat(borrow(first).as_str(), borrow(last).as_str()),
            2 => JsString::concat_array(&[
                borrow(first).as_str(),
                borrow(first + 1).as_str(),
                borrow(last).as_str(),
            ]),
            n if n < INLINE => {
                let strings: ArrayVec<_, INLINE> = (first..=last).map(borrow).collect();
                let parts: ArrayVec<_, INLINE> = strings.iter().map(|s| s.as_str()).collect();
                JsString::concat_array(&parts)
            }
            _ => {
                let strings: Vec<_> = (first..=last).map(borrow).collect();
                let parts: Vec<_> = strings.iter().map(|s| s.as_str()).collect();
                JsString::concat_array(&parts)
            }
        };
        context.vm.set_register(dst.into(), result.into());
    }
}

impl Operation for ConcatStrings {
    const NAME: &'static str = "ConcatStrings";
    const INSTRUCTION: &'static str = "INST - ConcatStrings";
    const COST: u8 = 6;
}

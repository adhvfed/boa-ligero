use super::RegisterOperand;
use crate::{Context, JsString, JsValue, vm::opcode::Operation};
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
        let count = last - first + 1;
        let result = match count {
            2 => JsString::concat(borrow(first).as_str(), borrow(last).as_str()),
            3 => JsString::concat_array(&[
                borrow(first).as_str(),
                borrow(first + 1).as_str(),
                borrow(last).as_str(),
            ]),
            _ => Self::join_many((0..count).map(|offset| context.vm.get_register(first + offset)))
                .expect("template parts must be strings"),
        };
        context.vm.set_register(dst.into(), result.into());
    }

    /// Join an already converted range. The optimizing tier can resume the
    /// original instruction if a speculative input is not a string.
    pub(crate) fn join_many<'a>(
        values: impl ExactSizeIterator<Item = &'a JsValue>,
    ) -> Option<JsString> {
        const INLINE: usize = 8;
        if values.len() <= INLINE {
            let mut strings = ArrayVec::<_, INLINE>::new();
            for value in values {
                strings.push(value.as_string_borrowed()?);
            }
            let parts: ArrayVec<_, INLINE> = strings.iter().map(|s| s.as_str()).collect();
            Some(JsString::concat_array(&parts))
        } else {
            let mut strings = Vec::with_capacity(values.len());
            for value in values {
                strings.push(value.as_string_borrowed()?);
            }
            let parts: Vec<_> = strings.iter().map(|s| s.as_str()).collect();
            Some(JsString::concat_array(&parts))
        }
    }
}

impl Operation for ConcatStrings {
    const NAME: &'static str = "ConcatStrings";
    const INSTRUCTION: &'static str = "INST - ConcatStrings";
    const COST: u8 = 6;
}

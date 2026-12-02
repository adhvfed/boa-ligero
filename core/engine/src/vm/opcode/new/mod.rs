use super::IndexOperand;
use crate::{Context, JsExpect, JsResult, error::JsNativeError, vm::opcode::Operation};
#[cfg(not(feature = "trace"))]
use crate::{
    JsObject,
    builtins::function::{OrdinaryFunction, construct_receiver},
    vm::call_frame::CallFrameFlags,
};

/// `New` implements the Opcode Operation for `Opcode::New`
///
/// Operation:
///  - Call construct on a function.
#[derive(Debug, Clone, Copy)]
pub(crate) struct New;

impl New {
    #[inline(always)]
    pub(super) fn operation(argument_count: IndexOperand, context: &mut Context) -> JsResult<()> {
        Self::try_construct(argument_count, context)?;
        Ok(())
    }

    /// Construct with the prepared operands. Returns whether the result is complete.
    #[inline(always)]
    pub(super) fn try_construct(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> JsResult<bool> {
        #[cfg(not(feature = "trace"))]
        if Self::enter_directly(argument_count.into(), context)? {
            return Ok(false);
        }
        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count.into());

        let cons = func
            .as_object()
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message(format!("{} is not a constructor", func.type_of()))
            })?
            .clone();

        context.vm.stack.push(cons.clone()); // Push new.target

        cons.__construct__(argument_count.into()).resolve(context)
    }

    /// Enter a frame for a constructor that needs only a frame, with a new `this` object.
    /// Returns `false`, having changed nothing, if the constructor needs more.
    #[cfg(not(feature = "trace"))]
    #[inline(always)]
    fn enter_directly(argument_count: usize, context: &mut Context) -> JsResult<bool> {
        if context.collects_jit_feedback() || !context.allows_direct_entry() {
            return Ok(false);
        }
        let func = context
            .vm
            .stack
            .calling_convention_get_function(argument_count);
        let Some(constructor) = func.as_object_borrowed() else {
            return Ok(false);
        };
        if !constructor.is::<OrdinaryFunction>() || !constructor.is_constructor() {
            return Ok(false);
        }
        // SAFETY: The type was checked above. Nothing in this block runs JavaScript.
        let eligible = unsafe { constructor.downcast_ref_unguarded::<OrdinaryFunction>() }
            .is_some_and(|function| {
                function.code.enters_directly_after_short_method()
                    && function.get_fields().is_empty()
                    && function.get_private_methods().is_empty()
            });
        if !eligible {
            return Ok(false);
        }

        // Creating the receiver can run JavaScript (a getter of `prototype`), so the
        // function is read again afterwards.
        let constructor: JsObject = JsObject::clone(&constructor);
        let receiver = construct_receiver(&constructor.clone().into(), context)?;
        let reuse_arguments = {
            // SAFETY: The type was checked above, and the constructor is still alive.
            let function = unsafe { constructor.downcast_ref_unguarded::<OrdinaryFunction>() }
                .js_expect("the constructor is an ordinary function")?;
            context.try_charge_argument_prologue(&function.code)
        };
        context
            .vm
            .stack
            .calling_convention_set_this(argument_count, receiver.into());
        // SAFETY: Entering the frame runs no JavaScript, so nothing borrows the function mutably.
        let function = unsafe { constructor.downcast_ref_unguarded::<OrdinaryFunction>() }
            .js_expect("the constructor is an ordinary function")?;
        #[cfg(test)]
        {
            context.vm.direct_constructs += 1;
        }
        context.vm.push_direct_frame(
            function,
            argument_count,
            reuse_arguments,
            CallFrameFlags::CONSTRUCT | CallFrameFlags::THIS_VALUE_CACHED,
        );
        Ok(true)
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn execute(
        argument_count: IndexOperand,
        context: &mut Context,
    ) -> std::ops::ControlFlow<crate::vm::CompletionRecord> {
        match Self::operation(argument_count, context) {
            Ok(()) => std::ops::ControlFlow::Continue(()),
            Err(error) => context.handle_error(error),
        }
    }
}

impl Operation for New {
    const NAME: &'static str = "New";
    const INSTRUCTION: &'static str = "INST - New";
    const COST: u8 = 3;
}

/// `NewSpread` implements the Opcode Operation for `Opcode::NewSpread`
///
/// Operation:
///  - Call construct on a function where the arguments contain spreads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NewSpread;

impl NewSpread {
    #[inline(always)]
    pub(super) fn operation((): (), context: &mut Context) -> JsResult<()> {
        // Get the arguments that are stored as an array object on the stack.
        let arguments_array = context.vm.stack.pop();
        let arguments_array_object = arguments_array
            .as_object()
            .js_expect("arguments array in call spread function must be an object")?;
        let arguments = arguments_array_object
            .borrow()
            .properties()
            .to_dense_indexed_properties()
            .js_expect("arguments array in call spread function must be dense")?;

        let func = context.vm.stack.pop();

        let cons = func
            .as_object()
            .ok_or_else(|| {
                JsNativeError::typ()
                    .with_message(format!("{} is not a constructor", func.type_of()))
            })?
            .clone();

        let argument_count = arguments.len();
        context.vm.stack.push(func);
        context
            .vm
            .stack
            .calling_convention_push_arguments(&arguments);
        context.vm.stack.push(cons.clone()); // Push new.target

        cons.__construct__(argument_count).resolve(context)?;
        Ok(())
    }
}

impl Operation for NewSpread {
    const NAME: &'static str = "NewSpread";
    const INSTRUCTION: &'static str = "INST - NewSpread";
    const COST: u8 = 3;
}

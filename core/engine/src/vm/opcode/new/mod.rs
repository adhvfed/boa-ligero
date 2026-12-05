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
    #[inline(never)]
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
        if !OrdinaryFunction::is_function_object(&constructor) || !constructor.is_constructor() {
            return Ok(false);
        }
        // SAFETY: The type was checked above. Nothing in this block runs JavaScript.
        let Some(has_elements) =
            unsafe { constructor.downcast_ref_unguarded::<OrdinaryFunction>() }.and_then(
                |function| {
                    function.code.constructs_directly().then(|| {
                        !function.get_fields().is_empty() || function.private_method_count() != 0
                    })
                },
            )
        else {
            return Ok(false);
        };

        // Creating the receiver and initializing the fields of a class can run JavaScript
        // (a getter of `prototype`, a field initializer), so the function is read again
        // afterwards.
        let constructor: JsObject = JsObject::clone(&constructor);
        let receiver = construct_receiver(&constructor.clone().into(), context)?;
        if has_elements {
            receiver.initialize_instance_elements(&constructor, context)?;
        }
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
            crate::vm::ResultPlace::STACK,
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

#[cfg(all(test, not(feature = "trace"), not(feature = "arith-instrument")))]
mod tests {
    use crate::{Context, JsValue, Source};

    /// Classes whose constructors need no environment, with fields, private methods and a
    /// derived class, which keeps its environment. The constructors have a loop, so that they
    /// enter a frame.
    const CLASSES: &str = r#"
        class Pair { constructor(a, b) { var t = 0; for (var i = 0; i < 2; i++) { t += a; } this.a = t; this.b = b; } }
        class Empty {}
        class Fields { x = 1; #y = 2; z; constructor(a) { this.a = a + this.#y; } }
        class Computed { x = [1, 2].length; #y = this.x + 1; w = this.#y * 2; get y() { return this.#y; } }
        class Brand { #m() { return 3; } constructor(a) { this.a = a + this.#m(); } }
        class Early { constructor(a) { if (a > 2) { return { early: a }; } this.a = a; return 5; } }
        class Derived extends Pair { constructor(a) { super(a, 1); this.c = a; } }
        function drive(n) {
            var s = 0;
            for (var i = 0; i < n; i++) {
                s += new Pair(i, 1).a + (new Empty() instanceof Empty ? 1 : 0) + new Fields(i).a + new Fields(i).x;
                s += new Computed().w + new Computed().y + new Brand(i).a + (new Early(i).early | 0) + (new Early(i).a | 0);
                s += new Derived(i).c + new Derived(i).a;
            }
            return s;
        }
    "#;

    fn interpreter() -> Context {
        let mut context = Context::default();
        #[cfg(feature = "jit")]
        context.disable_jit();
        context
    }

    #[test]
    fn new_enters_a_class_constructor_without_an_environment_directly() {
        let mut context = interpreter();
        context.eval(Source::from_bytes(CLASSES)).unwrap();
        let result = context.eval(Source::from_bytes("drive(10)")).unwrap();
        assert_eq!(result, JsValue::new(520));
        // After the first five constructions of each class, which classify its constructor,
        // ten iterations construct Pair, Empty and Brand once and Fields, Computed and Early
        // twice directly: 3 * 5 + 3 * 15. Derived and the Pair of its `super` do not count.
        assert!(
            context.vm.direct_constructs >= 60,
            "{} direct constructs",
            context.vm.direct_constructs
        );
    }

    #[test]
    fn metered_class_construction_stops_at_the_canonical_instruction() {
        super::super::metering_tests::assert_fused_matches_canonical(CLASSES, "drive(3)");
    }
}

//! Lean handlers: the most common instructions without the work they do not need.
//!
//! The ordinary handler of an instruction (`interpret_*` in the parent module) decodes its
//! operands with checked reads, stores `pc`, calls the operation, turns the result into a
//! completion record and drops the old register value through the general drop glue. For a
//! register move that is about 50 machine instructions, and about 8 of them do the move.
//!
//! Each lean handler below does the common case of one instruction in a body that calls no
//! function, so the compiler gives it no frame. When the case is not the common one, the lean
//! handler passes its arguments on to the ordinary handler. That decision comes before any
//! visible effect, so the ordinary handler then runs as if the lean handler never ran.
//!
//! A lean handler sits in the table where the dispatch loop looks up handlers. The dispatch loop
//! has already charged the instruction against the budget and the deadline. So metering,
//! stopping and `pc` after the instruction are the same as with the ordinary handler.
//! The functions that the JIT and the tracer call (`handle_*`) do not use these handlers.

use std::ptr::NonNull;

use super::{
    InterpreterHandler, Opcode, interpret_add, interpret_bit_and, interpret_bit_or,
    interpret_bit_xor, interpret_coalesce, interpret_dec, interpret_div, interpret_eq,
    interpret_get_argument, interpret_greater_than, interpret_greater_than_or_eq, interpret_inc,
    interpret_increment_loop_iteration, interpret_jump, interpret_jump_if_false,
    interpret_jump_if_not_greater_than, interpret_jump_if_not_greater_than_or_equal,
    interpret_jump_if_not_less_than, interpret_jump_if_not_less_than_or_equal,
    interpret_jump_if_not_undefined, interpret_jump_if_null_or_undefined, interpret_jump_if_true,
    interpret_less_than, interpret_less_than_or_eq, interpret_logical_and, interpret_logical_not,
    interpret_logical_or, interpret_mod, interpret_move, interpret_mul, interpret_not_eq,
    interpret_shift_left, interpret_shift_right, interpret_store_double, interpret_store_false,
    interpret_store_float, interpret_store_int8, interpret_store_int16, interpret_store_int32,
    interpret_store_null, interpret_store_one, interpret_store_true, interpret_store_undefined,
    interpret_store_zero, interpret_strict_eq, interpret_strict_not_eq, interpret_sub,
    interpret_this, interpret_to_int32, interpret_unsigned_shift_right,
    register_blocks::WARMUP_ITERATIONS,
};
#[cfg(feature = "annex-b")]
use crate::builtins::is_html_dda::IsHTMLDDA;
use crate::{
    Context, JsObject, JsValue,
    builtins::function::ThisMode,
    value::EqualityKind,
    vm::{CallFrame, CompletionRecord, call_frame::CallFrameFlags},
};

#[cfg(test)]
mod tests;

// ---- reading operands and registers ----

/// The little-endian `u32` operand at byte `at`.
#[inline(always)]
fn word<const N: usize>(operands: &[u8; N], at: usize) -> u32 {
    // The offsets are constants, so the compiler folds the checks and reads one word.
    u32::from_le_bytes(operands[at..at + 4].try_into().expect("a word of operands"))
}

/// The registers of the current frame.
#[derive(Clone, Copy)]
struct Registers(*mut JsValue);

impl Registers {
    #[inline(always)]
    fn of(context: &mut Context) -> Self {
        let rp = context.vm.frame().rp as usize;
        // `rp` is at most the length of the stack, so the address is inside the allocation or
        // just after it. The pointer is only used through `Registers::at`.
        Self(context.vm.stack.stack.as_mut_ptr().wrapping_add(rp))
    }

    /// The register at `index`.
    ///
    /// # Safety
    /// `index` must be a register operand of the instruction that the current frame is running.
    /// The registers must come from `Registers::of` in the same handler, with no call that can
    /// move the stack in between.
    ///
    /// Why the register is a live element of the stack:
    /// - When the bytecode compiler finishes a code block, it checks that every register
    ///   operand it emitted is smaller than the `register_count` of the block
    ///   (`Bytecode::register_bound`).
    /// - A frame starts with `rp + register_count <= stack.len()` (`Stack::push_registers`,
    ///   `Stack::reuse_arguments`, and a generator, which saves and restores the whole stack of
    ///   its frame). Nothing shortens the stack below that while the frame is current.
    ///   `Stack::truncate_to_operands` stops at the end of the registers.
    /// - The operands are those of a whole instruction, since `pc` is the start of an
    ///   instruction. The ordinary handlers read the same operands from the same place and use
    ///   `Vm::get_register`, which indexes the registers without a check as well.
    #[inline(always)]
    unsafe fn at(self, index: u32) -> *mut JsValue {
        // SAFETY: see above.
        unsafe { self.0.add(index as usize) }
    }
}

/// Moves `pc` to the instruction after the current one.
#[inline(always)]
fn advance(context: &mut Context, pc: u32, width: u32) {
    context.vm.frame_mut().pc = pc + 1 + width;
}

// ---- what a body reports ----

/// What a body did.
enum Step {
    /// The body did the whole instruction.
    Done,
    /// The body changed nothing. The ordinary handler must run.
    GiveUp,
    /// The body did the instruction except for one write. The register must get the value, and
    /// the old value of the register owns a heap reference, which needs the general drop. That
    /// is a call, so the handler makes it as its last action and the body stays free of calls.
    Replace(*mut JsValue, JsValue),
}

/// Writes `value` to the register `slot`.
///
/// # Safety
/// `slot` must be a live register, as `Registers::at` gives.
#[inline(always)]
unsafe fn store(slot: *mut JsValue, value: JsValue) -> Step {
    // SAFETY: the caller gives a live register.
    unsafe {
        if (*slot).has_pointer() {
            return Step::Replace(slot, value);
        }
        // The old value is a number, a boolean, `null` or `undefined`. It owns nothing, so
        // forgetting it instead of dropping it leaks nothing.
        slot.write(value);
    }
    Step::Done
}

/// Finishes `Step::Replace`: writes the value, and drops the old value in the normal way.
/// It returns what the handler returns, `false`, so that the handler can end with a jump to
/// this function and needs no frame. The compiler cannot see that the result is always `false`,
/// so it keeps the jump.
///
/// # Safety
/// `slot` must be a live register.
#[inline(never)]
unsafe fn replace(slot: *mut JsValue, value: JsValue) -> bool {
    // SAFETY: the caller gives a live register. The assignment drops the old value.
    unsafe { *slot = value };
    std::hint::black_box(false)
}

// ---- the bodies ----
//
// A body gets the context, the offset of the instruction and its operand bytes. Before it does
// anything visible, it decides whether it can do the whole instruction.

/// `Move dst, src`
#[inline(always)]
fn move_(context: &mut Context, pc: u32, op: &[u8; 8]) -> Step {
    let registers = Registers::of(context);
    // SAFETY: `dst` and `src` are the register operands of `Move`.
    unsafe {
        let dst = registers.at(word(op, 0));
        let src = registers.at(word(op, 4));
        let Some(value) = (*src).clone_without_call() else {
            return Step::GiveUp;
        };
        advance(context, pc, 8);
        store(dst, value)
    }
}

/// `This dst`, when the frame already holds its final `this`.
#[inline(always)]
fn this_cached(context: &mut Context, pc: u32, op: &[u8; 4]) -> Step {
    let registers = Registers::of(context);
    let frame = context.vm.frame();
    if !frame.has_this_value_cached() {
        return Step::GiveUp;
    }
    let Some(receiver) = context.vm.stack.stack.get(frame.this_index()) else {
        return Step::GiveUp;
    };
    let Some(value) = receiver.clone_without_call() else {
        return Step::GiveUp;
    };
    advance(context, pc, 4);
    // SAFETY: `dst` is the register operand of `This`.
    unsafe { store(registers.at(word(op, 0)), value) }
}

/// `This dst` in the first `This` of a frame, which looks at the code block to decide whether
/// the receiver needs a conversion. Reading the code block calls a function, so this body runs
/// in a handler of its own.
fn this_first(context: &mut Context, pc: u32, op: &[u8; 4]) -> Step {
    let registers = Registers::of(context);
    let frame = context.vm.frame();
    let cached = frame.has_this_value_cached();
    let Some(receiver) = context.vm.stack.stack.get(frame.this_index()) else {
        return Step::GiveUp;
    };
    if !cached {
        // The ordinary handler binds `this` here. It needs no lookup only when the function has
        // no function scope, is not an arrow function, and either is strict or has an object
        // as receiver.
        let code = frame.code_block();
        if code.has_function_scope()
            || code.this_mode == ThisMode::Lexical
            || (!code.strict() && !receiver.is_object())
        {
            return Step::GiveUp;
        }
    }
    let Some(value) = receiver.clone_without_call() else {
        return Step::GiveUp;
    };
    if !cached {
        context.vm.frame_mut().flags |= CallFrameFlags::THIS_VALUE_CACHED;
    }
    advance(context, pc, 4);
    // SAFETY: `dst` is the register operand of `This`.
    unsafe { store(registers.at(word(op, 0)), value) }
}

/// `GetArgument index, dst`
#[inline(always)]
fn get_argument(context: &mut Context, pc: u32, op: &[u8; 8]) -> Step {
    let registers = Registers::of(context);
    let frame = context.vm.frame();
    let index = word(op, 0);
    let value = if index < frame.argument_count {
        let slot = frame.fp as usize + CallFrame::FUNCTION_PROLOGUE as usize + index as usize;
        let Some(argument) = context.vm.stack.stack.get(slot) else {
            return Step::GiveUp;
        };
        let Some(value) = argument.clone_without_call() else {
            return Step::GiveUp;
        };
        value
    } else {
        JsValue::undefined()
    };
    advance(context, pc, 8);
    // SAFETY: `dst` is the register operand of `GetArgument`.
    unsafe { store(registers.at(word(op, 4)), value) }
}

/// Instructions that store a constant in `dst`.
macro_rules! constant {
    ($name:ident, $width:literal, |$op:ident| $value:expr) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, $op: &[u8; $width]) -> Step {
            let registers = Registers::of(context);
            let value: JsValue = $value;
            advance(context, pc, $width);
            // SAFETY: `dst` is the first operand of the instruction, and a register.
            unsafe { store(registers.at(word($op, 0)), value) }
        }
    };
}

constant!(store_zero, 4, |_op| 0.into());
constant!(store_one, 4, |_op| 1.into());
constant!(store_true, 4, |_op| true.into());
constant!(store_false, 4, |_op| false.into());
constant!(store_null, 4, |_op| JsValue::null());
constant!(store_undefined, 4, |_op| JsValue::undefined());
constant!(store_int8, 5, |op| i32::from(op[4] as i8).into());
constant!(store_int16, 6, |op| i32::from(i16::from_le_bytes([
    op[4], op[5]
]))
.into());
constant!(store_int32, 8, |op| i32::from_le_bytes([
    op[4], op[5], op[6], op[7]
])
.into());
constant!(store_float, 8, |op| f32::from_le_bytes([
    op[4], op[5], op[6], op[7]
])
.into());
constant!(store_double, 12, |op| f64::from_le_bytes([
    op[4], op[5], op[6], op[7], op[8], op[9], op[10], op[11]
])
.into());

/// Instructions `op dst, lhs, rhs` that have a fast path on numbers. The fast path is the one
/// that the ordinary handler tries first.
macro_rules! binary {
    ($name:ident, $fast:ident) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, op: &[u8; 12]) -> Step {
            let registers = Registers::of(context);
            // SAFETY: the three operands are registers.
            unsafe {
                let lhs = &*registers.at(word(op, 4));
                let rhs = &*registers.at(word(op, 8));
                let Some(value) = lhs.$fast(rhs) else {
                    return Step::GiveUp;
                };
                let value: JsValue = value.into();
                advance(context, pc, 12);
                store(registers.at(word(op, 0)), value)
            }
        }
    };
}

binary!(add, add_fast);
binary!(sub, sub_fast);
binary!(mul, mul_fast);
binary!(div, div_fast);
binary!(bit_and, bitand_fast);
binary!(bit_or, bitor_fast);
binary!(bit_xor, bitxor_fast);
binary!(shift_left, shl_fast);
binary!(shift_right, shr_fast);
binary!(unsigned_shift_right, ushr_fast);
binary!(less_than, lt_fast);
binary!(less_than_or_equal, le_fast);
binary!(greater_than, gt_fast);
binary!(greater_than_or_equal, ge_fast);

/// `Mod dst, lhs, rhs` on two integers, as `JsValue::rem_fast` does them. The case of two
/// numbers that are not both integers needs `fmod`, a function call, so it goes to the
/// ordinary handler.
#[inline(always)]
fn rem(context: &mut Context, pc: u32, op: &[u8; 12]) -> Step {
    let registers = Registers::of(context);
    // SAFETY: the three operands are registers.
    unsafe {
        let lhs = &*registers.at(word(op, 4));
        let rhs = &*registers.at(word(op, 8));
        let (Some(x), Some(y)) = (lhs.as_integer32(), rhs.as_integer32()) else {
            return Step::GiveUp;
        };
        if y == 0 {
            return Step::GiveUp;
        }
        let Some(remainder) = x.checked_rem(y) else {
            return Step::GiveUp;
        };
        let value = if remainder == 0 && x < 0 {
            JsValue::new(-0.0)
        } else {
            JsValue::new(remainder)
        };
        advance(context, pc, 12);
        store(registers.at(word(op, 0)), value)
    }
}

/// Whether an object has the internal slot `[[IsHTMLDDA]]`, as `document.all` has in a browser.
/// Such an object is falsy, and `==` to `null` and `undefined`.
#[inline(always)]
fn is_html_dda(object: &JsValue) -> bool {
    #[cfg(feature = "annex-b")]
    {
        object
            .as_object_borrowed()
            .is_some_and(|object| JsObject::is::<IsHTMLDDA>(&object))
    }
    #[cfg(not(feature = "annex-b"))]
    {
        let _ = object;
        false
    }
}

/// `===` on two values that need no call to compare. `None` for two strings, two symbols or
/// two bigints.
#[inline(always)]
#[allow(clippy::float_cmp)]
fn strict_equal_without_call(lhs: &JsValue, rhs: &JsValue) -> Option<bool> {
    let (left, right) = (lhs.equality_kind(), rhs.equality_kind());
    if left != right {
        // Values of different types are not strictly equal.
        return Some(false);
    }
    match left {
        EqualityKind::Number => Some(lhs.as_number()? == rhs.as_number()?),
        EqualityKind::Boolean => Some(lhs.as_boolean()? == rhs.as_boolean()?),
        EqualityKind::Null | EqualityKind::Undefined => Some(true),
        EqualityKind::Object => {
            let (x, y) = (lhs.as_object_borrowed()?, rhs.as_object_borrowed()?);
            Some(JsObject::equals(&x, &y))
        }
        EqualityKind::Other => None,
    }
}

/// `==` on two values that need no call to compare. `None` when `==` converts a value.
#[inline(always)]
fn loose_equal_without_call(lhs: &JsValue, rhs: &JsValue) -> Option<bool> {
    let (left, right) = (lhs.equality_kind(), rhs.equality_kind());
    if left == right {
        return strict_equal_without_call(lhs, rhs);
    }
    let nullish = |kind: EqualityKind| matches!(kind, EqualityKind::Null | EqualityKind::Undefined);
    match (nullish(left), nullish(right)) {
        // `null == undefined`.
        (true, true) => Some(true),
        // An object with `[[IsHTMLDDA]]` is `==` to `null` and `undefined`.
        (true, false) if right == EqualityKind::Object => Some(is_html_dda(rhs)),
        (false, true) if left == EqualityKind::Object => Some(is_html_dda(lhs)),
        // `null` and `undefined` are `==` to nothing else.
        (true, false) | (false, true) => Some(false),
        (false, false) => None,
    }
}

/// `Eq`, `NotEq`, `StrictEq` and `StrictNotEq`: `op dst, lhs, rhs`. `==` tries the fast path
/// of the ordinary handler on two numbers first.
macro_rules! equality {
    ($name:ident, $decide:ident, $negate:literal, $numbers:expr) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, op: &[u8; 12]) -> Step {
            let registers = Registers::of(context);
            // SAFETY: the three operands are registers.
            unsafe {
                let lhs = &*registers.at(word(op, 4));
                let rhs = &*registers.at(word(op, 8));
                let numbers: Option<JsValue> = $numbers(lhs, rhs);
                let value = if let Some(value) = numbers {
                    value
                } else if let Some(equal) = $decide(lhs, rhs) {
                    JsValue::from(equal != $negate)
                } else {
                    return Step::GiveUp;
                };
                advance(context, pc, 12);
                store(registers.at(word(op, 0)), value)
            }
        }
    };
}

equality!(equal, loose_equal_without_call, false, JsValue::equals_fast);
equality!(
    not_equal,
    loose_equal_without_call,
    true,
    JsValue::not_equals_fast
);
equality!(strict_eq, strict_equal_without_call, false, |_, _| None);
equality!(strict_not_eq, strict_equal_without_call, true, |_, _| None);

/// `Inc dst, src` and `Dec dst, src` on a number. An integer that does not overflow stays an
/// integer. Any other number goes through `f64`, and `src` gets the number back, as the
/// ordinary handler does after it converts the value.
macro_rules! step {
    ($name:ident, $limit:expr, $delta:expr) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, op: &[u8; 8]) -> Step {
            let registers = Registers::of(context);
            // SAFETY: the two operands are registers.
            unsafe {
                let dst = registers.at(word(op, 0));
                let src = registers.at(word(op, 4));
                if let Some(number) = (*src).as_integer32()
                    && number != $limit
                {
                    advance(context, pc, 8);
                    return store(dst, JsValue::from(number + $delta));
                }
                let Some(number) = (*src).as_number() else {
                    return Step::GiveUp;
                };
                // A number owns no heap reference, so `src` is overwritten without a drop.
                src.write(JsValue::from(number));
                advance(context, pc, 8);
                store(dst, JsValue::from(number + f64::from($delta)))
            }
        }
    };
}

step!(inc, i32::MAX, 1);
step!(dec, i32::MIN, -1);

/// `ToInt32 dst, src` on an integer.
#[inline(always)]
fn to_int32(context: &mut Context, pc: u32, op: &[u8; 8]) -> Step {
    let registers = Registers::of(context);
    // SAFETY: the two operands are registers.
    unsafe {
        let Some(number) = (*registers.at(word(op, 4))).as_i32() else {
            return Step::GiveUp;
        };
        advance(context, pc, 8);
        store(registers.at(word(op, 0)), number.into())
    }
}

/// `IncrementLoopIteration`, when the frame is within its loop limit and the count is not the
/// one that makes the frame warm.
#[inline(always)]
fn increment_loop_iteration(context: &mut Context, pc: u32, _op: &[u8; 0]) -> Step {
    let limit = context.vm.runtime_limits.loop_iteration_limit();
    let frame = context.vm.frame_mut();
    let count = frame.loop_iteration_count;
    if limit != u64::MAX && limit.saturating_sub(count) == 0 {
        return Step::GiveUp;
    }
    let count = count.wrapping_add(1);
    if count == WARMUP_ITERATIONS {
        return Step::GiveUp;
    }
    frame.loop_iteration_count = count;
    frame.pc = pc + 1;
    Step::Done
}

/// `LogicalNot value`
#[inline(always)]
fn logical_not(context: &mut Context, pc: u32, op: &[u8; 4]) -> Step {
    let registers = Registers::of(context);
    // SAFETY: `value` is a register operand.
    unsafe {
        let value = registers.at(word(op, 0));
        let Some(truth) = truthy(&*value) else {
            return Step::GiveUp;
        };
        advance(context, pc, 4);
        store(value, JsValue::from(!truth))
    }
}

/// `Jump address`
#[inline(always)]
fn jump(context: &mut Context, _pc: u32, op: &[u8; 4]) -> Step {
    context.vm.frame_mut().pc = word(op, 0);
    Step::Done
}

/// Whether a value is truthy. `None` for a string, a symbol and a bigint, which need a call.
#[inline(always)]
fn truthy(value: &JsValue) -> Option<bool> {
    if let Some(boolean) = value.as_boolean() {
        Some(boolean)
    } else if let Some(number) = value.as_number() {
        Some(number != 0.0 && !number.is_nan())
    } else if value.is_null_or_undefined() {
        Some(false)
    } else if value.is_object() {
        // Every object is truthy, except one with `[[IsHTMLDDA]]`.
        Some(!is_html_dda(value))
    } else {
        None
    }
}

/// Instructions `op address, value` that jump when a test of the value in a register passes.
macro_rules! jump_if {
    ($name:ident, |$value:ident| $test:expr) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, op: &[u8; 8]) -> Step {
            let registers = Registers::of(context);
            // SAFETY: `value` is a register operand.
            let jumps: Option<bool> = unsafe {
                let $value = &*registers.at(word(op, 4));
                $test
            };
            let Some(jumps) = jumps else {
                return Step::GiveUp;
            };
            if jumps {
                context.vm.frame_mut().pc = word(op, 0);
            } else {
                advance(context, pc, 8);
            }
            Step::Done
        }
    };
}

jump_if!(jump_if_true, |value| truthy(value));
jump_if!(jump_if_false, |value| truthy(value).map(|truth| !truth));
jump_if!(logical_and, |value| truthy(value).map(|truth| !truth));
jump_if!(logical_or, |value| truthy(value));
jump_if!(jump_if_null_or_undefined, |value| Some(
    value.is_null_or_undefined()
));
jump_if!(coalesce, |value| Some(!value.is_null_or_undefined()));
jump_if!(jump_if_not_undefined, |value| Some(!value.is_undefined()));

/// `JumpIfNot<Comparison> address, lhs, rhs` on two numbers.
macro_rules! jump_if_not {
    ($name:ident, $fast:ident) => {
        #[inline(always)]
        fn $name(context: &mut Context, pc: u32, op: &[u8; 12]) -> Step {
            let registers = Registers::of(context);
            // SAFETY: `lhs` and `rhs` are register operands.
            let result = unsafe {
                let lhs = &*registers.at(word(op, 4));
                let rhs = &*registers.at(word(op, 8));
                lhs.$fast(rhs)
            };
            let Some(result) = result else {
                return Step::GiveUp;
            };
            if result {
                advance(context, pc, 12);
            } else {
                context.vm.frame_mut().pc = word(op, 0);
            }
            Step::Done
        }
    };
}

jump_if_not!(jump_if_not_less_than, lt_fast);
jump_if_not!(jump_if_not_less_than_or_equal, le_fast);
jump_if_not!(jump_if_not_greater_than, gt_fast);
jump_if_not!(jump_if_not_greater_than_or_equal, ge_fast);

// ---- the handlers ----

/// The second body of an instruction that has none.
#[inline(always)]
fn no_second_body<const N: usize>(_: &mut Context, _: u32, _: &[u8; N]) -> Step {
    Step::GiveUp
}

/// How a test makes a lean handler give a wrong result.
#[cfg(test)]
#[derive(Clone, Copy)]
enum Wrong {
    /// Overwrites the register that the first operand names.
    Register(usize),
    /// Takes the other way of a jump. The number is the width of the operands.
    Pc(u32),
    /// Counts one loop iteration too many.
    Counter,
}

/// The groups of lean handlers that are installed.
const GROUPS: u32 = 0b1111;
const MOVES: u32 = 0b0001;
const ARITHMETIC: u32 = 0b0010;
const JUMPS: u32 = 0b0100;
const COMPARISONS: u32 = 0b1000;

macro_rules! lean_handlers {
    ($(
        $group:ident $opcode:ident => $name:ident ($old:ident, $body:ident / $slow:ident, $width:literal, $wrong:expr)
    ),* $(,)?) => {
        $(
            pastey::paste! {
            /// A handler that runs the body, and the ordinary handler when the body gives up.
            unsafe fn $name(
                context: &mut Context,
                pc: u32,
                operands: NonNull<[u8]>,
                completion: &mut Option<CompletionRecord>,
            ) -> bool {
                #[cfg(test)]
                if !testing::enabled() {
                    // SAFETY: the same arguments that the dispatcher passed.
                    return unsafe { $old(context, pc, operands, completion) };
                }
                // SAFETY: the dispatcher passes the live bytes after the opcode.
                let bytes = unsafe { operands.as_ref() };
                if let Some(op) = bytes.first_chunk::<$width>() {
                    match $body(context, pc, op) {
                        Step::Done => {
                            #[cfg(test)]
                            testing::done(Opcode::$opcode, context, pc, op, $wrong);
                            return false;
                        }
                        Step::Replace(slot, value) => {
                            #[cfg(test)]
                            {
                                // SAFETY: `slot` is the live register that the body chose.
                                unsafe { replace(slot, value) };
                                testing::replaced(Opcode::$opcode);
                                testing::done(Opcode::$opcode, context, pc, op, $wrong);
                                return false;
                            }
                            #[cfg(not(test))]
                            // SAFETY: `slot` is the live register that the body chose.
                            return unsafe { replace(slot, value) };
                        }
                        Step::GiveUp => {}
                    }
                }
                // SAFETY: the same arguments that the dispatcher passed.
                unsafe { [<$name _pass_on>](context, pc, operands, completion) }
            }

            /// What runs when the body gave up: the second body, if there is one, and then the
            /// ordinary handler. This is a function of its own. If the compiler inlined it into
            /// the lean handler, the lean handler would need a frame.
            #[inline(never)]
            unsafe fn [<$name _pass_on>](
                context: &mut Context,
                pc: u32,
                operands: NonNull<[u8]>,
                completion: &mut Option<CompletionRecord>,
            ) -> bool {
                // SAFETY: the dispatcher passes the live bytes after the opcode.
                let bytes = unsafe { operands.as_ref() };
                if let Some(op) = bytes.first_chunk::<$width>() {
                    match $slow(context, pc, op) {
                        Step::Done => {
                            #[cfg(test)]
                            testing::done(Opcode::$opcode, context, pc, op, $wrong);
                            return false;
                        }
                        Step::Replace(slot, value) => {
                            #[cfg(test)]
                            {
                                // SAFETY: `slot` is the live register that the body chose.
                                unsafe { replace(slot, value) };
                                testing::replaced(Opcode::$opcode);
                                testing::done(Opcode::$opcode, context, pc, op, $wrong);
                                return false;
                            }
                            #[cfg(not(test))]
                            // SAFETY: `slot` is the live register that the body chose.
                            return unsafe { replace(slot, value) };
                        }
                        Step::GiveUp => {}
                    }
                }
                #[cfg(test)]
                testing::passed_on(Opcode::$opcode);
                // SAFETY: the same arguments that the dispatcher passed.
                unsafe { $old(context, pc, operands, completion) }
            }
            }
        )*

        /// Puts the lean handlers of the installed groups in the table of interpreter handlers.
        pub(super) const fn install(handlers: &mut [InterpreterHandler; 256]) {
            $(
                if GROUPS & $group != 0 {
                    handlers[Opcode::$opcode as usize] = $name;
                }
            )*
        }

        /// The opcodes of the installed groups.
        #[cfg(test)]
        fn installed_opcodes() -> Vec<Opcode> {
            let mut opcodes = Vec::new();
            $(
                if GROUPS & $group != 0 {
                    opcodes.push(Opcode::$opcode);
                }
            )*
            opcodes
        }
    };
}

lean_handlers! {
    MOVES Move => lean_move(interpret_move, move_ / no_second_body, 8, Wrong::Register(0)),
    MOVES This => lean_this(interpret_this, this_cached / this_first, 4, Wrong::Register(0)),
    MOVES GetArgument => lean_get_argument(interpret_get_argument, get_argument / no_second_body, 8, Wrong::Register(4)),
    MOVES StoreZero => lean_store_zero(interpret_store_zero, store_zero / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreOne => lean_store_one(interpret_store_one, store_one / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreTrue => lean_store_true(interpret_store_true, store_true / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreFalse => lean_store_false(interpret_store_false, store_false / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreNull => lean_store_null(interpret_store_null, store_null / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreUndefined => lean_store_undefined(interpret_store_undefined, store_undefined / no_second_body, 4, Wrong::Register(0)),
    MOVES StoreInt8 => lean_store_int8(interpret_store_int8, store_int8 / no_second_body, 5, Wrong::Register(0)),
    MOVES StoreInt16 => lean_store_int16(interpret_store_int16, store_int16 / no_second_body, 6, Wrong::Register(0)),
    MOVES StoreInt32 => lean_store_int32(interpret_store_int32, store_int32 / no_second_body, 8, Wrong::Register(0)),
    MOVES StoreFloat => lean_store_float(interpret_store_float, store_float / no_second_body, 8, Wrong::Register(0)),
    MOVES StoreDouble => lean_store_double(interpret_store_double, store_double / no_second_body, 12, Wrong::Register(0)),
    MOVES ToInt32 => lean_to_int32(interpret_to_int32, to_int32 / no_second_body, 8, Wrong::Register(0)),
    ARITHMETIC Add => lean_add(interpret_add, add / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC Sub => lean_sub(interpret_sub, sub / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC Mul => lean_mul(interpret_mul, mul / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC Div => lean_div(interpret_div, div / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC Mod => lean_mod(interpret_mod, rem / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC BitAnd => lean_bit_and(interpret_bit_and, bit_and / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC BitOr => lean_bit_or(interpret_bit_or, bit_or / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC BitXor => lean_bit_xor(interpret_bit_xor, bit_xor / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC ShiftLeft => lean_shift_left(interpret_shift_left, shift_left / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC ShiftRight => lean_shift_right(interpret_shift_right, shift_right / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC UnsignedShiftRight => lean_unsigned_shift_right(interpret_unsigned_shift_right, unsigned_shift_right / no_second_body, 12, Wrong::Register(0)),
    ARITHMETIC Inc => lean_inc(interpret_inc, inc / no_second_body, 8, Wrong::Register(0)),
    ARITHMETIC Dec => lean_dec(interpret_dec, dec / no_second_body, 8, Wrong::Register(0)),
    JUMPS Jump => lean_jump(interpret_jump, jump / no_second_body, 4, Wrong::Pc(4)),
    JUMPS JumpIfTrue => lean_jump_if_true(interpret_jump_if_true, jump_if_true / no_second_body, 8, Wrong::Pc(8)),
    JUMPS JumpIfFalse => lean_jump_if_false(interpret_jump_if_false, jump_if_false / no_second_body, 8, Wrong::Pc(8)),
    JUMPS JumpIfNullOrUndefined => lean_jump_if_null_or_undefined(interpret_jump_if_null_or_undefined, jump_if_null_or_undefined / no_second_body, 8, Wrong::Pc(8)),
    JUMPS JumpIfNotUndefined => lean_jump_if_not_undefined(interpret_jump_if_not_undefined, jump_if_not_undefined / no_second_body, 8, Wrong::Pc(8)),
    JUMPS LogicalAnd => lean_logical_and(interpret_logical_and, logical_and / no_second_body, 8, Wrong::Pc(8)),
    JUMPS LogicalOr => lean_logical_or(interpret_logical_or, logical_or / no_second_body, 8, Wrong::Pc(8)),
    JUMPS Coalesce => lean_coalesce(interpret_coalesce, coalesce / no_second_body, 8, Wrong::Pc(8)),
    JUMPS JumpIfNotLessThan => lean_jump_if_not_less_than(interpret_jump_if_not_less_than, jump_if_not_less_than / no_second_body, 12, Wrong::Pc(12)),
    JUMPS JumpIfNotLessThanOrEqual => lean_jump_if_not_less_than_or_equal(interpret_jump_if_not_less_than_or_equal, jump_if_not_less_than_or_equal / no_second_body, 12, Wrong::Pc(12)),
    JUMPS JumpIfNotGreaterThan => lean_jump_if_not_greater_than(interpret_jump_if_not_greater_than, jump_if_not_greater_than / no_second_body, 12, Wrong::Pc(12)),
    JUMPS JumpIfNotGreaterThanOrEqual => lean_jump_if_not_greater_than_or_equal(interpret_jump_if_not_greater_than_or_equal, jump_if_not_greater_than_or_equal / no_second_body, 12, Wrong::Pc(12)),
    JUMPS IncrementLoopIteration => lean_increment_loop_iteration(interpret_increment_loop_iteration, increment_loop_iteration / no_second_body, 0, Wrong::Counter),
    COMPARISONS Eq => lean_eq(interpret_eq, equal / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS NotEq => lean_not_eq(interpret_not_eq, not_equal / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS StrictEq => lean_strict_eq(interpret_strict_eq, strict_eq / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS StrictNotEq => lean_strict_not_eq(interpret_strict_not_eq, strict_not_eq / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS LessThan => lean_less_than(interpret_less_than, less_than / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS LessThanOrEq => lean_less_than_or_eq(interpret_less_than_or_eq, less_than_or_equal / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS GreaterThan => lean_greater_than(interpret_greater_than, greater_than / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS GreaterThanOrEq => lean_greater_than_or_eq(interpret_greater_than_or_eq, greater_than_or_equal / no_second_body, 12, Wrong::Register(0)),
    COMPARISONS LogicalNot => lean_logical_not(interpret_logical_not, logical_not / no_second_body, 4, Wrong::Register(0)),
}

// ---- what the tests switch ----

#[cfg(test)]
pub(crate) mod testing {
    use std::cell::Cell;

    use super::{Context, JsValue, Opcode, Registers, Wrong};

    fn word(operands: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([
            operands[at],
            operands[at + 1],
            operands[at + 2],
            operands[at + 3],
        ])
    }

    thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(true) };
        static DONE: Cell<[u64; 256]> = const { Cell::new([0; 256]) };
        static PASSED_ON: Cell<[u64; 256]> = const { Cell::new([0; 256]) };
        static REPLACED: Cell<[u64; 256]> = const { Cell::new([0; 256]) };
        static MUTANT: Cell<Option<u8>> = const { Cell::new(None) };
    }

    /// The opcodes that have a lean handler.
    pub(crate) fn lean_opcodes() -> Vec<Opcode> {
        super::installed_opcodes()
    }

    /// Whether the lean handler of `opcode` can pass an instruction on. A store of a constant
    /// and a jump on a tag never do. `JumpIfTrue` only does for a value that is not a boolean,
    /// and the compiler emits it only for flags that are.
    pub(crate) fn can_pass_on(opcode: Opcode) -> bool {
        !matches!(
            opcode,
            Opcode::StoreZero
                | Opcode::StoreOne
                | Opcode::StoreTrue
                | Opcode::StoreFalse
                | Opcode::StoreNull
                | Opcode::StoreUndefined
                | Opcode::StoreInt8
                | Opcode::StoreInt16
                | Opcode::StoreInt32
                | Opcode::StoreFloat
                | Opcode::StoreDouble
                | Opcode::Jump
                | Opcode::JumpIfTrue
                | Opcode::JumpIfNullOrUndefined
                | Opcode::JumpIfNotUndefined
                | Opcode::Coalesce
        )
    }

    /// Whether the lean handler of `opcode` writes a register, so that it can find a heap
    /// reference in the register and hand the write to `replace`.
    pub(crate) fn can_replace(opcode: Opcode) -> bool {
        !matches!(
            opcode,
            Opcode::Jump
                | Opcode::JumpIfTrue
                | Opcode::JumpIfFalse
                | Opcode::JumpIfNullOrUndefined
                | Opcode::JumpIfNotUndefined
                | Opcode::LogicalAnd
                | Opcode::LogicalOr
                | Opcode::Coalesce
                | Opcode::JumpIfNotLessThan
                | Opcode::JumpIfNotLessThanOrEqual
                | Opcode::JumpIfNotGreaterThan
                | Opcode::JumpIfNotGreaterThanOrEqual
                | Opcode::IncrementLoopIteration
        )
    }

    /// Turns the lean handlers on or off for this thread. Off, the ordinary handlers run.
    pub(crate) fn set_enabled(enabled: bool) {
        ENABLED.with(|cell| cell.set(enabled));
    }

    pub(super) fn enabled() -> bool {
        ENABLED.with(Cell::get)
    }

    /// Makes the lean handler of `opcode` give a wrong result, or none.
    pub(crate) fn set_mutant(opcode: Option<Opcode>) {
        MUTANT.with(|cell| cell.set(opcode.map(Opcode::encode)));
    }

    /// How often each lean handler did the work, and how often it passed the instruction on.
    /// Resets both.
    pub(crate) fn take_counts() -> ([u64; 256], [u64; 256]) {
        (
            DONE.with(|cell| cell.replace([0; 256])),
            PASSED_ON.with(|cell| cell.replace([0; 256])),
        )
    }

    /// How often each lean handler handed a write to `replace`. Resets the count.
    pub(crate) fn take_replaced() -> [u64; 256] {
        REPLACED.with(|cell| cell.replace([0; 256]))
    }

    pub(super) fn replaced(opcode: Opcode) {
        REPLACED.with(|cell| {
            let mut counts = cell.get();
            counts[opcode.encode() as usize] += 1;
            cell.set(counts);
        });
    }

    pub(super) fn passed_on(opcode: Opcode) {
        PASSED_ON.with(|cell| {
            let mut counts = cell.get();
            counts[opcode.encode() as usize] += 1;
            cell.set(counts);
        });
    }

    pub(super) fn done(opcode: Opcode, context: &mut Context, pc: u32, op: &[u8], wrong: Wrong) {
        DONE.with(|cell| {
            let mut counts = cell.get();
            counts[opcode.encode() as usize] += 1;
            cell.set(counts);
        });
        if MUTANT.with(Cell::get) != Some(opcode.encode()) {
            return;
        }
        match wrong {
            Wrong::Register(at) => {
                let registers = Registers::of(context);
                // SAFETY: the operand is a register of this instruction.
                unsafe { *registers.at(word(op, at)) = JsValue::from(0x7e57) };
            }
            Wrong::Pc(width) => {
                let next = pc + 1 + width;
                let frame = context.vm.frame_mut();
                frame.pc = if frame.pc == next { word(op, 0) } else { next };
            }
            Wrong::Counter => {
                context.vm.frame_mut().loop_iteration_count += 1;
            }
        }
    }
}

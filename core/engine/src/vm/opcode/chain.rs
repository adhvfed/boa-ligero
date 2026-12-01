//! THROWAWAY prototype of chained handlers. It must never be merged.
//!
//! Each fast body below runs one hot opcode on the registers when its operands have the
//! common kind. It returns the next instruction, or null when the general handler must run.
//! `lean_*` wrappers give the bodies the old handler signature. `chain_*` wrappers jump to the
//! handler of the next opcode, at most `CHAIN_LIMIT` times in a row.
#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    missing_docs,
    unsafe_op_in_unsafe_fn,
    dead_code,
    dangerous_implicit_autorefs,
    static_mut_refs
)]

use std::{ptr, ptr::NonNull};

use super::{INTERPRETER_HANDLERS, Opcode};
use crate::{
    Context, JsValue,
    vm::{CallFrame, CompletionRecord, call_frame::CallFrameFlags},
};

pub(crate) const CHAIN_LIMIT: u32 = 16;

/// 0: off. 1: lean handlers with the old signature. 2: chained handlers.
pub(crate) const MODE: u8 = 2;

/// Whether the cached read skips the borrow flags and the bounds checks.
pub(crate) const B_UNGUARDED: bool = false;

/// Counts how often each chained handler ran its fast body and how often it gave up.
pub(crate) const STATS: bool = true;

pub(crate) static mut HITS: [u64; 256] = [0; 256];
pub(crate) static mut MISSES: [u64; 256] = [0; 256];
pub(crate) static mut ENTRIES: u64 = 0;

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> i32;
}

extern "C" fn print_stats() {
    // SAFETY: single thread, at exit.
    unsafe {
        let hits: u64 = HITS.iter().sum();
        let misses: u64 = MISSES.iter().sum();
        eprintln!("chain_entries={ENTRIES} chain_hits={hits} chain_misses={misses}");
        for op in 0..256usize {
            if HITS[op] + MISSES[op] > 0 {
                eprintln!(
                    "chain_op {} hits={} misses={}",
                    super::Opcode::decode(op as u8).as_str(),
                    HITS[op],
                    MISSES[op]
                );
            }
        }
    }
}

pub(crate) fn register_stats() {
    // SAFETY: registering a plain function.
    unsafe {
        atexit(print_stats);
    }
}

pub(super) type ChainFn = unsafe fn(
    &mut Context,
    *mut CallFrame,
    *const u8,
    *mut JsValue,
    *const u8,
    u32,
    &mut Option<CompletionRecord>,
) -> bool;

#[inline(always)]
unsafe fn rd(ip: *const u8, offset: usize) -> usize {
    // SAFETY: the bytecode compiler emits whole instructions, so the operands are in the image.
    unsafe { ptr::read_unaligned(ip.add(offset).cast::<u32>()) as usize }
}

/// Writes `value` into `slot`. `slot_class` is the class of the old value, and it must not be 2.
#[inline(always)]
unsafe fn put(slot: *mut JsValue, slot_class: u8, value: JsValue) {
    // SAFETY: the slot is a live register, and an object reference is given up before the write.
    unsafe {
        if slot_class == 1 {
            (*slot).chain_release_object();
        }
        ptr::write(slot, value);
    }
}

#[inline(always)]
unsafe fn copy_value(source: &JsValue) -> Option<JsValue> {
    // SAFETY: the class decides which copy is right.
    unsafe {
        match source.chain_class() {
            0 => Some(source.chain_copy_plain()),
            1 => Some(source.chain_clone_object()),
            _ => None,
        }
    }
}

#[inline(always)]
unsafe fn fast_move(
    _ctx: &mut Context,
    _frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: register operands are inside the frame's registers.
    unsafe {
        let dst = regs.add(rd(ip, 0));
        let src = &*regs.add(rd(ip, 4));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let Some(value) = copy_value(src) else {
            return ptr::null();
        };
        put(dst, dst_class, value);
        ip.add(8)
    }
}

#[inline(always)]
unsafe fn fast_this(
    ctx: &mut Context,
    frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above. The receiver slot is in the frame header.
    unsafe {
        if !(*frame).flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
            return ptr::null();
        }
        let dst = regs.add(rd(ip, 0));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let this = &*ctx.vm.stack.stack.as_ptr().add((*frame).this_index());
        let Some(value) = copy_value(this) else {
            return ptr::null();
        };
        put(dst, dst_class, value);
        ip.add(4)
    }
}

#[inline(always)]
unsafe fn fast_get_argument(
    ctx: &mut Context,
    frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above.
    unsafe {
        let index = rd(ip, 0);
        let dst = regs.add(rd(ip, 4));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let value = if index < (*frame).argument_count as usize {
            let source = &*ctx
                .vm
                .stack
                .stack
                .as_ptr()
                .add((*frame).fp as usize + CallFrame::FUNCTION_PROLOGUE as usize + index);
            let Some(value) = copy_value(source) else {
                return ptr::null();
            };
            value
        } else {
            JsValue::undefined()
        };
        put(dst, dst_class, value);
        ip.add(8)
    }
}

#[inline(always)]
unsafe fn fast_add(
    _ctx: &mut Context,
    _frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above.
    unsafe {
        let dst = regs.add(rd(ip, 0));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let lhs = &*regs.add(rd(ip, 4));
        let rhs = &*regs.add(rd(ip, 8));
        let Some(value) = lhs.add_fast(rhs) else {
            return ptr::null();
        };
        put(dst, dst_class, value);
        ip.add(12)
    }
}

#[inline(always)]
unsafe fn fast_inc(
    _ctx: &mut Context,
    _frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above.
    unsafe {
        let dst = regs.add(rd(ip, 0));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let src = &*regs.add(rd(ip, 4));
        let Some(number) = src.as_integer32() else {
            return ptr::null();
        };
        if number == i32::MAX {
            return ptr::null();
        }
        put(dst, dst_class, JsValue::from(number + 1));
        ip.add(8)
    }
}

#[inline(always)]
unsafe fn fast_jump(
    _ctx: &mut Context,
    _frame: *mut CallFrame,
    _regs: *mut JsValue,
    base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: a jump target is an instruction of the same image.
    unsafe { base.add(rd(ip, 0)) }
}

#[inline(always)]
unsafe fn fast_jump_if_false(
    _ctx: &mut Context,
    _frame: *mut CallFrame,
    regs: *mut JsValue,
    base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above.
    unsafe {
        let value = &*regs.add(rd(ip, 4));
        let truthy = if let Some(boolean) = value.as_boolean() {
            boolean
        } else if let Some(number) = value.as_integer32() {
            number != 0
        } else if value.is_null_or_undefined() {
            false
        } else if value.is_object() {
            true
        } else {
            return ptr::null();
        };
        if truthy {
            ip.add(8)
        } else {
            base.add(rd(ip, 0))
        }
    }
}

#[inline(always)]
unsafe fn fast_get_property_by_name(
    _ctx: &mut Context,
    frame: *mut CallFrame,
    regs: *mut JsValue,
    _base: *const u8,
    ip: *const u8,
) -> *const u8 {
    // SAFETY: as above. The cache index was checked by the bytecode compiler.
    unsafe {
        let dst = regs.add(rd(ip, 0));
        let dst_class = (*dst).chain_class();
        if dst_class == 2 {
            return ptr::null();
        }
        let source = &*regs.add(rd(ip, 4));
        let Some(object) = source.as_object_borrowed() else {
            return ptr::null();
        };
        if !object.uses_ordinary_property_reads() {
            return ptr::null();
        }
        if B_UNGUARDED {
            // SAFETY: no code runs between the reads and the end of this body, so nothing writes
            // the object or the cache. The bytecode compiler emits cache indices below the length.
            let cache = (*frame).code_block.ic.as_ptr().add(rd(ip, 8));
            let Some(borrowed) = object.chain_borrow_unguarded() else {
                return ptr::null();
            };
            let Some(index) = (*cache).chain_own_index_unguarded(borrowed.shape()) else {
                return ptr::null();
            };
            let Some(slot) = borrowed.properties().storage.get(index) else {
                return ptr::null();
            };
            let Some(value) = copy_value(slot) else {
                return ptr::null();
            };
            put(dst, dst_class, value);
            return ip.add(12);
        }
        let cache = (*frame).code_block.ic.get_unchecked(rd(ip, 8));
        let borrowed = object.borrow();
        let Some(index) = cache.chain_own_index(borrowed.shape()) else {
            return ptr::null();
        };
        let Some(slot) = borrowed.properties().storage.get(index) else {
            return ptr::null();
        };
        let Some(value) = copy_value(slot) else {
            return ptr::null();
        };
        drop(borrowed);
        put(dst, dst_class, value);
        ip.add(12)
    }
}

// ---- the old signature ----

macro_rules! lean {
    ($name:ident, $fast:ident, $old:ident) => {
        pub(super) unsafe fn $name(
            ctx: &mut Context,
            pc: u32,
            operands: NonNull<[u8]>,
            completion: &mut Option<CompletionRecord>,
        ) -> bool {
            // SAFETY: the loop passes the image bytes after the opcode at `pc`.
            unsafe {
                let ip = operands.as_ptr().cast::<u8>().cast_const();
                let base = ip.sub(pc as usize + 1);
                let frame = ctx.vm.current_frame_ptr.as_ptr();
                let regs = ctx.vm.stack.stack.as_mut_ptr().add((*frame).rp as usize);
                let next = $fast(ctx, frame, regs, base, ip);
                if next.is_null() {
                    return super::$old(ctx, pc, operands, completion);
                }
                (*frame).pc = next.offset_from(base) as u32;
                false
            }
        }
    };
}

lean!(lean_move, fast_move, interpret_move);
lean!(lean_this, fast_this, interpret_this);
lean!(lean_get_argument, fast_get_argument, interpret_get_argument);
lean!(lean_add, fast_add, interpret_add);
lean!(lean_inc, fast_inc, interpret_inc);
lean!(lean_jump, fast_jump, interpret_jump);
lean!(lean_jump_if_false, fast_jump_if_false, interpret_jump_if_false);
lean!(
    lean_get_property_by_name,
    fast_get_property_by_name,
    interpret_get_property_by_name
);

/// Replaces the table entries of the lean handlers.
pub(super) const fn install_lean(handlers: &mut [super::InterpreterHandler; 256]) {
    handlers[Opcode::Move as usize] = lean_move;
    handlers[Opcode::This as usize] = lean_this;
    handlers[Opcode::GetArgument as usize] = lean_get_argument;
    handlers[Opcode::Add as usize] = lean_add;
    handlers[Opcode::Inc as usize] = lean_inc;
    handlers[Opcode::Jump as usize] = lean_jump;
    handlers[Opcode::JumpIfFalse as usize] = lean_jump_if_false;
    handlers[Opcode::GetPropertyByName as usize] = lean_get_property_by_name;
}

// ---- chained handlers ----

/// Leaves the chain. `next` is the instruction that runs next, and `unused` is the number of
/// instructions that were charged and did not run.
#[inline(never)]
unsafe fn leave(
    ctx: &mut Context,
    frame: *mut CallFrame,
    next: *const u8,
    base: *const u8,
    unused: u32,
) -> bool {
    // SAFETY: the frame is the current frame.
    unsafe {
        (*frame).pc = next.offset_from(base) as u32;
    }
    if unused != 0 && ctx.requires_execution_checkpoints() {
        ctx.refund_fused_instructions(unused);
    }
    std::hint::black_box(false)
}

/// Runs the opcode with the general handler and leaves the chain.
#[inline(never)]
unsafe fn fallback(
    ctx: &mut Context,
    frame: *mut CallFrame,
    ip: *const u8,
    _regs: *mut JsValue,
    base: *const u8,
    steps: u32,
    completion: &mut Option<CompletionRecord>,
) -> bool {
    // SAFETY: `ip` is just after an opcode of the current image.
    unsafe {
        if steps != 0 && ctx.requires_execution_checkpoints() {
            ctx.refund_fused_instructions(steps);
        }
        let opcode = *ip.sub(1) as usize;
        let pc = ip.sub(1).offset_from(base) as usize;
        let length = (*frame).code_block.bytecode.interpreter_bytes().len();
        let operands = NonNull::slice_from_raw_parts(
            NonNull::new_unchecked(ip.cast_mut()),
            length - pc - 1,
        );
        INTERPRETER_HANDLERS[opcode](ctx, pc as u32, operands, completion)
    }
}

macro_rules! chained {
    ($name:ident, $fast:ident) => {
        unsafe fn $name(
            ctx: &mut Context,
            frame: *mut CallFrame,
            ip: *const u8,
            regs: *mut JsValue,
            base: *const u8,
            steps: u32,
            completion: &mut Option<CompletionRecord>,
        ) -> bool {
            // SAFETY: see the fast bodies.
            unsafe {
                let next = $fast(ctx, frame, regs, base, ip);
                if next.is_null() {
                    if STATS {
                        MISSES[*ip.sub(1) as usize] += 1;
                    }
                    return fallback(ctx, frame, ip, regs, base, steps, completion);
                }
                if STATS {
                    HITS[*ip.sub(1) as usize] += 1;
                }
                if steps == 0 {
                    return leave(ctx, frame, next, base, 0);
                }
                let opcode = *next as usize;
                return CHAIN_NEXT[opcode](
                    ctx,
                    frame,
                    next.add(1),
                    regs,
                    base,
                    steps - 1,
                    completion,
                );
            }
        }
    };
}

chained!(chain_move, fast_move);
chained!(chain_this, fast_this);
chained!(chain_get_argument, fast_get_argument);
chained!(chain_add, fast_add);
chained!(chain_inc, fast_inc);
chained!(chain_jump, fast_jump);
chained!(chain_jump_if_false, fast_jump_if_false);
chained!(chain_get_property_by_name, fast_get_property_by_name);

const fn build_next() -> [ChainFn; 256] {
    let mut table = [fallback as ChainFn; 256];
    table[Opcode::Move as usize] = chain_move;
    table[Opcode::This as usize] = chain_this;
    table[Opcode::GetArgument as usize] = chain_get_argument;
    table[Opcode::Add as usize] = chain_add;
    table[Opcode::Inc as usize] = chain_inc;
    table[Opcode::Jump as usize] = chain_jump;
    table[Opcode::JumpIfFalse as usize] = chain_jump_if_false;
    table[Opcode::GetPropertyByName as usize] = chain_get_property_by_name;
    table
}

static CHAIN_NEXT: [ChainFn; 256] = build_next();

const fn build_entry() -> [Option<ChainFn>; 256] {
    let mut table: [Option<ChainFn>; 256] = [None; 256];
    table[Opcode::Move as usize] = Some(chain_move);
    table[Opcode::This as usize] = Some(chain_this);
    table[Opcode::GetArgument as usize] = Some(chain_get_argument);
    table[Opcode::Add as usize] = Some(chain_add);
    table[Opcode::Inc as usize] = Some(chain_inc);
    table[Opcode::Jump as usize] = Some(chain_jump);
    table[Opcode::JumpIfFalse as usize] = Some(chain_jump_if_false);
    table[Opcode::GetPropertyByName as usize] = Some(chain_get_property_by_name);
    table
}

pub(crate) static CHAIN_ENTRY: [Option<ChainFn>; 256] = build_entry();

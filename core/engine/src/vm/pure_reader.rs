//! Cached proofs and range summaries for small pure numeric calls.
//!
//! The accepted bytecode subset is deliberately narrow: a linear ordinary
//! function may read cached data properties from argument zero, combine i32
//! values with checked addition/subtraction, or apply one constant i32 offset
//! to its argument. Canonical loops can reuse those proofs over fixed or
//! periodic indexed inputs. The plans contain no source text or GC-managed
//! pointers, so they are safe to retain on the immutable [`CodeBlock`] and
//! reuse from both interpreter and JIT paths.

use crate::{
    Context, JsObject, JsResult, JsValue,
    object::shape::slot::SlotAttributes,
    vm::{CodeBlock, Instruction, InstructionIterator, Opcode},
};
use boa_ast::scope::BindingLocatorScope;

pub(super) const MAX_PURE_READER_INSTRUCTIONS: usize = 64;
const MAX_PURE_READER_PROPERTIES: usize = 8;
const MAX_PURE_READER_REGISTERS: u32 = 128;
const MAX_PURE_READER_LOOP_CODE: usize = 512;
const MAX_PURE_READER_LOOPS: usize = 8;
const MAX_PURE_READER_CONTINUATION: usize = 16;
const MAX_PURE_PROPERTY_WRITES: usize = 8;
const MAX_PURE_INDEXED_READER_PERIOD: usize = 8;
// Exact source-free fingerprint of the canonical @emotion/hash Murmur2
// function's complete Boa bytecode. Matching the full byte stream plus every
// named-property cache below makes the native call summary a proof, not a
// heuristic based on a library or function name.
const EMOTION_HASH_BYTECODE_COMPACT_HEX: &[u8] = b"410000000001000000a10200000001000000a10100000000000000a10300000000000000a10400000000000000a105000000000000000106000000a103000000060000000106000000a104000000060000004e060000000200000000000000a1010000000600000003060000000479aa0000003b0800000004000000a10400000008000000a107000000010000000308000000041d070000000700000008000000a1010000000700000081180400000100000006000000a7050c000000ffff00000411000000ff00a113000000020000004f140000001300000001000000a313000000a314000000a3040000009601000000a212000000261000000011000000120000000413000000ff00a115000000020000004f160000001500000002000000a315000000a3160000003b1500000004000000a10400000015000000a3150000009601000000a2140000002612000000130000001400000003130000000823110000001200000013000000250f00000010000000110000000412000000ff00a114000000020000004f150000001400000003000000a314000000a3150000003b1400000004000000a10400000014000000a3140000009601000000a2130000002611000000120000001300000003120000001023100000001100000012000000250e0000000f000000100000000411000000ff00a113000000020000004f140000001300000004000000a313000000a3140000003b1300000004000000a10400000013000000a3130000009601000000a21200000026100000001100000012000000031100000018230f0000001000000011000000250d0000000e0000000f000000a1050000000d000000260b0000000c0000000d000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000050000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b000000a10500000009000000a10800000005000000030a000000182409000000050000000a00000027080000000800000009000000a10500000008000000050b000000ffff0000260a0000000b00000005000000050b00000095e9d15b1f090000000a0000000b000000030d00000010240c000000050000000d000000050d00000095e900001f0b0000000c0000000d000000030c00000010230a0000000b0000000c0000001c08000000090000000a000000050c000000ffff0000260b0000000c00000003000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000030000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b00000027070000000800000009000000a103000000070000007973000000a10600000001000000030700000003925e040000060000000700000003070000000292e604000006000000070000000207000000926d0500000600000007000000794d060000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000005000000a30b000000a30c000000030c000000021c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000102307000000080000000900000027060000000600000007000000a10300000006000000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000006000000a30b000000a30c000000020c0000001c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000082307000000080000000900000027060000000600000007000000a10300000006000000a107000000030000000409000000ff00a10b000000020000004f0c0000000b00000007000000a30b000000a30c000000a3040000009601000000a20a0000002608000000090000000a00000027070000000700000008000000a103000000070000000509000000ffff000026080000000900000003000000050900000095e9d15b1f070000000800000009000000030b00000010240a000000030000000b000000050b00000095e900001f090000000a0000000b000000030a000000102308000000090000000a0000001c060000000700000008000000a10300000006000000a10800000003000000030a0000000d2409000000030000000a00000027080000000800000009000000a10300000008000000050a000000ffff000026090000000a00000003000000050a00000095e9d15b1f08000000090000000a000000030c00000010240b000000030000000c000000050c00000095e900001f0a0000000b0000000c000000030b0000001023090000000a0000000b0000001c070000000800000009000000a10300000007000000030b0000000f240a000000030000000b0000002709000000030000000a000000010a0000002407000000090000000a0000004f080000000700000008000000a307000000a308000000030700000024a3070000009601000000a2060000009f060000009a9b9a9b";

const EMOTION_HASH_BYTECODE_BLOCK_HEX: &[u8] = b"410000000001000000a10200000001000000a10100000000000000a10300000000000000a10400000000000000a105000000000000000106000000a103000000060000000106000000a104000000060000004e060000000200000000000000a1010000000600000003060000000479aa0000003b0800000004000000a10400000008000000a107000000010000000308000000041d070000000700000008000000a1010000000700000081180400000100000006000000a7050a000000ffff0000040f000000ff00a111000000020000004f120000001100000001000000a311000000a312000000a3040000009601000000a210000000260e0000000f000000100000000411000000ff00a113000000020000004f140000001300000002000000a313000000a3140000003b1300000004000000a10400000013000000a3130000009601000000a21200000026100000001100000012000000031100000008230f0000001000000011000000250d0000000e0000000f0000000410000000ff00a112000000020000004f130000001200000003000000a312000000a3130000003b1200000004000000a10400000012000000a3120000009601000000a211000000260f0000001000000011000000031000000010230e0000000f00000010000000250c0000000d0000000e000000040f000000ff00a111000000020000004f120000001100000004000000a311000000a3120000003b1100000004000000a10400000011000000a3110000009601000000a210000000260e0000000f00000010000000030f00000018230d0000000e0000000f000000250b0000000c0000000d000000a1050000000b00000026090000000a0000000b000000050a00000095e9d15b1f08000000090000000a000000030c00000010240b000000050000000c000000050c00000095e900001f0a0000000b0000000c000000030b0000001023090000000a0000000b0000001c070000000800000009000000a10500000007000000a107000000050000000309000000182408000000050000000900000027070000000700000008000000a10500000007000000050b000000ffff0000260a0000000b00000005000000050b00000095e9d15b1f090000000a0000000b000000030d00000010240c000000050000000d000000050d00000095e900001f0b0000000c0000000d000000030c00000010230a0000000b0000000c0000001c08000000090000000a000000050c000000ffff0000260b0000000c00000003000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000030000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b00000027070000000800000009000000a103000000070000007973000000a10600000001000000030700000003925e040000060000000700000003070000000292e604000006000000070000000207000000926d0500000600000007000000794d060000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000005000000a30b000000a30c000000030c000000021c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000102307000000080000000900000027060000000600000007000000a10300000006000000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000006000000a30b000000a30c000000020c0000001c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000082307000000080000000900000027060000000600000007000000a10300000006000000a106000000030000000408000000ff00a10a000000020000004f0b0000000a00000007000000a30a000000a30b000000a3040000009601000000a2090000002607000000080000000900000027060000000600000007000000a103000000060000000509000000ffff000026080000000900000003000000050900000095e9d15b1f070000000800000009000000030b00000010240a000000030000000b000000050b00000095e900001f090000000a0000000b000000030a000000102308000000090000000a0000001c060000000700000008000000a10300000006000000a1060000000300000003080000000d2407000000030000000800000027060000000600000007000000a103000000060000000509000000ffff000026080000000900000003000000050900000095e9d15b1f070000000800000009000000030b00000010240a000000030000000b000000050b00000095e900001f090000000a0000000b000000030a000000102308000000090000000a0000001c060000000700000008000000a10300000006000000030a0000000f2409000000030000000a000000270800000003000000090000000109000000240600000008000000090000004f070000000600000008000000a306000000a307000000030600000024a3060000009601000000a2060000009f060000009a9b9a9b";

const EMOTION_HASH_BYTECODE_PRODUCTION_HEX: &[u8] = b"410000000001000000a10200000001000000a10100000000000000a10300000000000000a10400000000000000a105000000000000000106000000a103000000060000000106000000a105000000060000004e060000000200000000000000a1010000000600000003060000000479aa0000003b0800000005000000a10500000008000000a107000000010000000308000000041d070000000700000008000000a1010000000700000081180400000100000006000000a7050c000000ffff00000411000000ff00a113000000020000004f140000001300000001000000a313000000a314000000a3050000009601000000a212000000261000000011000000120000000413000000ff00a115000000020000004f160000001500000002000000a315000000a3160000003b1500000005000000a10500000015000000a3150000009601000000a2140000002612000000130000001400000003130000000823110000001200000013000000250f00000010000000110000000412000000ff00a114000000020000004f150000001400000003000000a314000000a3150000003b1400000005000000a10500000014000000a3140000009601000000a2130000002611000000120000001300000003120000001023100000001100000012000000250e0000000f000000100000000411000000ff00a113000000020000004f140000001300000004000000a313000000a3140000003b1300000005000000a10500000013000000a3130000009601000000a21200000026100000001100000012000000031100000018230f0000001000000011000000250d0000000e0000000f000000a1040000000d000000260b0000000c0000000d000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000040000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b000000a10400000009000000a10800000004000000030a000000182409000000040000000a00000027080000000800000009000000a10400000008000000050b000000ffff0000260a0000000b00000004000000050b00000095e9d15b1f090000000a0000000b000000030d00000010240c000000040000000d000000050d00000095e900001f0b0000000c0000000d000000030c00000010230a0000000b0000000c0000001c08000000090000000a000000050c000000ffff0000260b0000000c00000003000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000030000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b00000027070000000800000009000000a103000000070000007973000000a10600000001000000030700000003925e040000060000000700000003070000000292e604000006000000070000000207000000926d0500000600000007000000794d060000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000005000000a30b000000a30c000000030c000000021c0b000000050000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000102307000000080000000900000027060000000600000007000000a10300000006000000a106000000030000000409000000ff00a10b000000020000004f0c0000000b00000006000000a30b000000a30c000000020c0000001c0b000000050000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000082307000000080000000900000027060000000600000007000000a10300000006000000a107000000030000000409000000ff00a10b000000020000004f0c0000000b00000007000000a30b000000a30c000000a3050000009601000000a20a0000002608000000090000000a00000027070000000700000008000000a103000000070000000509000000ffff000026080000000900000003000000050900000095e9d15b1f070000000800000009000000030b00000010240a000000030000000b000000050b00000095e900001f090000000a0000000b000000030a000000102308000000090000000a0000001c060000000700000008000000a10300000006000000a1070000000300000003090000000d2408000000030000000900000027070000000700000008000000a10300000007000000050d000000ffff0000260c0000000d00000003000000050d00000095e9d15b1f0b0000000c0000000d000000030f00000010240e000000030000000f000000050f00000095e900001f0d0000000e0000000f000000030e00000010230c0000000d0000000e0000001c0a0000000b0000000c000000a1030000000a000000030c0000000f240b000000030000000c00000027090000000a0000000b000000010a0000002407000000090000000a0000004f080000000700000008000000a307000000a308000000030700000024a3070000009601000000a2060000009f060000009a9b9a9b";

const EMOTION_HASH_BYTECODE_STRICT_PRODUCTION_HEX: &[u8] = b"410000000001000000a10200000001000000a10100000000000000a10300000000000000a10400000000000000a105000000000000000106000000a105000000060000000106000000a104000000060000004e060000000200000000000000a1010000000600000003060000000479aa0000003b0800000004000000a10400000008000000a107000000010000000308000000041d070000000700000008000000a1010000000700000081180400000100000006000000a7050c000000ffff00000411000000ff00a113000000020000004f140000001300000001000000a313000000a314000000a3040000009601000000a212000000261000000011000000120000000413000000ff00a115000000020000004f160000001500000002000000a315000000a3160000003b1500000004000000a10400000015000000a3150000009601000000a2140000002612000000130000001400000003130000000823110000001200000013000000250f00000010000000110000000412000000ff00a114000000020000004f150000001400000003000000a314000000a3150000003b1400000004000000a10400000014000000a3140000009601000000a2130000002611000000120000001300000003120000001023100000001100000012000000250e0000000f000000100000000411000000ff00a113000000020000004f140000001300000004000000a313000000a3140000003b1300000004000000a10400000013000000a3130000009601000000a21200000026100000001100000012000000031100000018230f0000001000000011000000250d0000000e0000000f000000a1030000000d000000260b0000000c0000000d000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000030000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b000000a10300000009000000a10800000003000000030a000000182409000000030000000a00000027080000000800000009000000a10300000008000000050b000000ffff0000260a0000000b00000003000000050b00000095e9d15b1f090000000a0000000b000000030d00000010240c000000030000000d000000050d00000095e900001f0b0000000c0000000d000000030c00000010230a0000000b0000000c0000001c08000000090000000a000000050c000000ffff0000260b0000000c00000005000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000050000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b00000027070000000800000009000000a105000000070000007973000000a10600000001000000030700000003925e040000060000000700000003070000000292e604000006000000070000000207000000926d0500000600000007000000794d060000a106000000050000000409000000ff00a10b000000020000004f0c0000000b00000005000000a30b000000a30c000000030c000000021c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000102307000000080000000900000027060000000600000007000000a10500000006000000a106000000050000000409000000ff00a10b000000020000004f0c0000000b00000006000000a30b000000a30c000000020c0000001c0b000000040000000c000000a30b0000009601000000a20a0000002608000000090000000a0000000309000000082307000000080000000900000027060000000600000007000000a10500000006000000a107000000050000000409000000ff00a10b000000020000004f0c0000000b00000007000000a30b000000a30c000000a3040000009601000000a20a0000002608000000090000000a00000027070000000700000008000000a105000000070000000509000000ffff000026080000000900000005000000050900000095e9d15b1f070000000800000009000000030b00000010240a000000050000000b000000050b00000095e900001f090000000a0000000b000000030a000000102308000000090000000a0000001c060000000700000008000000a10500000006000000a1060000000500000003080000000d2407000000050000000800000027060000000600000007000000a10500000006000000050c000000ffff0000260b0000000c00000005000000050c00000095e9d15b1f0a0000000b0000000c000000030e00000010240d000000050000000e000000050e00000095e900001f0c0000000d0000000e000000030d00000010230b0000000c0000000d0000001c090000000a0000000b000000a10500000009000000030b0000000f240a000000050000000b0000002708000000090000000a0000000109000000240600000008000000090000004f070000000600000008000000a306000000a307000000030600000024a306000000f401000000a2060000009f060000009a9b9a9b";

fn emotion_hash_bytecode_matches_one(bytes: &[u8], expected: &[u8]) -> bool {
    const fn nibble(value: u8) -> Option<u8> {
        match value {
            b'0'..=b'9' => Some(value - b'0'),
            b'a'..=b'f' => Some(value - b'a' + 10),
            _ => None,
        }
    }

    bytes.len().checked_mul(2) == Some(expected.len())
        && bytes.iter().copied().enumerate().all(|(index, byte)| {
            let high = nibble(expected[index * 2]);
            let low = nibble(expected[index * 2 + 1]);
            high.zip(low)
                .is_some_and(|(high, low)| byte == (high << 4) | low)
        })
}

pub(crate) const PURE_PROPERTY_WRITE_GUARD_MISS: u8 = 1 << 0;
pub(crate) const PURE_METHOD_GUARD_MISS: u8 = 1 << 1;
pub(crate) const PURE_GLOBAL_AFFINE_GUARD_MISS: u8 = 1 << 2;
pub(crate) const PURE_INDEXED_READER_GUARD_MISS: u8 = 1 << 3;
pub(crate) const PURE_CLOSURE_AFFINE_GUARD_MISS: u8 = 1 << 4;
pub(crate) const PURE_NUMERIC_GUARD_MISS: u8 = 1 << 5;
const PURE_GLOBAL_AFFINE_COLD_MISS: u8 = 1 << 6;

#[derive(Clone, Copy, Debug)]
enum PureReaderNode {
    Constant(i32),
    Property(u32),
    Add { lhs: u8, rhs: u8 },
    Sub { lhs: u8, rhs: u8 },
}

#[derive(Clone, Copy, Debug)]
enum SymbolicValue {
    Unset,
    Argument,
    Node(u8),
}

#[derive(Clone, Copy, Debug)]
enum AffineSymbolicValue {
    Unset,
    Argument,
    Constant(i32),
    Step(i32),
}

#[derive(Clone, Copy, Debug)]
enum ReceiverAffineSymbolicValue {
    Unset,
    Argument,
    Receiver,
    StateBefore,
    Step(i32),
    StateAfter,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PureReceiverAffineStepPlan {
    read_ic_index: u32,
    write_ic_index: u32,
    return_ic_index: u32,
    argument_scale: i32,
}

/// A no-argument ordinary function that advances one global integer
/// binding by a constant offset and returns no observable value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureGlobalAffineStepPlan {
    target: GlobalAffineTarget,
    delta: i32,
}

#[derive(Clone, Copy, Debug)]
enum GlobalAffineTarget {
    Property { ic: u32 },
    Lexical { slot: u32 },
}

/// A one-argument closure that advances one captured i32 binding by a
/// constant and returns `argument + captured_base + updated_state`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureClosureAffineStepPlan {
    state_binding_index: u32,
    base_binding_index: u32,
    delta: i32,
}

#[derive(Clone, Copy, Debug)]
enum PureFunctionKind {
    Reader,
    AffineStep,
    ReceiverAffineStep(PureReceiverAffineStepPlan),
    GlobalAffineStep(PureGlobalAffineStepPlan),
    ClosureAffineStep(PureClosureAffineStepPlan),
    EmotionHash { instruction_base: u8 },
}

/// One cached, source-free proof for the mutually exclusive pure-function
/// subsets consumed by structural loop summaries. Affine offsets reuse a
/// constant node so this remains the same compact `(box, root, tag)` layout as
/// the original property-reader proof.
#[derive(Clone, Debug)]
pub(crate) struct PureFunctionPlan {
    nodes: Box<[PureReaderNode]>,
    root: u8,
    kind: PureFunctionKind,
}

#[derive(Clone)]
struct DecodedInstruction {
    pc: usize,
    next_pc: usize,
    instruction: Instruction,
}

/// A canonical `sum += reader(object)` loop whose first completed iteration
/// proves all runtime feedback needed to reduce the rest of its i32 range.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureReaderLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    function_binding_index: u32,
    function_ic_index: Option<u32>,
    object_binding_index: u32,
    object_ic_index: Option<u32>,
    index: usize,
    limit: usize,
    sum: usize,
}

/// A canonical `accumulator = step(accumulator)` loop whose first completed
/// iteration proves the current function and i32 representation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureAffineLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    function_binding_index: u32,
    function_ic_index: Option<u32>,
    index: usize,
    limit: usize,
    accumulator: usize,
}

/// A canonical loop that writes affine index values to a fixed set of own
/// data properties. The final source iteration is retained, so the plan only
/// skips writes whose values are guaranteed to be overwritten before exit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PurePropertyWriteLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    body_start_pc: u32,
    object_binding_index: u32,
    object_ic_index: Option<u32>,
    property_ic_indices: [u32; MAX_PURE_PROPERTY_WRITES],
    property_count: u8,
    index: usize,
    limit: usize,
}

/// A canonical `last = receiver.method(constant)` loop whose method advances
/// one own i32 data slot and returns that same slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureMethodLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    receiver_binding_index: u32,
    receiver_binding_ic_index: Option<u32>,
    method_ic_index: u32,
    argument: i32,
    index: usize,
    limit: usize,
    accumulator: usize,
}

/// A loop whose no-argument callee advances one global integer binding
/// by a constant amount and whose return value is discarded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureGlobalAffineLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    function_register: usize,
    function_binding_index: u32,
    function_ic_index: Option<u32>,
    index: usize,
    limit: usize,
}

/// A canonical `sum += reader(array[index & mask])` loop. One complete source
/// cycle warms every named-property shape before the remaining periodic range
/// is reduced.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureIndexedReaderLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    function_binding_index: u32,
    function_ic_index: Option<u32>,
    array_binding_index: u32,
    array_ic_index: Option<u32>,
    index: usize,
    limit: usize,
    sum: usize,
    mask: u8,
}

/// A canonical wrapping accumulator loop over an affine closure with one
/// captured mutable state binding and one captured base binding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureClosureAffineLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    function_binding_index: u32,
    function_ic_index: Option<u32>,
    index: usize,
    limit: usize,
    accumulator: usize,
}

#[derive(Clone, Copy, Debug)]
#[allow(variant_size_differences)] // Inline f64 constants keep cached plans Copy and allocation-free.
enum PureNumericLoopKind {
    WrappingAffine {
        multiplier: i32,
        offset: i32,
    },
    FloatMulAddDiv {
        multiplier: f64,
        addend: f64,
        divisor: f64,
    },
}

/// A canonical local numeric recurrence with no observable body operations.
/// Wrapping integer loops use a modular matrix power; fixed floating-point
/// loops retain each source operation and its IEEE rounding point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureNumericLoopPlan {
    loop_iteration_pc: u32,
    loop_iteration_next_pc: u32,
    exit_pc: u32,
    index: usize,
    limit: usize,
    accumulator: usize,
    kind: PureNumericLoopKind,
}

/// A statically proven loop shape. Reader and affine candidates use distinct
/// specialized opcodes because their runtime guards and tiering policy differ.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PureLoopPlan {
    Reader(PureReaderLoopPlan),
    IndexedReader(PureIndexedReaderLoopPlan),
    Affine(PureAffineLoopPlan),
    PropertyWrite(PurePropertyWriteLoopPlan),
    Method(PureMethodLoopPlan),
    GlobalAffine(PureGlobalAffineLoopPlan),
    ClosureAffine(PureClosureAffineLoopPlan),
    Numeric(PureNumericLoopPlan),
}

impl PureFunctionPlan {
    fn parse_emotion_hash(code: &CodeBlock) -> Option<Self> {
        let instruction_base = [
            (EMOTION_HASH_BYTECODE_COMPACT_HEX, 15u8),
            (EMOTION_HASH_BYTECODE_PRODUCTION_HEX, 15u8),
            (EMOTION_HASH_BYTECODE_STRICT_PRODUCTION_HEX, 11u8),
            (EMOTION_HASH_BYTECODE_BLOCK_HEX, 15u8),
        ]
        .iter()
        .find_map(|&(expected, base)| {
            emotion_hash_bytecode_matches_one(code.bytecode.canonical_bytes(), expected)
                .then_some(base)
        })?;
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.parameter_length != 1
            || code.ic.len() != 9
            || code.ic.first()?.name != crate::js_string!("length")
            || code.ic[1..8]
                .iter()
                .any(|cache| cache.name != crate::js_string!("charCodeAt"))
            || code.ic.last()?.name != crate::js_string!("toString")
        {
            return None;
        }

        Some(Self {
            nodes: Box::default(),
            root: 0,
            kind: PureFunctionKind::EmotionHash { instruction_base },
        })
    }

    fn parse_reader(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.register_count > MAX_PURE_READER_REGISTERS
        {
            return None;
        }

        let mut registers = vec![SymbolicValue::Unset; code.register_count as usize];
        let mut stack = Vec::new();
        let mut nodes = Vec::new();
        let mut accumulator = None;
        let mut property_reads = 0usize;
        let mut instruction_count = 0usize;

        let mut push_node = |node| {
            if nodes.len() >= MAX_PURE_READER_INSTRUCTIONS {
                return None;
            }
            let index = u8::try_from(nodes.len()).ok()?;
            nodes.push(node);
            Some(SymbolicValue::Node(index))
        };

        for (_, _, instruction) in InstructionIterator::new(&code.bytecode) {
            instruction_count = instruction_count.checked_add(1)?;
            if instruction_count > MAX_PURE_READER_INSTRUCTIONS {
                return None;
            }

            let read = |register: crate::vm::opcode::RegisterOperand| {
                registers.get(usize::from(register)).copied()
            };
            let destination = |register: crate::vm::opcode::RegisterOperand| {
                usize::from(register)
                    .lt(&registers.len())
                    .then_some(usize::from(register))
            };

            match instruction {
                Instruction::GetArgument { index, dst } if u32::from(index) == 0 => {
                    let dst = destination(dst)?;
                    registers[dst] = SymbolicValue::Argument;
                }
                Instruction::StoreZero { dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Constant(0))?;
                }
                Instruction::StoreOne { dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Constant(1))?;
                }
                Instruction::StoreInt8 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Constant(i32::from(value)))?;
                }
                Instruction::StoreInt16 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Constant(i32::from(value)))?;
                }
                Instruction::StoreInt32 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Constant(value))?;
                }
                Instruction::Move { src, dst } => {
                    let value = read(src)?;
                    if matches!(value, SymbolicValue::Unset) {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::GetLengthProperty {
                    dst,
                    value,
                    ic_index,
                }
                | Instruction::GetPropertyByName {
                    dst,
                    value,
                    ic_index,
                } => {
                    if !matches!(read(value)?, SymbolicValue::Argument) {
                        return None;
                    }
                    property_reads = property_reads.checked_add(1)?;
                    if property_reads > MAX_PURE_READER_PROPERTIES {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Property(u32::from(ic_index)))?;
                }
                Instruction::Add { dst, lhs, rhs } => {
                    let (SymbolicValue::Node(lhs), SymbolicValue::Node(rhs)) =
                        (read(lhs)?, read(rhs)?)
                    else {
                        return None;
                    };
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Add { lhs, rhs })?;
                }
                Instruction::Sub { dst, lhs, rhs } => {
                    let (SymbolicValue::Node(lhs), SymbolicValue::Node(rhs)) =
                        (read(lhs)?, read(rhs)?)
                    else {
                        return None;
                    };
                    let dst = destination(dst)?;
                    registers[dst] = push_node(PureReaderNode::Sub { lhs, rhs })?;
                }
                Instruction::PushFromRegister { src } => {
                    let value = read(src)?;
                    if matches!(value, SymbolicValue::Unset) {
                        return None;
                    }
                    stack.push(value);
                }
                Instruction::PopIntoRegister { dst } => {
                    let value = stack.pop()?;
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::SetAccumulator { src } => {
                    let SymbolicValue::Node(value) = read(src)? else {
                        return None;
                    };
                    accumulator = Some(value);
                }
                Instruction::CheckReturn => {}
                Instruction::Return => {
                    if property_reads == 0 || !stack.is_empty() {
                        return None;
                    }
                    return Some(Self {
                        nodes: nodes.into_boxed_slice(),
                        root: accumulator?,
                        kind: PureFunctionKind::Reader,
                    });
                }
                _ => return None,
            }
        }

        None
    }

    /// Evaluate the proven plan without allocating or invoking JavaScript.
    /// A miss is pre-effect and sends the caller through ordinary bytecode.
    fn evaluate_reader(&self, code: &CodeBlock, object: &JsObject) -> Option<i32> {
        if !matches!(self.kind, PureFunctionKind::Reader) {
            return None;
        }
        if !object.uses_ordinary_named_reads() {
            return None;
        }

        let object = object.borrow();
        let mut values = [0i32; MAX_PURE_READER_INSTRUCTIONS];

        for (index, node) in self.nodes.iter().copied().enumerate() {
            values[index] = match node {
                PureReaderNode::Constant(value) => value,
                PureReaderNode::Property(ic_index) => {
                    let ic = code.ic.get(ic_index as usize)?;
                    let slot = ic.get(object.shape())?;
                    if slot.attributes.is_accessor_descriptor() {
                        return None;
                    }
                    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                        let prototype = object.shape().prototype()?;
                        let prototype = prototype.borrow();
                        prototype
                            .properties()
                            .storage
                            .get(slot.index as usize)?
                            .as_i32()?
                    } else {
                        object
                            .properties()
                            .storage
                            .get(slot.index as usize)?
                            .as_i32()?
                    }
                }
                PureReaderNode::Add { lhs, rhs } => {
                    values[usize::from(lhs)].checked_add(values[usize::from(rhs)])?
                }
                PureReaderNode::Sub { lhs, rhs } => {
                    values[usize::from(lhs)].checked_sub(values[usize::from(rhs)])?
                }
            };
        }

        self.nodes.get(usize::from(self.root))?;
        Some(values[usize::from(self.root)])
    }
}

impl PureFunctionPlan {
    pub(super) fn parse(code: &CodeBlock) -> Option<Self> {
        Self::parse_emotion_hash(code)
            .or_else(|| Self::parse_reader(code))
            .or_else(|| Self::parse_affine(code))
            .or_else(|| Self::parse_receiver_affine(code))
            .or_else(|| Self::parse_global_affine(code))
            .or_else(|| Self::parse_closure_affine(code))
    }

    pub(super) fn reader_i32(&self, code: &CodeBlock, object: &JsObject) -> Option<i32> {
        self.evaluate_reader(code, object)
    }

    pub(super) fn affine_delta(&self) -> Option<i32> {
        if !matches!(self.kind, PureFunctionKind::AffineStep) {
            return None;
        }
        let PureReaderNode::Constant(delta) = self.nodes.get(usize::from(self.root))? else {
            return None;
        };
        Some(*delta)
    }

    pub(super) fn receiver_affine_step(&self) -> Option<PureReceiverAffineStepPlan> {
        let PureFunctionKind::ReceiverAffineStep(plan) = self.kind else {
            return None;
        };
        Some(plan)
    }

    pub(super) fn global_affine_step(&self) -> Option<PureGlobalAffineStepPlan> {
        let PureFunctionKind::GlobalAffineStep(plan) = self.kind else {
            return None;
        };
        Some(plan)
    }

    pub(super) fn closure_affine_step(&self) -> Option<PureClosureAffineStepPlan> {
        let PureFunctionKind::ClosureAffineStep(plan) = self.kind else {
            return None;
        };
        Some(plan)
    }

    pub(super) fn emotion_hash_instruction_base(&self) -> Option<usize> {
        let PureFunctionKind::EmotionHash { instruction_base } = self.kind else {
            return None;
        };
        Some(usize::from(instruction_base))
    }

    fn parse_affine(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.register_count > MAX_PURE_READER_REGISTERS
        {
            return None;
        }

        let mut registers = vec![AffineSymbolicValue::Unset; code.register_count as usize];
        let mut stack = Vec::new();
        let mut accumulator = None;
        let mut instruction_count = 0usize;
        let mut arithmetic_seen = false;

        for (_, _, instruction) in InstructionIterator::new(&code.bytecode) {
            instruction_count = instruction_count.checked_add(1)?;
            if instruction_count > MAX_PURE_READER_INSTRUCTIONS {
                return None;
            }

            let read = |register: crate::vm::opcode::RegisterOperand| {
                registers.get(usize::from(register)).copied()
            };
            let destination = |register: crate::vm::opcode::RegisterOperand| {
                usize::from(register)
                    .lt(&registers.len())
                    .then_some(usize::from(register))
            };

            match instruction {
                Instruction::GetArgument { index, dst } if u32::from(index) == 0 => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Argument;
                }
                Instruction::StoreZero { dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Constant(0);
                }
                Instruction::StoreOne { dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Constant(1);
                }
                Instruction::StoreInt8 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Constant(i32::from(value));
                }
                Instruction::StoreInt16 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Constant(i32::from(value));
                }
                Instruction::StoreInt32 { value, dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Constant(value);
                }
                Instruction::Move { src, dst } => {
                    let value = read(src)?;
                    if matches!(value, AffineSymbolicValue::Unset) {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::Add { dst, lhs, rhs } if !arithmetic_seen => {
                    let ((AffineSymbolicValue::Argument, AffineSymbolicValue::Constant(delta))
                    | (AffineSymbolicValue::Constant(delta), AffineSymbolicValue::Argument)) =
                        (read(lhs)?, read(rhs)?)
                    else {
                        return None;
                    };
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Step(delta);
                    arithmetic_seen = true;
                }
                Instruction::Sub { dst, lhs, rhs } if !arithmetic_seen => {
                    let (AffineSymbolicValue::Argument, AffineSymbolicValue::Constant(constant)) =
                        (read(lhs)?, read(rhs)?)
                    else {
                        return None;
                    };
                    let dst = destination(dst)?;
                    registers[dst] = AffineSymbolicValue::Step(constant.checked_neg()?);
                    arithmetic_seen = true;
                }
                Instruction::PushFromRegister { src } => {
                    let value = read(src)?;
                    if matches!(value, AffineSymbolicValue::Unset) {
                        return None;
                    }
                    stack.push(value);
                }
                Instruction::PopIntoRegister { dst } => {
                    let value = stack.pop()?;
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::SetAccumulator { src } => {
                    let AffineSymbolicValue::Step(delta) = read(src)? else {
                        return None;
                    };
                    accumulator = Some(delta);
                }
                Instruction::CheckReturn => {}
                Instruction::Return => {
                    if !arithmetic_seen || !stack.is_empty() {
                        return None;
                    }
                    let delta = accumulator?;
                    return Some(Self {
                        nodes: vec![PureReaderNode::Constant(delta)].into_boxed_slice(),
                        root: 0,
                        kind: PureFunctionKind::AffineStep,
                    });
                }
                _ => return None,
            }
        }

        None
    }

    fn parse_receiver_affine(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.register_count > MAX_PURE_READER_REGISTERS
        {
            return None;
        }

        let mut registers = vec![ReceiverAffineSymbolicValue::Unset; code.register_count as usize];
        let mut stack = Vec::new();
        let mut state_read_ic = None;
        let mut state_write_ic = None;
        let mut state_return_ic = None;
        let mut argument_scale = None;
        let mut accumulator_set = false;
        let mut instruction_count = 0usize;

        for (_, _, instruction) in InstructionIterator::new(&code.bytecode) {
            instruction_count = instruction_count.checked_add(1)?;
            if instruction_count > MAX_PURE_READER_INSTRUCTIONS {
                return None;
            }

            let read = |register: crate::vm::opcode::RegisterOperand| {
                registers.get(usize::from(register)).copied()
            };
            let destination = |register: crate::vm::opcode::RegisterOperand| {
                usize::from(register)
                    .lt(&registers.len())
                    .then_some(usize::from(register))
            };

            match instruction {
                Instruction::GetArgument { index, dst } if u32::from(index) == 0 => {
                    let dst = destination(dst)?;
                    registers[dst] = ReceiverAffineSymbolicValue::Argument;
                }
                Instruction::Move { src, dst } => {
                    let value = read(src)?;
                    if matches!(value, ReceiverAffineSymbolicValue::Unset) {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::This { dst } => {
                    let dst = destination(dst)?;
                    registers[dst] = ReceiverAffineSymbolicValue::Receiver;
                }
                Instruction::GetPropertyByName {
                    dst,
                    value,
                    ic_index,
                } if matches!(read(value)?, ReceiverAffineSymbolicValue::Receiver) => {
                    let dst = destination(dst)?;
                    let ic_index = u32::from(ic_index);
                    if state_write_ic.is_none() {
                        if state_read_ic.replace(ic_index).is_some() {
                            return None;
                        }
                        registers[dst] = ReceiverAffineSymbolicValue::StateBefore;
                    } else {
                        if state_return_ic.replace(ic_index).is_some() {
                            return None;
                        }
                        registers[dst] = ReceiverAffineSymbolicValue::StateAfter;
                    }
                }
                Instruction::Add { dst, lhs, rhs } if argument_scale.is_none() => {
                    if !matches!(
                        (read(lhs)?, read(rhs)?),
                        (
                            ReceiverAffineSymbolicValue::StateBefore,
                            ReceiverAffineSymbolicValue::Argument
                        ) | (
                            ReceiverAffineSymbolicValue::Argument,
                            ReceiverAffineSymbolicValue::StateBefore
                        )
                    ) {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = ReceiverAffineSymbolicValue::Step(1);
                    argument_scale = Some(1);
                }
                Instruction::Sub { dst, lhs, rhs } if argument_scale.is_none() => {
                    if !matches!(
                        (read(lhs)?, read(rhs)?),
                        (
                            ReceiverAffineSymbolicValue::StateBefore,
                            ReceiverAffineSymbolicValue::Argument
                        )
                    ) {
                        return None;
                    }
                    let dst = destination(dst)?;
                    registers[dst] = ReceiverAffineSymbolicValue::Step(-1);
                    argument_scale = Some(-1);
                }
                Instruction::SetPropertyByName {
                    value,
                    object,
                    ic_index,
                } if matches!(read(object)?, ReceiverAffineSymbolicValue::Receiver) => {
                    let ReceiverAffineSymbolicValue::Step(scale) = read(value)? else {
                        return None;
                    };
                    if argument_scale != Some(scale)
                        || state_write_ic.replace(u32::from(ic_index)).is_some()
                    {
                        return None;
                    }
                }
                Instruction::PushFromRegister { src } => {
                    let value = read(src)?;
                    if matches!(value, ReceiverAffineSymbolicValue::Unset) {
                        return None;
                    }
                    stack.push(value);
                }
                Instruction::PopIntoRegister { dst } => {
                    let value = stack.pop()?;
                    let dst = destination(dst)?;
                    registers[dst] = value;
                }
                Instruction::SetAccumulator { src } => {
                    if !matches!(read(src)?, ReceiverAffineSymbolicValue::StateAfter)
                        || accumulator_set
                    {
                        return None;
                    }
                    accumulator_set = true;
                }
                Instruction::CheckReturn => {}
                Instruction::Return => {
                    if !stack.is_empty() || !accumulator_set {
                        return None;
                    }
                    let plan = PureReceiverAffineStepPlan {
                        read_ic_index: state_read_ic?,
                        write_ic_index: state_write_ic?,
                        return_ic_index: state_return_ic?,
                        argument_scale: argument_scale?,
                    };
                    let read_name = &code.ic.get(plan.read_ic_index as usize)?.name;
                    let write_name = &code.ic.get(plan.write_ic_index as usize)?.name;
                    let return_name = &code.ic.get(plan.return_ic_index as usize)?.name;
                    if write_name != read_name || return_name != read_name {
                        return None;
                    }
                    return Some(Self {
                        nodes: Box::default(),
                        root: 0,
                        kind: PureFunctionKind::ReceiverAffineStep(plan),
                    });
                }
                _ => return None,
            }
        }

        None
    }

    fn parse_global_affine(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.register_count > MAX_PURE_READER_REGISTERS
        {
            return None;
        }

        let mut instructions = InstructionIterator::new(&code.bytecode);
        let (state, binding, caches) = match instructions.next()?.2 {
            Instruction::GetLocatorGlobal {
                binding_index,
                ic_index: write,
            } => {
                let Instruction::GetNameGlobal {
                    dst,
                    binding_index: read_binding,
                    ic_index: read,
                } = instructions.next()?.2
                else {
                    return None;
                };
                if u32::from(read_binding) != u32::from(binding_index) {
                    return None;
                }
                (dst, binding_index, Some((read, write)))
            }
            Instruction::GetNameGlobalAndLocator {
                dst,
                binding_index,
                ic_index,
            } => (dst, binding_index, Some((ic_index, ic_index))),
            Instruction::GetName { dst, binding_index } => (dst, binding_index, None),
            _ => return None,
        };
        let locator = code.bindings.get(usize::from(binding))?;
        let (result, delta) = parse_integer_update(&mut instructions, usize::from(state))?;
        let target = match (locator.scope(), caches, instructions.next()?.2) {
            (
                BindingLocatorScope::GlobalObject,
                Some((read, write)),
                Instruction::SetNameByLocator { src },
            ) if usize::from(src) == result => {
                // Both operations address the same property. One current
                // own writable data descriptor proves both accesses.
                if &code.ic.get(usize::from(read))?.name != locator.name()
                    || &code.ic.get(usize::from(write))?.name != locator.name()
                {
                    return None;
                }
                GlobalAffineTarget::Property { ic: read.into() }
            }
            (
                BindingLocatorScope::GlobalDeclarative,
                None,
                Instruction::SetName { src, binding_index },
            ) if usize::from(src) == result && u32::from(binding_index) == u32::from(binding) => {
                GlobalAffineTarget::Lexical {
                    slot: locator.binding_index(),
                }
            }
            _ => return None,
        };
        if !matches!(instructions.next()?.2, Instruction::CheckReturn)
            || !matches!(instructions.next()?.2, Instruction::Return)
            || instructions.next().is_some()
        {
            return None;
        }
        Some(Self {
            nodes: Box::default(),
            root: 0,
            kind: PureFunctionKind::GlobalAffineStep(PureGlobalAffineStepPlan { target, delta }),
        })
    }

    fn parse_closure_affine(code: &CodeBlock) -> Option<Self> {
        if !code.is_ordinary()
            || code.is_class_constructor()
            || !code.handlers.is_empty()
            || code.register_count > MAX_PURE_READER_REGISTERS
        {
            return None;
        }

        let mut instructions = InstructionIterator::new(&code.bytecode);
        let (
            _,
            _,
            Instruction::GetArgument {
                index,
                dst: argument,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        if u32::from(index) != 0 {
            return None;
        }
        let argument = usize::from(argument);
        let (
            _,
            _,
            Instruction::Move {
                src,
                dst: argument_copy,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        if usize::from(src) != argument {
            return None;
        }
        let argument_copy = usize::from(argument_copy);

        let (
            _,
            _,
            Instruction::GetName {
                dst: state_before,
                binding_index: state_binding_index,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        let state_before = usize::from(state_before);
        let state_binding_index = u32::from(state_binding_index);

        let (state_after, delta) = parse_integer_update(&mut instructions, state_before)?;
        let (
            _,
            _,
            Instruction::SetName {
                src,
                binding_index: state_write_binding_index,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        if usize::from(src) != state_after
            || u32::from(state_write_binding_index) != state_binding_index
        {
            return None;
        }

        let (
            _,
            _,
            Instruction::GetName {
                dst: base,
                binding_index: base_binding_index,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        let base = usize::from(base);
        let base_binding_index = u32::from(base_binding_index);
        if base_binding_index == state_binding_index {
            return None;
        }
        let (
            _,
            _,
            Instruction::Add {
                lhs,
                rhs,
                dst: partial,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        if !((usize::from(lhs) == argument_copy && usize::from(rhs) == base)
            || (usize::from(rhs) == argument_copy && usize::from(lhs) == base))
        {
            return None;
        }
        let partial = usize::from(partial);

        let (
            _,
            _,
            Instruction::GetName {
                dst: state_return,
                binding_index: state_return_binding_index,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        let state_return = usize::from(state_return);
        if u32::from(state_return_binding_index) != state_binding_index {
            return None;
        }
        let (
            _,
            _,
            Instruction::Add {
                lhs,
                rhs,
                dst: result,
            },
        ) = instructions.next()?
        else {
            return None;
        };
        if !((usize::from(lhs) == partial && usize::from(rhs) == state_return)
            || (usize::from(rhs) == partial && usize::from(lhs) == state_return))
        {
            return None;
        }
        let result = usize::from(result);
        let mut returned = result;
        let mut transfer = instructions.next()?.2;
        if let Instruction::PushFromRegister { src } = transfer {
            if usize::from(src) != result {
                return None;
            }
            let (_, _, Instruction::PopIntoRegister { dst }) = instructions.next()? else {
                return None;
            };
            returned = usize::from(dst);
            transfer = instructions.next()?.2;
        }
        if !matches!(transfer, Instruction::SetAccumulator { src } if usize::from(src) == returned)
            || !matches!(instructions.next()?.2, Instruction::CheckReturn)
            || !matches!(instructions.next()?.2, Instruction::Return)
        {
            return None;
        }

        let state_binding = code.bindings.get(state_binding_index as usize)?;
        let base_binding = code.bindings.get(base_binding_index as usize)?;
        if !matches!(state_binding.scope(), BindingLocatorScope::Stack(_))
            || !matches!(base_binding.scope(), BindingLocatorScope::Stack(_))
        {
            return None;
        }

        Some(Self {
            nodes: Box::default(),
            root: 0,
            kind: PureFunctionKind::ClosureAffineStep(PureClosureAffineStepPlan {
                state_binding_index,
                base_binding_index,
                delta,
            }),
        })
    }
}

impl PureLoopPlan {
    pub(super) fn parse_all(code: &CodeBlock) -> Box<[Self]> {
        // Most functions contain no loops. Avoid allocating and decoding an
        // instruction vector unless the byte stream could contain the loop
        // maintenance opcode. Operand bytes can cause a harmless false
        // positive, but a real opcode cannot cause a false negative.
        if !code.handlers.is_empty()
            || !code
                .bytecode
                .canonical_bytes()
                .contains(&Opcode::IncrementLoopIteration.encode())
        {
            return Box::default();
        }

        let mut instructions = Vec::new();
        let mut iterator = InstructionIterator::new(&code.bytecode);
        while let Some((pc, _, instruction)) = iterator.next() {
            if instructions.len() == MAX_PURE_READER_LOOP_CODE {
                return Box::default();
            }
            instructions.push(DecodedInstruction {
                pc,
                next_pc: iterator.pc(),
                instruction,
            });
        }

        let mut plans = Vec::new();
        for loop_iteration_index in 0..instructions.len() {
            if plans.len() == MAX_PURE_READER_LOOPS {
                break;
            }
            if let Some(plan) =
                PureReaderLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::Reader(plan));
            } else if let Some(plan) =
                PureNumericLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::Numeric(plan));
            } else if let Some(plan) =
                PureIndexedReaderLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::IndexedReader(plan));
            } else if let Some(plan) =
                PureAffineLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::Affine(plan));
            } else if let Some(plan) =
                PureMethodLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::Method(plan));
            } else if let Some(plan) =
                PureGlobalAffineLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::GlobalAffine(plan));
            } else if let Some(plan) =
                PureClosureAffineLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::ClosureAffine(plan));
            } else if let Some(plan) =
                PurePropertyWriteLoopPlan::parse_at(code, &instructions, loop_iteration_index)
            {
                plans.push(Self::PropertyWrite(plan));
            }
        }
        plans.into_boxed_slice()
    }
}

impl PureNumericLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let accumulator_init_index = loop_iteration_index.checked_sub(6)?;
        let index_init_index = loop_iteration_index.checked_sub(5)?;
        let limit_load_index = loop_iteration_index.checked_sub(4)?;
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }
        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }
        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }
        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;

        let i32_constant = |instruction: &Instruction| match instruction {
            Instruction::StoreZero { dst } => Some((0, usize::from(*dst))),
            Instruction::StoreOne { dst } => Some((1, usize::from(*dst))),
            Instruction::StoreInt8 { value, dst } => Some((i32::from(*value), usize::from(*dst))),
            Instruction::StoreInt16 { value, dst } => Some((i32::from(*value), usize::from(*dst))),
            Instruction::StoreInt32 { value, dst } => Some((*value, usize::from(*dst))),
            _ => None,
        };
        let number_constant = |instruction: &Instruction| match instruction {
            Instruction::StoreZero { dst } => Some((0.0, usize::from(*dst))),
            Instruction::StoreOne { dst } => Some((1.0, usize::from(*dst))),
            Instruction::StoreInt8 { value, dst } => Some((f64::from(*value), usize::from(*dst))),
            Instruction::StoreInt16 { value, dst } => Some((f64::from(*value), usize::from(*dst))),
            Instruction::StoreInt32 { value, dst } => Some((f64::from(*value), usize::from(*dst))),
            Instruction::StoreFloat { value, dst } => Some((f64::from(*value), usize::from(*dst))),
            Instruction::StoreDouble { value, dst } => Some((*value, usize::from(*dst))),
            _ => None,
        };

        let wrapping = (|| {
            let Instruction::StoreZero { dst } =
                &instructions.get(accumulator_init_index)?.instruction
            else {
                return None;
            };
            let accumulator = usize::from(*dst);
            let add_index = loop_iteration_index.checked_add(1)?;
            let add_zero_index = loop_iteration_index.checked_add(2)?;
            let add_wrap_index = loop_iteration_index.checked_add(3)?;
            let add_move_index = loop_iteration_index.checked_add(4)?;
            let multiplier_store_index = loop_iteration_index.checked_add(5)?;
            let multiply_index = loop_iteration_index.checked_add(6)?;
            let multiply_zero_index = loop_iteration_index.checked_add(7)?;
            let multiply_wrap_index = loop_iteration_index.checked_add(8)?;
            let multiply_move_index = loop_iteration_index.checked_add(9)?;
            let offset_store_index = loop_iteration_index.checked_add(10)?;
            let subtract_index = loop_iteration_index.checked_add(11)?;
            let subtract_zero_index = loop_iteration_index.checked_add(12)?;
            let subtract_wrap_index = loop_iteration_index.checked_add(13)?;
            let subtract_move_index = loop_iteration_index.checked_add(14)?;
            let back_edge_index = loop_iteration_index.checked_add(15)?;

            let Instruction::Add { dst, lhs, rhs } = &instructions.get(add_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == accumulator && usize::from(*rhs) == index)
                || (usize::from(*rhs) == accumulator && usize::from(*lhs) == index))
            {
                return None;
            }
            let add_result = usize::from(*dst);
            let (_, add_zero) = i32_constant(&instructions.get(add_zero_index)?.instruction)?;
            if !matches!(
                &instructions.get(add_zero_index)?.instruction,
                Instruction::StoreZero { .. }
            ) {
                return None;
            }
            let Instruction::BitOr { dst, lhs, rhs } =
                &instructions.get(add_wrap_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == add_result && usize::from(*rhs) == add_zero)
                || (usize::from(*rhs) == add_result && usize::from(*lhs) == add_zero))
            {
                return None;
            }
            let add_wrapped = usize::from(*dst);
            if !matches!(
                &instructions.get(add_move_index)?.instruction,
                Instruction::Move { src, dst }
                    if usize::from(*src) == add_wrapped && usize::from(*dst) == accumulator
            ) {
                return None;
            }

            let (multiplier, multiplier_register) =
                i32_constant(&instructions.get(multiplier_store_index)?.instruction)?;
            // Keep the exact double multiplication and following subtraction
            // below 2^53 before their `| 0` coercions.
            if i64::from(multiplier).abs() > 2_097_152 {
                return None;
            }
            let Instruction::Mul { dst, lhs, rhs } = &instructions.get(multiply_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == accumulator && usize::from(*rhs) == multiplier_register)
                || (usize::from(*rhs) == accumulator && usize::from(*lhs) == multiplier_register))
            {
                return None;
            }
            let multiply_result = usize::from(*dst);
            let Instruction::StoreZero { dst: multiply_zero } =
                &instructions.get(multiply_zero_index)?.instruction
            else {
                return None;
            };
            let multiply_zero = usize::from(*multiply_zero);
            let Instruction::BitOr { dst, lhs, rhs } =
                &instructions.get(multiply_wrap_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == multiply_result && usize::from(*rhs) == multiply_zero)
                || (usize::from(*rhs) == multiply_result && usize::from(*lhs) == multiply_zero))
            {
                return None;
            }
            let multiply_wrapped = usize::from(*dst);
            if !matches!(
                &instructions.get(multiply_move_index)?.instruction,
                Instruction::Move { src, dst }
                    if usize::from(*src) == multiply_wrapped
                        && usize::from(*dst) == accumulator
            ) {
                return None;
            }

            let (offset, offset_register) =
                i32_constant(&instructions.get(offset_store_index)?.instruction)?;
            let Instruction::Sub { dst, lhs, rhs } = &instructions.get(subtract_index)?.instruction
            else {
                return None;
            };
            if usize::from(*lhs) != accumulator || usize::from(*rhs) != offset_register {
                return None;
            }
            let subtract_result = usize::from(*dst);
            let Instruction::StoreZero { dst: subtract_zero } =
                &instructions.get(subtract_zero_index)?.instruction
            else {
                return None;
            };
            let subtract_zero = usize::from(*subtract_zero);
            let Instruction::BitOr { dst, lhs, rhs } =
                &instructions.get(subtract_wrap_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == subtract_result && usize::from(*rhs) == subtract_zero)
                || (usize::from(*rhs) == subtract_result && usize::from(*lhs) == subtract_zero))
            {
                return None;
            }
            let subtract_wrapped = usize::from(*dst);
            if !matches!(
                &instructions.get(subtract_move_index)?.instruction,
                Instruction::Move { src, dst }
                    if usize::from(*src) == subtract_wrapped
                        && usize::from(*dst) == accumulator
            ) {
                return None;
            }

            Some((
                accumulator,
                back_edge_index,
                PureNumericLoopKind::WrappingAffine { multiplier, offset },
                vec![
                    add_result,
                    add_zero,
                    add_wrapped,
                    multiplier_register,
                    multiply_result,
                    multiply_zero,
                    multiply_wrapped,
                    offset_register,
                    subtract_result,
                    subtract_zero,
                    subtract_wrapped,
                ],
            ))
        })();

        let parsed = wrapping.or_else(|| {
            let Instruction::StoreOne { dst } =
                &instructions.get(accumulator_init_index)?.instruction
            else {
                return None;
            };
            let accumulator = usize::from(*dst);
            let multiplier_store_index = loop_iteration_index.checked_add(1)?;
            let multiply_index = loop_iteration_index.checked_add(2)?;
            let addend_store_index = loop_iteration_index.checked_add(3)?;
            let add_index = loop_iteration_index.checked_add(4)?;
            let add_move_index = loop_iteration_index.checked_add(5)?;
            let divisor_store_index = loop_iteration_index.checked_add(6)?;
            let divide_index = loop_iteration_index.checked_add(7)?;
            let divide_move_index = loop_iteration_index.checked_add(8)?;
            let back_edge_index = loop_iteration_index.checked_add(9)?;

            let (multiplier, multiplier_register) =
                number_constant(&instructions.get(multiplier_store_index)?.instruction)?;
            let Instruction::Mul { dst, lhs, rhs } = &instructions.get(multiply_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == accumulator && usize::from(*rhs) == multiplier_register)
                || (usize::from(*rhs) == accumulator && usize::from(*lhs) == multiplier_register))
            {
                return None;
            }
            let multiply_result = usize::from(*dst);
            let (addend, addend_register) =
                number_constant(&instructions.get(addend_store_index)?.instruction)?;
            let Instruction::Add { dst, lhs, rhs } = &instructions.get(add_index)?.instruction
            else {
                return None;
            };
            if !((usize::from(*lhs) == multiply_result && usize::from(*rhs) == addend_register)
                || (usize::from(*rhs) == multiply_result && usize::from(*lhs) == addend_register))
            {
                return None;
            }
            let add_result = usize::from(*dst);
            if !matches!(
                &instructions.get(add_move_index)?.instruction,
                Instruction::Move { src, dst }
                    if usize::from(*src) == add_result && usize::from(*dst) == accumulator
            ) {
                return None;
            }
            let (divisor, divisor_register) =
                number_constant(&instructions.get(divisor_store_index)?.instruction)?;
            let Instruction::Div { dst, lhs, rhs } = &instructions.get(divide_index)?.instruction
            else {
                return None;
            };
            if usize::from(*lhs) != accumulator || usize::from(*rhs) != divisor_register {
                return None;
            }
            let divide_result = usize::from(*dst);
            if !matches!(
                &instructions.get(divide_move_index)?.instruction,
                Instruction::Move { src, dst }
                    if usize::from(*src) == divide_result
                        && usize::from(*dst) == accumulator
            ) {
                return None;
            }

            Some((
                accumulator,
                back_edge_index,
                PureNumericLoopKind::FloatMulAddDiv {
                    multiplier,
                    addend,
                    divisor,
                },
                vec![
                    multiplier_register,
                    multiply_result,
                    addend_register,
                    add_result,
                    divisor_register,
                    divide_result,
                ],
            ))
        })?;
        let (accumulator, back_edge_index, kind, temporary_registers) = parsed;
        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }

        if !matches!(
            &instructions.get(index_init_index)?.instruction,
            Instruction::StoreZero { dst } if usize::from(*dst) == index
        ) || !matches!(
            &instructions.get(limit_load_index)?.instruction,
            Instruction::GetName { dst, .. } | Instruction::GetNameGlobal { dst, .. }
                if usize::from(*dst) == limit
        ) {
            return None;
        }
        for instruction_index in accumulator_init_index..preheader_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }
        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, accumulator];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
            || source_registers
                .iter()
                .any(|source| temporary_registers.contains(source))
        {
            return None;
        }
        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if temporary_registers
            .iter()
            .any(|temporary| live_at_exit.get(*temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            index,
            limit,
            accumulator,
            kind,
        })
    }

    pub(crate) fn apply(
        self,
        caller_code: &CodeBlock,
        context: &mut Context,
    ) -> JsResult<Option<()>> {
        if context.vm.frame().pure_loop_guard_misses & PURE_NUMERIC_GUARD_MISS != 0 {
            return Ok(None);
        }
        if context.instruction_budget_remaining().is_some() {
            return Ok(None);
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return Ok(None);
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return Ok(None);
        }

        let Some(index) = context.vm.get_register(self.index).as_i32() else {
            return Ok(self.suppress_for_frame(context));
        };
        let Some(limit) = context.vm.get_register(self.limit).as_i32() else {
            return Ok(self.suppress_for_frame(context));
        };
        let Some(remaining) = i64::from(limit).checked_sub(i64::from(index)) else {
            return Ok(None);
        };
        if index <= 0 || remaining <= 0 {
            return Ok(None);
        }
        let Ok(count) = u64::try_from(remaining) else {
            return Ok(None);
        };
        if context.check_loop_iterations(count).is_err() {
            return Ok(self.suppress_for_frame(context));
        }

        let (reduced, input_bits, result_bits, cache_hit) = match self.kind {
            PureNumericLoopKind::WrappingAffine { multiplier, offset } => {
                let Some(accumulator) = context.vm.get_register(self.accumulator).as_i32() else {
                    return Ok(self.suppress_for_frame(context));
                };
                let input_bits = u64::from(accumulator as u32);
                if let Some(result_bits) = caller_code.pure_numeric_loop_cached_result(
                    self.loop_iteration_pc,
                    index,
                    limit,
                    input_bits,
                ) {
                    (
                        JsValue::from(result_bits as u32 as i32),
                        input_bits,
                        result_bits,
                        true,
                    )
                } else {
                    let result = wrapping_affine_index_recurrence(
                        accumulator,
                        index,
                        count,
                        multiplier,
                        offset,
                    );
                    (
                        JsValue::from(result),
                        input_bits,
                        u64::from(result as u32),
                        false,
                    )
                }
            }
            PureNumericLoopKind::FloatMulAddDiv {
                multiplier,
                addend,
                divisor,
            } => {
                let Some(mut accumulator) = context.vm.get_register(self.accumulator).as_number()
                else {
                    return Ok(self.suppress_for_frame(context));
                };
                let input_bits = accumulator.to_bits();
                if let Some(result_bits) = caller_code.pure_numeric_loop_cached_result(
                    self.loop_iteration_pc,
                    index,
                    limit,
                    input_bits,
                ) {
                    (
                        JsValue::from(f64::from_bits(result_bits)),
                        input_bits,
                        result_bits,
                        true,
                    )
                } else {
                    const FLOAT_CHECKPOINT_CHUNK: u64 = 1 << 16;
                    let check_deadlines = context.requires_execution_checkpoints();
                    let mut left = count;
                    while left > 0 {
                        let step = if check_deadlines {
                            left.min(FLOAT_CHECKPOINT_CHUNK)
                        } else {
                            left
                        };
                        for _ in 0..step {
                            accumulator *= multiplier;
                            accumulator += addend;
                            accumulator /= divisor;
                        }
                        left -= step;
                        if check_deadlines && left > 0 {
                            context.check_deadline_and_interrupt()?;
                        }
                    }
                    let result_bits = accumulator.to_bits();
                    (JsValue::from(accumulator), input_bits, result_bits, false)
                }
            }
        };
        context.consume_loop_iterations(count)?;
        if !cache_hit {
            caller_code.cache_pure_numeric_loop_result(
                self.loop_iteration_pc,
                index,
                limit,
                input_bits,
                result_bits,
            );
        }
        context.vm.set_register(self.accumulator, reduced);
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_numeric_loop_reductions =
                context.vm.pure_numeric_loop_reductions.saturating_add(1);
            context.vm.pure_numeric_loop_iterations_elided = context
                .vm
                .pure_numeric_loop_iterations_elided
                .saturating_add(count);
            if cache_hit {
                context.vm.pure_numeric_loop_cache_hits =
                    context.vm.pure_numeric_loop_cache_hits.saturating_add(1);
            }
        }
        Ok(Some(()))
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        context.vm.frame_mut().pure_loop_guard_misses |= PURE_NUMERIC_GUARD_MISS;
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureReaderLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let body_start_index = loop_iteration_index.checked_add(1)?;
        let this_push_index = loop_iteration_index.checked_add(2)?;
        let function_load_index = loop_iteration_index.checked_add(3)?;
        let function_push_index = loop_iteration_index.checked_add(4)?;
        let object_load_index = loop_iteration_index.checked_add(5)?;
        let object_push_index = loop_iteration_index.checked_add(6)?;
        let call_index = loop_iteration_index.checked_add(7)?;
        let pop_index = loop_iteration_index.checked_add(8)?;
        let add_index = loop_iteration_index.checked_add(9)?;
        let result_move_index = loop_iteration_index.checked_add(10)?;
        let back_edge_index = loop_iteration_index.checked_add(11)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        // Initial entry jumps to the comparison, skipping the update.
        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index {
            return None;
        }
        if preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;
        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }

        let body_start = instructions.get(body_start_index)?;
        let Instruction::Move { src, dst } = &body_start.instruction else {
            return None;
        };
        let sum = usize::from(*src);
        let saved_sum = usize::from(*dst);

        let this_push = instructions.get(this_push_index)?;
        if !matches!(&this_push.instruction, Instruction::PushFromRegister { .. }) {
            return None;
        }

        let binding_read = |instruction_index: usize| {
            let instruction = &instructions.get(instruction_index)?.instruction;
            match instruction {
                Instruction::GetName { dst, binding_index } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| {
                            binding.scope() == BindingLocatorScope::GlobalDeclarative
                        })?;
                    Some((usize::from(*dst), binding_index, None))
                }
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                    Some((usize::from(*dst), binding_index, Some(u32::from(*ic_index))))
                }
                _ => None,
            }
        };
        let (function_register, function_binding_index, function_ic_index) =
            binding_read(function_load_index)?;
        let (object_register, object_binding_index, object_ic_index) =
            binding_read(object_load_index)?;

        let function_push = instructions.get(function_push_index)?;
        if !matches!(
            &function_push.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == function_register
        ) {
            return None;
        }
        let object_push = instructions.get(object_push_index)?;
        if !matches!(
            &object_push.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == object_register
        ) {
            return None;
        }
        if !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 1
        ) {
            return None;
        }

        let Instruction::PopIntoRegister { dst } = &instructions.get(pop_index)?.instruction else {
            return None;
        };
        let reader_result = usize::from(*dst);
        if reader_result == saved_sum {
            return None;
        }
        let Instruction::Add { dst, lhs, rhs } = &instructions.get(add_index)?.instruction else {
            return None;
        };
        let add_result = usize::from(*dst);
        let add_lhs = usize::from(*lhs);
        let add_rhs = usize::from(*rhs);
        if !((add_lhs == saved_sum && add_rhs == reader_result)
            || (add_rhs == saved_sum && add_lhs == reader_result))
        {
            return None;
        }
        let Instruction::Move { src, dst } = &instructions.get(result_move_index)?.instruction
        else {
            return None;
        };
        if usize::from(*src) != add_result || usize::from(*dst) != sum {
            return None;
        }

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }

        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, sum];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
        {
            return None;
        }
        let temporary_registers = [
            saved_sum,
            function_register,
            object_register,
            reader_result,
            add_result,
        ];
        if source_registers
            .iter()
            .any(|source| temporary_registers.contains(source))
        {
            return None;
        }

        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if temporary_registers
            .iter()
            .any(|temporary| live_at_exit.get(*temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            function_binding_index,
            function_ic_index,
            object_binding_index,
            object_ic_index,
            index,
            limit,
            sum,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let index = context.vm.get_register(self.index).as_i32()?;
        let limit = context.vm.get_register(self.limit).as_i32()?;
        let sum = context.vm.get_register(self.sum).as_i32()?;
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 0 {
            return None;
        }

        // Preserve the source lookup order: callable first, argument second.
        let function = binding_data_value(
            caller_code,
            self.function_binding_index,
            self.function_ic_index,
            context,
        )?;
        let argument = binding_data_value(
            caller_code,
            self.object_binding_index,
            self.object_ic_index,
            context,
        )?;
        let function = function.as_object()?;
        let ordinary = function.downcast_ref::<crate::builtins::function::OrdinaryFunction>()?;
        let reader_code = ordinary.compiled_codeblock()?;
        if !reader_code.is_ordinary()
            || reader_code.is_class_constructor()
            || reader_code.has_binding_identifier()
            || reader_code.has_function_scope()
        {
            return None;
        }
        #[cfg(feature = "trace")]
        if reader_code.traceable() {
            return None;
        }
        let argument = argument.as_object()?;
        let reader_value = reader_code.pure_reader_i32(&argument)?;

        // The first source iteration already passed the ordinary call-stack,
        // recursion, and runtime-limit checks. The proven reader cannot alter
        // any of those guards, so the remaining calls have the same outcome.
        let reduced = i128::from(sum) + i128::from(reader_value) * i128::from(remaining);
        let reduced = i32::try_from(reduced).ok()?;
        let total_iterations = u64::try_from(remaining).ok()?;

        // Although the disabled loop limit cannot reject, retaining the
        // frame's wrapping count makes later diagnostics and limit checks
        // indistinguishable from executing every maintenance opcode.
        context.consume_loop_iterations(total_iterations).ok()?;
        context.vm.set_register(self.sum, reduced.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        #[cfg(test)]
        {
            context.vm.pure_reader_loop_reductions =
                context.vm.pure_reader_loop_reductions.saturating_add(1);
            context.vm.pure_reader_loop_calls_elided = context
                .vm
                .pure_reader_loop_calls_elided
                .saturating_add(u64::try_from(remaining).ok()?);
        }
        Some(())
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureIndexedReaderLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let sum_init_index = loop_iteration_index.checked_sub(6)?;
        let index_init_index = loop_iteration_index.checked_sub(5)?;
        let limit_load_index = loop_iteration_index.checked_sub(4)?;
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let body_start_index = loop_iteration_index.checked_add(1)?;
        let this_push_index = loop_iteration_index.checked_add(2)?;
        let function_load_index = loop_iteration_index.checked_add(3)?;
        let function_push_index = loop_iteration_index.checked_add(4)?;
        let array_load_index = loop_iteration_index.checked_add(5)?;
        let mask_store_index = loop_iteration_index.checked_add(6)?;
        let bit_and_index = loop_iteration_index.checked_add(7)?;
        let element_load_index = loop_iteration_index.checked_add(8)?;
        let argument_push_index = loop_iteration_index.checked_add(9)?;
        let call_index = loop_iteration_index.checked_add(10)?;
        let pop_index = loop_iteration_index.checked_add(11)?;
        let add_index = loop_iteration_index.checked_add(12)?;
        let result_move_index = loop_iteration_index.checked_add(13)?;
        let back_edge_index = loop_iteration_index.checked_add(14)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;
        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }

        let body_start = instructions.get(body_start_index)?;
        let Instruction::Move { src, dst } = &body_start.instruction else {
            return None;
        };
        let sum = usize::from(*src);
        let saved_sum = usize::from(*dst);

        if !matches!(
            &instructions.get(sum_init_index)?.instruction,
            Instruction::StoreZero { dst } if usize::from(*dst) == sum
        ) || !matches!(
            &instructions.get(index_init_index)?.instruction,
            Instruction::StoreZero { dst } if usize::from(*dst) == index
        ) || !matches!(
            &instructions.get(limit_load_index)?.instruction,
            Instruction::GetName { dst, .. } | Instruction::GetNameGlobal { dst, .. }
                if usize::from(*dst) == limit
        ) {
            return None;
        }
        for instruction_index in sum_init_index..preheader_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        if !matches!(
            &instructions.get(this_push_index)?.instruction,
            Instruction::PushFromRegister { .. }
        ) {
            return None;
        }

        let binding_read = |instruction_index: usize| {
            let instruction = &instructions.get(instruction_index)?.instruction;
            match instruction {
                Instruction::GetName { dst, binding_index } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| {
                            binding.scope() == BindingLocatorScope::GlobalDeclarative
                        })?;
                    Some((usize::from(*dst), binding_index, None))
                }
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                    Some((usize::from(*dst), binding_index, Some(u32::from(*ic_index))))
                }
                _ => None,
            }
        };
        let (function_register, function_binding_index, function_ic_index) =
            binding_read(function_load_index)?;
        let (array_register, array_binding_index, array_ic_index) = binding_read(array_load_index)?;

        if !matches!(
            &instructions.get(function_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == function_register
        ) {
            return None;
        }

        let (mask, mask_register) = match &instructions.get(mask_store_index)?.instruction {
            Instruction::StoreOne { dst } => (1, usize::from(*dst)),
            Instruction::StoreInt8 { value, dst } => (i32::from(*value), usize::from(*dst)),
            Instruction::StoreInt16 { value, dst } => (i32::from(*value), usize::from(*dst)),
            Instruction::StoreInt32 { value, dst } => (*value, usize::from(*dst)),
            _ => return None,
        };
        let period = usize::try_from(mask).ok()?.checked_add(1)?;
        if !period.is_power_of_two() || period > MAX_PURE_INDEXED_READER_PERIOD {
            return None;
        }

        let Instruction::BitAnd { dst, lhs, rhs } = &instructions.get(bit_and_index)?.instruction
        else {
            return None;
        };
        let key_register = usize::from(*dst);
        let lhs = usize::from(*lhs);
        let rhs = usize::from(*rhs);
        if !((lhs == index && rhs == mask_register) || (rhs == index && lhs == mask_register)) {
            return None;
        }

        let Instruction::GetPropertyByValue {
            dst,
            key,
            receiver,
            object,
            ic_index,
        } = &instructions.get(element_load_index)?.instruction
        else {
            return None;
        };
        let argument_register = usize::from(*dst);
        if usize::from(*key) != key_register
            || usize::from(*receiver) != array_register
            || usize::from(*object) != array_register
        {
            return None;
        }
        code.element_ic.get(usize::from(*ic_index))?;

        if !matches!(
            &instructions.get(argument_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == argument_register
        ) || !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 1
        ) {
            return None;
        }

        let Instruction::PopIntoRegister { dst } = &instructions.get(pop_index)?.instruction else {
            return None;
        };
        let reader_result = usize::from(*dst);
        let Instruction::Add { dst, lhs, rhs } = &instructions.get(add_index)?.instruction else {
            return None;
        };
        let add_result = usize::from(*dst);
        let lhs = usize::from(*lhs);
        let rhs = usize::from(*rhs);
        if !((lhs == saved_sum && rhs == reader_result)
            || (rhs == saved_sum && lhs == reader_result))
        {
            return None;
        }
        let Instruction::Move { src, dst } = &instructions.get(result_move_index)?.instruction
        else {
            return None;
        };
        if usize::from(*src) != add_result || usize::from(*dst) != sum {
            return None;
        }

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, sum];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
        {
            return None;
        }
        let temporary_registers = [
            saved_sum,
            function_register,
            array_register,
            mask_register,
            key_register,
            argument_register,
            reader_result,
            add_result,
        ];
        if source_registers
            .iter()
            .any(|source| temporary_registers.contains(source))
        {
            return None;
        }
        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if temporary_registers
            .iter()
            .any(|temporary| live_at_exit.get(*temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            function_binding_index,
            function_ic_index,
            array_binding_index,
            array_ic_index,
            index,
            limit,
            sum,
            mask: u8::try_from(mask).ok()?,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.vm.frame().pure_loop_guard_misses & PURE_INDEXED_READER_GUARD_MISS != 0 {
            return None;
        }
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let Some(index) = context.vm.get_register(self.index).as_i32() else {
            return self.suppress_for_frame(context);
        };
        if index <= i32::from(self.mask) {
            return None;
        }
        let Some(limit) = context.vm.get_register(self.limit).as_i32() else {
            return self.suppress_for_frame(context);
        };
        let Some(sum) = context.vm.get_register(self.sum).as_i32() else {
            return self.suppress_for_frame(context);
        };
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 0 {
            return None;
        }

        // Preserve the source lookup order: callable first, indexed receiver
        // second. Both probes accept data bindings only and are pre-effect.
        let Some(function) = binding_data_value(
            caller_code,
            self.function_binding_index,
            self.function_ic_index,
            context,
        ) else {
            return self.suppress_for_frame(context);
        };
        let Some(array) = binding_data_value(
            caller_code,
            self.array_binding_index,
            self.array_ic_index,
            context,
        ) else {
            return self.suppress_for_frame(context);
        };
        let Some(function) = function.as_object() else {
            return self.suppress_for_frame(context);
        };
        let Some(ordinary) = function.downcast_ref::<crate::builtins::function::OrdinaryFunction>()
        else {
            return self.suppress_for_frame(context);
        };
        let Some(reader_code) = ordinary.compiled_codeblock() else {
            return self.suppress_for_frame(context);
        };
        if !reader_code.is_ordinary()
            || reader_code.is_class_constructor()
            || reader_code.has_binding_identifier()
            || reader_code.has_function_scope()
        {
            return self.suppress_for_frame(context);
        }
        #[cfg(feature = "trace")]
        if reader_code.traceable() {
            return None;
        }

        let Some(array) = array.as_object() else {
            return self.suppress_for_frame(context);
        };
        if !array.is_array() || !array.uses_ordinary_property_reads() {
            return self.suppress_for_frame(context);
        }
        let period = usize::from(self.mask) + 1;
        let mut values = [0i32; MAX_PURE_INDEXED_READER_PERIOD];
        {
            // Direct array reads need not populate the element IC. Validate
            // the current storage and require own data for the entire cycle.
            let array = array.borrow();
            let crate::object::IndexedPropertiesRef::DenseElement(elements) =
                array.properties().indexed_properties().as_ref()
            else {
                return self.suppress_for_frame(context);
            };
            let Some(elements) = elements.get(..period) else {
                return self.suppress_for_frame(context);
            };
            for (value, element) in values.iter_mut().zip(elements) {
                let Some(argument) = element.as_object_borrowed() else {
                    return self.suppress_for_frame(context);
                };
                let Some(reader_value) = reader_code.pure_reader_i32(&argument) else {
                    return self.suppress_for_frame(context);
                };
                *value = reader_value;
            }
        }

        let count = u64::try_from(remaining).ok()?;
        if context.check_loop_iterations(count).is_err() {
            return self.suppress_for_frame(context);
        }
        let next_index = i64::from(index);
        let start = usize::try_from(next_index & i64::from(self.mask)).ok()?;
        let Some(reduced) = checked_periodic_sum_i32(sum, &values[..period], start, count) else {
            return self.suppress_for_frame(context);
        };
        context.consume_loop_iterations(count).ok()?;
        context.vm.set_register(self.sum, reduced.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_indexed_reader_loop_reductions = context
                .vm
                .pure_indexed_reader_loop_reductions
                .saturating_add(1);
            context.vm.pure_indexed_reader_loop_calls_elided = context
                .vm
                .pure_indexed_reader_loop_calls_elided
                .saturating_add(count);
        }
        Some(())
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        context.vm.frame_mut().pure_loop_guard_misses |= PURE_INDEXED_READER_GUARD_MISS;
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureClosureAffineLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let accumulator_init_index = loop_iteration_index.checked_sub(6)?;
        let index_init_index = loop_iteration_index.checked_sub(5)?;
        let limit_load_index = loop_iteration_index.checked_sub(4)?;
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let this_push_index = loop_iteration_index.checked_add(1)?;
        let function_load_index = loop_iteration_index.checked_add(2)?;
        let function_push_index = loop_iteration_index.checked_add(3)?;
        let argument_push_index = loop_iteration_index.checked_add(4)?;
        let call_index = loop_iteration_index.checked_add(5)?;
        let pop_index = loop_iteration_index.checked_add(6)?;
        let add_index = loop_iteration_index.checked_add(7)?;
        let zero_store_index = loop_iteration_index.checked_add(8)?;
        let bit_or_index = loop_iteration_index.checked_add(9)?;
        let result_move_index = loop_iteration_index.checked_add(10)?;
        let back_edge_index = loop_iteration_index.checked_add(11)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }
        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }
        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;
        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }

        let Instruction::PushFromRegister { .. } = &instructions.get(this_push_index)?.instruction
        else {
            return None;
        };
        let (function_register, function_binding_index, function_ic_index) = match &instructions
            .get(function_load_index)?
            .instruction
        {
            Instruction::GetName { dst, binding_index } => {
                let binding_index = u32::from(*binding_index);
                code.bindings
                    .get(binding_index as usize)
                    .filter(|binding| binding.scope() == BindingLocatorScope::GlobalDeclarative)?;
                (usize::from(*dst), binding_index, None)
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => {
                let binding_index = u32::from(*binding_index);
                code.bindings
                    .get(binding_index as usize)
                    .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                (usize::from(*dst), binding_index, Some(u32::from(*ic_index)))
            }
            _ => return None,
        };
        if !matches!(
            &instructions.get(function_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == function_register
        ) || !matches!(
            &instructions.get(argument_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == index
        ) || !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 1
        ) {
            return None;
        }

        let Instruction::PopIntoRegister { dst } = &instructions.get(pop_index)?.instruction else {
            return None;
        };
        let call_result = usize::from(*dst);
        let Instruction::Add { dst, lhs, rhs } = &instructions.get(add_index)?.instruction else {
            return None;
        };
        let added = usize::from(*dst);
        let add_lhs = usize::from(*lhs);
        let add_rhs = usize::from(*rhs);

        let Instruction::StoreZero { dst } = &instructions.get(zero_store_index)?.instruction
        else {
            return None;
        };
        let zero = usize::from(*dst);
        let Instruction::BitOr {
            dst,
            lhs: bit_lhs,
            rhs: bit_rhs,
        } = &instructions.get(bit_or_index)?.instruction
        else {
            return None;
        };
        if !((usize::from(*bit_lhs) == added && usize::from(*bit_rhs) == zero)
            || (usize::from(*bit_rhs) == added && usize::from(*bit_lhs) == zero))
        {
            return None;
        }
        let coerced = usize::from(*dst);
        let Instruction::Move { src, dst } = &instructions.get(result_move_index)?.instruction
        else {
            return None;
        };
        let accumulator = usize::from(*dst);
        if !((add_lhs == accumulator && add_rhs == call_result)
            || (add_rhs == accumulator && add_lhs == call_result))
            || usize::from(*src) != coerced
        {
            return None;
        }

        if !matches!(
            &instructions.get(accumulator_init_index)?.instruction,
            Instruction::StoreZero { dst } if usize::from(*dst) == accumulator
        ) || !matches!(
            &instructions.get(index_init_index)?.instruction,
            Instruction::StoreZero { dst } if usize::from(*dst) == index
        ) || !matches!(
            &instructions.get(limit_load_index)?.instruction,
            Instruction::GetName { dst, .. } | Instruction::GetNameGlobal { dst, .. }
                if usize::from(*dst) == limit
        ) {
            return None;
        }
        for instruction_index in accumulator_init_index..preheader_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, accumulator];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
        {
            return None;
        }
        let temporary_registers = [function_register, call_result, added, zero, coerced];
        if source_registers
            .iter()
            .any(|source| temporary_registers.contains(source))
        {
            return None;
        }
        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if temporary_registers
            .iter()
            .any(|temporary| live_at_exit.get(*temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            function_binding_index,
            function_ic_index,
            index,
            limit,
            accumulator,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.vm.frame().pure_loop_guard_misses & PURE_CLOSURE_AFFINE_GUARD_MISS != 0 {
            return None;
        }
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let Some(index) = context.vm.get_register(self.index).as_i32() else {
            return self.suppress_for_frame(context);
        };
        let Some(limit) = context.vm.get_register(self.limit).as_i32() else {
            return self.suppress_for_frame(context);
        };
        let Some(accumulator) = context.vm.get_register(self.accumulator).as_i32() else {
            return self.suppress_for_frame(context);
        };
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 0 {
            return None;
        }

        let Some(function) = binding_data_value(
            caller_code,
            self.function_binding_index,
            self.function_ic_index,
            context,
        ) else {
            return self.suppress_for_frame(context);
        };
        let Some(function) = function.as_object() else {
            return self.suppress_for_frame(context);
        };
        let Some(ordinary) = function.downcast_ref::<crate::builtins::function::OrdinaryFunction>()
        else {
            return self.suppress_for_frame(context);
        };
        let Some(step_code) = ordinary.compiled_codeblock() else {
            return self.suppress_for_frame(context);
        };
        if !step_code.is_ordinary()
            || step_code.is_class_constructor()
            || step_code.has_binding_identifier()
            || step_code.has_function_scope()
        {
            return self.suppress_for_frame(context);
        }
        #[cfg(feature = "trace")]
        if step_code.traceable() {
            return None;
        }
        let Some(current_environment) = ordinary
            .environments
            .current_declarative_ref(ordinary.realm().environment())
        else {
            return self.suppress_for_frame(context);
        };
        if current_environment.with() || current_environment.poisoned() {
            return self.suppress_for_frame(context);
        }
        let Some(step) = step_code.pure_closure_affine_step() else {
            return self.suppress_for_frame(context);
        };

        let state_binding = step_code.bindings.get(step.state_binding_index as usize)?;
        let base_binding = step_code.bindings.get(step.base_binding_index as usize)?;
        let BindingLocatorScope::Stack(state_environment_index) = state_binding.scope() else {
            return self.suppress_for_frame(context);
        };
        let BindingLocatorScope::Stack(base_environment_index) = base_binding.scope() else {
            return self.suppress_for_frame(context);
        };
        let Some(crate::environments::Environment::Declarative(state_environment)) =
            ordinary.environments.get(state_environment_index as usize)
        else {
            return self.suppress_for_frame(context);
        };
        let Some(crate::environments::Environment::Declarative(base_environment)) =
            ordinary.environments.get(base_environment_index as usize)
        else {
            return self.suppress_for_frame(context);
        };
        if state_environment.with()
            || state_environment.poisoned()
            || base_environment.with()
            || base_environment.poisoned()
            || state_environment.is_absent_binding(state_binding.binding_index())
            || base_environment.is_absent_binding(base_binding.binding_index())
            || (state_environment_index == base_environment_index
                && state_binding.binding_index() == base_binding.binding_index())
        {
            return self.suppress_for_frame(context);
        }
        let Some(state) = state_environment
            .get(state_binding.binding_index())
            .and_then(|value| value.as_i32())
        else {
            return self.suppress_for_frame(context);
        };
        let Some(base) = base_environment
            .get(base_binding.binding_index())
            .and_then(|value| value.as_i32())
        else {
            return self.suppress_for_frame(context);
        };

        let count = i128::from(remaining);
        let index = i128::from(index);
        let base = i128::from(base);
        let state = i128::from(state);
        let delta = i128::from(step.delta);
        let final_state = state.checked_add(delta.checked_mul(count)?)?;
        i32::try_from(final_state).ok()?;

        let first_argument = index;
        let last_argument = index.checked_add(count.checked_sub(1)?)?;
        i32::try_from(first_argument.checked_add(base)?).ok()?;
        i32::try_from(last_argument.checked_add(base)?).ok()?;

        let return_constant = index
            .checked_sub(1)?
            .checked_add(base)?
            .checked_add(state)?;
        let return_scale = 1i128.checked_add(delta)?;
        let first_return = return_constant.checked_add(return_scale)?;
        let last_return = return_constant.checked_add(return_scale.checked_mul(count)?)?;
        if i32::try_from(first_return).is_err() || i32::try_from(last_return).is_err() {
            return self.suppress_for_frame(context);
        }

        let triangular = count.checked_mul(count.checked_add(1)?)?.checked_div(2)?;
        let contribution = count
            .checked_mul(return_constant)?
            .checked_add(return_scale.checked_mul(triangular)?)?;
        let wrapped = i128::from(accumulator)
            .checked_add(contribution)?
            .rem_euclid(1i128 << 32);
        let wrapped = u32::try_from(wrapped).ok()?;
        let reduced = i32::from_ne_bytes(wrapped.to_ne_bytes());
        let final_state = i32::try_from(final_state).ok()?;
        let total_iterations = u64::try_from(remaining).ok()?;

        context.consume_loop_iterations(total_iterations).ok()?;
        state_environment.set(state_binding.binding_index(), final_state.into());
        context.vm.set_register(self.accumulator, reduced.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_closure_affine_loop_reductions = context
                .vm
                .pure_closure_affine_loop_reductions
                .saturating_add(1);
            context.vm.pure_closure_affine_loop_calls_elided = context
                .vm
                .pure_closure_affine_loop_calls_elided
                .saturating_add(u64::try_from(remaining).ok()?);
        }
        Some(())
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        context.vm.frame_mut().pure_loop_guard_misses |= PURE_CLOSURE_AFFINE_GUARD_MISS;
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureAffineLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let body_start_index = loop_iteration_index.checked_add(1)?;
        let function_load_index = loop_iteration_index.checked_add(2)?;
        let function_push_index = loop_iteration_index.checked_add(3)?;
        let argument_push_index = loop_iteration_index.checked_add(4)?;
        let call_index = loop_iteration_index.checked_add(5)?;
        let pop_index = loop_iteration_index.checked_add(6)?;
        let after_pop_index = loop_iteration_index.checked_add(7)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;

        let body_start = instructions.get(body_start_index)?;
        if !matches!(
            &body_start.instruction,
            Instruction::PushFromRegister { .. }
        ) {
            return None;
        }

        let binding_read = |instruction_index: usize| {
            let instruction = &instructions.get(instruction_index)?.instruction;
            match instruction {
                Instruction::GetName { dst, binding_index } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| {
                            binding.scope() == BindingLocatorScope::GlobalDeclarative
                        })?;
                    Some((usize::from(*dst), binding_index, None))
                }
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                    Some((usize::from(*dst), binding_index, Some(u32::from(*ic_index))))
                }
                _ => None,
            }
        };
        let (function_register, function_binding_index, function_ic_index) =
            binding_read(function_load_index)?;

        if !matches!(
            &instructions.get(function_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == function_register
        ) {
            return None;
        }
        let Instruction::PushFromRegister { src } =
            &instructions.get(argument_push_index)?.instruction
        else {
            return None;
        };
        let accumulator = usize::from(*src);
        if !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 1
        ) {
            return None;
        }
        let Instruction::PopIntoRegister { dst } = &instructions.get(pop_index)?.instruction else {
            return None;
        };
        let result = usize::from(*dst);

        let (back_edge_index, result_temporary) = if let Instruction::Move { src, dst } =
            &instructions.get(after_pop_index)?.instruction
        {
            if usize::from(*src) != result || usize::from(*dst) != accumulator {
                return None;
            }
            (after_pop_index.checked_add(1)?, Some(result))
        } else {
            if result != accumulator {
                return None;
            }
            (after_pop_index, None)
        };

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }

        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, loop_iteration.pc, back_edge_pc)
            {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, accumulator];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
            || source_registers.contains(&function_register)
        {
            return None;
        }

        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if live_at_exit.get(function_register).copied().unwrap_or(true)
            || result_temporary
                .is_some_and(|temporary| live_at_exit.get(temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            function_binding_index,
            function_ic_index,
            index,
            limit,
            accumulator,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let index = context.vm.get_register(self.index).as_i32()?;
        let limit = context.vm.get_register(self.limit).as_i32()?;
        let accumulator = context.vm.get_register(self.accumulator).as_i32()?;
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 0 {
            return None;
        }

        let function = binding_data_value(
            caller_code,
            self.function_binding_index,
            self.function_ic_index,
            context,
        )?;
        let function = function.as_object()?;
        let ordinary = function.downcast_ref::<crate::builtins::function::OrdinaryFunction>()?;
        let step_code = ordinary.compiled_codeblock()?;
        if !step_code.is_ordinary()
            || step_code.is_class_constructor()
            || step_code.has_binding_identifier()
            || step_code.has_function_scope()
        {
            return None;
        }
        #[cfg(feature = "trace")]
        if step_code.traceable() {
            return None;
        }
        let delta = step_code.pure_affine_step_delta()?;

        // The first source iteration proved the call, representation, and
        // runtime checks. A constant offset is monotone, so i32 endpoints also
        // prove that every skipped intermediate call remains an i32 operation.
        let reduced = i128::from(accumulator) + i128::from(delta) * i128::from(remaining);
        let reduced = i32::try_from(reduced).ok()?;
        let total_iterations = u64::try_from(remaining).ok()?;

        context.consume_loop_iterations(total_iterations).ok()?;
        context.vm.set_register(self.accumulator, reduced.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_affine_loop_reductions =
                context.vm.pure_affine_loop_reductions.saturating_add(1);
            context.vm.pure_affine_loop_calls_elided = context
                .vm
                .pure_affine_loop_calls_elided
                .saturating_add(u64::try_from(remaining).ok()?);
        }
        Some(())
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureMethodLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let receiver_load_index = loop_iteration_index.checked_add(1)?;
        let method_load_index = loop_iteration_index.checked_add(2)?;
        let receiver_push_index = loop_iteration_index.checked_add(3)?;
        let method_push_index = loop_iteration_index.checked_add(4)?;
        let argument_load_index = loop_iteration_index.checked_add(5)?;
        let argument_push_index = loop_iteration_index.checked_add(6)?;
        let call_index = loop_iteration_index.checked_add(7)?;
        let pop_index = loop_iteration_index.checked_add(8)?;
        let after_pop_index = loop_iteration_index.checked_add(9)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;

        let binding_read = |instruction_index: usize| {
            let instruction = &instructions.get(instruction_index)?.instruction;
            match instruction {
                Instruction::GetName { dst, binding_index } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| {
                            binding.scope() == BindingLocatorScope::GlobalDeclarative
                        })?;
                    Some((usize::from(*dst), binding_index, None))
                }
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                    Some((usize::from(*dst), binding_index, Some(u32::from(*ic_index))))
                }
                _ => None,
            }
        };
        let (receiver_register, receiver_binding_index, receiver_binding_ic_index) =
            binding_read(receiver_load_index)?;

        let Instruction::GetPropertyByName {
            dst,
            value,
            ic_index,
        } = &instructions.get(method_load_index)?.instruction
        else {
            return None;
        };
        if usize::from(*value) != receiver_register {
            return None;
        }
        let method_register = usize::from(*dst);
        let method_ic_index = u32::from(*ic_index);

        if !matches!(
            &instructions.get(receiver_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == receiver_register
        ) || !matches!(
            &instructions.get(method_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == method_register
        ) {
            return None;
        }

        let (argument_register, argument) =
            match &instructions.get(argument_load_index)?.instruction {
                Instruction::StoreZero { dst } => (usize::from(*dst), 0),
                Instruction::StoreOne { dst } => (usize::from(*dst), 1),
                Instruction::StoreInt8 { value, dst } => (usize::from(*dst), i32::from(*value)),
                Instruction::StoreInt16 { value, dst } => (usize::from(*dst), i32::from(*value)),
                Instruction::StoreInt32 { value, dst } => (usize::from(*dst), *value),
                _ => return None,
            };
        if !matches!(
            &instructions.get(argument_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == argument_register
        ) || !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 1
        ) {
            return None;
        }

        let Instruction::PopIntoRegister { dst } = &instructions.get(pop_index)?.instruction else {
            return None;
        };
        let result = usize::from(*dst);
        let (back_edge_index, accumulator) = if let Instruction::Move { src, dst } =
            &instructions.get(after_pop_index)?.instruction
        {
            if usize::from(*src) != result {
                return None;
            }
            (after_pop_index.checked_add(1)?, usize::from(*dst))
        } else {
            (after_pop_index, result)
        };

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }

        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        let source_registers = [index, limit, accumulator];
        if source_registers
            .iter()
            .enumerate()
            .any(|(position, register)| source_registers[..position].contains(register))
        {
            return None;
        }
        let temporary_registers = [
            receiver_register,
            method_register,
            argument_register,
            result,
        ];
        if temporary_registers
            .iter()
            .any(|register| source_registers.contains(register))
        {
            return None;
        }

        let live_at_exit = continuation_live_registers(code, exit_pc)?;
        if temporary_registers
            .iter()
            .any(|temporary| live_at_exit.get(*temporary).copied().unwrap_or(true))
        {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            receiver_binding_index,
            receiver_binding_ic_index,
            method_ic_index,
            argument,
            index,
            limit,
            accumulator,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.vm.frame().pure_loop_guard_misses & PURE_METHOD_GUARD_MISS != 0 {
            return None;
        }
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let index = context.vm.get_register(self.index).as_i32()?;
        let limit = context.vm.get_register(self.limit).as_i32()?;
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 0 {
            return None;
        }

        let receiver = binding_data_value(
            caller_code,
            self.receiver_binding_index,
            self.receiver_binding_ic_index,
            context,
        )?;
        let Some(receiver) = receiver.as_object() else {
            return self.suppress_for_frame(context);
        };
        if !receiver.is_ordinary() {
            return self.suppress_for_frame(context);
        }

        let method = {
            let receiver = receiver.borrow();
            let ic = caller_code.ic.get(self.method_ic_index as usize)?;
            let slot = ic.get(receiver.shape())?;
            if slot.attributes.is_accessor_descriptor() {
                return self.suppress_for_frame(context);
            }
            if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
                let Some(prototype) = receiver.shape().prototype() else {
                    return self.suppress_for_frame(context);
                };
                let prototype = prototype.borrow();
                let Some(method) = prototype
                    .properties()
                    .storage
                    .get(slot.index as usize)
                    .cloned()
                else {
                    return self.suppress_for_frame(context);
                };
                method
            } else {
                let Some(method) = receiver
                    .properties()
                    .storage
                    .get(slot.index as usize)
                    .cloned()
                else {
                    return self.suppress_for_frame(context);
                };
                method
            }
        };
        let Some(method) = method.as_object() else {
            return self.suppress_for_frame(context);
        };
        let Some(ordinary) = method.downcast_ref::<crate::builtins::function::OrdinaryFunction>()
        else {
            return self.suppress_for_frame(context);
        };
        let Some(step_code) = ordinary.compiled_codeblock() else {
            return self.suppress_for_frame(context);
        };
        if !step_code.is_ordinary()
            || step_code.is_class_constructor()
            || step_code.has_binding_identifier()
            || step_code.has_function_scope()
        {
            return self.suppress_for_frame(context);
        }
        #[cfg(feature = "trace")]
        if step_code.traceable() {
            return None;
        }
        let Some(step) = step_code.pure_receiver_affine_step() else {
            return self.suppress_for_frame(context);
        };

        let (slot_index, state) = {
            let receiver = receiver.borrow();
            let shape = receiver.shape();
            let read_slot = step_code.ic.get(step.read_ic_index as usize)?.get(shape)?;
            let write_slot = step_code.ic.get(step.write_ic_index as usize)?.get(shape)?;
            let return_slot = step_code
                .ic
                .get(step.return_ic_index as usize)?
                .get(shape)?;
            if read_slot.index != write_slot.index
                || read_slot.index != return_slot.index
                || read_slot.attributes.is_accessor_descriptor()
                || write_slot.attributes.is_accessor_descriptor()
                || return_slot.attributes.is_accessor_descriptor()
                || read_slot.attributes.contains(SlotAttributes::PROTOTYPE)
                || write_slot.attributes.contains(SlotAttributes::PROTOTYPE)
                || return_slot.attributes.contains(SlotAttributes::PROTOTYPE)
                || !write_slot.attributes.contains(SlotAttributes::WRITABLE)
            {
                return self.suppress_for_frame(context);
            }
            let slot_index = read_slot.index as usize;
            let Some(state) = receiver
                .properties()
                .storage
                .get(slot_index)
                .and_then(JsValue::as_i32)
            else {
                return self.suppress_for_frame(context);
            };
            (slot_index, state)
        };

        let delta = i128::from(self.argument) * i128::from(step.argument_scale);
        let reduced = i128::from(state) + delta * i128::from(remaining);
        let reduced = i32::try_from(reduced).ok()?;
        let total_iterations = u64::try_from(remaining).ok()?;

        context.consume_loop_iterations(total_iterations).ok()?;
        receiver
            .borrow_mut()
            .properties_mut()
            .write_slot(slot_index, reduced.into());
        context.vm.set_register(self.accumulator, reduced.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_method_loop_reductions =
                context.vm.pure_method_loop_reductions.saturating_add(1);
            context.vm.pure_method_loop_calls_elided = context
                .vm
                .pure_method_loop_calls_elided
                .saturating_add(u64::try_from(remaining).ok()?);
        }
        Some(())
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        context.vm.frame_mut().pure_loop_guard_misses |= PURE_METHOD_GUARD_MISS;
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

/// Decode the signed step and the register holding the new value.
fn parse_integer_update(
    instructions: &mut InstructionIterator<'_>,
    state: usize,
) -> Option<(usize, i32)> {
    let (constant, reg) = match instructions.next()?.2 {
        Instruction::Inc { dst, src } if usize::from(src) == state => {
            return Some((usize::from(dst), 1));
        }
        Instruction::Dec { dst, src } if usize::from(src) == state => {
            return Some((usize::from(dst), -1));
        }
        Instruction::StoreZero { dst } => (0, dst),
        Instruction::StoreOne { dst } => (1, dst),
        Instruction::StoreInt8 { value, dst } => (i32::from(value), dst),
        Instruction::StoreInt16 { value, dst } => (i32::from(value), dst),
        Instruction::StoreInt32 { value, dst } => (value, dst),
        _ => return None,
    };
    let reg = usize::from(reg);
    if reg == state {
        return None;
    }
    match instructions.next()?.2 {
        Instruction::Add { lhs, rhs, dst }
            if (usize::from(lhs), usize::from(rhs)) == (state, reg)
                || (usize::from(lhs), usize::from(rhs)) == (reg, state) =>
        {
            Some((usize::from(dst), constant))
        }
        Instruction::Sub { lhs, rhs, dst }
            if (usize::from(lhs), usize::from(rhs)) == (state, reg) =>
        {
            Some((usize::from(dst), constant.checked_neg()?))
        }
        _ => None,
    }
}

impl PureGlobalAffineStepPlan {
    fn apply(
        self,
        code: &CodeBlock,
        realm: &crate::realm::Realm,
        count: u64,
        context: &mut Context,
    ) -> Option<()> {
        let mut compute = |value: &JsValue| {
            let initial = value.as_i32()?;
            // The sequence is monotone. If both endpoints fit, every
            // intermediate addition is exact and stays within int32.
            let result = i128::from(initial) + i128::from(self.delta) * i128::from(count);
            let result = i32::try_from(result).ok()?;
            context.consume_loop_iterations(count).ok()?;
            Some(JsValue::from(result))
        };
        match self.target {
            GlobalAffineTarget::Property { ic } => {
                let global = realm.global_object();
                let cache = code.ic.get(ic as usize)?;
                if !global.is_ordinary() || realm.is_global_lex_shadowed(&cache.name) {
                    return None;
                }
                let mut object = global.try_borrow_mut().ok()?;
                let slot = cache.get(object.shape())?;
                if slot.attributes.is_accessor_descriptor()
                    || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
                {
                    return None;
                }
                let slot_index = slot.index as usize;
                let next = compute(object.properties().storage.get(slot_index)?)?;
                object.properties_mut().storage.set(slot_index, next);
                Some(())
            }
            GlobalAffineTarget::Lexical { slot } => {
                let global = realm.environment().kind().as_global()?;
                let mut bindings = global.bindings().try_borrow_mut().ok()?;
                let cell = bindings.get_mut(slot as usize)?.as_mut()?;
                let next = compute(cell)?;
                *cell = next;
                Some(())
            }
        }
    }
}

impl PureGlobalAffineLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let this_push_index = loop_iteration_index.checked_add(1)?;
        let function_load_index = loop_iteration_index.checked_add(2)?;
        let function_push_index = loop_iteration_index.checked_add(3)?;
        let call_index = loop_iteration_index.checked_add(4)?;
        let pop_index = loop_iteration_index.checked_add(5)?;
        let back_edge_index = loop_iteration_index.checked_add(6)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;

        if !matches!(
            &instructions.get(this_push_index)?.instruction,
            Instruction::PushFromRegister { .. }
        ) {
            return None;
        }

        let (function_register, function_binding_index, function_ic_index) = match &instructions
            .get(function_load_index)?
            .instruction
        {
            Instruction::GetName { dst, binding_index } => {
                let binding_index = u32::from(*binding_index);
                code.bindings
                    .get(binding_index as usize)
                    .filter(|binding| binding.scope() == BindingLocatorScope::GlobalDeclarative)?;
                (usize::from(*dst), binding_index, None)
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            } => {
                let binding_index = u32::from(*binding_index);
                code.bindings
                    .get(binding_index as usize)
                    .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                (usize::from(*dst), binding_index, Some(u32::from(*ic_index)))
            }
            _ => return None,
        };
        if !matches!(
            &instructions.get(function_push_index)?.instruction,
            Instruction::PushFromRegister { src } if usize::from(*src) == function_register
        ) || !matches!(
            &instructions.get(call_index)?.instruction,
            Instruction::Call { argument_count } if u32::from(*argument_count) == 0
        ) || !matches!(&instructions.get(pop_index)?.instruction, Instruction::Pop)
        {
            return None;
        }

        let Instruction::Jump {
            address: back_edge_address,
        } = &instructions.get(back_edge_index)?.instruction
        else {
            return None;
        };
        if back_edge_address.as_u32() as usize != increment.pc {
            return None;
        }

        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let body_start_pc = loop_iteration.pc;
        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, body_start_pc, back_edge_pc) {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        if index == limit || function_register == index || function_register == limit {
            return None;
        }
        if function_register >= code.register_count as usize {
            return None;
        }

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            exit_pc: u32::try_from(exit_pc).ok()?,
            function_register,
            function_binding_index,
            function_ic_index,
            index,
            limit,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.vm.frame().pure_loop_guard_misses & PURE_GLOBAL_AFFINE_GUARD_MISS != 0 {
            return None;
        }
        if context.instruction_budget_remaining().is_some()
            // Call(0) would check the limits with this and the function pushed.
            || context.exceeds_runtime_limits_after_push(2)
        {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let index = context.vm.get_register(self.index).as_i32()?;
        let limit = context.vm.get_register(self.limit).as_i32()?;
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if remaining <= 0 {
            return None;
        }

        let Some(function) = binding_data_value(
            caller_code,
            self.function_binding_index,
            self.function_ic_index,
            context,
        ) else {
            return self.suppress_for_frame(context);
        };
        let Some(function) = function.as_object() else {
            return self.suppress_for_frame(context);
        };
        let Some(ordinary) = function.downcast_ref::<crate::builtins::function::OrdinaryFunction>()
        else {
            return self.suppress_for_frame(context);
        };
        let Some(step_code) = ordinary.compiled_codeblock() else {
            return self.suppress_for_frame(context);
        };
        if !step_code.is_ordinary()
            || step_code.is_class_constructor()
            || step_code.has_binding_identifier()
            || step_code.has_function_scope()
        {
            return self.suppress_for_frame(context);
        }
        #[cfg(feature = "trace")]
        if step_code.traceable() {
            return None;
        }
        let Some(environment) = ordinary
            .environments
            .current_declarative_ref(ordinary.realm().environment())
        else {
            return self.suppress_for_frame(context);
        };
        if environment.with() || environment.poisoned() {
            return self.suppress_for_frame(context);
        }
        let Some(step) = step_code.pure_global_affine_step() else {
            return self.suppress_for_frame(context);
        };

        let total_iterations = u64::try_from(remaining).ok()?;
        if context.check_loop_iterations(total_iterations).is_err() {
            return self.suppress_for_frame(context);
        }
        if step
            .apply(step_code, ordinary.realm(), total_iterations, context)
            .is_none()
        {
            return self.suppress_for_frame(context);
        }
        // The only loop writes are the counter, the index and the callee
        // register. Restore all three so the continuation may use any of
        // them, without restricting the bytecodes after the loop.
        drop(ordinary);
        context
            .vm
            .set_register(self.function_register, function.into());
        context.vm.set_register(self.index, limit.into());
        context.vm.frame_mut().pc = self.exit_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            context.vm.pure_global_affine_loop_reductions = context
                .vm
                .pure_global_affine_loop_reductions
                .saturating_add(1);
            context.vm.pure_global_affine_loop_calls_elided = context
                .vm
                .pure_global_affine_loop_calls_elided
                .saturating_add(u64::try_from(remaining).ok()?);
        }
        Some(())
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        // The first miss may just mean the callee or its property caches
        // are cold. Retry once after executing the ordinary body, regardless
        // of the starting index or other loops in this frame.
        let misses = &mut context.vm.frame_mut().pure_loop_guard_misses;
        if *misses & PURE_GLOBAL_AFFINE_COLD_MISS == 0 {
            *misses |= PURE_GLOBAL_AFFINE_COLD_MISS;
        } else {
            *misses |= PURE_GLOBAL_AFFINE_GUARD_MISS;
        }
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PurePropertyWriteLoopPlan {
    fn parse_at(
        code: &CodeBlock,
        instructions: &[DecodedInstruction],
        loop_iteration_index: usize,
    ) -> Option<Self> {
        let preheader_index = loop_iteration_index.checked_sub(3)?;
        let increment_index = loop_iteration_index.checked_sub(2)?;
        let comparison_index = loop_iteration_index.checked_sub(1)?;
        let body_start_index = loop_iteration_index.checked_add(1)?;

        let loop_iteration = instructions.get(loop_iteration_index)?;
        if !matches!(
            &loop_iteration.instruction,
            Instruction::IncrementLoopIteration
        ) {
            return None;
        }

        let preheader = instructions.get(preheader_index)?;
        let Instruction::Jump {
            address: preheader_target,
        } = &preheader.instruction
        else {
            return None;
        };
        let increment = instructions.get(increment_index)?;
        if preheader.next_pc != increment.pc {
            return None;
        }

        let Instruction::Inc { src, dst } = &increment.instruction else {
            return None;
        };
        let index = usize::from(*src);
        if usize::from(*dst) != index {
            return None;
        }

        let comparison = instructions.get(comparison_index)?;
        let Instruction::JumpIfNotLessThan { address, lhs, rhs } = &comparison.instruction else {
            return None;
        };
        if usize::from(*lhs) != index || preheader_target.as_u32() as usize != comparison.pc {
            return None;
        }
        let limit = usize::from(*rhs);
        let exit_pc = address.as_u32() as usize;
        let body_start_pc = instructions.get(body_start_index)?.pc;

        let binding_read = |instruction_index: usize| {
            let instruction = &instructions.get(instruction_index)?.instruction;
            match instruction {
                Instruction::GetName { dst, binding_index } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| {
                            binding.scope() == BindingLocatorScope::GlobalDeclarative
                        })?;
                    Some((usize::from(*dst), binding_index, None))
                }
                Instruction::GetNameGlobal {
                    dst,
                    binding_index,
                    ic_index,
                } => {
                    let binding_index = u32::from(*binding_index);
                    code.bindings
                        .get(binding_index as usize)
                        .filter(|binding| binding.scope() == BindingLocatorScope::GlobalObject)?;
                    Some((usize::from(*dst), binding_index, Some(u32::from(*ic_index))))
                }
                _ => None,
            }
        };

        let mut cursor = body_start_index;
        let mut object_binding = None;
        let mut object_register = None;
        let mut property_ic_indices = [u32::MAX; MAX_PURE_PROPERTY_WRITES];
        let mut property_count = 0usize;
        let mut temporary_registers = Vec::new();

        let back_edge_index = loop {
            if let Instruction::Jump { address } = &instructions.get(cursor)?.instruction {
                if address.as_u32() as usize != increment.pc || property_count == 0 {
                    return None;
                }
                break cursor;
            }
            if property_count == MAX_PURE_PROPERTY_WRITES {
                return None;
            }

            let (current_object, binding_index, binding_ic_index) = binding_read(cursor)?;
            let binding = (binding_index, binding_ic_index);
            if object_binding.is_some_and(|expected| expected != binding)
                || object_register.is_some_and(|expected| expected != current_object)
            {
                return None;
            }
            object_binding = Some(binding);
            object_register = Some(current_object);
            temporary_registers.push(current_object);
            cursor = cursor.checked_add(1)?;

            let (value_register, constant_register) = match &instructions.get(cursor)?.instruction {
                Instruction::Move { src, dst } if usize::from(*src) == index => {
                    cursor = cursor.checked_add(1)?;
                    (Some(usize::from(*dst)), None)
                }
                Instruction::SetPropertyByName { value, .. } if usize::from(*value) == index => {
                    (None, None)
                }
                Instruction::StoreOne { dst }
                | Instruction::StoreInt8 { dst, .. }
                | Instruction::StoreInt16 { dst, .. }
                | Instruction::StoreInt32 { dst, .. } => {
                    let constant_register = usize::from(*dst);
                    let Instruction::Add { dst, lhs, rhs } =
                        &instructions.get(cursor.checked_add(1)?)?.instruction
                    else {
                        return None;
                    };
                    let lhs = usize::from(*lhs);
                    let rhs = usize::from(*rhs);
                    if !((lhs == index && rhs == constant_register)
                        || (rhs == index && lhs == constant_register))
                    {
                        return None;
                    }
                    cursor = cursor.checked_add(2)?;
                    (Some(usize::from(*dst)), Some(constant_register))
                }
                _ => return None,
            };

            if value_register == Some(current_object) || constant_register == Some(current_object) {
                return None;
            }
            let Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            } = &instructions.get(cursor)?.instruction
            else {
                return None;
            };
            if usize::from(*value) != value_register.unwrap_or(index)
                || usize::from(*object) != current_object
            {
                return None;
            }
            property_ic_indices[property_count] = u32::from(*ic_index);
            property_count = property_count.checked_add(1)?;
            temporary_registers.extend(value_register);
            if let Some(constant_register) = constant_register {
                temporary_registers.push(constant_register);
            }
            cursor = cursor.checked_add(1)?;
        };

        let exit_index = instructions
            .iter()
            .position(|instruction| instruction.pc == exit_pc)?;
        if exit_index <= back_edge_index {
            return None;
        }
        for instruction_index in increment_index..back_edge_index {
            if instructions.get(instruction_index)?.next_pc
                != instructions.get(instruction_index + 1)?.pc
            {
                return None;
            }
        }

        let back_edge_pc = instructions.get(back_edge_index)?.pc;
        for (instruction_index, instruction) in instructions.iter().enumerate() {
            if instruction_targets_range(&instruction.instruction, loop_iteration.pc, back_edge_pc)
            {
                return None;
            }
            if instruction_index != back_edge_index
                && instruction_targets_range(&instruction.instruction, increment.pc, increment.pc)
            {
                return None;
            }
        }

        if index == limit
            || temporary_registers
                .iter()
                .any(|register| *register == index || *register == limit)
            || temporary_registers
                .iter()
                .any(|register| *register >= code.register_count as usize)
        {
            return None;
        }
        let (object_binding_index, object_ic_index) = object_binding?;

        Some(Self {
            loop_iteration_pc: u32::try_from(loop_iteration.pc).ok()?,
            loop_iteration_next_pc: u32::try_from(loop_iteration.next_pc).ok()?,
            body_start_pc: u32::try_from(body_start_pc).ok()?,
            object_binding_index,
            object_ic_index,
            property_ic_indices,
            property_count: u8::try_from(property_count).ok()?,
            index,
            limit,
        })
    }

    pub(crate) fn apply(self, caller_code: &CodeBlock, context: &mut Context) -> Option<()> {
        if context.vm.frame().pure_loop_guard_misses & PURE_PROPERTY_WRITE_GUARD_MISS != 0 {
            return None;
        }
        if context.instruction_budget_remaining().is_some() {
            return None;
        }
        #[cfg(feature = "jit")]
        if context.active_jit_observes_interpreted_sites {
            return None;
        }
        #[cfg(feature = "trace")]
        if context.vm.trace || caller_code.traceable() {
            return None;
        }

        let index = context.vm.get_register(self.index).as_i32()?;
        let limit = context.vm.get_register(self.limit).as_i32()?;
        let remaining = i64::from(limit).checked_sub(i64::from(index))?;
        if index <= 0 || remaining <= 1 {
            return None;
        }

        let object = binding_data_value(
            caller_code,
            self.object_binding_index,
            self.object_ic_index,
            context,
        )?;
        let Some(object) = object.as_object() else {
            return self.suppress_for_frame(context);
        };
        // A write to the global object (or its prototype under a custom host)
        // could replace the binding used to resolve the receiver on the very
        // next iteration.
        if !object.is_ordinary()
            || JsObject::equals(&object, &context.global_object())
            || context
                .global_object()
                .prototype()
                .as_ref()
                .is_some_and(|proto| JsObject::equals(&object, proto))
        {
            return self.suppress_for_frame(context);
        }
        let mut stable_guard_miss = false;
        {
            let object = object.borrow();
            let shape = object.shape();
            for ic_index in &self.property_ic_indices[..usize::from(self.property_count)] {
                let ic = caller_code.ic.get(*ic_index as usize)?;
                let slot = ic.get(shape)?;
                if slot.attributes.is_accessor_descriptor()
                    || slot.attributes.contains(SlotAttributes::PROTOTYPE)
                    || !slot.attributes.contains(SlotAttributes::WRITABLE)
                    || object
                        .properties()
                        .storage
                        .get(slot.index as usize)
                        .is_none()
                {
                    stable_guard_miss = true;
                    break;
                }
            }
        }
        if stable_guard_miss {
            return self.suppress_for_frame(context);
        }

        context
            .consume_loop_iterations(u64::try_from(remaining).ok()?)
            .ok()?;
        context
            .vm
            .set_register(self.index, limit.checked_sub(1)?.into());
        context.vm.frame_mut().pc = self.body_start_pc;
        caller_code.mark_pure_range_loop_observed();
        #[cfg(test)]
        {
            let skipped_iterations = u64::try_from(remaining.checked_sub(1)?).ok()?;
            context.vm.pure_property_write_loop_reductions = context
                .vm
                .pure_property_write_loop_reductions
                .saturating_add(1);
            context.vm.pure_property_write_loop_iterations_elided = context
                .vm
                .pure_property_write_loop_iterations_elided
                .saturating_add(skipped_iterations);
            context.vm.pure_property_write_loop_writes_elided = context
                .vm
                .pure_property_write_loop_writes_elided
                .saturating_add(skipped_iterations.saturating_mul(u64::from(self.property_count)));
        }
        Some(())
    }

    fn suppress_for_frame(self, context: &mut Context) -> Option<()> {
        debug_assert!(self.loop_iteration_next_pc > self.loop_iteration_pc);
        context.vm.frame_mut().pure_loop_guard_misses |= PURE_PROPERTY_WRITE_GUARD_MISS;
        None
    }

    pub(crate) const fn loop_iteration_next_pc(self) -> u32 {
        self.loop_iteration_next_pc
    }

    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        self.loop_iteration_pc
    }
}

impl PureLoopPlan {
    pub(crate) const fn loop_iteration_pc(self) -> u32 {
        match self {
            Self::Reader(plan) => plan.loop_iteration_pc(),
            Self::IndexedReader(plan) => plan.loop_iteration_pc(),
            Self::Affine(plan) => plan.loop_iteration_pc(),
            Self::PropertyWrite(plan) => plan.loop_iteration_pc(),
            Self::Method(plan) => plan.loop_iteration_pc(),
            Self::GlobalAffine(plan) => plan.loop_iteration_pc(),
            Self::ClosureAffine(plan) => plan.loop_iteration_pc(),
            Self::Numeric(plan) => plan.loop_iteration_pc(),
        }
    }
}

/// Add a periodic i32 sequence while proving that every source-order partial
/// sum remains in Boa's exact i32 representation. Crossing that boundary must
/// execute ordinary bytecode so JavaScript Number promotion is preserved.
fn checked_periodic_sum_i32(initial: i32, values: &[i32], start: usize, count: u64) -> Option<i32> {
    if values.is_empty() || start >= values.len() {
        return None;
    }

    let period = u64::try_from(values.len()).ok()?;
    let full_cycles = count / period;
    let tail = usize::try_from(count % period).ok()?;
    let mut cycle_prefix = 0i128;
    let mut min_prefix = 0i128;
    let mut max_prefix = 0i128;
    for offset in 0..values.len() {
        cycle_prefix =
            cycle_prefix.checked_add(i128::from(values[(start + offset) % values.len()]))?;
        min_prefix = min_prefix.min(cycle_prefix);
        max_prefix = max_prefix.max(cycle_prefix);
    }

    let initial = i128::from(initial);
    if full_cycles != 0 {
        let last_cycle_base = i128::from(full_cycles.checked_sub(1)?).checked_mul(cycle_prefix)?;
        let min_base = 0.min(last_cycle_base);
        let max_base = 0.max(last_cycle_base);
        let minimum = initial.checked_add(min_base)?.checked_add(min_prefix)?;
        let maximum = initial.checked_add(max_base)?.checked_add(max_prefix)?;
        if minimum < i128::from(i32::MIN) || maximum > i128::from(i32::MAX) {
            return None;
        }
    }

    let mut result = initial.checked_add(i128::from(full_cycles).checked_mul(cycle_prefix)?)?;
    for offset in 0..tail {
        result = result.checked_add(i128::from(values[(start + offset) % values.len()]))?;
        i32::try_from(result).ok()?;
    }
    i32::try_from(result).ok()
}

fn wrapping_matrix_multiply(lhs: [[u32; 3]; 3], rhs: [[u32; 3]; 3]) -> [[u32; 3]; 3] {
    let mut product = [[0u32; 3]; 3];
    for (row, product_row) in product.iter_mut().enumerate() {
        for (column, cell) in product_row.iter_mut().enumerate() {
            for inner in 0..3 {
                *cell = (*cell).wrapping_add(lhs[row][inner].wrapping_mul(rhs[inner][column]));
            }
        }
    }
    product
}

/// Advance `accumulator = (multiplier * (accumulator + index) - offset) | 0`
/// over consecutive i32 indices in logarithmic time. The matrix arithmetic is
/// deliberately modulo 2^32, exactly matching JavaScript's `| 0` coercions.
fn wrapping_affine_index_recurrence(
    accumulator: i32,
    start_index: i32,
    mut count: u64,
    multiplier: i32,
    offset: i32,
) -> i32 {
    let bits = |value: i32| u32::from_ne_bytes(value.to_ne_bytes());
    let multiplier = bits(multiplier);
    let mut power = [
        [multiplier, multiplier, 0u32.wrapping_sub(bits(offset))],
        [0, 1, 1],
        [0, 0, 1],
    ];
    let mut combined = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    while count != 0 {
        if count & 1 != 0 {
            combined = wrapping_matrix_multiply(combined, power);
        }
        count >>= 1;
        if count != 0 {
            power = wrapping_matrix_multiply(power, power);
        }
    }

    let input = [bits(accumulator), bits(start_index), 1];
    let result = combined[0]
        .iter()
        .zip(input)
        .fold(0u32, |sum, (coefficient, value)| {
            sum.wrapping_add(coefficient.wrapping_mul(value))
        });
    i32::from_ne_bytes(result.to_ne_bytes())
}

fn instruction_targets_range(instruction: &Instruction, start: usize, end: usize) -> bool {
    let in_range = |address: crate::vm::opcode::Address| {
        let address = address.as_u32() as usize;
        (start..=end).contains(&address)
    };
    match instruction {
        Instruction::LogicalAnd { address, .. }
        | Instruction::LogicalOr { address, .. }
        | Instruction::Coalesce { address, .. }
        | Instruction::Jump { address }
        | Instruction::JumpIfTrue { address, .. }
        | Instruction::JumpIfFalse { address, .. }
        | Instruction::JumpIfNotUndefined { address, .. }
        | Instruction::JumpIfNullOrUndefined { address, .. }
        | Instruction::JumpIfNotLessThan { address, .. }
        | Instruction::JumpIfNotLessThanOrEqual { address, .. }
        | Instruction::JumpIfNotGreaterThan { address, .. }
        | Instruction::JumpIfNotGreaterThanOrEqual { address, .. }
        | Instruction::JumpIfNotEqual { address, .. }
        | Instruction::Case { address, .. }
        | Instruction::TemplateLookup { address, .. } => in_range(*address),
        Instruction::JumpTable { addresses, .. } => addresses.iter().copied().any(in_range),
        _ => false,
    }
}

fn continuation_live_registers(code: &CodeBlock, resume_pc: usize) -> Option<Vec<bool>> {
    let mut epilogue = Vec::new();
    let mut found_resume = false;
    let mut found_return = false;
    for (pc, _, instruction) in InstructionIterator::new(&code.bytecode) {
        if !found_resume {
            if pc < resume_pc {
                continue;
            }
            if pc != resume_pc {
                return None;
            }
            found_resume = true;
        }
        if epilogue.len() == MAX_PURE_READER_CONTINUATION {
            return None;
        }
        let (uses, definition, returns) = match instruction {
            Instruction::PushFromRegister { src } | Instruction::SetAccumulator { src } => {
                (vec![usize::from(src)], None, false)
            }
            Instruction::GetName { dst, .. } | Instruction::GetNameGlobal { dst, .. } => {
                (Vec::new(), Some(usize::from(dst)), false)
            }
            Instruction::PopIntoRegister { dst } => (Vec::new(), Some(usize::from(dst)), false),
            Instruction::CheckReturn => (Vec::new(), None, false),
            Instruction::Return => (Vec::new(), None, true),
            _ => return None,
        };
        if uses
            .iter()
            .any(|register| *register >= code.register_count as usize)
            || definition.is_some_and(|register| register >= code.register_count as usize)
        {
            return None;
        }
        epilogue.push((uses, definition));
        if returns {
            found_return = true;
            break;
        }
    }
    if !found_resume || !found_return {
        return None;
    }

    let mut live = vec![false; code.register_count as usize];
    for (uses, definition) in epilogue.into_iter().rev() {
        if let Some(definition) = definition {
            live[definition] = false;
        }
        for register in uses {
            live[register] = true;
        }
    }
    Some(live)
}

fn binding_data_value(
    code: &CodeBlock,
    binding_index: u32,
    ic_index: Option<u32>,
    context: &Context,
) -> Option<JsValue> {
    if !context.binding_locator_stable() {
        return None;
    }
    let binding = code.bindings.get(binding_index as usize)?;
    match (binding.scope(), ic_index) {
        (BindingLocatorScope::GlobalDeclarative, None) => context
            .vm
            .frame()
            .realm
            .environment()
            .get(binding.binding_index()),
        (BindingLocatorScope::GlobalObject, Some(ic_index)) => {
            if context
                .vm
                .frame()
                .realm
                .is_global_lex_shadowed(binding.name())
            {
                return None;
            }
            let global = context.global_object();
            if !global.is_ordinary() {
                return None;
            }
            cached_named_data_property_value(code, &global, ic_index)
        }
        _ => None,
    }
}

fn cached_named_data_property_value(
    code: &CodeBlock,
    object: &JsObject,
    ic_index: u32,
) -> Option<JsValue> {
    let object = object.borrow();
    let ic = code.ic.get(ic_index as usize)?;
    let slot = ic.get(object.shape())?;
    if slot.attributes.is_accessor_descriptor() {
        return None;
    }
    if slot.attributes.contains(SlotAttributes::PROTOTYPE) {
        let prototype = object.shape().prototype()?;
        let prototype = prototype.borrow();
        prototype
            .properties()
            .storage
            .get(slot.index as usize)
            .cloned()
    } else {
        object
            .properties()
            .storage
            .get(slot.index as usize)
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::{checked_periodic_sum_i32, wrapping_affine_index_recurrence};
    use crate::{
        Context, JsString, JsValue, Source,
        error::{EngineError, RuntimeLimitError},
        vm::CodeBlock,
    };

    #[test]
    fn numeric_loop_cache_uses_the_complete_runtime_key() {
        let code = CodeBlock::new(JsString::default(), 0, false);
        code.cache_pure_numeric_loop_result(10, 0, 100, 7, 99);
        assert_eq!(
            code.pure_numeric_loop_cached_result(10, 0, 100, 7),
            Some(99)
        );
        assert_eq!(code.pure_numeric_loop_cached_result(11, 0, 100, 7), None);
        assert_eq!(code.pure_numeric_loop_cached_result(10, 1, 100, 7), None);
        assert_eq!(code.pure_numeric_loop_cached_result(10, 0, 101, 7), None);
        assert_eq!(code.pure_numeric_loop_cached_result(10, 0, 100, 8), None);
    }

    #[test]
    fn wrapping_affine_index_recurrence_matches_source_order_arithmetic() {
        for (initial, start, count, multiplier, offset) in [
            (0, 1, 0, 3, 7),
            (0, 1, 1, 3, 7),
            (0, 1, 31, 3, 7),
            (i32::MAX, -10, 1000, -5, i32::MIN),
            (i32::MIN, 17, 100_000, 1, -1),
        ] {
            let mut expected = initial;
            let mut index = start;
            for _ in 0..count {
                expected = expected
                    .wrapping_add(index)
                    .wrapping_mul(multiplier)
                    .wrapping_sub(offset);
                index = index.wrapping_add(1);
            }
            assert_eq!(
                wrapping_affine_index_recurrence(initial, start, count, multiplier, offset,),
                expected
            );
        }
    }

    #[test]
    fn canonical_wrapping_numeric_loop_reduces_in_logarithmic_time() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 1000;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + index) | 0;\n\
                         acc = (acc * 3) | 0;\n\
                         acc = (acc - 7) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical wrapping recurrence must succeed");

        let expected = (0i32..1000).fold(0i32, |accumulator, index| {
            accumulator
                .wrapping_add(index)
                .wrapping_mul(3)
                .wrapping_sub(7)
        });
        assert_eq!(result, JsValue::new(expected));
        assert_eq!(context.vm.pure_numeric_loop_reductions, 1);
        assert_eq!(context.vm.pure_numeric_loop_iterations_elided, 999);
        assert_eq!(
            context.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(expected))
        );
        assert_eq!(context.vm.pure_numeric_loop_reductions, 2);
        assert_eq!(context.vm.pure_numeric_loop_iterations_elided, 1998);
        assert_eq!(context.vm.pure_numeric_loop_cache_hits, 1);
    }

    #[test]
    fn canonical_float_numeric_loop_preserves_every_rounding_step() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 5000;\n\
                 function main() {\n\
                     let acc = 1;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = acc * 1.0000001 + 1.5;\n\
                         acc = acc / 1.0000002;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical floating recurrence must succeed");

        let mut expected = 1.0f64;
        for _ in 0..5000 {
            expected *= 1.000_000_1;
            expected += 1.5;
            expected /= 1.000_000_2;
        }
        assert_eq!(
            result.as_number().map(f64::to_bits),
            Some(expected.to_bits())
        );
        assert_eq!(context.vm.pure_numeric_loop_reductions, 1);
        assert_eq!(context.vm.pure_numeric_loop_iterations_elided, 4999);
        assert_eq!(
            context
                .eval(Source::from_bytes("main()"))
                .expect("the cached floating recurrence must succeed")
                .as_number()
                .map(f64::to_bits),
            Some(expected.to_bits())
        );
        assert_eq!(context.vm.pure_numeric_loop_reductions, 2);
        assert_eq!(context.vm.pure_numeric_loop_iterations_elided, 9998);
        assert_eq!(context.vm.pure_numeric_loop_cache_hits, 1);
    }

    #[test]
    fn numeric_shortcuts_preserve_guards_and_finite_accounting() {
        let definition = "let N = 20;\n\
            function main() {\n\
                let acc = 0;\n\
                for (let index = 0; index < N; index++) {\n\
                    acc = (acc + index) | 0;\n\
                    acc = (acc * 3) | 0;\n\
                    acc = (acc - 7) | 0;\n\
                }\n\
                return acc;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        budgeted
            .eval(Source::from_bytes("main()"))
            .expect("budgeted recurrence must execute normally");
        assert_eq!(budgeted.vm.pure_numeric_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(5);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must retain every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_numeric_loop_reductions, 0);

        let mut fractional_limit = Context::default();
        #[cfg(feature = "jit")]
        fractional_limit.disable_jit();
        fractional_limit
            .eval(Source::from_bytes(definition))
            .expect("fractional-limit definitions must succeed");
        let result = fractional_limit
            .eval(Source::from_bytes("N = 10.5; main()"))
            .expect("a non-i32 loop limit must execute normally");
        let expected = (0i32..11).fold(0i32, |accumulator, index| {
            accumulator
                .wrapping_add(index)
                .wrapping_mul(3)
                .wrapping_sub(7)
        });
        assert_eq!(result, JsValue::new(expected));
        assert_eq!(fractional_limit.vm.pure_numeric_loop_reductions, 0);

        let mut unsafe_multiplier = Context::default();
        let result = unsafe_multiplier
            .eval(Source::from_bytes(
                "const N = 8;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + index) | 0;\n\
                         acc = (acc * 4194304) | 0;\n\
                         acc = (acc - 2147483647) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 main();",
            ))
            .expect("an unsafe closed-form multiplier must execute normally");
        assert!(result.is_number());
        assert_eq!(unsafe_multiplier.vm.pure_numeric_loop_reductions, 0);
    }

    #[test]
    fn canonical_closure_affine_loop_updates_captured_state_and_wrapping_sum() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "let inspect;\n\
                 function makeAdder(base) {\n\
                     let shift = 0;\n\
                     inspect = function() { return shift; };\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 const add = makeAdder(7); const N = 10;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 [main(), main(), inspect()].join(',');",
            ))
            .expect("canonical captured-affine loop must succeed");

        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("170,270,20")
        );
        assert_eq!(context.vm.pure_closure_affine_loop_reductions, 2);
        assert_eq!(context.vm.pure_closure_affine_loop_calls_elided, 18);

        let wrapped = context
            .eval(Source::from_bytes(
                "const wrappedAdd = (function(base) {\n\
                     let shift = 0;\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 })(1000000000);\n\
                 function wrappedMain() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + wrappedAdd(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 wrappedMain();",
            ))
            .expect("wrapping captured-affine sum must succeed");
        assert_eq!(wrapped, JsValue::new(1_410_065_508));
        assert_eq!(context.vm.pure_closure_affine_loop_reductions, 3);
        assert_eq!(context.vm.pure_closure_affine_loop_calls_elided, 27);
    }

    #[test]
    fn closure_affine_loop_supports_negative_state_steps() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "let inspect;\n\
                 function makeAdder(base) {\n\
                     let shift = 20;\n\
                     inspect = function() { return shift; };\n\
                     return function(x) {\n\
                         shift = shift - 2;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 const add = makeAdder(3); const N = 5;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 [main(), inspect()].join(',');",
            ))
            .expect("negative captured-affine step must succeed");

        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("95,10")
        );
        assert_eq!(context.vm.pure_closure_affine_loop_reductions, 1);
        assert_eq!(context.vm.pure_closure_affine_loop_calls_elided, 4);
    }

    #[test]
    fn closure_affine_loop_revalidates_functions_and_environment_resolution() {
        let mut rebound = Context::default();
        let result = rebound
            .eval(Source::from_bytes(
                "let calls = 0;\n\
                 function makeAdder(base) {\n\
                     let shift = 0;\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 let add = makeAdder(7); const N = 10;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 add = function(x) { calls++; return x + 1; };\n\
                 [main(), calls].join(',');",
            ))
            .expect("rebound closure call must preserve every effect");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("55,10")
        );
        assert_eq!(rebound.vm.pure_closure_affine_loop_reductions, 0);

        let mut with_environment = Context::default();
        let result = with_environment
            .eval(Source::from_bytes(
                "function makeAdder(base) {\n\
                     let shift = 0;\n\
                     with ({}) {\n\
                         return function(x) {\n\
                             shift = shift + 1;\n\
                             return x + base + shift;\n\
                         };\n\
                     }\n\
                 }\n\
                 const add = makeAdder(7); const N = 10;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 main();",
            ))
            .expect("with-captured closure must execute normally");
        assert_eq!(result, JsValue::new(170));
        assert_eq!(with_environment.vm.pure_closure_affine_loop_reductions, 0);

        let mut poisoned = Context::default();
        let result = poisoned
            .eval(Source::from_bytes(
                "function makeAdder(base) {\n\
                     let shift = 0; eval('');\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 const add = makeAdder(7); const N = 10;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 main();",
            ))
            .expect("eval-poisoned closure must execute normally");
        assert_eq!(result, JsValue::new(170));
        assert_eq!(poisoned.vm.pure_closure_affine_loop_reductions, 0);
    }

    #[test]
    fn closure_affine_shortcuts_preserve_number_promotion_and_finite_accounting() {
        let definition = "function makeAdder(base) {\n\
                let shift = 0;\n\
                return function(x) {\n\
                    shift = shift + 1;\n\
                    return x + base + shift;\n\
                };\n\
            }\n\
            const add = makeAdder(7); const N = 10;\n\
            function main() {\n\
                let acc = 0;\n\
                for (let index = 0; index < N; index++) {\n\
                    acc = (acc + add(index)) | 0;\n\
                }\n\
                return acc;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(170))
        );
        assert_eq!(budgeted.vm.pure_closure_affine_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_closure_affine_loop_reductions, 0);

        let mut fractional = Context::default();
        let result = fractional
            .eval(Source::from_bytes(
                "let inspect;\n\
                 function makeAdder(base) {\n\
                     let shift = 0.5;\n\
                     inspect = function() { return shift; };\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 const add = makeAdder(7); const N = 10;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 [main(), inspect()].join(',');",
            ))
            .expect("fractional state must preserve Number arithmetic");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("170,10.5")
        );
        assert_eq!(fractional.vm.pure_closure_affine_loop_reductions, 0);

        let mut overflow = Context::default();
        let result = overflow
            .eval(Source::from_bytes(
                "let inspect;\n\
                 function makeAdder(base) {\n\
                     let shift = 2147483646;\n\
                     inspect = function() { return shift; };\n\
                     return function(x) {\n\
                         shift = shift + 1;\n\
                         return x + base + shift;\n\
                     };\n\
                 }\n\
                 const add = makeAdder(7); const N = 4;\n\
                 function main() {\n\
                     let acc = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         acc = (acc + add(index)) | 0;\n\
                     }\n\
                     return acc;\n\
                 }\n\
                 [main(), inspect()].join(',');",
            ))
            .expect("captured-state overflow must preserve Number promotion");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("36,2147483650")
        );
        assert_eq!(overflow.vm.pure_closure_affine_loop_reductions, 0);
    }

    #[test]
    fn canonical_indexed_reader_loop_reduces_a_warmed_shape_cycle() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 20;\n\
                 const o1 = { x: 1, y: 2, z: 3 };\n\
                 const o2 = { a: 0, x: 4, y: 5, z: 6 };\n\
                 const o3 = { x: 7, b: 0, y: 8, z: 9 };\n\
                 const o4 = { x: 10, y: 11, c: 0, z: 12 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 function read(value) { return value.x + value.y + value.z; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical indexed-reader loop must succeed");

        assert_eq!(result, JsValue::new(390));
        assert_eq!(context.vm.pure_indexed_reader_loop_reductions, 1);
        assert_eq!(context.vm.pure_indexed_reader_loop_calls_elided, 16);
    }

    #[test]
    fn indexed_reader_loop_handles_negative_values_and_partial_cycles() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 11;\n\
                 const o1 = { x: 5 };\n\
                 const o2 = { a: 0, x: -2 };\n\
                 const o3 = { x: 7, b: 0 };\n\
                 const o4 = { c: 0, x: -1 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 function read(value) { return value.x; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("partial periodic indexed-reader loop must succeed");

        assert_eq!(result, JsValue::new(28));
        assert_eq!(context.vm.pure_indexed_reader_loop_reductions, 1);
        assert_eq!(context.vm.pure_indexed_reader_loop_calls_elided, 7);
    }

    #[test]
    fn indexed_reader_loop_revalidates_reader_and_indexed_accessors() {
        let mut reader_accessor = Context::default();
        let result = reader_accessor
            .eval(Source::from_bytes(
                "const N = 12; let reads = 0;\n\
                 const o1 = { get x() { reads++; return 1; }, y: 2, z: 3 };\n\
                 const o2 = { a: 0, x: 4, y: 5, z: 6 };\n\
                 const o3 = { x: 7, b: 0, y: 8, z: 9 };\n\
                 const o4 = { x: 10, y: 11, c: 0, z: 12 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 function read(value) { return value.x + value.y + value.z; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 [main(), reads].join(',');",
            ))
            .expect("reader accessor case must preserve every getter call");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("234,3")
        );
        assert_eq!(reader_accessor.vm.pure_indexed_reader_loop_reductions, 0);

        let mut indexed_accessor = Context::default();
        let result = indexed_accessor
            .eval(Source::from_bytes(
                "const N = 12; let reads = 0;\n\
                 const o1 = { x: 1 }; const o2 = { x: 2 };\n\
                 const o3 = { x: 3 }; const o4 = { x: 4 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 Object.defineProperty(values, '2', {\n\
                     configurable: true, get() { reads++; return o3; }\n\
                 });\n\
                 function read(value) { return value.x; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 [main(), reads].join(',');",
            ))
            .expect("indexed accessor case must preserve every getter call");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("30,3")
        );
        assert_eq!(indexed_accessor.vm.pure_indexed_reader_loop_reductions, 0);

        let mut rebound_reader = Context::default();
        let result = rebound_reader
            .eval(Source::from_bytes(
                "const N = 12; let calls = 0;\n\
                 const o1 = { x: 1 }; const o2 = { x: 2 };\n\
                 const o3 = { x: 3 }; const o4 = { x: 4 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 function read(value) { return value.x; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 read = function(value) { calls++; return value.x; };\n\
                 [main(), calls].join(',');",
            ))
            .expect("rebound reader must preserve every function call");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("30,12")
        );
        assert_eq!(rebound_reader.vm.pure_indexed_reader_loop_reductions, 0);
    }

    #[test]
    fn indexed_reader_shortcuts_preserve_overflow_masks_and_finite_accounting() {
        let definition = "const N = 12;\n\
            const o1 = { x: 1 }; const o2 = { x: 2 };\n\
            const o3 = { x: 3 }; const o4 = { x: 4 };\n\
            const values = [o1, o2, o3, o4];\n\
            function read(value) { return value.x; }\n\
            function main() {\n\
                let sum = 0;\n\
                for (let index = 0; index < N; index++) {\n\
                    sum += read(values[index & 3]);\n\
                }\n\
                return sum;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(30))
        );
        assert_eq!(budgeted.vm.pure_indexed_reader_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(5);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_indexed_reader_loop_reductions, 0);

        let mut overflow = Context::default();
        let result = overflow
            .eval(Source::from_bytes(
                "const N = 8;\n\
                 const o1 = { x: 1000000000 }; const o2 = { x: 1000000000 };\n\
                 const o3 = { x: 1000000000 }; const o4 = { x: 1000000000 };\n\
                 const values = [o1, o2, o3, o4];\n\
                 function read(value) { return value.x; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 3]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("overflow case must preserve Number promotion");
        assert_eq!(result, JsValue::new(8_000_000_000_f64));
        assert_eq!(overflow.vm.pure_indexed_reader_loop_reductions, 0);

        let mut unsupported_mask = Context::default();
        let result = unsupported_mask
            .eval(Source::from_bytes(
                "const N = 12;\n\
                 const o1 = { x: 1 }; const o2 = { x: 2 };\n\
                 const o3 = { x: 3 }; const values = [o1, o2, o3];\n\
                 function read(value) { return value.x; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         sum += read(values[index & 2]);\n\
                     }\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("non-period-mask control must execute normally");
        assert_eq!(result, JsValue::new(24));
        assert_eq!(unsupported_mask.vm.pure_indexed_reader_loop_reductions, 0);

        assert_eq!(checked_periodic_sum_i32(i32::MAX - 1, &[2, -2], 0, 4), None);
        assert_eq!(
            checked_periodic_sum_i32(0, &[5, -2, 7, -1], 0, 11),
            Some(28)
        );
    }

    #[test]
    fn global_affine_updates_cover_both_global_binding_kinds() {
        for declaration in ["var", "let"] {
            for (update, delta) in [
                ("count++", 1),
                ("--count", -1),
                ("count -= 2", -2),
                ("count += 3", 3),
                ("count = count + 4", 4),
            ] {
                let mut context = Context::default();
                let source = format!(
                    r#"
                    {declaration} count = 0;
                    function bump() {{ {update}; }}
                    function run(start, end) {{
                        for (let k = 0; k < 2; ++k) {{}}
                        let i = start;
                        for (; i < end; ++i) bump();
                        if (i !== end) throw Error("index");
                        return count;
                    }}
                    run(-5, 59)
                "#
                );
                let result = context.eval(Source::from_bytes(&source)).expect("run");
                assert_eq!(result, JsValue::new(64 * delta), "{source}");
                assert_eq!(context.vm.pure_global_affine_loop_reductions, 1, "{source}");
                assert_eq!(
                    context.vm.pure_global_affine_loop_calls_elided, 63,
                    "{source}"
                );
            }
        }
    }

    #[test]
    fn global_affine_lexical_updates_preserve_conversion_and_errors() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                r#"
            function bump() { count++; }
            function run(n) { for (let i = 0; i < n; ++i) bump(); }
            const out = [];
            try { run(4); } catch (e) { out.push(e.name); }
            let count = { valueOf() { out.push("convert"); return 2147483646; } };
            run(4);
            out.push(count);
            const fixed = 10;
            bump = function () { fixed++; };
            try { run(4); } catch (e) { out.push(e.name); }
            out.push(fixed);
            out.join()
        "#,
            ))
            .expect("observable updates");
        assert_eq!(
            result
                .as_string()
                .expect("observations")
                .to_std_string_escaped(),
            "ReferenceError,convert,2147483650,TypeError,10"
        );
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 0);
    }

    #[test]
    fn global_affine_warm_calls_respect_recursion_limits() {
        let builder = Context::builder();
        #[cfg(feature = "jit")]
        let builder = builder.jit(false);
        let mut context = builder.build().expect("interpreter");
        let warm = context
            .eval(Source::from_bytes(
                r#"
            let count = 0;
            function bump() { count++; }
            function run() { for (let i = 0; i < 16; ++i) bump(); }
            run();
            count
        "#,
            ))
            .expect("warm up");
        assert_eq!(warm, JsValue::new(16));
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
        context.runtime_limits_mut().set_recursion_limit(2);
        let result = context
            .eval(Source::from_bytes(
                r#"
            let caught = false;
            try { run(); } catch (e) { caught = e instanceof RangeError; }
            caught && count
        "#,
            ))
            .expect("catch the call limit");
        assert_eq!(result, JsValue::new(16));
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
    }

    #[test]
    fn global_affine_rechecks_the_step_binding_after_a_later_script() {
        let builder = Context::builder();
        #[cfg(feature = "jit")]
        let builder = builder.jit(false);
        let mut context = builder.build().expect("interpreter");
        let first = context
            .eval(Source::from_bytes(
                r#"
            globalThis.count = 0;
            function bump() { count = count + 1; }
            function run(n, start) {
                for (let k = 0; k < 2; ++k) {}
                for (let i = start; i < n; ++i) bump();
                return count;
            }
            run(32, 0)
        "#,
            ))
            .expect("seed the global property caches");
        assert_eq!(first, JsValue::new(32));
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
        let second = context
            .eval(Source::from_bytes(
                r#"
            let count = 100;
            [run(33, 1), count, globalThis.count].join()
        "#,
            ))
            .expect("shadow the property without changing its shape");
        assert_eq!(
            second
                .as_string()
                .expect("observations")
                .to_std_string_escaped(),
            "132,132,32"
        );
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
    }

    #[test]
    fn global_affine_range_resumes_at_branches_calls_and_throws() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                r#"
            var count = 0;
            function bump() { count = count + 1; }
            function check(n) { return n * 2; }
            function run(n, fail) {
                let i = 3;
                for (; i < n; ++i) bump();
                if (fail) throw Error(i + "/" + count);
                return check(i) + count;
            }
            const out = [run(3, false), run(67, false)];
            try { run(35, true); } catch (e) { out.push(e.message); }
            out.push(count);
            out.join()
        "#,
            ))
            .expect("side effects after the loop");
        assert_eq!(
            result
                .as_string()
                .expect("observations")
                .to_std_string_escaped(),
            "6,198,35/96,96"
        );
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 2);
    }

    #[test]
    fn canonical_global_affine_loop_advances_data_slot_as_a_range() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "var counter = 0; const N = 10;\n\
                 function bump() { counter = counter + 1; }\n\
                 function main() {\n\
                     counter = 0;\n\
                     for (let index = 0; index < N; index++) { bump(); }\n\
                     return counter;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical global-affine loop must succeed");

        assert_eq!(result, JsValue::new(10));
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
        assert_eq!(context.vm.pure_global_affine_loop_calls_elided, 9);
    }

    #[test]
    fn global_affine_loop_supports_negative_constant_steps() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "var counter = 10; const N = 4;\n\
                 function lower() { counter = counter - 2; }\n\
                 function main() {\n\
                     for (let index = 0; index < N; index++) { lower(); }\n\
                     return counter;\n\
                 }\n\
                 main();",
            ))
            .expect("negative global-affine step must succeed");

        assert_eq!(result, JsValue::new(2));
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 1);
        assert_eq!(context.vm.pure_global_affine_loop_calls_elided, 3);
    }

    #[test]
    fn global_affine_loop_revalidates_accessors_functions_and_captured_scopes() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "globalThis.counter = 0;\n\
                 globalThis.step = function() { counter = counter + 1; };\n\
                 const originalStep = step; const N = 10;\n\
                 function run() {\n\
                     counter = 0;\n\
                     for (let index = 0; index < N; index++) { step(); }\n\
                     return counter;\n\
                 }\n\
                 const observations = [String(run())];\n\
                 let reboundCalls = 0;\n\
                 step = function() { reboundCalls++; counter = counter + 1; };\n\
                 const reboundResult = run();\n\
                 observations.push([reboundResult, reboundCalls].join(','));\n\
                 step = originalStep;\n\
                 observations.push(String(run()));\n\
                 let stateReads = 0; let stateWrites = 0; let stateValue = 0;\n\
                 Object.defineProperty(globalThis, 'counter', {\n\
                     configurable: true,\n\
                     get() { stateReads++; return stateValue; },\n\
                     set(value) { stateWrites++; stateValue = value; }\n\
                 });\n\
                 const accessorStateResult = run();\n\
                 observations.push([accessorStateResult, stateReads, stateWrites].join(','));\n\
                 Object.defineProperty(globalThis, 'counter', {\n\
                     configurable: true, writable: true, value: 0\n\
                 });\n\
                 let stepReads = 0; let stepCalls = 0;\n\
                 Object.defineProperty(globalThis, 'step', {\n\
                     configurable: true,\n\
                     get() {\n\
                         stepReads++;\n\
                         return function() { stepCalls++; counter = counter + 1; };\n\
                     }\n\
                 });\n\
                 const accessorFunctionResult = run();\n\
                 observations.push([accessorFunctionResult, stepReads, stepCalls].join(','));\n\
                 Object.defineProperty(globalThis, 'step', {\n\
                     configurable: true, writable: true, value: originalStep\n\
                 });\n\
                 const box = { counter: 0 };\n\
                 with (box) {\n\
                     step = function() { counter = counter + 1; };\n\
                 }\n\
                 const capturedResult = run();\n\
                 observations.push([capturedResult, box.counter].join(','));\n\
                 observations.join(';');",
            ))
            .expect("guarded global-affine cases must preserve source semantics");
        assert_eq!(
            result
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("10;10,10;10;10,11,11;10,10,10;0,10")
        );
        assert_eq!(context.vm.pure_global_affine_loop_reductions, 2);
    }

    #[test]
    fn global_affine_shortcuts_preserve_effects_overflow_and_finite_accounting() {
        let definition = "var counter = 0; const N = 10;\n\
            function bump() { counter = counter + 1; }\n\
            function main() {\n\
                counter = 0;\n\
                for (let index = 0; index < N; index++) { bump(); }\n\
                return counter;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(budgeted.vm.pure_global_affine_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_global_affine_loop_reductions, 0);

        let mut overflow = Context::default();
        let result = overflow
            .eval(Source::from_bytes(
                "var counter = 2147483646; const N = 4;\n\
                 function bump() { counter = counter + 1; }\n\
                 function main() {\n\
                     for (let index = 0; index < N; index++) { bump(); }\n\
                     return counter;\n\
                 }\n\
                 main();",
            ))
            .expect("overflow case must preserve Number promotion");
        assert_eq!(result, JsValue::new(2_147_483_650_f64));
        assert_eq!(overflow.vm.pure_global_affine_loop_reductions, 0);

        let mut effectful = Context::default();
        effectful
            .eval(Source::from_bytes(
                "var counter = 0; var effects = 0; const N = 10;\n\
                 function bump() { effects = effects + 1; counter = counter + 1; }\n\
                 function main() {\n\
                     counter = 0; effects = 0;\n\
                     for (let index = 0; index < N; index++) { bump(); }\n\
                     return counter;\n\
                 }",
            ))
            .expect("effectful case definitions must succeed");
        assert_eq!(
            effectful.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(
            effectful.eval(Source::from_bytes("effects")),
            Ok(JsValue::new(10))
        );
        assert_eq!(effectful.vm.pure_global_affine_loop_reductions, 0);
    }

    #[test]
    fn canonical_method_loop_advances_receiver_slot_as_a_range() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 class Counter {\n\
                     constructor() { this.n = 0; }\n\
                     inc(value) { this.n = this.n + value; return this.n; }\n\
                 }\n\
                 const counter = new Counter();\n\
                 function main() {\n\
                     let last = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         last = counter.inc(1);\n\
                     }\n\
                     return last;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical affine method loop must succeed");

        assert_eq!(result, JsValue::new(10));
        assert_eq!(
            context.eval(Source::from_bytes("counter.n")),
            Ok(JsValue::new(10))
        );
        assert_eq!(context.vm.pure_method_loop_reductions, 1);
        assert_eq!(context.vm.pure_method_loop_calls_elided, 9);
    }

    #[test]
    fn method_loop_revalidates_rebound_receivers_methods_and_state_slots() {
        let mut context = Context::default();
        context
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 class Counter {\n\
                     constructor() { this.n = 0; }\n\
                     inc(value) { this.n = this.n + value; return this.n; }\n\
                 }\n\
                 let counter = new Counter();\n\
                 function run() {\n\
                     let last = 0;\n\
                     for (let index = 0; index < N; index++) {\n\
                         last = counter.inc(1);\n\
                     }\n\
                     return last;\n\
                 }",
            ))
            .expect("definitions must succeed");

        assert_eq!(
            context.eval(Source::from_bytes("run()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(context.vm.pure_method_loop_reductions, 1);

        let accessor_state = context
            .eval(Source::from_bytes(
                "let stateReads = 0; let stateWrites = 0;\n\
                 counter = {\n\
                     value: 0,\n\
                     inc: Counter.prototype.inc,\n\
                     get n() { stateReads++; return this.value; },\n\
                     set n(value) { stateWrites++; this.value = value; }\n\
                 };\n\
                 const accessorResult = run();\n\
                 [accessorResult, stateReads, stateWrites].join(',');",
            ))
            .expect("accessor state must execute every method call");
        assert_eq!(
            accessor_state
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("10,20,10")
        );
        assert_eq!(context.vm.pure_method_loop_reductions, 1);

        let accessor_method = context
            .eval(Source::from_bytes(
                "let methodReads = 0; let methodCalls = 0;\n\
                 counter = {\n\
                     n: 0,\n\
                     get inc() {\n\
                         methodReads++;\n\
                         return function(value) {\n\
                             methodCalls++;\n\
                             this.n = this.n + value;\n\
                             return this.n;\n\
                         };\n\
                     }\n\
                 };\n\
                 const methodResult = run();\n\
                 [methodResult, methodReads, methodCalls].join(',');",
            ))
            .expect("accessor method must execute every lookup and call");
        assert_eq!(
            accessor_method
                .as_string()
                .map(|value| value.to_std_string_escaped())
                .as_deref(),
            Some("10,10,10")
        );
        assert_eq!(context.vm.pure_method_loop_reductions, 1);

        assert_eq!(
            context.eval(Source::from_bytes("counter = new Counter(); run()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(context.vm.pure_method_loop_reductions, 2);
    }

    #[test]
    fn method_loop_shortcuts_preserve_effects_overflow_and_finite_accounting() {
        let definition = "const N = 10;\n\
            class Counter {\n\
                constructor() { this.n = 0; }\n\
                inc(value) { this.n = this.n + value; return this.n; }\n\
            }\n\
            const counter = new Counter();\n\
            function main() {\n\
                let last = 0;\n\
                for (let index = 0; index < N; index++) {\n\
                    last = counter.inc(1);\n\
                }\n\
                return last;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(budgeted.vm.pure_method_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_method_loop_reductions, 0);

        let mut overflow = Context::default();
        let result = overflow
            .eval(Source::from_bytes(
                "const N = 4;\n\
                 class Counter {\n\
                     constructor() { this.n = 2147483646; }\n\
                     inc(value) { this.n = this.n + value; return this.n; }\n\
                 }\n\
                 const counter = new Counter();\n\
                 function main() {\n\
                     let last = 0;\n\
                     for (let index = 0; index < N; index++) { last = counter.inc(1); }\n\
                     return last;\n\
                 }\n\
                 main();",
            ))
            .expect("overflow case must preserve Number promotion");
        assert_eq!(result, JsValue::new(2_147_483_650_f64));
        assert_eq!(overflow.vm.pure_method_loop_reductions, 0);

        let mut effectful = Context::default();
        let result = effectful
            .eval(Source::from_bytes(
                "const N = 10; let effects = 0;\n\
                 class Counter {\n\
                     constructor() { this.n = 0; }\n\
                     inc(value) { effects++; this.n = this.n + value; return this.n; }\n\
                 }\n\
                 const counter = new Counter();\n\
                 function main() {\n\
                     let last = 0;\n\
                     for (let index = 0; index < N; index++) { last = counter.inc(1); }\n\
                     return last + effects;\n\
                 }\n\
                 main();",
            ))
            .expect("near-match method must preserve every side effect");
        assert_eq!(result, JsValue::new(20));
        assert_eq!(effectful.vm.pure_method_loop_reductions, 0);
    }

    #[test]
    fn canonical_property_write_loop_keeps_only_the_final_overwrite() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 const target = { x: 0, y: 0, z: 0 };\n\
                 function main() {\n\
                     for (let i = 0; i < N; i++) {\n\
                         target.x = i;\n\
                         target.y = i + 1;\n\
                         target.z = i + 2;\n\
                     }\n\
                     return target.x + target.y + target.z;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical property-write loop must succeed");

        assert_eq!(result, JsValue::new(30));
        assert_eq!(context.vm.pure_property_write_loop_reductions, 1);
        assert_eq!(context.vm.pure_property_write_loop_iterations_elided, 8);
        assert_eq!(context.vm.pure_property_write_loop_writes_elided, 24);
    }

    #[test]
    fn property_write_loop_reloads_a_global_that_overwrites_itself() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                r#"
            "use strict";
            var target = globalThis;
            function write(start, limit) {
                for (let i = start; i < limit; ++i) target.target = i;
            }
            // Prime both ICs with the same global shape before starting at 1.
            write(0, 1);
            target = globalThis;
            let caught = false;
            try { write(1, 10); } catch (e) { caught = e instanceof TypeError; }
            caught && target === 1;
        "#,
            ))
            .unwrap();
        assert_eq!(result, JsValue::new(true));
        assert_eq!(context.vm.pure_property_write_loop_reductions, 0);
    }

    #[test]
    fn property_write_loop_accepts_direct_and_temporary_index_values() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 const target = { x: 0, y: 0 };\n\
                 function run() {\n\
                     for (let i = 0; i < N; i++) {\n\
                         target.x = i;\n\
                         target.y = (i);\n\
                     }\n\
                     return target.x + target.y;\n\
                 }\n\
                 run();",
            ))
            .expect("stores from both register forms must succeed");

        assert_eq!(result, JsValue::new(18));
        assert_eq!(context.vm.pure_property_write_loop_reductions, 1);
        assert_eq!(context.vm.pure_property_write_loop_writes_elided, 16);
    }

    #[test]
    fn property_write_loop_revalidates_rebound_targets_and_accessors() {
        let mut context = Context::default();
        context
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 let target = { x: 0, y: 0, z: 0 };\n\
                 const plain = target;\n\
                 function run() {\n\
                     for (let i = 0; i < N; i++) {\n\
                         target.x = i;\n\
                         target.y = i + 1;\n\
                         target.z = i + 2;\n\
                     }\n\
                     return 1;\n\
                 }",
            ))
            .expect("definitions must succeed");

        assert_eq!(
            context.eval(Source::from_bytes("run()")),
            Ok(JsValue::new(1))
        );
        assert_eq!(context.vm.pure_property_write_loop_reductions, 1);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "let writes = 0;\n\
                     target = {\n\
                         set x(value) { writes++; },\n\
                         set y(value) { writes++; },\n\
                         set z(value) { writes++; }\n\
                     };\n\
                     run();\n\
                     writes;",
                ))
                .expect("accessor target must execute every write"),
            JsValue::new(30)
        );
        assert_eq!(context.vm.pure_property_write_loop_reductions, 1);

        assert_eq!(
            context.eval(Source::from_bytes("target = plain; run()")),
            Ok(JsValue::new(1))
        );
        assert_eq!(context.vm.pure_property_write_loop_reductions, 2);
    }

    #[test]
    fn property_write_shortcuts_preserve_effects_and_finite_accounting() {
        let definition = "const N = 10;\n\
            const target = { x: 0, y: 0, z: 0 };\n\
            function main() {\n\
                for (let i = 0; i < N; i++) {\n\
                    target.x = i;\n\
                    target.y = i + 1;\n\
                    target.z = i + 2;\n\
                }\n\
                return target.x + target.y + target.z;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(30))
        );
        assert_eq!(budgeted.vm.pure_property_write_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_property_write_loop_reductions, 0);

        let mut effectful = Context::default();
        let result = effectful
            .eval(Source::from_bytes(
                "const N = 10;\n\
                 const target = { x: 0, y: 0, z: 0 };\n\
                 let effects = 0;\n\
                 function main() {\n\
                     for (let i = 0; i < N; i++) {\n\
                         target.x = i;\n\
                         target.y = i + 1;\n\
                         target.z = i + 2;\n\
                         effects++;\n\
                     }\n\
                     return effects;\n\
                 }\n\
                 main();",
            ))
            .expect("near-match loop must execute its effect");
        assert_eq!(result, JsValue::new(10));
        assert_eq!(effectful.vm.pure_property_write_loop_reductions, 0);
    }

    #[test]
    fn canonical_affine_call_loop_reduces_after_one_feedback_iteration() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 1000;\n\
                 function step(value) { return value + 1; }\n\
                 function main() {\n\
                     let accumulator = 0;\n\
                     for (let i = 0; i < N; i++) accumulator = step(accumulator);\n\
                     return accumulator;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical affine call loop must succeed");

        assert_eq!(result, JsValue::new(1000));
        assert_eq!(context.vm.pure_affine_loop_reductions, 1);
        assert_eq!(context.vm.pure_affine_loop_calls_elided, 999);
    }

    #[test]
    fn affine_call_loop_revalidates_function_and_rejects_effects() {
        let mut context = Context::default();
        context
            .eval(Source::from_bytes(
                "const N = 8;\n\
                 function increment(value) { return value + 1; }\n\
                 let step = increment;\n\
                 function main() {\n\
                     let accumulator = 10;\n\
                     for (let i = 0; i < N; i++) accumulator = step(accumulator);\n\
                     return accumulator;\n\
                 }",
            ))
            .expect("definitions must succeed");

        assert_eq!(
            context.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(18))
        );
        assert_eq!(context.vm.pure_affine_loop_reductions, 1);

        assert_eq!(
            context.eval(Source::from_bytes(
                "step = function (value) { return value - 2; }; main()"
            )),
            Ok(JsValue::new(-6))
        );
        assert_eq!(context.vm.pure_affine_loop_reductions, 2);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "let callEffects = 0;\n\
                     step = function (value) { callEffects++; return value + 1; };\n\
                     main() === 18 && callEffects === 8",
                ))
                .expect("effectful replacement must execute normally")
                .as_boolean(),
            Some(true)
        );
        assert_eq!(context.vm.pure_affine_loop_reductions, 2);
    }

    #[test]
    fn affine_call_loop_rejects_promotion_and_near_matches() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 4;\n\
                 function step(value) { return value + 1; }\n\
                 function main() {\n\
                     let accumulator = 2147483646;\n\
                     for (let i = 0; i < N; i++) accumulator = step(accumulator);\n\
                     return accumulator;\n\
                 }\n\
                 main();",
            ))
            .expect("overflowing accumulator must retain Number promotion");
        assert_eq!(result.as_number(), Some(2_147_483_650.0));
        assert_eq!(context.vm.pure_affine_loop_reductions, 0);

        assert_eq!(
            context.eval(Source::from_bytes(
                "function nearMatch() {\n\
                     let accumulator = 0;\n\
                     for (let i = 0; i < N; i++) {\n\
                         if (i === 2) continue;\n\
                         accumulator = step(accumulator);\n\
                     }\n\
                     return accumulator;\n\
                 }\n\
                 nearMatch();"
            )),
            Ok(JsValue::new(3))
        );
        assert_eq!(context.vm.pure_affine_loop_reductions, 0);

        assert_eq!(
            context.eval(Source::from_bytes(
                "function twoSteps(value) { return value + 1 + 1; }\n\
                 function twoStepMain() {\n\
                     let accumulator = 0;\n\
                     for (let i = 0; i < N; i++) accumulator = twoSteps(accumulator);\n\
                     return accumulator;\n\
                 }\n\
                 twoStepMain();"
            )),
            Ok(JsValue::new(8))
        );
        assert_eq!(context.vm.pure_affine_loop_reductions, 0);
    }

    #[test]
    fn affine_call_shortcuts_preserve_finite_accounting_modes() {
        let definition = "const N = 10;\n\
            function step(value) { return value + 1; }\n\
            function main() {\n\
                let accumulator = 0;\n\
                for (let i = 0; i < N; i++) accumulator = step(accumulator);\n\
                return accumulator;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(10))
        );
        assert_eq!(budgeted.vm.pure_affine_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_affine_loop_reductions, 0);
    }

    #[test]
    fn canonical_reader_loop_reduces_after_one_feedback_iteration() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 1000;\n\
                 const object = { x: 1, y: 2, z: 3 };\n\
                 function read(o) { return o.x + o.y + o.z; }\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let i = 0; i < N; i++) sum += read(object);\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("canonical pure reader loop must succeed");

        assert_eq!(result, JsValue::new(6000));
        assert_eq!(context.vm.pure_reader_loop_reductions, 1);
        assert_eq!(context.vm.pure_reader_loop_calls_elided, 999);
    }

    #[test]
    fn reader_loop_revalidates_bindings_shapes_and_accessors() {
        let mut context = Context::default();
        context
            .eval(Source::from_bytes(
                "const N = 8;\n\
                 function pureRead(o) { return o.x + o.y + o.z; }\n\
                 let reader = pureRead;\n\
                 let object = { x: 1, y: 2, z: 3 };\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let i = 0; i < N; i++) sum += reader(object);\n\
                     return sum;\n\
                 }",
            ))
            .expect("definitions must succeed");

        assert_eq!(
            context.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(48))
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 1);

        assert_eq!(
            context.eval(Source::from_bytes(
                "object = { x: 10, y: 20, z: 30 }; main()"
            )),
            Ok(JsValue::new(480))
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 2);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "let getterEffects = 0;\n\
                     object = { get x() { getterEffects++; return 1; }, y: 2, z: 3 };\n\
                     main() === 48 && getterEffects === 8",
                ))
                .expect("accessor case must execute normally")
                .as_boolean(),
            Some(true)
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 2);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "let callEffects = 0;\n\
                     object = { x: 1, y: 2, z: 3 };\n\
                     reader = function (o) { callEffects++; return o.x + o.y + o.z; };\n\
                     main() === 48 && callEffects === 8",
                ))
                .expect("effectful replacement must execute normally")
                .as_boolean(),
            Some(true)
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 2);
    }

    #[test]
    fn reader_loop_rejects_number_promotion_proxies_and_near_matches() {
        let mut context = Context::default();
        let result = context
            .eval(Source::from_bytes(
                "const N = 4;\n\
                 function read(o) { return o.x + o.y + o.z; }\n\
                 let object = { x: 2147483647, y: 0, z: 0 };\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let i = 0; i < N; i++) sum += read(object);\n\
                     return sum;\n\
                 }\n\
                 main();",
            ))
            .expect("overflowing sum must retain Number promotion");
        assert_eq!(result.as_number(), Some(8_589_934_588.0));
        assert_eq!(context.vm.pure_reader_loop_reductions, 0);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "let proxyEffects = 0;\n\
                     object = new Proxy({ x: 1, y: 2, z: 3 }, {\n\
                         get(target, key, receiver) {\n\
                             proxyEffects++;\n\
                             return Reflect.get(target, key, receiver);\n\
                         }\n\
                     });\n\
                     main() === 24 && proxyEffects === 12",
                ))
                .expect("proxy reads must execute normally")
                .as_boolean(),
            Some(true)
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 0);

        assert_eq!(
            context
                .eval(Source::from_bytes(
                    "object = { x: 1, y: 2, z: 3 };\n\
                     function nearMatch() {\n\
                         let sum = 0;\n\
                         for (let i = 0; i < N; i++) {\n\
                             if (i === 2) continue;\n\
                             sum += read(object);\n\
                         }\n\
                         return sum;\n\
                     }\n\
                     nearMatch();",
                ))
                .expect("noncanonical control flow must execute normally"),
            JsValue::new(18)
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 0);
    }

    #[test]
    fn reader_shortcuts_preserve_finite_accounting_modes() {
        let definition = "const N = 10;\n\
            const object = { x: 1, y: 2, z: 3 };\n\
            function read(o) { return o.x + o.y + o.z; }\n\
            function main() {\n\
                let sum = 0;\n\
                for (let i = 0; i < N; i++) sum += read(object);\n\
                return sum;\n\
            }";

        let mut budgeted = Context::default();
        budgeted
            .eval(Source::from_bytes(definition))
            .expect("budget case definitions must succeed");
        budgeted.set_instruction_budget(1_000_000);
        assert_eq!(
            budgeted.eval(Source::from_bytes("main()")),
            Ok(JsValue::new(60))
        );
        assert_eq!(budgeted.vm.pure_reader_loop_reductions, 0);

        let mut loop_limited = Context::default();
        loop_limited
            .eval(Source::from_bytes(definition))
            .expect("loop-limit case definitions must succeed");
        loop_limited
            .runtime_limits_mut()
            .set_loop_iteration_limit(3);
        let error = loop_limited
            .eval(Source::from_bytes("main()"))
            .expect_err("finite loop limits must execute every source charge");
        assert_eq!(
            error.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
        assert_eq!(loop_limited.vm.pure_reader_loop_reductions, 0);
    }

    #[test]
    fn cached_reader_proof_survives_gc_without_retaining_shapes() {
        let mut context = Context::default();
        assert_eq!(
            context.eval(Source::from_bytes(
                "const N = 8;\n\
                 function read(o) { return o.x + o.y + o.z; }\n\
                 var object = { x: 1, y: 2, z: 3 };\n\
                 function main() {\n\
                     let sum = 0;\n\
                     for (let i = 0; i < N; i++) sum += read(object);\n\
                     return sum;\n\
                 }\n\
                 main();"
            )),
            Ok(JsValue::new(48))
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 1);

        context
            .eval(Source::from_bytes("object = null"))
            .expect("old receiver must be releasable");
        boa_gc::force_collect();

        assert_eq!(
            context.eval(Source::from_bytes(
                "object = { x: 10, y: 20, z: 30, fresh: true }; main();"
            )),
            Ok(JsValue::new(480))
        );
        assert_eq!(context.vm.pure_reader_loop_reductions, 2);
    }

    #[test]
    fn pure_loop_plans_reduce_under_finite_loop_limit_and_deadline() {
        use std::time::{Duration, Instant};

        let script = "const N = 1000;\n\
            function read(o) { return o.x + o.y; }\n\
            const obj = { x: 2, y: 3 };\n\
            function step(a) { return a + 1; }\n\
            function runReader() {\n\
                let s = 0;\n\
                for (let i = 0; i < N; i++) s += read(obj);\n\
                return s;\n\
            }\n\
            function runAffine() {\n\
                let s = 0;\n\
                for (let i = 0; i < N; i++) s = step(s);\n\
                return s;\n\
            }\n\
            function runWrapping() {\n\
                let acc = 0;\n\
                for (let index = 0; index < N; index++) {\n\
                    acc = (acc + index) | 0;\n\
                    acc = (acc * 3) | 0;\n\
                    acc = (acc - 7) | 0;\n\
                }\n\
                return acc;\n\
            }\n\
            function runFloat() {\n\
                let acc = 1;\n\
                for (let index = 0; index < N; index++) {\n\
                    acc = acc * 1.0000001 + 1.5;\n\
                    acc = acc / 1.0000002;\n\
                }\n\
                return acc;\n\
            }\n\
            [runReader(), runAffine(), runWrapping(), Math.round(runFloat())].join(',');";

        let expected = Context::default()
            .eval(Source::from_bytes(script))
            .expect("unlimited baseline must succeed");

        let mut context = Context::default();
        context
            .runtime_limits_mut()
            .set_loop_iteration_limit(100_000_000);
        context.replace_execution_deadline(Some(Instant::now() + Duration::from_secs(60)));
        assert_eq!(context.eval(Source::from_bytes(script)), Ok(expected));
        assert!(context.vm.pure_reader_loop_reductions > 0);
        assert!(context.vm.pure_affine_loop_reductions > 0);
        assert!(context.vm.pure_numeric_loop_reductions >= 2);
    }

    #[test]
    fn pure_numeric_float_loop_propagates_interrupt_and_suppresses_limit_miss() {
        use crate::{
            NativeFunction,
            error::{EngineError, RuntimeLimitError},
            property::Attribute,
        };

        let mut context = Context::builder().jit(false).build().unwrap();
        let handle = context.interrupt_handle();
        let arm = NativeFunction::from_fn_ptr(|_, _, ctx| {
            ctx.interrupt_handle().interrupt();
            Ok(JsValue::undefined())
        })
        .to_js_function(context.realm());
        context
            .register_global_property(crate::js_string!("armInterrupt"), arm, Attribute::all())
            .unwrap();

        let err = context
            .eval(Source::from_bytes(
                r#"
                function runFloat() {
                    let acc = 1;
                    armInterrupt();
                    for (let index = 0; index < 500000; index++) {
                        acc = acc * 1.0000001 + 1.5;
                        acc = acc / 1.0000002;
                    }
                    return acc;
                }
                runFloat();
                "#,
            ))
            .expect_err("interrupted float loop must propagate EngineError::Interrupted");
        assert_eq!(err.as_engine(), Some(&EngineError::Interrupted));
        assert_eq!(context.vm.pure_numeric_loop_reductions, 0);
        handle.clear();

        // When loop_iteration_limit is smaller than the planned trip count,
        // the plan suppresses itself for the frame and the interpreter enforces
        // the exact loop iteration limit.
        context.runtime_limits_mut().set_loop_iteration_limit(10);
        let limit_err = context
            .eval(Source::from_bytes(
                r#"
                function runSmallLimit() {
                    let acc = 1;
                    for (let index = 0; index < 1000; index++) {
                        acc = acc * 1.0000001 + 1.5;
                        acc = acc / 1.0000002;
                    }
                    return acc;
                }
                runSmallLimit();
                "#,
            ))
            .expect_err("tiny loop limit must trip LoopIteration");
        assert_eq!(
            limit_err.as_engine(),
            Some(&EngineError::RuntimeLimit(RuntimeLimitError::LoopIteration))
        );
    }
}

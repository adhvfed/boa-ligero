//! Entry guards for straight-line counted loops over dense arrays.

use cranelift_codegen::ir::condcodes::IntCC;

use super::{
    Binary, CalleeStep, Kind, MAX_REGISTERS, Site, Source, Step, Target,
    analysis::{Held, InlinedCall, Layout, State},
};

/// The initial value of one affine expression.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Base {
    Zero,
    Register(u8),
    Input(u8),
    MutableProp(u8),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Affine {
    pub(super) base: Base,
    /// Optional loop-invariant second term (`shift_sign` is `+1`, `-1`, or `0`).
    pub(super) shift: Base,
    pub(super) shift_sign: i8,
    pub(super) offset: i64,
}

impl Affine {
    fn constant(value: i64) -> Self {
        Self {
            base: Base::Zero,
            shift: Base::Zero,
            shift_sign: 0,
            offset: value,
        }
    }

    fn of_base(base: Base) -> Self {
        Self {
            base,
            shift: Base::Zero,
            shift_sign: 0,
            offset: 0,
        }
    }

    const fn is_constant(self) -> bool {
        matches!(self.base, Base::Zero) && matches!(self.shift, Base::Zero)
    }

    fn add(self, offset: i64) -> Self {
        Self {
            offset: self.offset + offset,
            ..self
        }
    }
}

/// The smallest and largest values of several expressions with the same base
/// and stride. Expressions before the exit test also run on the final visit.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) base: Base,
    pub(super) shift: Base,
    pub(super) shift_sign: i8,
    pub(super) stride: i64,
    pub(super) min_offset: i64,
    pub(super) max_offset: i64,
    pub(super) before_test: bool,
    pub(super) array: Option<usize>,
}

pub(super) struct Fill {
    pub(super) array: usize,
    pub(super) key: Affine,
    pub(super) stride: i64,
    pub(super) value: i32,
}

pub(super) struct CopyLoop {
    pub(super) src_array: usize,
    pub(super) src_key: Affine,
    pub(super) dst_array: usize,
    pub(super) dst_key: Affine,
    pub(super) stride: i64,
}

/// A contiguous integer reduction. An explicit int32 conversion allows
/// modular arithmetic. Ordinary addition must preserve every Number sum.
pub(super) struct IntegerSum {
    pub(super) helper: super::SumRange,
    pub(super) array: usize,
    pub(super) index: u8,
    pub(super) accumulator: u8,
    pub(super) mode: SumMode,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SumMode {
    Wrapping,
    ExactInt,
    ExactDouble,
}

impl SumMode {
    pub(super) fn accumulator_kind(self) -> Kind {
        match self {
            Self::Wrapping | Self::ExactInt => Kind::Int,
            Self::ExactDouble => Kind::Double,
        }
    }
}

impl IntegerSum {
    /// Check the data flow in execution order, including a rotated latch.
    /// Bounds analysis has already proved a single path with one exit.
    fn detect(
        layout: &Layout,
        operations: impl Iterator<Item = Option<Operation>>,
    ) -> Option<Self> {
        let mut ops = operations
            .map(|op| op.expect("bounds analysis validated the entire loop"))
            .filter(|op| !matches!(op.step, Step::Jump));
        let header = ops.next()?;
        let Step::Compare(index, limit, IntCC::SignedGreaterThanOrEqual) = header.step else {
            return None;
        };
        if !matches!(ops.next()?.step, Step::Iteration) {
            return None;
        }
        let mut load = ops.next()?;
        // A compound assignment snapshots its left operand before the load.
        let snapshot = if let Step::Move(dst, src) = load.step {
            load = ops.next()?;
            Some((dst, src))
        } else {
            None
        };
        let mut temps = 0;
        let hoisted = if let Step::Hoisted(dst, _) = load.step {
            temps |= super::bit(dst);
            load = ops.next()?;
            Some(dst)
        } else {
            None
        };
        let Step::Load(element, object, key, false) = load.step else {
            return None;
        };
        if key != index || hoisted.is_some_and(|dst| dst != object) {
            return None;
        }
        let (array, _) = layout.element_of(&load.state, object);
        temps |= super::bit(element);
        let add = ops.next()?;
        let Step::Binary(sum, lhs, rhs, Binary::Add) = add.step else {
            return None;
        };
        let operand = if rhs == element {
            lhs
        } else if lhs == element {
            rhs
        } else {
            return None;
        };
        let accumulator = if let Some((saved, src)) = snapshot {
            if operand != saved || temps & super::bit(saved) != 0 {
                return None;
            }
            temps |= super::bit(saved);
            src
        } else {
            operand
        };
        temps |= super::bit(sum);
        let mode = if Self::assignment(&mut ops, sum, accumulator, &mut temps)? {
            SumMode::Wrapping
        } else {
            match add.written?.1 {
                Kind::Int => SumMode::ExactInt,
                Kind::Double => SumMode::ExactDouble,
                _ => return None,
            }
        };
        if !matches!(ops.next()?.step, Step::Update(dst, src, 1) if dst == index && src == index)
            || ops.next().is_some()
        {
            return None;
        }
        // No scratch write may change a loop input. The only carried values
        // are the index and the numeric accumulator, both present on entry.
        let mut inputs = super::bit(index) | super::bit(limit) | super::bit(accumulator);
        if hoisted.is_none() {
            inputs |= super::bit(object);
        }
        let held = header.state[usize::from(accumulator)]?;
        if temps & inputs != 0
            || index == accumulator
            || accumulator == limit
            || index == limit
            || held.partial
            || held.kind != mode.accumulator_kind()
        {
            return None;
        }
        let storage = layout.arrays[array].storage;
        let helper = if mode == SumMode::Wrapping {
            storage.sum_helper::<true>()?
        } else {
            storage.sum_helper::<false>()?
        };
        Some(Self {
            helper,
            array,
            index,
            accumulator,
            mode,
        })
    }

    /// Return whether the assigned sum was truncated on each trip.
    fn assignment(
        ops: &mut impl Iterator<Item = Operation>,
        sum: u8,
        accumulator: u8,
        temps: &mut u64,
    ) -> Option<bool> {
        let truncated = match ops.next()?.step {
            Step::Move(dst, src) if dst == accumulator && src == sum => return Some(false),
            Step::Int32(dst, src) if src == sum => dst,
            Step::Constant(zero, Kind::Int, 0) if zero != sum => {
                *temps |= super::bit(zero);
                let Step::Binary(dst, a, b, Binary::Or) = ops.next()?.step else {
                    return None;
                };
                if (a, b) != (sum, zero) && (a, b) != (zero, sum) {
                    return None;
                }
                dst
            }
            _ => return None,
        };
        if truncated != accumulator {
            *temps |= super::bit(truncated);
            if !matches!(ops.next()?.step, Step::Move(dst, src) if dst == accumulator && src == truncated)
            {
                return None;
            }
        }
        Some(true)
    }
}

/// Split-limb multiply-accumulate loop (`am3` / `am4` pattern):
/// `l = src[i] & ((1<<k)-1); h = src[i++] >> k; m = xh*l + h*xl;`
/// `L = xl*l + ((m & ((1<<k)-1)) << k) + dst[j] + c;`
/// `c = (L >> (2*k)) + (m >> k) + xh*h; dst[j++] = L & ((1<<(2*k))-1);`
pub(super) struct WideMac {
    pub(super) src_array: usize,
    pub(super) src_key: Affine,
    pub(super) src_stride: i64,
    pub(super) dst_array: usize,
    pub(super) dst_key: Affine,
    pub(super) dst_stride: i64,
    pub(super) xl: u8,
    pub(super) xh: u8,
    pub(super) carry: u8,
    pub(super) shift: u8,
    /// Modified affine induction variables `(reg, stride)` live at `header` or `exit`.
    pub(super) ivs: Vec<(u8, i64)>,
}

/// Induction-variable metadata for reconstructing exact iteration counts on
/// cold exits when `remaining` decrements are hoisted out of a guarded loop.
#[derive(Clone, Copy)]
pub(super) struct GuardedIv {
    pub(super) reg: u8,
    pub(super) stride: i64,
    pub(super) update_pos: usize,
    pub(super) iter_pos: usize,
    pub(super) rotation: usize,
    pub(super) count: usize,
}

#[derive(Clone, Copy)]
pub(super) struct LsrPointer {
    pub(super) array: usize,
    pub(super) init: Affine,
    pub(super) stride: i64,
}

#[derive(Clone, Copy)]
pub(super) struct LsrAccess {
    pub(super) pointer: usize,
    pub(super) offset_elems: i32,
}

pub(super) struct Bounds {
    /// Trip count = upper - lower + inclusive (when positive).
    pub(super) upper: Affine,
    pub(super) lower: Affine,
    pub(super) inclusive: bool,
    pub(super) spans: Vec<Span>,
    pub(super) proven: Vec<bool>,
    pub(super) fill: Option<Fill>,
    pub(super) copy: Option<CopyLoop>,
    pub(super) integer_sum: Option<IntegerSum>,
    pub(super) wide_mac: Option<WideMac>,
    pub(super) iv: Option<GuardedIv>,
    /// Encoded exit target index reached when the loop exits.
    pub(super) exit_target: Option<usize>,
    /// Registers written before the loop exit test.
    pub(super) before_test_writes: u64,
    /// True when every operation before the exit test is pure, integer-typed, and non-trapping.
    pub(super) before_test_pure: bool,
    /// Pointer-increment LSR pointers initialized in the guarded preheader and
    /// stepped by `stride * elem_size` on the loop backedge.
    pub(super) lsr_pointers: Vec<LsrPointer>,
    /// Per-op LSR access mapping aligned with `proven`.
    pub(super) lsr_accesses: Vec<Option<LsrAccess>>,
}

struct Candidate {
    expression: Affine,
    before_test: bool,
    array: Option<usize>,
}

struct Operation {
    step: Step,
    state: State,
    written: Option<(u8, Kind)>,
    next: Target,
    branch: Option<Target>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MacSym {
    Reg(u8),
    Const(i32),
    SrcElem,
    DstElem,
    SrcLo(i32),
    SrcHi(u8),
    MulRegSrcLo(u8, i32),
    MulRegSrcHi(u8, u8),
    Mid {
        xh: u8,
        xl: u8,
        shift: u8,
    },
    MidLo {
        xh: u8,
        xl: u8,
        shift: u8,
    },
    MidLoShifted {
        xh: u8,
        xl: u8,
        shift: u8,
    },
    MidHi {
        xh: u8,
        xl: u8,
        shift: u8,
    },
    LowAccum {
        xh: u8,
        xl: u8,
        shift: u8,
        has_dst: bool,
        carry: Option<u8>,
    },
    OutLimb {
        xh: u8,
        xl: u8,
        shift: u8,
        carry: u8,
    },
    /// Bit 0 = `LowAccum >> (2*k)`, bit 1 = `MidHi`, bit 2 = `MulRegSrcHi(xh, k)`.
    CarryTerm {
        xh: u8,
        xl: u8,
        shift: u8,
        carry: Option<u8>,
        mask: u8,
    },
}

impl Bounds {
    pub(super) fn for_site(
        site: &Site,
        layout: &Layout,
        header: usize,
        entry: usize,
        last: usize,
    ) -> Option<Self> {
        if site.operations[header..=last]
            .iter()
            .any(|op| matches!(op.branch, Some(Target::Inside(target)) if target < header))
        {
            return None;
        }
        let registers = Self::entry_registers(&layout.states[entry]?);
        let count = last - header + 1;
        let rotation = entry - header;
        let exit_count = site.exits.len();
        let relative = |target| match target {
            Target::Inside(index) if (header..=last).contains(&index) => {
                Target::Inside((index - header + count - rotation) % count)
            }
            Target::Outside(exit) => Target::Outside(exit),
            Target::Inside(index) => Target::Outside(exit_count + index),
        };
        // A `for` loop may jump to the comparison on its first visit and
        // back to the induction update thereafter. Prove it from the actual
        // entry by walking the comparison and body before the latch update.
        let operations = (0..count).map(|index| {
            let index = header + (index + rotation) % count;
            let op = &site.operations[index];
            if layout.is_outer_deopt(index) {
                return None;
            }
            let state = layout.states[index]?;
            let mut after = state;
            let written = layout.advance(op, &mut after);
            Some(Operation {
                step: op.step,
                state,
                written,
                next: relative(op.next),
                branch: op.branch.map(relative),
            })
        });
        let can_bulk = header == 0
            && entry == 0
            && last + 1 == site.operations.len()
            && exit_count == 1
            && site.exits[0].1 & site.written_registers() == 0;
        let header_live = site.operations[entry].live;
        let exit_live = |target_idx: usize| {
            if target_idx < exit_count {
                site.exits[target_idx].1
            } else {
                site.operations[target_idx - exit_count].live
            }
        };
        let allow_mut_prop_base = !site.operations[header..=last]
            .iter()
            .any(|op| matches!(op.step, Step::StoreNamed(..)));
        let mut bounds = Self::analyze(
            layout,
            0,
            registers,
            operations,
            can_bulk,
            allow_mut_prop_base,
            rotation,
            header_live,
            exit_live,
        )?;
        bounds.proven.rotate_right(rotation);
        bounds.lsr_accesses.rotate_right(rotation);
        Some(bounds)
    }

    fn entry_registers(state: &State) -> [Option<Affine>; MAX_REGISTERS] {
        std::array::from_fn(|index| match state[index] {
            Some(held) if held.kind == Kind::Int && !held.partial => {
                Some(Affine::of_base(Base::Register(index as u8)))
            }
            _ => None,
        })
    }

    pub(super) fn for_callee(
        call: &InlinedCall,
        header: usize,
        layout: &Layout,
    ) -> Option<(Self, usize)> {
        let ops = &call.plan.operations;
        if header == 0 || header >= ops.len() {
            return None;
        }
        let last = (header..ops.len()).find(|&index| ops[index].next == Some(header))?;
        Self::for_callee_rotated(call, header, header, last, layout).map(|bounds| (bounds, last))
    }

    /// Analyze a callee single-latch loop spanning `start..=last` whose entry/condition
    /// is at `entry` (`start <= entry <= last`). When `start < entry`, `start..entry` is
    /// the straight-line `for`-loop update block reached only by the backedge at `last`.
    pub(super) fn for_callee_rotated(
        call: &InlinedCall,
        start: usize,
        entry: usize,
        last: usize,
        layout: &Layout,
    ) -> Option<Self> {
        let ops = &call.plan.operations;
        if start == 0 || entry < start || last < entry || last >= ops.len() {
            return None;
        }
        if ops[last].next != Some(start) || ops[last].branch.is_some() {
            return None;
        }
        if ops[start..last]
            .iter()
            .any(|op| op.next == Some(start) || op.branch == Some(start))
            || ops[start..=last].iter().any(|op| {
                op.next
                    .into_iter()
                    .chain(op.branch)
                    .any(|target| target < start)
            })
            || ops[last + 1..].iter().any(|op| {
                op.next
                    .into_iter()
                    .chain(op.branch)
                    .any(|target| target <= last)
            })
        {
            return None;
        }
        let registers = Self::entry_registers(&call.states[entry]?);
        let head_len = last + 1 - entry;
        let len = last + 1 - start;
        let phys_of = |offset: usize| {
            if offset < head_len {
                entry + offset
            } else {
                start + (offset - head_len)
            }
        };
        let target = |index: usize| {
            if (entry..=last).contains(&index) {
                Target::Inside(index - entry)
            } else if (start..entry).contains(&index) {
                Target::Inside(head_len + (index - start))
            } else {
                Target::Outside(index)
            }
        };
        let operations = (0..len).map(|offset| {
            let index = phys_of(offset);
            let op = &ops[index];
            if call.cold_deopts[index] {
                return None;
            }
            let CalleeStep::Loop(step) = op.step else {
                return None;
            };
            if matches!(step, Step::Push(_) | Step::Pop(_) | Step::Call(_)) {
                return None;
            }
            let state = call.states[index]?;
            let mut acc = call.acc_states[index]?;
            let mut after = state;
            let written = layout.advance_callee(call, op, &mut after, &mut acc);
            Some(Operation {
                step,
                state,
                written,
                next: target(op.next?),
                branch: op.branch.map(target),
            })
        });
        let mut sole_exit: Option<usize> = None;
        let mut multi_exit = false;
        let mut loop_writes = 0_u64;
        for op in &ops[start..=last] {
            if let CalleeStep::Loop(step) = op.step {
                loop_writes |= step.effects().1;
            }
            for target_idx in op.next.into_iter().chain(op.branch) {
                if !(start..=last).contains(&target_idx) {
                    match sole_exit {
                        None => sole_exit = Some(target_idx),
                        Some(prev) if prev == target_idx => {}
                        Some(_) => multi_exit = true,
                    }
                }
            }
        }
        let can_bulk = !multi_exit
            && sole_exit.is_some_and(|exit_idx| (ops[exit_idx].live & loop_writes) == 0);
        let allow_mut_prop_base = !ops[start..=last]
            .iter()
            .any(|op| matches!(op.step, CalleeStep::Loop(Step::StoreNamed(..))));
        let header_live = ops[entry].live;
        let exit_live = |target_idx: usize| ops[target_idx].live;
        let mut bounds = Self::analyze(
            layout,
            call.code_index,
            registers,
            operations,
            can_bulk,
            allow_mut_prop_base,
            0,
            header_live,
            exit_live,
        )?;
        if start < entry {
            let mut phys_proven = vec![false; len];
            for (offset, p) in bounds.proven.into_iter().enumerate() {
                phys_proven[phys_of(offset) - start] = p;
            }
            bounds.proven = phys_proven;
            bounds.iv = None;
        }
        bounds.lsr_pointers.clear();
        bounds.lsr_accesses.clear();
        Some(bounds)
    }

    fn mac_half_shift(mask: i32) -> Option<u8> {
        if mask <= 0 {
            return None;
        }
        let next = (mask as u32).checked_add(1)?;
        if next.is_power_of_two() {
            let k = next.trailing_zeros() as u8;
            (1..=14).contains(&k).then_some(k)
        } else {
            None
        }
    }

    fn mac_binary(bin: Binary, lhs: MacSym, rhs: MacSym) -> Option<MacSym> {
        use MacSym as S;
        match bin {
            Binary::And => {
                let ((val, S::Const(c)) | (S::Const(c), val)) = (lhs, rhs) else {
                    return None;
                };
                match val {
                    S::SrcElem if Self::mac_half_shift(c).is_some() => Some(S::SrcLo(c)),
                    S::Mid { xh, xl, shift } if c == (1_i32 << shift) - 1 => {
                        Some(S::MidLo { xh, xl, shift })
                    }
                    S::LowAccum {
                        xh,
                        xl,
                        shift,
                        has_dst: true,
                        carry: Some(carry),
                    } if c == (1_i32 << (2 * shift)) - 1 => Some(S::OutLimb {
                        xh,
                        xl,
                        shift,
                        carry,
                    }),
                    _ => None,
                }
            }
            Binary::ShiftRight => {
                let S::Const(s) = rhs else {
                    return None;
                };
                match lhs {
                    S::SrcElem if (1..=14).contains(&s) => Some(S::SrcHi(s as u8)),
                    S::Mid { xh, xl, shift } if s == i32::from(shift) => {
                        Some(S::MidHi { xh, xl, shift })
                    }
                    S::LowAccum {
                        xh,
                        xl,
                        shift,
                        has_dst: true,
                        carry: Some(carry),
                    } if s == i32::from(2 * shift) => Some(S::CarryTerm {
                        xh,
                        xl,
                        shift,
                        carry: Some(carry),
                        mask: 0b001,
                    }),
                    _ => None,
                }
            }
            Binary::ShiftLeft => match (lhs, rhs) {
                (S::MidLo { xh, xl, shift }, S::Const(s)) if s == i32::from(shift) => {
                    Some(S::MidLoShifted { xh, xl, shift })
                }
                _ => None,
            },
            Binary::Mul => match (lhs, rhs) {
                (S::Reg(r), S::SrcLo(m)) | (S::SrcLo(m), S::Reg(r)) => Some(S::MulRegSrcLo(r, m)),
                (S::Reg(r), S::SrcHi(k)) | (S::SrcHi(k), S::Reg(r)) => Some(S::MulRegSrcHi(r, k)),
                _ => None,
            },
            Binary::Add => {
                let lift = |sym: S| match sym {
                    S::MidHi { xh, xl, shift } => S::CarryTerm {
                        xh,
                        xl,
                        shift,
                        carry: None,
                        mask: 0b010,
                    },
                    other => other,
                };
                match (lift(lhs), lift(rhs)) {
                    (S::MulRegSrcLo(xh, m), S::MulRegSrcHi(xl, k))
                    | (S::MulRegSrcHi(xl, k), S::MulRegSrcLo(xh, m))
                        if m == (1_i32 << k) - 1 =>
                    {
                        Some(S::Mid { xh, xl, shift: k })
                    }
                    (S::MulRegSrcLo(xl2, m), S::MidLoShifted { xh, xl, shift })
                    | (S::MidLoShifted { xh, xl, shift }, S::MulRegSrcLo(xl2, m))
                        if xl2 == xl && m == (1_i32 << shift) - 1 =>
                    {
                        Some(S::LowAccum {
                            xh,
                            xl,
                            shift,
                            has_dst: false,
                            carry: None,
                        })
                    }
                    (
                        S::LowAccum {
                            xh,
                            xl,
                            shift,
                            has_dst: false,
                            carry,
                        },
                        S::DstElem,
                    )
                    | (
                        S::DstElem,
                        S::LowAccum {
                            xh,
                            xl,
                            shift,
                            has_dst: false,
                            carry,
                        },
                    ) => Some(S::LowAccum {
                        xh,
                        xl,
                        shift,
                        has_dst: true,
                        carry,
                    }),
                    (
                        S::LowAccum {
                            xh,
                            xl,
                            shift,
                            has_dst,
                            carry: None,
                        },
                        S::Reg(c),
                    )
                    | (
                        S::Reg(c),
                        S::LowAccum {
                            xh,
                            xl,
                            shift,
                            has_dst,
                            carry: None,
                        },
                    ) => Some(S::LowAccum {
                        xh,
                        xl,
                        shift,
                        has_dst,
                        carry: Some(c),
                    }),
                    (
                        S::CarryTerm {
                            xh,
                            xl,
                            shift,
                            carry: c1,
                            mask: m1,
                        },
                        S::CarryTerm {
                            xh: xh2,
                            xl: xl2,
                            shift: s2,
                            carry: c2,
                            mask: m2,
                        },
                    ) if xh == xh2
                        && xl == xl2
                        && shift == s2
                        && (m1 & m2) == 0
                        && (c1.is_none() || c2.is_none() || c1 == c2) =>
                    {
                        Some(S::CarryTerm {
                            xh,
                            xl,
                            shift,
                            carry: c1.or(c2),
                            mask: m1 | m2,
                        })
                    }
                    (
                        S::CarryTerm {
                            xh,
                            xl,
                            shift,
                            carry,
                            mask,
                        },
                        S::MulRegSrcHi(xh2, k),
                    )
                    | (
                        S::MulRegSrcHi(xh2, k),
                        S::CarryTerm {
                            xh,
                            xl,
                            shift,
                            carry,
                            mask,
                        },
                    ) if xh == xh2 && shift == k && (mask & 0b100) == 0 => Some(S::CarryTerm {
                        xh,
                        xl,
                        shift,
                        carry,
                        mask: mask | 0b100,
                    }),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "loop bounds analysis receives site/callee metadata directly"
    )]
    fn analyze(
        layout: &Layout,
        code: u16,
        mut registers: [Option<Affine>; MAX_REGISTERS],
        operations: impl ExactSizeIterator<Item = Option<Operation>> + Clone,
        mut can_bulk: bool,
        allow_mut_prop_base: bool,
        rotation: usize,
        header_live: u64,
        exit_live_fn: impl Fn(usize) -> u64,
    ) -> Option<Self> {
        let mut test = None;
        let mut exit_target = None;
        let mut before_test_writes = 0_u64;
        let mut before_test_pure = true;
        let mut iteration = None;
        let mut fill = None;
        let mut copy_load: Option<(u8, usize, Affine)> = None;
        let mut copy_reg: Option<u8> = None;
        let mut copy = None;
        let mut arithmetic = Vec::new();
        // Bulk dense writes and limb scans assume full-width lanes, array
        // identity alias checks and no conversion on store.
        let typed_writes = layout.writes_typed_array();
        can_bulk &= !typed_writes;
        let mut can_mac = rotation == 0 && !typed_writes;
        let mut mac_sym: [Option<MacSym>; MAX_REGISTERS] = std::array::from_fn(|index| {
            registers[index]
                .is_some()
                .then_some(MacSym::Reg(index as u8))
        });
        let mut mac_src: Option<(usize, Affine)> = None;
        let mut mac_dst: Option<(usize, Affine)> = None;
        let mut mac_store: Option<(usize, Affine, u8, u8, u8, u8)> = None;
        let count = operations.len();
        let mut candidates = Vec::with_capacity(count);
        let mut write_counts = [0_u16; MAX_REGISTERS];
        let mut write_pos = [0_usize; MAX_REGISTERS];
        for (index, op) in operations.clone().enumerate() {
            let Operation {
                step,
                state,
                written,
                next,
                branch,
            } = op?;
            if matches!(
                step,
                Step::Push(_) | Step::Pop(_) | Step::Call(_) | Step::ColdDeopt
            ) {
                return None;
            }
            let read = |register: u8| {
                (state[usize::from(register)]?.kind == Kind::Int)
                    .then_some(registers[usize::from(register)])
                    .flatten()
            };
            let read_sym = |register: u8| {
                (state[usize::from(register)]?.kind == Kind::Int)
                    .then_some(mac_sym[usize::from(register)])
                    .flatten()
            };
            let before_test = test.is_none();

            // One path returns to the header. The only exit is a numeric
            // comparison before the iteration marker and all array accesses.
            if index + 1 == count {
                if next != Target::Inside(0) {
                    return None;
                }
            } else if next != Target::Inside(index + 1) {
                return None;
            }
            if let Some(branch) = branch {
                let Step::Compare(lhs, rhs, condition) = step else {
                    return None;
                };
                let Target::Outside(target_idx) = branch else {
                    return None;
                };
                if !before_test {
                    return None;
                }
                test = Some((read(lhs)?, read(rhs)?, condition));
                exit_target = Some(target_idx);
            }
            if matches!(step, Step::Iteration)
                && (before_test || iteration.replace(index).is_some())
            {
                return None;
            }

            let value = match (step, written) {
                (Step::Constant(_, Kind::Int, bits), _) => {
                    Some(Affine::constant(i64::from(bits as i32)))
                }
                (Step::Move(_, src) | Step::Int32(_, src), _) => read(src),
                (Step::Update(_, src, delta), Some((_, Kind::Int))) => {
                    read(src).map(|value| value.add(i64::from(delta)))
                }
                (Step::Binary(_, lhs, rhs, Binary::Add | Binary::Sub), Some((_, Kind::Int))) => {
                    let is_add = matches!(step, Step::Binary(_, _, _, Binary::Add));
                    read(lhs).zip(read(rhs)).and_then(|(a, b)| {
                        if b.is_constant() {
                            Some(a.add(if is_add { b.offset } else { -b.offset }))
                        } else if a.is_constant() {
                            if is_add {
                                Some(b.add(a.offset))
                            } else if b.shift == Base::Zero {
                                Some(Affine {
                                    base: Base::Zero,
                                    shift: b.base,
                                    shift_sign: -1,
                                    offset: a.offset - b.offset,
                                })
                            } else {
                                None
                            }
                        } else if a.shift == Base::Zero && b.shift == Base::Zero {
                            Some(Affine {
                                base: a.base,
                                shift: b.base,
                                shift_sign: if is_add { 1 } else { -1 },
                                offset: if is_add {
                                    a.offset + b.offset
                                } else {
                                    a.offset - b.offset
                                },
                            })
                        } else {
                            None
                        }
                    })
                }
                (Step::Hoisted(_, source), Some((_, Kind::Int))) => layout
                    .invariant_input(source)
                    .map(|index| Affine::of_base(Base::Input(index as u8))),
                (Step::Named(_, object, ic, length), Some((_, Kind::Int))) => {
                    let Kind::Object(object) = state[usize::from(object)]?.kind else {
                        return None;
                    };
                    if length {
                        Some(Affine::of_base(Base::Input(layout.find(Source::Named {
                            object,
                            code,
                            ic,
                            length,
                        })
                            as u8)))
                    } else if let Some(mp) = layout.mutable_prop_of(object, code, ic) {
                        allow_mut_prop_base.then(|| Affine::of_base(Base::MutableProp(mp)))
                    } else {
                        Some(Affine::of_base(Base::Input(layout.find(Source::Named {
                            object,
                            code,
                            ic,
                            length,
                        })
                            as u8)))
                    }
                }
                _ => None,
            };

            if can_bulk {
                match step {
                    Step::Constant(_, Kind::Int, _)
                    | Step::Compare(..)
                    | Step::Hoisted(..)
                    | Step::Iteration
                    | Step::Jump => {}
                    Step::Named(_, object, ic, length) => {
                        if !length
                            && !allow_mut_prop_base
                            && let Some(Held {
                                kind: Kind::Object(obj_input),
                                ..
                            }) = state[usize::from(object)]
                            && layout.mutable_prop_of(obj_input, code, ic).is_some()
                        {
                            can_bulk = false;
                        }
                    }
                    Step::Move(dst, src) => {
                        if copy_reg == Some(src) {
                            copy_reg = Some(dst);
                        } else if copy_reg == Some(dst) {
                            copy_reg = None;
                        }
                    }
                    Step::Update(..) | Step::Binary(_, _, _, Binary::Add | Binary::Sub) => {
                        arithmetic.push(index);
                    }
                    Step::Load(dst, object, key, _) if copy_load.is_none() && fill.is_none() => {
                        let array = layout.element_of(&state, object).0;
                        if layout.arrays[array].has_native_lanes()
                            && let Some(key) = read(key)
                        {
                            copy_load = Some((dst, array, key));
                            copy_reg = Some(dst);
                        } else {
                            can_bulk = false;
                        }
                    }
                    Step::Store(object, key, val) if fill.is_none() && copy.is_none() => {
                        let dst_array = layout.element_of(&state, object).0;
                        if let Some((_, src_array, src_key)) = copy_load
                            && copy_reg == Some(val)
                            && let Some(dst_key) = read(key)
                        {
                            copy = Some((src_array, src_key, dst_array, dst_key));
                        } else if copy_load.is_none()
                            && let Some((key, val)) = read(key).zip(read(val))
                            && val.is_constant()
                        {
                            fill = Some((dst_array, key, val.offset as i32));
                        } else {
                            can_bulk = false;
                        }
                    }
                    _ => can_bulk = false,
                }
                if let Some((dst, _)) = written
                    && !matches!(step, Step::Move(..) | Step::Load(..))
                    && copy_reg == Some(dst)
                {
                    copy_reg = None;
                }
            }

            let mac_value = if can_mac {
                match step {
                    Step::Constant(_, Kind::Int, bits) => Some(MacSym::Const(bits as i32)),
                    Step::Move(_, src) | Step::Int32(_, src) => read_sym(src),
                    Step::Update(..) | Step::Compare(..) | Step::Iteration | Step::Jump => None,
                    Step::Binary(_, lhs, rhs, bin)
                        if written.is_some_and(|(_, k)| k == Kind::Int) =>
                    {
                        read_sym(lhs)
                            .zip(read_sym(rhs))
                            .and_then(|(a, b)| Self::mac_binary(bin, a, b))
                    }
                    Step::Load(_, object, key, _) => {
                        let (array, elem) = layout.element_of(&state, object);
                        if !layout.arrays[array].has_native_lanes()
                            || elem != Kind::Int
                            || written.is_none_or(|(_, k)| k != Kind::Int)
                        {
                            can_mac = false;
                            None
                        } else if let Some(key_expr) = read(key) {
                            if mac_src.is_none() || mac_src == Some((array, key_expr)) {
                                mac_src = Some((array, key_expr));
                                Some(MacSym::SrcElem)
                            } else if mac_dst.is_none() || mac_dst == Some((array, key_expr)) {
                                mac_dst = Some((array, key_expr));
                                Some(MacSym::DstElem)
                            } else {
                                can_mac = false;
                                None
                            }
                        } else {
                            can_mac = false;
                            None
                        }
                    }
                    Step::Store(object, key, val) => {
                        let (array, elem) = layout.element_of(&state, object);
                        if mac_store.is_some() || elem != Kind::Int {
                            can_mac = false;
                        } else if let (
                            Some(key_expr),
                            Some(MacSym::OutLimb {
                                xh,
                                xl,
                                shift,
                                carry,
                            }),
                        ) = (read(key), read_sym(val))
                        {
                            mac_store = Some((array, key_expr, xh, xl, shift, carry));
                        } else {
                            can_mac = false;
                        }
                        None
                    }
                    _ => {
                        can_mac = false;
                        None
                    }
                }
            } else {
                None
            };

            let candidate = match step {
                Step::Load(_, object, key, _) | Step::Store(object, key, _) => {
                    iteration?;
                    let array = layout.element_of(&state, object).0;
                    if layout.arrays[array].is_boxed() {
                        None
                    } else {
                        read(key).map(|expression| Candidate {
                            expression,
                            before_test: false,
                            array: Some(array),
                        })
                    }
                }
                Step::Update(..) | Step::Binary(_, _, _, Binary::Add | Binary::Sub) => {
                    value.map(|expression| Candidate {
                        expression,
                        before_test,
                        array: None,
                    })
                }
                _ => None,
            };
            candidates.push(candidate);
            if before_test {
                before_test_pure &= match step {
                    Step::Constant(..)
                    | Step::Move(..)
                    | Step::Hoisted(..)
                    | Step::Named(..)
                    | Step::Compare(..)
                    | Step::Jump => true,
                    Step::Update(..) | Step::Binary(_, _, _, Binary::Add | Binary::Sub) => {
                        value.is_some()
                    }
                    _ => false,
                };
            }
            if let Some((dst, kind)) = written {
                let d = usize::from(dst);
                write_counts[d] = write_counts[d].saturating_add(1);
                write_pos[d] = index;
                if before_test {
                    before_test_writes |= super::bit(dst);
                }
                registers[d] = (kind == Kind::Int).then_some(value).flatten();
                mac_sym[d] = (kind == Kind::Int).then_some(mac_value).flatten();
            }
        }
        let iter_pos = iteration?;
        let base_stride = |base: Base| match base {
            Base::Register(reg) => registers[usize::from(reg)]
                .filter(|value| {
                    value.base == base
                        && value.shift == Base::Zero
                        && (-1..=1).contains(&value.offset)
                })
                .map(|value| value.offset),
            _ => Some(0),
        };
        let expr_stride = |expr: Affine| -> Option<i64> {
            let s_base = base_stride(expr.base)?;
            let s_shift = if expr.shift == Base::Zero {
                0
            } else {
                base_stride(expr.shift)? * i64::from(expr.shift_sign)
            };
            match (s_base, s_shift) {
                (s, 0) | (0, s) => Some(s),
                _ => None,
            }
        };
        let (lhs, rhs, condition) = test?;
        let (lhs_stride, rhs_stride) = (expr_stride(lhs)?, expr_stride(rhs)?);
        let (upper, lower, inclusive, iv_expr, iv_stride) =
            match (condition, lhs_stride, rhs_stride) {
                (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan, 1, 0) => {
                    (rhs, lhs, condition == IntCC::SignedGreaterThan, lhs, 1_i64)
                }
                (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan, 0, -1) => {
                    (rhs, lhs, condition == IntCC::SignedGreaterThan, rhs, -1_i64)
                }
                (IntCC::SignedLessThanOrEqual | IntCC::SignedLessThan, -1, 0) => {
                    (lhs, rhs, condition == IntCC::SignedLessThan, lhs, -1_i64)
                }
                (IntCC::SignedLessThanOrEqual | IntCC::SignedLessThan, 0, 1) => {
                    (lhs, rhs, condition == IntCC::SignedLessThan, rhs, 1_i64)
                }
                _ => return None,
            };
        let iv = match iv_expr.base {
            Base::Register(reg)
                if iv_expr.shift == Base::Zero && write_counts[usize::from(reg)] == 1 =>
            {
                Some(GuardedIv {
                    reg,
                    stride: iv_stride,
                    update_pos: write_pos[usize::from(reg)],
                    iter_pos,
                    rotation,
                    count,
                })
            }
            _ => None,
        };

        let mut spans: Vec<Span> = Vec::new();
        let mut proven = vec![false; candidates.len()];
        let mut lsr_pointers: Vec<LsrPointer> = Vec::new();
        let mut lsr_accesses: Vec<Option<LsrAccess>> = vec![None; candidates.len()];
        let mut access_count = 0;
        for (index, candidate) in candidates.into_iter().enumerate() {
            let Some(Candidate {
                expression,
                before_test,
                array,
            }) = candidate
            else {
                continue;
            };
            let Some(stride) = expr_stride(expression) else {
                continue;
            };
            let Affine {
                base,
                shift,
                shift_sign,
                offset,
            } = expression;
            if let Some(span) = spans.iter_mut().find(|span| {
                span.base == base
                    && span.shift == shift
                    && span.shift_sign == shift_sign
                    && span.before_test == before_test
                    && span.array == array
            }) {
                span.min_offset = span.min_offset.min(offset);
                span.max_offset = span.max_offset.max(offset);
            } else {
                spans.push(Span {
                    base,
                    shift,
                    shift_sign,
                    stride,
                    min_offset: offset,
                    max_offset: offset,
                    before_test,
                    array,
                });
            }
            proven[index] = true;
            if let Some(arr) = array {
                access_count += 1;
                if code == 0
                    && stride != 0
                    && !layout.arrays[arr].is_boxed()
                    && !layout.arrays[arr].is_typed()
                {
                    if let Some((ptr_idx, existing)) =
                        lsr_pointers.iter().enumerate().find(|(_, p)| {
                            p.array == arr
                                && p.stride == stride
                                && p.init.base == base
                                && p.init.shift == shift
                                && p.init.shift_sign == shift_sign
                                && (offset - p.init.offset).abs() <= 16
                        })
                    {
                        lsr_accesses[index] = Some(LsrAccess {
                            pointer: ptr_idx,
                            offset_elems: (offset - existing.init.offset) as i32,
                        });
                    } else if lsr_pointers.len() < 8 {
                        let ptr_idx = lsr_pointers.len();
                        lsr_pointers.push(LsrPointer {
                            array: arr,
                            init: expression,
                            stride,
                        });
                        lsr_accesses[index] = Some(LsrAccess {
                            pointer: ptr_idx,
                            offset_elems: 0,
                        });
                    }
                }
            }
        }
        let arrays: Vec<_> = spans
            .iter()
            .filter(|span| span.array.is_some())
            .copied()
            .collect();
        spans.retain(|span| {
            span.array.is_some()
                || !arrays.iter().any(|array| {
                    // A dense index is at most i32::MAX - 1. Conservatively
                    // allow one extra increment to reach the final header.
                    let end = i64::from(span.before_test) * span.stride;
                    array.base == span.base
                        && array.shift == span.shift
                        && array.shift_sign == span.shift_sign
                        && span.min_offset + end.min(0) >= array.min_offset + i64::from(i32::MIN)
                        && span.max_offset + end.max(0) <= array.max_offset + 1
                })
        });
        let all_arith_proven = arithmetic.iter().all(|&index| proven[index]);
        let fill = fill.and_then(|(array, key, value)| {
            let stride = expr_stride(key)?;
            (can_bulk && stride != 0 && all_arith_proven).then_some(Fill {
                array,
                key,
                stride,
                value,
            })
        });
        let copy = copy.and_then(|(src_array, src_key, dst_array, dst_key)| {
            let src_stride = expr_stride(src_key)?;
            let dst_stride = expr_stride(dst_key)?;
            (can_bulk && src_stride != 0 && src_stride == dst_stride && all_arith_proven).then_some(
                CopyLoop {
                    src_array,
                    src_key,
                    dst_array,
                    dst_key,
                    stride: src_stride,
                },
            )
        });
        let wide_mac = (can_mac && before_test_pure).then_some(()).and_then(|()| {
            let exit_live = exit_live_fn(exit_target?);
            if (before_test_writes & exit_live) != 0 {
                return None;
            }
            let (src_array, src_key) = mac_src?;
            let (dst_array, dst_key) = mac_dst?;
            let (store_array, store_key, xh, xl, shift, carry) = mac_store?;
            if store_array != dst_array || store_key != dst_key {
                return None;
            }
            if carry == xl || carry == xh {
                return None;
            }
            if write_counts[usize::from(xl)] != 0
                || write_counts[usize::from(xh)] != 0
                || write_counts[usize::from(carry)] != 1
                || (before_test_writes & super::bit(carry)) != 0
            {
                return None;
            }
            if mac_sym[usize::from(carry)]
                != Some(MacSym::CarryTerm {
                    xh,
                    xl,
                    shift,
                    carry: Some(carry),
                    mask: 0b111,
                })
            {
                return None;
            }
            let src_stride = expr_stride(src_key)?;
            let dst_stride = expr_stride(dst_key)?;
            let live_any = header_live | exit_live;
            let mut ivs = Vec::new();
            for reg in 0..MAX_REGISTERS {
                if write_counts[reg] == 0 || reg == usize::from(carry) {
                    continue;
                }
                if (live_any & super::bit(reg)) == 0 {
                    continue;
                }
                if write_counts[reg] != 1 || !proven[write_pos[reg]] {
                    return None;
                }
                let stride = base_stride(Base::Register(reg as u8))?;
                if stride != 1 && stride != -1 {
                    return None;
                }
                ivs.push((reg as u8, stride));
            }
            Some(WideMac {
                src_array,
                src_key,
                src_stride,
                dst_array,
                dst_key,
                dst_stride,
                xl,
                xh,
                carry,
                shift,
                ivs,
            })
        });
        let integer_sum = (code == 0 && access_count == 1 && iv.is_some())
            .then(|| IntegerSum::detect(layout, operations))
            .flatten();
        (access_count >= 2 || fill.is_some() || copy.is_some() || integer_sum.is_some()).then_some(
            Self {
                upper,
                lower,
                inclusive,
                spans,
                proven,
                fill,
                copy,
                integer_sum,
                wide_mac,
                iv,
                exit_target,
                before_test_writes,
                before_test_pure,
                lsr_pointers,
                lsr_accesses,
            },
        )
    }
}

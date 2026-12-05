//! Entry guards for straight-line counted loops over dense arrays.

use cranelift_codegen::ir::condcodes::IntCC;

use super::{
    Binary, CalleeStep, Kind, MAX_REGISTERS, Site, Source, Step, Target,
    analysis::{InlinedCall, Layout, State},
};

/// The initial value of one affine expression.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Base {
    Zero,
    Register(u8),
    Input(u8),
}

#[derive(Clone, Copy)]
pub(super) struct Affine {
    pub(super) base: Base,
    pub(super) offset: i64,
}

impl Affine {
    fn constant(value: i64) -> Self {
        Self {
            base: Base::Zero,
            offset: value,
        }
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

pub(super) struct Bounds {
    /// Trip count = upper - lower + inclusive (when positive).
    pub(super) upper: Affine,
    pub(super) lower: Affine,
    pub(super) inclusive: bool,
    pub(super) spans: Vec<Span>,
    pub(super) proven: Vec<bool>,
    pub(super) fill: Option<Fill>,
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
        let relative = |target| match target {
            Target::Inside(index) if (header..=last).contains(&index) => {
                Target::Inside((index - header + count - rotation) % count)
            }
            _ => Target::Outside(0),
        };
        // A `for` loop may jump to the comparison on its first visit and
        // back to the induction update thereafter. Prove it from the actual
        // entry by walking the comparison and body before the latch update.
        let operations = (0..count).map(|index| {
            let index = header + (index + rotation) % count;
            let op = &site.operations[index];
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
        let can_fill = header == 0
            && entry == 0
            && last + 1 == site.operations.len()
            && site.exits.len() == 1
            && site.exits[0].1 & site.written_registers() == 0;
        let mut bounds = Self::analyze(layout, 0, registers, operations, can_fill)?;
        bounds.proven.rotate_right(rotation);
        Some(bounds)
    }

    fn entry_registers(state: &State) -> [Option<Affine>; MAX_REGISTERS] {
        std::array::from_fn(|index| match state[index] {
            Some(held) if held.kind == Kind::Int && !held.partial => Some(Affine {
                base: Base::Register(index as u8),
                offset: 0,
            }),
            _ => None,
        })
    }

    pub(super) fn for_callee(
        call: &InlinedCall,
        header: usize,
        layout: &Layout,
    ) -> Option<(Self, usize)> {
        // The prelude must fall through to the header. The region has one
        // latch, with no entrances from the tail after the latch.
        let ops = &call.plan.operations;
        if header == 0 || header >= ops.len() {
            return None;
        }
        let last = (header..ops.len()).find(|&index| ops[index].next == Some(header))?;
        if ops[header..=last]
            .iter()
            .any(|op| op.branch.is_some_and(|target| target < header))
            || ops[last + 1..].iter().any(|op| {
                op.next
                    .into_iter()
                    .chain(op.branch)
                    .any(|target| target <= last)
            })
        {
            return None;
        }
        let registers = Self::entry_registers(&call.states[header]?);
        let target = |index: usize| {
            if (header..=last).contains(&index) {
                Target::Inside(index - header)
            } else {
                Target::Outside(index)
            }
        };
        let operations = (header..last + 1).map(|index| {
            let op = &ops[index];
            let CalleeStep::Loop(step) = op.step else {
                return None;
            };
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
        Self::analyze(layout, call.code_index, registers, operations, false)
            .map(|bounds| (bounds, last))
    }

    fn analyze(
        layout: &Layout,
        code: u16,
        mut registers: [Option<Affine>; MAX_REGISTERS],
        operations: impl ExactSizeIterator<Item = Option<Operation>>,
        mut can_fill: bool,
    ) -> Option<Self> {
        let mut test = None;
        let mut iteration = None;
        let mut fill = None;
        let mut arithmetic = Vec::new();
        let count = operations.len();
        let mut candidates = Vec::with_capacity(count);
        for (index, op) in operations.enumerate() {
            let Operation {
                step,
                state,
                written,
                next,
                branch,
            } = op?;
            if matches!(step, Step::Push(_) | Step::Pop(_) | Step::Call(_)) {
                return None;
            }
            let read = |register: u8| {
                (state[usize::from(register)]?.kind == Kind::Int)
                    .then_some(registers[usize::from(register)])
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
                if !before_test || !matches!(branch, Target::Outside(_)) {
                    return None;
                }
                test = Some((read(lhs)?, read(rhs)?, condition));
            }
            if matches!(step, Step::Iteration)
                && (before_test || iteration.replace(index).is_some())
            {
                return None;
            }

            let value = match (step, written) {
                (Step::Constant(_, Kind::Int, bits), _) => {
                    Some(Affine::constant(bits as i32 as i64))
                }
                (Step::Move(_, src) | Step::Int32(_, src), _) => read(src),
                (Step::Update(_, src, delta), Some((_, Kind::Int))) => {
                    read(src).map(|value| value.add(i64::from(delta)))
                }
                (Step::Binary(_, lhs, rhs, Binary::Add | Binary::Sub), Some((_, Kind::Int))) => {
                    read(lhs)
                        .zip(read(rhs))
                        .and_then(|(a, b)| match (step, a.base, b.base) {
                            (Step::Binary(_, _, _, Binary::Add), Base::Zero, _) => {
                                Some(b.add(a.offset))
                            }
                            (Step::Binary(_, _, _, Binary::Sub), _, Base::Zero) => {
                                Some(a.add(-b.offset))
                            }
                            (Step::Binary(_, _, _, Binary::Add), _, Base::Zero) => {
                                Some(a.add(b.offset))
                            }
                            _ => None,
                        })
                }
                (Step::Hoisted(_, source), Some((_, Kind::Int))) => Some(Affine {
                    base: Base::Input(layout.find(match source {
                        Source::Global { binding, ic, .. } => Source::Global { code, binding, ic },
                        _ => source,
                    }) as u8),
                    offset: 0,
                }),
                (Step::Named(_, object, ic, length), Some((_, Kind::Int))) => {
                    let Kind::Object(object) = state[usize::from(object)]?.kind else {
                        return None;
                    };
                    Some(Affine {
                        base: Base::Input(layout.find(Source::Named {
                            object,
                            code,
                            ic,
                            length,
                        }) as u8),
                        offset: 0,
                    })
                }
                _ => None,
            };

            if can_fill {
                match step {
                    Step::Constant(_, Kind::Int, _)
                    | Step::Move(..)
                    | Step::Compare(..)
                    | Step::Iteration
                    | Step::Jump => {}
                    Step::Update(..) | Step::Binary(_, _, _, Binary::Add | Binary::Sub) => {
                        arithmetic.push(index);
                    }
                    Step::Store(object, key, value) if fill.is_none() => {
                        let operands = read(key).zip(read(value));
                        if let Some((
                            key,
                            Affine {
                                base: Base::Zero,
                                offset,
                            },
                        )) = operands
                        {
                            fill = Some((layout.element_of(&state, object).0, key, offset as i32));
                        } else {
                            can_fill = false;
                        }
                    }
                    _ => can_fill = false,
                }
            }

            let candidate = match step {
                Step::Load(_, object, key, _) | Step::Store(object, key, _) => {
                    if iteration.is_none() {
                        return None;
                    }
                    read(key).map(|expression| Candidate {
                        expression,
                        before_test: false,
                        array: Some(layout.element_of(&state, object).0),
                    })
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
            if let Some((dst, kind)) = written {
                registers[usize::from(dst)] = (kind == Kind::Int).then_some(value).flatten();
            }
        }
        iteration?;
        let stride = |base| match base {
            Base::Register(reg) => registers[usize::from(reg)]
                .filter(|value| value.base == base && (-1..=1).contains(&value.offset))
                .map(|value| value.offset),
            _ => Some(0),
        };
        let (lhs, rhs, condition) = test?;
        let (upper, lower, inclusive) = match (condition, stride(lhs.base)?, stride(rhs.base)?) {
            (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan, 1, 0)
            | (IntCC::SignedGreaterThanOrEqual | IntCC::SignedGreaterThan, 0, -1) => {
                (rhs, lhs, condition == IntCC::SignedGreaterThan)
            }
            (IntCC::SignedLessThanOrEqual | IntCC::SignedLessThan, -1, 0)
            | (IntCC::SignedLessThanOrEqual | IntCC::SignedLessThan, 0, 1) => {
                (lhs, rhs, condition == IntCC::SignedLessThan)
            }
            _ => return None,
        };

        let mut spans: Vec<Span> = Vec::new();
        let mut proven = vec![false; candidates.len()];
        let mut access_count = 0;
        for (index, candidate) in candidates.into_iter().enumerate() {
            let Some(Candidate {
                expression: Affine { base, offset },
                before_test,
                array,
            }) = candidate
            else {
                continue;
            };
            let Some(stride) = stride(base) else {
                continue;
            };
            if let Some(span) = spans.iter_mut().find(|span| {
                span.base == base && span.before_test == before_test && span.array == array
            }) {
                span.min_offset = span.min_offset.min(offset);
                span.max_offset = span.max_offset.max(offset);
            } else {
                spans.push(Span {
                    base,
                    stride,
                    min_offset: offset,
                    max_offset: offset,
                    before_test,
                    array,
                });
            }
            proven[index] = true;
            access_count += usize::from(array.is_some());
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
                        && span.min_offset + end.min(0) >= array.min_offset + i64::from(i32::MIN)
                        && span.max_offset + end.max(0) <= array.max_offset + 1
                })
        });
        let fill = fill.and_then(|(array, key, value)| {
            let stride = stride(key.base)?;
            (can_fill && stride != 0 && arithmetic.iter().all(|&index| proven[index])).then_some(
                Fill {
                    array,
                    key,
                    stride,
                    value,
                },
            )
        });
        (access_count >= 2 || fill.is_some()).then_some(Self {
            upper,
            lower,
            inclusive,
            spans,
            proven,
            fill,
        })
    }
}

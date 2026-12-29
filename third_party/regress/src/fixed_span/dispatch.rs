//! Ordered first-character dispatch for alternatives with literal prefixes.
//! This is a range-only program. Captures have already been stripped and no
//! branch can match the empty string or consume a variable-width code point.

use super::*;

#[derive(Clone, Debug)]
pub(super) struct Dispatch {
    // Bit i denotes the ith alternative in regexp priority order. Several
    // alternatives can start with the same character, including prefixes.
    starts: [u32; 128],
    arms: Box<[Arm]>,
}

#[derive(Clone, Debug, Default)]
struct Arm {
    boundary: bool,
    prefix: Vec<u8>,
    tail: Tail,
    end_boundary: bool,
}

#[derive(Clone, Debug, Default)]
enum Tail {
    #[default]
    Empty,
    Run {
        atom: Atom,
        min: usize,
        max: usize,
    },
    Delimited {
        body: Atom,
        escape: u32,
        escaped: Atom,
        end: u32,
    },
}

impl Dispatch {
    pub(super) fn compile(re: &CompiledRegex, code: &[Insn]) -> Option<Box<Self>> {
        if code.len() > 192
            || !matches!(
                code.first(),
                Some(Insn::Alt { .. } | Insn::AltIfChar { .. } | Insn::AltIfCharPair { .. })
            )
        {
            return None;
        }
        let mut pending = Vec::new();
        pending.push((0, Arm::default()));
        let mut arms = Vec::new();
        let mut starts = [0u32; 128];
        // Bound expansion even with nested forks and shared continuations.
        let mut work = 512usize;
        while let Some((mut pc, mut arm)) = pending.pop() {
            loop {
                work = work.checked_sub(1)?;
                let insn = code.get(pc)?;
                match *insn {
                    Insn::Goal => break,
                    Insn::Jump { target } if target as usize > pc => {
                        pc = target as usize;
                        continue;
                    }
                    Insn::WordBoundary { invert: false } if !arm.end_boundary => {
                        if arm.prefix.is_empty() && matches!(arm.tail, Tail::Empty) {
                            arm.boundary = true;
                        } else {
                            arm.end_boundary = true;
                        }
                    }
                    _ if arm.end_boundary || !matches!(arm.tail, Tail::Empty) => return None,
                    Insn::Alt { secondary }
                    | Insn::AltIfChar { secondary, .. }
                    | Insn::AltIfCharPair { secondary, .. }
                        if secondary as usize > pc && arms.len() + pending.len() < 31 =>
                    {
                        // Guarded alternatives retain the original Char/CharPair
                        // instructions immediately after the fork.
                        pending.push((secondary as usize, arm.clone()));
                    }
                    Insn::CharPair(pair) => {
                        arm.prefix.push(u8::try_from(pair[0]).ok()?);
                        arm.prefix.push(u8::try_from(pair[1]).ok()?);
                        pc += 1;
                    }
                    Insn::Char(ch) => arm.prefix.push(u8::try_from(ch).ok()?),
                    Insn::EnterLoop(ref fields)
                        if fields.min_iters == 0
                            && fields.max_iters == usize::MAX
                            && fields.greedy =>
                    {
                        // (atom | escape escaped)* end is deterministic when
                        // neither the escape nor the delimiter matches atom.
                        let [
                            Insn::Alt { secondary },
                            atom,
                            Insn::Jump { target },
                            Insn::Char(escape),
                            escaped,
                            Insn::LoopAgain { begin },
                            Insn::Char(end),
                            ..,
                        ] = &code[pc + 1..]
                        else {
                            return None;
                        };
                        let body = Atom::from_insn(atom)?;
                        if *secondary as usize != pc + 4
                            || *target as usize != pc + 6
                            || *begin as usize != pc
                            || fields.exit as usize != pc + 7
                            || escape == end
                            || body.contains(re, *escape)
                            || body.contains(re, *end)
                        {
                            return None;
                        }
                        arm.tail = Tail::Delimited {
                            body,
                            escape: *escape,
                            escaped: Atom::from_insn(escaped)?,
                            end: *end,
                        };
                        pc += 7;
                    }
                    Insn::Loop1CharBody {
                        min_iters,
                        max_iters,
                        greedy: true,
                        ..
                    } => {
                        let atom = Atom::from_insn(code.get(pc + 1)?)?;
                        arm.tail = Tail::Run {
                            atom,
                            min: min_iters,
                            max: max_iters,
                        };
                        pc += 1;
                    }
                    _ => {
                        let atom = Atom::from_insn(insn)?;
                        let (min, max) = match code.get(pc + 1..)? {
                            [
                                Insn::Loop1CharBody {
                                    min_iters,
                                    max_iters,
                                    greedy: true,
                                    ..
                                },
                                body,
                                ..,
                            ] if same_atom(insn, body) => {
                                pc += 2;
                                (min_iters.saturating_add(1), max_iters.saturating_add(1))
                            }
                            _ => (1, 1),
                        };
                        arm.tail = Tail::Run { atom, min, max };
                    }
                }
                pc += 1;
            }
            let bit = 1u32.checked_shl(arms.len() as u32)?;
            if let Some(&ch) = arm.prefix.first() {
                *starts.get_mut(ch as usize)? |= bit;
            } else if let Tail::Run {
                atom: Atom::Ascii(bitmap),
                min: 1..,
                ..
            } = arm.tail
            {
                for (ch, mask) in starts.iter_mut().enumerate() {
                    if bitmap.contains(ch as u8) {
                        *mask |= bit;
                    }
                }
            } else {
                return None;
            }
            arms.push(arm);
        }
        Some(Box::new(Self {
            starts,
            arms: arms.into_boxed_slice(),
        }))
    }

    #[inline]
    pub(super) fn find<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        start: usize,
        anchored: bool,
    ) -> Option<Range> {
        let tail = text.get(start..)?;
        for (offset, &unit) in tail.iter().enumerate() {
            let first = unit.into() as usize;
            let mut mask = self.starts.get(first).copied().unwrap_or(0);
            while mask != 0 {
                let arm = &self.arms[mask.trailing_zeros() as usize];
                let pos = start + offset;
                if let Some(end) = arm.match_at(re, text, pos) {
                    return Some(pos..end);
                }
                mask &= mask - 1;
            }
            if anchored {
                break;
            }
        }
        None
    }
}

impl Arm {
    #[inline]
    fn match_at<Unit: FixedWidthUnit>(
        &self,
        re: &CompiledRegex,
        text: &[Unit],
        start: usize,
    ) -> Option<usize> {
        let boundary = |pos: usize| {
            (pos != 0 && is_word(text[pos - 1].into()))
                != (pos < text.len() && is_word(text[pos].into()))
        };
        if self.boundary && !boundary(start) {
            return None;
        }
        let mut pos = start + self.prefix.len();
        if !text
            .get(start..pos)?
            .iter()
            .zip(&self.prefix)
            .all(|(&a, &b)| a.into() == u32::from(b))
        {
            return None;
        }
        match &self.tail {
            Tail::Empty => {}
            Tail::Run { atom, min, max } => {
                let limit = (*max).min(text.len() - pos);
                let mut count = atom.scan(re, &text[pos..pos + limit]);
                // A greedy run may have to give characters back to satisfy
                // its final boundary. No other continuation is admitted.
                while self.end_boundary && count > *min && !boundary(pos + count) {
                    count -= 1;
                }
                if count < *min {
                    return None;
                }
                pos += count;
            }
            Tail::Delimited {
                body,
                escape,
                escaped,
                end,
            } => loop {
                pos += body.scan(re, &text[pos..]);
                let ch = (*text.get(pos)?).into();
                pos += 1;
                if ch == *end {
                    break;
                }
                if ch != *escape || !escaped.contains(re, (*text.get(pos)?).into()) {
                    return None;
                }
                pos += 1;
            },
        }
        (!self.end_boundary || boundary(pos)).then_some(pos)
    }
}

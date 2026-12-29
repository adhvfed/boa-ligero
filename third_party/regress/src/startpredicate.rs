//! Support for quickly finding potential match locations.
use crate::bytesearch::ByteBitmap;
use crate::codepointset;
use crate::insn::StartPredicate;
use crate::ir;
use crate::ir::Node;
use crate::util::{add_utf8_first_bytes_to_bitmap, utf8_first_byte};
#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec::Vec};
use memchr::memmem;

/// Check if a node is anchored to the start of the line/string.
/// Returns true if the node begins with a StartOfLine anchor.
fn is_start_anchored(n: &Node) -> bool {
    match n {
        Node::Anchor {
            anchor_type: ir::AnchorType::StartOfLine,
            multiline,
        } => !multiline,
        Node::Cat(nodes) => {
            // For concatenation, check if the first node is start-anchored
            nodes.first().is_some_and(is_start_anchored)
        }
        Node::CaptureGroup { contents, .. } => is_start_anchored(contents),
        // Other nodes are not anchored
        _ => false,
    }
}

/// Convert the code point set to a first-byte bitmap.
/// That is, make a list of all of the possible first bytes of every contained
/// code point, and store that in a bitmap.
fn cps_to_first_byte_bitmap(input: &codepointset::CodePointSet) -> Box<ByteBitmap> {
    let mut bitmap = Box::<ByteBitmap>::default();
    for iv in input.intervals() {
        add_utf8_first_bytes_to_bitmap(*iv, &mut bitmap);
    }
    bitmap
}

/// The "IR" for a start predicate.
enum AbstractStartPredicate {
    /// No predicate.
    Arbitrary,

    /// Sequence of non-empty bytes.
    Sequence(Vec<u8>),

    /// Set of bytes.
    Set(Box<ByteBitmap>),
}

impl AbstractStartPredicate {
    /// \return the disjunction of two predicates.
    /// That is, a predicate that matches x OR y.
    fn disjunction(x: Self, y: Self) -> Self {
        match (x, y) {
            (Self::Arbitrary, _) => Self::Arbitrary,
            (_, Self::Arbitrary) => Self::Arbitrary,

            (Self::Sequence(s1), Self::Sequence(s2)) => {
                // Compute the length of the shared prefix.
                let shared_len = s1.iter().zip(s2.iter()).take_while(|(a, b)| a == b).count();
                debug_assert!(s1[..shared_len] == s2[..shared_len]);
                if shared_len > 0 {
                    // Use the shared prefix.
                    Self::Sequence(s1[..shared_len].to_vec())
                } else {
                    // Use a set of their first byte.
                    Self::Set(Box::new(ByteBitmap::new(&[s1[0], s2[0]])))
                }
            }

            (Self::Set(mut s1), Self::Set(s2)) => {
                s1.bitor(s2.as_ref());
                Self::Set(s1)
            }

            (Self::Set(mut s1), Self::Sequence(s2)) => {
                // Add first byte to set.
                s1.set(s2[0]);
                Self::Set(s1)
            }

            (Self::Sequence(s1), Self::Set(mut s2)) => {
                s2.set(s1[0]);
                Self::Set(s2)
            }
        }
    }

    /// Resolve ourselves to a concrete start predicate.
    fn resolve_to_insn(self) -> StartPredicate {
        match self {
            Self::Arbitrary => StartPredicate::Arbitrary,
            Self::Sequence(vals) => match vals.len() {
                0 => StartPredicate::Arbitrary,
                1 => StartPredicate::ByteSet1([vals[0]]),
                _ => StartPredicate::ByteSeq(Box::new(memmem::Finder::new(&vals).into_owned())),
            },
            Self::Set(bm) => match bm.count_bits() {
                0 => StartPredicate::Arbitrary,
                1 => StartPredicate::ByteSet1(bm.as_array()),
                2 => StartPredicate::ByteSet2(bm.as_array()),
                3 => StartPredicate::ByteSet3(bm.as_array()),
                _ => StartPredicate::ByteBracket(*bm),
            },
        }
    }
}

/// Compute any start-predicate for a node..
/// If this returns None, then the instruction is conceptually zero-width (e.g.
/// lookahead assertion) and does not contribute to the predicate.
/// If this returns StartPredicate::Arbitrary, then there is no predicate.
fn compute_start_predicate(n: &Node) -> Option<AbstractStartPredicate> {
    let arbitrary = Some(AbstractStartPredicate::Arbitrary);
    match n {
        Node::ByteSequence(bytevec) => Some(AbstractStartPredicate::Sequence(bytevec.clone())),
        Node::ByteSet(bytes) => Some(AbstractStartPredicate::Set(Box::new(ByteBitmap::new(
            bytes,
        )))),

        Node::Empty => arbitrary,
        Node::Goal => arbitrary,
        Node::BackRef { .. } | Node::DuplicateNamedBackRef { .. } => arbitrary,

        Node::CharSet(chars) => {
            // Pick the first bytes out.
            let bytes = chars
                .iter()
                .map(|&c| utf8_first_byte(c))
                .collect::<Vec<_>>();
            Some(AbstractStartPredicate::Set(Box::new(ByteBitmap::new(
                &bytes,
            ))))
        }

        Node::Char { c, icase: true } if *c < 128 => {
            let mut bitmap = Box::<ByteBitmap>::default();
            for cp in crate::unicode::unfold_char(*c) {
                bitmap.set(utf8_first_byte(cp));
            }
            Some(AbstractStartPredicate::Set(bitmap))
        }
        Node::Char { .. } => arbitrary,

        // Cats return the first non-None value, if any.
        Node::Cat(nodes) => nodes.iter().filter_map(compute_start_predicate).next(),

        // MatchAny (aka .) is too common to do a fast prefix search for.
        Node::MatchAny => arbitrary,

        // MatchAnyExceptLineTerminator (aka .) is too common to do a fast prefix search for.
        Node::MatchAnyExceptLineTerminator => arbitrary,

        // TODO: can probably exploit some of these.
        Node::Anchor { .. } => arbitrary,
        Node::WordBoundary { .. } => arbitrary,

        // Capture groups delegate to their contents.
        Node::CaptureGroup { contents, .. } => compute_start_predicate(contents),

        // Zero-width assertions are one of the few instructions that impose no start predicate.
        Node::LookaroundAssertion { .. } => None,

        Node::Loop { loopee, quant, .. } => {
            // TODO: we could try to join two predicates if the loop were optional.
            if quant.min > 0 {
                compute_start_predicate(loopee)
            } else {
                arbitrary
            }
        }

        Node::Loop1CharBody { loopee, quant } => {
            // TODO: we could try to join two predicates if the loop were optional.
            if quant.min > 0 {
                compute_start_predicate(loopee)
            } else {
                arbitrary
            }
        }

        // This one is interesting - we compute the disjunction of the predicates of our two arms.
        Node::Alt(left, right) => {
            if let (Some(x), Some(y)) = (
                compute_start_predicate(left),
                compute_start_predicate(right),
            ) {
                Some(AbstractStartPredicate::disjunction(x, y))
            } else {
                // This indicates that one of our branches could match the empty string.
                arbitrary
            }
        }

        // Brackets get a bitmap.
        Node::Bracket(bc) => {
            // If our bracket is inverted, construct the set of code points not contained.
            let storage;
            let cps = if bc.invert {
                storage = bc.cps.inverted();
                &storage
            } else {
                &bc.cps
            };
            let bitmap = cps_to_first_byte_bitmap(cps);
            Some(AbstractStartPredicate::Set(bitmap))
        }
    }
}

/// \return the start predicate for a Regex.
pub fn predicate_for_re(re: &ir::Regex) -> StartPredicate {
    // Check if the regex is anchored to the start - if so, we can optimize
    // by avoiding string searching entirely. However, only do this when
    // multiline mode is disabled, since in multiline mode ^ can match
    // at the beginning of any line, not just the string start.
    if is_start_anchored(&re.node) && !re.flags.multiline {
        return StartPredicate::StartAnchored;
    }

    compute_start_predicate(&re.node)
        .unwrap_or(AbstractStartPredicate::Arbitrary)
        .resolve_to_insn()
}

/// Compute a `StartChar` from IR nodes, supporting alternations, character classes,
/// loops with `min > 0`, and optional prefixes before required atoms.
#[cfg(feature = "utf16")]
pub(crate) fn start_char_from_ir(node: &Node) -> Option<crate::insn::StartChar> {
    use crate::bytesearch::AsciiBitmap;
    use crate::codepointset::{CodePointSet, Interval};
    use crate::insn::StartChar;
    use crate::types::{BracketContents, CompiledBracket};

    enum StartSet {
        ZeroWidth,
        Consuming(CodePointSet),
        Optional(CodePointSet),
        Any,
    }

    fn compute(node: &Node) -> StartSet {
        match node {
            Node::Empty
            | Node::Goal
            | Node::Anchor { .. }
            | Node::WordBoundary { .. }
            | Node::LookaroundAssertion { .. } => StartSet::ZeroWidth,
            Node::Char { c, icase: false } => {
                let mut cps = CodePointSet::new();
                cps.add_one(*c);
                StartSet::Consuming(cps)
            }
            // Unicode simple folding is a safe superset for ASCII in
            // non-Unicode mode too. Include long s and Kelvin sign for /iu.
            Node::Char { c, icase: true } if *c < 128 => {
                let mut cps = CodePointSet::new();
                for cp in crate::unicode::unfold_char(*c) {
                    cps.add_one(cp);
                }
                StartSet::Consuming(cps)
            }
            Node::Char { icase: true, .. }
            | Node::MatchAny
            | Node::MatchAnyExceptLineTerminator
            | Node::BackRef { .. }
            | Node::DuplicateNamedBackRef { .. } => StartSet::Any,
            Node::CharSet(chars) => {
                if chars.is_empty() {
                    return StartSet::Any;
                }
                let mut cps = CodePointSet::new();
                for &c in chars {
                    cps.add_one(c);
                }
                StartSet::Consuming(cps)
            }
            Node::ByteSequence(bytes) => {
                let Some(&first) = bytes.first() else {
                    return StartSet::ZeroWidth;
                };
                let mut cps = CodePointSet::new();
                cps.add_one(u32::from(first));
                StartSet::Consuming(cps)
            }
            Node::ByteSet(bytes) => {
                if bytes.is_empty() {
                    return StartSet::Any;
                }
                let mut cps = CodePointSet::new();
                for &b in bytes {
                    cps.add_one(u32::from(b));
                }
                StartSet::Consuming(cps)
            }
            Node::Bracket(bc) => {
                if bc.invert {
                    // Inverted brackets match almost every code point.
                    StartSet::Any
                } else {
                    StartSet::Consuming(bc.cps.clone())
                }
            }
            Node::CaptureGroup { contents, .. } => compute(contents),
            Node::Loop { loopee, quant, .. } | Node::Loop1CharBody { loopee, quant } => {
                if quant.max == Some(0) {
                    return StartSet::ZeroWidth;
                }
                let inner = compute(loopee);
                if quant.min > 0 {
                    inner
                } else {
                    match inner {
                        StartSet::ZeroWidth => StartSet::ZeroWidth,
                        StartSet::Consuming(cps) | StartSet::Optional(cps) => {
                            StartSet::Optional(cps)
                        }
                        StartSet::Any => StartSet::Any,
                    }
                }
            }
            Node::Alt(left, right) => {
                let l = compute(left);
                if matches!(l, StartSet::Any) {
                    return StartSet::Any;
                }
                let r = compute(right);
                match (l, r) {
                    (StartSet::Any, _) | (_, StartSet::Any) => StartSet::Any,
                    (StartSet::ZeroWidth, StartSet::ZeroWidth) => StartSet::ZeroWidth,
                    (StartSet::ZeroWidth, StartSet::Consuming(s) | StartSet::Optional(s))
                    | (StartSet::Consuming(s) | StartSet::Optional(s), StartSet::ZeroWidth) => {
                        StartSet::Optional(s)
                    }
                    (StartSet::Consuming(mut a), StartSet::Consuming(b)) => {
                        a.add_set(b);
                        StartSet::Consuming(a)
                    }
                    (
                        StartSet::Consuming(mut a) | StartSet::Optional(mut a),
                        StartSet::Optional(b),
                    )
                    | (StartSet::Optional(mut a), StartSet::Consuming(b)) => {
                        a.add_set(b);
                        StartSet::Optional(a)
                    }
                }
            }
            Node::Cat(children) => {
                let mut acc = StartSet::ZeroWidth;
                for child in children {
                    let next = compute(child);
                    acc = match (acc, next) {
                        (StartSet::Consuming(s), _) => return StartSet::Consuming(s),
                        (StartSet::Any, _) | (_, StartSet::Any) => return StartSet::Any,
                        (StartSet::ZeroWidth, n) => n,
                        (StartSet::Optional(a), StartSet::ZeroWidth) => StartSet::Optional(a),
                        (StartSet::Optional(mut a), StartSet::Consuming(b)) => {
                            a.add_set(b);
                            return StartSet::Consuming(a);
                        }
                        (StartSet::Optional(mut a), StartSet::Optional(b)) => {
                            a.add_set(b);
                            StartSet::Optional(a)
                        }
                    };
                }
                acc
            }
        }
    }

    let StartSet::Consuming(cps) = compute(node) else {
        return None;
    };
    if cps.is_empty() {
        return None;
    }

    let mut small = [0u32; 4];
    let mut count = 0usize;
    let mut ascii_only = true;
    for &Interval { first, last } in cps.intervals() {
        if last >= 128 {
            ascii_only = false;
        }
        if count <= 4 {
            let span = (last - first + 1) as usize;
            if count + span <= 4 {
                for cp in first..=last {
                    small[count] = cp;
                    count += 1;
                }
            } else {
                count = 5;
            }
        }
    }

    match count {
        0 => None,
        1 => Some(StartChar::Single(small[0])),
        2 => Some(StartChar::Pair([small[0], small[1]])),
        3 => Some(StartChar::Triple([small[0], small[1], small[2]])),
        4 if !ascii_only => Some(StartChar::Set(small)),
        _ if ascii_only => {
            let mut bitmap = AsciiBitmap::default();
            for iv in cps.intervals() {
                for cp in iv.first..=iv.last {
                    bitmap.set(cp as u8);
                }
            }
            Some(StartChar::AsciiBracket(bitmap))
        }
        _ => {
            let cb = CompiledBracket::new(&BracketContents { invert: false, cps });
            // Avoid scanning with a class that matches over half of Latin-1 bytes.
            if cb.latin1().count_bits() > 128 {
                return None;
            }
            Some(StartChar::Bracket(Box::new(cb)))
        }
    }
}

#[cfg(feature = "utf16")]
type RequiredLiterals = (Option<(Box<[u32]>, usize)>, Option<Box<[u32]>>);

/// Finds a literal run that every successful match must consume, returning:
/// - `bounded`: best required literal (length >= 1) with bounded maximum prefix width (<= 16),
/// - `unbounded`: best required literal (length >= 2) with unbounded prefix.
#[cfg(feature = "utf16")]
pub(crate) fn required_literal_info(node: &Node) -> RequiredLiterals {
    const MAX_BOUNDED_PREFIX: usize = 16;

    fn max_width(node: &Node) -> Option<usize> {
        match node {
            Node::Empty
            | Node::Goal
            | Node::Anchor { .. }
            | Node::WordBoundary { .. }
            | Node::LookaroundAssertion { .. } => Some(0),
            Node::Char { .. }
            | Node::CharSet(_)
            | Node::Bracket(_)
            | Node::MatchAny
            | Node::MatchAnyExceptLineTerminator
            | Node::ByteSet(_) => Some(1),
            Node::ByteSequence(bytes) => Some(bytes.len()),
            Node::CaptureGroup { contents, .. } => max_width(contents),
            Node::Alt(left, right) => Some(max_width(left)?.max(max_width(right)?)),
            Node::Cat(children) => {
                let mut total = 0usize;
                for child in children {
                    total = total.checked_add(max_width(child)?)?;
                    if total > MAX_BOUNDED_PREFIX {
                        return None;
                    }
                }
                Some(total)
            }
            Node::Loop { loopee, quant, .. } | Node::Loop1CharBody { loopee, quant } => {
                let max_iters = quant.max?;
                let w = max_width(loopee)?;
                let total = w.checked_mul(max_iters)?;
                (total <= MAX_BOUNDED_PREFIX).then_some(total)
            }
            Node::BackRef { .. } | Node::DuplicateNamedBackRef { .. } => None,
        }
    }

    struct Best {
        bounded: Option<(Vec<u32>, usize)>,
        unbounded: Vec<u32>,
    }

    impl Best {
        fn consider(&mut self, run: &[u32], prefix: Option<usize>) {
            if run.is_empty() {
                return;
            }
            if let Some(p) = prefix
                && p <= MAX_BOUNDED_PREFIX
            {
                let replace = match &self.bounded {
                    None => true,
                    Some((cur, cur_p)) => {
                        run.len() > cur.len() || (run.len() == cur.len() && p < *cur_p)
                    }
                };
                if replace {
                    self.bounded = Some((run[..run.len().min(16)].to_vec(), p));
                }
            }
            if run.len() >= 2 && run.len() > self.unbounded.len() {
                self.unbounded = run[..run.len().min(16)].to_vec();
            }
        }
    }

    fn visit(node: &Node, prefix: Option<usize>, best: &mut Best) {
        match node {
            Node::Char { c, icase: false } => {
                best.consider(&[*c], prefix);
            }
            Node::Cat(children) => {
                let mut cur_prefix = prefix;
                let mut run = Vec::new();
                let mut run_prefix = None;
                for child in children {
                    if let Node::Char { c, icase: false } = child {
                        if run.is_empty() {
                            run_prefix = cur_prefix;
                        }
                        run.push(*c);
                        cur_prefix = cur_prefix
                            .and_then(|p| p.checked_add(1))
                            .filter(|&p| p <= MAX_BOUNDED_PREFIX);
                    } else {
                        if !run.is_empty() {
                            best.consider(&run, run_prefix);
                            run.clear();
                        }
                        visit(child, cur_prefix, best);
                        cur_prefix = cur_prefix
                            .and_then(|p| max_width(child).and_then(|w| p.checked_add(w)))
                            .filter(|&p| p <= MAX_BOUNDED_PREFIX);
                    }
                }
                if !run.is_empty() {
                    best.consider(&run, run_prefix);
                }
            }
            Node::CaptureGroup { contents, .. } => visit(contents, prefix, best),
            Node::Loop { loopee, quant, .. } | Node::Loop1CharBody { loopee, quant }
                if quant.min > 0 =>
            {
                visit(loopee, prefix, best);
            }
            _ => {}
        }
    }

    let mut best = Best {
        bounded: None,
        unbounded: Vec::new(),
    };
    visit(node, Some(0), &mut best);
    let bounded = best.bounded.map(|(v, p)| (v.into_boxed_slice(), p));
    let unbounded = (!best.unbounded.is_empty()).then(|| best.unbounded.into_boxed_slice());
    (bounded, unbounded)
}

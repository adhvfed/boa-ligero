use crate::bytesearch;
#[cfg(feature = "utf16")]
use crate::bytesearch::{AsciiBitmap, ByteSearcher, ByteSet};
use crate::cursor::Direction;
#[cfg(feature = "utf16")]
use crate::insn::PlainLiteral;
use crate::matchers::{self, CharProperties};
#[cfg(feature = "utf16")]
use crate::position::IndexPosition;
use crate::position::{DefPosition, PositionType};
#[cfg(feature = "utf16")]
use crate::types::{CompiledBracket, Latin1Excluded};
use crate::util::{is_utf8_continuation, utf8_w2, utf8_w3, utf8_w4};
use core::convert::TryInto;
use core::ops::Range;
use core::{ops, str};

// A type which may be an Element.
pub trait ElementType:
    core::fmt::Debug
    + Copy
    + Clone
    + core::cmp::Eq
    + core::cmp::Ord
    + core::convert::Into<u32>
    + core::convert::TryFrom<u32>
{
    /// Return another ElementType as self.
    #[inline(always)]
    fn try_from<Elem: ElementType>(v: Elem) -> Option<Self> {
        // Annoying there is no char->u8 conversion.
        let vv: u32 = v.into();
        vv.try_into().ok()
    }

    #[inline(always)]
    fn as_u32(self) -> u32 {
        self.into()
    }
}

impl ElementType for char {}

impl ElementType for u8 {}

impl ElementType for u32 {}

// A helper type that holds a string and allows indexing into it.
pub trait InputIndexer: core::fmt::Debug + Copy + Clone
where
    Self::CharProps: matchers::CharProperties<Element = Self::Element>,
{
    /// The char type, typically u8 or char.
    type Element: ElementType;

    /// The CharProperties to use for the given element.
    type CharProps: matchers::CharProperties<Element = Self::Element>;

    /// A type which references a position in the input string.
    type Position: PositionType;

    /// Whether we have bytes as code units. This can optimize some operations.
    /// This is true for ASCII and UTF8, but not for UCS2 or UTF16.
    const CODE_UNITS_ARE_BYTES: bool;
    const FIXED_WIDTH: bool = false;

    /// \return whether we are using unicode for case-folding.
    fn unicode(&self) -> bool;

    /// Case-fold an element.
    fn fold(&self, c: Self::Element) -> Self::Element {
        Self::CharProps::fold(c, self.unicode())
    }

    /// Return whether these two elements fold to the same value.
    fn fold_equals(&self, c1: Self::Element, c2: Self::Element) -> bool {
        c1 == c2 || self.fold(c1) == self.fold(c2)
    }

    /// \return a sub-input. Note that positions in the original may no longer be valid in the sub-input.
    fn subinput(&self, range: ops::Range<Self::Position>) -> Self;

    /// \return the char to the right (starting at) \p idx, or None if we are at
    /// the end. Advance the position by the amount.
    fn next_right(&self, pos: &mut Self::Position) -> Option<Self::Element>;

    /// \return the char to the left (ending just before) \p idx, or None if we are at
    /// the end. Retreat the position by the amount.
    fn next_left(&self, pos: &mut Self::Position) -> Option<Self::Element>;

    // Like next_right, but does not decode the element.
    fn next_right_pos(&self, pos: Self::Position) -> Option<Self::Position>;

    // Like next_left, but does not decode the element.
    fn next_left_pos(&self, pos: Self::Position) -> Option<Self::Position>;

    #[cfg(feature = "utf16")]
    fn find_codepoint(&self, pos: Self::Position, needle: u32) -> Option<Self::Position> {
        find_decoded_codepoint(self, pos, needle)
    }

    #[cfg(feature = "utf16")]
    fn find_codepoint_pair(
        &self,
        pos: Self::Position,
        needles: [u32; 2],
    ) -> Option<Self::Position> {
        find_decoded_codepoint_pair(self, pos, needles)
    }

    #[cfg(feature = "utf16")]
    fn find_codepoint_triple(
        &self,
        pos: Self::Position,
        needles: [u32; 3],
    ) -> Option<Self::Position> {
        find_decoded_codepoint_triple(self, pos, needles)
    }

    #[cfg(feature = "utf16")]
    fn find_ascii_bitmap(
        &self,
        pos: Self::Position,
        bitmap: &AsciiBitmap,
    ) -> Option<Self::Position> {
        find_decoded_ascii_bitmap(self, pos, bitmap)
    }

    #[cfg(feature = "utf16")]
    fn find_bracket(
        &self,
        pos: Self::Position,
        bracket: &CompiledBracket,
    ) -> Option<Self::Position> {
        find_decoded_bracket(self, pos, bracket)
    }

    #[cfg(feature = "utf16")]
    fn match_literal(&self, mut pos: Self::Position, codepoints: &[u32]) -> Option<Self::Position> {
        for &expected in codepoints {
            if self.next_right(&mut pos)?.as_u32() != expected {
                return None;
            }
        }
        Some(pos)
    }

    #[cfg(feature = "utf16")]
    fn find_literal(
        &self,
        pos: Self::Position,
        literal: &PlainLiteral,
    ) -> Option<Range<Self::Position>> {
        find_decoded_literal(self, pos, literal)
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn scan_non_line_terminator(
        &self,
        _pos: Self::Position,
        _limit: usize,
    ) -> Option<Self::Position> {
        None
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn scan_ascii_bitmap(
        &self,
        _pos: Self::Position,
        _limit: usize,
        _bitmap: &AsciiBitmap,
    ) -> Option<Self::Position> {
        None
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn scan_bracket(
        &self,
        _pos: Self::Position,
        _limit: usize,
        _bracket: &CompiledBracket,
    ) -> Option<Self::Position> {
        None
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn scan_char(&self, _pos: Self::Position, _limit: usize, _ch: u32) -> Option<Self::Position> {
        None
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn find_codepoint_in(
        &self,
        _start: Self::Position,
        _end_inclusive: Self::Position,
        _ch: u32,
    ) -> Option<Option<Self::Position>> {
        None
    }

    #[cfg(feature = "utf16")]
    #[inline(always)]
    fn rfind_codepoint_in(
        &self,
        _start: Self::Position,
        _end_inclusive: Self::Position,
        _ch: u32,
    ) -> Option<Option<Self::Position>> {
        None
    }

    /// \return the byte to the right (starting at) \p idx, or None if we are at
    /// the end. This panics if CODE_UNITS_ARE_BYTES is false.
    fn peek_byte_right(&self, pos: Self::Position) -> Option<u8>;

    /// \return the byte to the left (ending just before) \p idx, or None if we
    /// are at the start. This panics if CODE_UNITS_ARE_BYTES is false.
    fn peek_byte_left(&self, pos: Self::Position) -> Option<u8>;

    /// \return a position at the left end of this input.
    fn left_end(&self) -> Self::Position;

    /// \return a position at the right end of this input.
    fn right_end(&self) -> Self::Position;

    /// Move a position right by a certain amount.
    /// \return the new position, or None if it would exceed the length.
    fn try_move_right(&self, pos: Self::Position, amt: usize) -> Option<Self::Position>;

    /// Move a position left by a certain amount.
    /// \return the new position, or None if it would underflow 0.
    fn try_move_left(&self, pos: Self::Position, amt: usize) -> Option<Self::Position>;

    /// Convert a position to an offset.
    fn pos_to_offset(&self, pos: Self::Position) -> usize;

    /// Apply a literal byte matcher, finding a literal byte sequence in a string.
    /// \return the new position, or None on failure.
    fn find_bytes<Search: bytesearch::ByteSearcher>(
        &self,
        pos: Self::Position,
        search: &Search,
    ) -> Option<Self::Position>;

    /// Peek at the char to the right of a position, without changing that position.
    #[inline(always)]
    fn peek_right(&self, mut pos: Self::Position) -> Option<Self::Element> {
        self.next_right(&mut pos)
    }

    /// Peek at the char to the left of a position, without changing that position.
    #[inline(always)]
    fn peek_left(&self, mut pos: Self::Position) -> Option<Self::Element> {
        self.next_left(&mut pos)
    }

    /// Check if the subrange `range` is byte-for-byte equal to a range of the same length from the current position `pos`.
    /// If `dir` is FORWARD, then the range is checked starting at `pos` and ending at `pos + range.len()`.
    /// If `dir` is BACKWARD, then the range is checked starting at `pos - range.len()` and ending at `pos`.
    fn subrange_eq<Dir: Direction>(
        &self,
        dir: Dir,
        pos: &mut Self::Position,
        range: Range<Self::Position>,
    ) -> bool;

    /// Return whether we match some literal bytes.
    /// If so, update the position. If not, the position is unspecified.
    fn match_bytes<const N: usize, Dir: Direction>(
        &self,
        dir: Dir,
        pos: &mut Self::Position,
        bytes: &[u8; N],
    ) -> bool;
}

#[cfg(feature = "utf16")]
fn find_decoded_codepoint<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    needle: u32,
) -> Option<Input::Position> {
    loop {
        let start = pos;
        if input.next_right(&mut pos)?.as_u32() == needle {
            return Some(start);
        }
    }
}

#[cfg(feature = "utf16")]
fn find_decoded_codepoint_pair<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    needles: [u32; 2],
) -> Option<Input::Position> {
    let [a, b] = needles;
    loop {
        let start = pos;
        let cp = input.next_right(&mut pos)?.as_u32();
        if cp == a || cp == b {
            return Some(start);
        }
    }
}

#[cfg(feature = "utf16")]
fn find_decoded_codepoint_triple<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    needles: [u32; 3],
) -> Option<Input::Position> {
    let [a, b, c] = needles;
    loop {
        let start = pos;
        let cp = input.next_right(&mut pos)?.as_u32();
        if cp == a || cp == b || cp == c {
            return Some(start);
        }
    }
}

#[cfg(feature = "utf16")]
fn find_decoded_ascii_bitmap<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    bitmap: &AsciiBitmap,
) -> Option<Input::Position> {
    loop {
        let start = pos;
        let cp = input.next_right(&mut pos)?.as_u32();
        if cp < 128 && bitmap.contains(cp as u8) {
            return Some(start);
        }
    }
}

#[cfg(feature = "utf16")]
fn find_decoded_bracket<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    bracket: &CompiledBracket,
) -> Option<Input::Position> {
    loop {
        let start = pos;
        if bracket.matches(input.next_right(&mut pos)?.as_u32()) {
            return Some(start);
        }
    }
}

#[cfg(feature = "utf16")]
fn find_decoded_literal<Input: InputIndexer>(
    input: &Input,
    mut pos: Input::Position,
    literal: &PlainLiteral,
) -> Option<Range<Input::Position>> {
    let (&first, rest) = literal.codepoints.split_first()?;
    loop {
        let start = input.find_codepoint(pos, first)?;
        pos = input.next_right_pos(start)?;
        if let Some(end) = input.match_literal(pos, rest) {
            return Some(start..end);
        }
    }
}

#[cfg(feature = "utf16")]
pub(crate) fn find_u16(haystack: &[u16], needle: u16) -> Option<usize> {
    let (blocks, tail) = haystack.as_chunks::<8>();
    for (index, block) in blocks.iter().enumerate() {
        if let Some(lane) = find_u16_lane(block, needle) {
            return Some(index * 8 + lane);
        }
    }
    tail.iter()
        .position(|&unit| unit == needle)
        .map(|lane| blocks.len() * 8 + lane)
}

#[cfg(feature = "utf16")]
pub(crate) fn find_u16_2(haystack: &[u16], a: u16, b: u16) -> Option<usize> {
    let (blocks, tail) = haystack.as_chunks::<8>();
    for (index, block) in blocks.iter().enumerate() {
        if let Some(lane) = find_u16_2_lane(block, a, b) {
            return Some(index * 8 + lane);
        }
    }
    tail.iter()
        .position(|&unit| unit == a || unit == b)
        .map(|lane| blocks.len() * 8 + lane)
}

#[cfg(feature = "utf16")]
pub(crate) fn find_u16_3(haystack: &[u16], a: u16, b: u16, c: u16) -> Option<usize> {
    let (blocks, tail) = haystack.as_chunks::<8>();
    for (index, block) in blocks.iter().enumerate() {
        if let Some(lane) = find_u16_3_lane(block, a, b, c) {
            return Some(index * 8 + lane);
        }
    }
    tail.iter()
        .position(|&unit| unit == a || unit == b || unit == c)
        .map(|lane| blocks.len() * 8 + lane)
}

#[cfg(all(
    feature = "utf16",
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    not(feature = "prohibit-unsafe")
))]
#[inline]
fn find_u16_lane(block: &[u16; 8], needle: u16) -> Option<usize> {
    use core::arch::aarch64::{
        vceqq_u16, vdupq_n_u16, vget_lane_u64, vld1q_u16, vreinterpret_u64_u8, vshrn_n_u16,
    };

    // SAFETY: This build enables NEON and the array contains eight initialized code units.
    let mask = unsafe {
        let units = vld1q_u16(block.as_ptr());
        let equal = vceqq_u16(units, vdupq_n_u16(needle));
        // Each matching lane contributes one low-to-high byte in the packed mask.
        vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<8>(equal)))
    };
    if mask == 0 {
        return None;
    }
    Some(mask.trailing_zeros() as usize / 8)
}

#[cfg(all(
    feature = "utf16",
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    not(feature = "prohibit-unsafe")
))]
#[inline]
fn find_u16_2_lane(block: &[u16; 8], a: u16, b: u16) -> Option<usize> {
    use core::arch::aarch64::{
        vceqq_u16, vdupq_n_u16, vget_lane_u64, vld1q_u16, vorrq_u16, vreinterpret_u64_u8,
        vshrn_n_u16,
    };

    // SAFETY: This build enables NEON and the array contains eight initialized code units.
    let mask = unsafe {
        let units = vld1q_u16(block.as_ptr());
        let equal = vorrq_u16(
            vceqq_u16(units, vdupq_n_u16(a)),
            vceqq_u16(units, vdupq_n_u16(b)),
        );
        vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<8>(equal)))
    };
    if mask == 0 {
        return None;
    }
    Some(mask.trailing_zeros() as usize / 8)
}

#[cfg(all(
    feature = "utf16",
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    not(feature = "prohibit-unsafe")
))]
#[inline]
fn find_u16_3_lane(block: &[u16; 8], a: u16, b: u16, c: u16) -> Option<usize> {
    use core::arch::aarch64::{
        vceqq_u16, vdupq_n_u16, vget_lane_u64, vld1q_u16, vorrq_u16, vreinterpret_u64_u8,
        vshrn_n_u16,
    };

    // SAFETY: This build enables NEON and the array contains eight initialized code units.
    let mask = unsafe {
        let units = vld1q_u16(block.as_ptr());
        let equal = vorrq_u16(
            vorrq_u16(
                vceqq_u16(units, vdupq_n_u16(a)),
                vceqq_u16(units, vdupq_n_u16(b)),
            ),
            vceqq_u16(units, vdupq_n_u16(c)),
        );
        vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<8>(equal)))
    };
    if mask == 0 {
        return None;
    }
    Some(mask.trailing_zeros() as usize / 8)
}

#[cfg(all(
    feature = "utf16",
    target_arch = "x86_64",
    target_feature = "sse2",
    not(feature = "prohibit-unsafe")
))]
#[inline]
fn find_u16_lane(block: &[u16; 8], needle: u16) -> Option<usize> {
    use core::arch::x86_64::{_mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi16};
    // SAFETY: SSE2 is enabled and the complete 16-byte block is readable.
    // The unaligned load makes no assumption about the starting code unit.
    let mask = unsafe {
        let values = _mm_loadu_si128(block.as_ptr().cast());
        _mm_movemask_epi8(_mm_cmpeq_epi16(values, _mm_set1_epi16(needle as i16)))
    };
    // A matching 16-bit lane contributes two adjacent bits.
    (mask != 0).then(|| mask.trailing_zeros() as usize / 2)
}

#[cfg(all(
    feature = "utf16",
    not(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(feature = "prohibit-unsafe")
    )),
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        not(feature = "prohibit-unsafe")
    ))
))]
#[inline]
fn find_u16_lane(block: &[u16; 8], needle: u16) -> Option<usize> {
    // Check the whole block so the compiler can vectorize the comparison.
    if block
        .iter()
        .fold(false, |found, &unit| found | (unit == needle))
    {
        block.iter().position(|&unit| unit == needle)
    } else {
        None
    }
}

#[cfg(all(
    feature = "utf16",
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        not(feature = "prohibit-unsafe")
    ))
))]
#[inline]
fn find_u16_2_lane(block: &[u16; 8], a: u16, b: u16) -> Option<usize> {
    if block
        .iter()
        .fold(false, |found, &unit| found | (unit == a) | (unit == b))
    {
        block.iter().position(|&unit| unit == a || unit == b)
    } else {
        None
    }
}

#[cfg(all(
    feature = "utf16",
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        not(feature = "prohibit-unsafe")
    ))
))]
#[inline]
fn find_u16_3_lane(block: &[u16; 8], a: u16, b: u16, c: u16) -> Option<usize> {
    if block.iter().fold(false, |found, &unit| {
        found | (unit == a) | (unit == b) | (unit == c)
    }) {
        block
            .iter()
            .position(|&unit| unit == a || unit == b || unit == c)
    } else {
        None
    }
}

#[cfg(all(
    feature = "utf16",
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    not(feature = "prohibit-unsafe")
))]
pub(crate) fn find_u16_literal(haystack: &[u16], needle: &[u16]) -> Option<usize> {
    use core::arch::aarch64::{
        vandq_u16, vceqq_u16, vdupq_n_u16, vget_lane_u64, vld1q_u16, vreinterpret_u64_u8,
        vshrn_n_u16,
    };

    let &[first, ref middle @ .., last] = needle else {
        return find_u16_literal_scalar(haystack, needle);
    };
    let last_offset = needle.len() - 1;
    let candidates = haystack.len().checked_sub(last_offset)?;
    let (prefix_blocks, _) = haystack[..candidates].as_chunks::<8>();
    let (suffix_blocks, _) = haystack[last_offset..].as_chunks::<8>();
    // SAFETY: This build enables NEON. Both loads read initialized eight-unit arrays.
    unsafe {
        let first = vdupq_n_u16(first);
        let last = vdupq_n_u16(last);
        for (block, (prefix, suffix)) in prefix_blocks.iter().zip(suffix_blocks).enumerate() {
            let prefix_matches = vceqq_u16(vld1q_u16(prefix.as_ptr()), first);
            let suffix_matches = vceqq_u16(vld1q_u16(suffix.as_ptr()), last);
            let matches = vandq_u16(prefix_matches, suffix_matches);
            let mut mask = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<8>(matches)))
                & 0x0101_0101_0101_0101;
            while mask != 0 {
                let offset = block * 8 + mask.trailing_zeros() as usize / 8;
                if &haystack[offset + 1..offset + last_offset] == middle {
                    return Some(offset);
                }
                mask &= mask - 1;
            }
        }
    }

    let tail = prefix_blocks.len() * 8;
    find_u16_literal_scalar(&haystack[tail..], needle).map(|offset| tail + offset)
}

#[cfg(all(
    feature = "utf16",
    not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        not(feature = "prohibit-unsafe")
    ))
))]
pub(crate) use find_u16_literal_scalar as find_u16_literal;

#[cfg(feature = "utf16")]
pub(crate) fn find_u16_literal_scalar(haystack: &[u16], needle: &[u16]) -> Option<usize> {
    let (&first, rest) = needle.split_first()?;
    let candidates = haystack.len().checked_sub(rest.len())?;
    let mut offset = 0;
    while let Some(start) = find_u16(&haystack[offset..candidates], first) {
        let start = offset + start;
        if haystack[start + 1..].starts_with(rest) {
            return Some(start);
        }
        offset = start + 1;
    }
    None
}

#[cfg(feature = "utf16")]
pub trait FixedWidthUnit: Copy + core::fmt::Debug + Eq + Into<u32> {
    fn find(haystack: &[Self], needle: u32) -> Option<usize>;
    fn rfind(haystack: &[Self], needle: u32) -> Option<usize>;
    fn find_pair(haystack: &[Self], needles: [u32; 2]) -> Option<usize>;
    fn find_triple(haystack: &[Self], needles: [u32; 3]) -> Option<usize>;
    fn find_ascii_bitmap(haystack: &[Self], bitmap: &AsciiBitmap) -> Option<usize>;
    fn find_bracket(haystack: &[Self], bracket: &CompiledBracket) -> Option<usize>;
    fn find_literal(haystack: &[Self], literal: &PlainLiteral) -> Option<usize>;
    fn scan_non_line_terminator(slice: &[Self]) -> usize;
    fn scan_ascii_bitmap(slice: &[Self], bitmap: &AsciiBitmap) -> usize;
    fn scan_bracket(slice: &[Self], bracket: &CompiledBracket) -> usize;
    fn scan_char(slice: &[Self], ch: u32) -> usize;
}

/// Returns the offset of the first byte of `slice` that `stop` accepts, or the
/// length of `slice`. A short slice is checked byte by byte, because the vector
/// search costs more to set up than it saves there.
#[cfg(feature = "utf16")]
#[inline(always)]
fn scan_until(
    slice: &[u8],
    stop: impl Fn(u8) -> bool,
    search: impl FnOnce(&[u8]) -> Option<usize>,
) -> usize {
    if slice.len() < 16 {
        slice.iter().position(|&b| stop(b)).unwrap_or(slice.len())
    } else {
        search(slice).unwrap_or(slice.len())
    }
}

#[cfg(feature = "utf16")]
impl FixedWidthUnit for u8 {
    fn find(haystack: &[Self], needle: u32) -> Option<usize> {
        memchr::memchr(<u8 as TryFrom<u32>>::try_from(needle).ok()?, haystack)
    }

    fn rfind(haystack: &[Self], needle: u32) -> Option<usize> {
        memchr::memrchr(<u8 as TryFrom<u32>>::try_from(needle).ok()?, haystack)
    }

    fn find_pair(haystack: &[Self], needles: [u32; 2]) -> Option<usize> {
        match (
            <u8 as TryFrom<u32>>::try_from(needles[0]),
            <u8 as TryFrom<u32>>::try_from(needles[1]),
        ) {
            (Ok(a), Ok(b)) => memchr::memchr2(a, b, haystack),
            (Ok(a), Err(_)) => memchr::memchr(a, haystack),
            (Err(_), Ok(b)) => memchr::memchr(b, haystack),
            (Err(_), Err(_)) => None,
        }
    }

    fn find_triple(haystack: &[Self], needles: [u32; 3]) -> Option<usize> {
        let mut bytes = [0u8; 3];
        let mut len = 0usize;
        for cp in needles {
            if let Ok(b) = <u8 as TryFrom<u32>>::try_from(cp) {
                bytes[len] = b;
                len += 1;
            }
        }
        match len {
            0 => None,
            1 => memchr::memchr(bytes[0], haystack),
            2 => memchr::memchr2(bytes[0], bytes[1], haystack),
            _ => memchr::memchr3(bytes[0], bytes[1], bytes[2], haystack),
        }
    }

    fn find_ascii_bitmap(haystack: &[Self], bitmap: &AsciiBitmap) -> Option<usize> {
        bitmap.find_in_slice(haystack)
    }

    fn find_bracket(haystack: &[Self], bracket: &CompiledBracket) -> Option<usize> {
        bracket.latin1().find_in(haystack)
    }

    fn find_literal(haystack: &[Self], literal: &PlainLiteral) -> Option<usize> {
        if let Some(finder) = &literal.latin1 {
            finder.find(haystack)
        } else if let Some(bytes) = literal.latin1_bytes.as_deref() {
            memchr::memchr(bytes[0], haystack)
        } else {
            None
        }
    }

    #[inline(always)]
    fn scan_non_line_terminator(slice: &[Self]) -> usize {
        scan_until(
            slice,
            |b| b == b'\n' || b == b'\r',
            |s| memchr::memchr2(b'\n', b'\r', s),
        )
    }

    #[inline(always)]
    fn scan_ascii_bitmap(slice: &[Self], bitmap: &AsciiBitmap) -> usize {
        let mut i = 0;
        while i < slice.len() && bitmap.contains(slice[i]) {
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn scan_bracket(slice: &[Self], bracket: &CompiledBracket) -> usize {
        match bracket.latin1_excluded() {
            Latin1Excluded::None => slice.len(),
            Latin1Excluded::One(a) => scan_until(slice, |x| x == a, |s| memchr::memchr(a, s)),
            Latin1Excluded::Two(a, b) => {
                scan_until(slice, |x| x == a || x == b, |s| memchr::memchr2(a, b, s))
            }
            Latin1Excluded::Three(a, b, c) => scan_until(
                slice,
                |x| x == a || x == b || x == c,
                |s| memchr::memchr3(a, b, c, s),
            ),
            Latin1Excluded::Other => {
                let bm = bracket.latin1();
                let mut i = 0;
                while i < slice.len() && bm.contains(slice[i]) {
                    i += 1;
                }
                i
            }
        }
    }

    #[inline(always)]
    fn scan_char(slice: &[Self], ch: u32) -> usize {
        let Ok(b) = <u8 as TryFrom<u32>>::try_from(ch) else {
            return 0;
        };
        let mut i = 0;
        while i < slice.len() && slice[i] == b {
            i += 1;
        }
        i
    }
}

#[cfg(feature = "utf16")]
impl FixedWidthUnit for u16 {
    fn find(haystack: &[Self], needle: u32) -> Option<usize> {
        find_u16(haystack, <u16 as TryFrom<u32>>::try_from(needle).ok()?)
    }

    fn rfind(haystack: &[Self], needle: u32) -> Option<usize> {
        let target = <u16 as TryFrom<u32>>::try_from(needle).ok()?;
        haystack.iter().rposition(|&u| u == target)
    }

    fn find_pair(haystack: &[Self], needles: [u32; 2]) -> Option<usize> {
        match (u16::try_from(needles[0]), u16::try_from(needles[1])) {
            (Ok(a), Ok(b)) => find_u16_2(haystack, a, b),
            (Ok(a), Err(_)) => find_u16(haystack, a),
            (Err(_), Ok(b)) => find_u16(haystack, b),
            (Err(_), Err(_)) => None,
        }
    }

    fn find_triple(haystack: &[Self], needles: [u32; 3]) -> Option<usize> {
        let mut units = [0u16; 3];
        let mut len = 0usize;
        for cp in needles {
            if let Ok(u) = u16::try_from(cp) {
                units[len] = u;
                len += 1;
            }
        }
        match len {
            0 => None,
            1 => find_u16(haystack, units[0]),
            2 => find_u16_2(haystack, units[0], units[1]),
            _ => find_u16_3(haystack, units[0], units[1], units[2]),
        }
    }

    fn find_ascii_bitmap(haystack: &[Self], bitmap: &AsciiBitmap) -> Option<usize> {
        haystack
            .iter()
            .position(|&unit| unit < 128 && bitmap.contains(unit as u8))
    }

    fn find_bracket(haystack: &[Self], bracket: &CompiledBracket) -> Option<usize> {
        haystack
            .iter()
            .position(|&unit| bracket.matches(u32::from(unit)))
    }

    fn find_literal(haystack: &[Self], literal: &PlainLiteral) -> Option<usize> {
        let wide = literal.wide.as_ref()?;
        if wide.units.len() == 1 {
            find_u16(haystack, wide.units[0])
        } else {
            find_u16_literal(haystack, &wide.units)
        }
    }

    #[inline(always)]
    fn scan_non_line_terminator(slice: &[Self]) -> usize {
        let mut i = 0;
        while i < slice.len() {
            let u = slice[i];
            if u == 0x0A || u == 0x0D || u == 0x2028 || u == 0x2029 {
                break;
            }
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn scan_ascii_bitmap(slice: &[Self], bitmap: &AsciiBitmap) -> usize {
        let mut i = 0;
        while i < slice.len() {
            let u = slice[i];
            if u >= 128 || !bitmap.contains(u as u8) {
                break;
            }
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn scan_bracket(slice: &[Self], bracket: &CompiledBracket) -> usize {
        let mut i = 0;
        while i < slice.len() && bracket.matches(u32::from(slice[i])) {
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn scan_char(slice: &[Self], ch: u32) -> usize {
        let Ok(u) = u16::try_from(ch) else {
            return 0;
        };
        let mut i = 0;
        while i < slice.len() && slice[i] == u {
            i += 1;
        }
        i
    }
}

/// \return the length of a UTF8 sequence starting with this byte.
#[inline(always)]
const fn utf8_seq_len(b: u8) -> usize {
    if b < 128 {
        1
    } else {
        match b & 0xF0 {
            0xE0 => 3,
            0xF0 => 4,
            _ => 2,
        }
    }
}

/// \return whether a byte represents the start of a utf8 sequence (aka a
/// char boundary).
#[inline(always)]
fn is_seq_start(b: u8) -> bool {
    // Taken from is_char_boundary.
    // "This is bit magic equivalent to: b < 128 || b >= 192"
    (b as i8) >= -0x40
}

#[derive(Debug, Copy, Clone)]
pub struct Utf8Input<'a> {
    input: &'a str,
    unicode: bool,
}

impl<'a> Utf8Input<'a> {
    #[inline(always)]
    fn contents(&self) -> &[u8] {
        self.input.as_bytes()
    }

    #[inline(always)]
    fn bytelength(&self) -> usize {
        self.input.len()
    }

    #[inline(always)]
    fn slice(
        &self,
        start: <Self as InputIndexer>::Position,
        end: <Self as InputIndexer>::Position,
    ) -> &[u8] {
        self.debug_assert_valid_pos(start);
        self.debug_assert_valid_pos(end);
        debug_assert!(end >= start, "Slice start after end");

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let res = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let res = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        debug_assert!(res.len() <= self.bytelength() && res.len() == end - start);
        res
    }

    #[inline(always)]
    pub fn new(s: &'a str, unicode: bool) -> Self {
        // The big idea of RefPosition is enforced here.
        <Self as InputIndexer>::Position::check_size();

        Self { input: s, unicode }
    }

    /// \return a byte at a given position.
    /// This asserts that we are not at the right end.
    #[inline(always)]
    fn getb(&self, pos: <Self as InputIndexer>::Position) -> u8 {
        debug_assert!(self.left_end() <= pos && pos < self.right_end());
        if cfg!(feature = "prohibit-unsafe") {
            self.contents()[self.pos_to_offset(pos)]
        } else {
            unsafe { *self.contents().get_unchecked(self.pos_to_offset(pos)) }
        }
    }

    /// \return a slice as a str.
    #[inline(always)]
    fn str_slice(&self, range: ops::Range<<Self as InputIndexer>::Position>) -> &'a str {
        self.debug_assert_boundary(range.start);
        self.debug_assert_boundary(range.end);
        if cfg!(feature = "prohibit-unsafe") {
            &self.input[core::ops::Range {
                start: self.pos_to_offset(range.start),
                end: self.pos_to_offset(range.end),
            }]
        } else {
            unsafe {
                self.input.get_unchecked(core::ops::Range {
                    start: self.pos_to_offset(range.start),
                    end: self.pos_to_offset(range.end),
                })
            }
        }
    }

    /// Assert that a position is valid, i.e. between our left and right ends.
    #[inline(always)]
    fn debug_assert_valid_pos(&self, pos: <Self as InputIndexer>::Position) {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
    }

    /// Assert that a position is a valid UTF8 character boundary.
    #[inline(always)]
    fn debug_assert_boundary(&self, pos: <Self as InputIndexer>::Position) {
        self.debug_assert_valid_pos(pos);
        debug_assert!(pos == self.right_end() || is_seq_start(self.getb(pos)));
    }
}

impl<'a> InputIndexer for Utf8Input<'a> {
    type Position = DefPosition<'a>;
    type Element = char;
    type CharProps = matchers::UTF8CharProperties;
    const CODE_UNITS_ARE_BYTES: bool = true;

    #[inline(always)]
    fn unicode(&self) -> bool {
        self.unicode
    }

    #[inline(always)]
    fn subinput(&self, range: ops::Range<Self::Position>) -> Self {
        Self::new(self.str_slice(range), self.unicode)
    }

    #[inline(always)]
    fn next_right(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        self.debug_assert_boundary(*pos);
        if *pos == self.right_end() {
            return None;
        }

        let b0 = self.getb(*pos);
        if b0 < 128 {
            *pos += 1;
            return Some(b0 as Self::Element);
        }

        // Multibyte case.
        let len = utf8_seq_len(b0);
        let codepoint = match len {
            2 => utf8_w2(b0, self.getb(*pos + 1)),
            3 => utf8_w3(b0, self.getb(*pos + 1), self.getb(*pos + 2)),
            4 => utf8_w4(
                b0,
                self.getb(*pos + 1),
                self.getb(*pos + 2),
                self.getb(*pos + 3),
            ),
            _ => rs_unreachable!("Invalid utf8 sequence length"),
        };
        *pos += len;
        if let Some(c) = core::char::from_u32(codepoint) {
            Some(c)
        } else {
            rs_unreachable!("Should have decoded a valid char from utf8 sequence");
        }
    }

    #[inline(always)]
    fn next_right_pos(&self, mut pos: Self::Position) -> Option<Self::Position> {
        self.debug_assert_boundary(pos);
        if pos == self.right_end() {
            return None;
        }

        let b0 = self.getb(pos);
        if b0 < 128 {
            return Some(pos + 1);
        }

        // Multibyte case.
        pos += utf8_seq_len(b0);
        self.debug_assert_boundary(pos);
        Some(pos)
    }

    #[inline(always)]
    fn next_left(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        self.debug_assert_boundary(*pos);
        if *pos == self.left_end() {
            return None;
        }

        let z = self.getb(*pos - 1);
        if z < 128 {
            *pos -= 1;
            return Some(z as Self::Element);
        }

        // Multibyte case.
        // bytes are w x y z, with 'pos' pointing after z.
        let codepoint;
        let y = self.getb(*pos - 2);
        if !is_utf8_continuation(y) {
            codepoint = utf8_w2(y, z);
            *pos -= 2;
        } else {
            let x = self.getb(*pos - 3);
            if !is_utf8_continuation(x) {
                codepoint = utf8_w3(x, y, z);
                *pos -= 3;
            } else {
                let w = self.getb(*pos - 4);
                codepoint = utf8_w4(w, x, y, z);
                *pos -= 4;
            }
        }
        self.debug_assert_boundary(*pos);
        if let Some(c) = core::char::from_u32(codepoint) {
            Some(c)
        } else {
            rs_unreachable!("Should have decoded a valid char from utf8 sequence");
        }
    }

    #[inline(always)]
    fn next_left_pos(&self, mut pos: Self::Position) -> Option<Self::Position> {
        self.debug_assert_boundary(pos);
        if pos == self.left_end() {
            return None;
        }

        let z = self.getb(pos - 1);
        if z < 128 {
            pos -= 1;
            self.debug_assert_valid_pos(pos);
            return Some(pos);
        }

        if !is_utf8_continuation(self.getb(pos - 2)) {
            pos -= 2;
        } else if !is_utf8_continuation(self.getb(pos - 3)) {
            pos -= 3;
        } else {
            debug_assert!(!is_utf8_continuation(self.getb(pos - 4)));
            pos -= 4;
        }
        self.debug_assert_valid_pos(pos);
        Some(pos)
    }

    #[inline(always)]
    fn peek_byte_right(&self, pos: Self::Position) -> Option<u8> {
        self.debug_assert_valid_pos(pos);
        if pos == self.right_end() {
            None
        } else {
            Some(self.getb(pos))
        }
    }

    #[inline(always)]
    fn peek_byte_left(&self, pos: Self::Position) -> Option<u8> {
        self.debug_assert_valid_pos(pos);
        if pos == self.left_end() {
            None
        } else {
            Some(self.getb(pos - 1))
        }
    }

    #[inline(always)]
    fn try_move_right(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if self.right_end() - pos < amt {
            None
        } else {
            pos += amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn try_move_left(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if pos - self.left_end() < amt {
            None
        } else {
            pos -= amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[cfg(feature = "index-positions")]
    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(0)
    }

    #[cfg(feature = "index-positions")]
    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        Self::Position::new(self.bytelength())
    }

    #[cfg(not(feature = "index-positions"))]
    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(self.contents().as_ptr())
    }

    #[cfg(not(feature = "index-positions"))]
    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        self.left_end() + self.bytelength()
    }

    #[inline(always)]
    fn pos_to_offset(&self, pos: Self::Position) -> usize {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        pos - self.left_end()
    }

    #[inline(always)]
    fn find_bytes<Search: bytesearch::ByteSearcher>(
        &self,
        pos: Self::Position,
        search: &Search,
    ) -> Option<Self::Position> {
        let rem = self.slice(pos, self.right_end());
        let idx = search.find_in(rem)?;
        Some(pos + idx)
    }

    fn subrange_eq<Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        range: Range<Self::Position>,
    ) -> bool {
        let len = range.end - range.start;
        let (start, end) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                let start = *pos;
                *pos = end;
                (start, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            let end = *pos;
            *pos = start;
            (start, end)
        } else {
            return false;
        };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let new_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let new_range = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let old_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(range.start),
            end: self.pos_to_offset(range.end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let old_range =
            unsafe { core::slice::from_raw_parts(range.start.ptr(), range.end - range.start) };

        new_range == old_range
    }

    fn match_bytes<const N: usize, Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        bytes: &[u8; N],
    ) -> bool {
        let len = N;
        let (start, end) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                let start = *pos;
                *pos = end;
                (start, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            let end = *pos;
            *pos = start;
            (start, end)
        } else {
            return false;
        };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let new_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let new_range = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        bytes == new_range
    }
}

#[derive(Debug, Copy, Clone)]
pub struct AsciiInput<'a> {
    input: &'a [u8],
    unicode: bool,
}

impl<'a> AsciiInput<'a> {
    #[inline(always)]
    fn contents(&self) -> &[u8] {
        self.input
    }

    #[inline(always)]
    fn bytelength(&self) -> usize {
        self.input.len()
    }

    #[inline(always)]
    fn slice(
        &self,
        start: <Self as InputIndexer>::Position,
        end: <Self as InputIndexer>::Position,
    ) -> &[u8] {
        self.debug_assert_valid_pos(start);
        self.debug_assert_valid_pos(end);

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let res = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let res = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        debug_assert!(res.len() <= self.bytelength() && res.len() == end - start);
        res
    }

    pub fn new(s: &'a str, unicode: bool) -> Self {
        // The big idea of RefPosition is enforced here.
        <Self as InputIndexer>::Position::check_size();

        Self {
            input: s.as_bytes(),
            unicode,
        }
    }

    /// \return a byte at a given position.
    /// This asserts that we are not at the right end.
    #[inline(always)]
    fn getb(&self, pos: <Self as InputIndexer>::Position) -> u8 {
        debug_assert!(self.left_end() <= pos && pos < self.right_end());
        if cfg!(feature = "prohibit-unsafe") {
            self.contents()[self.pos_to_offset(pos)]
        } else {
            unsafe { *self.contents().get_unchecked(self.pos_to_offset(pos)) }
        }
    }

    #[inline(always)]
    fn debug_assert_valid_pos(&self, pos: <Self as InputIndexer>::Position) -> &Self {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        self
    }
}

impl<'a> InputIndexer for AsciiInput<'a> {
    type Position = DefPosition<'a>;
    type Element = u8;
    type CharProps = matchers::ASCIICharProperties;
    const CODE_UNITS_ARE_BYTES: bool = true;

    #[inline(always)]
    fn unicode(&self) -> bool {
        self.unicode
    }

    #[inline(always)]
    fn subinput(&self, range: ops::Range<Self::Position>) -> AsciiInput<'a> {
        self.debug_assert_valid_pos(range.start);
        self.debug_assert_valid_pos(range.end);
        debug_assert!(range.end >= range.start);
        AsciiInput {
            input: &self.input[core::ops::Range {
                start: self.pos_to_offset(range.start),
                end: self.pos_to_offset(range.end),
            }],
            unicode: self.unicode(),
        }
    }

    #[inline(always)]
    fn next_right(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        self.debug_assert_valid_pos(*pos);
        if *pos == self.right_end() {
            None
        } else {
            let c = self.getb(*pos);
            *pos += 1;
            self.debug_assert_valid_pos(*pos);
            Some(c)
        }
    }

    #[inline(always)]
    fn next_left(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        self.debug_assert_valid_pos(*pos);
        if *pos == self.left_end() {
            None
        } else {
            *pos -= 1;
            self.debug_assert_valid_pos(*pos);
            let c = self.getb(*pos);
            Some(c)
        }
    }

    #[inline(always)]
    fn next_right_pos(&self, pos: Self::Position) -> Option<Self::Position> {
        self.try_move_right(pos, 1)
    }

    #[inline(always)]
    fn next_left_pos(&self, pos: Self::Position) -> Option<Self::Position> {
        self.try_move_left(pos, 1)
    }

    #[inline(always)]
    fn peek_byte_right(&self, mut pos: Self::Position) -> Option<u8> {
        self.next_right(&mut pos)
    }

    #[inline(always)]
    fn peek_byte_left(&self, mut pos: Self::Position) -> Option<u8> {
        self.next_left(&mut pos)
    }

    #[cfg(feature = "index-positions")]
    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(0)
    }

    #[cfg(feature = "index-positions")]
    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        Self::Position::new(self.bytelength())
    }

    #[cfg(not(feature = "index-positions"))]
    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(self.contents().as_ptr())
    }

    #[cfg(not(feature = "index-positions"))]
    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        self.left_end() + self.bytelength()
    }

    #[inline(always)]
    fn pos_to_offset(&self, pos: Self::Position) -> usize {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        pos - self.left_end()
    }

    fn try_move_right(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if self.right_end() - pos < amt {
            None
        } else {
            pos += amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn try_move_left(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if pos - self.left_end() < amt {
            None
        } else {
            pos -= amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn find_bytes<Search: bytesearch::ByteSearcher>(
        &self,
        pos: Self::Position,
        search: &Search,
    ) -> Option<Self::Position> {
        let rem = self.slice(pos, self.right_end());
        let idx = search.find_in(rem)?;
        Some(pos + idx)
    }

    fn subrange_eq<Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        range: Range<Self::Position>,
    ) -> bool {
        let len = range.end - range.start;
        let (start, end) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                let start = *pos;
                *pos = end;
                (start, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            let end = *pos;
            *pos = start;
            (start, end)
        } else {
            return false;
        };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let new_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let new_range = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let old_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(range.start),
            end: self.pos_to_offset(range.end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let old_range =
            unsafe { core::slice::from_raw_parts(range.start.ptr(), range.end - range.start) };

        new_range == old_range
    }

    fn match_bytes<const N: usize, Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        bytes: &[u8; N],
    ) -> bool {
        let len = N;
        let (start, end) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                let start = *pos;
                *pos = end;
                (start, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            let end = *pos;
            *pos = start;
            (start, end)
        } else {
            return false;
        };

        #[cfg(any(feature = "index-positions", feature = "prohibit-unsafe"))]
        let new_range = &self.contents()[core::ops::Range {
            start: self.pos_to_offset(start),
            end: self.pos_to_offset(end),
        }];

        #[cfg(all(not(feature = "index-positions"), not(feature = "prohibit-unsafe")))]
        let new_range = unsafe { core::slice::from_raw_parts(start.ptr(), end - start) };

        bytes == new_range
    }
}

#[cfg(feature = "utf16")]
#[derive(Debug, Copy, Clone)]
pub struct Utf16Input<'a> {
    input: &'a [u16],
    unicode: bool,
}

#[cfg(feature = "utf16")]
impl<'a> Utf16Input<'a> {
    pub fn new(s: &'a [u16], unicode: bool) -> Self {
        Self { input: s, unicode }
    }

    #[inline(always)]
    fn debug_assert_valid_pos(&self, pos: <Self as InputIndexer>::Position) -> &Self {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        self
    }

    const SURROGATE_HIGH_START: u16 = 0xD800;
    const SURROGATE_HIGH_END: u16 = 0xDBFF;
    const SURROGATE_LOW_START: u16 = 0xDC00;
    const SURROGATE_LOW_END: u16 = 0xDFFF;

    #[inline(always)]
    fn is_high_surrogate(b: u16) -> bool {
        b >= Self::SURROGATE_HIGH_START && b <= Self::SURROGATE_HIGH_END
    }

    #[inline(always)]
    fn is_low_surrogate(b: u16) -> bool {
        b >= Self::SURROGATE_LOW_START && b <= Self::SURROGATE_LOW_END
    }

    #[inline(always)]
    fn code_point_from_surrogates(high: u16, low: u16) -> u32 {
        (((high & 0x3ff) as u32) << 10 | (low & 0x3ff) as u32) + 0x1_0000
    }
}

#[cfg(feature = "utf16")]
impl<'a> InputIndexer for Utf16Input<'a> {
    // Code-unit offsets contain no references and can use scratch storage across inputs.
    type Position = IndexPosition<'static>;
    type Element = u32;
    type CharProps = matchers::Utf16CharProperties;
    const CODE_UNITS_ARE_BYTES: bool = false;

    fn find_codepoint(&self, pos: Self::Position, needle: u32) -> Option<Self::Position> {
        if let Ok(unit) = <u16 as TryFrom<u32>>::try_from(needle)
            && !Self::is_high_surrogate(unit)
            && !Self::is_low_surrogate(unit)
        {
            let tail = &self.input[self.pos_to_offset(pos)..];
            return find_u16(tail, unit).map(|offset| pos + offset);
        }
        find_decoded_codepoint(self, pos, needle)
    }

    fn find_codepoint_pair(
        &self,
        pos: Self::Position,
        needles: [u32; 2],
    ) -> Option<Self::Position> {
        if let (Ok(a), Ok(b)) = (u16::try_from(needles[0]), u16::try_from(needles[1]))
            && !Self::is_high_surrogate(a)
            && !Self::is_low_surrogate(a)
            && !Self::is_high_surrogate(b)
            && !Self::is_low_surrogate(b)
        {
            let tail = &self.input[self.pos_to_offset(pos)..];
            return find_u16_2(tail, a, b).map(|offset| pos + offset);
        }
        find_decoded_codepoint_pair(self, pos, needles)
    }

    fn find_codepoint_triple(
        &self,
        pos: Self::Position,
        needles: [u32; 3],
    ) -> Option<Self::Position> {
        if let (Ok(a), Ok(b), Ok(c)) = (
            u16::try_from(needles[0]),
            u16::try_from(needles[1]),
            u16::try_from(needles[2]),
        ) && !Self::is_high_surrogate(a)
            && !Self::is_low_surrogate(a)
            && !Self::is_high_surrogate(b)
            && !Self::is_low_surrogate(b)
            && !Self::is_high_surrogate(c)
            && !Self::is_low_surrogate(c)
        {
            let tail = &self.input[self.pos_to_offset(pos)..];
            return find_u16_3(tail, a, b, c).map(|offset| pos + offset);
        }
        find_decoded_codepoint_triple(self, pos, needles)
    }

    fn find_ascii_bitmap(
        &self,
        pos: Self::Position,
        bitmap: &AsciiBitmap,
    ) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        tail.iter()
            .position(|&unit| unit < 128 && bitmap.contains(unit as u8))
            .map(|offset| pos + offset)
    }

    fn find_literal(
        &self,
        pos: Self::Position,
        literal: &PlainLiteral,
    ) -> Option<Range<Self::Position>> {
        if let Some(wide) = &literal.wide
            && wide.unicode_safe
        {
            let tail = &self.input[self.pos_to_offset(pos)..];
            let offset = if wide.units.len() == 1 {
                find_u16(tail, wide.units[0])?
            } else {
                find_u16_literal(tail, &wide.units)?
            };
            let start = pos + offset;
            return Some(start..start + wide.units.len());
        }
        find_decoded_literal(self, pos, literal)
    }

    #[inline(always)]
    fn unicode(&self) -> bool {
        self.unicode
    }

    #[inline(always)]
    fn subinput(&self, range: ops::Range<Self::Position>) -> Utf16Input<'a> {
        self.debug_assert_valid_pos(range.start);
        self.debug_assert_valid_pos(range.end);
        debug_assert!(range.end >= range.start);
        Utf16Input {
            input: &self.input[core::ops::Range {
                start: self.pos_to_offset(range.start),
                end: self.pos_to_offset(range.end),
            }],
            unicode: self.unicode(),
        }
    }

    #[inline(always)]
    fn next_right(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        let u1 = self.input.get(self.pos_to_offset(*pos)).copied()?;
        *pos += 1;

        // If the code unit is not a high surrogate, it is not the start of a surrogate pair.
        if !Self::is_high_surrogate(u1) {
            return Some(u1.into());
        }

        let Some(u2) = self.input.get(self.pos_to_offset(*pos)).copied() else {
            return Some(u1.into());
        };

        // If the code unit is not a low surrogate, it is not a surrogate pair.
        if !Self::is_low_surrogate(u2) {
            return Some(u1.into());
        }

        *pos += 1;
        Some(Self::code_point_from_surrogates(u1, u2))
    }

    #[inline(always)]
    fn next_left(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        let left_end = self.left_end();
        if *pos == left_end {
            return None;
        }

        let u2 = self.input.get(self.pos_to_offset(*pos - 1)).copied()?;
        *pos -= 1;

        // If the code unit is not a low surrogate, it is not the end of a surrogate pair.
        if *pos == left_end || !Self::is_low_surrogate(u2) {
            return Some(u2.into());
        }

        let Some(u1) = self.input.get(self.pos_to_offset(*pos - 1)).copied() else {
            return Some(u2.into());
        };

        // If the code unit is not a high surrogate, it is not a surrogate pair.
        if !Self::is_high_surrogate(u1) {
            return Some(u2.into());
        }

        *pos -= 1;
        Some(Self::code_point_from_surrogates(u1, u2))
    }

    #[inline(always)]
    fn next_right_pos(&self, mut pos: Self::Position) -> Option<Self::Position> {
        let u1 = self.input.get(self.pos_to_offset(pos)).copied()?;
        pos += 1;

        // If the code unit is not a high surrogate, it is not the start of a surrogate pair.
        if !Self::is_high_surrogate(u1) {
            return Some(pos);
        }

        let Some(u2) = self.input.get(self.pos_to_offset(pos)).copied() else {
            return Some(pos);
        };

        // If the code unit is not a low surrogate, it is not a surrogate pair.
        if !Self::is_low_surrogate(u2) {
            return Some(pos);
        }

        pos += 1;

        Some(pos)
    }

    #[inline(always)]
    fn next_left_pos(&self, mut pos: Self::Position) -> Option<Self::Position> {
        let left_end = self.left_end();
        if pos == left_end {
            return None;
        }

        let u2 = self.input.get(self.pos_to_offset(pos - 1)).copied()?;
        pos -= 1;

        // If the code unit is not a low surrogate, it is not the end of a surrogate pair.
        if pos == left_end || !Self::is_low_surrogate(u2) {
            return Some(pos);
        }

        let Some(u1) = self.input.get(self.pos_to_offset(pos - 1)).copied() else {
            return Some(pos);
        };

        // If the code unit is not a high surrogate, it is not a surrogate pair.
        if !Self::is_high_surrogate(u1) {
            return Some(pos);
        }

        pos -= 1;
        Some(pos)
    }

    #[inline(always)]
    fn peek_byte_right(&self, _pos: Self::Position) -> Option<u8> {
        panic!("Should never be inspecting bytes for utf16");
    }

    #[inline(always)]
    fn peek_byte_left(&self, _pos: Self::Position) -> Option<u8> {
        panic!("Should never be inspecting bytes for utf16");
    }

    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(0)
    }

    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        Self::Position::new(self.input.len())
    }

    #[inline(always)]
    fn pos_to_offset(&self, pos: Self::Position) -> usize {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        pos - self.left_end()
    }

    fn try_move_right(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if self.right_end() - pos < amt {
            None
        } else {
            pos += amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn try_move_left(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if pos - self.left_end() < amt {
            None
        } else {
            pos -= amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn find_bytes<Search: bytesearch::ByteSearcher>(
        &self,
        _pos: Self::Position,
        _search: &Search,
    ) -> Option<Self::Position> {
        panic!("Should never be finding bytes for utf16");
    }

    fn subrange_eq<Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        range: Range<Self::Position>,
    ) -> bool {
        let len = range.end - range.start;
        let (start, end, next_pos) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                (*pos, end, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            (start, *pos, start)
        } else {
            return false;
        };

        let start_off = self.pos_to_offset(start);
        let end_off = self.pos_to_offset(end);
        let new_range = &self.input[start_off..end_off];
        let old_range = &self.input[self.pos_to_offset(range.start)..self.pos_to_offset(range.end)];

        if new_range != old_range {
            return false;
        }

        // In Unicode mode, a non-empty backreference match must not split a surrogate pair
        // at either boundary (e.g. a lone lead surrogate matching the lead half of a pair,
        // or a lone trail surrogate matching the trail half of a pair).
        if start_off < end_off {
            if start_off > 0
                && Self::is_high_surrogate(self.input[start_off - 1])
                && Self::is_low_surrogate(self.input[start_off])
            {
                return false;
            }
            if end_off < self.input.len()
                && Self::is_high_surrogate(self.input[end_off - 1])
                && Self::is_low_surrogate(self.input[end_off])
            {
                return false;
            }
        }

        *pos = next_pos;
        true
    }

    fn match_bytes<const N: usize, Dir: Direction>(
        &self,
        _dir: Dir,
        _pos: &mut Self::Position,
        _bytes: &[u8; N],
    ) -> bool {
        panic!("Should never be matching bytes for utf16");
    }
}

#[cfg(feature = "utf16")]
#[derive(Debug, Copy, Clone)]
pub struct FixedWidthInput<'a, Unit> {
    input: &'a [Unit],
    unicode: bool,
}

#[cfg(feature = "utf16")]
pub type Ucs2Input<'a> = FixedWidthInput<'a, u16>;

#[cfg(feature = "utf16")]
pub type Latin1Input<'a> = FixedWidthInput<'a, u8>;

#[cfg(feature = "utf16")]
impl<'a, Unit: FixedWidthUnit> FixedWidthInput<'a, Unit> {
    pub fn new(s: &'a [Unit], unicode: bool) -> Self {
        Self { input: s, unicode }
    }

    #[inline(always)]
    fn debug_assert_valid_pos(&self, pos: <Self as InputIndexer>::Position) -> &Self {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        self
    }
}

#[cfg(feature = "utf16")]
impl<'a, Unit: FixedWidthUnit> InputIndexer for FixedWidthInput<'a, Unit> {
    // Code-unit offsets contain no references and can use scratch storage across inputs.
    type Position = IndexPosition<'static>;
    type Element = u32;
    type CharProps = matchers::Utf16CharProperties;
    const CODE_UNITS_ARE_BYTES: bool = false;
    const FIXED_WIDTH: bool = true;

    #[inline(always)]
    fn unicode(&self) -> bool {
        self.unicode
    }

    #[inline(always)]
    fn subinput(&self, range: ops::Range<Self::Position>) -> Self {
        self.debug_assert_valid_pos(range.start);
        self.debug_assert_valid_pos(range.end);
        debug_assert!(range.end >= range.start);
        Self {
            input: &self.input[core::ops::Range {
                start: self.pos_to_offset(range.start),
                end: self.pos_to_offset(range.end),
            }],
            unicode: self.unicode(),
        }
    }

    #[inline(always)]
    fn next_right(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        let u1 = self.input.get(self.pos_to_offset(*pos)).copied()?;
        *pos += 1;

        Some(u1.into())
    }

    #[inline(always)]
    fn next_left(&self, pos: &mut Self::Position) -> Option<Self::Element> {
        if *pos == self.left_end() {
            return None;
        }

        let u2 = self.input.get(self.pos_to_offset(*pos - 1)).copied()?;
        *pos -= 1;

        Some(u2.into())
    }

    #[inline(always)]
    fn next_right_pos(&self, pos: Self::Position) -> Option<Self::Position> {
        self.try_move_right(pos, 1)
    }

    #[inline(always)]
    fn next_left_pos(&self, pos: Self::Position) -> Option<Self::Position> {
        self.try_move_left(pos, 1)
    }

    fn find_codepoint(&self, pos: Self::Position, needle: u32) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        Unit::find(tail, needle).map(|offset| pos + offset)
    }

    fn find_codepoint_pair(
        &self,
        pos: Self::Position,
        needles: [u32; 2],
    ) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        Unit::find_pair(tail, needles).map(|offset| pos + offset)
    }

    fn find_codepoint_triple(
        &self,
        pos: Self::Position,
        needles: [u32; 3],
    ) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        Unit::find_triple(tail, needles).map(|offset| pos + offset)
    }

    fn find_ascii_bitmap(
        &self,
        pos: Self::Position,
        bitmap: &AsciiBitmap,
    ) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        Unit::find_ascii_bitmap(tail, bitmap).map(|offset| pos + offset)
    }

    fn find_bracket(
        &self,
        pos: Self::Position,
        bracket: &CompiledBracket,
    ) -> Option<Self::Position> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        Unit::find_bracket(tail, bracket).map(|offset| pos + offset)
    }

    fn match_literal(&self, pos: Self::Position, codepoints: &[u32]) -> Option<Self::Position> {
        let end = self.try_move_right(pos, codepoints.len())?;
        self.input[self.pos_to_offset(pos)..self.pos_to_offset(end)]
            .iter()
            .zip(codepoints)
            .all(|(&unit, &cp)| unit.into() == cp)
            .then_some(end)
    }

    fn find_literal(
        &self,
        pos: Self::Position,
        literal: &PlainLiteral,
    ) -> Option<Range<Self::Position>> {
        let tail = &self.input[self.pos_to_offset(pos)..];
        let start = pos + Unit::find_literal(tail, literal)?;
        Some(start..start + literal.codepoints.len())
    }

    #[inline(always)]
    fn scan_non_line_terminator(
        &self,
        pos: Self::Position,
        limit: usize,
    ) -> Option<Self::Position> {
        let rem = &self.input[self.pos_to_offset(pos)..];
        let slice = &rem[..limit.min(rem.len())];
        Some(pos + Unit::scan_non_line_terminator(slice))
    }

    #[inline(always)]
    fn scan_ascii_bitmap(
        &self,
        pos: Self::Position,
        limit: usize,
        bitmap: &AsciiBitmap,
    ) -> Option<Self::Position> {
        let rem = &self.input[self.pos_to_offset(pos)..];
        let slice = &rem[..limit.min(rem.len())];
        Some(pos + Unit::scan_ascii_bitmap(slice, bitmap))
    }

    #[inline(always)]
    fn scan_bracket(
        &self,
        pos: Self::Position,
        limit: usize,
        bracket: &CompiledBracket,
    ) -> Option<Self::Position> {
        let rem = &self.input[self.pos_to_offset(pos)..];
        let slice = &rem[..limit.min(rem.len())];
        Some(pos + Unit::scan_bracket(slice, bracket))
    }

    #[inline(always)]
    fn scan_char(&self, pos: Self::Position, limit: usize, ch: u32) -> Option<Self::Position> {
        let rem = &self.input[self.pos_to_offset(pos)..];
        let slice = &rem[..limit.min(rem.len())];
        Some(pos + Unit::scan_char(slice, ch))
    }

    #[inline(always)]
    fn find_codepoint_in(
        &self,
        start: Self::Position,
        end_inclusive: Self::Position,
        ch: u32,
    ) -> Option<Option<Self::Position>> {
        let lo = self.pos_to_offset(start);
        let hi = (self.pos_to_offset(end_inclusive) + 1).min(self.input.len());
        if lo >= hi {
            return Some(None);
        }
        Some(Unit::find(&self.input[lo..hi], ch).map(|off| start + off))
    }

    #[inline(always)]
    fn rfind_codepoint_in(
        &self,
        start: Self::Position,
        end_inclusive: Self::Position,
        ch: u32,
    ) -> Option<Option<Self::Position>> {
        let lo = self.pos_to_offset(start);
        let hi = (self.pos_to_offset(end_inclusive) + 1).min(self.input.len());
        if lo >= hi {
            return Some(None);
        }
        Some(Unit::rfind(&self.input[lo..hi], ch).map(|off| start + off))
    }

    #[inline(always)]
    fn peek_byte_right(&self, _pos: Self::Position) -> Option<u8> {
        panic!("Should never be inspecting bytes for fixed-width input");
    }

    #[inline(always)]
    fn peek_byte_left(&self, _pos: Self::Position) -> Option<u8> {
        panic!("Should never be inspecting bytes for fixed-width input");
    }

    #[inline(always)]
    fn left_end(&self) -> Self::Position {
        Self::Position::new(0)
    }

    #[inline(always)]
    fn right_end(&self) -> Self::Position {
        Self::Position::new(self.input.len())
    }

    #[inline(always)]
    fn pos_to_offset(&self, pos: Self::Position) -> usize {
        debug_assert!(self.left_end() <= pos && pos <= self.right_end());
        pos - self.left_end()
    }

    fn try_move_right(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if self.right_end() - pos < amt {
            None
        } else {
            pos += amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn try_move_left(&self, mut pos: Self::Position, amt: usize) -> Option<Self::Position> {
        self.debug_assert_valid_pos(pos);
        if pos - self.left_end() < amt {
            None
        } else {
            pos -= amt;
            self.debug_assert_valid_pos(pos);
            Some(pos)
        }
    }

    #[inline(always)]
    fn find_bytes<Search: bytesearch::ByteSearcher>(
        &self,
        _pos: Self::Position,
        _search: &Search,
    ) -> Option<Self::Position> {
        panic!("Should never be finding bytes for fixed-width input");
    }

    fn subrange_eq<Dir: Direction>(
        &self,
        _dir: Dir,
        pos: &mut Self::Position,
        range: Range<Self::Position>,
    ) -> bool {
        let len = range.end - range.start;
        let (start, end) = if Dir::FORWARD {
            if let Some(end) = self.try_move_right(*pos, len) {
                let start = *pos;
                *pos = end;
                (start, end)
            } else {
                return false;
            }
        } else if let Some(start) = self.try_move_left(*pos, len) {
            let end = *pos;
            *pos = start;
            (start, end)
        } else {
            return false;
        };

        let new_range = &self.input[self.pos_to_offset(start)..self.pos_to_offset(end)];
        let old_range = &self.input[self.pos_to_offset(range.start)..self.pos_to_offset(range.end)];

        new_range == old_range
    }

    fn match_bytes<const N: usize, Dir: Direction>(
        &self,
        _dir: Dir,
        _pos: &mut Self::Position,
        _bytes: &[u8; N],
    ) -> bool {
        panic!("Should never be matching bytes for fixed-width input");
    }
}

#[cfg(all(test, feature = "utf16"))]
#[test]
fn utf16_search_returns_the_first_lane_at_every_alignment() {
    let mut units = [0x00ff; 64];
    for start in 0..8 {
        for end in start..=units.len() {
            assert_eq!(find_u16(&units[start..end], 0xff00), None);
            for hit in start..end {
                units[hit] = 0xff00;
                units[end - 1] = 0xff00;
                assert_eq!(find_u16(&units[start..end], 0xff00), Some(hit - start));
                units[hit] = 0x00ff;
                units[end - 1] = 0x00ff;
            }
        }
    }
}

use std::{
    fmt::Display,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use boa_ast::Position;

mod builder;

use boa_gc::{Finalize, Trace};
use boa_string::JsString;
pub(crate) use builder::SourceMapBuilder;

use crate::SpannedSourceText;

#[cfg(test)]
mod tests;

/// Source information.
#[derive(Debug, Default, Clone, Finalize, Trace)]
// SAFETY: Nothing in Inner needs tracing, so this is safe.
#[boa_gc(unsafe_empty_trace)]
pub(crate) struct SourceInfo {
    inner: Rc<Inner>,
}

impl SourceInfo {
    pub(crate) fn new(
        source_map: SourceMap,
        function_name: JsString,
        source_text_spanned: SpannedSourceText,
    ) -> Self {
        Self {
            inner: Rc::new(Inner {
                map: source_map,
                function_name,
                text_spanned: source_text_spanned,
            }),
        }
    }

    pub(crate) fn map(&self) -> &SourceMap {
        &self.inner.map
    }

    pub(crate) fn function_name(&self) -> &JsString {
        &self.inner.function_name
    }

    pub(crate) fn text_spanned(&self) -> &SpannedSourceText {
        &self.inner.text_spanned
    }
}

#[derive(Debug, Default, Clone)]
struct Inner {
    map: SourceMap,
    function_name: JsString,

    text_spanned: SpannedSourceText,
}

/// Bytecode to source code mapping.
///
/// The map is a list of entries, sorted by `pc`. Each entry gives the position of the
/// instructions from its `pc` up to the `pc` of the next entry.
///
/// The entries are stored as a stream of variable-length integers, because most entries
/// differ from the one before by a small amount. An entry takes three or four bytes, where
/// an [`Entry`] takes twelve. See [`SourceMap::new`] for the format.
#[derive(Debug, Default, Clone)]
pub(crate) struct SourceMap {
    /// The number of checkpoints, then the checkpoints, then the entries.
    encoded: Arc<[u8]>,
    path: SourcePath,
}

/// The number of entries from one checkpoint to the next. A lookup decodes at most this
/// many entries.
const ENTRIES_PER_CHECKPOINT: usize = 32;

/// The size of a checkpoint: the `pc` of its entry and the offset of the entry in the
/// stream, as two little-endian `u32`s.
const CHECKPOINT_SIZE: usize = 8;

impl SourceMap {
    /// Encodes `entries`, which must be sorted by `pc`.
    ///
    /// The encoding starts with the number of checkpoints, as a variable-length integer.
    /// A checkpoint follows for every [`ENTRIES_PER_CHECKPOINT`] entries after the first
    /// ones. Then come the entries. Each entry is encoded against the state left by the one
    /// before, or against a state of zeros when it starts a checkpoint:
    /// - the `pc` minus the previous `pc`.
    /// - `0` for no position. Otherwise the line minus the previous line, in zigzag
    ///   encoding, plus one.
    /// - With a position, the column minus the previous column in zigzag encoding when the
    ///   line is the same, or else the column.
    ///
    /// The previous line and column are those of the last entry with a position.
    pub(crate) fn new(entries: &[Entry], path: SourcePath) -> Self {
        debug_assert!(entries.is_sorted_by_key(|entry| entry.pc));
        let checkpoints = entries.len().saturating_sub(1) / ENTRIES_PER_CHECKPOINT;
        let mut stream = Vec::with_capacity(entries.len() * 4);
        let mut table = Vec::with_capacity(checkpoints * CHECKPOINT_SIZE);
        let mut state = DecoderState::default();
        for (index, entry) in entries.iter().enumerate() {
            if index > 0 && index.is_multiple_of(ENTRIES_PER_CHECKPOINT) {
                state = DecoderState::default();
                let offset = u32::try_from(stream.len()).expect("a source map is under 4 GiB");
                table.extend_from_slice(&entry.pc.to_le_bytes());
                table.extend_from_slice(&offset.to_le_bytes());
            }
            state.encode(*entry, &mut stream);
        }
        let mut encoded = Vec::with_capacity(5 + table.len() + stream.len());
        write_varint(&mut encoded, checkpoints as u64);
        encoded.extend_from_slice(&table);
        encoded.extend_from_slice(&stream);
        Self {
            encoded: encoded.into(),
            path,
        }
    }

    /// Returns the shared encoded source-map byte buffer.
    pub(crate) fn encoded(&self) -> &Arc<[u8]> {
        &self.encoded
    }

    /// Reconstructs a [`SourceMap`] sharing an existing encoded buffer.
    pub(crate) const fn from_encoded(encoded: Arc<[u8]>, path: SourcePath) -> Self {
        Self { encoded, path }
    }

    /// Returns the size of the encoded entries in bytes.
    #[cfg(test)]
    pub(crate) fn encoded_len(&self) -> usize {
        self.encoded.len()
    }

    /// Returns whether the map has no entries.
    pub(crate) fn is_empty(&self) -> bool {
        self.stream().1.is_empty()
    }

    /// Returns the entries, in order of `pc`.
    pub(crate) fn entries(&self) -> impl Iterator<Item = Entry> + '_ {
        let (checkpoints, stream) = self.stream();
        Entries {
            stream,
            offset: 0,
            index: 0,
            state: DecoderState::default(),
            checkpoints,
        }
    }

    /// Returns the position of the instruction at `pc`: that of the last entry whose `pc` is
    /// not greater than `pc`.
    pub(crate) fn find(&self, pc: u32) -> Option<Position> {
        let (checkpoints, stream) = self.stream();
        // The checkpoints are sorted by `pc`. Start at the last one that is not after `pc`.
        let mut low = 0;
        let mut high = checkpoints.len() / CHECKPOINT_SIZE;
        while low < high {
            let mid = low.midpoint(high);
            if read_u32(checkpoints, mid * CHECKPOINT_SIZE) <= pc {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let (mut offset, mut remaining) = match low {
            0 => (0, ENTRIES_PER_CHECKPOINT),
            checkpoint => {
                let at = (checkpoint - 1) * CHECKPOINT_SIZE;
                (
                    read_u32(checkpoints, at + 4) as usize,
                    ENTRIES_PER_CHECKPOINT,
                )
            }
        };
        let mut state = DecoderState::default();
        let mut found = None;
        while remaining > 0 && offset < stream.len() {
            let entry = state.decode(stream, &mut offset);
            if entry.pc > pc {
                break;
            }
            found = Some(entry.position);
            remaining -= 1;
        }
        found.flatten()
    }

    pub(crate) fn path(&self) -> &SourcePath {
        &self.path
    }

    /// Splits the encoding into the checkpoints and the stream of entries.
    fn stream(&self) -> (&[u8], &[u8]) {
        if self.encoded.is_empty() {
            return (&[], &[]);
        }
        let mut offset = 0;
        let checkpoints = read_varint(&self.encoded, &mut offset) as usize;
        let end = offset + checkpoints * CHECKPOINT_SIZE;
        (&self.encoded[offset..end], &self.encoded[end..])
    }
}

/// The entries of a [`SourceMap`], decoded in order.
struct Entries<'a> {
    stream: &'a [u8],
    offset: usize,
    index: usize,
    state: DecoderState,
    checkpoints: &'a [u8],
}

impl Iterator for Entries<'_> {
    type Item = Entry;

    fn next(&mut self) -> Option<Entry> {
        if self.offset >= self.stream.len() {
            return None;
        }
        if self.index > 0 && self.index.is_multiple_of(ENTRIES_PER_CHECKPOINT) {
            debug_assert_eq!(
                read_u32(
                    self.checkpoints,
                    (self.index / ENTRIES_PER_CHECKPOINT - 1) * CHECKPOINT_SIZE + 4
                ) as usize,
                self.offset
            );
            self.state = DecoderState::default();
        }
        self.index += 1;
        Some(self.state.decode(self.stream, &mut self.offset))
    }
}

/// What an entry of a [`SourceMap`] is encoded against: the `pc` of the entry before it, and
/// the last position.
#[derive(Debug, Default, Clone, Copy)]
struct DecoderState {
    pc: u32,
    line: u32,
    column: u32,
}

impl DecoderState {
    fn encode(&mut self, entry: Entry, out: &mut Vec<u8>) {
        write_varint(out, u64::from(entry.pc - self.pc));
        self.pc = entry.pc;
        let Some(position) = entry.position else {
            out.push(0);
            return;
        };
        let (line, column) = (position.line_number(), position.column_number());
        let line_delta = i64::from(line) - i64::from(self.line);
        write_varint(out, zigzag(line_delta) + 1);
        if line_delta == 0 {
            write_varint(out, zigzag(i64::from(column) - i64::from(self.column)));
        } else {
            write_varint(out, u64::from(column));
        }
        self.line = line;
        self.column = column;
    }

    fn decode(&mut self, stream: &[u8], offset: &mut usize) -> Entry {
        // The values were encoded from `u32`s, so the casts restore them.
        #[allow(clippy::cast_possible_truncation)]
        let pc = self.pc + read_varint(stream, offset) as u32;
        self.pc = pc;
        let head = read_varint(stream, offset);
        if head == 0 {
            return Entry { pc, position: None };
        }
        let line_delta = unzigzag(head - 1);
        let column = read_varint(stream, offset);
        #[allow(clippy::cast_possible_truncation)]
        let (line, column) = if line_delta == 0 {
            (
                self.line,
                (i64::from(self.column) + unzigzag(column)) as u32,
            )
        } else {
            ((i64::from(self.line) + line_delta) as u32, column as u32)
        };
        self.line = line;
        self.column = column;
        Entry {
            pc,
            position: Some(Position::new(line, column)),
        }
    }
}

#[allow(clippy::cast_sign_loss)]
const fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

#[allow(clippy::cast_possible_wrap)]
const fn unzigzag(value: u64) -> i64 {
    (value >> 1) as i64 ^ -((value & 1) as i64)
}

/// Writes `value` in LEB128: seven bits per byte, the high bit set on all bytes but the last.
#[allow(clippy::cast_possible_truncation)]
fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn read_varint(bytes: &[u8], offset: &mut usize) -> u64 {
    let mut value = 0;
    let mut shift = 0;
    loop {
        let byte = bytes[*offset];
        *offset += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return value;
        }
        shift += 7;
    }
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entry {
    /// Represents the start of a bytecode range that falls under the given position.
    ///
    /// The end of the range is the pc of the next entry.
    /// If the entry is the last, the end of the range is [`u32::MAX`].
    pub(crate) pc: u32,

    /// Source code [`Position`].
    pub(crate) position: Option<Position>,
}

/// The Path and type of [`boa_engine::Source`]. This applies to functions and objects.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum SourcePath {
    /// There was no source associated with this call.
    #[default]
    None,
    /// The source is from an `eval()` call.
    // TODO: Could add more information, like path in which the eval is located.
    Eval,
    /// The source is from a `JSON.parse()` call.
    // TODO: Could add more information, like path in which the JSON.parse is located.
    Json,
    /// The source is from a file or module. This contains the [`Path`] of the
    /// module (e.g. the absolute file path).
    Path(Rc<Path>),
}

impl From<Option<PathBuf>> for SourcePath {
    fn from(value: Option<PathBuf>) -> Self {
        match value {
            None => Self::None,
            Some(path) => Self::Path(path.into()),
        }
    }
}

impl From<Option<Rc<Path>>> for SourcePath {
    fn from(value: Option<Rc<Path>>) -> Self {
        match value {
            None => Self::None,
            Some(path) => Self::Path(path),
        }
    }
}

impl Display for SourcePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourcePath::None => f.write_str("unknown at "),
            SourcePath::Eval => f.write_str("eval at "),
            SourcePath::Json => f.write_str("json at "),
            SourcePath::Path(path) => write!(f, "{}", path.display()),
        }
    }
}

/// A struct containing information about native source code.
///
/// # Note
///
/// If the `native-backtrace` feature is not enabled the this becomes [zero sized type][zst].
///
/// [zst]: https://doc.rust-lang.org/nomicon/exotic-sizes.html#zero-sized-types-zsts
#[derive(Debug, Clone, Copy)]
pub struct NativeSourceInfo {
    #[cfg(feature = "native-backtrace")]
    inner: &'static std::panic::Location<'static>,

    #[cfg(not(feature = "native-backtrace"))]
    inner: std::marker::PhantomData<()>,
}

impl NativeSourceInfo {
    /// Returns the source location of the caller of this function.
    ///
    /// If that function’s caller is annotated with `#[track_caller]`, then its call
    /// location will be returned, and so on up the stack to the first call within
    /// a non-tracked function body.
    #[inline]
    #[must_use]
    #[cfg_attr(feature = "native-backtrace", track_caller)]
    pub const fn caller() -> Self {
        Self {
            #[cfg(feature = "native-backtrace")]
            inner: std::panic::Location::caller(),

            #[cfg(not(feature = "native-backtrace"))]
            inner: std::marker::PhantomData,
        }
    }

    /// Return a [`std::panic::Location`].
    ///
    /// # Note
    ///
    /// If the `native-backtrace` feature is not enabled, then this always returns [`None`].
    #[inline]
    #[must_use]
    pub const fn as_location(self) -> Option<&'static std::panic::Location<'static>> {
        #[cfg(feature = "native-backtrace")]
        return Some(self.inner);

        #[cfg(not(feature = "native-backtrace"))]
        return None;
    }
}

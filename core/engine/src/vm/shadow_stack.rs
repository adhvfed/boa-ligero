use std::fmt::{self, Display};

use boa_gc::{Finalize, Trace};
use boa_string::JsString;
use thin_vec::ThinVec;

use super::{
    CallFrame,
    source_info::{NativeSourceInfo, SourceInfo},
};
use crate::{
    JsObject, error::StackFrame, native_function::NativeFunctionObject, realm::Realm,
    vm::SourcePath,
};

/// The entries of a stack, from the outermost to the innermost.
#[derive(Debug, Default, Clone, Trace, Finalize)]
pub(crate) struct Backtrace {
    // SAFETY: Nothing in `ShadowEntry` requires trace, so this is safe.
    #[unsafe_ignore_trace]
    stack: ThinVec<ShadowEntry>,
}

impl Backtrace {
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &ShadowEntry> {
        self.stack.iter()
    }

    /// The entries as frames of the public API, from the innermost to the outermost.
    pub(crate) fn stack_frames(&self) -> Vec<StackFrame> {
        self.stack
            .iter()
            .rev()
            .map(ShadowEntry::to_stack_frame)
            .collect()
    }
}

#[derive(Debug, Clone, Trace, Finalize)]
pub(crate) enum ErrorStack {
    Position(#[unsafe_ignore_trace] ShadowEntry),
    Backtrace(#[unsafe_ignore_trace] Backtrace),
}

impl ErrorStack {
    pub(crate) fn backtrace(&self) -> Option<&Backtrace> {
        match self {
            Self::Backtrace(bt) => Some(bt),
            Self::Position(_) => None,
        }
    }

    /// The entry that the text of the error shows: the innermost bytecode entry, which is the
    /// JavaScript code that threw or that called the native function that threw. An error
    /// that no JavaScript code is part of shows its innermost entry.
    pub(crate) fn position(&self) -> Option<&ShadowEntry> {
        match self {
            Self::Position(position) => Some(position),
            Self::Backtrace(bt) => bt
                .iter()
                .rev()
                .find(|entry| matches!(entry, ShadowEntry::Bytecode { .. }))
                .or_else(|| bt.iter().next_back()),
        }
    }

    pub(crate) fn is_backtrace(&self) -> bool {
        matches!(self, Self::Backtrace(_))
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ShadowEntry {
    Native {
        function_name: Option<JsString>,
        source_info: NativeSourceInfo,
    },
    Bytecode {
        pc: u32,
        source_info: SourceInfo,
    },
}

impl ShadowEntry {
    /// The entry as a frame of the public API.
    pub(crate) fn to_stack_frame(&self) -> StackFrame {
        match self {
            Self::Native { function_name, .. } => StackFrame {
                function_name: function_name.clone().unwrap_or_default(),
                path: SourcePath::None,
                position: None,
                is_native: true,
            },
            Self::Bytecode { pc, source_info } => StackFrame {
                function_name: source_info.function_name().clone(),
                path: source_info.map().path().clone(),
                position: source_info.map().find(*pc),
                is_native: false,
            },
        }
    }

    /// Create a display wrapper for this entry.
    ///
    /// # Arguments
    ///
    /// * `show_function_name` - Whether to include the function name in the output.
    pub(crate) fn display(&self, show_function_name: bool) -> DisplayShadowEntry<'_> {
        DisplayShadowEntry {
            entry: self,
            show_function_name,
        }
    }
}

/// Helper struct to format a shadow entry for display.
pub(crate) struct DisplayShadowEntry<'a> {
    entry: &'a ShadowEntry,
    show_function_name: bool,
}

impl Display for DisplayShadowEntry<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.entry {
            ShadowEntry::Native {
                function_name,
                source_info,
            } => {
                if self.show_function_name {
                    if let Some(function_name) = function_name
                        && !function_name.is_empty()
                    {
                        write!(f, "{}", function_name.to_std_string_escaped())?;
                    } else {
                        f.write_str("<anonymous>")?;
                    }
                }

                if let Some(loc) = source_info.as_location() {
                    write!(
                        f,
                        " (native at {}:{}:{})",
                        loc.file(),
                        loc.line(),
                        loc.column()
                    )?;
                } else {
                    f.write_str(" (native)")?;
                }
            }
            ShadowEntry::Bytecode { pc, source_info } => {
                if self.show_function_name {
                    // Top-level code has the name `<main>` or `<eval>`, so an empty name
                    // is a function without a name.
                    let has_function_name = !source_info.function_name().is_empty();
                    if has_function_name {
                        write!(f, "{}", source_info.function_name().to_std_string_escaped())?;
                    } else {
                        f.write_str("<anonymous>")?;
                    }
                }
                f.write_str(" (")?;

                source_info.map().path().fmt(f)?;

                if let Some(position) = source_info.map().find(*pc) {
                    write!(
                        f,
                        ":{}:{}",
                        position.line_number(),
                        position.column_number()
                    )?;
                } else {
                    f.write_str(":?:?")?;
                }
                f.write_str(")")?;
            }
        }
        Ok(())
    }
}

/// A native function that is running.
#[derive(Debug, Clone)]
struct NativeEntry {
    /// The number of frames when the call started. The entry sits above the last of them.
    depth: usize,
    /// Index in `ShadowStack::natives` of the first entry in the current uninterrupted
    /// chain of native calls. Never crosses a JavaScript frame, including a proper tail call.
    chain_start: usize,
    /// The native function object. The entry keeps it alive while it runs.
    function: JsObject,
    /// The realm that was current when the call started, if the call switched realms.
    /// `None` means the call ran in its caller's realm without switching.
    caller_realm: Option<Realm>,
    source_info: NativeSourceInfo,
}

impl NativeEntry {
    /// The name of the function. The name of a native function does not change after it is
    /// built. A backtrace taken while the function object is mutably borrowed has no name.
    fn function_name(&self) -> Option<JsString> {
        let function = self
            .function
            .clone()
            .downcast::<NativeFunctionObject>()
            .ok()?;
        let name = function.try_borrow().ok()?.data().name.clone();
        Some(name)
    }
}

/// The native functions that are running.
///
/// The bytecode functions that are running are the frames of the VM. A backtrace
/// takes them from the frames and puts each native function above the frame that called
/// it, so a call to bytecode does not need to record anything here.
#[derive(Debug, Default, Clone)]
pub(crate) struct ShadowStack {
    natives: Vec<NativeEntry>,
    /// Lower bound in `natives` that a newly pushed native call may merge into as part of
    /// an uninterrupted native chain. Raised across proper tail calls that pop their
    /// JavaScript frame before invoking the callee.
    chain_floor: usize,
}

impl ShadowStack {
    /// Record a native function that a caller with `depth` frames started.
    /// Pass `Some(realm)` when the call switched realms, or `None` when it ran in the
    /// caller's current realm without switching.
    #[inline]
    pub(crate) fn push_native(
        &mut self,
        depth: usize,
        function: JsObject,
        caller_realm: Option<Realm>,
        native_source_info: NativeSourceInfo,
    ) {
        let index = self.natives.len();
        // A native function that calls another one without a frame between them
        // shares its chain entry and reports the call site of the inner one.
        let chain_start = if index > self.chain_floor
            && let Some(last) = self.natives.last_mut()
            && last.depth == depth
        {
            last.source_info = native_source_info;
            last.chain_start
        } else {
            index
        };
        self.natives.push(NativeEntry {
            depth,
            chain_start,
            function,
            caller_realm,
            source_info: native_source_info,
        });
    }

    /// Resolve the realm that was current when `self.natives[idx]` was invoked.
    #[inline]
    fn resolve_caller_realm<'a>(&'a self, idx: usize, frames: &'a [CallFrame]) -> &'a Realm {
        let entry = &self.natives[idx];
        if let Some(ref realm) = entry.caller_realm {
            return realm;
        }
        // If a later native call at the same frame depth switched realms, its saved
        // `caller_realm` is the realm that was active before the swap (i.e. ours).
        let depth = entry.depth;
        for later in &self.natives[idx + 1..] {
            if later.depth == depth
                && let Some(ref realm) = later.caller_realm
            {
                return realm;
            }
        }
        &frames[depth - 1].realm
    }

    /// Materialize `caller_realm` for any unswapped native entries sitting at `depth`
    /// before a cross-realm proper tail call temporarily replaces `frames[depth - 1].realm`.
    #[cold]
    pub(crate) fn materialize_realm_at(&mut self, depth: usize, current_realm: &Realm) {
        for entry in self.natives.iter_mut().rev() {
            if entry.depth == depth {
                if entry.caller_realm.is_some() {
                    break;
                }
                entry.caller_realm = Some(current_realm.clone());
            } else if entry.depth < depth {
                break;
            }
        }
    }

    /// The native function that runs, or that called the bytecode that runs, if any.
    #[inline]
    pub(crate) fn active_native_function(&self) -> Option<&JsObject> {
        self.natives.last().map(|entry| &entry.function)
    }

    /// The realm that was current when the native function in
    /// [`ShadowStack::active_native_function`] was called.
    #[inline]
    pub(crate) fn native_caller_realm<'a>(&'a self, frames: &'a [CallFrame]) -> Option<&'a Realm> {
        let idx = self.natives.len().checked_sub(1)?;
        Some(self.resolve_caller_realm(idx, frames))
    }

    /// The realm that entered the current uninterrupted chain of native calls above
    /// `frame_depth`, if a native function is directly executing at the top of the
    /// call stack.
    ///
    /// Returns `None` when no native function is running or when a JavaScript frame
    /// (including an `eval` frame, callback, or proper tail call) sits above the most
    /// recent native entry.
    #[inline]
    pub(crate) fn native_entry_caller_realm<'a>(
        &'a self,
        frames: &'a [CallFrame],
    ) -> Option<&'a Realm> {
        if self.natives.len() <= self.chain_floor {
            return None;
        }
        let top = self.natives.last()?;
        if top.depth != frames.len() {
            return None;
        }
        let idx = top.chain_start;
        (idx < self.natives.len()).then(|| self.resolve_caller_realm(idx, frames))
    }

    /// Record a JavaScript frame boundary across a proper tail call whose frame
    /// has already been popped before invoking the callee.
    #[inline]
    pub(crate) fn push_tail_call_barrier(&mut self) -> usize {
        let previous = self.chain_floor;
        self.chain_floor = self.natives.len();
        previous
    }

    /// Restore the chain floor saved by [`ShadowStack::push_tail_call_barrier`].
    #[inline]
    pub(crate) fn pop_tail_call_barrier(&mut self, previous: usize) {
        self.chain_floor = previous;
    }

    /// Whether a native function runs, or called the bytecode that runs.
    #[inline]
    pub(crate) fn runs_native_function(&self) -> bool {
        !self.natives.is_empty()
    }

    /// Remove the native function that ran last, and return the realm that was swapped out
    /// if the call switched realms.
    ///
    /// # Panics
    ///
    /// Panics if no native function runs.
    #[inline]
    pub(crate) fn pop_native(&mut self) -> Option<Realm> {
        self.natives
            .pop()
            .expect("a native function must be running")
            .caller_realm
    }

    /// The entries from the top of the stack down: the native functions that run above
    /// each frame, then the frame. The dummy frame at index 0 has no entry.
    ///
    /// Skips `skip` entries, takes at most `limit`, and returns them from the bottom up.
    pub(crate) fn collect(
        &self,
        frames: &[CallFrame],
        skip: usize,
        limit: usize,
    ) -> ThinVec<ShadowEntry> {
        let mut entries = ThinVec::new();
        let mut skip = skip;
        let mut native = self.natives.len();
        let mut frame = frames.len();
        while entries.len() < limit {
            let entry = if native > 0 && self.natives[native - 1].depth >= frame {
                native -= 1;
                let native = &self.natives[native];
                ShadowEntry::Native {
                    function_name: native.function_name(),
                    source_info: native.source_info,
                }
            } else if frame > 1 {
                frame -= 1;
                let frame = &frames[frame];
                // NOTE: pc points to the next opcode, so we offset by -1 to put it within range.
                ShadowEntry::Bytecode {
                    pc: frame.pc.saturating_sub(1),
                    source_info: frame.code_block.source_info.clone(),
                }
            } else {
                break;
            };
            if skip > 0 {
                skip -= 1;
            } else {
                entries.push(entry);
            }
        }
        entries.reverse();
        entries
    }

    /// The innermost `n` entries.
    pub(crate) fn take(&self, frames: &[CallFrame], n: usize) -> Backtrace {
        Backtrace {
            stack: self.collect(frames, 0, n),
        }
    }

    /// The innermost `n` entries, and `value` above them.
    pub(crate) fn take_and_push(
        &self,
        frames: &[CallFrame],
        n: usize,
        value: ShadowEntry,
    ) -> Backtrace {
        let mut stack = self.collect(frames, 0, n);
        stack.push(value);
        Backtrace { stack }
    }

    /// The innermost `n` entries, while the native function that runs throws an error that
    /// was made at `position`. The entry of the function shows that position, so that a
    /// build with native backtraces points at the line in the function that made the error.
    pub(crate) fn take_in_native(
        &self,
        frames: &[CallFrame],
        n: usize,
        position: &ShadowEntry,
    ) -> Backtrace {
        let mut stack = self.collect(frames, 0, n);
        if let (
            Some(ShadowEntry::Native { source_info, .. }),
            ShadowEntry::Native {
                source_info: made_at,
                ..
            },
        ) = (stack.last_mut(), position)
        {
            *source_info = *made_at;
        }
        Backtrace { stack }
    }

    /// The innermost `n` entries below the function that runs now.
    pub(crate) fn caller_position(&self, frames: &[CallFrame], n: usize) -> Backtrace {
        // NOTE: We push the function that is currently executing, so skip the last one.
        Backtrace {
            stack: self.collect(frames, 1, n),
        }
    }

    #[cfg(feature = "native-backtrace")]
    pub(crate) fn patch_last_native(&mut self, depth: usize, new_source_info: NativeSourceInfo) {
        if self.natives.len() <= self.chain_floor {
            return;
        }
        let Some(last) = self.natives.last_mut() else {
            return;
        };
        if last.depth == depth {
            last.source_info = new_source_info;
        }
    }
}

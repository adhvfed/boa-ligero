//! `CodeBlock`
//!
//! This module is for the `CodeBlock` which implements a function representation in the VM

use crate::{
    Context, JsBigInt, JsString, JsValue, SpannedSourceText,
    builtins::{
        OrdinaryObject,
        function::{OrdinaryFunction, ThisMode},
    },
    bytecompiler::LazyFunction,
    environments::PrivateNameCache,
    object::JsObject,
};
use arrayvec::ArrayVec;
use bitflags::bitflags;
use boa_ast::scope::{BindingLocator, Scope};
use boa_gc::{Finalize, Gc, Trace, WeakGc, empty_trace};
use itertools::Itertools;
use std::{
    cell::{Cell, OnceCell, RefCell},
    fmt::Display,
    fmt::Write as _,
};
use thin_vec::ThinVec;

#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum JitAdmissionState {
    #[default]
    Unknown,
    Allowed,
    Denied,
    DeniedLeaf,
    /// Native-eligible straight-line code that is too small for ordinary
    /// interpreter entry but contains property helpers and may re-enter.
    DeniedSmall,
    /// Native entry is denied and static bytecode contains no backward edge,
    /// so this frame can never become eligible for loop OSR.
    DeniedNoLoop,
    /// The function uses the boxed baseline instead of numeric specialization.
    AllowedBoxed,
    /// This backend can neither compile the function nor enter a retained artifact.
    Suppressed,
    /// A specialized entry can fuse an indexed loop after the first hot call.
    AllowedIndexedLoop,
    /// A boxed loop header can specialize calls or indexed reads inside the loop.
    AllowedKernelLoop,
    /// The specialized entry completed a bulk search. Keep it while its guards hold.
    ActiveIndexedScan,
}

#[cfg(feature = "jit")]
impl JitAdmissionState {
    pub(crate) const fn allows_specialization(self) -> bool {
        match self {
            Self::Allowed
            | Self::AllowedIndexedLoop
            | Self::AllowedKernelLoop
            | Self::ActiveIndexedScan => true,
            Self::Unknown
            | Self::AllowedBoxed
            | Self::Denied
            | Self::DeniedLeaf
            | Self::DeniedSmall
            | Self::DeniedNoLoop
            | Self::Suppressed => false,
        }
    }
}

#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JitTieringCache {
    tagged: u64,
    function_entries: u32,
    loop_backedges: u32,
}

/// Production-mode native entry prepared for a small call-free function.
///
/// The entry belongs to exactly one backend generation. The function pointer
/// may outlive that backend inside the code block, but it is never returned
/// once another generation is active, so retired executable memory cannot be
/// entered through this cache.
#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JitLeafEntryCache {
    backend_id: u64,
    entry: Option<extern "C" fn(*mut Context) -> u64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PureNumericLoopCache {
    loop_iteration_pc: u32,
    index: i32,
    limit: i32,
    input_bits: u64,
    result_bits: u64,
    valid: bool,
}

#[cfg(feature = "jit")]
impl JitTieringCache {
    const STATE_BITS: u32 = 4;
    const STATE_MASK: u64 = (1 << Self::STATE_BITS) - 1;

    const fn scoped(self, backend_id: u64) -> Self {
        if self.tagged >> Self::STATE_BITS == backend_id {
            self
        } else {
            Self {
                tagged: backend_id << Self::STATE_BITS,
                function_entries: 0,
                loop_backedges: 0,
            }
        }
    }

    const fn state(self, backend_id: u64) -> JitAdmissionState {
        if self.tagged >> Self::STATE_BITS != backend_id {
            return JitAdmissionState::Unknown;
        }
        match self.tagged & Self::STATE_MASK {
            1 => JitAdmissionState::Allowed,
            2 => JitAdmissionState::Denied,
            3 => JitAdmissionState::DeniedLeaf,
            4 => JitAdmissionState::DeniedSmall,
            5 => JitAdmissionState::DeniedNoLoop,
            6 => JitAdmissionState::AllowedBoxed,
            7 => JitAdmissionState::Suppressed,
            8 => JitAdmissionState::AllowedIndexedLoop,
            9 => JitAdmissionState::AllowedKernelLoop,
            10 => JitAdmissionState::ActiveIndexedScan,
            _ => JitAdmissionState::Unknown,
        }
    }

    const fn with_state(self, backend_id: u64, state: JitAdmissionState) -> Self {
        let mut scoped = self.scoped(backend_id);
        scoped.tagged = (backend_id << Self::STATE_BITS) | state as u64;
        scoped
    }

    const fn hotness(self, backend_id: u64) -> (u32, u32) {
        let scoped = self.scoped(backend_id);
        (scoped.function_entries, scoped.loop_backedges)
    }

    const fn with_function_entry(self, backend_id: u64) -> Self {
        let mut scoped = self.scoped(backend_id);
        scoped.function_entries = scoped.function_entries.saturating_add(1);
        scoped
    }

    const fn with_loop_backedge(self, backend_id: u64) -> Self {
        let mut scoped = self.scoped(backend_id);
        scoped.loop_backedges = scoped.loop_backedges.saturating_add(1);
        scoped
    }
}

use super::{
    ElementIC, InlineCache,
    opcode::{Address, Bytecode, IndexOperand, Instruction, InstructionIterator, Opcode},
    pure_reader::{
        PureAffineLoopPlan, PureClosureAffineLoopPlan, PureClosureAffineStepPlan, PureFunctionPlan,
        PureGlobalAffineLoopPlan, PureGlobalAffineStepPlan, PureIndexedReaderLoopPlan,
        PureLoopPlan, PureMethodLoopPlan, PureNumericLoopPlan, PurePropertyWriteLoopPlan,
        PureReaderLoopPlan, PureReceiverAffineStepPlan,
    },
    source_info::{SourceInfo, SourceMap, SourcePath},
};

bitflags! {
    /// Flags for [`CodeBlock`].
    #[derive(Clone, Copy, Debug, Finalize)]
    pub(crate) struct CodeBlockFlags: u16 {
        /// Is this function in strict mode.
        const STRICT = 0b0000_0001;

        /// Indicates if the function is an expression and has a binding identifier.
        const HAS_BINDING_IDENTIFIER = 0b0000_0010;

        /// The `[[IsClassConstructor]]` internal slot.
        const IS_CLASS_CONSTRUCTOR = 0b0000_0100;

        /// The `[[ClassFieldInitializerName]]` internal slot.
        const IN_CLASS_FIELD_INITIALIZER = 0b0000_1000;

        /// `[[ConstructorKind]]`
        const IS_DERIVED_CONSTRUCTOR = 0b0001_0000;

        const IS_ASYNC = 0b0010_0000;
        const IS_GENERATOR = 0b0100_0000;

        /// Arrow and method functions don't have `"prototype"` property.
        const HAS_PROTOTYPE_PROPERTY = 0b1000_0000;

        /// If the function requires a function scope.
        const HAS_FUNCTION_SCOPE = 0b1_0000_0000;

        /// The code block holds no bytecode. Its function is compiled on the
        /// first call or construct, see [`compiled_function`].
        const LAZY = 0b10_0000_0000;

        /// The function contains a direct `eval` and is not strict. The `eval`
        /// can declare variables in the function's environment, and in the
        /// environments of the closures that it creates, see
        /// [`DeclarativeEnvironment`](crate::environments::DeclarativeEnvironment).
        const HAS_SLOPPY_DIRECT_EVAL = 0b100_0000_0000;

        /// This code block was compiled for `eval` (direct or indirect).
        const IS_EVAL = 0b1000_0000_0000;

        /// This sloppy code block contains strict bytecode PC ranges (e.g. class bodies).
        const HAS_STRICT_RANGES = 0b1_0000_0000_0000;

        /// Trace instruction execution to `stdout`.
        #[cfg(feature = "trace")]
        const TRACEABLE = 0b1000_0000_0000_0000;
    }
}

impl CodeBlockFlags {
    /// Check if the [`CodeBlock`] has a function scope.
    #[must_use]
    pub(crate) fn has_function_scope(self) -> bool {
        self.contains(Self::HAS_FUNCTION_SCOPE)
    }
}

// SAFETY: Nothing in CodeBlockFlags needs tracing, so this is safe.
unsafe impl Trace for CodeBlockFlags {
    empty_trace!();
}

/// This represents a range in the code that handles exception throws.
///
/// When a throw happens, we search for handler in the [`CodeBlock`] using
/// the [`CodeBlock::find_handler()`] method.
///
/// If any exception happens and gets caught by this handler, the `pc` will be set to `end` of the
/// [`Handler`] and remove any environments or stack values that where pushed after the handler.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Handler {
    pub(crate) start: Address,
    pub(crate) end: Address,
    pub(crate) environment_count: u32,

    /// Whether the handler belongs to a statement. No expression of the same
    /// frame is being evaluated around a statement, so the frame has no
    /// operands on the stack that the handler can still use.
    pub(crate) statement: bool,
}

impl Handler {
    /// Get the handler address.
    pub(crate) const fn handler(&self) -> Address {
        self.end
    }

    /// Check if the provided `pc` is contained in the handler range.
    pub(crate) const fn contains(&self, pc: u32) -> bool {
        pc < self.end.as_u32() && pc >= self.start.as_u32()
    }
}

#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) enum Constant {
    /// Property field names and private names `[[description]]`s.
    String(JsString),
    Function(Gc<CodeBlock>),
    BigInt(#[unsafe_ignore_trace] JsBigInt),

    /// Declarative or function scope.
    // Safety: Nothing in `Scope` needs tracing, so this is safe.
    Scope(#[unsafe_ignore_trace] Scope),
}

/// Binding information about a global function.
#[derive(Copy, Clone, Debug, Trace, Finalize)]
#[boa_gc(empty_trace)]
pub(crate) struct GlobalFunctionBinding {
    /// The index of the global function's name in the constants array.
    pub(crate) name_index: u32,
    /// The index of the global function in the constants array
    pub(crate) function_index: u32,
}

/// The checks that an interpreted call needs before it enters a code block.
#[cfg(not(feature = "trace"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallEntry {
    /// The code has not been classified and has this many calls left until it is.
    Cold(u8),
    /// A call only needs a frame and the runtime limit checks.
    Direct,
    /// Like [`Self::Direct`], but a call first tries to run the code without a frame.
    ShortMethod,
    /// A call can need a scope, an error, or a call plan.
    General,
    /// The constructor of a base class that needs no environment. A construct only needs a
    /// frame and the runtime limit checks. A call throws, so it takes the general path.
    DirectConstruct,
}

#[cfg(not(feature = "trace"))]
impl Default for CallEntry {
    fn default() -> Self {
        // Classifying code can parse its call plan, so skip code that runs rarely.
        Self::Cold(4)
    }
}

/// The internal representation of a JavaScript function.
///
/// A `CodeBlock` is generated for each function compiled by the
/// [`ByteCompiler`](crate::bytecompiler::ByteCompiler). It stores the bytecode and the other
/// attributes of the function.
#[derive(Clone, Debug, Trace, Finalize)]
pub struct CodeBlock {
    #[unsafe_ignore_trace]
    pub(crate) flags: Cell<CodeBlockFlags>,

    /// The number of arguments expected.
    pub(crate) length: u32,

    pub(crate) parameter_length: u32,

    /// Entry PC for frames with parameters initialized in the incoming argument slots.
    /// Zero denotes a function that requires its bytecode prologue.
    pub(crate) argument_prologue_end: u32,

    /// The number of instructions before [`Self::argument_prologue_end`].
    ///
    /// A call that skips them charges them, so metered execution stops at the same instruction.
    pub(crate) argument_prologue_instructions: u32,

    pub(crate) register_count: u32,

    /// How interpreted calls enter this code.
    #[cfg(not(feature = "trace"))]
    #[unsafe_ignore_trace]
    pub(crate) call_entry: Cell<CallEntry>,

    /// `[[ThisMode]]`
    pub(crate) this_mode: ThisMode,

    /// Used for constructing a `MappedArguments` object.
    #[unsafe_ignore_trace]
    pub(crate) mapped_arguments_binding_indices: ThinVec<Option<u32>>,

    /// Bytecode
    #[unsafe_ignore_trace]
    pub(crate) bytecode: Bytecode,

    pub(crate) constants: ThinVec<Constant>,

    /// Locators for all bindings in the codeblock.
    #[unsafe_ignore_trace]
    pub(crate) bindings: Box<[BindingLocator]>,

    /// Exception [`Handler`]s.
    #[unsafe_ignore_trace]
    pub(crate) handlers: ThinVec<Handler>,

    /// Strict bytecode PC ranges `(start_pc, end_pc)` inside an otherwise sloppy code block
    /// (e.g. class heritage expressions and computed property names).
    #[unsafe_ignore_trace]
    pub(crate) strict_ranges: ThinVec<(u32, u32)>,

    /// Named-property inline caches (by-name PIC, 4-way polymorphic).
    pub(crate) ic: Box<[InlineCache]>,

    /// Source-free proof for one small pure numeric function subset, including
    /// cached rejection. The code block is immutable once published, so this
    /// plan remains valid for its lifetime; runtime guards are separate.
    #[unsafe_ignore_trace]
    pub(crate) pure_function_plan: OnceCell<Option<PureFunctionPlan>>,

    /// Canonical pure-call loops indexed by their maintenance opcode.
    #[unsafe_ignore_trace]
    pub(crate) pure_loop_plans: OnceCell<Box<[PureLoopPlan]>>,

    /// Whether this code block has completed an interpreter-only range summary.
    /// Until a candidate succeeds, the native tier may lower its maintenance
    /// opcode as an ordinary loop iteration; after success, keeping the caller
    /// in the interpreter preserves the cheaper summary.
    #[unsafe_ignore_trace]
    pub(crate) pure_range_loop_observed: Cell<bool>,

    /// Most recent exact result of a deterministic numeric recurrence. The
    /// complete runtime input key prevents stale reuse when a global limit or
    /// future recurrence entry state changes.
    #[unsafe_ignore_trace]
    pub(crate) pure_numeric_loop_cache: Cell<PureNumericLoopCache>,

    /// Element-access inline caches — one entry per `GetPropertyByValue` /
    /// `GetPropertyByValuePush` / `SetPropertyByValue` site. Monomorphic;
    /// caches the receiver's shape + dense-storage kind so that `obj[i]`
    /// with an integer key can skip the `is_array` vtable check and the
    /// `base_class` clone on the hot path.
    pub(crate) element_ic: Box<[ElementIC]>,

    /// The caches of the private names that this code reads, writes or checks with `in`, by the
    /// index operand of those instructions.
    #[unsafe_ignore_trace]
    pub(crate) private_name_caches: Box<[PrivateNameCache]>,

    /// Bytecode to source code mapping.
    pub(crate) source_info: SourceInfo,

    /// What compiling a lazy function needs, until it is compiled. Holds no
    /// garbage-collected values.
    ///
    /// Every function object created from a lazy code block shares its
    /// compiled code.
    #[unsafe_ignore_trace]
    pub(crate) lazy_function: RefCell<Option<Box<LazyFunction>>>,

    /// The code of a lazy function, once compiled.
    pub(crate) lazy_compiled: OnceCell<Gc<CodeBlock>>,

    /// The lazy shell that compiled into this code block, if any.
    ///
    /// Closures instantiated before the first call still hold the lazy shell
    /// `Gc<CodeBlock>`, so the optimizing JIT can match them without forcing
    /// an exit.
    pub(crate) lazy_source: OnceCell<WeakGc<CodeBlock>>,

    pub(crate) global_lexs: Box<[u32]>,
    pub(crate) global_fns: Box<[GlobalFunctionBinding]>,
    pub(crate) global_vars: Box<[u32]>,

    // Used for identifying anonymous functions in compiled output and call frames.
    pub(crate) debug_id: u64,

    /// Context-tier admission and hotness, scoped to the backend generation
    /// that owns them. Keeping both beside the bytecode avoids a hash lookup on
    /// every interpreted entry/backedge without carrying state across
    /// disable/re-enable or another context.
    #[cfg(feature = "jit")]
    #[unsafe_ignore_trace]
    pub(crate) jit_tiering: Cell<JitTieringCache>,

    /// Native entry used only when generated code calls a prepared denied
    /// leaf. Interpreter callers retain the cheaper direct interpreter path.
    #[cfg(feature = "jit")]
    #[unsafe_ignore_trace]
    pub(crate) jit_leaf_entry: Cell<JitLeafEntryCache>,

    /// Unmetered native function entry, owned by the recorded backend generation.
    #[cfg(feature = "jit")]
    #[unsafe_ignore_trace]
    pub(crate) jit_ready_entry: Cell<Option<(u64, crate::jit::CompiledEntry)>>,

    /// Cached result of whether this code block is a pure optimizing constructor
    /// (0 = unknown, 1 = pure, 2 = rejected).
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(crate) pure_constructor_hint: Cell<u8>,

    /// Remaining baseline `New` executions that sample construct feedback for
    /// the optimizing tier before skipping the observation call.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(crate) construct_observe_budget: Cell<u8>,

    #[cfg(feature = "trace")]
    #[unsafe_ignore_trace]
    pub(crate) traced: Cell<bool>,
}

/// ---- `CodeBlock` public API ----
impl CodeBlock {
    /// Creates a new `CodeBlock`.
    #[must_use]
    pub fn new(name: JsString, length: u32, strict: bool) -> Self {
        let mut flags = CodeBlockFlags::empty();
        flags.set(CodeBlockFlags::STRICT, strict);
        Self {
            bytecode: Bytecode::default(),
            constants: ThinVec::default(),
            bindings: Box::default(),
            flags: Cell::new(flags),
            length,
            register_count: 0,
            this_mode: ThisMode::Global,
            mapped_arguments_binding_indices: ThinVec::new(),
            parameter_length: 0,
            argument_prologue_end: 0,
            argument_prologue_instructions: 0,
            #[cfg(not(feature = "trace"))]
            call_entry: Cell::new(CallEntry::default()),
            handlers: ThinVec::default(),
            strict_ranges: ThinVec::default(),
            ic: Box::default(),
            pure_function_plan: OnceCell::new(),
            pure_loop_plans: OnceCell::new(),
            pure_range_loop_observed: Cell::new(false),
            pure_numeric_loop_cache: Cell::new(PureNumericLoopCache::default()),
            element_ic: Box::default(),
            private_name_caches: Box::default(),
            source_info: SourceInfo::new(
                SourceMap::new(&[], SourcePath::None),
                name,
                SpannedSourceText::new_empty(),
            ),
            lazy_function: RefCell::new(None),
            lazy_compiled: OnceCell::new(),
            lazy_source: OnceCell::new(),
            global_lexs: Box::default(),
            global_fns: Box::default(),
            global_vars: Box::default(),
            debug_id: CodeBlock::get_next_codeblock_id(),
            #[cfg(feature = "jit")]
            jit_tiering: Cell::new(JitTieringCache::default()),
            #[cfg(feature = "jit")]
            jit_leaf_entry: Cell::new(JitLeafEntryCache::default()),
            #[cfg(feature = "jit")]
            jit_ready_entry: Cell::new(None),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            pure_constructor_hint: Cell::new(0),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            construct_observe_budget: Cell::new(16),
            #[cfg(feature = "trace")]
            traced: Cell::new(false),
        }
    }

    /// Retrieves the name associated with this code block.
    #[must_use]
    pub fn name(&self) -> &JsString {
        self.source_info.function_name()
    }

    /// Retrieves the path of this code block.
    #[must_use]
    pub fn path(&self) -> &SourcePath {
        self.source_info.map().path()
    }

    /// Check if the function is traced.
    #[cfg(feature = "trace")]
    pub(crate) fn traceable(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::TRACEABLE)
    }
    /// Enable or disable instruction tracing to `stdout`.
    #[cfg(feature = "trace")]
    #[inline]
    pub fn set_traceable(&self, value: bool) {
        let mut flags = self.flags.get();
        flags.set(CodeBlockFlags::TRACEABLE, value);
        self.flags.set(flags);
    }

    /// Returns true if this code block compiles its function on the first
    /// call, see [`compiled_function`]. Such a code block holds no bytecode,
    /// but reports the same name, length, flags and source text as the
    /// compiled code.
    pub(crate) fn is_lazy(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::LAZY)
    }

    /// Returns the compiled code of a lazy code block, if it was compiled.
    /// Returns `self` for a code block that is not lazy.
    pub(crate) fn compiled_if_ready(&self) -> Option<&Self> {
        if self.is_lazy() {
            self.lazy_compiled.get().map(|code| &**code)
        } else {
            Some(self)
        }
    }

    /// Check if the function is a class constructor.
    pub(crate) fn is_class_constructor(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_CLASS_CONSTRUCTOR)
    }

    /// Check if the function is in strict mode.
    pub(crate) fn strict(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::STRICT)
    }

    /// Check if this code block was compiled for `eval`.
    pub(crate) fn is_eval(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_EVAL)
    }

    /// Check if this sloppy code block has strict bytecode PC subranges.
    pub(crate) fn has_strict_ranges(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::HAS_STRICT_RANGES)
    }

    /// Check if bytecode execution at `pc` (post-decode) lies inside a strict subrange.
    pub(crate) fn is_strict_pc(&self, pc: u32) -> bool {
        self.strict_ranges
            .iter()
            .any(|&(start, end)| start < pc && pc <= end)
    }

    /// Indicates if the function is an expression and has a binding identifier.
    pub(crate) fn has_binding_identifier(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
    }

    /// Does this function have the `[[ClassFieldInitializerName]]` internal slot set to non-empty value.
    pub(crate) fn in_class_field_initializer(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IN_CLASS_FIELD_INITIALIZER)
    }

    /// Returns true if this function is a derived constructor.
    pub(crate) fn is_derived_constructor(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)
    }

    /// Returns true if this function an async function.
    pub(crate) fn is_async(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_ASYNC)
    }

    /// Returns true if this function an generator function.
    pub(crate) fn is_generator(&self) -> bool {
        self.flags.get().contains(CodeBlockFlags::IS_GENERATOR)
    }

    /// Returns true if this function a async generator function.
    pub(crate) fn is_async_generator(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::IS_ASYNC | CodeBlockFlags::IS_GENERATOR)
    }

    /// Returns true if this function an async function.
    pub(crate) fn is_ordinary(&self) -> bool {
        !self.is_async() && !self.is_generator()
    }

    /// Create the value of a literal in the constant pool.
    #[inline]
    pub(crate) fn literal(&self, index: IndexOperand) -> JsValue {
        match &self.constants[usize::from(index)] {
            Constant::BigInt(value) => value.clone().into(),
            Constant::String(value) => value.clone().into(),
            _ => unreachable!("constant should be a string or bigint"),
        }
    }

    /// Whether an interpreted call needs only a frame and the runtime limit checks.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn enters_directly(&self) -> bool {
        match self.call_entry.get() {
            CallEntry::Direct => true,
            CallEntry::General | CallEntry::ShortMethod | CallEntry::DirectConstruct => false,
            CallEntry::Cold(calls) => {
                self.classify_call_entry(calls);
                false
            }
        }
    }

    /// Whether an interpreted call needs only a frame once the attempt to run the code
    /// without one has failed.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn enters_directly_after_short_method(&self) -> bool {
        match self.call_entry.get() {
            CallEntry::Direct | CallEntry::ShortMethod => true,
            CallEntry::General | CallEntry::DirectConstruct => false,
            CallEntry::Cold(calls) => {
                self.classify_call_entry(calls);
                false
            }
        }
    }

    /// Whether an interpreted construct needs only a frame and the runtime limit checks.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn constructs_directly(&self) -> bool {
        match self.call_entry.get() {
            CallEntry::Direct | CallEntry::ShortMethod | CallEntry::DirectConstruct => true,
            CallEntry::General => false,
            CallEntry::Cold(calls) => {
                self.classify_call_entry(calls);
                false
            }
        }
    }

    #[cfg(not(feature = "trace"))]
    #[cold]
    fn classify_call_entry(&self, calls: u8) {
        self.call_entry.set(if calls > 0 {
            CallEntry::Cold(calls - 1)
        } else if self.is_lazy()
            || !self.is_ordinary()
            || self.is_derived_constructor()
            || self.has_binding_identifier()
            || self.has_function_scope()
            || self.emotion_hash_instruction_base().is_some()
        {
            CallEntry::General
        } else if self.is_class_constructor() {
            CallEntry::DirectConstruct
        } else if self.bytecode.has_short_method(self) {
            CallEntry::ShortMethod
        } else {
            CallEntry::Direct
        });
    }

    /// Return this code block's admission decision for `backend_id`.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_admission(&self, backend_id: u64) -> JitAdmissionState {
        self.jit_tiering.get().state(backend_id)
    }

    /// Prefer an observed bulk search only within its backend generation.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_indexed_scan(&self, backend_id: u64, bulk: bool) {
        use JitAdmissionState::{ActiveIndexedScan, AllowedIndexedLoop};
        match (self.jit_admission(backend_id), bulk) {
            (AllowedIndexedLoop, true) => self.set_jit_admission(backend_id, ActiveIndexedScan),
            (ActiveIndexedScan, false) => self.set_jit_admission(backend_id, AllowedIndexedLoop),
            _ => {}
        }
    }

    /// Cache an admission decision for one backend generation.
    #[cfg(feature = "jit")]
    pub(crate) fn set_jit_admission(&self, backend_id: u64, state: JitAdmissionState) {
        self.jit_tiering
            .set(self.jit_tiering.get().with_state(backend_id, state));
    }

    /// Return the production-mode native entry prepared by `backend_id`.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_leaf_entry(
        &self,
        backend_id: u64,
    ) -> Option<extern "C" fn(*mut Context) -> u64> {
        let cached = self.jit_leaf_entry.get();
        (cached.backend_id == backend_id)
            .then_some(cached.entry)
            .flatten()
    }

    /// Publish a native leaf entry for one live backend generation.
    #[cfg(feature = "jit")]
    pub(crate) fn set_jit_leaf_entry(
        &self,
        backend_id: u64,
        entry: extern "C" fn(*mut Context) -> u64,
    ) {
        self.jit_leaf_entry.set(JitLeafEntryCache {
            backend_id,
            entry: Some(entry),
        });
    }

    #[cfg(feature = "jit")]
    pub(crate) fn jit_ready_entry(&self, backend_id: u64) -> Option<crate::jit::CompiledEntry> {
        let (owner, entry) = self.jit_ready_entry.get()?;
        (owner == backend_id).then_some(entry)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn set_jit_ready_entry(&self, backend_id: u64, entry: crate::jit::CompiledEntry) {
        self.jit_ready_entry.set(Some((backend_id, entry)));
    }

    /// Return function-entry and loop-backedge hotness for one backend
    /// generation.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_hotness(&self, backend_id: u64) -> (u32, u32) {
        self.jit_tiering.get().hotness(backend_id)
    }

    /// Record one function entry for one backend generation.
    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_function_entry(&self, backend_id: u64) {
        self.jit_tiering
            .set(self.jit_tiering.get().with_function_entry(backend_id));
    }

    /// Record one loop backedge for one backend generation.
    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_loop_backedge(&self, backend_id: u64) {
        self.jit_tiering
            .set(self.jit_tiering.get().with_loop_backedge(backend_id));
    }

    /// Returns true if this function has the `"prototype"` property when function object is created.
    pub(crate) fn has_prototype_property(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::HAS_PROTOTYPE_PROPERTY)
    }

    /// Returns true if this function requires a function scope.
    pub(crate) fn has_function_scope(&self) -> bool {
        self.flags.get().has_function_scope()
    }

    /// Returns true if a direct `eval` in this function can declare variables
    /// in its environment.
    pub(crate) fn has_sloppy_direct_eval(&self) -> bool {
        self.flags
            .get()
            .contains(CodeBlockFlags::HAS_SLOPPY_DIRECT_EVAL)
    }

    /// Return the cached proof for this code's accepted pure function subset.
    #[inline]
    fn pure_function_plan(&self) -> Option<&PureFunctionPlan> {
        self.pure_function_plan
            .get_or_init(|| PureFunctionPlan::parse(self))
            .as_ref()
    }

    /// Evaluate a cached proof that this code is a pure i32 property reader.
    pub(crate) fn pure_reader_i32(&self, object: &JsObject) -> Option<i32> {
        self.pure_function_plan()?.reader_i32(self, object)
    }

    /// Return the constant i32 offset of a cached pure affine step.
    pub(crate) fn pure_affine_step_delta(&self) -> Option<i32> {
        self.pure_function_plan()?.affine_delta()
    }

    /// Return a cached proof that this method advances and returns one receiver
    /// data slot by its first argument.
    pub(crate) fn pure_receiver_affine_step(&self) -> Option<PureReceiverAffineStepPlan> {
        self.pure_function_plan()?.receiver_affine_step()
    }

    /// Return a cached proof that this no-argument function advances one
    /// global integer binding by a constant i32 offset.
    pub(crate) fn pure_global_affine_step(&self) -> Option<PureGlobalAffineStepPlan> {
        self.pure_function_plan()?.global_affine_step()
    }

    /// Return a cached proof for an affine closure over captured state/base
    /// bindings.
    pub(crate) fn pure_closure_affine_step(&self) -> Option<PureClosureAffineStepPlan> {
        self.pure_function_plan()?.closure_affine_step()
    }

    /// Return the fixed instruction charge for an exact canonical Emotion hash.
    pub(crate) fn emotion_hash_instruction_base(&self) -> Option<usize> {
        self.pure_function_plan()
            .and_then(PureFunctionPlan::emotion_hash_instruction_base)
    }

    /// Return the statically cached pure-reader loop whose maintenance opcode
    /// just advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_reader_loop_plan(&self, next_pc: u32) -> Option<PureReaderLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::Reader(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the statically cached pure affine loop whose maintenance opcode
    /// just advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_affine_loop_plan(&self, next_pc: u32) -> Option<PureAffineLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::Affine(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached property-write loop whose maintenance opcode just
    /// advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_property_write_loop_plan(
        &self,
        next_pc: u32,
    ) -> Option<PurePropertyWriteLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::PropertyWrite(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached affine-method loop whose maintenance opcode just
    /// advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_method_loop_plan(&self, next_pc: u32) -> Option<PureMethodLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::Method(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached global-affine call loop whose maintenance opcode just
    /// advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_global_affine_loop_plan(
        &self,
        next_pc: u32,
    ) -> Option<PureGlobalAffineLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::GlobalAffine(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached periodic indexed-reader loop whose maintenance
    /// opcode just advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_indexed_reader_loop_plan(
        &self,
        next_pc: u32,
    ) -> Option<PureIndexedReaderLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::IndexedReader(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached captured-affine closure loop whose maintenance
    /// opcode just advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_closure_affine_loop_plan(
        &self,
        next_pc: u32,
    ) -> Option<PureClosureAffineLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::ClosureAffine(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    /// Return the cached numeric recurrence whose maintenance opcode just
    /// advanced to `next_pc`.
    #[inline]
    pub(crate) fn pure_numeric_loop_plan(&self, next_pc: u32) -> Option<PureNumericLoopPlan> {
        self.pure_loop_plans
            .get_or_init(|| PureLoopPlan::parse_all(self))
            .iter()
            .copied()
            .find_map(|plan| match plan {
                PureLoopPlan::Numeric(plan) if plan.loop_iteration_next_pc() == next_pc => {
                    Some(plan)
                }
                PureLoopPlan::Reader(_)
                | PureLoopPlan::IndexedReader(_)
                | PureLoopPlan::Affine(_)
                | PureLoopPlan::PropertyWrite(_)
                | PureLoopPlan::Method(_)
                | PureLoopPlan::GlobalAffine(_)
                | PureLoopPlan::ClosureAffine(_)
                | PureLoopPlan::Numeric(_) => None,
            })
    }

    #[inline]
    pub(crate) fn pure_numeric_loop_cached_result(
        &self,
        loop_iteration_pc: u32,
        index: i32,
        limit: i32,
        input_bits: u64,
    ) -> Option<u64> {
        let cache = self.pure_numeric_loop_cache.get();
        (cache.valid
            && cache.loop_iteration_pc == loop_iteration_pc
            && cache.index == index
            && cache.limit == limit
            && cache.input_bits == input_bits)
            .then_some(cache.result_bits)
    }

    #[inline]
    pub(crate) fn cache_pure_numeric_loop_result(
        &self,
        loop_iteration_pc: u32,
        index: i32,
        limit: i32,
        input_bits: u64,
        result_bits: u64,
    ) {
        self.pure_numeric_loop_cache.set(PureNumericLoopCache {
            loop_iteration_pc,
            index,
            limit,
            input_bits,
            result_bits,
            valid: true,
        });
    }

    /// Record that at least one interpreter-only loop in this code block passed
    /// every runtime guard and was reduced as a range.
    #[inline]
    pub(crate) fn mark_pure_range_loop_observed(&self) {
        self.pure_range_loop_observed.set(true);
    }

    /// Whether native admission must retain an interpreter range summary.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn pure_range_loop_observed(&self) -> bool {
        self.pure_range_loop_observed.get()
    }

    /// Parse canonical pure loops once and specialize only their zero-width
    /// maintenance opcode. All ordinary loops keep the original handler and
    /// therefore incur no runtime probe for this optimization.
    pub(crate) fn initialize_pure_loop_plans(&mut self) {
        let plans = PureLoopPlan::parse_all(self);
        for plan in &plans {
            let pc = plan.loop_iteration_pc() as usize;
            debug_assert_eq!(
                Opcode::decode(self.bytecode.canonical_bytes()[pc]),
                Opcode::IncrementLoopIteration,
            );
            let opcode = match plan {
                PureLoopPlan::Reader(_) => Opcode::PureReaderLoopIteration,
                PureLoopPlan::IndexedReader(_) => Opcode::PureIndexedReaderLoopIteration,
                PureLoopPlan::Affine(_) => Opcode::PureAffineLoopIteration,
                PureLoopPlan::PropertyWrite(_) => Opcode::PurePropertyWriteLoopIteration,
                PureLoopPlan::Method(_) => Opcode::PureMethodLoopIteration,
                PureLoopPlan::GlobalAffine(_) => Opcode::PureGlobalAffineLoopIteration,
                PureLoopPlan::ClosureAffine(_) => Opcode::PureClosureAffineLoopIteration,
                PureLoopPlan::Numeric(_) => Opcode::PureNumericLoopIteration,
            };
            self.bytecode.patch_opcode(pc, opcode);
        }
        self.pure_loop_plans
            .set(plans)
            .expect("pure loop plans must initialize exactly once");
    }

    /// Find exception [`Handler`] in the code block given the current program counter (`pc`).
    #[inline]
    pub(crate) fn find_handler(&self, pc: u32) -> Option<(usize, &Handler)> {
        self.handlers
            .iter()
            .enumerate()
            .rev()
            .find(|(_, handler)| handler.contains(pc))
    }

    /// Get the [`JsString`] constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::String`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_string_ref(&self, index: usize) -> &JsString {
        if let Some(Constant::String(value)) = self.constants.get(index) {
            return value;
        }

        panic!("expected string constant at index {index}")
    }

    /// Get the string constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::String`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_string(&self, index: usize) -> JsString {
        if let Some(Constant::String(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected string constant at index {index}")
    }

    /// Get the function ([`Gc<CodeBlock>`]) constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::Function`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_function(&self, index: usize) -> Gc<Self> {
        if let Some(Constant::Function(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected function constant at index {index}")
    }

    /// Prints this code block and every function nested in it, depth first, in
    /// the [`Display`] format.
    ///
    /// Compiler and parser changes that should not change behaviour can be
    /// checked by comparing this text before and after the change.
    #[doc(hidden)]
    #[must_use]
    pub fn display_tree(&self) -> String {
        let mut out = String::new();
        let mut nested = Vec::new();
        self.collect_tree(&mut nested);
        for code in std::iter::once(self).chain(nested.iter().map(|code| &**code)) {
            let _ = write!(out, "{code}");
        }
        out
    }

    fn collect_tree(&self, out: &mut Vec<Gc<Self>>) {
        for constant in &self.constants {
            if let Constant::Function(code) = constant {
                let code = code.lazy_compiled.get().unwrap_or(code).clone();
                out.push(code.clone());
                code.collect_tree(out);
            }
        }
    }

    /// Compiles every lazy function nested in this code block, so that
    /// [`Self::display_tree`] prints all of them.
    #[doc(hidden)]
    pub fn compile_lazy_functions(&self, context: &mut Context) {
        for constant in &self.constants {
            if let Constant::Function(code) = constant {
                compiled_function(code.clone(), context).compile_lazy_functions(context);
            }
        }
    }

    /// Get the [`Scope`] constant from the [`CodeBlock`].
    ///
    /// # Panics
    ///
    /// If the type of the [`Constant`] is not [`Constant::Scope`].
    /// Or `index` is greater or equal to length of `constants`.
    pub(crate) fn constant_scope(&self, index: usize) -> Scope {
        if let Some(Constant::Scope(value)) = self.constants.get(index) {
            return value.clone();
        }

        panic!("expected scope constant at index {index}")
    }

    pub(crate) fn source_info(&self) -> &SourceInfo {
        &self.source_info
    }

    pub(crate) fn get_next_codeblock_id() -> u64 {
        thread_local! {
            static CODEBLOCK_ID_COUNTER: Cell<u64> = const { Cell::new(0) };
        }

        CODEBLOCK_ID_COUNTER.with(|c| {
            let id = c.get();
            c.set(id + 1);
            id
        })
    }
}

/// ---- `CodeBlock` private API ----
impl CodeBlock {
    /// Get the operands after the `Opcode` pointed to by `pc` as a `String`.
    /// Modifies the `pc` to point to the next instruction.
    ///
    /// Returns an empty `String` if no operands are present.
    pub(crate) fn instruction_operands(&self, instruction: &Instruction) -> String {
        match instruction {
            Instruction::SetRegisterFromAccumulator { dst }
            | Instruction::PopIntoRegister { dst }
            | Instruction::StoreZero { dst }
            | Instruction::StoreOne { dst }
            | Instruction::StoreNan { dst }
            | Instruction::StorePositiveInfinity { dst }
            | Instruction::StoreNegativeInfinity { dst }
            | Instruction::StoreNull { dst }
            | Instruction::StoreTrue { dst }
            | Instruction::StoreFalse { dst }
            | Instruction::StoreUndefined { dst }
            | Instruction::Exception { dst }
            | Instruction::This { dst }
            | Instruction::NewTarget { dst }
            | Instruction::ImportMeta { dst }
            | Instruction::CreateMappedArgumentsObject { dst }
            | Instruction::CreateUnmappedArgumentsObject { dst }
            | Instruction::RestParameterInit { dst }
            | Instruction::StoreNewArray { dst }
            | Instruction::ThisForObjectEnvironmentName { dst } => format!("dst:{dst}"),
            Instruction::ToInt32 { dst, src } => format!("dst:{dst}, src:{src}"),
            Instruction::Add { lhs, rhs, dst }
            | Instruction::Sub { lhs, rhs, dst }
            | Instruction::Div { lhs, rhs, dst }
            | Instruction::Mul { lhs, rhs, dst }
            | Instruction::Mod { lhs, rhs, dst }
            | Instruction::Pow { lhs, rhs, dst }
            | Instruction::ShiftRight { lhs, rhs, dst }
            | Instruction::ShiftLeft { lhs, rhs, dst }
            | Instruction::UnsignedShiftRight { lhs, rhs, dst }
            | Instruction::BitOr { lhs, rhs, dst }
            | Instruction::BitAnd { lhs, rhs, dst }
            | Instruction::BitXor { lhs, rhs, dst }
            | Instruction::In { lhs, rhs, dst }
            | Instruction::Eq { lhs, rhs, dst }
            | Instruction::StrictEq { lhs, rhs, dst }
            | Instruction::NotEq { lhs, rhs, dst }
            | Instruction::StrictNotEq { lhs, rhs, dst }
            | Instruction::GreaterThan { lhs, rhs, dst }
            | Instruction::GreaterThanOrEq { lhs, rhs, dst }
            | Instruction::LessThan { lhs, rhs, dst }
            | Instruction::LessThanOrEq { lhs, rhs, dst }
            | Instruction::InstanceOf { lhs, rhs, dst } => {
                format!("lhs:{lhs}, rhs:{rhs}, dst:{dst}")
            }
            Instruction::InPrivate { dst, index, rhs } => {
                format!("rhs:{rhs}, index:{index}, dst:{dst}")
            }
            Instruction::Inc { src, dst }
            | Instruction::Dec { src, dst }
            | Instruction::Move { src, dst }
            | Instruction::CoerceToString { src, dst }
            | Instruction::ToPropertyKey { src, dst } => {
                format!("src:{src}, dst:{dst}")
            }
            Instruction::SetFunctionName {
                function,
                name,
                prefix,
            } => {
                format!(
                    "function:{function}, name:{name}, prefix:{}",
                    match u32::from(*prefix) {
                        0 => "prefix:",
                        1 => "prefix: get",
                        2 => "prefix: set",
                        _ => unreachable!(),
                    }
                )
            }
            Instruction::StoreInt8 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreInt16 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreInt32 { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreFloat { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreDouble { value, dst } => {
                format!("value:{value}, dst:{dst}")
            }
            Instruction::StoreLiteral { index, dst }
            | Instruction::GetFunction { index, dst }
            | Instruction::GetArgument { index, dst } => {
                format!("index:{index}, dst:{dst}")
            }
            Instruction::ThrowNewTypeError { message }
            | Instruction::ThrowNewReferenceError { message } => format!("message:{message}"),
            Instruction::StoreRegexp {
                pattern_index,
                flags_index,
                dst,
            } => {
                format!("pattern:{pattern_index}, flags:{flags_index}, dst:{dst}")
            }
            Instruction::Jump { address } => format!("address:{address}"),
            Instruction::JumpIfTrue { address, value }
            | Instruction::JumpIfFalse { address, value }
            | Instruction::JumpIfNotUndefined { address, value }
            | Instruction::JumpIfNullOrUndefined { address, value }
            | Instruction::LogicalAnd { address, value }
            | Instruction::LogicalOr { address, value }
            | Instruction::Coalesce { address, value } => {
                format!("value:{value}, address:{address}")
            }
            Instruction::JumpIfNotLessThan { address, lhs, rhs }
            | Instruction::JumpIfNotLessThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThan { address, lhs, rhs }
            | Instruction::JumpIfNotGreaterThanOrEqual { address, lhs, rhs }
            | Instruction::JumpIfNotEqual { address, lhs, rhs } => {
                format!("lhs:{lhs}, rhs:{rhs}, address:{address}")
            }
            Instruction::Case {
                address,
                value,
                condition,
            } => {
                format!("value:{value}, condition:{condition}, address:{address}")
            }
            Instruction::CallEval {
                argument_count,
                scope_index,
            }
            | Instruction::CallTailEval {
                argument_count,
                scope_index,
            } => {
                format!("argument_count:{argument_count}, scope_index:{scope_index}")
            }
            Instruction::CallEvalSpread { scope_index }
            | Instruction::CallTailEvalSpread { scope_index }
            | Instruction::PushScope { scope_index } => {
                format!("scope_index:{scope_index}")
            }
            Instruction::Call { argument_count }
            | Instruction::CallTail { argument_count }
            | Instruction::New { argument_count }
            | Instruction::SuperCall { argument_count } => {
                format!("argument_count:{argument_count}")
            }
            Instruction::DefVar { binding_index }
            | Instruction::DefEvalVar { binding_index }
            | Instruction::GetLocator { binding_index } => format!("binding_index:{binding_index}"),
            Instruction::GetLocatorGlobal {
                binding_index,
                ic_index,
            } => {
                format!("binding_index:{binding_index}, ic_index:{ic_index}")
            }
            Instruction::DefInitVar { src, binding_index }
            | Instruction::PutLexicalValue { src, binding_index }
            | Instruction::SetName { src, binding_index } => {
                format!("src:{src}, binding_index:{binding_index}")
            }
            Instruction::GetName { dst, binding_index }
            | Instruction::GetNameAndLocator { dst, binding_index }
            | Instruction::GetNameOrUndefined { dst, binding_index }
            | Instruction::DeleteName { dst, binding_index } => {
                format!("dst:{dst}, binding_index:{binding_index}")
            }
            Instruction::GetNameGlobal {
                dst,
                binding_index,
                ic_index,
            }
            | Instruction::GetNameGlobalAndLocator {
                dst,
                binding_index,
                ic_index,
            } => {
                format!("dst:{dst}, binding_index:{binding_index}, ic_index:{ic_index}")
            }
            Instruction::SetNameGlobal {
                src,
                binding_index,
                ic_index,
            } => {
                format!("src:{src}, binding_index:{binding_index}, ic_index:{ic_index}")
            }
            Instruction::DefineOwnPropertyByName {
                object,
                value,
                ic_index,
            } => {
                format!("object:{object}, value:{value}, ic_index:{ic_index}")
            }
            Instruction::SetPropertyGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::SetPropertySetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefinePrivateField {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateMethod {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateSetter {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateGetter {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassPrivateGetter {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassPrivateSetter {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticMethodByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassMethodByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassGetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassStaticSetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::DefineClassSetterByName {
                object,
                value,
                name_index,
            }
            | Instruction::SetPrivateField {
                object,
                value,
                name_index,
            }
            | Instruction::PushClassFieldPrivate {
                object,
                value,
                name_index,
            } => {
                format!("object:{object}, value:{value}, name_index:{name_index}")
            }
            Instruction::GetPrivateField {
                dst,
                object,
                name_index,
            } => {
                format!("dst:{dst}, object:{object}, name_index:{name_index}")
            }
            Instruction::PushClassPrivateMethod {
                object,
                proto,
                value,
                name_index,
            } => {
                format!("object:{object}, proto:{proto}, value:{value}, name_index:{name_index}")
            }
            Instruction::ThrowMutateImmutable { index } => {
                format!("index:{index}")
            }
            Instruction::DeletePropertyByName { object, name_index }
            | Instruction::GetMethod { object, name_index } => {
                format!("object:{object}, name_index:{name_index}")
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
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, value:{value}, ic:{ic}")
            }
            Instruction::GetPropertyByNameWithThis {
                dst,
                receiver,
                value,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("dst:{dst}, receiver:{receiver}, value:{value}, ic:{ic}")
            }
            Instruction::SetPropertyByName {
                value,
                object,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("object:{object}, value:{value}, ic:{ic}")
            }
            Instruction::SetPropertyByNameWithThis {
                value,
                receiver,
                object,
                ic_index,
            } => {
                let ic = &self.ic[u32::from(*ic_index) as usize];
                format!("object:{object}, receiver:{receiver}, value:{value}, ic:{ic}")
            }
            Instruction::GetPropertyByValue {
                dst,
                key,
                receiver,
                object,
                ic_index,
            }
            | Instruction::GetPropertyByValuePush {
                dst,
                key,
                receiver,
                object,
                ic_index,
            } => {
                format!("dst:{dst}, object:{object}, receiver:{receiver}, key:{key}, ic:{ic_index}")
            }
            Instruction::SetPropertyByValue {
                value,
                key,
                receiver,
                object,
                ic_index,
            } => {
                format!(
                    "object:{object}, receiver:{receiver}, key:{key}, value:{value}, ic:{ic_index}"
                )
            }
            Instruction::DefineOwnPropertyByValue { value, key, object }
            | Instruction::DefineClassStaticMethodByValue { value, key, object }
            | Instruction::DefineClassMethodByValue { value, key, object }
            | Instruction::SetPropertyGetterByValue { value, key, object }
            | Instruction::DefineClassStaticGetterByValue { value, key, object }
            | Instruction::DefineClassGetterByValue { value, key, object }
            | Instruction::SetPropertySetterByValue { value, key, object }
            | Instruction::DefineClassStaticSetterByValue { value, key, object }
            | Instruction::DefineClassSetterByValue { value, key, object } => {
                format!("object:{object}, key:{key}, value:{value}")
            }
            Instruction::DeletePropertyByValue { key, object } => {
                format!("object:{object}, key:{key}")
            }
            Instruction::CreateIteratorResult { value, done } => {
                format!("value:{value}, done:{done}")
            }
            Instruction::StoreClassPrototype {
                dst,
                class,
                superclass,
            } => {
                format!("dst:{dst}, class:{class}, superclass:{superclass}")
            }
            Instruction::SetClassPrototype {
                dst,
                prototype,
                class,
            } => {
                format!("dst:{dst}, prototype:{prototype}, class:{class}")
            }
            Instruction::SetHomeObject { function, home } => {
                format!("function:{function}, home:{home}")
            }
            Instruction::PushClassFieldInitializer { object, value } => {
                format!("object:{object}, value:{value}")
            }
            Instruction::ApplyClassDecorator {
                class,
                decorator,
                name,
                state,
            } => {
                format!("class:{class}, decorator:{decorator}, name:{name}, state:{state}")
            }
            Instruction::ApplyElementDecorator {
                target,
                decorator,
                name,
                flags,
            } => {
                format!("target:{target}, decorator:{decorator}, name:{name}, flags:{flags}")
            }
            Instruction::GetHomeObject { function } => {
                format!("function:{function}")
            }
            Instruction::SetPrototype { object, prototype } => {
                format!("object:{object}, prototype:{prototype}")
            }
            Instruction::GetPrototype { object } => {
                format!("object:{object}")
            }
            Instruction::PushValueToArray { value, array } => {
                format!("value:{value}, array:{array}")
            }
            Instruction::PushElisionToArray { array }
            | Instruction::PushIteratorToArray { array } => {
                format!("array:{array}")
            }
            Instruction::TypeOf { value }
            | Instruction::LogicalNot { value }
            | Instruction::Pos { value }
            | Instruction::Neg { value }
            | Instruction::IsObject { value }
            | Instruction::BindThisValue { value }
            | Instruction::BitNot { value }
            | Instruction::AddDisposableResource { value }
            | Instruction::AddAsyncDisposableResource { value } => {
                format!("value:{value}")
            }
            Instruction::ImportCall {
                specifier,
                options,
                phase,
            } => {
                let phase_str = match u32::from(*phase) {
                    0 => "evaluation",
                    1 => "defer",
                    2 => "source",
                    _ => "unknown",
                };
                format!("specifier:{specifier}, options:{options}, phase:{phase_str}")
            }
            Instruction::PushClassField {
                object,
                name,
                value,
                is_anonymous_function,
            } => {
                format!(
                    "object:{object}, value:{value}, name:{name}, is_anonymous_function:{is_anonymous_function}"
                )
            }
            Instruction::MaybeException {
                has_exception,
                exception,
            }
            | Instruction::DisposeResources {
                has_error: has_exception,
                error: exception,
            } => {
                format!("has_exception:{has_exception}, exception:{exception}")
            }
            Instruction::DisposeResourcesAsync {
                has_error,
                error,
                result,
                needs_await,
            } => {
                format!(
                    "has_error:{has_error}, error:{error}, result:{result}, needs_await:{needs_await}"
                )
            }
            Instruction::SetAccumulator { src }
            | Instruction::PushFromRegister { src }
            | Instruction::Throw { src }
            | Instruction::SetNameByLocator { src }
            | Instruction::PushObjectEnvironment { src }
            | Instruction::CreateForInIterator { src }
            | Instruction::GetIterator { src }
            | Instruction::GetAsyncIterator { src }
            | Instruction::ValueNotNullOrUndefined { src }
            | Instruction::GeneratorYield { src }
            | Instruction::AsyncGeneratorYield { src }
            | Instruction::Await { src } => {
                format!("src:{src}")
            }
            Instruction::IteratorPush { iterator, next }
            | Instruction::IteratorPop { iterator, next } => {
                format!("iterator:{iterator}, next:{next}")
            }
            Instruction::IteratorUpdateResult { result } => {
                format!("result:{result}")
            }
            Instruction::IteratorDone { dst }
            | Instruction::IteratorValue { dst }
            | Instruction::IteratorResult { dst }
            | Instruction::IteratorToArray { dst }
            | Instruction::IteratorStackEmpty { dst }
            | Instruction::StoreEmptyObject { dst } => {
                format!("dst:{dst}")
            }
            Instruction::IteratorFinishAsyncNext { resume_kind, value } => {
                format!("resume_kind:{resume_kind}, value:{value}")
            }
            Instruction::IteratorReturn { value, called } => {
                format!("value:{value}, called:{called}")
            }
            Instruction::PushPrivateEnvironment {
                class,
                name_indices,
            } => {
                format!("class:{class}, names:{name_indices:?}")
            }
            Instruction::TemplateLookup { address, site, dst } => {
                format!("address:{address}, site:{site}, dst:{dst}")
            }
            Instruction::JumpTable { index, addresses } => {
                format!(
                    "index:{index}, jump_table:({})",
                    addresses.iter().format(", ")
                )
            }
            Instruction::ConcatStrings { dst, first, last } => {
                format!("dst:{dst}, first:{first}, last:{last}")
            }
            Instruction::CopyDataProperties {
                object,
                source,
                excluded_keys,
            } => {
                format!("object:{object}, source:{source}, excluded_keys:{excluded_keys:?}")
            }
            Instruction::TemplateCreate { site, dst, values } => {
                format!("site:{site}, dst:{dst}, values:{values:?}")
            }
            Instruction::GetFunctionObject { function_object } => {
                format!("function_object:{function_object}")
            }
            Instruction::Pop
            | Instruction::DeleteSuperThrow
            | Instruction::ReThrow
            | Instruction::CheckReturn
            | Instruction::Return
            | Instruction::AsyncGeneratorClose
            | Instruction::CreatePromiseCapability
            | Instruction::PopEnvironment
            | Instruction::PopBindingReference
            | Instruction::IncrementLoopIteration
            | Instruction::PureReaderLoopIteration
            | Instruction::PureAffineLoopIteration
            | Instruction::PurePropertyWriteLoopIteration
            | Instruction::PureMethodLoopIteration
            | Instruction::PureGlobalAffineLoopIteration
            | Instruction::PureIndexedReaderLoopIteration
            | Instruction::PureClosureAffineLoopIteration
            | Instruction::PureNumericLoopIteration
            | Instruction::IteratorNext
            | Instruction::SuperCallDerived
            | Instruction::CallSpread
            | Instruction::CallTailSpread
            | Instruction::NewSpread
            | Instruction::SuperCallSpread
            | Instruction::PopPrivateEnvironment
            | Instruction::Generator
            | Instruction::AsyncGenerator
            | Instruction::CreateDisposableResourceScope => String::new(),
            Instruction::Reserved14
            | Instruction::Reserved15
            | Instruction::Reserved16
            | Instruction::Reserved17
            | Instruction::Reserved18
            | Instruction::Reserved19
            | Instruction::Reserved20
            | Instruction::Reserved21
            | Instruction::Reserved22
            | Instruction::Reserved23
            | Instruction::Reserved24
            | Instruction::Reserved25
            | Instruction::Reserved26
            | Instruction::Reserved27
            | Instruction::Reserved28
            | Instruction::Reserved29
            | Instruction::Reserved30
            | Instruction::Reserved31
            | Instruction::Reserved32
            | Instruction::Reserved33
            | Instruction::Reserved34
            | Instruction::Reserved35
            | Instruction::Reserved36
            | Instruction::Reserved37
            | Instruction::Reserved38
            | Instruction::Reserved39
            | Instruction::Reserved40
            | Instruction::Reserved41
            | Instruction::Reserved42
            | Instruction::Reserved43
            | Instruction::Reserved44
            | Instruction::Reserved45
            | Instruction::Reserved53 => unreachable!("Reserved opcodes are unreachable"),
        }
    }
}

impl Display for CodeBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.name();
        writeln!(
            f,
            "{:-^80}",
            format!(
                " Compiled Output: {} ",
                if name.is_empty() {
                    format!("[anon#{}]", self.debug_id)
                } else {
                    format!("'{}'", name.to_std_string_escaped())
                }
            ),
        )?;
        writeln!(
            f,
            "Location     Handler      Opcode                            Operands"
        )?;
        let mut iterator = InstructionIterator::new(&self.bytecode);
        while let Some((instruction_start_pc, opcode, instruction)) = iterator.next() {
            let opcode = opcode.as_str();
            let operands = self.instruction_operands(&instruction);
            let pc = iterator.pc();
            let handler = if let Some((i, handler)) = self.find_handler(instruction_start_pc as u32)
            {
                let border_char = if instruction_start_pc as u32 == u32::from(handler.start) {
                    '>'
                } else if pc as u32 == u32::from(handler.end) {
                    '<'
                } else {
                    ' '
                };
                format!("{border_char}{i:2}: {}", handler.handler())
            } else {
                "           ".to_string()
            };
            writeln!(
                f,
                "  {instruction_start_pc:>06x}    {handler}     {opcode:<32}  {operands}",
            )?;
        }
        writeln!(
            f,
            "\nRegister Count: {}, Flags: {:?}",
            self.register_count,
            self.flags.get()
        )?;
        f.write_str("Constants:")?;
        if self.constants.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, value) in self.constants.iter().enumerate() {
                write!(f, "    {i:04}: ")?;
                match value {
                    Constant::String(v) => {
                        writeln!(
                            f,
                            "[STRING] \"{}\"",
                            v.to_std_string_escaped().escape_debug()
                        )?;
                    }
                    Constant::BigInt(v) => writeln!(f, "[BIGINT] {v}n")?,
                    Constant::Function(code) => writeln!(
                        f,
                        "[FUNCTION] name: '{}' (length: {})",
                        code.name().to_std_string_escaped(),
                        code.length
                    )?,
                    Constant::Scope(v) => {
                        writeln!(
                            f,
                            "[SCOPE] index: {}, bindings: {}",
                            v.scope_index(),
                            v.num_bindings()
                        )?;
                    }
                }
            }
        }
        f.write_str("Bindings:")?;
        if self.bindings.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, binding_locator) in self.bindings.iter().enumerate() {
                writeln!(
                    f,
                    "    {i:04}: {}, scope: {:?}",
                    binding_locator.name().to_std_string_escaped(),
                    binding_locator.scope()
                )?;
            }
        }
        f.write_str("Handlers:")?;
        if self.handlers.is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;
            for (i, handler) in self.handlers.iter().enumerate() {
                writeln!(
                    f,
                    "    {i:04}: Range: [{:04}, {:04}): Handler: {:04}, Environment: {:02}",
                    handler.start,
                    handler.end,
                    handler.handler(),
                    handler.environment_count,
                )?;
            }
        }
        f.write_str("Source Map:")?;
        if self.source_info().map().is_empty() {
            f.write_str(" <empty>\n")?;
        } else {
            f.write_char('\n')?;

            let bytecode_len = self.bytecode.canonical_bytes().len() as u32;
            let entries = self.source_info().map().entries().collect::<Vec<_>>();
            for (i, handler) in entries.windows(2).enumerate() {
                let current = handler[0];
                let next = handler.get(1);

                write!(
                    f,
                    "    {i:04}: {:?}: ",
                    current.pc..next.map_or(bytecode_len, |entry| entry.pc),
                )?;

                if let Some(position) = current.position {
                    writeln!(
                        f,
                        "({}, {})",
                        position.line_number(),
                        position.column_number()
                    )?;
                } else {
                    f.write_str("unknown")?;
                }
            }
        }
        Ok(())
    }
}

/// Returns the compiled code of a function.
///
/// A lazy code block optimizes and compiles its function the first time this
/// is called, and every later call returns the same code block. It uses the
/// interner of the context that parsed the function. The optimizer runs
/// operators on literals in `context`, which gives the same result in any
/// context.
///
/// # Panics
///
/// Panics if that interner is borrowed, through [`Context::interner`] or
/// [`Context::interner_mut`].
pub(crate) fn compiled_function(code: Gc<CodeBlock>, context: &mut Context) -> Gc<CodeBlock> {
    if !code.is_lazy() {
        return code;
    }
    if let Some(compiled) = code.lazy_compiled.get() {
        return compiled.clone();
    }
    let lazy = code
        .lazy_function
        .borrow_mut()
        .take()
        .expect("a lazy function keeps its inputs until it is compiled");
    let compiled = lazy.compile(context);
    debug_assert_eq!(
        code.flags.get().difference(CodeBlockFlags::LAZY).bits(),
        compiled
            .flags
            .get()
            .difference(CodeBlockFlags::HAS_STRICT_RANGES)
            .bits(),
        "a lazy function reports the flags of its compiled code"
    );
    debug_assert_eq!(code.this_mode, compiled.this_mode);
    debug_assert_eq!(code.length, compiled.length);
    debug_assert_eq!(code.name(), compiled.name());
    if code.lazy_compiled.set(compiled.clone()).is_err() {
        unreachable!("a lazy function is compiled once");
    }
    drop(compiled.lazy_source.set(WeakGc::new(&code)));
    compiled
}

/// Creates a new function object.
///
/// This is used in cases that the prototype is not known if it's [`None`] or [`Some`].
///
/// If the prototype given is [`None`] it will use [`create_function_object_fast`]. Otherwise
/// it will construct the function from template objects that have all the fields except the
/// prototype, and will perform a prototype transition change to set the prototype.
///
/// This is slower than direct object template construction that is done in [`create_function_object_fast`].
pub(crate) fn create_function_object(
    code: Gc<CodeBlock>,
    prototype: JsObject,
    context: &mut Context,
) -> JsObject {
    let code = code.lazy_compiled.get().cloned().unwrap_or(code);
    let name: JsValue = code.name().clone().into();
    let length: JsValue = code.length.into();

    let script_or_module = context.get_active_script_or_module();

    let is_async = code.is_async();
    let is_generator = code.is_generator();
    let function = OrdinaryFunction::new(
        code,
        context.vm.frame().environments.snapshot_for_closure(),
        script_or_module,
        context.realm().clone(),
    );

    let templates = context.intrinsics().templates();

    let (mut template, storage, constructor_prototype) = if is_generator {
        let prototype = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            if is_async {
                context.intrinsics().objects().async_generator()
            } else {
                context.intrinsics().objects().generator()
            },
            OrdinaryObject,
        );

        (
            templates.function_with_prototype_without_proto().clone(),
            ArrayVec::<JsValue, 3>::from_iter([length, name, prototype.into()]),
            None,
        )
    } else if is_async {
        (
            templates.function_without_proto().clone(),
            ArrayVec::from_iter([length, name]),
            None,
        )
    } else {
        let constructor_prototype = templates
            .function_prototype()
            .create(OrdinaryObject, [JsValue::undefined()]);

        let template = templates.function_with_prototype_without_proto();

        (
            template.clone(),
            ArrayVec::from_iter([length, name, constructor_prototype.clone().into()]),
            Some(constructor_prototype),
        )
    };

    template.set_prototype(prototype);

    let constructor = template.create(function, storage);

    if let Some(constructor_prototype) = &constructor_prototype {
        constructor_prototype
            .borrow_mut()
            .properties_mut()
            .write_slot(0, constructor.clone().into());
    }
    constructor
}

/// Creates a new function object.
///
/// This is preferred over [`create_function_object`] if prototype is [`None`],
/// because it constructs the function from a pre-initialized object template,
/// with all the properties and prototype set.
pub(crate) fn create_function_object_fast(code: Gc<CodeBlock>, context: &mut Context) -> JsObject {
    let code = code.lazy_compiled.get().cloned().unwrap_or(code);
    let name: JsValue = code.name().clone().into();
    let length: JsValue = code.length.into();

    let script_or_module = context.get_active_script_or_module();

    let is_async = code.is_async();
    let is_generator = code.is_generator();
    let has_prototype_property = code.has_prototype_property();
    let function = OrdinaryFunction::new(
        code,
        context.vm.frame().environments.snapshot_for_closure(),
        script_or_module,
        context.realm().clone(),
    );

    if is_generator {
        let prototype = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            if is_async {
                context.intrinsics().objects().async_generator()
            } else {
                context.intrinsics().objects().generator()
            },
            OrdinaryObject,
        );
        let template = if is_async {
            context.intrinsics().templates().async_generator_function()
        } else {
            context.intrinsics().templates().generator_function()
        };

        template.create(function, [length, name, prototype.into()])
    } else if is_async {
        context
            .intrinsics()
            .templates()
            .async_function()
            .create(function, [length, name])
    } else if !has_prototype_property {
        context
            .intrinsics()
            .templates()
            .function()
            .create(function, [length, name])
    } else {
        let prototype = context
            .intrinsics()
            .templates()
            .function_prototype()
            .create(OrdinaryObject, [JsValue::undefined()]);

        let constructor = context
            .intrinsics()
            .templates()
            .function_with_prototype()
            .create(function, [length, name, prototype.clone().into()]);

        prototype
            .borrow_mut()
            .properties_mut()
            .write_slot(0, constructor.clone().into());

        constructor
    }
}

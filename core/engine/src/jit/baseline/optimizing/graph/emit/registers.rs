//! JIT values held in Cranelift variables, and the facts known about them.

use super::*;

pub(super) struct Signatures {
    pub(super) capture: SigRef,
    pub(super) restore_boundary: SigRef,
    pub(super) mark_construct: SigRef,
    pub(super) clone: SigRef,
    pub(super) release_call_roots: SigRef,
    pub(super) construct_receiver: SigRef,
    pub(super) compact_roots: SigRef,
    pub(super) rollback_construct: SigRef,
    pub(super) read: SigRef,
    pub(super) length: SigRef,
    pub(super) write: SigRef,
    pub(super) write_slot: SigRef,
    pub(super) write_global: SigRef,
    pub(super) env_poison_flag: SigRef,
    pub(super) global: SigRef,
    pub(super) captured: SigRef,
    pub(super) fetch_captured_batch: SigRef,
    pub(super) materialize_lazy_vm_env: SigRef,
    pub(super) materialize_virtual_closure: SigRef,
    pub(super) drop_lazy_vm_env: SigRef,
    pub(super) type_of: SigRef,
    pub(super) instance_of: SigRef,
    pub(super) float_rem: SigRef,
    pub(super) read_indexed: SigRef,
    pub(super) write_indexed: SigRef,
    pub(super) truth: SigRef,
    pub(super) equal: SigRef,
    pub(super) call: SigRef,
    pub(super) call_native_vm_frame: SigRef,
    pub(super) construct_init_2: SigRef,
    pub(super) new_object_literal_leaf: SigRef,
    pub(super) materialize_live_2: SigRef,
    pub(super) materialize_live_3: SigRef,
    pub(super) runtime_call: SigRef,
    pub(super) event: SigRef,
    pub(super) boundary: SigRef,
    pub(super) preemption: SigRef,
    pub(super) math_random: SigRef,
    pub(super) math_pow: SigRef,
    pub(super) array_push: SigRef,
    pub(super) array_pop: SigRef,
    pub(super) string_char_code_at: SigRef,
    pub(super) string_char_at: SigRef,
    pub(super) enter_loop: SigRef,
    pub(super) fast_loop: SigRef,
}

impl Signatures {
    pub(super) fn new(builder: &mut FunctionBuilder<'_>, module: &impl Module) -> Self {
        let mut signature = |params: &[Type], result: Option<Type>| {
            let mut sig = module.make_signature();
            sig.params.extend(params.iter().copied().map(AbiParam::new));
            sig.returns.extend(result.map(AbiParam::new));
            builder.import_signature(sig)
        };
        Self {
            capture: signature(&[WORD; 6], None),
            restore_boundary: signature(&[WORD; 2], None),
            mark_construct: signature(&[WORD], None),
            clone: signature(&[WORD; 2], Some(WORD)),
            release_call_roots: signature(&[WORD; 4], Some(WORD)),
            construct_receiver: signature(&[WORD; 3], Some(WORD)),
            compact_roots: signature(&[WORD; 5], None),
            rollback_construct: signature(&[WORD; 3], None),
            read: signature(&[WORD; 4], Some(WORD)),
            length: signature(&[WORD; 2], Some(WORD)),
            write: signature(&[WORD; 6], Some(types::I8)),
            write_slot: signature(&[WORD; 3], None),
            write_global: signature(&[WORD; 4], Some(types::I8)),
            env_poison_flag: signature(&[WORD; 2], Some(WORD)),
            global: signature(&[WORD; 5], Some(WORD)),
            captured: signature(&[WORD; 3], Some(WORD)),
            fetch_captured_batch: signature(&[WORD; 7], Some(WORD)),
            materialize_lazy_vm_env: signature(&[WORD; 4], None),
            materialize_virtual_closure: signature(
                &[WORD, WORD, WORD, WORD, types::I32],
                Some(WORD),
            ),
            drop_lazy_vm_env: signature(&[WORD; 2], None),
            type_of: signature(&[WORD; 3], Some(WORD)),
            instance_of: signature(&[WORD; 3], Some(types::I8)),
            float_rem: signature(&[types::F64, types::F64], Some(types::F64)),
            read_indexed: signature(&[WORD, WORD, types::I32, WORD], Some(types::I8)),
            write_indexed: signature(&[WORD, WORD, types::I32, WORD, WORD, WORD], Some(types::I8)),
            truth: signature(&[WORD; 2], Some(types::I8)),
            equal: signature(&[WORD, WORD, WORD, WORD, types::I8], Some(types::I8)),
            call: signature(&[WORD; 7], Some(types::I8)),
            call_native_vm_frame: signature(&[WORD; 6], Some(types::I8)),
            construct_init_2: signature(&[WORD; 7], Some(WORD)),
            new_object_literal_leaf: signature(&[WORD; 9], Some(WORD)),
            materialize_live_2: signature(&[WORD; 6], Some(WORD)),
            materialize_live_3: signature(&[WORD; 8], Some(WORD)),
            runtime_call: signature(&[WORD; 5], Some(types::I8)),
            event: signature(&[WORD, types::I8], None),
            boundary: signature(&[WORD, WORD], None),
            preemption: signature(&[WORD], Some(types::I8)),
            math_random: signature(&[], Some(types::F64)),
            math_pow: signature(&[types::F64, types::F64], Some(types::F64)),
            array_push: signature(&[WORD; 4], Some(WORD)),
            array_pop: signature(&[WORD; 4], Some(types::I8)),
            string_char_code_at: signature(&[WORD; 3], Some(WORD)),
            string_char_at: signature(&[WORD; 4], Some(WORD)),
            enter_loop: signature(&[WORD; 8], Some(types::I32)),
            fast_loop: signature(&[WORD; 6], Some(types::I32)),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub(super) bits: Value,
    pub(super) owner: Value,
}

impl Pair {
    pub(super) fn block_params(builder: &FunctionBuilder<'_>, block: Block) -> Self {
        let arguments = builder.block_params(block);
        Self {
            bits: arguments[0],
            owner: arguments[1],
        }
    }

    pub(super) fn block_params_with_primitive(
        builder: &mut FunctionBuilder<'_>,
        block: Block,
    ) -> Self {
        let bits = builder.block_params(block)[0];
        let owner = builder.ins().iconst(WORD, 0);
        Self { bits, owner }
    }

    /// Spill one borrowed NaN-boxed value for synchronous exit capture.
    pub(super) fn store_bits(
        self,
        builder: &mut FunctionBuilder<'_>,
        address: Value,
        index: usize,
    ) {
        builder.ins().store(
            MemFlags::trusted(),
            self.bits,
            address,
            (index * size_of::<JsValue>()) as i32,
        );
    }

    pub(super) fn store(self, builder: &mut FunctionBuilder<'_>, address: Value, index: usize) {
        let offset = (index * size_of::<NativeValue>()) as i32;
        builder.ins().store(
            MemFlags::trusted(),
            self.bits,
            address,
            offset + offset_of!(NativeValue, bits) as i32,
        );
        builder.ins().store(
            MemFlags::trusted(),
            self.owner,
            address,
            offset + offset_of!(NativeValue, owner) as i32,
        );
    }

    pub(super) fn load(builder: &mut FunctionBuilder<'_>, address: Value, index: usize) -> Self {
        Self::load_record(builder, address, index, MemFlags::trusted(), None)
    }

    pub(super) fn load_record(
        builder: &mut FunctionBuilder<'_>,
        address: Value,
        index: usize,
        flags: MemFlags,
        fast_bits: Option<Value>,
    ) -> Self {
        let offset = (index * size_of::<NativeValue>()) as i32;
        let mut load = |field: usize| {
            builder
                .ins()
                .load(WORD, flags, address, offset + field as i32)
        };
        Self {
            bits: fast_bits.unwrap_or_else(|| load(offset_of!(NativeValue, bits))),
            owner: load(offset_of!(NativeValue, owner)),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Slot(pub(super) Variable, pub(super) Variable);

impl Slot {
    pub(super) fn new(builder: &mut FunctionBuilder<'_>, value: Pair) -> Self {
        let slot = Self(builder.declare_var(WORD), builder.declare_var(WORD));
        slot.set(builder, value);
        slot
    }

    pub(super) fn set(self, builder: &mut FunctionBuilder<'_>, value: Pair) {
        builder.def_var(self.0, value.bits);
        builder.def_var(self.1, value.owner);
    }

    pub(super) fn get(self, builder: &mut FunctionBuilder<'_>) -> Pair {
        Pair {
            bits: builder.use_var(self.0),
            owner: builder.use_var(self.1),
        }
    }
}

/// SSA storage for a frame register: either a boxed `(bits, owner)` pair or an
/// unboxed primitive (`i32`, `f64`, or `i8` bool) that is lazily boxed only
/// when crossing a boxed boundary or deopt snapshot.
#[derive(Clone, Copy)]
pub(super) enum RegSlot {
    Boxed(Slot),
    I32(Variable),
    F64(Variable),
    Bool(Variable),
}

impl RegSlot {
    pub(super) fn new(
        builder: &mut FunctionBuilder<'_>,
        kind: Option<RegUnboxedKind>,
        undefined: Pair,
    ) -> Self {
        match kind {
            None => Self::Boxed(Slot::new(builder, undefined)),
            Some(RegUnboxedKind::I32) => {
                let var = builder.declare_var(types::I32);
                let zero = builder.ins().iconst(types::I32, 0);
                builder.def_var(var, zero);
                Self::I32(var)
            }
            Some(RegUnboxedKind::F64) => {
                let var = builder.declare_var(types::F64);
                let zero = builder.ins().f64const(0.0);
                builder.def_var(var, zero);
                Self::F64(var)
            }
            Some(RegUnboxedKind::Bool) => {
                let var = builder.declare_var(types::I8);
                let zero = builder.ins().iconst(types::I8, 0);
                builder.def_var(var, zero);
                Self::Bool(var)
            }
        }
    }

    pub(super) fn get_pair(self, builder: &mut FunctionBuilder<'_>) -> Pair {
        match self {
            Self::Boxed(slot) => slot.get(builder),
            Self::I32(var) => {
                let value = builder.use_var(var);
                let payload = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
            Self::F64(var) => {
                let value = builder.use_var(var);
                let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
                let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
                let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                let bits = builder.ins().select(nan, canonical, raw);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
            Self::Bool(var) => {
                let value = builder.use_var(var);
                let ext = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(ext, JsValue::from(false).jit_bits() as i64);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
        }
    }

    pub(super) fn set_pair(self, builder: &mut FunctionBuilder<'_>, value: Pair) {
        match self {
            Self::Boxed(slot) => slot.set(builder, value),
            Self::I32(var) => {
                let raw = builder.ins().ireduce(types::I32, value.bits);
                builder.def_var(var, raw);
            }
            Self::F64(var) => {
                let raw = builder
                    .ins()
                    .bitcast(types::F64, MemFlags::new(), value.bits);
                builder.def_var(var, raw);
            }
            Self::Bool(var) => {
                let raw = builder.ins().ireduce(types::I8, value.bits);
                builder.def_var(var, raw);
            }
        }
    }

    pub(super) fn set_i32(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::I32(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let payload = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(payload, JsValue::JIT_INT32_TAG as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::F64(_) | Self::Bool(_) => unreachable!("set_i32 on non-i32 register"),
        }
    }

    pub(super) fn set_f64(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::F64(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
                let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
                let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                let bits = builder.ins().select(nan, canonical, raw);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(_) | Self::Bool(_) => unreachable!("set_f64 on non-f64 register"),
        }
    }

    pub(super) fn set_bool(self, builder: &mut FunctionBuilder<'_>, value: Value) {
        match self {
            Self::Bool(var) => builder.def_var(var, value),
            Self::Boxed(slot) => {
                let ext = builder.ins().uextend(WORD, value);
                let bits = builder
                    .ins()
                    .bor_imm(ext, JsValue::from(false).jit_bits() as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(_) | Self::F64(_) => unreachable!("set_bool on non-bool register"),
        }
    }

    pub(super) fn reset(self, builder: &mut FunctionBuilder<'_>, undefined: Pair) {
        match self {
            Self::Boxed(slot) => slot.set(builder, undefined),
            Self::I32(var) => {
                let zero = builder.ins().iconst(types::I32, 0);
                builder.def_var(var, zero);
            }
            Self::F64(var) => {
                let zero = builder.ins().f64const(0.0);
                builder.def_var(var, zero);
            }
            Self::Bool(var) => {
                let zero = builder.ins().iconst(types::I8, 0);
                builder.def_var(var, zero);
            }
        }
    }

    pub(super) fn set_const(self, builder: &mut FunctionBuilder<'_>, bits: u64) {
        match self {
            Self::Boxed(slot) => {
                let bits = builder.ins().iconst(WORD, bits as i64);
                let owner = builder.ins().iconst(WORD, 0);
                slot.set(builder, Pair { bits, owner });
            }
            Self::I32(var) => {
                let raw = builder
                    .ins()
                    .iconst(types::I32, i64::from(bits as u32 as i32));
                builder.def_var(var, raw);
            }
            Self::F64(var) => {
                let f = if (bits & JsValue::JIT_KIND_MASK) == JsValue::JIT_INT32_TAG {
                    f64::from(bits as u32 as i32)
                } else {
                    f64::from_bits(bits)
                };
                let raw = builder.ins().f64const(f);
                builder.def_var(var, raw);
            }
            Self::Bool(var) => {
                let raw = builder.ins().iconst(types::I8, (bits & 1) as i64);
                builder.def_var(var, raw);
            }
        }
    }

    pub(super) fn move_from(self, builder: &mut FunctionBuilder<'_>, src: Self) {
        match (self, src) {
            (Self::I32(dst), Self::I32(src))
            | (Self::F64(dst), Self::F64(src))
            | (Self::Bool(dst), Self::Bool(src)) => {
                let value = builder.use_var(src);
                builder.def_var(dst, value);
            }
            (Self::F64(dst), Self::I32(src)) => {
                let value = builder.use_var(src);
                let converted = builder.ins().fcvt_from_sint(types::F64, value);
                builder.def_var(dst, converted);
            }
            (Self::Boxed(dst), Self::Boxed(src)) => {
                let value = src.get(builder);
                dst.set(builder, value);
            }
            _ => {
                let pair = src.get_pair(builder);
                self.set_pair(builder, pair);
            }
        }
    }
}

/// Scalar-replaced virtual object field storage: either a boxed `(bits, owner)`
/// [`Slot`] or an unboxed IEEE-754 `f64` SSA variable.
#[derive(Clone, Copy)]
pub(super) enum FieldSlot {
    Boxed(Slot),
    F64(Variable),
}

impl FieldSlot {
    pub(super) fn get_pair(self, builder: &mut FunctionBuilder<'_>) -> Pair {
        match self {
            Self::Boxed(slot) => slot.get(builder),
            Self::F64(var) => {
                let value = builder.use_var(var);
                let nan = builder.ins().fcmp(FloatCC::Unordered, value, value);
                let raw = builder.ins().bitcast(WORD, MemFlags::new(), value);
                let canonical = builder.ins().iconst(WORD, JsValue::nan().jit_bits() as i64);
                let bits = builder.ins().select(nan, canonical, raw);
                let owner = builder.ins().iconst(WORD, 0);
                Pair { bits, owner }
            }
        }
    }

    pub(super) fn reset(self, builder: &mut FunctionBuilder<'_>, undefined: Pair) {
        match self {
            Self::Boxed(slot) => slot.set(builder, undefined),
            Self::F64(var) => {
                let zero = builder.ins().f64const(0.0);
                builder.def_var(var, zero);
            }
        }
    }
}

/// What a guard verified about the latest value of one value class, kept in
/// variables so it survives the joins after cold paths.
///
/// A zero `shape` means nothing is known. A zero `write_shape` means writes
/// were not verified. Every path that could change the object, and every new
/// value of the class, sets both variables to zero.
#[derive(Clone, Copy)]
pub(super) struct ReceiverFacts {
    /// The shared shape of an object that allows cached reads of own slots.
    pub(super) shape: Variable,
    /// The storage `data` pointer of the verified object (nonzero when cached).
    pub(super) data: Variable,
    /// The same shape when the object also uses the ordinary internal
    /// methods, so cached writes of own slots are allowed. Allocated when
    /// this class (or a `slot_cache`-linked class) is written.
    pub(super) write_shape: Option<Variable>,
    /// Whether this class itself is written directly, allowing read guards to
    /// eagerly require ordinary internal methods. When false while
    /// `write_shape` is `Some`, read guards populate `write_shape` via a
    /// non-speculative `select` so downstream `slot_cache` writers reuse it
    /// without risking spurious deopts on exotic objects like Arrays.
    pub(super) require_ordinary_writes: bool,
}

impl ReceiverFacts {
    pub(super) fn new(builder: &mut FunctionBuilder<'_>, writes: bool) -> Self {
        Self::new_with_write_var(builder, writes, writes)
    }

    pub(super) fn new_with_write_var(
        builder: &mut FunctionBuilder<'_>,
        has_write_var: bool,
        require_ordinary_writes: bool,
    ) -> Self {
        Self {
            shape: builder.declare_var(WORD),
            data: builder.declare_var(WORD),
            write_shape: has_write_var.then(|| builder.declare_var(WORD)),
            require_ordinary_writes,
        }
    }

    pub(super) fn variables(self) -> impl Iterator<Item = Variable> {
        [self.shape, self.data].into_iter().chain(self.write_shape)
    }
}

/// A fixed holder object with the layout (and optional prototype-chain cell)
/// that one guard expects.
pub(super) type HolderKey = (usize, i64, usize, usize, u64, usize);

/// A specific slot on a verified global object cached across reads.
pub(super) type GlobalValueKey = (HolderKey, u32);

/// A specific inherited prototype slot and expected value snapshot cached in
/// `Emitter::inherited_valid_mask` (up to 64 entries per compilation).
pub(super) type InheritedValueKey = (HolderKey, u32, u64);

pub(super) fn inherited_value_key(entry: &NativeInheritedSlot) -> InheritedValueKey {
    let chain = entry
        .chain_cell
        .as_ref()
        .map_or(0, |cell| cell.valid_ptr() as usize);
    let holder = holder_key(entry.prototype, &entry.field, chain);
    (holder, entry.field.index, entry.value_bits())
}

#[derive(Clone, Copy)]
pub(super) struct GlobalValueCache {
    pub(super) valid: Variable,
    pub(super) bits: Variable,
    pub(super) owner: Variable,
    pub(super) shape_tag: i64,
}

pub(super) fn holder_key(
    object: usize,
    field: &NativeNamedSlot,
    chain_valid_ptr: usize,
) -> HolderKey {
    let (tag, identity) = field.shape.jit_identity();
    let version = field
        .shape
        .jit_layout_version_ptr()
        .map_or(0, |pointer| pointer as usize);
    (
        object,
        tag,
        identity,
        version,
        field.version,
        chain_valid_ptr,
    )
}

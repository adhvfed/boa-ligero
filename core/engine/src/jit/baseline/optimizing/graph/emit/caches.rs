//! What the emitter remembers about arrays, slots and value masks.

use super::*;

/// Proof state that a canonical value alias holds an unborrowed JS Array object.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum KnownArray {
    /// Statically guaranteed (e.g. freshly allocated `NewArray` / `NewI32Array`).
    Static,
    /// Verified at runtime into an `I8` SSA variable (`1` = unborrowed Array, `0` = unknown).
    Guarded(Variable),
    /// Verified at a dominating loop preheader where the loop cannot mutate indexed
    /// properties or `length`: `len == 0` whenever the receiver is not an unborrowed
    /// dense array of `kind`, so `idx64 >= len` guards all preconditions in one branch.
    HoistedDense {
        is_array: Option<Variable>,
        kind: crate::vm::IndexedKind,
        data_ptr: Value,
        len: Value,
        /// When `Some(alias)`, any `LoadIndexed` using an index with this
        /// canonical alias is proven `0 <= index < len` by a dominating loop
        /// preheader check, so both the bounds check and fallback are omitted.
        bce_index_alias: Option<u32>,
        /// When `Some(mut_alias)`, this array was proven pointer-distinct from
        /// `mut_alias` at the loop preheader, so indexed/length mutations on
        /// `mut_alias` alone preserve this hoisted backing and its `length`.
        excluded_mut_alias: Option<u32>,
    },
}

impl KnownArray {
    pub(super) fn downgrade_hoisted(self) -> Self {
        match self {
            Self::HoistedDense { is_array: None, .. } => Self::Static,
            Self::HoistedDense {
                is_array: Some(var),
                ..
            } => Self::Guarded(var),
            other => other,
        }
    }
}

/// Known truth value of a pure comparison on an immutable SSA `Value`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct KnownBool {
    /// `None` => compile-time constant `flag`; `Some(v)` => SSA `I8` `v` equal
    /// to `result ^ flag`.
    pub(super) ssa: Option<Value>,
    pub(super) flag: bool,
}

impl KnownBool {
    pub(super) const fn constant(value: bool) -> Self {
        Self {
            ssa: None,
            flag: value,
        }
    }

    pub(super) const fn ssa(value: Value, inverted: bool) -> Self {
        Self {
            ssa: Some(value),
            flag: inverted,
        }
    }
}

/// Canonical operand for pure equality GVN: a cross-frame alias ID (immune to
/// unsealed Cranelift SSA block-param splitting across blocks and inline calls),
/// a Cranelift SSA `Value` fallback, or compile-time constant NaN-boxed bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum EqOperand {
    Alias(u32),
    Ssa(Value),
    ConstBits(u64),
}

impl EqOperand {
    fn sort_key(self) -> (u8, u64) {
        match self {
            Self::Alias(a) => (0, u64::from(a)),
            Self::Ssa(v) => (1, u64::from(v.as_u32())),
            Self::ConstBits(bits) => (2, bits),
        }
    }
}

pub(super) type EqKey = (EqOperand, EqOperand, Equality);

pub(super) fn canonical_eq_key(a: EqOperand, b: EqOperand, mode: Equality) -> EqKey {
    if a.sort_key() <= b.sort_key() {
        (a, b, mode)
    } else {
        (b, a, mode)
    }
}

/// Pure, flow-sensitive knowledge about immutable Cranelift SSA `Value`s.
///
/// Because Cranelift SSA `Value`s are immutable bit-patterns and both `Int32`
/// tag checks and non-coercing equality comparisons are side-effect-free,
/// entries are never invalidated by stores, calls, or GC — only intersected at
/// CFG joins to preserve SSA dominance.
#[derive(Clone, Default)]
pub(super) struct ValueKnowledge {
    /// Boxed `JsValue` `bits` (`I64`) known to hold `JIT_INT32_TAG` -> unboxed `I32`.
    pub(super) int32: FxHashMap<Value, Value>,
    /// Boxed `JsValue` `bits` (`I64`) proven not equal to `JIT_NULL_BITS`.
    pub(super) non_null: FxHashSet<Value>,
    /// Pure `(lhs, rhs, mode)` equality result (`Strict` or `Loose`).
    pub(super) eq: FxHashMap<EqKey, KnownBool>,
}

impl ValueKnowledge {
    pub(super) fn is_empty(&self) -> bool {
        self.int32.is_empty() && self.non_null.is_empty() && self.eq.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.int32.clear();
        self.non_null.clear();
        self.eq.clear();
    }

    pub(super) fn intersect(&mut self, other: &Self) {
        self.int32
            .retain(|bits, val| other.int32.get(bits) == Some(val));
        self.non_null.retain(|bits| other.non_null.contains(bits));
        self.eq.retain(|key, kb| other.eq.get(key) == Some(kb));
    }

    pub(super) fn merge_from(&mut self, other: Self) {
        for (bits, val) in other.int32 {
            self.int32.entry(bits).or_insert(val);
        }
        self.non_null.extend(other.non_null);
        for (key, kb) in other.eq {
            self.eq.entry(key).or_insert(kb);
        }
    }
}

/// Tracks merged return-path state across all `Step::Return` exits of a frame.
#[derive(Default)]
pub(super) enum ReturnMerge<T> {
    #[default]
    Disabled,
    Unvisited,
    Value(T),
}

impl<T> ReturnMerge<T> {
    pub(super) fn into_value(self) -> Option<T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Disabled | Self::Unvisited => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct KnownValidMasks {
    pub(super) const_global: u64,
    pub(super) inherited: u64,
    pub(super) instanceof: u64,
    pub(super) vconstruct: u64,
    pub(super) realm_poison_clear: bool,
    pub(super) array_proto_clean: bool,
}

impl KnownValidMasks {
    pub(super) const ALL: Self = Self {
        const_global: u64::MAX,
        inherited: u64::MAX,
        instanceof: u64::MAX,
        vconstruct: u64::MAX,
        realm_poison_clear: true,
        array_proto_clean: true,
    };

    pub(super) fn intersect(self, other: Self) -> Self {
        Self {
            const_global: self.const_global & other.const_global,
            inherited: self.inherited & other.inherited,
            instanceof: self.instanceof & other.instanceof,
            vconstruct: self.vconstruct & other.vconstruct,
            realm_poison_clear: self.realm_poison_clear && other.realm_poison_clear,
            array_proto_clean: self.array_proto_clean && other.array_proto_clean,
        }
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self {
            const_global: self.const_global | other.const_global,
            inherited: self.inherited | other.inherited,
            instanceof: self.instanceof | other.instanceof,
            vconstruct: self.vconstruct | other.vconstruct,
            realm_poison_clear: self.realm_poison_clear || other.realm_poison_clear,
            array_proto_clean: self.array_proto_clean || other.array_proto_clean,
        }
    }

    pub(super) fn subtract(self, clobbered: Self) -> Self {
        Self {
            const_global: self.const_global & !clobbered.const_global,
            inherited: self.inherited & !clobbered.inherited,
            instanceof: self.instanceof & !clobbered.instanceof,
            vconstruct: self.vconstruct & !clobbered.vconstruct,
            realm_poison_clear: self.realm_poison_clear && !clobbered.realm_poison_clear,
            array_proto_clean: self.array_proto_clean && !clobbered.array_proto_clean,
        }
    }
}

#[derive(Default)]
pub(super) enum SlotCacheMutation {
    #[default]
    None,
    Partial {
        keys: FxHashSet<JsString>,
        index_or_length: bool,
        /// When `index_or_length` is `true`, `Some(alias)` (`alias != 0`) iff
        /// every recorded indexed/length mutation targeted that single
        /// canonical array alias.
        index_mut_alias: Option<u32>,
    },
    All,
}

impl SlotCacheMutation {
    pub(super) const MAX_TRACKED_KEYS: usize = 16;

    pub(super) fn has_index_or_length(&self) -> bool {
        match self {
            Self::None => false,
            Self::Partial {
                index_or_length, ..
            } => *index_or_length,
            Self::All => true,
        }
    }

    pub(super) fn index_mut_alias(&self) -> Option<u32> {
        match self {
            Self::Partial {
                index_or_length: true,
                index_mut_alias,
                ..
            } => *index_mut_alias,
            _ => None,
        }
    }

    pub(super) fn record_all(&mut self) {
        *self = Self::All;
    }

    pub(super) fn record_key(&mut self, key: &JsString) {
        let is_len = *key == StaticJsStrings::LENGTH
            || matches!(PropertyKey::from(key.clone()), PropertyKey::Index(_));
        match self {
            Self::All => {}
            Self::None => {
                let mut keys = FxHashSet::default();
                keys.insert(key.clone());
                *self = Self::Partial {
                    keys,
                    index_or_length: is_len,
                    index_mut_alias: None,
                };
            }
            Self::Partial {
                keys,
                index_or_length,
                index_mut_alias,
            } => {
                if is_len {
                    *index_or_length = true;
                    *index_mut_alias = None;
                }
                keys.insert(key.clone());
                if keys.len() > Self::MAX_TRACKED_KEYS {
                    *self = Self::All;
                }
            }
        }
    }

    pub(super) fn record_index_or_length(&mut self) {
        self.record_index_or_length_for(0);
    }

    pub(super) fn record_index_or_length_for(&mut self, alias: u32) {
        let incoming = (alias != 0).then_some(alias);
        match self {
            Self::All => {}
            Self::None => {
                *self = Self::Partial {
                    keys: FxHashSet::default(),
                    index_or_length: true,
                    index_mut_alias: incoming,
                };
            }
            Self::Partial {
                index_or_length,
                index_mut_alias,
                ..
            } => {
                if *index_or_length {
                    if *index_mut_alias != incoming {
                        *index_mut_alias = None;
                    }
                } else {
                    *index_or_length = true;
                    *index_mut_alias = incoming;
                }
            }
        }
    }

    pub(super) fn record_written_properties(&mut self, written: &WrittenProperties) {
        match written {
            WrittenProperties::All => self.record_all(),
            WrittenProperties::Names(names) => {
                for name in names {
                    self.record_key(name);
                }
            }
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        match other {
            Self::None => {}
            Self::All => *self = Self::All,
            Self::Partial {
                keys: other_keys,
                index_or_length: other_idx,
                index_mut_alias: other_alias,
            } => match self {
                Self::All => {}
                Self::None => {
                    *self = Self::Partial {
                        keys: other_keys.clone(),
                        index_or_length: *other_idx,
                        index_mut_alias: *other_alias,
                    };
                }
                Self::Partial {
                    keys,
                    index_or_length,
                    index_mut_alias,
                } => {
                    if *other_idx {
                        if *index_or_length {
                            if *index_mut_alias != *other_alias {
                                *index_mut_alias = None;
                            }
                        } else {
                            *index_or_length = true;
                            *index_mut_alias = *other_alias;
                        }
                    }
                    keys.extend(other_keys.iter().cloned());
                    if keys.len() > Self::MAX_TRACKED_KEYS {
                        *self = Self::All;
                    }
                }
            },
        }
    }

    pub(super) fn mutates_key(&self, key: &JsString) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Partial {
                keys,
                index_or_length,
                ..
            } => {
                keys.contains(key)
                    || (*index_or_length
                        && (*key == StaticJsStrings::LENGTH
                            || matches!(PropertyKey::from(key.clone()), PropertyKey::Index(_))))
            }
        }
    }

    pub(super) fn apply_to(
        &self,
        cache: &mut FxHashMap<(u32, JsString), CachedSlot>,
        allocated: bool,
    ) {
        self.apply_to_with_arrays(cache, allocated, None, None);
    }

    pub(super) fn apply_to_with_arrays(
        &self,
        cache: &mut FxHashMap<(u32, JsString), CachedSlot>,
        allocated: bool,
        known_arrays: Option<&FxHashMap<u32, KnownArray>>,
        override_index_mut_alias: Option<u32>,
    ) {
        match self {
            Self::All => cache.clear(),
            Self::None => {
                if allocated {
                    cache
                        .retain(|_, entry| entry.kind == SlotCacheKind::Rooted || entry.non_owning);
                }
            }
            Self::Partial {
                keys,
                index_or_length,
                index_mut_alias,
            } => {
                let effective_mut_alias = override_index_mut_alias.or(*index_mut_alias);
                cache.retain(|&(owner_alias, ref entry_name), entry| {
                    let kind_ok = entry.kind == SlotCacheKind::Rooted
                        || entry.non_owning
                        || (!allocated
                            && matches!(
                                entry.kind,
                                SlotCacheKind::TransientShared | SlotCacheKind::NoGcObject
                            ));
                    if !kind_ok {
                        return false;
                    }
                    let preserved_by_non_alias = entry.is_index_or_length
                        && effective_mut_alias.is_some_and(|mut_alias| {
                            known_arrays.is_some_and(|arrays| {
                                matches!(
                                    arrays.get(&owner_alias),
                                    Some(KnownArray::HoistedDense {
                                        excluded_mut_alias: Some(ex),
                                        ..
                                    }) if *ex == mut_alias
                                )
                            })
                        });
                    if preserved_by_non_alias {
                        return true;
                    }
                    !keys.contains(entry_name) && (!*index_or_length || !entry.is_index_or_length)
                });
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotCacheKind {
    /// Fully rooted `Pair` (or non-owning primitive): valid for any load and across GC allocations.
    Rooted,
    /// `Pair` where non-object owning values are rooted while `JsObject` values have `owner == 0`:
    /// valid for `no_gc_object` loads across GC-free operations, invalidated on GC allocations.
    NoGcObject,
    /// Transient pointer into a shared-shape object's storage: valid for `transient || transient_shared` loads.
    TransientShared,
    /// Transient pointer into any object's storage: valid only for `transient` loads.
    Transient,
}

impl SlotCacheKind {
    pub(super) fn weaken(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Rooted, Self::Rooted) => Some(Self::Rooted),
            (Self::NoGcObject | Self::Rooted, Self::NoGcObject)
            | (Self::NoGcObject, Self::Rooted) => Some(Self::NoGcObject),
            (Self::NoGcObject, _) | (_, Self::NoGcObject) => None,
            (Self::Transient, _) | (_, Self::Transient) => Some(Self::Transient),
            _ => Some(Self::TransientShared),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WriteSrcKind {
    Any,
    NonOwning,
    Nullish,
    Object,
    ObjectOrNull,
}

impl WriteSrcKind {
    pub(super) fn from_reg_type(ty: KnownType) -> Self {
        if ty.is_nullish() {
            Self::Nullish
        } else if ty.is_non_owning() {
            Self::NonOwning
        } else if ty.is_object() {
            Self::Object
        } else if ty.is_object_or_null() {
            Self::ObjectOrNull
        } else {
            Self::Any
        }
    }
}

#[derive(Clone)]
pub(super) struct LoopIndexField {
    pub(super) container_class: u32,
    pub(super) prop: JsString,
    pub(super) snapshot: Option<NativeOwnSnapshot>,
}

/// Single loop-invariant array target mutated by indexed/length operations in
/// a peeled `for` loop (e.g., `dst.push(x)` or `coll.add(x)` -> `this.elms.push(x)`).
#[derive(Clone)]
pub(super) enum LoopIndexTarget {
    /// Direct array value class in the enclosing frame.
    Direct(u32),
    /// Property `prop` of a container value class in the enclosing frame,
    /// optionally paired with the monomorphic own-slot snapshot observed in
    /// the mutating helper for preheader non-aliasing verification.
    Field(Box<LoopIndexField>),
}

impl LoopIndexTarget {
    pub(super) fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Direct(a), Self::Direct(b)) => a == b,
            (Self::Field(a), Self::Field(b)) => {
                a.container_class == b.container_class && a.prop == b.prop
            }
            _ => false,
        }
    }

    pub(super) const fn root_class(&self) -> u32 {
        match self {
            Self::Direct(cls) => *cls,
            Self::Field(field) => field.container_class,
        }
    }
}

#[derive(Clone)]
pub(super) struct ForLoopPeel {
    pub(super) header_pc: u32,
    pub(super) cond_idx: usize,
    pub(super) branch_idx: usize,
    pub(super) body_pc: u32,
    pub(super) exit_pc: u32,
    pub(super) hoist_indexed_kind: Option<crate::vm::IndexedKind>,
    /// `(index_reg, bound_reg)` when the peeled `for` loop has a canonical
    /// ascending `Int32` counter (`delta == 1`, invariant in body) bounded by a
    /// loop-invariant `Int32` `bound_reg` (`index_reg < bound_reg`).
    pub(super) bounded_index: Option<(
        crate::vm::opcode::RegisterOperand,
        crate::vm::opcode::RegisterOperand,
    )>,
    /// When `Some`, every indexed/length mutation inside the loop targets this
    /// single loop-invariant array (or container field), so any hoisted array
    /// proven pointer-distinct from it at `peel_body_entry` remains valid.
    pub(super) excluded_index_mut: Option<LoopIndexTarget>,
}

pub(super) struct PeeledLoopState {
    pub(super) slot_cache: FxHashMap<(u32, JsString), CachedSlot>,
    pub(super) known_arrays: FxHashMap<u32, KnownArray>,
    pub(super) known_field_aliases: FxHashMap<(u32, JsString), u32>,
    pub(super) excluded_mut_alias: Option<u32>,
    pub(super) known_valid_masks: KnownValidMasks,
    pub(super) value_knowledge: ValueKnowledge,
    pub(super) peel_emitted_roots: bool,
}

#[derive(Clone, Copy)]
pub(super) struct CachedSlot {
    pub(super) value: Pair,
    pub(super) kind: SlotCacheKind,
    pub(super) is_index_or_length: bool,
    pub(super) source_facts: Option<ReceiverFacts>,
    /// True if the slot currently holds a non-owning primitive (int32/f64/bool/null/undefined).
    pub(super) non_owning: bool,
    /// True if the slot currently holds a `JsObject` or `null` (never String/Symbol/BigInt).
    pub(super) object_or_null: bool,
    /// Canonical cross-frame alias ID of the loaded/stored value (or 0).
    pub(super) dst_alias: u32,
}

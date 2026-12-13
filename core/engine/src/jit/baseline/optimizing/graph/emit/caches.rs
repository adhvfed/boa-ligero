//! What the emitter remembers about arrays, slots and value masks.

use super::*;

/// Proof state that a canonical value alias holds an unborrowed JS Array object.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum KnownArray {
    /// Statically guaranteed (e.g. freshly allocated `NewArray` / `NewI32Array`).
    Static,
    /// Verified at runtime into an `I8` SSA variable (`1` = unborrowed Array, `0` = unknown).
    Guarded(Variable),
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
}

impl KnownValidMasks {
    pub(super) const ALL: Self = Self {
        const_global: u64::MAX,
        inherited: u64::MAX,
        instanceof: u64::MAX,
        vconstruct: u64::MAX,
        realm_poison_clear: true,
    };

    pub(super) fn intersect(self, other: Self) -> Self {
        Self {
            const_global: self.const_global & other.const_global,
            inherited: self.inherited & other.inherited,
            instanceof: self.instanceof & other.instanceof,
            vconstruct: self.vconstruct & other.vconstruct,
            realm_poison_clear: self.realm_poison_clear && other.realm_poison_clear,
        }
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self {
            const_global: self.const_global | other.const_global,
            inherited: self.inherited | other.inherited,
            instanceof: self.instanceof | other.instanceof,
            vconstruct: self.vconstruct | other.vconstruct,
            realm_poison_clear: self.realm_poison_clear || other.realm_poison_clear,
        }
    }

    pub(super) fn subtract(self, clobbered: Self) -> Self {
        Self {
            const_global: self.const_global & !clobbered.const_global,
            inherited: self.inherited & !clobbered.inherited,
            instanceof: self.instanceof & !clobbered.instanceof,
            vconstruct: self.vconstruct & !clobbered.vconstruct,
            realm_poison_clear: self.realm_poison_clear && !clobbered.realm_poison_clear,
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
    },
    All,
}

impl SlotCacheMutation {
    pub(super) const MAX_TRACKED_KEYS: usize = 16;

    pub(super) fn record_all(&mut self) {
        *self = Self::All;
    }

    pub(super) fn record_key(&mut self, key: &JsString) {
        let is_len = *key == StaticJsStrings::LENGTH;
        match self {
            Self::All => {}
            Self::None => {
                let mut keys = FxHashSet::default();
                keys.insert(key.clone());
                *self = Self::Partial {
                    keys,
                    index_or_length: is_len,
                };
            }
            Self::Partial {
                keys,
                index_or_length,
            } => {
                *index_or_length |= is_len;
                keys.insert(key.clone());
                if keys.len() > Self::MAX_TRACKED_KEYS {
                    *self = Self::All;
                }
            }
        }
    }

    pub(super) fn record_index_or_length(&mut self) {
        match self {
            Self::All => {}
            Self::None => {
                *self = Self::Partial {
                    keys: FxHashSet::default(),
                    index_or_length: true,
                };
            }
            Self::Partial {
                index_or_length, ..
            } => {
                *index_or_length = true;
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
            } => match self {
                Self::All => {}
                Self::None => {
                    *self = Self::Partial {
                        keys: other_keys.clone(),
                        index_or_length: *other_idx,
                    };
                }
                Self::Partial {
                    keys,
                    index_or_length,
                } => {
                    *index_or_length |= *other_idx;
                    keys.extend(other_keys.iter().cloned());
                    if keys.len() > Self::MAX_TRACKED_KEYS {
                        *self = Self::All;
                    }
                }
            },
        }
    }

    pub(super) fn apply_to(
        &self,
        cache: &mut FxHashMap<(u32, JsString), CachedSlot>,
        allocated: bool,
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
            } => {
                cache.retain(|(_, entry_name), entry| {
                    (entry.kind == SlotCacheKind::Rooted
                        || entry.non_owning
                        || (!allocated
                            && matches!(
                                entry.kind,
                                SlotCacheKind::TransientShared | SlotCacheKind::NoGcObject
                            )))
                        && !keys.contains(entry_name)
                        && (!*index_or_length || !entry.is_index_or_length)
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
}

impl WriteSrcKind {
    pub(super) fn from_reg_type(ty: KnownType) -> Self {
        if ty.is_nullish() {
            Self::Nullish
        } else if ty.is_non_owning() {
            Self::NonOwning
        } else if ty.is_object() {
            Self::Object
        } else {
            Self::Any
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ForLoopPeel {
    pub(super) header_pc: u32,
    pub(super) cond_idx: usize,
    pub(super) branch_idx: usize,
    pub(super) body_pc: u32,
    pub(super) exit_pc: u32,
}

pub(super) struct PeeledLoopState {
    pub(super) slot_cache: FxHashMap<(u32, JsString), CachedSlot>,
    pub(super) known_arrays: FxHashMap<u32, KnownArray>,
    pub(super) known_valid_masks: KnownValidMasks,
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
    /// Canonical cross-frame alias ID of the loaded/stored value (or 0).
    pub(super) dst_alias: u32,
}

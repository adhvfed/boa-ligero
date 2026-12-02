use arrayvec::ArrayVec;
use itertools::Itertools;
use std::{cell::Cell, fmt};

use boa_gc::GcRefCell;
use boa_macros::{Finalize, Trace};

use crate::{
    JsObject, JsString, JsValue,
    object::{
        ErasedObject,
        shape::{
            Shape, WeakShape,
            slot::{Slot, SlotAttributes},
        },
    },
    property::PropertyKey,
    string::StaticJsStrings,
};

mod write;
use write::WriteTransition;

#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
mod native;
#[cfg(all(
    feature = "jit",
    target_pointer_width = "64",
    not(feature = "jsvalue-enum")
))]
pub(crate) use native::{
    NativeInheritedSlot, NativeNamedSlot, NativeOwnCache, NativeOwnSlot, NativeOwnSnapshot,
};

#[cfg(test)]
mod tests;

pub(crate) const PIC_CAPACITY: usize = 4;

// ---------------------------------------------------------------------------
// Element-access inline cache
// ---------------------------------------------------------------------------

/// The kind of indexed storage observed at an element-access site.
///
/// Stored in [`ElementIC`] as feedback for both the interpreter fast path
/// and the JIT Stage 2 specialiser. Knowing that a site always sees
/// `DenseI32` lets the JIT emit a direct `i32` load without a tag check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexedKind {
    /// All elements are `i32` (stored as `ThinVec<i32>`).
    DenseI32,
    /// All elements fit in `f64` (stored as `ThinVec<f64>`).
    DenseF64,
    /// Elements are arbitrary `JsValue`s (stored as `ThinVec<JsValue>`).
    DenseElement,
    /// Sparse storage whose observed indexed property was a data descriptor.
    SparseData,
}

/// The seeded payload of an [`ElementIC`]. Bundled into its own struct so
/// that the unseeded state can be represented as `None` without needing a
/// sentinel `WeakShape` value.
#[derive(Clone, Debug, Trace, Finalize)]
struct ElementICEntry {
    /// Raw heap address of the cached receiver shape. Used for the hot-path
    /// pointer-equality compare. Never read without also checking `shape`
    /// liveness — see [`ElementIC::matches`].
    #[unsafe_ignore_trace]
    shape_addr: usize,

    /// Weak liveness guard for the cached shape.
    shape: WeakShape,

    /// The kind of indexed storage observed when this entry was created.
    /// `IndexedKind` contains no GC-managed pointers.
    #[unsafe_ignore_trace]
    indexed_kind: IndexedKind,
}

/// A single-entry inline cache for `GetPropertyByValue` /
/// `SetPropertyByValue` sites whose key is a numeric index (`obj[i]`).
///
/// ## Design
///
/// Unlike the named-property PIC, element-access ICs are monomorphic: a
/// site that iterates over one indexed receiver is the overwhelming common case.
/// When a second (different) receiver shape is observed we overwrite the
/// entry with the new shape, betting that the most-recent winner is the
/// future winner too (last-write-wins eviction).
///
/// ## Interior mutability
///
/// The seeded entry is held in a `GcRefCell` so that `seed` can update
/// the IC through a shared `&ElementIC` reference, matching the access
/// pattern used by the named-property `InlineCache::set`. The borrow
/// discipline mirrors the PIC: `matches` holds a short-lived immutable
/// borrow, `seed` holds a brief mutable borrow on the cold (miss) path.
///
/// ## GC soundness
///
/// The raw heap address is stored alongside a [`WeakShape`] liveness guard,
/// and the two checks are always performed together in
/// [`ElementIC::matches`] so a reused address cannot hit a stale entry.
///
/// ## JIT fuel
///
/// [`ElementIC::indexed_kind`] exposes the observed storage kind so that JIT
/// Stage 2 can emit a specialised load (e.g. a direct `i32` array read)
/// without re-profiling element accesses from scratch.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct ElementIC {
    /// Cached entry, or `None` when the IC is unseeded (cold site).
    /// `GcRefCell` for interior mutability through a `&CodeBlock` reference.
    entry: GcRefCell<Option<ElementICEntry>>,
}

impl ElementIC {
    /// Return an empty (unseeded) IC.
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            entry: GcRefCell::new(None),
        }
    }

    /// Fused address + liveness check — the hot path.
    ///
    /// Returns `Some(kind)` iff the IC has a seeded entry whose shape is
    /// the same live shape as `shape`, `None` on any miss (including the
    /// unseeded state).
    ///
    /// The `Option` unwrap short-circuits before the address compare for
    /// the cold (unseeded) case; the address compare short-circuits before
    /// `is_upgradable()` for the wrong-shape case.
    #[inline]
    pub(crate) fn matches(&self, shape: &Shape) -> Option<IndexedKind> {
        let entry_ref = self.entry.borrow();
        let entry = entry_ref.as_ref()?;
        if entry.shape_addr == shape.to_addr_usize() && entry.shape.is_upgradable() {
            Some(entry.indexed_kind)
        } else {
            None
        }
    }

    /// Seed (or overwrite) the IC with the observed `(shape, indexed_kind)`.
    ///
    /// Called on the slow path when the receiver exposes cacheable indexed data. On the
    /// next execution with the same receiver shape, [`matches`] returns
    /// `Some(kind)` and the fast path skips generic internal-method dispatch
    /// and property-key conversion.
    ///
    /// [`matches`]: ElementIC::matches
    pub(crate) fn seed(&self, shape: &Shape, kind: IndexedKind) {
        *self.entry.borrow_mut() = Some(ElementICEntry {
            shape_addr: shape.to_addr_usize(),
            shape: shape.into(),
            indexed_kind: kind,
        });
    }

    /// Expose the cached indexed-storage kind for JIT feedback queries.
    ///
    /// Returns `None` when the IC is unseeded.
    #[inline]
    #[allow(dead_code)] // consumed by JIT Stage 2
    pub(crate) fn indexed_kind(&self) -> Option<IndexedKind> {
        self.entry.borrow().as_ref().map(|e| e.indexed_kind)
    }
}

// ---------------------------------------------------------------------------
// Named-property polymorphic inline cache (existing)
// ---------------------------------------------------------------------------

/// A cached shape-to-slot mapping for a polymorphic inline cache.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct CacheEntry {
    pub(crate) shape: WeakShape,

    /// Shape of the immediate prototype that owns an inherited property.
    prototype_shape: Option<WeakShape>,

    #[unsafe_ignore_trace]
    pub(crate) slot: Slot,
}

/// The layouts of a receiver and of its first prototype before a read.
pub(crate) struct GetterSnapshot {
    shape: Shape,
    prototype_shape: Option<Shape>,
}

/// A data property that the receiver's second prototype owns, as in `instance`
/// -> `Derived.prototype` -> `Base.prototype`. All three layouts are shared.
/// The receiver's layout fixes the first prototype, and the first prototype's
/// layout fixes the owner, so together the shapes fix where the value lives.
#[derive(Clone, Debug, Trace, Finalize)]
struct SecondPrototypeEntry {
    shape: WeakShape,
    prototype_shape: WeakShape,
    holder_shape: WeakShape,
    index: u32,
}

/// An inline cache entry for a property access.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct InlineCache {
    /// The property that is accessed.
    pub(crate) name: JsString,

    /// Multiple cached shape-to-slot entries.
    pub(crate) entries: GcRefCell<ArrayVec<CacheEntry, PIC_CAPACITY>>,

    /// The last observed named-property addition at this site.
    transition: GcRefCell<Option<Box<WriteTransition>>>,

    /// Reads that the second prototype serves. They are rare, so they stay
    /// out of `entries` to keep that hot path and its entries small.
    second_prototype: GcRefCell<Option<Box<ArrayVec<SecondPrototypeEntry, PIC_CAPACITY>>>>,

    /// Accessor properties that the receiver or its first prototype owns. Each entry holds the
    /// slot of the getter, and the shapes that fix where it is. The getter itself is read from the
    /// slot on each use, so replacing it needs no new entry. They stay out of `entries`,
    /// whose readers load a slot as the value of the property.
    getters: GcRefCell<Option<Box<ArrayVec<CacheEntry, PIC_CAPACITY>>>>,

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    native_own: std::cell::RefCell<std::rc::Weak<NativeOwnCache>>,

    /// Whether this access site has seen too many shapes and should no longer be cached.
    #[unsafe_ignore_trace]
    pub(crate) megamorphic: Cell<bool>,
}

impl fmt::Display for InlineCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(name:{} entries:", self.name.display_escaped())?;

        if self.megamorphic.get() {
            return write!(f, "(megamorphic))");
        }

        let entries = self.entries.borrow();
        let entries = entries.iter().map(|e| e.shape.to_addr_usize()).format(", ");

        write!(f, "({entries:#x}))")
    }
}

impl InlineCache {
    pub(crate) fn new(name: JsString) -> Self {
        Self {
            name,
            entries: GcRefCell::new(ArrayVec::new()),
            transition: GcRefCell::new(None),
            second_prototype: GcRefCell::new(None),
            getters: GcRefCell::new(None),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            native_own: std::cell::RefCell::default(),
            megamorphic: Cell::new(false),
        }
    }

    /// Cache a `(shape, slot)` pair for a data property. If the cache is full, transition to
    /// megamorphic and stop caching. Stale (dead-weak) entries are evicted
    /// before deciding whether the cache is full.
    pub(crate) fn set(&self, shape: &Shape, slot: Slot) {
        let inherited = slot.attributes.contains(SlotAttributes::PROTOTYPE);
        // An inherited hit relies on the receiver having no own slot. A
        // unique shape can gain an own slot without changing its identity.
        if self.megamorphic.get()
            || slot.attributes.is_accessor_descriptor()
            || (inherited && shape.is_unique())
        {
            return;
        }

        let mut entries = self.entries.borrow_mut();

        // Cleanup pass: drop entries whose shape has been collected. This
        // is the only place we pay the cost of touching weak refs, since
        // `set` runs only on misses.
        entries.retain(|entry| entry.shape.is_upgradable() && !entry.shape.points_to(shape));

        let prototype_shape = if inherited {
            let Some(prototype_shape) =
                shape.with_prototype(|prototype| prototype.map(|obj| obj.borrow().shape().into()))
            else {
                return;
            };
            Some(prototype_shape)
        } else {
            None
        };

        let new_entry = CacheEntry {
            shape: shape.into(),
            prototype_shape,
            slot,
        };

        if entries.try_push(new_entry).is_err() {
            // Polymorphic cache is full, transition to megamorphic.
            self.megamorphic.set(true);
            entries.clear();
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if let Some(native) = self.native_own.borrow().upgrade() {
            if self.megamorphic.get() {
                native.clear();
            } else {
                native.observe(shape, slot);
            }
        }
    }

    /// Cache a data property that the second prototype of the receiver owns.
    /// The receiver and the first prototype must be shared layouts without
    /// the property, and both prototypes must use ordinary property reads.
    pub(crate) fn set_second_prototype(&self, receiver: &ErasedObject) {
        let shape = receiver.shape();
        if self.megamorphic.get() || !shape.is_shared() {
            return;
        }
        let key = PropertyKey::from(self.name.clone());
        if shape.lookup(&key).is_some() {
            return;
        }
        let Some((prototype_shape, holder_shape, index)) = shape.with_prototype(|prototype| {
            let prototype = prototype?;
            if !prototype.uses_permanently_ordinary_named_reads() {
                return None;
            }
            let prototype = prototype.try_borrow().ok()?;
            let prototype_shape = prototype.shape();
            if !prototype_shape.is_shared() || prototype_shape.lookup(&key).is_some() {
                return None;
            }
            prototype_shape.with_prototype(|holder| {
                let holder = holder?;
                if !holder.uses_permanently_ordinary_named_reads() {
                    return None;
                }
                let holder = holder.try_borrow().ok()?;
                let holder_shape = holder.shape();
                let slot = holder_shape.lookup(&key)?;
                (holder_shape.is_shared() && !slot.attributes.is_accessor_descriptor()).then(|| {
                    (
                        WeakShape::from(prototype_shape),
                        WeakShape::from(holder_shape),
                        slot.index,
                    )
                })
            })
        }) else {
            return;
        };

        let mut entries = self.second_prototype.borrow_mut();
        let entries = entries.get_or_insert_with(Box::default);
        entries.retain(|entry| entry.shape.is_upgradable() && !entry.shape.points_to(shape));
        let new_entry = SecondPrototypeEntry {
            shape: shape.into(),
            prototype_shape,
            holder_shape,
            index,
        };
        if entries.is_full() {
            // This list only speeds up reads from the second prototype. A full
            // list must not stop the first-level entries of the site.
            entries.clear();
        }
        entries.push(new_entry);
    }

    /// Note the layouts of a receiver and of its first prototype before a read that may run a
    /// getter, for [`Self::set_getter`]. A getter can change both objects.
    pub(crate) fn getter_snapshot(receiver: &ErasedObject) -> GetterSnapshot {
        let shape = receiver.shape().clone();
        let prototype_shape = shape.with_prototype(|prototype| {
            let prototype = prototype.as_ref()?;
            if !prototype.uses_ordinary_property_reads() {
                return None;
            }
            let prototype = prototype.try_borrow().ok()?;
            Some(prototype.shape().clone())
        });
        GetterSnapshot {
            shape,
            prototype_shape,
        }
    }

    /// Cache an accessor property with a getter that the receiver or its first prototype owns.
    /// `snapshot` is from before the read, and `slot` is what the read found.
    ///
    /// The shapes fix where the accessor lives. An inherited accessor needs a receiver layout that
    /// is shared, because a shared layout cannot gain an own property of the same name without
    /// a new layout. Both objects must use ordinary property reads. If the getter changed the layout
    /// of the receiver or the prototype, `slot` does not describe the layouts anymore, and
    /// nothing is cached.
    pub(crate) fn set_getter(
        &self,
        snapshot: &GetterSnapshot,
        receiver: &ErasedObject,
        slot: Slot,
    ) {
        let shape = &snapshot.shape;
        let inherited = slot.attributes.contains(SlotAttributes::PROTOTYPE);
        if self.megamorphic.get()
            || !slot.attributes.is_accessor_descriptor()
            || !slot.attributes.has_get()
            || (inherited && !shape.is_shared())
            || receiver.shape().to_addr_usize() != shape.to_addr_usize()
        {
            return;
        }
        let prototype_shape = if inherited {
            let Some(before) = &snapshot.prototype_shape else {
                return;
            };
            let unchanged = receiver.shape().with_prototype(|prototype| {
                let prototype = prototype.as_ref()?;
                let prototype = prototype.try_borrow().ok()?;
                Some(prototype.shape().to_addr_usize() == before.to_addr_usize())
            });
            if unchanged != Some(true) {
                return;
            }
            Some(WeakShape::from(before))
        } else {
            None
        };

        let mut entries = self.getters.borrow_mut();
        let entries = entries.get_or_insert_with(Box::default);
        entries.retain(|entry| entry.shape.is_upgradable() && !entry.shape.points_to(shape));
        if entries.is_full() {
            // These entries only speed up getters. A full list must not stop the other
            // entries of the site.
            entries.clear();
        }
        entries.push(CacheEntry {
            shape: shape.into(),
            prototype_shape,
            slot,
        });
    }

    /// Read the getter of a cached accessor: a function, or `undefined` when the accessor has
    /// no getter. Returns `None` if the receiver's layout has no entry, or the prototype
    /// that owns the accessor has another layout than the entry has, or an object is
    /// borrowed mutably. The caller checks that the receiver uses ordinary property reads.
    ///
    /// The caller calls the getter with the receiver of the read as `this`.
    #[inline(never)]
    pub(crate) fn read_getter(&self, object: &ErasedObject) -> Option<JsValue> {
        let entries = self.getters.borrow();
        let shape = object.shape();
        let entry = entries
            .as_ref()?
            .iter()
            .find(|entry| entry.shape.points_to(shape))?;
        let index = entry.slot.index as usize;
        let Some(prototype_shape) = &entry.prototype_shape else {
            return object.properties().storage.get(index).cloned();
        };
        shape.with_prototype(|prototype| {
            let prototype = prototype?.try_borrow().ok()?;
            prototype_shape
                .points_to(prototype.shape())
                .then(|| prototype.properties().storage.get(index).cloned())
                .flatten()
        })
    }

    /// Store into an own writable data slot or apply a guarded addition.
    #[inline]
    pub(crate) fn write_data(
        &self,
        object: &mut ErasedObject,
        value: JsValue,
    ) -> Result<(), JsValue> {
        let slot = self.with_entry(object.shape(), |entry| {
            let attributes = entry.slot.attributes;
            (!attributes.contains(SlotAttributes::PROTOTYPE)
                && attributes.contains(SlotAttributes::WRITABLE))
            .then_some(entry.slot.index as usize)
        });
        if let Some(slot) = slot {
            object.properties_mut().storage[slot] = value;
            return Ok(());
        }

        let transition = self.transition.borrow();
        let Some(shape) = transition
            .as_ref()
            .and_then(|entry| entry.destination(object))
        else {
            return Err(value);
        };

        let properties = object.properties_mut();
        properties.storage.push(value);
        properties.shape = shape;
        Ok(())
    }

    /// Validate a cached ordinary addition against a proposed receiver layout.
    /// The caller must check that the receiver can add properties.
    #[cfg(not(feature = "trace"))]
    #[inline]
    pub(crate) fn addition_shape(&self, shape: &Shape) -> Option<Shape> {
        self.transition
            .borrow()
            .as_ref()
            .and_then(|entry| entry.destination_for_shape(shape))
    }

    pub(crate) fn cache_addition(&self, key: &PropertyKey, before: &Shape, object: &ErasedObject) {
        if let Some(transition) = WriteTransition::new(key, before, object) {
            *self.transition.borrow_mut() = Some(Box::new(transition));
        }
    }

    /// Append a data property with the default attributes when the receiver
    /// has the layout that this site added the property to last time. The
    /// caller must have checked that the receiver uses ordinary definitions.
    #[inline]
    pub(crate) fn define_data(&self, object: &mut ErasedObject, value: &JsValue) -> bool {
        let Some(shape) = self
            .transition
            .borrow()
            .as_ref()
            .and_then(|entry| entry.destination(object))
        else {
            return false;
        };

        let properties = object.properties_mut();
        properties.storage.push(value.clone());
        properties.shape = shape;
        true
    }

    /// Remember the layout change of a definition at this site. `before` is
    /// the layout of `object` before the property was appended.
    pub(crate) fn cache_definition(
        &self,
        key: &PropertyKey,
        before: &Shape,
        object: &ErasedObject,
    ) {
        if let Some(transition) = WriteTransition::new_definition(key, before, object) {
            *self.transition.borrow_mut() = Some(Box::new(transition));
        }
    }

    /// Load a cached property from its own or inherited storage slot.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keeps the own-slot guard and load in the opcode handler"
    )]
    pub(crate) fn read_data(&self, object: &ErasedObject) -> Option<JsValue> {
        let shape = object.shape();
        self.with_entry(shape, |entry| {
            let index = entry.slot.index as usize;
            if let Some(prototype_shape) = &entry.prototype_shape {
                return Self::read_inherited_slot(shape, prototype_shape, index);
            }
            Some(object.properties().storage[index].clone())
        })
    }

    /// Like [`Self::read_data`], and it also serves a property that the
    /// second prototype owns. Opcode handlers with an own-slot fast path
    /// call `read_data`, which stays small.
    #[inline]
    pub(crate) fn read_data_deep(&self, object: &ErasedObject) -> Option<JsValue> {
        self.read_data(object)
            .or_else(|| self.read_second_prototype(object.shape()))
    }

    #[inline(never)]
    fn read_inherited_slot(
        shape: &Shape,
        prototype_shape: &WeakShape,
        index: usize,
    ) -> Option<JsValue> {
        shape.with_prototype(|prototype| {
            let prototype = prototype?.borrow();
            prototype_shape
                .points_to(prototype.shape())
                .then(|| prototype.properties().storage[index].clone())
        })
    }

    #[cold]
    #[inline(never)]
    fn read_second_prototype(&self, shape: &Shape) -> Option<JsValue> {
        let entries = self.second_prototype.borrow();
        let entry = entries
            .as_ref()?
            .iter()
            .find(|entry| entry.shape.points_to(shape))?;
        shape.with_prototype(|prototype| {
            let prototype = prototype?.try_borrow().ok()?;
            if !entry.prototype_shape.points_to(prototype.shape()) {
                return None;
            }
            prototype.shape().with_prototype(|holder| {
                let holder = holder?.try_borrow().ok()?;
                entry
                    .holder_shape
                    .points_to(holder.shape())
                    .then(|| {
                        holder
                            .properties()
                            .storage
                            .get(entry.index as usize)
                            .cloned()
                    })
                    .flatten()
            })
        })
    }

    /// Look up the cached slot for a receiver shape.
    #[inline]
    pub(crate) fn get(&self, shape: &Shape) -> Option<Slot> {
        self.with_entry(shape, |entry| {
            let Some(prototype_shape) = &entry.prototype_shape else {
                return Some(entry.slot);
            };
            shape.with_prototype(|prototype| {
                prototype_shape
                    .points_to(prototype?.borrow().shape())
                    .then_some(entry.slot)
            })
        })
    }

    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keeps the slot access in the opcode handler"
    )]
    fn with_entry<R>(&self, shape: &Shape, f: impl FnOnce(&CacheEntry) -> Option<R>) -> Option<R> {
        let entries = self.entries.borrow();
        let (first, rest) = entries.split_first()?;
        let entry = if first.shape.points_to(shape) {
            first
        } else {
            Self::find_secondary_entry(rest, shape)?
        };
        f(entry)
    }

    #[cold]
    #[inline(never)]
    fn find_secondary_entry<'a>(
        entries: &'a [CacheEntry],
        shape: &Shape,
    ) -> Option<&'a CacheEntry> {
        entries.iter().find(|entry| entry.shape.points_to(shape))
    }
}

/// Read a named data property from an ordinary object or its ordinary
/// prototype chain. Returns `None` for accessors, exotic objects and missing
/// properties, which need the generic lookup.
#[cfg(not(feature = "trace"))]
pub(crate) fn read_data_through_chain(object: &JsObject, cache: &InlineCache) -> Option<JsValue> {
    if !object.uses_ordinary_named_reads() {
        return None;
    }
    let object = object.try_borrow().ok()?;
    cache
        .read_data_deep(&object)
        .or_else(|| read_uncached_data(&object, cache))
}

/// What a read through the cache of a named property found.
pub(crate) enum CachedRead {
    /// The value of a data property.
    Value(JsValue),
    /// The getter of an accessor property: a function, or `undefined`.
    Getter(JsValue),
}

/// Like [`read_data_through_chain`], and it also finds the getter of an accessor that the cache
/// has seen. The getter is not called here, because the call can run JavaScript.
pub(crate) fn read_cached_through_chain(
    object: &JsObject,
    cache: &InlineCache,
) -> Option<CachedRead> {
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    let object = object.try_borrow().ok()?;
    if let Some(value) = cache.read_data_deep(&object) {
        return Some(CachedRead::Value(value));
    }
    if let Some(getter) = cache.read_getter(&object) {
        return Some(CachedRead::Getter(getter));
    }
    read_uncached_data(&object, cache).map(CachedRead::Value)
}

/// Read a named data property for a primitive receiver, from the prototype that its type has
/// (`String.prototype` for a string) or from the objects after it. Returns `None` for accessors,
/// exotic objects after the first one, and missing properties, which need the generic lookup.
///
/// The first object may be a string wrapper, like `String.prototype`. A wrapper answers for
/// its indices and for `length`, so those names are not read here. Any other name works as it
/// does for an ordinary object.
pub(crate) fn read_data_of_primitive(prototype: &JsObject, cache: &InlineCache) -> Option<JsValue> {
    let object = prototype.try_borrow().ok()?;
    if let Some(value) = cache.read_data(&object) {
        return Some(value);
    }
    if !prototype.uses_ordinary_property_reads() && cache.name == StaticJsStrings::LENGTH {
        return None;
    }
    read_uncached_data(&object, cache)
}

/// Resolve ordinary data properties even when many receivers share the site.
#[cold]
fn read_uncached_data(object: &ErasedObject, cache: &InlineCache) -> Option<JsValue> {
    let key = PropertyKey::from(cache.name.clone());
    if matches!(key, PropertyKey::Index(_)) {
        return None;
    }

    let mut current: Option<JsObject> = None;
    let mut depth = 0;
    loop {
        let borrowed = match &current {
            Some(holder) => {
                if !holder.uses_ordinary_named_reads() {
                    return None;
                }
                Some(holder.try_borrow().ok()?)
            }
            None => None,
        };
        let holder = borrowed.as_deref().unwrap_or(object);
        if let Some(mut slot) = holder.shape().lookup(&key) {
            if slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let value = holder.properties().storage[slot.index as usize].clone();
            if depth <= 1 {
                slot.attributes |= SlotAttributes::FOUND;
                if depth == 1 {
                    slot.attributes |= SlotAttributes::PROTOTYPE;
                }
                cache.set(object.shape(), slot);
            } else if depth == 2 {
                cache.set_second_prototype(object);
            }
            return Some(value);
        }
        let parent = holder.shape().prototype()?;
        drop(borrowed);
        current = Some(parent);
        depth += 1;
    }
}

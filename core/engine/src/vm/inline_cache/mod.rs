use arrayvec::ArrayVec;
use itertools::Itertools;
use std::{
    cell::{Cell, OnceCell},
    fmt,
    ops::Deref,
    rc::Rc,
};

use boa_gc::GcRefCell;
use boa_macros::{Finalize, Trace};

use crate::{
    JsObject, JsString, JsValue,
    object::{
        ErasedObject, WeakJsObject,
        shape::{
            Shape, WeakShape,
            chain::ChainCell,
            slot::{Slot, SlotAttributes},
        },
    },
    property::PropertyKey,
    string::StaticJsStrings,
};

mod write;
use write::{WriteTransition, WriteTransitions};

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
    NATIVE_INHERITED_CACHE_WAYS, NativeInheritedCache, NativeInheritedCachedSlot,
    NativeInheritedSlot, NativeMissingSlot, NativeNamedSlot, NativeOwnCache, NativeOwnSlot,
    NativeOwnSnapshot, NativeWriteTransition,
};

#[cfg(test)]
mod tests;

#[cfg(test)]
thread_local! {
    /// How many class fields a [`DefinitionCache`] defined on this thread.
    pub(crate) static CACHED_FIELD_DEFINITIONS: Cell<usize> = const { Cell::new(0) };
}

/// The layout change of the last definition of one class field. The next object with the
/// layout that the definition started from gets the field by appending its value.
#[derive(Debug, Default, Trace, Finalize)]
pub(crate) struct DefinitionCache(GcRefCell<Option<Box<WriteTransition>>>);

impl DefinitionCache {
    /// Append a data property with the default attributes when `object` has the layout
    /// that the last definition started from. The caller must have checked that `object`
    /// uses ordinary definitions.
    #[inline]
    pub(crate) fn define_data(&self, object: &mut ErasedObject, value: &JsValue) -> bool {
        let Some(shape) = self
            .0
            .borrow()
            .as_ref()
            .and_then(|entry| entry.destination(object))
        else {
            return false;
        };
        let properties = object.properties_mut();
        properties.storage.push_cloned(value);
        properties.set_shape(shape);
        #[cfg(test)]
        CACHED_FIELD_DEFINITIONS.with(|count| count.set(count.get() + 1));
        true
    }

    /// Remember the layout change of a definition of `key`. `before` is the layout of
    /// `object` before the definition.
    pub(crate) fn remember(&self, key: &PropertyKey, before: &Shape, object: &ErasedObject) {
        if let Some(transition) = WriteTransition::new_definition(key, before, object) {
            *self.0.borrow_mut() = Some(Box::new(transition));
        }
    }
}

pub(crate) const PIC_CAPACITY: usize = 6;

/// How many layouts a site that has seen more than [`PIC_CAPACITY`] of them keeps. The table has
/// sets of [`MEGAMORPHIC_WAYS`] entries, and the address of a layout selects the set.
const MEGAMORPHIC_CAPACITY: usize = 64;
const MEGAMORPHIC_WAYS: usize = 4;

type MegamorphicEntries = [Option<CacheEntry>; MEGAMORPHIC_CAPACITY];

#[cfg(test)]
thread_local! {
    /// How many reads and writes the table of a megamorphic site answered on this thread.
    pub(crate) static MEGAMORPHIC_HITS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// How many reads a chain entry answered on this thread: data properties, getters and
    /// missing properties.
    pub(crate) static CHAIN_READS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
}

#[cfg(test)]
fn count_chain_read(kind: usize) {
    CHAIN_READS.with(|reads| {
        let mut counts = reads.get();
        counts[kind] += 1;
        reads.set(counts);
    });
}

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

    /// Polymorphic interpreter hit counter used to order JIT shape checks hottest-first.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) hits: Cell<u32>,

    /// Inline-storage bitmask observed for this entry:
    /// - `INLINE_SEEN_NON_INLINE` (`0b01`): only non-inline (`INLINE_STORAGE_BIT == 0`) observed
    /// - `INLINE_SEEN_INLINE` (`0b10`): only inline (`INLINE_STORAGE_BIT == 1`) observed
    /// - `INLINE_SEEN_BOTH` (`0b11`): both observed (mixed; must mask bit 1)
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) inline_storage: Cell<u8>,
}

impl CacheEntry {
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(super) const INLINE_SEEN_NON_INLINE: u8 = 0b01;
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(super) const INLINE_SEEN_INLINE: u8 = 0b10;

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(super) fn inline_bit_for(shape: &Shape) -> u8 {
        if shape.has_inline_storage() {
            Self::INLINE_SEEN_INLINE
        } else {
            Self::INLINE_SEEN_NON_INLINE
        }
    }

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::unused_self)]
    fn record_hit(&self) {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        self.hits.set(self.hits.get().saturating_add(1));
    }

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::unused_self, unused_variables)]
    pub(super) fn observe_inline(&self, shape: &Shape) {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        {
            self.inline_storage
                .set(self.inline_storage.get() | Self::inline_bit_for(shape));
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(super) fn inline_mode(&self) -> native::InlineStorageMode {
        native::InlineStorageMode::from_bits(self.inline_storage.get())
    }
}

/// The layouts of a receiver and of its first prototype before a read.
pub(crate) struct GetterSnapshot {
    shape: Shape,
    prototype_shape: Option<Shape>,
}

/// What a chain entry found for the receiver's layout.
#[derive(Clone, Copy, Debug)]
enum ChainRead {
    /// A data property of the prototype at `depth`, where the first prototype has depth 1.
    Data { depth: u32, index: u32 },
    /// An accessor property with a getter of the prototype at `depth`.
    Getter { depth: u32, index: u32 },
    /// An accessor property with a setter on the receiver (`depth == 0`) or prototype at `depth`.
    Setter { depth: u32, index: u32 },
    /// No object on the chain has the property.
    Missing,
}

/// A read that the prototype chain answers beyond the first prototype, or a property that the
/// chain does not have. The receiver's layout fixes its own properties and its first prototype.
/// The cell says whether any object on the chain changed since the entry was made.
#[derive(Clone, Debug, Trace, Finalize)]
struct ChainEntry {
    shape: WeakShape,
    /// The layout version of a unique receiver layout, which can gain a property in place.
    #[unsafe_ignore_trace]
    version: u64,
    // SAFETY: A cell holds no garbage collected values.
    #[unsafe_ignore_trace]
    cell: Rc<ChainCell>,
    /// The prototype that owns the property, while the cell is valid. `None` for a missing
    /// property.
    holder: Option<WeakJsObject>,
    #[unsafe_ignore_trace]
    read: ChainRead,
    /// Interpreter hit counter used to order JIT shape checks hottest-first.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    hits: Cell<u32>,

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    inline_storage: Cell<u8>,
}

impl ChainEntry {
    #[inline(always)]
    #[allow(clippy::inline_always, clippy::unused_self)]
    fn record_hit(&self) {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        self.hits.set(self.hits.get().saturating_add(1));
    }

    #[inline(always)]
    #[allow(clippy::inline_always, clippy::unused_self, unused_variables)]
    pub(super) fn observe_inline(&self, shape: &Shape) {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        {
            self.inline_storage
                .set(self.inline_storage.get() | CacheEntry::inline_bit_for(shape));
        }
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(super) fn inline_mode(&self) -> native::InlineStorageMode {
        native::InlineStorageMode::from_bits(self.inline_storage.get())
    }
}

/// How many chain entries a site keeps. A site that sees more receiver layouts walks the chain for
/// the others, because each new entry can convert prototypes to unique layouts.
const CHAIN_CAPACITY: usize = 8;

/// Named property sites of one code block. Compiling and serializing a
/// script needs only the property names. In particular, a page can install
/// thousands of functions without ever calling most of them.
///
/// Materialize the feedback for a block together on its first access, keeping
/// the interpreter's contiguous indexing and stable addresses for the JIT.
/// The cell belongs to this code block, never to a shared script snapshot.
#[derive(Clone, Debug, Default, Trace, Finalize)]
pub(crate) struct InlineCaches {
    names: Box<[JsString]>,
    sites: OnceCell<Box<[InlineCache]>>,
}

impl InlineCaches {
    pub(crate) fn new(names: Box<[JsString]>) -> Self {
        Self {
            names,
            sites: OnceCell::new(),
        }
    }

    pub(crate) fn names(&self) -> &[JsString] {
        &self.names
    }

    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    #[cfg(any(
        test,
        all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )
    ))]
    pub(crate) fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    #[cold]
    fn create_sites(&self) -> Box<[InlineCache]> {
        self.names.iter().cloned().map(InlineCache::new).collect()
    }
}

impl Deref for InlineCaches {
    type Target = [InlineCache];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.sites.get_or_init(|| self.create_sites())
    }
}

/// An inline cache entry for a property access.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) struct InlineCache {
    /// The property that is accessed.
    pub(crate) name: JsString,

    /// Multiple cached shape-to-slot entries.
    pub(crate) entries: GcRefCell<ArrayVec<CacheEntry, PIC_CAPACITY>>,

    /// Observed named-property additions at this site (up to `PIC_CAPACITY`).
    transition: GcRefCell<Option<Box<WriteTransitions>>>,

    /// Reads that the prototype chain serves beyond the first prototype, and properties that the
    /// chain does not have. They stay out of `entries`, whose readers, the compiled code among
    /// them, do not check the chain.
    chain: GcRefCell<Option<Box<ArrayVec<ChainEntry, CHAIN_CAPACITY>>>>,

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
    native_own: GcRefCell<Option<boa_gc::WeakGc<NativeOwnCache>>>,

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    native_inherited: GcRefCell<Option<boa_gc::WeakGc<NativeInheritedCache>>>,

    /// The entries of a site that has seen more layouts than `entries` holds. A layout that
    /// lands on a used place replaces its entry. Only the interpreter's reads and writes look
    /// here. The compiled code and the feedback for it treat the site as uncached.
    megamorphic_entries: GcRefCell<Option<Box<MegamorphicEntries>>>,

    /// Whether this access site has seen more layouts than `entries` holds.
    #[unsafe_ignore_trace]
    pub(crate) megamorphic: Cell<bool>,

    /// The entry of a full set in `megamorphic_entries` that the next layout replaces.
    #[unsafe_ignore_trace]
    megamorphic_next: Cell<u8>,

    /// Whether `chain` has ever held an entry. Reads check it before they look at `chain`.
    #[unsafe_ignore_trace]
    has_chain: Cell<bool>,

    /// Whether the JIT has an own-slot guard to maintain at this site.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) has_native_own: Cell<bool>,

    /// Whether `native_inherited` has ever been populated by the JIT.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[unsafe_ignore_trace]
    pub(super) has_native_inherited: Cell<bool>,

    /// Whether this site has ever observed a receiver whose internal methods
    /// are not `&ORDINARY_INTERNAL_METHODS` (e.g. Array, Function, Proxy, primitive).
    #[unsafe_ignore_trace]
    observed_non_ordinary: Cell<bool>,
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
            chain: GcRefCell::new(None),
            getters: GcRefCell::new(None),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            native_own: GcRefCell::new(None),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            native_inherited: GcRefCell::new(None),
            megamorphic_entries: GcRefCell::new(None),
            megamorphic: Cell::new(false),
            megamorphic_next: Cell::new(0),
            has_chain: Cell::new(false),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            has_native_own: Cell::new(false),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            has_native_inherited: Cell::new(false),
            observed_non_ordinary: Cell::new(false),
        }
    }

    /// Record that this site observed a receiver without `&ORDINARY_INTERNAL_METHODS`.
    #[inline]
    pub(crate) fn observe_non_ordinary(&self) {
        self.observed_non_ordinary.set(true);
    }

    /// Whether this site has observed any receiver without `&ORDINARY_INTERNAL_METHODS`.
    #[inline]
    #[cfg_attr(
        not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )),
        allow(dead_code, reason = "only the native JIT reads it")
    )]
    pub(crate) fn observed_non_ordinary(&self) -> bool {
        self.observed_non_ordinary.get()
    }

    /// Cache a `(shape, slot)` pair for a data property. If the cache is full, the site becomes
    /// megamorphic, and stores its entries in a larger table for data reads.
    /// Stale (dead-weak) entries are evicted before deciding whether the cache is full.
    pub(crate) fn set(&self, shape: &Shape, slot: Slot) {
        let inherited = slot.attributes.contains(SlotAttributes::PROTOTYPE);
        // An inherited hit relies on the receiver having no own slot. A
        // unique shape can gain an own slot without changing its identity.
        if slot.attributes.is_accessor_descriptor() || (inherited && shape.is_unique()) {
            return;
        }
        if self.megamorphic.get() {
            self.set_megamorphic(shape, slot, inherited);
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
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            hits: Cell::new(1),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            inline_storage: Cell::new(CacheEntry::inline_bit_for(shape)),
        };

        if let Err(error) = entries.try_push(new_entry) {
            // Polymorphic cache is full, transition to megamorphic.
            self.megamorphic.set(true);
            let old = std::mem::take(&mut *entries);
            drop(entries);
            for entry in old {
                if let Some(old_shape) = entry.shape.upgrade()
                    && old_shape.is_shared()
                {
                    self.insert_megamorphic(&old_shape, entry);
                }
            }
            if shape.is_shared() {
                self.insert_megamorphic(shape, error.element());
            }
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        {
            if self.has_native_own.get() {
                self.update_native_own(shape, slot);
            }
            if inherited && self.has_native_inherited.get() {
                self.update_native_inherited_direct(shape, slot);
            }
        }
    }

    /// The first entry of the set of `shape` in the table of a megamorphic site.
    #[inline]
    fn megamorphic_set(shape: &Shape) -> usize {
        // Layouts are at least 16 bytes apart, so the low bits carry no information.
        let address = shape.to_addr_usize();
        let sets = MEGAMORPHIC_CAPACITY / MEGAMORPHIC_WAYS;
        (((address >> 4) ^ (address >> 9)) % sets) * MEGAMORPHIC_WAYS
    }

    /// Keep an entry of a megamorphic site. Only shared layouts are kept: their properties and
    /// their prototype never change, so the layout alone fixes the slot, as it does in `entries`.
    /// An entry holds weak layouts only, and no misses.
    #[cold]
    #[inline(never)]
    fn set_megamorphic(&self, shape: &Shape, slot: Slot, inherited: bool) {
        if !shape.is_shared() {
            return;
        }
        // Creating weak references can collect, so prepare them outside the table borrow.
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
        let entry = CacheEntry {
            shape: shape.into(),
            prototype_shape,
            slot,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            hits: Cell::new(1),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            inline_storage: Cell::new(CacheEntry::inline_bit_for(shape)),
        };
        self.insert_megamorphic(shape, entry);
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if inherited && self.has_native_inherited.get() {
            self.update_native_inherited_direct(shape, slot);
        } else if !inherited && self.has_native_own.get() {
            self.update_native_own(shape, slot);
        }
    }

    fn insert_megamorphic(&self, shape: &Shape, entry: CacheEntry) {
        let first = Self::megamorphic_set(shape);
        let mut table = self.megamorphic_entries.borrow_mut();
        let table = table.get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
        let set = &mut table[first..first + MEGAMORPHIC_WAYS];
        // A free entry, or one whose layout is gone, comes first. Otherwise the entries of the
        // set are replaced in turn.
        let way = set
            .iter()
            .position(|entry| {
                entry
                    .as_ref()
                    .is_none_or(|entry| !entry.shape.is_upgradable())
            })
            .unwrap_or_else(|| {
                let way = self.megamorphic_next.get();
                self.megamorphic_next
                    .set((way + 1) % MEGAMORPHIC_WAYS as u8);
                usize::from(way)
            });
        set[way] = Some(entry);
    }

    /// The entry of a megamorphic site for `shape`.
    #[cold]
    #[inline(never)]
    fn with_megamorphic_entry<R>(
        &self,
        shape: &Shape,
        f: impl FnOnce(&CacheEntry) -> Option<R>,
    ) -> Option<R> {
        let table = self.megamorphic_entries.borrow();
        let first = Self::megamorphic_set(shape);
        let entry = table.as_ref()?[first..first + MEGAMORPHIC_WAYS]
            .iter()
            .flatten()
            .find(|entry| entry.shape.points_to(shape))?;
        #[cfg(test)]
        MEGAMORPHIC_HITS.with(|hits| hits.set(hits.get() + 1));
        f(entry)
    }

    /// Cache what a walk of the prototype chain of `receiver` found: a property of `holder`, or no
    /// property when `holder` is `None`. The objects on the chain must use
    /// ordinary named reads for good, as far as the read went, and for a missing property every
    /// object must use ordinary reads for every key.
    fn set_chain(&self, receiver: &ErasedObject, holder: Option<&JsObject>, read: ChainRead) {
        let shape = receiver.shape();
        let is_megamorphic = self.megamorphic.get();
        let mut chain_full = is_megamorphic;
        if !is_megamorphic {
            let mut entries = self.chain.borrow_mut();
            let entries = entries.get_or_insert_with(Box::default);
            entries.retain(|entry| {
                entry.cell.is_valid()
                    && entry.shape.is_upgradable()
                    && !entry.shape.points_to(shape)
            });
            chain_full = entries.is_full();
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        let wants_native = self.has_native_inherited.get()
            && matches!(read, ChainRead::Data { .. })
            && holder.is_some();
        #[cfg(not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )))]
        let wants_native = false;
        if chain_full && !wants_native {
            return;
        }
        let cell = match read {
            ChainRead::Setter { depth: 0, .. } => ChainCell::empty(),
            _ => match shape.prototype() {
                Some(first) => {
                    let Some(cell) = ChainCell::of_chain(&first) else {
                        return;
                    };
                    cell
                }
                None => ChainCell::empty(),
            },
        };
        let covered = match read {
            ChainRead::Data { depth, .. } | ChainRead::Getter { depth, .. } => {
                depth as usize <= cell.len()
            }
            ChainRead::Setter { depth: 0, .. } => true,
            ChainRead::Setter { depth, .. } => depth as usize <= cell.len(),
            ChainRead::Missing => cell.is_complete(),
        };
        if !covered {
            return;
        }
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if wants_native
            && let ChainRead::Data { index, .. } = read
            && let Some(holder) = holder
        {
            self.update_native_inherited_chain(shape, holder, &cell, index);
        }
        if chain_full {
            return;
        }
        // Creating weak references can collect, so prepare them outside the cache borrow.
        let entry = ChainEntry {
            shape: shape.into(),
            version: shape.layout_version(),
            cell,
            holder: holder.map(WeakJsObject::new),
            read,
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            hits: Cell::new(1),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            inline_storage: Cell::new(CacheEntry::inline_bit_for(shape)),
        };
        let mut entries = self.chain.borrow_mut();
        let entries = entries.get_or_insert_with(Box::default);
        if !entries.is_full() {
            entries.push(entry);
            self.has_chain.set(true);
        }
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
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            hits: Cell::new(1),
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            inline_storage: Cell::new(CacheEntry::inline_bit_for(shape)),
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
        let slot_info = self.with_entry_or_megamorphic(object.shape(), |entry| {
            let attributes = entry.slot.attributes;
            (!attributes.contains(SlotAttributes::PROTOTYPE)
                && attributes.contains(SlotAttributes::WRITABLE))
            .then_some(entry.slot)
        });
        if let Some(slot_info) = slot_info {
            object
                .properties_mut()
                .write_slot(slot_info.index as usize, value);
            #[cfg(all(
                feature = "jit",
                target_pointer_width = "64",
                not(feature = "jsvalue-enum")
            ))]
            if self.has_native_own.get() {
                self.update_native_own(object.shape(), slot_info);
            }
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
        properties.set_shape(shape);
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
            let mut slot = self.transition.borrow_mut();
            if let Some(existing) = slot.as_deref_mut() {
                existing.record(transition);
            } else {
                *slot = Some(Box::new(WriteTransitions::from_first(transition)));
            }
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
        properties.storage.push_cloned(value);
        properties.set_shape(shape);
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
            let mut slot = self.transition.borrow_mut();
            if let Some(existing) = slot.as_deref_mut() {
                existing.record(transition);
            } else {
                *slot = Some(Box::new(WriteTransitions::from_first(transition)));
            }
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
        self.with_entry_or_megamorphic(shape, |entry| {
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
    #[cfg_attr(
        feature = "trace",
        allow(
            dead_code,
            reason = "the fused paths that call it are not built with tracing"
        )
    )]
    pub(crate) fn read_data_deep(&self, object: &ErasedObject) -> Option<JsValue> {
        self.read_data(object)
            .or_else(|| match self.read_chain(object, false)? {
                CachedRead::Value(value) => Some(value),
                CachedRead::Getter(_) => None,
            })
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

    /// Probe a non-index name without invoking user code. Operand runs can
    /// also use cached data slots farther up the prototype chain.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keep the monomorphic cache probe in the opcode handler"
    )]
    pub(crate) fn read_named_data<const DEEP: bool>(&self, object: &JsObject) -> Option<JsValue> {
        if !object.uses_ordinary_named_reads() {
            return None;
        }
        #[cfg(not(feature = "trace"))]
        {
            // SAFETY: The caller holds the object alive. The probe only checks
            // existing cache entries and clones the result. It cannot execute
            // user code or collect, and all borrows end before a miss returns.
            unsafe { self.read_data_unguarded::<DEEP>(object.try_borrow_unguarded()?) }
        }
        #[cfg(feature = "trace")]
        {
            let object = object.try_borrow().ok()?;
            if DEEP {
                self.read_data_deep(&object)
            } else {
                self.read_data(&object)
            }
        }
    }

    /// Load a cached own, inherited, or megamorphic data slot.
    ///
    /// # Safety
    ///
    /// - `object` must be kept alive by a strong reference in the caller.
    /// - No JavaScript, native function, getter, proxy trap, finalizer, or
    ///   garbage-collected allocation may run while this function executes, so
    ///   no `GcRefCell` read here can be mutably borrowed or freed.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "monomorphic fast path stays in the caller without spilling callee-saved registers"
    )]
    #[cfg(not(feature = "trace"))]
    unsafe fn read_data_unguarded<const DEEP: bool>(
        &self,
        object: &ErasedObject,
    ) -> Option<JsValue> {
        let shape = object.shape();
        // SAFETY: No user code, native code, or GC allocation runs while the
        // unguarded reference to `self.entries` is live, so nothing can borrow
        // `self.entries` mutably.
        let entries = unsafe { self.entries.try_borrow_unguarded() }.ok()?;
        if let Some(first) = entries.first()
            && first.shape.points_to(shape)
        {
            first.observe_inline(shape);
            if entries.len() > 1 {
                first.record_hit();
            }
            let index = first.slot.index as usize;
            let value = if let Some(prototype_shape) = &first.prototype_shape {
                // SAFETY: Forwarded from caller.
                unsafe { Self::read_inherited_slot_unguarded(shape, prototype_shape, index) }
            } else {
                Some(object.properties().storage[index].clone())
            };
            if value.is_some() {
                return value;
            }
            if DEEP && self.has_chain.get() {
                // SAFETY: Forwarded from caller.
                return unsafe { self.read_chain_data_unguarded(shape) };
            }
            return None;
        }
        // SAFETY: Forwarded from caller.
        unsafe { self.read_data_unguarded_slow::<DEEP>(object) }
    }

    /// Out-of-line probe for polymorphic, megamorphic, and depth 2+ chain
    /// entries so monomorphic hits keep a minimal prologue.
    ///
    /// # Safety
    ///
    /// Same as [`Self::read_data_unguarded`].
    #[cold]
    #[inline(never)]
    #[cfg(not(feature = "trace"))]
    unsafe fn read_data_unguarded_slow<const DEEP: bool>(
        &self,
        object: &ErasedObject,
    ) -> Option<JsValue> {
        let shape = object.shape();
        // SAFETY: Forwarded from caller.
        let entries = unsafe { self.entries.try_borrow_unguarded() }.ok()?;
        let value = if let Some((_, rest)) = entries.split_first() {
            Self::find_secondary_entry(rest, shape).and_then(|entry| {
                entry.observe_inline(shape);
                entry.record_hit();
                let index = entry.slot.index as usize;
                if let Some(prototype_shape) = &entry.prototype_shape {
                    // SAFETY: Forwarded from caller.
                    unsafe { Self::read_inherited_slot_unguarded(shape, prototype_shape, index) }
                } else {
                    Some(object.properties().storage[index].clone())
                }
            })
        } else if self.megamorphic.get() {
            // SAFETY: Forwarded from caller.
            unsafe { self.read_megamorphic_unguarded(object, shape) }
        } else {
            None
        };
        if value.is_some() {
            return value;
        }
        if DEEP && self.has_chain.get() {
            // SAFETY: Forwarded from caller.
            return unsafe { self.read_chain_data_unguarded(shape) };
        }
        None
    }

    /// Read a cached slot from the immediate prototype without recording a
    /// `GcRefCell` borrow.
    ///
    /// # Safety
    ///
    /// Same as [`Self::read_data_unguarded`]: `shape` is live (keeping its
    /// prototype strongly referenced), and nothing mutably borrows the
    /// prototype while the unguarded reference is live.
    #[inline(never)]
    #[cfg(not(feature = "trace"))]
    unsafe fn read_inherited_slot_unguarded(
        shape: &Shape,
        prototype_shape: &WeakShape,
        index: usize,
    ) -> Option<JsValue> {
        // `InlineCache::set` never caches an inherited `CacheEntry` for a
        // unique shape, so matching only `SharedShape` avoids touching the
        // unique shape's `GcRefCell<JsPrototype>`.
        shape.with_shared(|shared| {
            let prototype = shared.prototype_ref()?;
            // SAFETY: `shape` keeps `prototype` alive, and only shape comparison
            // and `JsValue::clone` run while the reference is live.
            let prototype = unsafe { prototype.try_borrow_unguarded() }?;
            if !prototype_shape.points_to(prototype.shape()) {
                return None;
            }
            Some(prototype.properties().storage[index].clone())
        })?
    }

    /// Probe the megamorphic table without recording `GcRefCell` borrows.
    ///
    /// # Safety
    ///
    /// Same as [`Self::read_data_unguarded`].
    #[inline(never)]
    #[cfg(not(feature = "trace"))]
    unsafe fn read_megamorphic_unguarded(
        &self,
        object: &ErasedObject,
        shape: &Shape,
    ) -> Option<JsValue> {
        // SAFETY: No user code, native code, or GC allocation runs while the
        // unguarded reference to `self.megamorphic_entries` is live.
        let table = unsafe { self.megamorphic_entries.try_borrow_unguarded() }.ok()?;
        let first = Self::megamorphic_set(shape);
        let entry = table.as_ref()?[first..first + MEGAMORPHIC_WAYS]
            .iter()
            .flatten()
            .find(|entry| entry.shape.points_to(shape))?;
        #[cfg(test)]
        MEGAMORPHIC_HITS.with(|hits| hits.set(hits.get() + 1));
        entry.observe_inline(shape);
        entry.record_hit();
        let index = entry.slot.index as usize;
        if let Some(prototype_shape) = &entry.prototype_shape {
            // SAFETY: Forwarded from caller.
            return unsafe { Self::read_inherited_slot_unguarded(shape, prototype_shape, index) };
        }
        Some(object.properties().storage[index].clone())
    }

    /// Probe chain entries for a cached data property without recording
    /// `GcRefCell` borrows.
    ///
    /// # Safety
    ///
    /// Same as [`Self::read_data_unguarded`].
    #[inline(never)]
    #[cfg(not(feature = "trace"))]
    unsafe fn read_chain_data_unguarded(&self, shape: &Shape) -> Option<JsValue> {
        let (holder, index) = {
            // SAFETY: No user code, native code, or GC allocation runs while
            // the unguarded reference to `self.chain` is live. `upgrade()` only
            // increments a refcount and cannot collect or mutably borrow `chain`.
            let entries = unsafe { self.chain.try_borrow_unguarded() }.ok()?;
            let version = shape.layout_version();
            let entry = entries
                .as_ref()?
                .iter()
                .find(|entry| entry.shape.points_to(shape) && entry.version == version)?;
            if !entry.cell.is_valid() {
                return None;
            }
            let ChainRead::Data { index, .. } = entry.read else {
                return None;
            };
            entry.observe_inline(shape);
            entry.record_hit();
            (entry.holder.as_ref()?.upgrade()?, index)
        };
        // SAFETY: `holder` is strongly referenced above, and only a slot read
        // and `JsValue::clone` run while the unguarded reference is live.
        let holder_obj = unsafe { holder.try_borrow_unguarded() }?;
        let value = holder_obj.properties().storage.get(index as usize)?.clone();
        #[cfg(test)]
        count_chain_read(0);
        Some(value)
    }

    /// Like [`Self::read_chain`], for a caller that cannot call a getter. It answers for a data
    /// property, and for a missing property when `object` uses ordinary reads for every key.
    /// The caller checks that `object` uses ordinary named reads.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keeps the check for a site without chain entries in the caller"
    )]
    #[cfg_attr(
        not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )),
        allow(dead_code, reason = "only the native JIT calls it")
    )]
    pub(crate) fn read_chain_value(&self, object: &JsObject) -> Option<JsValue> {
        if !self.has_chain.get() {
            return None;
        }
        self.read_chain_value_slow(object)
    }

    #[inline(never)]
    #[cfg_attr(
        not(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        )),
        allow(dead_code, reason = "only the native JIT calls it")
    )]
    fn read_chain_value_slow(&self, object: &JsObject) -> Option<JsValue> {
        let all_reads = object.uses_ordinary_property_reads();
        let borrowed = object.try_borrow().ok()?;
        match self.read_chain(&borrowed, all_reads)? {
            CachedRead::Value(value) => Some(value),
            CachedRead::Getter(_) => None,
        }
    }

    /// Read through a chain entry for the receiver's layout. A getter is returned only when
    /// `all_reads` is true, and so is a missing property, which reads as `undefined`. The caller
    /// sets it when the receiver uses ordinary reads for every key.
    #[inline]
    fn read_chain(&self, object: &ErasedObject, all_reads: bool) -> Option<CachedRead> {
        if !self.has_chain.get() {
            return None;
        }
        let entries = self.chain.borrow();
        let shape = object.shape();
        let version = shape.layout_version();
        let entry = entries
            .as_ref()?
            .iter()
            .find(|entry| entry.shape.points_to(shape) && entry.version == version)?;
        if !entry.cell.is_valid() {
            return None;
        }
        entry.observe_inline(shape);
        entry.record_hit();
        let (index, getter) = match entry.read {
            ChainRead::Data { index, .. } => (index, false),
            ChainRead::Getter { index, .. } if all_reads => (index, true),
            ChainRead::Missing if all_reads => {
                #[cfg(test)]
                count_chain_read(2);
                return Some(CachedRead::Value(JsValue::undefined()));
            }
            ChainRead::Getter { .. } | ChainRead::Setter { .. } | ChainRead::Missing => {
                return None;
            }
        };
        let holder = entry.holder.as_ref()?.upgrade()?;
        let holder = holder.try_borrow().ok()?;
        let value = holder.properties().storage.get(index as usize)?.clone();
        #[cfg(test)]
        count_chain_read(usize::from(getter));
        Some(if getter {
            CachedRead::Getter(value)
        } else {
            CachedRead::Value(value)
        })
    }

    /// Read the cached setter of an own or prototype-chain accessor property.
    #[inline]
    fn read_chain_setter(&self, object: &ErasedObject) -> Option<JsValue> {
        if !self.has_chain.get() {
            return None;
        }
        let entries = self.chain.borrow();
        let shape = object.shape();
        let version = shape.layout_version();
        let entry = entries
            .as_ref()?
            .iter()
            .find(|entry| entry.shape.points_to(shape) && entry.version == version)?;
        let ChainRead::Setter { depth, index } = entry.read else {
            return None;
        };
        if depth == 0 {
            return object.properties().storage.get(index as usize).cloned();
        }
        if !entry.cell.is_valid() {
            return None;
        }
        let holder = entry.holder.as_ref()?.upgrade()?;
        let holder = holder.try_borrow().ok()?;
        holder.properties().storage.get(index as usize).cloned()
    }

    /// Whether this cache has observed an own or inherited accessor getter.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn has_accessor_getter(&self) -> bool {
        if self
            .getters
            .borrow()
            .as_ref()
            .is_some_and(|entries| !entries.is_empty())
        {
            return true;
        }
        if !self.has_chain.get() {
            return false;
        }
        self.chain.borrow().as_ref().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| matches!(entry.read, ChainRead::Getter { .. }))
        })
    }

    /// Whether this cache has observed an own or inherited accessor setter.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) fn has_accessor_setter(&self) -> bool {
        if !self.has_chain.get() {
            return false;
        }
        self.chain.borrow().as_ref().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| matches!(entry.read, ChainRead::Setter { .. }))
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
            first.observe_inline(shape);
            if !rest.is_empty() {
                first.record_hit();
            }
            first
        } else {
            let entry = Self::find_secondary_entry(rest, shape)?;
            entry.observe_inline(shape);
            entry.record_hit();
            entry
        };
        f(entry)
    }

    /// Like [`Self::with_entry`], and a megamorphic site also looks in its larger table.
    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "keeps the slot access in the opcode handler"
    )]
    fn with_entry_or_megamorphic<R>(
        &self,
        shape: &Shape,
        f: impl FnOnce(&CacheEntry) -> Option<R>,
    ) -> Option<R> {
        let entries = self.entries.borrow();
        let Some((first, rest)) = entries.split_first() else {
            if !self.megamorphic.get() {
                return None;
            }
            drop(entries);
            return self.with_megamorphic_entry(shape, f);
        };
        let entry = if first.shape.points_to(shape) {
            first.observe_inline(shape);
            if !rest.is_empty() {
                first.record_hit();
            }
            first
        } else {
            let entry = Self::find_secondary_entry(rest, shape)?;
            entry.observe_inline(shape);
            entry.record_hit();
            entry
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
#[cfg(any(
    not(feature = "trace"),
    all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    )
))]
pub(crate) fn read_data_through_chain(object: &JsObject, cache: &InlineCache) -> Option<JsValue> {
    if !object.has_ordinary_internal_methods() {
        cache.observe_non_ordinary();
    }
    if !object.uses_ordinary_named_reads() {
        return None;
    }
    let object = object.try_borrow().ok()?;
    cache
        .read_data_deep(&object)
        .or_else(|| match read_uncached(&object, cache, false)? {
            CachedRead::Value(value) => Some(value),
            CachedRead::Getter(_) => None,
        })
}

/// What a read through the cache of a named property found.
pub(crate) enum CachedRead {
    /// The value of a data property, or `undefined` for a property that the chain does not have.
    Value(JsValue),
    /// The getter of an accessor property: a function, or `undefined`.
    Getter(JsValue),
}

/// Continue a named read after the first-level data cache missed. Return
/// accessors to the caller so the receiver borrow ends before JavaScript runs.
pub(crate) fn read_cached_through_chain(
    object: &JsObject,
    cache: &InlineCache,
) -> Option<CachedRead> {
    if !object.has_ordinary_internal_methods() {
        cache.observe_non_ordinary();
    }
    if !object.uses_ordinary_property_reads() {
        return None;
    }
    let object = object.try_borrow().ok()?;
    // The fast path of the caller has already tried the first-level entries.
    if let Some(read) = cache.read_chain(&object, true) {
        return Some(read);
    }
    if let Some(getter) = cache.read_getter(&object) {
        return Some(CachedRead::Getter(getter));
    }
    read_uncached(&object, cache, true)
}

/// Read a named data property for a primitive receiver, from the prototype that its type has
/// (`String.prototype` for a string) or from the objects after it. Returns `None` for accessors,
/// exotic objects after the first one, and missing properties, which need the generic lookup.
///
/// The first object may be a string wrapper, like `String.prototype`. A wrapper answers for
/// its indices and for `length`, so those names are not read here. Any other name works as it
/// does for an ordinary object.
pub(crate) fn read_data_of_primitive(prototype: &JsObject, cache: &InlineCache) -> Option<JsValue> {
    cache.observe_non_ordinary();
    let object = prototype.try_borrow().ok()?;
    if let Some(value) = cache.read_data(&object) {
        return Some(value);
    }
    if !prototype.uses_ordinary_property_reads() && cache.name == StaticJsStrings::LENGTH {
        return None;
    }
    if let Some(CachedRead::Value(value)) = cache.read_chain(&object, false) {
        return Some(value);
    }
    match read_uncached(&object, cache, false)? {
        CachedRead::Value(value) => Some(value),
        CachedRead::Getter(_) => None,
    }
}

/// Look the name of `cache` up on `object` and its prototype chain, and cache what the lookup
/// found. Returns `None` when the generic lookup must answer: for an exotic object on the way, and
/// for an accessor of the receiver or of its first prototype, which the generic path caches.
///
/// With `all_reads`, which the caller sets when the receiver uses ordinary reads for every key,
/// it also returns the getter of an accessor further up, and `undefined` when no object on the
/// chain has the property and every one of them uses ordinary reads for every key.
#[cold]
fn read_uncached(
    object: &ErasedObject,
    cache: &InlineCache,
    all_reads: bool,
) -> Option<CachedRead> {
    let key = PropertyKey::from(cache.name.clone());
    if matches!(key, PropertyKey::Index(_)) {
        return None;
    }

    let shape = object.shape();
    if let Some(mut slot) = shape.lookup(&key) {
        if slot.attributes.is_accessor_descriptor() {
            return None;
        }
        let value = object.properties().storage[slot.index as usize].clone();
        slot.attributes |= SlotAttributes::FOUND;
        cache.set(shape, slot);
        return Some(CachedRead::Value(value));
    }

    let mut all_reads = all_reads;
    let mut next = shape.prototype();
    let mut depth = 1;
    while let Some(holder) = next {
        if !holder.uses_ordinary_named_reads() {
            return None;
        }
        all_reads = all_reads && holder.uses_ordinary_property_reads();
        let borrowed = holder.try_borrow().ok()?;
        if let Some(mut slot) = borrowed.shape().lookup(&key) {
            let value = borrowed.properties().storage[slot.index as usize].clone();
            drop(borrowed);
            // The entries of the first level serve a first prototype under a shared receiver
            // layout, and the generic path caches an accessor there.
            let first_level = depth == 1 && shape.is_shared();
            if slot.attributes.is_accessor_descriptor() {
                if first_level || !all_reads || !slot.attributes.has_get() {
                    return None;
                }
                let read = ChainRead::Getter {
                    depth,
                    index: slot.index,
                };
                cache.set_chain(object, Some(&holder), read);
                return Some(CachedRead::Getter(value));
            }
            if first_level {
                slot.attributes |= SlotAttributes::FOUND | SlotAttributes::PROTOTYPE;
                cache.set(shape, slot);
            } else {
                let read = ChainRead::Data {
                    depth,
                    index: slot.index,
                };
                cache.set_chain(object, Some(&holder), read);
            }
            return Some(CachedRead::Value(value));
        }
        next = borrowed.shape().prototype();
        depth += 1;
    }
    if !all_reads {
        return None;
    }
    cache.set_chain(object, None, ChainRead::Missing);
    Some(CachedRead::Value(JsValue::undefined()))
}

/// Resolve a cached (or newly walked) own or inherited accessor setter for an ordinary
/// named write without building a `PropertyDescriptor` or re-walking the prototype chain.
pub(crate) fn write_cached_through_chain(
    object: &JsObject,
    cache: &InlineCache,
) -> Option<JsValue> {
    if !object.uses_ordinary_named_writes() {
        return None;
    }
    let borrowed = object.try_borrow().ok()?;
    if let Some(setter) = cache.read_chain_setter(&borrowed) {
        return Some(setter);
    }
    write_setter_uncached(&borrowed, cache)
}

#[cold]
fn write_setter_uncached(object: &ErasedObject, cache: &InlineCache) -> Option<JsValue> {
    let key = PropertyKey::from(cache.name.clone());
    if matches!(key, PropertyKey::Index(_)) {
        return None;
    }
    let shape = object.shape();
    if let Some(slot) = shape.lookup(&key) {
        if !slot.attributes.is_accessor_descriptor() || !slot.attributes.has_set() {
            return None;
        }
        let index = slot.index + 1;
        let setter = object.properties().storage.get(index as usize)?.clone();
        cache.set_chain(object, None, ChainRead::Setter { depth: 0, index });
        return Some(setter);
    }
    let mut next = shape.prototype();
    let mut depth = 1u32;
    while let Some(holder) = next {
        if !holder.uses_ordinary_set_lookup() {
            return None;
        }
        let borrowed = holder.try_borrow().ok()?;
        if let Some(slot) = borrowed.shape().lookup(&key) {
            if !slot.attributes.is_accessor_descriptor() || !slot.attributes.has_set() {
                return None;
            }
            let index = slot.index + 1;
            let setter = borrowed.properties().storage.get(index as usize)?.clone();
            drop(borrowed);
            cache.set_chain(object, Some(&holder), ChainRead::Setter { depth, index });
            return Some(setter);
        }
        next = borrowed.shape().prototype();
        depth += 1;
    }
    None
}

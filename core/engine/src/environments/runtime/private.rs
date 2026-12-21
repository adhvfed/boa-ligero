use std::{
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};

use boa_gc::{Finalize, GcRefCell, Trace};

use crate::{JsObject, JsString};

/// The next unused number for private names and brands.
///
/// Numbers are never reused, so a name of one class evaluation cannot match an element that an
/// object got from another, even after the first class was collected.
static NEXT_PRIVATE_KEY: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    /// Monotonic per-thread epoch bumped whenever a [`PrivateEnvironment`] installs a private
    /// method or accessor (`define_method` / `define_accessor`).
    ///
    /// Invalidates cached `kind_tag`/`key_or_brand` entries in [`PrivateNameCache`] without
    /// requiring a `GcRefCell` borrow of `PrivateEnvironment::names` on every field access.
    static PRIVATE_ENV_EPOCH: Cell<u32> = const { Cell::new(1) };
}

#[inline]
pub(crate) fn current_private_env_epoch() -> u32 {
    PRIVATE_ENV_EPOCH.with(Cell::get)
}

#[cold]
#[inline(never)]
fn bump_private_env_epoch() {
    PRIVATE_ENV_EPOCH.with(|epoch| {
        let next = epoch.get().wrapping_add(1);
        epoch.set(if next == 0 { 1 } else { next });
    });
}

/// Cached kind tag stored in [`PrivateNameCache`].
pub(crate) const PRIVATE_KIND_UNCACHED: u8 = 0;
pub(crate) const PRIVATE_KIND_FIELD: u8 = 1;
pub(crate) const PRIVATE_KIND_METHOD: u8 = 2;
pub(crate) const PRIVATE_KIND_ACCESSOR: u8 = 3;

/// What a private name of a class refers to.
#[derive(Clone, Debug, Trace, Finalize)]
pub(crate) enum PrivateNameKind {
    /// A field. Each object that has it stores its own value under the name's key.
    Field,

    /// A method. Every object with the class's brand has it.
    Method(JsObject),

    /// A getter, a setter or both. Every object with the class's brand has them.
    Accessor {
        /// The getter function.
        getter: Option<JsObject>,

        /// The setter function.
        setter: Option<JsObject>,
    },
}

/// A private name, resolved in the private environment that declares it.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedPrivateName {
    /// The key of a field, in the object's private elements.
    pub(crate) key: usize,

    /// The brand that an object needs for a method or an accessor.
    pub(crate) brand: usize,

    /// What the name refers to.
    pub(crate) kind: PrivateNameKind,
}

/// The kind of one private name, and whether it is a static method or accessor.
#[derive(Debug, Trace, Finalize)]
struct PrivateNameEntry {
    kind: PrivateNameKind,
    #[unsafe_ignore_trace]
    is_static: bool,
}

/// Private runtime environment: the private names of one evaluation of a class.
///
/// Each evaluation takes a block of unused numbers. The first is the brand of the class's
/// instances, the second the brand of the class itself, and the others are the keys of the
/// names, in the order of [`Self::descriptions`].
#[derive(Debug, Trace, Finalize)]
pub(crate) struct PrivateEnvironment {
    /// The first number of this environment's block.
    #[unsafe_ignore_trace]
    id: usize,

    /// The `[[Description]]` internal slot of the private names.
    #[unsafe_ignore_trace]
    descriptions: Vec<JsString>,

    /// What each name refers to. Methods and accessors are set while the class is defined.
    names: GcRefCell<Box<[PrivateNameEntry]>>,
}

impl PrivateEnvironment {
    /// Creates a new `PrivateEnvironment` with a new block of numbers.
    pub(crate) fn new(descriptions: Vec<JsString>) -> Self {
        let id = NEXT_PRIVATE_KEY.fetch_add(descriptions.len() + 2, Ordering::Relaxed);
        let names = descriptions
            .iter()
            .map(|_| PrivateNameEntry {
                kind: PrivateNameKind::Field,
                is_static: false,
            })
            .collect();
        Self {
            id,
            descriptions,
            names: GcRefCell::new(names),
        }
    }

    /// Gets the id of this private environment. No other environment has it.
    pub(crate) const fn id(&self) -> usize {
        self.id
    }

    /// The brand of the objects that the class's constructor initialised.
    pub(crate) const fn instance_brand(&self) -> usize {
        self.id
    }

    /// The brand of the class itself, when it has static methods or accessors.
    pub(crate) const fn static_brand(&self) -> usize {
        self.id + 1
    }

    /// Gets the descriptions of this private environment.
    pub(crate) fn descriptions(&self) -> &[JsString] {
        &self.descriptions
    }

    /// The position of a name in this environment.
    pub(crate) fn slot_of(&self, description: &JsString) -> Option<usize> {
        self.descriptions.iter().position(|d| d == description)
    }

    /// The name at a position.
    pub(crate) fn resolve(&self, slot: usize) -> ResolvedPrivateName {
        let names = self.names.borrow();
        let entry = &names[slot];
        ResolvedPrivateName {
            key: self.id + 2 + slot,
            brand: if entry.is_static {
                self.static_brand()
            } else {
                self.instance_brand()
            },
            kind: entry.kind.clone(),
        }
    }

    /// Returns the cached kind tag and key/brand for `slot` without cloning any `JsObject`.
    #[inline]
    pub(crate) fn resolve_kind_and_key(&self, slot: usize) -> (u8, usize) {
        let names = self.names.borrow();
        let entry = &names[slot];
        let brand = self.brand(entry.is_static);
        match entry.kind {
            PrivateNameKind::Field => (PRIVATE_KIND_FIELD, self.id + 2 + slot),
            PrivateNameKind::Method(_) => (PRIVATE_KIND_METHOD, brand),
            PrivateNameKind::Accessor { .. } => (PRIVATE_KIND_ACCESSOR, brand),
        }
    }

    /// Returns the method object at `slot` if this entry is a private method.
    #[inline]
    pub(crate) fn resolve_method(&self, slot: usize) -> Option<JsObject> {
        let names = self.names.borrow();
        match &names[slot].kind {
            PrivateNameKind::Method(method) => Some(method.clone()),
            _ => None,
        }
    }

    /// Returns the raw NaN-boxed `JsValue` bits of the method object at `slot` without bumping
    /// its reference count.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn resolve_method_jit_bits(&self, slot: usize) -> Option<u64> {
        let names = self.names.borrow();
        match &names[slot].kind {
            PrivateNameKind::Method(method) => Some(
                crate::JsValue::JIT_FIRST_POINTER_TAG
                    | (boa_gc::Gc::as_raw(method.inner())
                        .as_ptr()
                        .expose_provenance() as u64),
            ),
            _ => None,
        }
    }

    /// Make the name at a position a method. Returns the brand of the objects that have it.
    pub(crate) fn define_method(&self, slot: usize, method: JsObject, is_static: bool) -> usize {
        self.names.borrow_mut()[slot] = PrivateNameEntry {
            kind: PrivateNameKind::Method(method),
            is_static,
        };
        bump_private_env_epoch();
        self.brand(is_static)
    }

    /// Add a getter or a setter to the name at a position. Returns whether the name was not an
    /// accessor before, and the brand of the objects that have it.
    pub(crate) fn define_accessor(
        &self,
        slot: usize,
        getter: Option<JsObject>,
        setter: Option<JsObject>,
        is_static: bool,
    ) -> (bool, usize) {
        let mut names = self.names.borrow_mut();
        let entry = &mut names[slot];
        let is_new = if let PrivateNameKind::Accessor {
            getter: old_getter,
            setter: old_setter,
        } = &mut entry.kind
        {
            if getter.is_some() {
                *old_getter = getter;
            }
            if setter.is_some() {
                *old_setter = setter;
            }
            false
        } else {
            entry.kind = PrivateNameKind::Accessor { getter, setter };
            true
        };
        entry.is_static = is_static;
        drop(names);
        bump_private_env_epoch();
        (is_new, self.brand(is_static))
    }

    const fn brand(&self, is_static: bool) -> usize {
        if is_static {
            self.static_brand()
        } else {
            self.instance_brand()
        }
    }
}

/// The cache of one private name in a code block.
///
/// Every use of the name in the code block has the same description. Which environment declares
/// it depends only on the innermost private environment of the frame, because an environment
/// always has the same outer environments. The cache keeps the position, resolved kind/key,
/// and per-object `Vec<PrivateSlot>` index hint for the last innermost environment.
#[derive(Clone, Debug)]
pub(crate) struct PrivateNameCache {
    /// The constant that holds the description of the name.
    pub(crate) name: u32,

    /// The id of the innermost private environment when the name was last resolved, or 0.
    environment: Cell<usize>,

    /// How many private environments are between that one and the declaring one.
    depth: Cell<u32>,

    /// The position of the name in the declaring environment.
    slot: Cell<u32>,

    /// `PRIVATE_ENV_EPOCH` snapshot when `kind_tag` and `key_or_brand` were cached, or 0.
    epoch: Cell<u32>,

    /// Cached kind (`PRIVATE_KIND_FIELD`, `PRIVATE_KIND_METHOD`, `PRIVATE_KIND_ACCESSOR`, or 0).
    kind_tag: Cell<u8>,

    /// Cached field key (when `FIELD`) or class brand (when `METHOD` / `ACCESSOR`).
    key_or_brand: Cell<usize>,

    /// Cached index hint inside the receiver object's `Vec<PrivateSlot>`.
    slot_hint: Cell<u32>,
}

impl PrivateNameCache {
    /// An empty cache for the name in the given constant.
    pub(crate) const fn new(name: u32) -> Self {
        Self {
            name,
            environment: Cell::new(0),
            depth: Cell::new(0),
            slot: Cell::new(0),
            epoch: Cell::new(0),
            kind_tag: Cell::new(PRIVATE_KIND_UNCACHED),
            key_or_brand: Cell::new(0),
            slot_hint: Cell::new(0),
        }
    }

    #[inline]
    pub(crate) fn slot_hint(&self) -> &Cell<u32> {
        &self.slot_hint
    }

    #[inline]
    pub(crate) fn get_fast(&self, environment: usize) -> Option<(u8, usize, u32, u32)> {
        if self.environment.get() == environment && self.epoch.get() == current_private_env_epoch()
        {
            let kind = self.kind_tag.get();
            if kind != PRIVATE_KIND_UNCACHED {
                return Some((
                    kind,
                    self.key_or_brand.get(),
                    self.depth.get(),
                    self.slot.get(),
                ));
            }
        }
        None
    }

    pub(super) fn get(&self, environment: usize) -> Option<(u32, u32)> {
        (self.environment.get() == environment).then(|| (self.depth.get(), self.slot.get()))
    }

    pub(super) fn set_resolved(
        &self,
        environment: usize,
        depth: u32,
        slot: u32,
        kind_tag: u8,
        key_or_brand: usize,
    ) {
        self.environment.set(environment);
        self.depth.set(depth);
        self.slot.set(slot);
        self.kind_tag.set(kind_tag);
        self.key_or_brand.set(key_or_brand);
        self.epoch.set(current_private_env_epoch());
    }
}

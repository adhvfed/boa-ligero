use std::fmt::Debug;

use boa_gc::{Finalize, Gc, GcRefCell, Trace, WeakGc, empty_trace};
use rustc_hash::FxHashMap;

use crate::object::{IntegrityLevel, JsPrototype};

use super::{Inner as SharedShapeInner, TransitionKey};

/// The address of the prototype object of a transition, or `0` for a null prototype.
///
/// The transition map must not own the prototype. A map key is traced, so an owned prototype
/// stays alive as long as the root shape does, and with it everything the prototype reaches,
/// such as its [`Realm`](crate::realm::Realm). Instead, the target shape owns its prototype and
/// a lookup compares it with the requested one, see
/// [`SharedShape::change_prototype_transition`](super::SharedShape::change_prototype_transition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Finalize)]
pub(super) struct PrototypeAddress(usize);

// SAFETY: The address is a plain integer and owns nothing.
unsafe impl Trace for PrototypeAddress {
    empty_trace!();
}

impl PrototypeAddress {
    pub(super) fn of(prototype: &JsPrototype) -> Self {
        Self(prototype.as_ref().map_or(0, |object| {
            // An object is identified by the address of its `GcRefCell`, as in `JsObject::eq`.
            std::ptr::from_ref(AsRef::<GcRefCell<_>>::as_ref(object)).addr()
        }))
    }
}

/// Maps transition key type to a [`SharedShapeInner`] transition.
#[derive(Debug, Trace, Finalize)]
struct TransitionMap<T: Debug + Trace + Finalize> {
    map: FxHashMap<T, WeakGc<SharedShapeInner>>,

    /// Insertion attempts since the last prune, including rejected additions.
    insertion_count_since_prune: u8,
}

impl<T: Debug + Trace + Finalize> Default for TransitionMap<T> {
    fn default() -> Self {
        Self {
            map: FxHashMap::default(),
            insertion_count_since_prune: 0,
        }
    }
}

impl<T: Debug + Trace + Finalize> TransitionMap<T> {
    fn prune_if_due(&mut self) {
        if self.insertion_count_since_prune == u8::MAX {
            self.map.retain(|_, v| v.is_upgradable());
        }

        // NOTE(HalidOdat): This is done so it overflows to 0, on every 256 insertion
        // operations. Fulfills the prune condition every 256 insertions.
        self.insertion_count_since_prune = self.insertion_count_since_prune.wrapping_add(1);
    }
}

/// The shapes that `Object.seal` and `Object.freeze` lead to.
#[derive(Default, Debug, Trace, Finalize)]
struct IntegrityTransitions {
    sealed: Option<WeakGc<SharedShapeInner>>,
    frozen: Option<WeakGc<SharedShapeInner>>,
}

impl IntegrityTransitions {
    fn get(&self, level: IntegrityLevel) -> Option<&WeakGc<SharedShapeInner>> {
        match level {
            IntegrityLevel::Sealed => self.sealed.as_ref(),
            IntegrityLevel::Frozen => self.frozen.as_ref(),
        }
    }

    fn get_mut(&mut self, level: IntegrityLevel) -> &mut Option<WeakGc<SharedShapeInner>> {
        match level {
            IntegrityLevel::Sealed => &mut self.sealed,
            IntegrityLevel::Frozen => &mut self.frozen,
        }
    }
}

/// The internal representation of [`ForwardTransition`].
#[derive(Default, Debug, Trace, Finalize)]
struct Inner {
    properties: Option<Box<TransitionMap<TransitionKey>>>,
    prototypes: Option<Box<TransitionMap<PrototypeAddress>>>,
    integrity: Option<Box<IntegrityTransitions>>,
}

/// Holds a forward reference to a previously created transition.
///
/// The reference is weak, therefore it can be garbage collected, if it's not in use.
#[derive(Default, Debug, Trace, Finalize)]
pub(super) struct ForwardTransition {
    inner: GcRefCell<Inner>,
}

impl ForwardTransition {
    /// Insert a property transition.
    pub(super) fn insert_property(&self, key: TransitionKey, value: &Gc<SharedShapeInner>) {
        let weak = SharedShapeInner::weak_self(value);
        let mut this = self.inner.borrow_mut();
        let properties = this.properties.get_or_insert_with(Box::default);

        properties.prune_if_due();

        properties.map.insert(key, weak);
    }

    /// Insert a prototype transition.
    pub(super) fn insert_prototype(&self, key: &JsPrototype, value: &Gc<SharedShapeInner>) {
        let weak = SharedShapeInner::weak_self(value);
        let mut this = self.inner.borrow_mut();
        let prototypes = this.prototypes.get_or_insert_with(Box::default);

        prototypes.prune_if_due();

        prototypes.map.insert(PrototypeAddress::of(key), weak);
    }

    /// Insert the transition of `Object.seal` or `Object.freeze`.
    pub(super) fn insert_integrity(&self, level: IntegrityLevel, value: &Gc<SharedShapeInner>) {
        let weak = SharedShapeInner::weak_self(value);
        let mut this = self.inner.borrow_mut();
        let integrity = this.integrity.get_or_insert_with(Box::default);
        *integrity.get_mut(level) = Some(weak);
    }

    /// Get the transition of `Object.seal` or `Object.freeze`, return [`None`] otherwise.
    pub(super) fn get_integrity(&self, level: IntegrityLevel) -> Option<Gc<SharedShapeInner>> {
        let this = self.inner.borrow();
        this.integrity.as_ref()?.get(level)?.upgrade()
    }

    /// Get a property transition, return [`None`] otherwise.
    pub(super) fn get_property(&self, key: &TransitionKey) -> Option<WeakGc<SharedShapeInner>> {
        let this = self.inner.borrow();
        let transitions = this.properties.as_ref()?;
        transitions.map.get(key).cloned()
    }

    /// Collects all currently live forward property transition targets.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(super) fn live_property_targets(&self, out: &mut Vec<Gc<SharedShapeInner>>) {
        let Ok(this) = self.inner.try_borrow() else {
            return;
        };
        let Some(transitions) = this.properties.as_ref() else {
            return;
        };
        for weak in transitions.map.values() {
            if let Some(target) = weak.upgrade() {
                out.push(target);
            }
        }
    }

    /// Collects all currently live forward transition targets (properties,
    /// prototypes, and integrity transitions) for slot-representation propagation.
    pub(super) fn live_all_targets(&self, out: &mut Vec<Gc<SharedShapeInner>>) {
        let Ok(this) = self.inner.try_borrow() else {
            return;
        };
        if let Some(transitions) = this.properties.as_ref() {
            for weak in transitions.map.values() {
                if let Some(target) = weak.upgrade() {
                    out.push(target);
                }
            }
        }
        if let Some(transitions) = this.prototypes.as_ref() {
            for weak in transitions.map.values() {
                if let Some(target) = weak.upgrade() {
                    out.push(target);
                }
            }
        }
        if let Some(integrity) = this.integrity.as_ref() {
            if let Some(target) = integrity.sealed.as_ref().and_then(WeakGc::upgrade) {
                out.push(target);
            }
            if let Some(target) = integrity.frozen.as_ref().and_then(WeakGc::upgrade) {
                out.push(target);
            }
        }
    }

    /// A dynamic insertion may see a different key on every object.
    /// Depth-0 shapes (such as the empty `{}` object shape for a prototype)
    /// fan out across all distinct first-property names in a realm and web
    /// application, so they get a larger transition table than deeper shapes.
    /// Once full, prune dead weak entries immediately if any insertions have
    /// occurred since the last prune so collected shapes never force live
    /// objects into `UniqueShape`.
    pub(super) const ROOT_PROPERTY_LIMIT: usize = 4096;
    pub(super) const DEEP_PROPERTY_LIMIT: usize = u8::MAX as usize + 1;

    #[inline]
    pub(super) const fn property_limit(property_count: u32) -> usize {
        if property_count == 0 {
            Self::ROOT_PROPERTY_LIMIT
        } else {
            Self::DEEP_PROPERTY_LIMIT
        }
    }

    pub(super) fn has_property_capacity(&self, property_count: u32) -> bool {
        let limit = Self::property_limit(property_count);
        let mut this = self.inner.borrow_mut();
        let Some(transitions) = this.properties.as_deref_mut() else {
            return true;
        };
        if transitions.map.len() < limit {
            return true;
        }
        if transitions.insertion_count_since_prune > 0 {
            transitions.insertion_count_since_prune = 0;
            transitions.map.retain(|_, v| v.is_upgradable());
            if transitions.map.len() < limit {
                return true;
            }
        }
        transitions.prune_if_due();
        transitions.map.len() < limit
    }

    /// Get the prototype transition recorded for the address of `key`, return [`None`] otherwise.
    ///
    /// The caller must check that the shape it upgrades has `key` as its prototype.
    pub(super) fn get_prototype(&self, key: &JsPrototype) -> Option<WeakGc<SharedShapeInner>> {
        let this = self.inner.borrow();
        let transitions = this.prototypes.as_ref()?;
        transitions.map.get(&PrototypeAddress::of(key)).cloned()
    }

    /// Prunes the [`WeakGc`]s that have been garbage collected.
    pub(super) fn prune_property_transitions(&self) {
        let mut this = self.inner.borrow_mut();
        let Some(transitions) = this.properties.as_deref_mut() else {
            return;
        };

        transitions.insertion_count_since_prune = 0;
        transitions.map.retain(|_, v| v.is_upgradable());
    }

    /// Prunes the [`WeakGc`]s that have been garbage collected.
    pub(super) fn prune_prototype_transitions(&self) {
        let mut this = self.inner.borrow_mut();
        let Some(transitions) = this.prototypes.as_deref_mut() else {
            return;
        };

        transitions.insertion_count_since_prune = 0;
        transitions.map.retain(|_, v| v.is_upgradable());
    }

    #[cfg(test)]
    pub(crate) fn property_transitions_count(&self) -> (usize, u8) {
        let this = self.inner.borrow();
        this.properties.as_ref().map_or((0, 0), |transitions| {
            (
                transitions.map.len(),
                transitions.insertion_count_since_prune,
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn prototype_transitions_count(&self) -> (usize, u8) {
        let this = self.inner.borrow();
        this.prototypes.as_ref().map_or((0, 0), |transitions| {
            (
                transitions.map.len(),
                transitions.insertion_count_since_prune,
            )
        })
    }
}

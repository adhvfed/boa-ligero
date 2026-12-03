use crate::{GcRefCell, Trace, WeakGc, pointers::RawWeakMap};

/// A box that is used to track [`WeakMap`][`crate::WeakMap`]s.
pub(crate) struct WeakMapBox<K: Trace + ?Sized + 'static, V: Trace + Sized + 'static> {
    pub(crate) map: WeakGc<GcRefCell<RawWeakMap<K, V>>>,
}

/// A trait that is used to erase the type of a [`WeakMapBox`].
pub(crate) trait ErasedWeakMapBox {
    /// Clears every dead entry from the [`WeakMapBox`]. Returns `false` if the map is borrowed.
    fn clear_dead_entries(&self) -> bool;

    /// Removes the entry whose ephemeron is at `ephemeron` and whose key was at `key`, if the
    /// map holds it. Returns `false` if the map is borrowed.
    fn remove_cleared(&self, ephemeron: usize, key: usize) -> bool;

    /// Returns `true` if the [`WeakMapBox`] is live.
    fn is_live(&self) -> bool;
}

impl<K: Trace + ?Sized, V: Trace> ErasedWeakMapBox for WeakMapBox<K, V> {
    fn clear_dead_entries(&self) -> bool {
        let Some(map) = self.map.upgrade() else {
            return true;
        };
        let Ok(mut map) = map.try_borrow_mut() else {
            return false;
        };
        map.clear_expired();
        true
    }

    fn remove_cleared(&self, ephemeron: usize, key: usize) -> bool {
        let Some(map) = self.map.upgrade() else {
            return true;
        };
        let Ok(mut map) = map.try_borrow_mut() else {
            return false;
        };
        map.remove_cleared(ephemeron, key);
        true
    }

    fn is_live(&self) -> bool {
        self.map.upgrade().is_some()
    }
}

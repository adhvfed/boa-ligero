//! Cells that tell an inline cache whether a prototype chain is still the one that it read.
//!
//! An inline cache entry for a property that a prototype far up the chain owns, or that no object
//! on the chain has, depends on every object from the receiver's first prototype up to the end of
//! the chain. Checking each of them on every read costs one shape check per level. A
//! [`ChainCell`] answers for all of them with one flag:
//!
//! - Every object that a cell covers has a [`UniqueShape`](super::UniqueShape). The cell
//!   converts a shared one when it first covers the object. A unique layout changes only through
//!   its own methods (an addition in place, a removal, a change of attributes or of the prototype),
//!   and each of them calls [`Watchers`]' drop, which clears the flag of every cell that covers the
//!   object.
//! - The layout of the object that starts the chain keeps the cell, so all caches that read
//!   through the same first prototype share it.
//! - The cell holds no object. A cache entry holds a weak reference to the object that owns the
//!   property, and a read upgrades it, so a cache never keeps an object alive and never reads a
//!   collected one.

use std::{
    cell::Cell,
    fmt,
    rc::{Rc, Weak},
};

use crate::JsObject;

/// The longest chain that a cell covers. A chain beyond this length is not cached.
const MAX_OBJECTS: usize = 32;

/// Whether a prototype chain still has the layouts that it had when the cell was made.
pub(crate) struct ChainCell {
    valid: Cell<bool>,

    /// How many objects the cell covers, from the first prototype upwards.
    len: usize,

    /// The chain ends after the covered objects, and every object on it uses ordinary reads for every key.
    /// Only then can a cache say that the chain has no property of a name.
    complete: bool,
}

impl fmt::Debug for ChainCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChainCell")
            .field("valid", &self.valid.get())
            .field("len", &self.len)
            .field("complete", &self.complete)
            .finish()
    }
}

impl ChainCell {
    /// A cell for a receiver without a prototype. It covers nothing, so nothing clears it.
    pub(crate) fn empty() -> Rc<Self> {
        Rc::new(Self {
            valid: Cell::new(true),
            len: 0,
            complete: true,
        })
    }

    /// Whether no covered object has changed its layout since the cell was made.
    #[inline]
    pub(crate) fn is_valid(&self) -> bool {
        self.valid.get()
    }

    /// Raw pointer to the validity flag for JIT prototype-chain guards.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn valid_ptr(&self) -> *const bool {
        self.valid.as_ptr()
    }

    /// Whether the chain ends after the covered objects, and they all use ordinary reads.
    #[inline]
    pub(crate) fn is_complete(&self) -> bool {
        self.complete
    }

    /// How many objects the cell covers.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    fn invalidate(&self) {
        self.valid.set(false);
    }

    /// The cell of the chain that starts at `first`. It is the one that the layout of `first`
    /// keeps, if that one is still valid. Otherwise this makes a new cell. It converts each object
    /// on the chain to a unique layout, as far as the objects use ordinary named reads for good.
    ///
    /// Returns `None` if `first` does not use ordinary named reads, or an object is borrowed.
    pub(crate) fn of_chain(first: &JsObject) -> Option<Rc<Self>> {
        if let Some(cell) = first
            .try_borrow()
            .ok()?
            .shape()
            .with_unique(super::UniqueShape::chain_cell)
            .flatten()
        {
            return Some(cell);
        }

        let mut objects = Vec::new();
        let mut all_reads = true;
        let mut complete = false;
        let mut next = Some(first.clone());
        while let Some(object) = next {
            if objects.len() == MAX_OBJECTS || !object.uses_permanently_ordinary_named_reads() {
                break;
            }
            all_reads &= object.uses_ordinary_property_reads();
            make_unique(&object)?;
            next = object.try_borrow().ok()?.shape().prototype();
            objects.push(object);
            complete = next.is_none() && all_reads;
        }
        if objects.is_empty() {
            return None;
        }

        let cell = Rc::new(Self {
            valid: Cell::new(true),
            len: objects.len(),
            complete,
        });
        for object in &objects {
            let object = object.try_borrow().ok()?;
            object.shape().with_unique(|shape| shape.watch(&cell))?;
        }
        objects[0]
            .try_borrow()
            .ok()?
            .shape()
            .with_unique(|shape| shape.set_chain_cell(cell.clone()))?;
        Some(cell)
    }
}

/// Give `object` a unique layout with the same properties, if it has a shared one.
fn make_unique(object: &JsObject) -> Option<()> {
    let shared = {
        let object = object.try_borrow().ok()?;
        match object.shape().as_shared() {
            Some(shared) => shared.clone(),
            None => return Some(()),
        }
    };
    // Making the layout allocates, so it happens before the object is borrowed mutably.
    let unique = super::Shape::from(shared.to_unique());
    let mut object = object.try_borrow_mut().ok()?;
    let properties = object.properties_mut();
    if properties.shape.to_addr_usize() != shared.to_addr_usize() {
        return None;
    }
    properties.shape = super::ObjectShape::from_shape(unique);
    Some(())
}

/// The cells that cover the object with one unique layout. Dropping them clears every cell, which
/// the layout does on each change and when it is collected.
#[derive(Default)]
pub(super) struct Watchers {
    cells: Vec<Weak<ChainCell>>,

    /// The cell of the chain that starts at the object with this layout.
    own: Option<Rc<ChainCell>>,
}

impl fmt::Debug for Watchers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Watchers")
            .field("cells", &self.cells.len())
            .finish_non_exhaustive()
    }
}

impl Watchers {
    pub(super) fn watch(&mut self, cell: &Rc<ChainCell>) {
        // Cells of caches that are gone stay in the list until it grows again.
        if self.cells.len() >= 8 && self.cells.len().is_power_of_two() {
            self.cells.retain(|cell| cell.strong_count() > 0);
        }
        self.cells.push(Rc::downgrade(cell));
    }

    pub(super) fn own(&self) -> Option<Rc<ChainCell>> {
        self.own.as_ref().filter(|cell| cell.is_valid()).cloned()
    }

    pub(super) fn set_own(&mut self, cell: Rc<ChainCell>) {
        self.own = Some(cell);
    }
}

impl Drop for Watchers {
    fn drop(&mut self) {
        for cell in &self.cells {
            if let Some(cell) = cell.upgrade() {
                cell.invalidate();
            }
        }
        if let Some(cell) = &self.own {
            cell.invalidate();
        }
    }
}

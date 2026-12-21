use boa_macros::{Finalize, Trace};

use crate::object::internal_methods::{
    InternalObjectMethods, ORDINARY_INTERNAL_METHODS, READS_NAMED,
};

use super::SharedShape;

/// This is a wrapper around [`SharedShape`] that ensures it's root shape.
///
/// Represent the root shape that [`SharedShape`] transitions start from.
/// Objects using [`ORDINARY_INTERNAL_METHODS`] start from [`Self::shape`],
/// objects with non-ordinary vtables that permanently use ordinary named
/// property reads (`Array`, `Function`, etc.) start from
/// [`Self::ordinary_named_reads_shape`], and other exotic objects start from
/// [`Self::exotic_shape`].
#[derive(Debug, Clone, Trace, Finalize)]
pub struct RootShape {
    shape: SharedShape,
    ordinary_named_reads_shape: SharedShape,
    exotic_shape: SharedShape,
}

impl Default for RootShape {
    #[inline]
    fn default() -> Self {
        Self {
            shape: SharedShape::root(),
            ordinary_named_reads_shape: SharedShape::ordinary_named_reads_root(),
            exotic_shape: SharedShape::exotic_root(),
        }
    }
}

impl RootShape {
    /// Gets the inner ordinary-vtable [`SharedShape`].
    #[must_use]
    pub const fn shape(&self) -> &SharedShape {
        &self.shape
    }

    /// Gets the permanent ordinary-named-reads [`SharedShape`] root (`Array`, `Function`, etc.).
    #[must_use]
    pub(crate) const fn ordinary_named_reads_shape(&self) -> &SharedShape {
        &self.ordinary_named_reads_shape
    }

    /// Gets the non-ordinary-vtable [`SharedShape`] root for exotic objects with
    /// custom or switchable named property reads.
    #[must_use]
    pub(crate) const fn exotic_shape(&self) -> &SharedShape {
        &self.exotic_shape
    }

    /// Selects the root [`SharedShape`] matching `vtable`.
    #[inline]
    #[must_use]
    pub(crate) fn shape_for_vtable(&self, vtable: &'static InternalObjectMethods) -> &SharedShape {
        if std::ptr::eq(vtable, &raw const ORDINARY_INTERNAL_METHODS) {
            &self.shape
        } else if (vtable.property_reads & READS_NAMED) != 0 && !vtable.legacy.override_builtins {
            &self.ordinary_named_reads_shape
        } else {
            &self.exotic_shape
        }
    }
}

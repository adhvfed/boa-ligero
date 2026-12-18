use boa_macros::{Finalize, Trace};

use crate::object::internal_methods::{InternalObjectMethods, ORDINARY_INTERNAL_METHODS};

use super::SharedShape;

/// This is a wrapper around [`SharedShape`] that ensures it's root shape.
///
/// Represent the root shape that [`SharedShape`] transitions start from.
/// Objects using [`ORDINARY_INTERNAL_METHODS`] start from [`Self::shape`],
/// while objects with exotic or callable internal methods start from
/// [`Self::exotic_shape`], so any shape carrying
/// [`ShapeFlags::ORDINARY_VTABLE`](super::shared_shape::ShapeFlags::ORDINARY_VTABLE)
/// proves ordinary internal methods without a separate vtable check.
#[derive(Debug, Clone, Trace, Finalize)]
pub struct RootShape {
    shape: SharedShape,
    exotic_shape: SharedShape,
}

impl Default for RootShape {
    #[inline]
    fn default() -> Self {
        Self {
            shape: SharedShape::root(),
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

    /// Gets the non-ordinary-vtable [`SharedShape`] root for exotic and callable objects.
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
        } else {
            &self.exotic_shape
        }
    }
}

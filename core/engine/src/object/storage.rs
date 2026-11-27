use std::{
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    ptr::NonNull,
    slice,
};

use boa_gc::{Finalize, Trace, custom_trace};

use crate::JsValue;

/// Storage for named property values. Generated code can address slots using
/// the data pointer and length without depending on Rust's `Vec` layout.
#[derive(Debug)]
#[repr(C)]
pub(crate) struct ObjectStorage {
    data: NonNull<JsValue>,
    length: usize,
    capacity: usize,
}

impl ObjectStorage {
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const DATA_OFFSET: usize = std::mem::offset_of!(Self, data);
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    pub(crate) const LENGTH_OFFSET: usize = std::mem::offset_of!(Self, length);

    #[inline]
    pub(crate) fn push(&mut self, value: JsValue) {
        if self.length == self.capacity {
            self.with_vec(|values| values.push(value));
        } else {
            // SAFETY: the allocation has a spare slot at length, beyond all
            // initialized values, and is uniquely borrowed.
            unsafe { self.data.as_ptr().add(self.length).write(value) };
            self.length += 1;
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, index: usize, value: JsValue) {
        self.with_vec(|values| values.insert(index, value));
    }

    #[inline]
    pub(crate) fn remove(&mut self, index: usize) -> JsValue {
        self.with_vec(|values| values.remove(index))
    }

    #[inline]
    fn into_vec(self) -> Vec<JsValue> {
        let storage = ManuallyDrop::new(self);
        // SAFETY: the allocation originated in a Vec and is owned by storage.
        unsafe { Vec::from_raw_parts(storage.data.as_ptr(), storage.length, storage.capacity) }
    }

    #[inline]
    fn with_vec<R>(&mut self, operation: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        struct Restore<'a> {
            storage: &'a mut ObjectStorage,
            values: Vec<JsValue>,
        }

        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                *self.storage = std::mem::take(&mut self.values).into();
            }
        }

        let values = std::mem::take(self).into_vec();
        let mut restore = Restore {
            storage: self,
            values,
        };
        operation(&mut restore.values)
    }
}

impl From<Vec<JsValue>> for ObjectStorage {
    #[inline]
    fn from(values: Vec<JsValue>) -> Self {
        let mut values = ManuallyDrop::new(values);
        // SAFETY: Vec's data pointer is non-null, including for an empty Vec.
        let data = unsafe { NonNull::new_unchecked(values.as_mut_ptr()) };
        Self {
            data,
            length: values.len(),
            capacity: values.capacity(),
        }
    }
}

impl Default for ObjectStorage {
    fn default() -> Self {
        Vec::new().into()
    }
}

impl Deref for ObjectStorage {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: storage owns an allocation containing length initialized values.
        unsafe { slice::from_raw_parts(self.data.as_ptr(), self.length) }
    }
}

impl DerefMut for ObjectStorage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: the unique borrow covers the owned, initialized values.
        unsafe { slice::from_raw_parts_mut(self.data.as_ptr(), self.length) }
    }
}

impl Drop for ObjectStorage {
    fn drop(&mut self) {
        // SAFETY: storage still owns the allocation originally taken from Vec.
        drop(unsafe { Vec::from_raw_parts(self.data.as_ptr(), self.length, self.capacity) });
    }
}

impl Finalize for ObjectStorage {}

// SAFETY: trace and finalize every initialized value held by storage.
unsafe impl Trace for ObjectStorage {
    custom_trace!(this, mark, {
        for value in &**this {
            mark(value);
        }
    });
}

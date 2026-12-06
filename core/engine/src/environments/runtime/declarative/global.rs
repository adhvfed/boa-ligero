use super::BindingValues;
use crate::JsValue;
use boa_gc::{Finalize, GcRefCell, Trace};

#[derive(Debug, Trace, Finalize)]
pub(crate) struct GlobalEnvironment {
    bindings: GcRefCell<BindingValues>,
}

impl GlobalEnvironment {
    /// Creates a new `GlobalEnvironment`.
    pub(crate) fn new() -> Self {
        Self {
            bindings: GcRefCell::new(BindingValues::default()),
        }
    }

    /// The address of an initialized binding, for optimized code that reads
    /// the value before anything can resize or replace it.
    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_slot(&self, index: u32) -> Option<*const JsValue> {
        let bindings = self.bindings.try_borrow().ok()?;
        bindings
            .get(index as usize)?
            .as_ref()
            .map(std::ptr::from_ref)
    }

    #[cfg(all(
        feature = "jit",
        target_pointer_width = "64",
        not(feature = "jsvalue-enum")
    ))]
    #[inline]
    pub(crate) fn jit_write_slot(&self, index: u32, value: JsValue) -> bool {
        let Ok(mut bindings) = self.bindings.try_borrow_mut() else {
            return false;
        };
        let Some(Some(slot)) = bindings.get_mut(index as usize) else {
            return false;
        };
        slot.overwrite(value);
        true
    }

    /// Gets the binding value from the environment by it's index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range or not initialized.
    #[inline]
    #[track_caller]
    pub(crate) fn get(&self, index: u32) -> Option<JsValue> {
        self.bindings.borrow()[index as usize].clone()
    }

    /// Sets the binding value from the environment by index.
    ///
    /// # Panics
    ///
    /// Panics if the binding value is out of range.
    #[inline]
    #[track_caller]
    pub(crate) fn set(&self, index: u32, value: JsValue) {
        self.bindings.borrow_mut()[index as usize] = Some(value);
    }

    /// Gets the bindings of this poisonable environment.
    #[inline]
    pub(crate) const fn bindings(&self) -> &GcRefCell<BindingValues> {
        &self.bindings
    }
}

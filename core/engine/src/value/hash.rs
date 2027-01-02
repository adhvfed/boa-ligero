use super::JsValue;
use crate::JsVariant;
use crate::builtins::Number;
use std::hash::{Hash, Hasher};

impl PartialEq for JsValue {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        #[cfg(all(
            feature = "jit",
            target_pointer_width = "64",
            not(feature = "jsvalue-enum")
        ))]
        if self.jit_bits() == other.jit_bits() {
            return true;
        }
        Self::same_value_zero(self, other)
    }
}

impl Eq for JsValue {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct UndefinedHashable;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NullHashable;

#[derive(Debug, Clone, Copy)]
struct RationalHashable(f64);

impl PartialEq for RationalHashable {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Number::same_value(self.0, other.0)
    }
}

impl Eq for RationalHashable {}

impl Hash for RationalHashable {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let r = self.0;
        #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
        let i = r as i32;
        #[allow(clippy::float_cmp)]
        if f64::from(i) == r {
            i64::from(i).hash(state);
        } else if r.is_nan() {
            f64::NAN.to_bits().hash(state);
        } else {
            r.to_bits().hash(state);
        }
    }
}

impl Hash for JsValue {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.variant() {
            JsVariant::Undefined => UndefinedHashable.hash(state),
            JsVariant::Null => NullHashable.hash(state),
            JsVariant::String(string) => string.hash(state),
            JsVariant::Boolean(boolean) => boolean.hash(state),
            JsVariant::Integer32(integer) => i64::from(integer).hash(state),
            JsVariant::BigInt(bigint) => bigint.hash(state),
            JsVariant::Float64(rational) => RationalHashable(rational).hash(state),
            JsVariant::Symbol(symbol) => Hash::hash(&symbol, state),
            JsVariant::Object(object) => object.hash(state),
        }
    }
}

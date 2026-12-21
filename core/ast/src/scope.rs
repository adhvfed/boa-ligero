//! This module implements the binding scope for various AST nodes.
//!
//! Scopes are used to track the bindings of identifiers in the AST.

use bitflags::bitflags;
use boa_string::JsString;
use hashbrown::HashTable;
use rustc_hash::FxHasher;
use std::{
    cell::{Cell, RefCell},
    fmt::Debug,
    hash::{Hash, Hasher},
    rc::Rc,
};

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct BindingFlags: u8 {
        const MUTABLE  = 1 << 0;
        const LEX      = 1 << 1;
        const STRICT   = 1 << 2;
        const ESCAPES  = 1 << 3;
        const ACCESSED = 1 << 4;
        /// A sloppy direct `eval` added the binding to the scope of a function.
        /// Only calls in which an `eval` declares it have this variable.
        const EVAL     = 1 << 5;
        /// The binding has its value before any code reads it, although it is lexical: a
        /// parameter of a function without parameter expressions, or `arguments`.
        const INITIALIZED = 1 << 6;
        /// A simple `catch (ident)` parameter binding (Annex B.3.5 allows `var` / block function shadowing).
        const CATCH_IDENTIFIER = 1 << 7;
    }
}

impl BindingFlags {
    fn is_mutable(self) -> bool {
        self.contains(BindingFlags::MUTABLE)
    }
    fn is_lex(self) -> bool {
        self.contains(BindingFlags::LEX)
    }
    fn is_strict(self) -> bool {
        self.contains(BindingFlags::STRICT)
    }
    fn escapes(self) -> bool {
        self.contains(BindingFlags::ESCAPES)
    }
    fn is_accessed(self) -> bool {
        self.contains(BindingFlags::ACCESSED)
    }
    fn is_eval(self) -> bool {
        self.contains(BindingFlags::EVAL)
    }
    fn is_catch_identifier(self) -> bool {
        self.contains(BindingFlags::CATCH_IDENTIFIER)
    }
    /// Whether every read of the binding finds a value.
    fn is_always_initialized(self) -> bool {
        (!self.is_lex() || self.contains(BindingFlags::INITIALIZED)) && !self.is_eval()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Binding {
    name: JsString,
    /// The [`name_hash`] of `name`.
    hash: u64,
    index: u32,
    flags: BindingFlags,
}

/// Hashes a binding name.
///
/// A lookup hashes the name once and reuses the hash in every scope of the chain.
pub(crate) fn name_hash(name: &JsString) -> u64 {
    let mut hasher = FxHasher::default();
    name.hash(&mut hasher);
    hasher.finish()
}

/// The bindings of a scope, in creation order.
#[derive(Default)]
struct Bindings {
    list: Vec<Binding>,
    /// Positions in `list`, by name hash.
    ///
    /// Most scopes hold a few bindings, and a linear search of `list` finds
    /// those faster. The table is filled once `list` grows past
    /// [`Bindings::LINEAR_SEARCH_LIMIT`].
    table: HashTable<u32>,
}

impl Bindings {
    const LINEAR_SEARCH_LIMIT: usize = 8;

    /// Returns the position in `list` of the binding called `name`.
    fn position(&self, name: &JsString, hash: u64) -> Option<usize> {
        if self.list.len() <= Self::LINEAR_SEARCH_LIMIT {
            return self
                .list
                .iter()
                .position(|binding| binding.is_called(name, hash));
        }
        self.table
            .find(hash, |&position| {
                self.list[position as usize].is_called(name, hash)
            })
            .map(|&position| position as usize)
    }

    fn get(&self, name: &JsString, hash: u64) -> Option<&Binding> {
        self.position(name, hash)
            .map(|position| &self.list[position])
    }

    /// Appends a binding whose name is not in the list yet.
    #[allow(clippy::cast_possible_truncation)]
    fn push(&mut self, binding: Binding) {
        let hash = binding.hash;
        self.list.push(binding);
        let len = self.list.len();
        if len <= Self::LINEAR_SEARCH_LIMIT {
            return;
        }
        let list = &self.list;
        let hasher = |&position: &u32| list[position as usize].hash;
        if len == Self::LINEAR_SEARCH_LIMIT + 1 {
            self.table.reserve(list.capacity(), hasher);
            for (position, binding) in list.iter().enumerate() {
                self.table
                    .insert_unique(binding.hash, position as u32, hasher);
            }
        } else {
            self.table.insert_unique(hash, (len - 1) as u32, hasher);
        }
    }
}

impl Debug for Bindings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.list.fmt(f)
    }
}

impl PartialEq for Bindings {
    fn eq(&self, other: &Self) -> bool {
        self.list == other.list
    }
}

impl Binding {
    /// Checks if this binding is called `name`, whose [`name_hash`] is `hash`.
    fn is_called(&self, name: &JsString, hash: u64) -> bool {
        // The interner hands out one string per name, so most matches have the same pointer.
        self.hash == hash && (JsString::ptr_eq(&self.name, name) || self.name == *name)
    }

    fn is_mutable(&self) -> bool {
        self.flags.is_mutable()
    }
    fn is_lex(&self) -> bool {
        self.flags.is_lex()
    }
    fn is_strict(&self) -> bool {
        self.flags.is_strict()
    }
    fn escapes(&self) -> bool {
        self.flags.escapes()
    }
    fn is_accessed(&self) -> bool {
        self.flags.is_accessed()
    }
    fn is_eval(&self) -> bool {
        self.flags.is_eval()
    }
    fn is_catch_identifier(&self) -> bool {
        self.flags.is_catch_identifier()
    }
}

/// A scope maps bound identifiers to their binding positions.
///
/// It can be either a global scope or a function scope or a declarative scope.
///
/// [`Scope::default`] produces an unallocated empty global sentinel (`inner: None`)
/// with zero heap allocation and no thread-local state, making freshly parsed ASTs
/// safe to construct and move across threads.
#[derive(Clone)]
pub struct Scope {
    inner: Option<Rc<Inner>>,
}

const _: () = assert!(size_of::<Scope>() == size_of::<Rc<Inner>>());

impl PartialEq for Scope {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            (None, Some(b)) | (Some(b), None) => b.is_empty_global(),
        }
    }
}

impl Debug for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(inner) = self.inner.as_deref() {
            f.debug_struct("Scope")
                .field("outer", &inner.outer)
                .field("index", &inner.index)
                .field("bindings", &inner.bindings)
                .field("function", &inner.function)
                .finish()
        } else {
            f.debug_struct("Scope")
                .field("outer", &Option::<Scope>::None)
                .field("index", &0u32)
                .field("bindings", &Bindings::default())
                .field("function", &true)
                .finish()
        }
    }
}

impl Default for Scope {
    /// Returns an unallocated empty global scope sentinel.
    ///
    /// The parser gives every node that owns a scope this default, and scope
    /// analysis replaces it before any bindings are added.
    #[inline]
    fn default() -> Self {
        Self { inner: None }
    }
}

#[cfg(feature = "arbitrary")]
impl<'a> arbitrary::Arbitrary<'a> for Scope {
    fn arbitrary(_u: &mut arbitrary::Unstructured<'a>) -> arbitrary::Result<Self> {
        Ok(Self::new_global())
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct Inner {
    unique_id: u32,
    outer: Option<Scope>,
    index: Cell<u32>,
    bindings: RefCell<Bindings>,
    function: bool,
    // Has the `this` been accessed/escaped outside the function environment boundary.
    this_escaped: Cell<bool>,
    // Does the code of this function refer to `super` or `new.target`, directly or
    // from a nested arrow function.
    super_or_new_target_used: Cell<bool>,

    context: Rc<ScopeContext>,
}

impl Inner {
    fn new_global() -> Self {
        Self {
            unique_id: 0,
            outer: None,
            index: Cell::default(),
            bindings: RefCell::default(),
            function: true,
            this_escaped: Cell::new(false),
            super_or_new_target_used: Cell::new(false),
            context: Rc::default(),
        }
    }

    fn is_empty_global(&self) -> bool {
        self.unique_id == 0
            && self.outer.is_none()
            && self.index.get() == 0
            && self.bindings.borrow().list.is_empty()
            && self.function
            && !self.this_escaped.get()
            && !self.super_or_new_target_used.get()
            && self.context.unique_id_ctr.get() == 0
    }
}

impl Scope {
    /// Creates a new global scope.
    #[must_use]
    pub fn new_global() -> Self {
        Self {
            inner: Some(Rc::new(Inner::new_global())),
        }
    }

    /// Creates a new scope.
    #[must_use]
    pub fn new(parent: Self, function: bool) -> Self {
        let parent_rc = parent.inner.unwrap_or_else(|| Rc::new(Inner::new_global()));
        let unique_id = parent_rc.context.next_unique_id();
        let index = parent_rc.index.get() + 1;
        let context = Rc::clone(&parent_rc.context);
        Self {
            inner: Some(Rc::new(Inner {
                unique_id,
                index: Cell::new(index),
                bindings: RefCell::default(),
                function,
                this_escaped: Cell::new(false),
                super_or_new_target_used: Cell::new(false),
                context,
                outer: Some(Self {
                    inner: Some(parent_rc),
                }),
            })),
        }
    }

    /// Checks if the scope has only local bindings.
    #[must_use]
    pub fn all_bindings_local(&self) -> bool {
        let Some(inner) = self.inner.as_deref() else {
            return true;
        };
        inner
            .bindings
            .borrow()
            .list
            .iter()
            .all(|binding| !binding.escapes())
    }

    /// Marks all bindings in this scope as escaping.
    pub fn escape_all_bindings(&self) {
        let Some(inner) = self.inner.as_deref() else {
            return;
        };
        for binding in &mut inner.bindings.borrow_mut().list {
            binding.flags.insert(BindingFlags::ESCAPES);
        }
    }

    /// Has this binding escaped.
    #[must_use]
    pub fn escaped_this(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|inner| inner.this_escaped.get())
    }

    /// Does the code of this function refer to `super` or `new.target`.
    ///
    /// Nested arrow functions count, other nested functions do not.
    #[must_use]
    pub(crate) fn super_or_new_target_used(&self) -> bool {
        self.inner
            .as_deref()
            .is_some_and(|inner| inner.super_or_new_target_used.get())
    }

    /// Check if the scope has a lexical binding with the given name.
    #[must_use]
    pub fn has_lex_binding(&self, name: &JsString) -> bool {
        let Some(inner) = self.inner.as_deref() else {
            return false;
        };
        inner
            .bindings
            .borrow()
            .get(name, name_hash(name))
            .is_some_and(Binding::is_lex)
    }

    /// Check if the scope has a lexical binding with the given name that blocks
    /// Annex B.3.3 block-level function hoisting (excludes simple `catch (e)` bindings).
    #[must_use]
    pub fn has_annex_b_blocking_lex_binding(&self, name: &JsString) -> bool {
        let Some(inner) = self.inner.as_deref() else {
            return false;
        };
        inner
            .bindings
            .borrow()
            .get(name, name_hash(name))
            .is_some_and(|b| b.is_lex() && !b.is_catch_identifier())
    }

    /// Check if the scope has a binding with the given name.
    #[must_use]
    pub fn has_binding(&self, name: &JsString) -> bool {
        let Some(inner) = self.inner.as_deref() else {
            return false;
        };
        inner
            .bindings
            .borrow()
            .position(name, name_hash(name))
            .is_some()
    }

    /// Get the binding locator for a binding with the given name.
    /// Fall back to the global scope if the binding is not found.
    #[must_use]
    pub fn get_identifier_reference(&self, name: JsString) -> IdentifierReference {
        let hash = name_hash(&name);
        let mut current = self;
        loop {
            let Some(inner) = current.inner.as_deref() else {
                return IdentifierReference::new(BindingLocator::global(name), false, true);
            };
            let found = inner
                .bindings
                .borrow()
                .get(&name, hash)
                .map(|binding| (binding.index, binding.flags));
            if let Some((index, flags)) = found {
                return IdentifierReference::new(
                    BindingLocator::declarative(name, inner.index.get(), index, inner.unique_id),
                    flags.is_lex(),
                    flags.escapes(),
                )
                .always_initialized(flags.is_always_initialized());
            }
            match &inner.outer {
                Some(outer) => current = outer,
                None => {
                    return IdentifierReference::new(BindingLocator::global(name), false, true);
                }
            }
        }
    }

    /// Reserves room for `additional` more bindings.
    pub(crate) fn reserve_bindings(&self, additional: usize) {
        let Some(inner) = self.inner.as_deref() else {
            panic!("a binding was added to the shared empty scope");
        };
        inner.bindings.borrow_mut().list.reserve(additional);
    }

    /// Returns the number of bindings in this scope.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn num_bindings(&self) -> u32 {
        let Some(inner) = self.inner.as_deref() else {
            return 0;
        };
        inner.bindings.borrow().list.len() as u32
    }

    /// Returns the number of bindings in this scope that are not local, which
    /// is the number of slots in a new environment for the scope.
    ///
    /// A binding that a sloppy direct `eval` added does not count. All calls
    /// of a function share its scope, and a new call does not have the
    /// variables that an `eval` in another call declared. Their indices come
    /// after those of the other bindings.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn num_bindings_non_local(&self) -> u32 {
        let Some(inner) = self.inner.as_deref() else {
            return 0;
        };
        inner
            .bindings
            .borrow()
            .list
            .iter()
            .filter(|binding| binding.escapes() && !binding.is_eval())
            .count() as u32
    }

    /// Adjust the binding indices to exclude local bindings.
    pub(crate) fn reorder_binding_indices(&self) {
        let Some(inner) = self.inner.as_deref() else {
            return;
        };
        let mut bindings = inner.bindings.borrow_mut();
        let mut index = 0;
        for binding in &mut bindings.list {
            if !binding.escapes() {
                binding.index = 0;
                continue;
            }
            binding.index = index;
            index += 1;
        }
    }

    /// Returns the index of this scope.
    #[must_use]
    pub fn scope_index(&self) -> u32 {
        self.inner.as_deref().map_or(0, |inner| inner.index.get())
    }

    /// Whether this scope has an environment at runtime. A scope whose index was not
    /// optimized has one.
    #[must_use]
    pub fn exists_at_runtime(&self) -> bool {
        self.inner.as_deref().is_none_or(|inner| {
            inner
                .outer
                .as_ref()
                .is_none_or(|outer| inner.index.get() > outer.scope_index())
        })
    }

    /// Set the index of this scope.
    pub(crate) fn set_index(&self, index: u32) {
        let Some(inner) = self.inner.as_deref() else {
            panic!("set_index called on the shared empty scope");
        };
        inner.index.set(index);
    }

    /// Check if the scope is a function scope.
    #[must_use]
    pub fn is_function(&self) -> bool {
        self.inner.as_deref().is_none_or(|inner| inner.function)
    }

    /// Check if the scope is a global scope.
    #[must_use]
    pub fn is_global(&self) -> bool {
        self.inner
            .as_deref()
            .is_none_or(|inner| inner.outer.is_none())
    }

    /// Check if a binding with the given name is mutable.
    ///
    /// Returns `Some(true)` for mutable bindings (`let`, `var`),
    /// `Some(false)` for immutable bindings (`const`),
    /// or `None` if the binding is not found in this or any outer scope.
    #[must_use]
    pub fn is_binding_mutable(&self, name: &JsString) -> Option<bool> {
        let hash = name_hash(name);
        let mut current = self;
        loop {
            let inner = current.inner.as_deref()?;
            if let Some(binding) = inner.bindings.borrow().get(name, hash) {
                return Some(binding.is_mutable());
            }
            current = inner.outer.as_ref()?;
        }
    }

    /// Get the locator for a binding name.
    #[must_use]
    pub fn get_binding(&self, name: &JsString) -> Option<BindingLocator> {
        let inner = self.inner.as_deref()?;
        let binding_index = inner.bindings.borrow().get(name, name_hash(name))?.index;
        Some(BindingLocator::declarative(
            name.clone(),
            inner.index.get(),
            binding_index,
            inner.unique_id,
        ))
    }

    /// Get the locator for a binding name.
    #[must_use]
    pub fn get_binding_reference(&self, name: &JsString) -> Option<IdentifierReference> {
        let inner = self.inner.as_deref()?;
        let bindings = inner.bindings.borrow();
        let binding = bindings.get(name, name_hash(name))?;
        Some(
            IdentifierReference::new(
                BindingLocator::declarative(
                    name.clone(),
                    inner.index.get(),
                    binding.index,
                    inner.unique_id,
                ),
                binding.is_lex(),
                binding.escapes(),
            )
            .always_initialized(binding.flags.is_always_initialized()),
        )
    }

    /// Simulate a binding access.
    ///
    /// - If the binding access crosses a function border, the binding is marked as escaping.
    /// - If the binding access is in an eval or with scope, the binding is marked as escaping.
    pub fn access_binding(&self, name: &JsString, eval_or_with: bool) {
        self.access_binding_with_hash(name, name_hash(name), eval_or_with);
    }

    /// Like [`Scope::access_binding`], for a name whose [`name_hash`] is known.
    pub(crate) fn access_binding_with_hash(&self, name: &JsString, hash: u64, eval_or_with: bool) {
        let mut crossed_function_border = false;
        let mut current = self;
        loop {
            let Some(inner) = current.inner.as_deref() else {
                return;
            };
            let mut bindings = inner.bindings.borrow_mut();
            if let Some(position) = bindings.position(name, hash) {
                let binding = &mut bindings.list[position];
                binding.flags.insert(BindingFlags::ACCESSED);
                if crossed_function_border || eval_or_with {
                    binding.flags.insert(BindingFlags::ESCAPES);
                }
                return;
            }
            drop(bindings);
            if let Some(outer) = &inner.outer {
                if inner.function {
                    crossed_function_border = true;
                }
                current = outer;
            } else {
                return;
            }
        }
    }

    /// Marks this function environment's `this` binding as escaping.
    pub(crate) fn escape_this(&self) {
        debug_assert!(self.is_function());
        if let Some(inner) = self.inner.as_deref() {
            inner.this_escaped.set(true);
        }
    }

    /// Marks that the code of this function refers to `super` or `new.target`.
    pub(crate) fn mark_super_or_new_target_used(&self) {
        debug_assert!(self.is_function());
        if let Some(inner) = self.inner.as_deref() {
            inner.super_or_new_target_used.set(true);
        }
    }

    /// Creates a mutable binding.
    ///
    /// # Panics
    ///
    /// Panics if called on the unallocated default empty [`Scope`].
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn create_mutable_binding(&self, name: JsString, function_scope: bool) -> BindingLocator {
        let Some(inner) = self.inner.as_deref() else {
            panic!("a binding was added to the shared empty scope");
        };
        let hash = name_hash(&name);
        let mut bindings = inner.bindings.borrow_mut();
        let binding_index = if let Some(binding) = bindings.get(&name, hash) {
            binding.index
        } else {
            let binding_index = bindings.list.len() as u32;
            let mut flags = BindingFlags::MUTABLE;
            flags.set(BindingFlags::LEX, !function_scope);
            flags.set(BindingFlags::ESCAPES, inner.outer.is_none());
            bindings.push(Binding {
                name: name.clone(),
                hash,
                index: binding_index,
                flags,
            });
            binding_index
        };
        drop(bindings);
        BindingLocator::declarative(name, inner.index.get(), binding_index, inner.unique_id)
    }

    /// Marks a lexical binding that has its value before any code reads it.
    pub(crate) fn mark_initialized(&self, name: &JsString) {
        let Some(inner) = self.inner.as_deref() else {
            return;
        };
        let hash = name_hash(name);
        let mut bindings = inner.bindings.borrow_mut();
        if let Some(position) = bindings.position(name, hash) {
            bindings.list[position]
                .flags
                .insert(BindingFlags::INITIALIZED);
        }
    }

    /// Marks a simple `catch (ident)` parameter binding.
    pub(crate) fn mark_catch_identifier(&self, name: &JsString) {
        let Some(inner) = self.inner.as_deref() else {
            return;
        };
        let hash = name_hash(name);
        let mut bindings = inner.bindings.borrow_mut();
        if let Some(position) = bindings.position(name, hash) {
            bindings.list[position]
                .flags
                .insert(BindingFlags::CATCH_IDENTIFIER);
        }
    }

    /// Returns `true` if `name` is a simple `catch (ident)` parameter binding in this scope.
    #[must_use]
    pub fn is_catch_identifier(&self, name: &JsString) -> bool {
        let Some(inner) = self.inner.as_deref() else {
            return false;
        };
        let hash = name_hash(name);
        let bindings = inner.bindings.borrow();
        bindings
            .position(name, hash)
            .is_some_and(|pos| bindings.list[pos].flags.is_catch_identifier())
    }

    /// Marks a binding that a sloppy direct `eval` added to the scope of a
    /// function, see [`Self::num_bindings_non_local`].
    pub(crate) fn mark_eval_binding(&self, name: &JsString) {
        let Some(inner) = self.inner.as_deref() else {
            return;
        };
        let hash = name_hash(name);
        let mut bindings = inner.bindings.borrow_mut();
        if let Some(position) = bindings.position(name, hash) {
            bindings.list[position].flags.insert(BindingFlags::EVAL);
        }
    }

    /// Crate an immutable binding.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn create_immutable_binding(&self, name: JsString, strict: bool) {
        let Some(inner) = self.inner.as_deref() else {
            panic!("a binding was added to the shared empty scope");
        };
        let hash = name_hash(&name);
        let mut bindings = inner.bindings.borrow_mut();
        if bindings.position(&name, hash).is_some() {
            return;
        }
        let mut flags = BindingFlags::LEX;
        flags.set(BindingFlags::STRICT, strict);
        flags.set(BindingFlags::ESCAPES, inner.outer.is_none());
        let index = bindings.list.len() as u32;
        bindings.push(Binding {
            name,
            hash,
            index,
            flags,
        });
    }

    /// Return the binding locator for a mutable binding.
    ///
    /// # Errors
    /// Returns an error if the binding is not mutable or does not exist.
    pub fn set_mutable_binding(
        &self,
        name: JsString,
    ) -> Result<IdentifierReference, BindingLocatorError> {
        self.find_binding_to_set(name, false)
    }

    #[cfg(feature = "annex-b")]
    /// Return the binding locator for a set operation on an existing var binding.
    ///
    /// # Errors
    /// Returns an error if the binding is not mutable or does not exist.
    pub fn set_mutable_binding_var(
        &self,
        name: JsString,
    ) -> Result<IdentifierReference, BindingLocatorError> {
        self.find_binding_to_set(name, true)
    }

    /// Finds the binding that an assignment to `name` sets, in this scope or an outer one.
    ///
    /// With `function_scopes_only`, the search skips scopes that are not function scopes.
    /// Without a binding, the assignment sets a property of the global object.
    fn find_binding_to_set(
        &self,
        name: JsString,
        function_scopes_only: bool,
    ) -> Result<IdentifierReference, BindingLocatorError> {
        let hash = name_hash(&name);
        let mut current = self;
        loop {
            let Some(inner) = current.inner.as_deref() else {
                return Ok(IdentifierReference::new(
                    BindingLocator::global(name),
                    false,
                    true,
                ));
            };
            if !function_scopes_only || inner.function {
                let bindings = inner.bindings.borrow();
                if let Some(binding) = bindings.get(&name, hash) {
                    return if binding.is_mutable() {
                        Ok(IdentifierReference::new(
                            BindingLocator::declarative(
                                name,
                                inner.index.get(),
                                binding.index,
                                inner.unique_id,
                            ),
                            binding.is_lex(),
                            binding.escapes(),
                        )
                        .always_initialized(binding.flags.is_always_initialized()))
                    } else if binding.is_strict() {
                        Err(BindingLocatorError::MutateImmutable)
                    } else {
                        Err(BindingLocatorError::Silent)
                    };
                }
            }
            match &inner.outer {
                Some(outer) => current = outer,
                None => {
                    return Ok(IdentifierReference::new(
                        BindingLocator::global(name),
                        false,
                        true,
                    ));
                }
            }
        }
    }

    /// Gets the outer scope of this scope.
    #[must_use]
    pub fn outer(&self) -> Option<&Self> {
        self.inner.as_deref()?.outer.as_ref()
    }

    /// Checks if both values are the same scope.
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    /// Returns the unique ID of this scope.
    #[must_use]
    pub fn unique_id(&self) -> u32 {
        self.inner.as_deref().map_or(0, |inner| inner.unique_id)
    }
}

/// Additional state that all Scopes of a single AST share for bookkeeping.
#[derive(Debug, PartialEq, Default)]
struct ScopeContext {
    /// A counter for unique IDs for Scopes generated as part of this scope tree.
    ///
    /// The value is the highest unique ID assigned so far (initialized with 0
    /// which is also the unique ID of the global scope).
    ///
    /// Only used in the root scope.
    unique_id_ctr: Cell<u32>,
}

impl ScopeContext {
    /// Returns the next unique ID for a scope in this scope tree.
    fn next_unique_id(&self) -> u32 {
        let id = self.unique_id_ctr.get() + 1;
        self.unique_id_ctr.set(id);
        id
    }
}

/// A reference to an identifier in a scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IdentifierReference {
    locator: BindingLocator,
    lexical: bool,
    escapes: bool,
    initialized: bool,
}

impl IdentifierReference {
    /// Create a new identifier reference.
    pub(crate) fn new(locator: BindingLocator, lexical: bool, escapes: bool) -> Self {
        Self {
            locator,
            lexical,
            escapes,
            initialized: !lexical,
        }
    }

    /// Sets whether every read of the binding finds a value.
    const fn always_initialized(mut self, initialized: bool) -> Self {
        self.initialized = initialized;
        self
    }

    /// Get the binding locator for this identifier reference.
    #[must_use]
    pub fn locator(&self) -> BindingLocator {
        self.locator.clone()
    }

    /// Returns if the binding can be function local.
    #[must_use]
    pub fn local(&self) -> bool {
        self.locator.scope > 0 && !self.escapes
    }

    /// Returns if the binding is on the global object.
    #[must_use]
    pub fn is_global_object(&self) -> bool {
        self.locator.scope == 0
    }

    /// Check if this identifier reference is lexical.
    #[must_use]
    pub fn is_lexical(&self) -> bool {
        self.lexical
    }

    /// Returns if every read of the binding finds a value. A lexical binding can be read
    /// before its declaration runs, and a parameter before its default value is set. A `var`
    /// that a sloppy direct `eval` declared exists only in the calls in which an `eval`
    /// declared it, and `delete` can remove it.
    #[must_use]
    pub fn is_always_initialized(&self) -> bool {
        self.initialized
    }
}

/// A binding locator contains all information about a binding that is needed to resolve it at runtime.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct BindingLocator {
    /// Name of the binding.
    name: JsString,

    /// Scope of the binding.
    /// - 0: Global object
    /// - 1: Global declarative scope
    /// - n: Stack scope at index n - 2
    scope: u32,

    /// Index of the binding in the scope.
    binding_index: u32,

    unique_scope_id: u32,
}

impl BindingLocator {
    /// Creates a new declarative binding locator with known indices.
    pub(crate) const fn declarative(
        name: JsString,
        scope_index: u32,
        binding_index: u32,
        unique_scope_id: u32,
    ) -> Self {
        Self {
            name,
            scope: scope_index + 1,
            binding_index,
            unique_scope_id,
        }
    }

    /// Creates a binding locator that indicates that the binding is on the global object.
    pub(super) const fn global(name: JsString) -> Self {
        Self {
            name,
            scope: 0,
            binding_index: 0,
            unique_scope_id: 0,
        }
    }

    /// Returns the name of the binding.
    #[must_use]
    pub const fn name(&self) -> &JsString {
        &self.name
    }

    /// Returns if the binding is located on the global object.
    #[must_use]
    pub const fn is_global(&self) -> bool {
        self.scope == 0
    }

    /// Returns the scope of the binding.
    #[inline]
    #[must_use]
    pub fn scope(&self) -> BindingLocatorScope {
        match self.scope {
            0 => BindingLocatorScope::GlobalObject,
            1 => BindingLocatorScope::GlobalDeclarative,
            n => BindingLocatorScope::Stack(n - 2),
        }
    }

    /// Sets the scope of the binding.
    pub fn set_scope(&mut self, scope: BindingLocatorScope) {
        self.scope = match scope {
            BindingLocatorScope::GlobalObject => 0,
            BindingLocatorScope::GlobalDeclarative => 1,
            BindingLocatorScope::Stack(index) => index + 2,
        };
    }

    /// Returns the binding index of the binding.
    #[inline]
    #[must_use]
    pub const fn binding_index(&self) -> u32 {
        self.binding_index
    }

    /// Sets the binding index of the binding.
    pub fn set_binding_index(&mut self, index: u32) {
        self.binding_index = index;
    }

    /// Returns the unique scope ID of the binding.
    #[must_use]
    pub fn unique_scope_id(&self) -> u32 {
        self.unique_scope_id
    }
}

/// Action that is returned when a fallible binding operation.
#[derive(Copy, Clone, Debug)]
pub enum BindingLocatorError {
    /// Trying to mutate immutable binding,
    MutateImmutable,

    /// Indicates that any action is silently ignored.
    Silent,
}

/// The scope in which a binding is located.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingLocatorScope {
    /// The binding is located on the global object.
    GlobalObject,

    /// The binding is located in the global declarative scope.
    GlobalDeclarative,

    /// The binding is located in the scope stack at the given index.
    Stack(u32),
}

/// A collection of function scopes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FunctionScopes {
    pub(crate) function_scope: Scope,
    pub(crate) parameters_eval_scope: Option<Scope>,
    pub(crate) parameters_scope: Option<Scope>,
    pub(crate) lexical_scope: Option<Scope>,
    pub(crate) mapped_arguments_object: bool,
    pub(crate) requires_function_scope: bool,
}

impl FunctionScopes {
    /// Returns the function scope for this function.
    #[must_use]
    pub fn function_scope(&self) -> &Scope {
        &self.function_scope
    }

    /// Returns if the arguments object is accessed in this function.
    #[must_use]
    pub fn arguments_object_accessed(&self) -> bool {
        if let Some(inner) = self.function_scope.inner.as_deref()
            && inner
                .bindings
                .borrow()
                .list
                .first()
                .as_ref()
                .is_some_and(|b| b.name == "arguments" && (b.is_accessed() || b.escapes()))
        {
            return true;
        }

        if let Some(scope) = &self.parameters_eval_scope
            && let Some(inner) = scope.inner.as_deref()
            && inner
                .bindings
                .borrow()
                .list
                .first()
                .as_ref()
                .is_some_and(|b| b.name == "arguments" && (b.is_accessed() || b.escapes()))
        {
            return true;
        }

        false
    }

    /// Check if the creation of the function scope is required.
    #[must_use]
    pub fn requires_function_scope(&self) -> bool {
        self.requires_function_scope
    }

    /// Returns the parameters eval scope for this function.
    #[must_use]
    pub fn parameters_eval_scope(&self) -> Option<&Scope> {
        self.parameters_eval_scope.as_ref()
    }

    /// Returns the parameters scope for this function.
    #[must_use]
    pub fn parameters_scope(&self) -> Option<&Scope> {
        self.parameters_scope.as_ref()
    }

    /// Returns the lexical scope for this function.
    #[must_use]
    pub fn lexical_scope(&self) -> Option<&Scope> {
        self.lexical_scope.as_ref()
    }

    /// Returns the effective parameter scope for this function.
    #[must_use]
    pub fn parameter_scope(&self) -> Scope {
        if let Some(parameters_eval_scope) = &self.parameters_eval_scope {
            return parameters_eval_scope.clone();
        }
        self.function_scope.clone()
    }

    /// Returns the effective body scope for this function.
    pub(crate) fn body_scope(&self) -> Scope {
        if let Some(lexical_scope) = &self.lexical_scope {
            return lexical_scope.clone();
        }
        if let Some(parameters_scope) = &self.parameters_scope {
            return parameters_scope.clone();
        }
        if let Some(parameters_eval_scope) = &self.parameters_eval_scope {
            return parameters_eval_scope.clone();
        }
        self.function_scope.clone()
    }

    /// Marks all bindings in all scopes as escaping.
    pub(crate) fn escape_all_bindings(&self) {
        self.function_scope.escape_all_bindings();
        if let Some(parameters_eval_scope) = &self.parameters_eval_scope {
            parameters_eval_scope.escape_all_bindings();
        }
        if let Some(parameters_scope) = &self.parameters_scope {
            parameters_scope.escape_all_bindings();
        }
        if let Some(lexical_scope) = &self.lexical_scope {
            lexical_scope.escape_all_bindings();
        }
    }

    pub(crate) fn reorder_binding_indices(&self) {
        self.function_scope.reorder_binding_indices();
        if let Some(parameters_eval_scope) = &self.parameters_eval_scope {
            parameters_eval_scope.reorder_binding_indices();
        }
        if let Some(parameters_scope) = &self.parameters_scope {
            parameters_scope.reorder_binding_indices();
        }
        if let Some(lexical_scope) = &self.lexical_scope {
            lexical_scope.reorder_binding_indices();
        }
    }
}

#[cfg(feature = "arbitrary")]
impl<'a> arbitrary::Arbitrary<'a> for FunctionScopes {
    fn arbitrary(_u: &mut arbitrary::Unstructured<'a>) -> arbitrary::Result<Self> {
        Ok(Self {
            function_scope: Scope::new_global(),
            parameters_eval_scope: None,
            parameters_scope: None,
            lexical_scope: None,
            mapped_arguments_object: false,
            requires_function_scope: false,
        })
    }
}

/// Thread-safe representation of a binding or identifier name stored in a
/// portable scope snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PortableScopeName {
    /// Latin-1 encoded string bytes.
    Latin1(Box<[u8]>),
    /// UTF-16 encoded string code units.
    Utf16(Box<[u16]>),
}

impl PortableScopeName {
    /// Converts a [`JsString`] into a `Send + Sync` portable name.
    #[must_use]
    pub fn from_js_string(s: &JsString) -> Self {
        match s.as_str().variant() {
            boa_string::JsStrVariant::Latin1(bytes) => Self::Latin1(bytes.into()),
            boa_string::JsStrVariant::Utf16(units) => Self::Utf16(units.into()),
        }
    }

    /// Reconstructs a [`JsString`] on the current thread.
    #[must_use]
    pub fn to_js_string(&self) -> JsString {
        match self {
            Self::Latin1(bytes) => JsString::from(boa_string::JsStr::latin1(bytes)),
            Self::Utf16(units) => JsString::from(boa_string::JsStr::utf16(units)),
        }
    }
}

/// Thread-safe snapshot of a [`BindingLocator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableBindingLocator {
    name: PortableScopeName,
    scope: u32,
    binding_index: u32,
    unique_scope_id: u32,
}

impl BindingLocator {
    /// Converts this locator into a `Send + Sync` portable representation.
    #[must_use]
    pub fn to_portable(&self) -> PortableBindingLocator {
        PortableBindingLocator {
            name: PortableScopeName::from_js_string(&self.name),
            scope: self.scope,
            binding_index: self.binding_index,
            unique_scope_id: self.unique_scope_id,
        }
    }
}

impl PortableBindingLocator {
    /// Reconstructs a [`BindingLocator`] on the current thread.
    #[must_use]
    pub fn to_locator(&self) -> BindingLocator {
        BindingLocator {
            name: self.name.to_js_string(),
            scope: self.scope,
            binding_index: self.binding_index,
            unique_scope_id: self.unique_scope_id,
        }
    }
}

#[derive(Clone, Debug)]
struct PortableBinding {
    name: PortableScopeName,
    hash: u64,
    index: u32,
    flags: BindingFlags,
}

#[derive(Clone, Debug)]
struct PortableScope {
    unique_id: u32,
    outer: Option<usize>,
    index: u32,
    function: bool,
    this_escaped: bool,
    super_or_new_target_used: bool,
    bindings: Box<[PortableBinding]>,
}

/// A `Send + Sync` snapshot of a [`Scope`] DAG that preserves parent sharing
/// and scope IDs across threads and contexts.
#[derive(Clone, Debug, Default)]
pub struct PortableScopeTable {
    scopes: Box<[PortableScope]>,
    next_unique_id: u32,
}

/// Builder that deduplicates [`Scope`]s by identity while exporting a
/// [`PortableScopeTable`].
#[derive(Debug, Default)]
pub struct PortableScopeTableBuilder {
    scopes: Vec<PortableScope>,
    seen: rustc_hash::FxHashMap<*const Inner, usize>,
    next_unique_id: u32,
}

impl PortableScopeTableBuilder {
    /// Interns `scope` and its entire outer chain, returning the index of `scope`.
    pub fn intern(&mut self, scope: &Scope) -> usize {
        let ptr = scope.inner.as_ref().map_or(std::ptr::null(), Rc::as_ptr);
        if let Some(&idx) = self.seen.get(&ptr) {
            return idx;
        }
        let Some(inner) = scope.inner.as_deref() else {
            let idx = self.scopes.len();
            self.scopes.push(PortableScope {
                unique_id: 0,
                outer: None,
                index: 0,
                function: true,
                this_escaped: false,
                super_or_new_target_used: false,
                bindings: Box::default(),
            });
            self.seen.insert(ptr, idx);
            return idx;
        };
        let outer = inner.outer.as_ref().map(|parent| self.intern(parent));
        let ctr = inner.context.unique_id_ctr.get();
        self.next_unique_id = self.next_unique_id.max(ctr).max(inner.unique_id);
        let bindings = inner
            .bindings
            .borrow()
            .list
            .iter()
            .map(|b| PortableBinding {
                name: PortableScopeName::from_js_string(&b.name),
                hash: b.hash,
                index: b.index,
                flags: b.flags,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let idx = self.scopes.len();
        self.scopes.push(PortableScope {
            unique_id: inner.unique_id,
            outer,
            index: inner.index.get(),
            function: inner.function,
            this_escaped: inner.this_escaped.get(),
            super_or_new_target_used: inner.super_or_new_target_used.get(),
            bindings,
        });
        self.seen.insert(ptr, idx);
        idx
    }

    /// Finalizes the [`PortableScopeTable`].
    #[must_use]
    pub fn finish(self) -> PortableScopeTable {
        PortableScopeTable {
            scopes: self.scopes.into_boxed_slice(),
            next_unique_id: self.next_unique_id,
        }
    }
}

impl PortableScopeTable {
    /// Reconstructs all scopes in this table on the current thread, preserving
    /// their outer chain and shared [`ScopeContext`].
    #[must_use]
    pub fn instantiate(&self) -> Vec<Scope> {
        let context = Rc::new(ScopeContext {
            unique_id_ctr: Cell::new(self.next_unique_id),
        });
        let mut out: Vec<Scope> = Vec::with_capacity(self.scopes.len());
        for entry in &self.scopes {
            let outer = entry.outer.map(|idx| out[idx].clone());
            let mut bindings = Bindings::default();
            bindings.list.reserve(entry.bindings.len());
            for b in &entry.bindings {
                bindings.push(Binding {
                    name: b.name.to_js_string(),
                    hash: b.hash,
                    index: b.index,
                    flags: b.flags,
                });
            }
            out.push(Scope {
                inner: Some(Rc::new(Inner {
                    unique_id: entry.unique_id,
                    outer,
                    index: Cell::new(entry.index),
                    bindings: RefCell::new(bindings),
                    function: entry.function,
                    this_escaped: Cell::new(entry.this_escaped),
                    super_or_new_target_used: Cell::new(entry.super_or_new_target_used),
                    context: Rc::clone(&context),
                })),
            });
        }
        out
    }
}

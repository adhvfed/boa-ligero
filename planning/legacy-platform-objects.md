# Legacy platform objects

Embedders such as a browser need objects with their own indexed and named properties, like a
`NodeList` (`list[0]`) or `dataset` (`element.dataset.name`). Web IDL calls them
[legacy platform objects](https://webidl.spec.whatwg.org/#js-legacy-platform-objects). This
document is the design of the public API and the audit of every engine path that could answer
for such an object without calling its internal methods.

## What the spec asks (checked against the current text)

The object keeps the ordinary [[Get]], [[HasProperty]], [[GetPrototypeOf]], [[SetPrototypeOf]],
and [[IsExtensible]]. Six internal methods change:

| Method | Behaviour |
|---|---|
| [[GetOwnProperty]] | Supported index: data property, writable only with an indexed setter, enumerable, configurable. Else the visible named property (writable only with a named setter, enumerable unless `LegacyUnenumerableNamedProperties`, configurable). Else the ordinary own property. |
| [[DefineOwnProperty]] | Index: refuse unless a data descriptor and an indexed setter exist, then call the setter. Name: setter or refusal, with the `LegacyOverrideBuiltIns` and own-property rules. Else ordinary. |
| [[Set]] | When the receiver is the object itself: indexed setter for an index, named setter for a string. Else `OrdinarySetWithOwnDescriptor` with `LegacyPlatformObjectGetOwnProperty(O, P, true)`, which skips named properties. |
| [[Delete]] | Index: true when unsupported, else false. Visible name: the named deleter, or false. Else ordinary. |
| [[PreventExtensions]] | Always false. |
| [[OwnPropertyKeys]] | Supported indices, then visible supported names, then own strings, then own symbols. |

Named property visibility: a name is visible when it is supported, the object has no own
property of that name and, without `LegacyOverrideBuiltIns`, no object on the prototype chain
has one either.

### Not provided (left to the embedder or out of scope)

- `[Global]` interfaces, named properties objects, WindowProxy. `Window` is not supported.
- Value conversion for setters (`DOMString`, `unsigned long`). The embedder's function gets the `JsValue`.
- The difference between "creating" and "existing" setter calls. The setter sees the index or name and decides.
- `[CEReactions]` and every other effect of an operation. Setters may run script.
- Unforgeable own properties. The embedder defines them on the object. The type only lists their names.
- A call behaviour for `[[IsHTMLDDA]]` objects such as `document.all("x")`.
- Web IDL has no indexed deleter, so there is none. [[Delete]] of an index follows the spec.
- Realm handling: a hook runs in the current realm of the context, as any native function does.

## Public API

An embedder declares a `PlatformObjectType` with `const fn` builders and returns it from
`JsData::platform_object_type`. The `InternalObjectMethods` table stays private. A type is
`Copy`, so an interface that inherits operations starts from its parent's type and replaces a
function. The builder panics at compile time (the type is a `static`) for combinations Web IDL
forbids: a setter without a getter, a named option without a named getter.

Hooks are plain functions. They get the object (`&JsObject`), not a borrow of its data, so the
embedder borrows the data inside the hook and can drop the borrow before it runs script.

## State of an object that has a type

- The vtable has `property_reads` "none", "named keys" or "all keys" (it replaces `ordinary_property_reads`).
  A type has "named keys" when its reads of a string or symbol key that is not an index behave as on an
  ordinary object. This is what keeps the inline caches of methods and accessors on the prototype working.
  A type with only indexed properties has it, and so does a type with named properties but without
  `LegacyOverrideBuiltIns`. With that flag a type has "none", until the embedder claims that it has no names.
  The baseline JIT, the optimizing tier and every interpreter fast path read it from the vtable of the object.
- An object that supports indexed properties never has own indexed data: [[DefineOwnProperty]]
  refuses every index. Fast paths that look at own indexed storage find nothing and leave
  for the generic path, which calls the hook.

## Every path that reads, writes, defines, deletes or lists without the internal methods

Legend: **full** means `uses_ordinary_property_reads()` (every key). **named** means the new
`uses_ordinary_named_reads()` (string and symbol keys that are not indices).

### Reads

| Path | Guard today | Decision |
|---|---|---|
| `get_by_name` / `try_read_by_name` (inline cache read of `o.x`) | full on receiver | **named**. Keys here are not indices: the index-like name has no cache entries because `read_data` finds only shape slots, and the slow path builds `PropertyKey` which becomes an index and goes to [[Get]]. |
| `read_data_through_chain`, `read_uncached_data` | full on every holder | **named**. The key is never an index (returns `None` for one). Holders on the chain follow the same rule. |
| `set_second_prototype`, `read_second_prototype` | full on both prototypes at fill | **named** at fill. Reads rely on shapes. The shape of the receiver fixes its prototype object, and the prototype's shape fixes the layout. |
| `native_inherited_slots` (JIT inherited data) | full on prototype | **named**. |
| `get_by_value`, first branch (`element_ic` + own element) | shape only | Safe unchanged: an object with indexed support has no own elements. A type without indexed support but with names may have own elements, and an own element is what the ordinary lookup finds first. A miss falls to the general path. |
| `get_by_value`, general `PropertyKey::Index` branch | full | Unchanged for ordinary objects. New branch before it for an object with an indexed getter: call the getter directly. |
| `JsObject::try_get` index shortcut | full | Unchanged (full is false). The `__try_get__` entry handles the index directly. |
| `length_of_array_like` direct `length` read | full | Unchanged. |
| `create_list_from_array_like` dense copy | full | Unchanged. |
| `Array.prototype.includes` and `indexOf` scan of own data | full | Unchanged. |
| `array/leaves.rs` `chain_has_no_elements` | full on prototypes | Unchanged. A legacy object as prototype of an array counts as "may supply elements". |
| `Object.prototype.hasOwnProperty` leaf | full | Unchanged (the key can be an index or a name). |
| `call_operands` `read_named`, `forward_calls` (`prepare`, `Node::Property`) | full | **named**. The names come from inline caches. |
| `short_methods` receiver check and `Step::Read` | full | **named** for reads. The `Step::Index` read requires `is_array`. |
| `register_blocks` `ReadNamed` | full | **named**. `ReadIndexed` requires `is_array`. |
| `pure_reader` `evaluate_reader` | full | **named** (reads named properties by cache). The indexed reader requires `is_array`. |
| `get/name.rs` global read, `short_methods` and `forward_calls` global reads, JIT `global_slot` | full on the global object | Unchanged. The global object is ordinary. |
| `prototype.rs` (constructor lookups), `internal_methods/mod.rs:1234` | full | Unchanged. |
| Baseline JIT own and inherited slot loads (`ordinary_reads`) | loads `ordinary_property_reads` from the vtable | Loads `ordinary_named_reads`. All its sites read named properties from cache entries. |
| Optimizing tier `read` helper | full | **named**. |
| Element loads in both JIT tiers (`DenseElement` exits) | shape + bounds | Safe: empty indexed storage fails the bounds check and leaves for the interpreter. |
| `value/display` (console output) | direct own property read | Unchanged. It prints stored own properties only. |

### Writes, definitions, deletes

| Path | Guard | Decision |
|---|---|---|
| `try_write_by_name`, `set_by_name` cache fill | `uses_ordinary_named_writes` (vtable function addresses) | Unchanged. The type replaces `__set__`, `__get_own_property__` and `__define_own_property__`, so the check is false. |
| `write.rs` prototype guards | `uses_ordinary_set_lookup` | Unchanged and false for a legacy prototype. |
| `SetPropertyByValue` fast path | `is_array()` | Unchanged. |
| Optimizing tier `write` helper, `unshadowed_index` | `uses_ordinary_named_writes`, `uses_ordinary_set_lookup` | Unchanged. |
| `define/own_property.rs` | `uses_ordinary_named_writes` | Unchanged. |
| `delete` opcodes, `Object.defineProperty`, `Reflect`, `Object.assign`, spread, `for...in`, `Object.keys`, `JSON.stringify`, `Object.freeze` | call the internal methods | Work through the six methods. `Object.freeze` throws because [[PreventExtensions]] fails. |
| `Proxy` with a legacy target | calls the target's internal methods | Works. |
| `IsHTMLDDA` checks (`typeof`, `==`, `ToBoolean`, JIT `equal`) | `is::<IsHTMLDDA>()` | Step 4 replaces the type check with a vtable flag. |

### Embedder calls that run script

- Every call of a hook counts as one nested native call (`enter_native_nesting`), because the
  hook may call back into script and a page could build an unbounded chain through it.
- Inline caches, shapes and borrows from before a call are not used after it. [[Set]] and
  [[DefineOwnProperty]] read the prototype and the descriptors again after a hook ran.
- Values handed to a hook stay in locals of the caller, so they stay alive through a collection.

## Named properties (steps 3 and 5)

A name can appear with no JavaScript write and no shape change, so a cache must never answer
for a name that could be there.

- **Without `LegacyOverrideBuiltIns`** (Storage, HTMLCollection): a property of the object or of its
  prototype chain wins over a name. A read that finds one is the ordinary read, and no cache
  stores a miss, because entries exist only for found slots. The type has `property_reads` "named
  keys", so the caches serve it. Index keys still go to the hook. Checked sites: every cache
  fills from a found slot and reads from a shape, and a hit at any depth hides the name.
- **With `LegacyOverrideBuiltIns`** (dataset, form, document): a name hides prototype properties.
  Own properties still win. The vtable of the type has `property_reads` "none", so no cache
  serves a read of the object. This is correct and slow.
- **The claim (step 5).** Each type of this kind has a second vtable, right after the first one, that
  differs only in `property_reads` ("named keys"). `JsObject::set_may_have_named_properties(false)`
  switches the object to it with one store, and `(true)` switches back. The guard in every
  cache, the interpreter and both JIT tiers reads `property_reads` from the vtable that the object
  points to, so it sees the switch at once and needs no new code. The default is the first vtable.
  - The claim is per object, and it costs no memory in other objects: the vtable pointer is a `Cell`.
  - A cache that checks an object only when it fills (the second-prototype entries, which
    read through an intermediate prototype) must not accept an object that has a claim. They use
    `uses_permanently_ordinary_named_reads`, which is false for every type with `LegacyOverrideBuiltIns`.
    A depth-1 entry is valid for the claim too: the first prototype's own property wins over its names.
  - Fused plans (`forward_calls`, `short_methods`, `register_blocks`, `pure_reader`, the call
    operands) read all their operands before they call anything, and they run no embedder code
    between two reads, so the claim cannot change inside one.
  - While the claim stands, `[[GetOwnProperty]]` skips the named lookup, so no read calls the
    named getter, with or without a cache. Writes, definitions, deletions and the key list
    do not change. If the embedder forgets to withdraw the claim, reads of the name return the
    prototype's property or `undefined`. Boa stays memory safe.
  - A type without `LegacyOverrideBuiltIns` has no claim. Its reads are already served by the caches.

## Step plan

1. Indexed getter and length, read-only. `get_by_value` reaches the getter through `[[Get]]`.
   `property_reads`.
2. Indexed setter.
3. Named getter, setter, deleter, names, the two flags, unforgeable names.
4. Inheritance of types (`Copy`), `html_dda`.
5. The claim "no named properties now".

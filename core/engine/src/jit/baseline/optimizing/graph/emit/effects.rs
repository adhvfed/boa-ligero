//! What a step or a loop can write, and whether it can allocate.

use super::*;

#[derive(Clone, Copy)]
enum LoopIndexedKind {
    Unseen,
    Single(crate::vm::IndexedKind),
    Mixed,
}

pub(super) enum LoopIndexMutation {
    None,
    Single(LoopIndexTarget),
    Unknown,
}

impl LoopIndexMutation {
    fn record_target(&mut self, target: LoopIndexTarget) {
        match self {
            Self::None => *self = Self::Single(target),
            Self::Single(prev) => {
                if !prev.same_target(&target) {
                    *self = Self::Unknown;
                } else if let (LoopIndexTarget::Field(prev_f), LoopIndexTarget::Field(new_f)) =
                    (prev, target)
                    && prev_f.snapshot.is_none()
                {
                    prev_f.snapshot = new_f.snapshot;
                }
            }
            Self::Unknown => {}
        }
    }

    fn record_unknown(&mut self) {
        *self = Self::Unknown;
    }
}

fn written_properties_mutates_index(written: &WrittenProperties) -> bool {
    match written {
        WrittenProperties::All => true,
        WrittenProperties::Names(names) => names.iter().any(|k| {
            *k == StaticJsStrings::LENGTH
                || matches!(PropertyKey::from(k.clone()), PropertyKey::Index(_))
        }),
    }
}

impl Emitter<'_, '_> {
    pub(super) fn clobbered_masks_for_written(
        &self,
        written_globals: &WrittenGlobals,
        written_properties: &WrittenProperties,
    ) -> KnownValidMasks {
        let mut const_global = match written_globals {
            WrittenGlobals::All => u64::MAX,
            WrittenGlobals::Slots(slots) => {
                let mut mask = 0u64;
                for slot in slots {
                    if let Some(&bits) = self.const_global_by_object_slot.get(slot) {
                        mask |= bits;
                    }
                }
                mask
            }
        };
        const_global |= match written_properties {
            WrittenProperties::All => self.const_global_shared_mask,
            WrittenProperties::Names(names) => {
                Self::mask_for_written_names(&self.const_global_by_name, names)
                    & self.const_global_shared_mask
            }
        };
        let mut inherited = match written_properties {
            WrittenProperties::All => u64::MAX,
            WrittenProperties::Names(names) => {
                Self::mask_for_written_names(&self.inherited_by_name, names)
            }
        };
        match written_globals {
            WrittenGlobals::All => inherited = u64::MAX,
            WrittenGlobals::Slots(slots) => {
                for slot in slots {
                    if let Some(&bits) = self.inherited_by_object_slot.get(slot) {
                        inherited |= bits;
                    }
                }
            }
        }
        let instanceof = if written_properties.contains(&PROTOTYPE) {
            u64::MAX
        } else {
            0
        };
        let mut vconstruct = match written_properties {
            WrittenProperties::All => u64::MAX,
            WrittenProperties::Names(names) => {
                Self::mask_for_written_names(&self.vconstruct_by_name, names)
            }
        };
        match written_globals {
            WrittenGlobals::All => vconstruct = u64::MAX,
            WrittenGlobals::Slots(slots) => {
                for slot in slots {
                    if let Some(&bits) = self.vconstruct_by_object_slot.get(slot) {
                        vconstruct |= bits;
                    }
                }
            }
        }
        let array_proto_clean = match written_properties {
            WrittenProperties::All => true,
            WrittenProperties::Names(names) => {
                names.contains(&PROTOTYPE)
                    || names
                        .iter()
                        .any(|n| matches!(PropertyKey::from(n.clone()), PropertyKey::Index(_)))
            }
        } || matches!(written_globals, WrittenGlobals::All);
        KnownValidMasks {
            const_global,
            inherited,
            instanceof,
            vconstruct,
            realm_poison_clear: false,
            array_proto_clean,
        }
    }

    pub(super) fn step_clobbered_masks(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        op: &Operation,
        loop_sites: &FxHashMap<u32, &super::super::super::loops::Site>,
    ) -> KnownValidMasks {
        if loop_sites.contains_key(&op.pc) {
            return KnownValidMasks::ALL;
        }
        match op.step {
            Step::This(_)
            | Step::Argument(..)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::Load(..)
            | Step::Length(..)
            | Step::GetPrivate(..)
            | Step::SetPrivate(..)
            | Step::InPrivate(..)
            | Step::EmptyObject(_)
            | Step::NewArray(_)
            | Step::NewI32Array(..)
            | Step::ConcatRange(..)
            | Step::CoerceToString(..)
            | Step::Concat3(..)
            | Step::LoadIndexed(..)
            | Step::Global(..)
            | Step::CaptureGlobalLocator(..)
            | Step::PopBinding
            | Step::Captured(..)
            | Step::StoreCaptured(..)
            | Step::CaptureCapturedLocator(..)
            | Step::GetFunction(..)
            | Step::VirtualArguments(..)
            | Step::Literal(..)
            | Step::TypeOf(_)
            | Step::Remainder(..)
            | Step::Equal(..)
            | Step::Not(_)
            | Step::Negate(_)
            | Step::Int32(..)
            | Step::CaseBranch(..)
            | Step::Primitive(_)
            | Step::Jump
            | Step::LoopIteration
            | Step::CheckReturn
            | Step::Return
            | Step::StoreCapturedGlobal(_, BindingRef::Captured { .. }) => {
                KnownValidMasks::default()
            }
            Step::InstanceOf(..) => KnownValidMasks {
                const_global: 0,
                inherited: 0,
                instanceof: u64::MAX,
                vconstruct: 0,
                realm_poison_clear: false,
                array_proto_clean: false,
            },
            Step::StoreGlobal(_, _, Some(cache)) => {
                let (const_global, vconstruct, realm_poison_clear) =
                    if let Some(access) = function.global_writable_slot(cache) {
                        (
                            self.const_global_by_object_slot
                                .get(&(access.object, access.field.index))
                                .copied()
                                .unwrap_or(0),
                            self.vconstruct_by_object_slot
                                .get(&(access.object, access.field.index))
                                .copied()
                                .unwrap_or(0),
                            false,
                        )
                    } else {
                        (u64::MAX, u64::MAX, true)
                    };
                KnownValidMasks {
                    const_global,
                    inherited: 0,
                    instanceof: 0,
                    vconstruct,
                    realm_poison_clear,
                    array_proto_clean: realm_poison_clear,
                }
            }
            Step::StoreGlobal(_, _, None) => KnownValidMasks {
                const_global: u64::MAX,
                inherited: 0,
                instanceof: 0,
                vconstruct: u64::MAX,
                realm_poison_clear: true,
                array_proto_clean: true,
            },
            Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                let (const_global, vconstruct, realm_poison_clear) =
                    if let Some(access) = function.global_writable_slot(ic_index as usize) {
                        (
                            self.const_global_by_object_slot
                                .get(&(access.object, access.field.index))
                                .copied()
                                .unwrap_or(0),
                            self.vconstruct_by_object_slot
                                .get(&(access.object, access.field.index))
                                .copied()
                                .unwrap_or(0),
                            false,
                        )
                    } else {
                        (u64::MAX, u64::MAX, true)
                    };
                KnownValidMasks {
                    const_global,
                    inherited: 0,
                    instanceof: 0,
                    vconstruct,
                    realm_poison_clear,
                    array_proto_clean: realm_poison_clear,
                }
            }
            Step::Store(_, _, index) => {
                if self.allow_speculate_ic
                    && is_speculative_store_ic(&self.ic_fallback_sites, function, op.pc, index)
                    && function.code().ic[index]
                        .native_write_transitions()
                        .is_empty()
                {
                    let name = &function.code().ic[index].name;
                    KnownValidMasks {
                        const_global: self.const_global_by_name.get(name).copied().unwrap_or(0)
                            & self.const_global_shared_mask,
                        inherited: self.inherited_by_name.get(name).copied().unwrap_or(0),
                        instanceof: if *name == PROTOTYPE { u64::MAX } else { 0 },
                        vconstruct: self.vconstruct_by_name.get(name).copied().unwrap_or(0),
                        realm_poison_clear: false,
                        array_proto_clean: *name == PROTOTYPE
                            || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_)),
                    }
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::StoreIndexed(..) => KnownValidMasks {
                const_global: Self::mask_for_indexed_write(&self.const_global_by_name)
                    & self.const_global_shared_mask,
                inherited: Self::mask_for_indexed_write(&self.inherited_by_name),
                instanceof: 0,
                vconstruct: Self::mask_for_indexed_write(&self.vconstruct_by_name),
                realm_poison_clear: false,
                array_proto_clean: true,
            },
            Step::Call(_) => {
                if let Some(site) = selected.calls.get(&op.pc) {
                    if site.boundary {
                        return KnownValidMasks::ALL;
                    }
                    let mut clobbered = KnownValidMasks::default();
                    for target in &site.targets {
                        let target_clobber = match target {
                            Call::Inline(_, callee_sel) => {
                                if callee_sel.preserves_shapes {
                                    self.clobbered_masks_for_written(
                                        &callee_sel.written_globals,
                                        &callee_sel.written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::SelfRecursive(..) => {
                                if self.self_preserves_shapes {
                                    self.clobbered_masks_for_written(
                                        &self.self_written_globals,
                                        &self.self_written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::Native(_, _, _, shape_target, _) => {
                                if let Some(st) = shape_target {
                                    self.clobbered_masks_for_written(
                                        &st.written_globals,
                                        &st.written_properties,
                                    )
                                } else {
                                    KnownValidMasks::ALL
                                }
                            }
                            Call::NativeVmFrame(..) => KnownValidMasks::ALL,
                        };
                        clobbered = clobbered.union(target_clobber);
                    }
                    clobbered
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                        KnownValidMasks {
                            const_global: Self::mask_for_indexed_write(&self.const_global_by_name)
                                & self.const_global_shared_mask,
                            inherited: Self::mask_for_indexed_write(&self.inherited_by_name),
                            instanceof: 0,
                            vconstruct: Self::mask_for_indexed_write(&self.vconstruct_by_name),
                            realm_poison_clear: false,
                            array_proto_clean: false,
                        }
                    } else {
                        KnownValidMasks::default()
                    }
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::Construct(_) => {
                if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                    && let Call::Inline(_, callee_sel) = &site.target
                    && callee_sel.preserves_shapes
                {
                    self.clobbered_masks_for_written(
                        &callee_sel.written_globals,
                        &callee_sel.written_properties,
                    )
                } else {
                    KnownValidMasks::ALL
                }
            }
            Step::DefineOwnProperty(..) if function.plan.literal_slots.contains_key(&op.pc) => {
                KnownValidMasks::default()
            }
            Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. })
            | Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::PutLexical(..)
            | Step::DefInitVar(..)
            | Step::DefVar(_)
            | Step::Interpret => KnownValidMasks::ALL,
        }
    }

    fn callee_only_mutates_virtual_arrays(
        callee: &Function,
        callee_sel: &Selected,
        op_index: usize,
        first: usize,
        argc: usize,
        frame: &Frame<'_>,
    ) -> bool {
        let opaque = plan_opaque_pcs(callee, callee_sel);
        if !opaque.is_empty() || callee_sel.materializes {
            return false;
        }
        let c_classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
        let mut c_va_classes: FxHashSet<u32> = FxHashSet::default();
        let mut c_vobj_da: FxHashMap<u32, PropertyKey> = FxHashMap::default();
        for input_idx in 0..(argc + 2) {
            if input_idx == 1 {
                continue;
            }
            let caller_cls = frame.classes.operand(op_index, first + input_idx);
            if frame.virtual_array_of(caller_cls).is_some() {
                c_va_classes.insert(ValueClasses::input(input_idx));
            } else if let Some(vobj) = frame.virtual_of(caller_cls)
                && let Some(ref da) = vobj.deferred_array
            {
                c_vobj_da.insert(ValueClasses::input(input_idx), da.key.clone());
            }
        }
        if c_va_classes.is_empty() && c_vobj_da.is_empty() {
            return false;
        }
        for (idx, op) in callee.plan.operations.iter().enumerate() {
            if let Step::Load(_, src, ic_index) = op.step {
                let src_cls = c_classes.register(idx, src);
                if let Some(key) = c_vobj_da.get(&src_cls)
                    && PropertyKey::from(callee.code().ic[ic_index].name.clone()) == *key
                {
                    let dst = c_classes.result(idx, 0);
                    if dst != 0 {
                        c_va_classes.insert(dst);
                    }
                }
            }
        }
        for (idx, op) in callee.plan.operations.iter().enumerate() {
            match op.step {
                Step::This(_)
                | Step::Argument(..)
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Push(_)
                | Step::Pop(_)
                | Step::Load(..)
                | Step::Length(..)
                | Step::Primitive(_)
                | Step::Jump
                | Step::LoopIteration
                | Step::CheckReturn
                | Step::Return => {}
                Step::StoreIndexed(obj, ..) => {
                    if !c_va_classes.contains(&c_classes.register(idx, obj)) {
                        return false;
                    }
                }
                Step::Call(c_argc) => {
                    let Some((_, Intrinsic::ArrayPush | Intrinsic::ArrayPop)) =
                        callee_sel.intrinsics.get(&op.pc)
                    else {
                        return false;
                    };
                    let recv = c_classes.operand(idx, op.depth - c_argc - 2);
                    if !c_va_classes.contains(&recv) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn class_invariant_in_loop(classes: &ValueClasses, visited: &[bool], cls: u32) -> bool {
        match classes.origin(cls) {
            Some(ClassOrigin::Input(_)) => true,
            Some(ClassOrigin::Result(def_idx) | ClassOrigin::Merge(def_idx)) => !visited[def_idx],
            None => false,
        }
    }

    fn callee_single_array_mutator(
        callee: &Function,
        callee_sel: &Selected,
        op_index: usize,
        first: usize,
        argc: usize,
        frame: &Frame<'_>,
    ) -> Option<LoopIndexTarget> {
        let opaque = plan_opaque_pcs(callee, callee_sel);
        if !opaque.is_empty()
            || callee_sel.materializes
            || !callee_sel.preserves_shapes
            || !callee_sel.written_globals.is_empty()
        {
            return None;
        }
        let c_classes = callee.plan.value_classes(callee.key.arguments + 2, &opaque);
        let mut c_field_origins: FxHashMap<u32, (usize, JsString, Option<NativeOwnSnapshot>)> =
            FxHashMap::default();
        for (idx, op) in callee.plan.operations.iter().enumerate() {
            if let Step::Load(_, src, ic_index) = op.step {
                let src_cls = c_classes.register(idx, src);
                if let Some(ClassOrigin::Input(input_idx)) = c_classes.origin(src_cls)
                    && input_idx != 1
                    && input_idx < argc + 2
                {
                    let dst = c_classes.result(idx, 0);
                    if dst != 0 {
                        let ic = &callee.code().ic[ic_index];
                        let snaps = ic.native_own_snapshots();
                        let snapshot = (snaps.len() == 1
                            && snaps[0].is_ordinary_named_reads()
                            && snaps[0].exact_shape().is_some())
                        .then(|| snaps[0].clone());
                        c_field_origins.insert(dst, (input_idx, ic.name.clone(), snapshot));
                    }
                }
            }
        }
        let mut found: Option<LoopIndexTarget> = None;
        for (idx, op) in callee.plan.operations.iter().enumerate() {
            let recv_cls = match op.step {
                Step::This(_)
                | Step::Argument(..)
                | Step::Accumulator(_)
                | Step::FromAccumulator(_)
                | Step::Push(_)
                | Step::Pop(_)
                | Step::Load(..)
                | Step::Length(..)
                | Step::Primitive(_)
                | Step::Jump
                | Step::LoopIteration
                | Step::CheckReturn
                | Step::Return => continue,
                Step::StoreIndexed(obj, ..) => c_classes.register(idx, obj),
                Step::Call(c_argc) => {
                    let Some((_, Intrinsic::ArrayPush | Intrinsic::ArrayPop)) =
                        callee_sel.intrinsics.get(&op.pc)
                    else {
                        return None;
                    };
                    c_classes.operand(idx, op.depth - c_argc - 2)
                }
                _ => return None,
            };
            let cand = if let Some(ClassOrigin::Input(input_idx)) = c_classes.origin(recv_cls)
                && input_idx != 1
                && input_idx < argc + 2
            {
                let caller_cls = frame.classes.operand(op_index, first + input_idx);
                if caller_cls == 0 {
                    return None;
                }
                LoopIndexTarget::Direct(caller_cls)
            } else if let Some((input_idx, prop, snapshot)) = c_field_origins.get(&recv_cls) {
                let caller_cls = frame.classes.operand(op_index, first + *input_idx);
                if caller_cls == 0 {
                    return None;
                }
                LoopIndexTarget::Field(Box::new(LoopIndexField {
                    container_class: caller_cls,
                    prop: prop.clone(),
                    snapshot: snapshot.clone(),
                }))
            } else {
                return None;
            };
            if let Some(prev) = &found {
                if !prev.same_target(&cand) {
                    return None;
                }
            } else {
                found = Some(cand);
            }
        }
        found
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_loop_slot_mutation(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        frame: &Frame<'_>,
        op_index: usize,
        op: &Operation,
        loop_sites: &FxHashMap<u32, &super::super::super::loops::Site>,
        mutated: &mut SlotCacheMutation,
        clobbers_shapes: &mut bool,
        index_mut: &mut LoopIndexMutation,
    ) {
        if matches!(mutated, SlotCacheMutation::All) {
            *clobbers_shapes = true;
            index_mut.record_unknown();
            return;
        }
        if loop_sites.contains_key(&op.pc) {
            mutated.record_all();
            *clobbers_shapes = true;
            index_mut.record_unknown();
            return;
        }
        match op.step {
            Step::This(_)
            | Step::Argument(..)
            | Step::Accumulator(_)
            | Step::FromAccumulator(_)
            | Step::Push(_)
            | Step::Pop(_)
            | Step::Load(..)
            | Step::Length(..)
            | Step::GetPrivate(..)
            | Step::SetPrivate(..)
            | Step::InPrivate(..)
            | Step::EmptyObject(_)
            | Step::NewArray(_)
            | Step::NewI32Array(..)
            | Step::ConcatRange(..)
            | Step::CoerceToString(..)
            | Step::Concat3(..)
            | Step::LoadIndexed(..)
            | Step::Global(..)
            | Step::CaptureGlobalLocator(..)
            | Step::PopBinding
            | Step::Captured(..)
            | Step::StoreCaptured(..)
            | Step::CaptureCapturedLocator(..)
            | Step::GetFunction(..)
            | Step::VirtualArguments(..)
            | Step::Literal(..)
            | Step::TypeOf(_)
            | Step::InstanceOf(..)
            | Step::Remainder(..)
            | Step::Equal(..)
            | Step::Not(_)
            | Step::Negate(_)
            | Step::Int32(..)
            | Step::CaseBranch(..)
            | Step::Primitive(_)
            | Step::Jump
            | Step::LoopIteration
            | Step::CheckReturn
            | Step::Return
            | Step::StoreCapturedGlobal(_, BindingRef::Captured { .. }) => {}
            Step::Store(_, _, index) => {
                if self.allow_speculate_ic
                    && is_speculative_store_ic(&self.ic_fallback_sites, function, op.pc, index)
                {
                    let name = &function.code().ic[index].name;
                    mutated.record_key(name);
                    if *name == StaticJsStrings::LENGTH
                        || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_))
                    {
                        index_mut.record_unknown();
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                    index_mut.record_unknown();
                }
            }
            Step::StoreIndexed(obj, ..) => {
                let obj_cls = frame.classes.register(op_index, obj);
                if frame.virtual_array_of(obj_cls).is_none() {
                    mutated.record_index_or_length();
                    if obj_cls != 0 {
                        index_mut.record_target(LoopIndexTarget::Direct(obj_cls));
                    } else {
                        index_mut.record_unknown();
                    }
                }
            }
            Step::StoreGlobal(_, _, Some(cache)) => {
                if self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, op.pc))
                    && function.global_writable_slot(cache).is_some()
                {
                    let name = &function.code().ic[cache].name;
                    mutated.record_key(name);
                    if *name == StaticJsStrings::LENGTH
                        || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_))
                    {
                        index_mut.record_unknown();
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                    index_mut.record_unknown();
                }
            }
            Step::StoreCapturedGlobal(_, BindingRef::Global { ic_index }) => {
                let ic_index = ic_index as usize;
                if self.allow_speculate_ic
                    && !self
                        .ic_fallback_sites
                        .contains(&(function.code().debug_id, op.pc))
                    && function.global_writable_slot(ic_index).is_some()
                {
                    let name = &function.code().ic[ic_index].name;
                    mutated.record_key(name);
                    if *name == StaticJsStrings::LENGTH
                        || matches!(PropertyKey::from(name.clone()), PropertyKey::Index(_))
                    {
                        index_mut.record_unknown();
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                    index_mut.record_unknown();
                }
            }
            Step::Call(argc) => {
                let first = op.depth - argc - 2;
                if let Some(site) = selected.calls.get(&op.pc) {
                    if site.boundary || site.targets.is_empty() {
                        mutated.record_all();
                        *clobbers_shapes = true;
                        index_mut.record_unknown();
                        return;
                    }
                    for target in &site.targets {
                        match target {
                            Call::Inline(callee, callee_sel)
                                if callee_sel.preserves_shapes
                                    && callee_sel.written_globals.is_empty() =>
                            {
                                if site.fn_call.is_none()
                                    && Self::callee_only_mutates_virtual_arrays(
                                        callee, callee_sel, op_index, first, argc, frame,
                                    )
                                {
                                    // Only mutates scratch-backed virtual arrays; no heap alias.
                                } else {
                                    mutated
                                        .record_written_properties(&callee_sel.written_properties);
                                    if written_properties_mutates_index(
                                        &callee_sel.written_properties,
                                    ) {
                                        if site.fn_call.is_none()
                                            && let Some(t) = Self::callee_single_array_mutator(
                                                callee, callee_sel, op_index, first, argc, frame,
                                            )
                                        {
                                            index_mut.record_target(t);
                                        } else {
                                            index_mut.record_unknown();
                                        }
                                    }
                                }
                            }
                            Call::SelfRecursive(..)
                                if !self.self_materializes
                                    && self.self_preserves_shapes
                                    && self.self_written_globals.is_empty() =>
                            {
                                mutated.record_written_properties(&self.self_written_properties);
                                if written_properties_mutates_index(&self.self_written_properties) {
                                    index_mut.record_unknown();
                                }
                            }
                            Call::Native(_, _, _, Some(st), _) if st.written_globals.is_empty() => {
                                mutated.record_written_properties(&st.written_properties);
                                if written_properties_mutates_index(&st.written_properties) {
                                    index_mut.record_unknown();
                                }
                            }
                            _ => {
                                mutated.record_all();
                                *clobbers_shapes = true;
                                index_mut.record_unknown();
                                return;
                            }
                        }
                    }
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    if matches!(kind, Intrinsic::ArrayPush | Intrinsic::ArrayPop) {
                        let recv_cls = frame.classes.operand(op_index, first);
                        if frame.virtual_array_of(recv_cls).is_none() {
                            mutated.record_index_or_length();
                            if recv_cls != 0 {
                                index_mut.record_target(LoopIndexTarget::Direct(recv_cls));
                            } else {
                                index_mut.record_unknown();
                            }
                        }
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                    index_mut.record_unknown();
                }
            }
            Step::Construct(_) => {
                if let Some(ConstructSite::Ordinary(site)) = selected.constructs.get(&op.pc)
                    && let Call::Inline(_, callee_sel) = &site.target
                    && callee_sel.preserves_shapes
                    && callee_sel.written_globals.is_empty()
                {
                    mutated.record_written_properties(&callee_sel.written_properties);
                    if written_properties_mutates_index(&callee_sel.written_properties) {
                        index_mut.record_unknown();
                    }
                } else {
                    mutated.record_all();
                    *clobbers_shapes = true;
                    index_mut.record_unknown();
                }
            }
            Step::DefineOwnProperty(..) if function.plan.literal_slots.contains_key(&op.pc) => {}
            Step::StoreGlobal(_, _, None)
            | Step::StoreCapturedGlobal(_, BindingRef::Declarative { .. })
            | Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::PutLexical(..)
            | Step::DefInitVar(..)
            | Step::DefVar(_)
            | Step::Interpret => {
                mutated.record_all();
                *clobbers_shapes = true;
                index_mut.record_unknown();
            }
        }
    }

    pub(super) fn step_may_allocate_gc(
        selected: &Selected,
        op: &Operation,
        loop_sites: &FxHashMap<u32, &super::super::super::loops::Site>,
    ) -> bool {
        if loop_sites.contains_key(&op.pc) {
            return true;
        }
        match op.step {
            Step::VirtualArguments(..)
            | Step::Primitive(Primitive::Binary(_, _, _, Binary::Add))
            | Step::StoreIndexed(..)
            | Step::StoreGlobal(..)
            | Step::StoreCapturedGlobal(..)
            | Step::EmptyObject(..)
            | Step::NewArray(..)
            | Step::NewI32Array(..)
            | Step::ConcatRange(..)
            | Step::CoerceToString(..)
            | Step::Concat3(..)
            | Step::GetFunction(..)
            | Step::Construct(..)
            | Step::DefineOwnProperty(..)
            | Step::PushArray(..)
            | Step::PutLexical(..)
            | Step::DefInitVar(..)
            | Step::DefVar(..)
            | Step::Interpret => true,
            Step::This(..)
            | Step::Argument(..)
            | Step::Push(..)
            | Step::Pop(..)
            | Step::Accumulator(..)
            | Step::FromAccumulator(..)
            | Step::Load(..)
            | Step::Length(..)
            | Step::GetPrivate(..)
            | Step::SetPrivate(..)
            | Step::InPrivate(..)
            | Step::LoadIndexed(..)
            | Step::Global(..)
            | Step::CaptureGlobalLocator(..)
            | Step::Captured(..)
            | Step::CaptureCapturedLocator(..)
            | Step::StoreCaptured(..)
            | Step::PopBinding
            | Step::InstanceOf(..)
            | Step::TypeOf(..)
            | Step::Equal(..)
            | Step::Not(..)
            | Step::Negate(..)
            | Step::Int32(..)
            | Step::Remainder(..)
            | Step::CaseBranch(..)
            | Step::Jump
            | Step::LoopIteration
            | Step::CheckReturn
            | Step::Return
            | Step::Literal(..)
            | Step::Primitive(_)
            | Step::Store(..) => false,
            Step::Call(_) => {
                if let Some(site) = selected.calls.get(&op.pc) {
                    site.boundary
                        || site.targets.is_empty()
                        || site.targets.iter().any(|target| match target {
                            Call::Inline(_, callee_sel) => callee_sel.may_allocate_gc,
                            Call::Native(_, _, _, _, callee_no_gc) => !*callee_no_gc,
                            _ => true,
                        })
                } else if let Some((_, kind)) = selected.intrinsics.get(&op.pc) {
                    matches!(kind, Intrinsic::String | Intrinsic::ArrayPush)
                } else {
                    true
                }
            }
        }
    }

    fn pure_callee_reads_invariant(
        callee: &Function,
        callee_sel: &Selected,
        slot_mutated: &SlotCacheMutation,
        depth: usize,
    ) -> bool {
        if depth > 4
            || callee_sel.materializes
            || callee_sel.may_allocate_gc
            || !callee_sel.preserves_shapes
            || !callee_sel.written_properties.is_empty()
            || !callee_sel.written_globals.is_empty()
        {
            return false;
        }
        for op in &callee.plan.operations {
            match op.step {
                Step::This(..)
                | Step::Argument(..)
                | Step::Push(..)
                | Step::Pop(..)
                | Step::Accumulator(..)
                | Step::FromAccumulator(..)
                | Step::Length(..)
                | Step::Equal(..)
                | Step::Not(..)
                | Step::Negate(..)
                | Step::Int32(..)
                | Step::Jump
                | Step::LoopIteration
                | Step::CheckReturn
                | Step::Return
                | Step::Primitive(
                    Primitive::Constant(..)
                    | Primitive::Move(..)
                    | Primitive::Binary(..)
                    | Primitive::BooleanBranch(..)
                    | Primitive::NullishBranch(..)
                    | Primitive::IntegerBranch(..),
                ) => {}
                Step::Load(_, _, ic_index) => {
                    if slot_mutated.mutates_key(&callee.code().ic[ic_index].name) {
                        return false;
                    }
                }
                Step::Call(_) => {
                    let Some(site) = callee_sel.calls.get(&op.pc) else {
                        return false;
                    };
                    if site.boundary || site.targets.is_empty() {
                        return false;
                    }
                    if !site.targets.iter().all(|t| {
                        matches!(
                            t,
                            Call::Inline(sub_fn, sub_sel)
                                if Self::pure_callee_reads_invariant(
                                    sub_fn,
                                    sub_sel,
                                    slot_mutated,
                                    depth + 1,
                                )
                        )
                    }) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn peel_bounded_index(
        function: &Function,
        selected: &Selected,
        frame: &Frame<'_>,
        ops: &[Operation],
        preds: &[Vec<usize>],
        visited: &[bool],
        for_entry_idx: usize,
        header_idx: usize,
        cond_idx: usize,
        b_idx: usize,
        slot_mutated: &SlotCacheMutation,
        allow_excluded_index_mut: bool,
        loop_sites: &FxHashMap<u32, &super::super::super::loops::Site>,
    ) -> Option<(
        crate::vm::opcode::RegisterOperand,
        crate::vm::opcode::RegisterOperand,
    )> {
        if (slot_mutated.has_index_or_length() && !allow_excluded_index_mut)
            || ops[header_idx].next != ops[cond_idx].pc
        {
            return None;
        }
        let Step::Primitive(Primitive::Update(r_i, r_i_src, 1)) = ops[header_idx].step else {
            return None;
        };
        if u32::from(r_i) != u32::from(r_i_src) || u32::from(r_i) >= 64 {
            return None;
        }
        if !preds[header_idx].iter().all(|&p| visited[p])
            || !preds[cond_idx]
                .iter()
                .all(|&p| p == header_idx || p == for_entry_idx)
        {
            return None;
        }
        let r_i_num = u32::from(r_i);
        let Step::Primitive(Primitive::IntegerBranch(lhs, rhs, cc)) = ops[b_idx].step else {
            return None;
        };
        if !frame.reg_type(b_idx, lhs).is_int32() || !frame.reg_type(b_idx, rhs).is_int32() {
            return None;
        }
        let bound_reg = if cc == IntCC::SignedGreaterThanOrEqual && u32::from(lhs) == r_i_num {
            rhs
        } else if cc == IntCC::SignedLessThanOrEqual && u32::from(rhs) == r_i_num {
            lhs
        } else {
            return None;
        };
        let bound_num = u32::from(bound_reg);
        if bound_num >= 64 || bound_num == r_i_num {
            return None;
        }
        let i_bit = 1_u64 << r_i_num;
        let bound_bit = 1_u64 << bound_num;
        let mut body_written_regs = 0_u64;
        for (idx, &in_loop) in visited.iter().enumerate() {
            if !in_loop {
                continue;
            }
            if loop_sites.contains_key(&ops[idx].pc) {
                return None;
            }
            if idx != header_idx && (ops[idx].writes & i_bit) != 0 {
                return None;
            }
            if !(idx >= cond_idx && idx < b_idx) {
                body_written_regs |= ops[idx].writes;
            }
        }
        // Verify every instruction in `cond_idx..b_idx` reads only loop-invariant
        // registers, properties, and lengths (never values written in the body).
        let mut cond_defined = 0_u64;
        for op in &ops[cond_idx..b_idx] {
            if (op.reads & !cond_defined & body_written_regs) != 0 {
                return None;
            }
            match op.step {
                Step::This(..)
                | Step::Argument(..)
                | Step::Push(..)
                | Step::Pop(..)
                | Step::Accumulator(..)
                | Step::FromAccumulator(..)
                | Step::Length(..)
                | Step::Equal(..)
                | Step::Not(..)
                | Step::Negate(..)
                | Step::Int32(..)
                | Step::Primitive(
                    Primitive::Constant(..) | Primitive::Move(..) | Primitive::Binary(..),
                ) => {}
                Step::Load(_, _, ic_index) => {
                    if slot_mutated.mutates_key(&function.code().ic[ic_index].name) {
                        return None;
                    }
                }
                Step::Call(_) => {
                    let site = selected.calls.get(&op.pc)?;
                    if site.boundary || site.targets.is_empty() {
                        return None;
                    }
                    if !site.targets.iter().all(|t| {
                        matches!(
                            t,
                            Call::Inline(callee, callee_sel)
                                if Self::pure_callee_reads_invariant(
                                    callee,
                                    callee_sel,
                                    slot_mutated,
                                    0,
                                )
                        )
                    }) {
                        return None;
                    }
                }
                _ => return None,
            }
            cond_defined |= op.writes;
        }
        if (cond_defined & bound_bit) == 0 && (body_written_regs & bound_bit) != 0 {
            return None;
        }
        Some((r_i, bound_reg))
    }

    fn collect_loop_indexed_kind(
        function: &Function,
        selected: &Selected,
        visited: Option<&[bool]>,
        depth: usize,
        found: &mut LoopIndexedKind,
    ) {
        use crate::vm::IndexedKind;
        if depth > 8 || matches!(*found, LoopIndexedKind::Mixed) {
            return;
        }
        let ops = &function.plan.operations;
        for (idx, op) in ops.iter().enumerate() {
            if visited.is_some_and(|v| !v[idx]) {
                continue;
            }
            match op.step {
                Step::LoadIndexed(_, _, _, ic_index) => {
                    let kind = function
                        .code()
                        .element_ic
                        .get(ic_index)
                        .and_then(crate::vm::ElementIC::indexed_kind)
                        .filter(|k| {
                            matches!(
                                k,
                                IndexedKind::DenseElement
                                    | IndexedKind::DenseI32
                                    | IndexedKind::DenseF64
                            )
                        });
                    match (*found, kind) {
                        (LoopIndexedKind::Unseen, Some(k)) => *found = LoopIndexedKind::Single(k),
                        (LoopIndexedKind::Single(prev), Some(k)) if prev == k => {}
                        (_, None) => {}
                        _ => {
                            *found = LoopIndexedKind::Mixed;
                            return;
                        }
                    }
                }
                Step::Call(_) => {
                    if let Some(site) = selected.calls.get(&op.pc) {
                        for target in &site.targets {
                            if let Call::Inline(callee, callee_sel) = target {
                                Self::collect_loop_indexed_kind(
                                    callee,
                                    callee_sel,
                                    None,
                                    depth + 1,
                                    found,
                                );
                                if matches!(*found, LoopIndexedKind::Mixed) {
                                    return;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn compute_loop_effects(
        &self,
        function: &Gc<Function>,
        selected: &Selected,
        frame: &Frame<'_>,
        backward_targets: &FxHashSet<u32>,
        opaque: &FxHashSet<u32>,
        loop_sites: &FxHashMap<u32, &super::super::super::loops::Site>,
        has_self_tail_call: bool,
        has_vclosure_tail: bool,
        can_return: &[bool],
        virtual_edges: &FxHashMap<(usize, u32), Vec<VirtualEdgeAction>>,
        allow_peel: bool,
    ) -> (
        FxHashMap<u32, KnownValidMasks>,
        FxHashMap<u32, (SlotCacheMutation, bool, bool)>,
        FxHashMap<u32, u32>,
        FxHashMap<u32, u32>,
        FxHashMap<usize, ForLoopPeel>,
        FxHashSet<u32>,
        FxHashSet<u32>,
    ) {
        let mut masks_result = FxHashMap::default();
        let mut slots_result = FxHashMap::default();
        let mut max_pc_result = FxHashMap::default();
        let mut for_loop_entries = FxHashMap::default();
        let mut for_loop_peels = FxHashMap::default();
        let mut reducible_loops = FxHashSet::default();
        let mut no_overflow_updates = FxHashSet::default();
        if backward_targets.is_empty() {
            return (
                masks_result,
                slots_result,
                max_pc_result,
                for_loop_entries,
                for_loop_peels,
                reducible_loops,
                no_overflow_updates,
            );
        }
        let ops = &function.plan.operations;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); ops.len()];
        for (idx, op) in ops.iter().enumerate() {
            if let Some(target_pc) = op.target
                && let Ok(t_idx) = ops.binary_search_by_key(&target_pc, |o| o.pc)
            {
                preds[t_idx].push(idx);
            }
            if op.step.falls_through()
                && let Ok(n_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
            {
                preds[n_idx].push(idx);
            }
        }
        for &header_pc in backward_targets {
            if opaque.contains(&header_pc) {
                continue;
            }
            let Ok(header_idx) = ops.binary_search_by_key(&header_pc, |o| o.pc) else {
                continue;
            };
            if header_pc == 0 && (has_self_tail_call || has_vclosure_tail) {
                let clobbered = if has_vclosure_tail {
                    KnownValidMasks::ALL
                } else {
                    let mut c = KnownValidMasks::default();
                    for op in ops {
                        c = c.union(self.step_clobbered_masks(function, selected, op, loop_sites));
                    }
                    c
                };
                masks_result.insert(header_pc, clobbered);
                slots_result.insert(header_pc, (SlotCacheMutation::All, true, true));
                continue;
            }
            // Recognize canonical Boa `for (init; cond; update)` loops: an unconditional
            // `Jump -> cond_pc` immediately before `header_pc` skips `update` on the first
            // trip. When that jump is the sole edge entering the loop from `pc < header_pc`
            // and `header_pc` itself is only reached from backedges, the loop is single-entry
            // with `cond_pc` as its dominating entry.
            let for_entry_idx = header_idx.checked_sub(1).filter(|&prev_idx| {
                matches!(ops[prev_idx].step, Step::Jump)
                    && ops[prev_idx].target.is_some_and(|t| t > header_pc)
                    && preds[header_idx].iter().all(|&p| ops[p].pc >= header_pc)
            });
            let mut visited = vec![false; ops.len()];
            let mut work = Vec::new();
            visited[header_idx] = true;
            for &pred in &preds[header_idx] {
                if ops[pred].pc >= header_pc && !visited[pred] {
                    visited[pred] = true;
                    work.push(pred);
                }
            }
            let mut irreducible = false;
            let mut saw_for_entry = false;
            while let Some(idx) = work.pop() {
                if Some(idx) == for_entry_idx {
                    saw_for_entry = true;
                    continue;
                }
                if ops[idx].pc < header_pc {
                    irreducible = true;
                    break;
                }
                for &pred in &preds[idx] {
                    if Some(pred) == for_entry_idx {
                        saw_for_entry = true;
                        continue;
                    }
                    if !visited[pred] {
                        visited[pred] = true;
                        work.push(pred);
                    }
                }
            }
            if irreducible {
                masks_result.insert(header_pc, KnownValidMasks::ALL);
                slots_result.insert(header_pc, (SlotCacheMutation::All, true, true));
                continue;
            }
            let cond_idx_opt = if saw_for_entry
                && let Some(cond_pc) = for_entry_idx.and_then(|idx| ops[idx].target)
                && !opaque.contains(&cond_pc)
                && let Ok(cidx) = ops.binary_search_by_key(&cond_pc, |o| o.pc)
                && visited[cidx]
            {
                for_loop_entries.insert(header_pc, cond_pc);
                Some(cidx)
            } else {
                None
            };
            let mut clobbered = KnownValidMasks::default();
            let mut slot_mutated = SlotCacheMutation::None;
            let mut clobbers_shapes = false;
            let mut loop_index_mut = LoopIndexMutation::None;
            let mut loop_may_allocate_gc = false;
            let mut max_pc = header_pc;
            for (idx, &in_loop) in visited.iter().enumerate() {
                if in_loop {
                    max_pc = max_pc.max(ops[idx].pc);
                    clobbered = clobbered.union(
                        self.step_clobbered_masks(function, selected, &ops[idx], loop_sites),
                    );
                    self.step_loop_slot_mutation(
                        function,
                        selected,
                        frame,
                        idx,
                        &ops[idx],
                        loop_sites,
                        &mut slot_mutated,
                        &mut clobbers_shapes,
                        &mut loop_index_mut,
                    );
                    let virtual_array_no_gc = match ops[idx].step {
                        Step::Call(argc) => {
                            let first = ops[idx].depth - argc - 2;
                            if let Some((_, Intrinsic::ArrayPush | Intrinsic::ArrayPop)) =
                                selected.intrinsics.get(&ops[idx].pc)
                            {
                                frame
                                    .virtual_array_of(frame.classes.operand(idx, first))
                                    .is_some()
                            } else if let Some(site) = selected.calls.get(&ops[idx].pc)
                                && !site.boundary
                                && site.fn_call.is_none()
                                && !site.targets.is_empty()
                                && site.targets.iter().all(|t| {
                                    matches!(t, Call::Inline(callee, callee_sel)
                                    if Self::callee_only_mutates_virtual_arrays(
                                        callee, callee_sel, idx, first, argc, frame,
                                    ))
                                })
                            {
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if !virtual_array_no_gc {
                        loop_may_allocate_gc |=
                            Self::step_may_allocate_gc(selected, &ops[idx], loop_sites);
                    }
                }
            }
            if allow_peel
                && !clobbers_shapes
                && !matches!(slot_mutated, SlotCacheMutation::All)
                && let (Some(entry_idx), Some(cond_idx)) = (for_entry_idx, cond_idx_opt)
                && !backward_targets.contains(&ops[entry_idx].pc)
                && !loop_sites.contains_key(&ops[entry_idx].pc)
                && !virtual_edges.contains_key(&(entry_idx, ops[cond_idx].pc))
                && can_return[entry_idx]
            {
                // Scan a straight-line pure condition prefix starting at `cond_idx`
                // ending at a loop-exit conditional branch.
                let mut has_cacheable_read = false;
                let mut branch_idx = None;
                let limit = (cond_idx + 16).min(ops.len());
                for k in cond_idx..limit {
                    let op = &ops[k];
                    if !can_return[k]
                        || opaque.contains(&op.pc)
                        || backward_targets.contains(&op.pc)
                        || loop_sites.contains_key(&op.pc)
                        || (k > cond_idx && preds[k].len() != 1)
                        || (k > cond_idx && ops[k - 1].next != op.pc)
                    {
                        break;
                    }
                    if matches!(
                        op.step,
                        Step::Primitive(
                            Primitive::BooleanBranch(..)
                                | Primitive::NullishBranch(..)
                                | Primitive::IntegerBranch(..)
                        )
                    ) && let Some(exit_pc) = op.target
                        && !virtual_edges.contains_key(&(k, exit_pc))
                        && !virtual_edges.contains_key(&(k, op.next))
                        && let Ok(exit_idx) = ops.binary_search_by_key(&exit_pc, |o| o.pc)
                        && !visited[exit_idx]
                        && let Ok(body_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                        && visited[body_idx]
                    {
                        branch_idx = Some((k, op.next, exit_pc));
                        break;
                    }
                    if op.target.is_some()
                        || !op.step.falls_through()
                        || virtual_edges.contains_key(&(k, op.next))
                    {
                        break;
                    }
                    let pure_cond_step = match op.step {
                        Step::Load(..) | Step::Length(..) => {
                            has_cacheable_read = true;
                            true
                        }
                        Step::Call(_) => {
                            if let Some(site) = selected.calls.get(&op.pc)
                                && !site.boundary
                                && !site.targets.is_empty()
                                && site.targets.iter().all(|t| {
                                    matches!(
                                        t,
                                        Call::Inline(_, sub)
                                            if !sub.materializes
                                                && !sub.may_allocate_gc
                                                && sub.preserves_shapes
                                                && sub.written_properties.is_empty()
                                                && sub.written_globals.is_empty()
                                    )
                                })
                            {
                                has_cacheable_read = true;
                                true
                            } else {
                                false
                            }
                        }
                        Step::This(..)
                        | Step::Argument(..)
                        | Step::Push(..)
                        | Step::Pop(..)
                        | Step::Accumulator(..)
                        | Step::FromAccumulator(..)
                        | Step::Global(..)
                        | Step::Equal(..)
                        | Step::Not(..)
                        | Step::Negate(..)
                        | Step::Int32(..)
                        | Step::Primitive(
                            Primitive::Constant(..) | Primitive::Move(..) | Primitive::Binary(..),
                        ) => !Self::step_may_allocate_gc(selected, op, loop_sites),
                        _ => false,
                    };
                    if !pure_cond_step {
                        break;
                    }
                }
                if has_cacheable_read && let Some((b_idx, body_pc, exit_pc)) = branch_idx {
                    let excluded_index_mut = if !slot_mutated.has_index_or_length() {
                        None
                    } else if let LoopIndexMutation::Single(ref target) = loop_index_mut
                        && Self::class_invariant_in_loop(
                            &frame.classes,
                            &visited,
                            target.root_class(),
                        )
                        && match target {
                            LoopIndexTarget::Direct(_) => true,
                            LoopIndexTarget::Field(field) => !slot_mutated.mutates_key(&field.prop),
                        }
                    {
                        Some(target.clone())
                    } else {
                        None
                    };
                    let hoist_indexed_kind =
                        if slot_mutated.has_index_or_length() && excluded_index_mut.is_none() {
                            None
                        } else {
                            let mut found = LoopIndexedKind::Unseen;
                            Self::collect_loop_indexed_kind(
                                function,
                                selected,
                                Some(&visited),
                                0,
                                &mut found,
                            );
                            match found {
                                LoopIndexedKind::Single(k) => Some(k),
                                LoopIndexedKind::Unseen | LoopIndexedKind::Mixed => None,
                            }
                        };
                    let bounded_index = hoist_indexed_kind.and_then(|_| {
                        Self::peel_bounded_index(
                            function,
                            selected,
                            frame,
                            ops,
                            &preds,
                            &visited,
                            entry_idx,
                            header_idx,
                            cond_idx,
                            b_idx,
                            &slot_mutated,
                            excluded_index_mut.is_some(),
                            loop_sites,
                        )
                    });
                    for_loop_peels.insert(
                        entry_idx,
                        ForLoopPeel {
                            header_pc,
                            cond_idx,
                            branch_idx: b_idx,
                            body_pc,
                            exit_pc,
                            hoist_indexed_kind,
                            bounded_index,
                            excluded_index_mut,
                        },
                    );
                }
            }
            if let Some(cond_idx) = cond_idx_opt
                && !opaque.contains(&header_pc)
                && ops[header_idx].next == ops[cond_idx].pc
                && let Step::Primitive(Primitive::Update(r_i, r_i_src, delta)) =
                    ops[header_idx].step
                && u32::from(r_i) == u32::from(r_i_src)
                && (delta == 1 || delta == -1)
                && u32::from(r_i) < 64
                && preds[header_idx].iter().all(|&p| visited[p])
                && preds[cond_idx]
                    .iter()
                    .all(|&p| p == header_idx || Some(p) == for_entry_idx)
            {
                let r_i_num = u32::from(r_i);
                let reg_bit = 1_u64 << r_i_num;
                let i_invariant_in_body = visited.iter().enumerate().all(|(idx, &in_loop)| {
                    !in_loop
                        || idx == header_idx
                        || ((ops[idx].writes & reg_bit) == 0
                            && !loop_sites.contains_key(&ops[idx].pc))
                });
                if i_invariant_in_body {
                    let limit = (cond_idx + 16).min(ops.len());
                    for k in cond_idx..limit {
                        let op = &ops[k];
                        if opaque.contains(&op.pc)
                            || backward_targets.contains(&op.pc)
                            || loop_sites.contains_key(&op.pc)
                            || (k > cond_idx && preds[k].len() != 1)
                            || (k > cond_idx && ops[k - 1].next != op.pc)
                        {
                            break;
                        }
                        if let Step::Primitive(Primitive::IntegerBranch(lhs, rhs, cc)) = op.step {
                            if let Some(exit_pc) = op.target
                                && let Ok(exit_idx) = ops.binary_search_by_key(&exit_pc, |o| o.pc)
                                && !visited[exit_idx]
                                && let Ok(body_idx) = ops.binary_search_by_key(&op.next, |o| o.pc)
                                && visited[body_idx]
                                && frame.reg_type(k, lhs).is_int32()
                                && frame.reg_type(k, rhs).is_int32()
                            {
                                // `IntegerBranch(lhs, rhs, cc)` exits to `exit_pc` when `cc(lhs, rhs)`
                                // holds and enters the loop body when `!cc(lhs, rhs)` holds:
                                // - `JumpIfNotLessThan` (`cc = SignedGreaterThanOrEqual`): body has `lhs < rhs`
                                // - `JumpIfNotGreaterThan` (`cc = SignedLessThanOrEqual`): body has `lhs > rhs`
                                let bounded = (delta == 1
                                    && ((cc == IntCC::SignedGreaterThanOrEqual
                                        && u32::from(lhs) == r_i_num)
                                        || (cc == IntCC::SignedLessThanOrEqual
                                            && u32::from(rhs) == r_i_num)))
                                    || (delta == -1
                                        && ((cc == IntCC::SignedLessThanOrEqual
                                            && u32::from(lhs) == r_i_num)
                                            || (cc == IntCC::SignedGreaterThanOrEqual
                                                && u32::from(rhs) == r_i_num)));
                                if bounded {
                                    no_overflow_updates.insert(header_pc);
                                }
                            }
                            break;
                        }
                        if op.target.is_some() || !op.step.falls_through() {
                            break;
                        }
                    }
                }
            }
            reducible_loops.insert(header_pc);
            masks_result.insert(header_pc, clobbered);
            slots_result.insert(
                header_pc,
                (slot_mutated, clobbers_shapes, loop_may_allocate_gc),
            );
            max_pc_result.insert(header_pc, max_pc);
        }
        (
            masks_result,
            slots_result,
            max_pc_result,
            for_loop_entries,
            for_loop_peels,
            reducible_loops,
            no_overflow_updates,
        )
    }

    pub(super) fn copy_receiver_facts(&mut self, src: ReceiverFacts, dst: ReceiverFacts) {
        let shape = self.builder.use_var(src.shape);
        let data = self.builder.use_var(src.data);
        self.builder.def_var(dst.shape, shape);
        self.builder.def_var(dst.data, data);
        if let Some(dst_write) = dst.write_shape {
            let write = if let Some(src_write) = src.write_shape {
                self.builder.use_var(src_write)
            } else {
                self.word(0)
            };
            self.builder.def_var(dst_write, write);
        }
    }
}

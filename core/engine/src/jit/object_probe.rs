use std::cell::RefCell;
use rustc_hash::FxHashMap;
use crate::vm::{CodeBlock, Opcode};

#[derive(Default)]
struct Counts {
    names: FxHashMap<u64, String>,
    counts: FxHashMap<(u64, &'static str, u32, Option<u8>), u64>,
}

impl Drop for Counts {
    fn drop(&mut self) {
        for (&(id, event, pc, op), count) in &self.counts {
            eprintln!("JITOBJ\t{id}\t{}\t{event}\t{pc}\t{op:?}\t{count}", self.names[&id], op=op.map(Opcode::decode));
        }
    }
}

thread_local! {
    static COUNT: RefCell<Counts> = RefCell::default();
}

pub(crate) fn note(code: &CodeBlock, event: &'static str, pc: u32) {
    COUNT.with_borrow_mut(|counts| {
        let id = code.debug_id;
        counts.names.entry(id).or_insert_with(|| code.name().to_std_string_escaped());
        let op = matches!(event, "exit" | "exit-call" | "unsupported" | "call-site-cap").then(|| {
            code.bytecode.canonical_bytes().get(pc as usize).copied()
        }).flatten();
        *counts.counts.entry((id, event, pc, op)).or_default() += 1;
    });
}

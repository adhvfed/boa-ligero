//! Generates the machine code of hot functions on a thread of its own.
//!
//! The backend still turns bytecode into Cranelift IR on the thread that runs
//! script, because that reads garbage-collected objects. What follows takes
//! about 95% of the time of a compilation and only needs the IR: register
//! allocation, optimization and encoding. A [`Job`] carries the IR here, and
//! the interpreter runs the function until the backend finds the code ready.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, OnceLock};

use cranelift_codegen::Context;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_module::{FuncId, Module, ModuleReloc};

use super::CompileClock;

/// Register allocation recurses over the blocks of a function.
const STACK_BYTES: usize = 8 * 1024 * 1024;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether new contexts and realms compile hot functions on another thread.
///
/// Without it, a function compiles when it gets hot, and script waits. That
/// makes the point where compiled code takes over the same in every run.
pub fn compile_in_background(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Whether a new backend should hand its functions to the compiler thread.
/// This starts the thread.
pub(super) fn is_available() -> bool {
    ENABLED.load(Ordering::Relaxed) && compiler().is_some()
}

/// Position-independent machine code with the relocations it still needs.
pub(super) struct MachineCode {
    bytes: Vec<u8>,
    alignment: u64,
    relocations: Vec<ModuleReloc>,
    /// Processor time that generating the code took.
    pub(super) cpu_ns: u128,
}

impl MachineCode {
    pub(super) fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Give `function` its code. This is `false` if the module refuses it.
    pub(super) fn define(&self, module: &mut impl Module, function: FuncId) -> bool {
        module
            .define_function_bytes(function, self.alignment, &self.bytes, &self.relocations)
            .is_ok()
    }
}

/// The result of a [`Job`]: nothing until it is done, and then the code, or
/// `None` if Cranelift cannot compile the function.
type Outcome = Arc<OnceLock<Option<MachineCode>>>;

struct Job {
    isa: OwnedTargetIsa,
    function: FuncId,
    context: Context,
    outcome: Outcome,
}

impl Job {
    fn generate(&mut self) -> Option<MachineCode> {
        let clock = CompileClock::start();
        self.context
            .compile(&*self.isa, &mut ControlPlane::default())
            .ok()?;
        let code = self.context.compiled_code()?;
        Some(MachineCode {
            bytes: code.code_buffer().to_vec(),
            alignment: u64::from(code.buffer.alignment),
            relocations: code
                .buffer
                .relocs()
                .iter()
                .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &self.context.func, self.function))
                .collect(),
            cpu_ns: clock.finish().1,
        })
    }

    fn run(mut self) {
        // A function that Cranelift panics on stays in the interpreter.
        let generated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.generate()));
        let is_first = self.outcome.set(generated.unwrap_or_default()).is_ok();
        debug_assert!(is_first, "one job has one outcome");
    }
}

/// The compiler thread of the process, or `None` if it cannot start.
fn compiler() -> Option<&'static Sender<Job>> {
    static COMPILER: OnceLock<Option<Sender<Job>>> = OnceLock::new();
    COMPILER
        .get_or_init(|| {
            let (jobs, queue) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name("boa-jit".to_owned())
                .stack_size(STACK_BYTES)
                .spawn(move || queue.into_iter().for_each(Job::run))
                .ok()
                .map(|_| jobs)
        })
        .as_ref()
}

/// A function that is on its way through the compiler thread.
pub(super) struct Pending {
    pub(super) function: FuncId,
    outcome: Outcome,
}

impl Pending {
    /// Hands a function over to the compiler thread, if there is one.
    pub(super) fn start(isa: &OwnedTargetIsa, function: FuncId, context: Context) -> Option<Self> {
        let outcome = Outcome::default();
        compiler()?
            .send(Job {
                isa: Arc::clone(isa),
                function,
                context,
                outcome: Arc::clone(&outcome),
            })
            .ok()?;
        Some(Self { function, outcome })
    }

    /// Whether the compiler thread is done, with or without code.
    pub(super) fn is_done(&self) -> bool {
        self.outcome.get().is_some()
    }

    /// The generated code. `None` if it is not ready or Cranelift could not
    /// compile the function.
    pub(super) fn machine_code(&self) -> Option<&MachineCode> {
        self.outcome.get()?.as_ref()
    }

    /// Blocks until the compiler thread is done.
    #[cfg(all(test, not(feature = "trace")))]
    pub(super) fn wait(&self) {
        while !self.is_done() {
            std::thread::yield_now();
        }
    }
}

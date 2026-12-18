use crate::vm::opcode::RegisterOperand;
use std::mem::forget;

bitflags::bitflags! {
    #[derive(Debug, Default, Clone, Copy)]
    struct RegisterFlags: u8 {
        /// Whether the register is still in use (not deallocated).
        const USED       = 0b0000_0001;

        const PERSISTENT = 0b0000_0010;
    }
}

impl RegisterFlags {
    fn is_used(self) -> bool {
        self.contains(Self::USED)
    }
    fn is_persistent(self) -> bool {
        self.contains(Self::PERSISTENT)
    }
}

/// An entry in the [`RegisterAllocator`].
#[derive(Debug, Default)]
pub(crate) struct RegisterEntry {
    flags: RegisterFlags,
}

/// Represent a VM register.
///
/// This is intended to be passed by reference or to be moved, dropping this is a bug,
/// it should only be dropped though the [`RegisterAllocator::dealloc()`] method.
/// This doesn't apply to persistent registers.
///
/// A [`Register`] is index into the register allocator,
/// as well as an index into the per-frame register file on each [`CallFrame`](crate::vm::CallFrame).
#[derive(Debug)]
pub(crate) struct Register {
    index: u32,
    flags: RegisterFlags,
}

impl Register {
    /// The index of the [`Register`].
    pub(crate) fn index(&self) -> u32 {
        self.index
    }

    /// The index of the [`Register`] as a [`RegisterOperand`].
    pub(crate) fn variable(&self) -> RegisterOperand {
        self.index.into()
    }

    pub(crate) fn persistent(index: u32) -> Self {
        Self {
            index,
            flags: RegisterFlags::PERSISTENT,
        }
    }
}

impl Drop for Register {
    /// This method should never be called.
    /// It is used to detect when a register has not been deallocated.
    fn drop(&mut self) {
        if self.flags.is_persistent() {
            return;
        }

        // Prevent double panic.
        if std::thread::panicking() {
            return;
        }

        unreachable!("forgot to deallocate a register!")
    }
}

#[derive(Debug, Default)]
pub(crate) struct RegisterAllocator {
    registers: Vec<RegisterEntry>,
}

impl RegisterAllocator {
    pub(crate) fn alloc(&mut self) -> Register {
        if let Some((i, register)) = self
            .registers
            .iter_mut()
            .enumerate()
            .find(|(_, reg)| !reg.flags.is_used())
        {
            assert!(!register.flags.is_persistent());

            register.flags |= RegisterFlags::USED;
            return Register {
                index: i as u32,
                flags: register.flags,
            };
        }

        let flags = RegisterFlags::USED;

        let index = self.registers.len() as u32;
        self.registers.push(RegisterEntry { flags });

        Register { index, flags }
    }

    /// Reserve consecutive temporaries for an instruction that addresses a register range.
    /// Reuse a free run, extending a free suffix if no complete run is available.
    pub(crate) fn alloc_contiguous(&mut self, count: usize) -> Vec<Register> {
        assert!(count > 0);
        let mut first = 0;
        for (i, register) in self.registers.iter().enumerate() {
            if register.flags.is_used() {
                first = i + 1;
            } else if i + 1 - first == count {
                break;
            }
        }
        let end = first.checked_add(count).expect("register count overflow");
        assert!(u32::try_from(end).is_ok(), "too many registers");
        if end > self.registers.len() {
            self.registers.resize_with(end, RegisterEntry::default);
        }
        (first..end)
            .map(|index| {
                let register = &mut self.registers[index];
                debug_assert!(register.flags.is_empty());
                register.flags = RegisterFlags::USED;
                Register {
                    index: index as u32,
                    flags: register.flags,
                }
            })
            .collect()
    }

    pub(crate) fn alloc_persistent(&mut self) -> Register {
        let mut reg = self.alloc();

        let index = reg.index();

        let register = &mut self.registers[index as usize];

        register.flags |= RegisterFlags::PERSISTENT;

        reg.flags = register.flags;
        reg
    }

    pub(crate) fn is_temporary(&self, operand: RegisterOperand) -> bool {
        !self.registers[usize::from(operand)].flags.is_persistent()
    }

    #[track_caller]
    pub(crate) fn dealloc(&mut self, reg: Register) {
        assert!(
            !reg.flags.is_persistent(),
            "Trying to deallocate a persistent register"
        );

        let register = &mut self.registers[reg.index as usize];

        assert!(
            register.flags.is_used(),
            "Cannot deallocate unused variable"
        );
        register.flags.set(RegisterFlags::USED, false);

        // NOTE: We should not drop it since, dropping it used to detect bugs.
        forget(reg);
    }

    pub(crate) fn finish(self) -> u32 {
        for register in &self.registers {
            debug_assert!(
                !register.flags.is_used()
                    || (register.flags.is_used() && register.flags.is_persistent())
            );
        }

        self.registers.len() as u32
    }
}

#[test]
fn contiguous_temporaries_reuse_gaps_without_overwriting_live_registers() {
    let mut allocator = RegisterAllocator::default();
    let gap = allocator.alloc_contiguous(3);
    let live = allocator.alloc();
    let suffix = allocator.alloc();
    for register in gap {
        allocator.dealloc(register);
    }
    allocator.dealloc(suffix);
    let reused = allocator.alloc_contiguous(3);
    let extended = allocator.alloc_contiguous(2);
    assert_eq!(
        reused.iter().map(Register::index).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(live.index(), 3);
    assert_eq!(
        extended.iter().map(Register::index).collect::<Vec<_>>(),
        [4, 5]
    );
    for register in reused.into_iter().chain(extended).chain([live]) {
        allocator.dealloc(register);
    }
    assert_eq!(allocator.finish(), 6);
}

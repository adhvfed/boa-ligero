//! W^X slab-backed JIT memory provider and module for Boa's JIT tiers.
//!
//! Cranelift's default `SystemMemoryProvider` allocates executable code on the
//! system `malloc` heap and calls `mprotect(PROT_READ | PROT_EXEC)` without
//! `MAP_JIT` or `pthread_jit_write_protect_np`:
//! - On macOS ARM64 Hardened Runtime (`com.apple.security.cs.allow-jit`),
//!   making non-`MAP_JIT` heap pages executable fails with `EACCES`.
//! - On Linux, making `malloc` heap pages executable violates `SELinux` `execmem`
//!   and W^X heap policies and wastes an OS page per tiny compiled function.
//!
//! Note on `cranelift-jit 0.130.2`: `cranelift-jit 0.130.2` omits
//! `JITMemoryKind` from its crate-root re-exports (fixed upstream in `0.134.0`,
//! which also raises MSRV to Rust 1.94 and changes `cranelift-codegen` APIs).
//! Rather than bumping MSRV above 1.91 or vendoring `cranelift-jit`, Unix
//! targets use [`WxJitModule`] directly over [`WxSlabMemoryProvider`] while
//! preserving the exact `allocate` / `finalize` / `free_memory` provider
//! architecture (and narrowing the macOS `pthread_jit_write_protect_np(0)`
//! write window to strictly inside `finalize_definitions`). Non-Unix targets
//! (e.g., Windows) retain `cranelift_jit::JITModule` with
//! `SystemMemoryProvider`.
//!
//! Platform W^X invariants:
//! - **macOS:** executable slabs are mapped with `MAP_JIT` (256 `KiB` default,
//!   dedicated page-aligned regions for oversized allocations). On Apple
//!   Silicon (`aarch64`), per-thread `pthread_jit_write_protect_np(0)` is
//!   enabled only while writing code/relocations, protected by an RAII restore
//!   guard so write-protect (`1`) is never left disabled on error or panic, and
//!   followed by `sys_icache_invalidate` on every newly written range. Readonly
//!   and writable data live on separate non-executable anonymous `mmap` slabs.
//! - **Linux / other Unix:** executable slabs are mapped anonymous
//!   `PROT_READ | PROT_WRITE` (never `RWX` simultaneously). On `finalize`,
//!   newly written pages are flushed from the icache (where architecturally
//!   required) and monotonically transitioned to `PROT_READ | PROT_EXEC` (plus
//!   `PROT_BTI` when requested on Linux `aarch64`). Already-finalized `RX`
//!   pages are never downgraded back to `RW`, keeping live code on the call
//!   stack safe across lazy compilations and compile aborts. Readonly slabs
//!   transition `RW` -> `R`; writable slabs remain `RW` and non-executable.

use cranelift_codegen::isa::OwnedTargetIsa;

/// JIT module type used by Boa's JIT tiers.
#[cfg(unix)]
pub(crate) type JitModule = unix::WxJitModule;

/// JIT module type used by Boa's JIT tiers on non-Unix targets.
#[cfg(not(unix))]
pub(crate) type JitModule = cranelift_jit::JITModule;

/// Construct a [`JitModule`] backed by [`unix::WxSlabMemoryProvider`] on Unix
/// targets, or `cranelift_jit`'s default `SystemMemoryProvider` on non-Unix
/// targets.
#[must_use]
pub(super) fn new_jit_module(isa: OwnedTargetIsa) -> JitModule {
    #[cfg(unix)]
    {
        unix::WxJitModule::new(isa)
    }
    #[cfg(not(unix))]
    {
        let builder =
            cranelift_jit::JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        cranelift_jit::JITModule::new(builder)
    }
}

#[cfg(test)]
pub(super) fn live_executable_slabs() -> usize {
    #[cfg(unix)]
    {
        unix::live_executable_slabs()
    }
    #[cfg(not(unix))]
    {
        0
    }
}

#[cfg(unix)]
mod unix {
    #[cfg(test)]
    use std::cell::Cell;
    use std::cell::RefCell;
    use std::ffi::CString;
    use std::io::{self, Write};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(test)]
    thread_local! {
        static LIVE_EXECUTABLE_SLABS: Cell<usize> = const { Cell::new(0) };
    }

    #[cfg(test)]
    pub(super) fn live_executable_slabs() -> usize {
        LIVE_EXECUTABLE_SLABS.with(Cell::get)
    }

    use cranelift_codegen::binemit::Reloc;
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::entity::SecondaryMap;
    use cranelift_codegen::ir;
    use cranelift_codegen::isa::{OwnedTargetIsa, TargetIsa};
    use cranelift_codegen::settings;
    use cranelift_jit::BranchProtection;
    use cranelift_module::{
        DataDescription, DataId, FuncId, Init, Linkage, Module, ModuleDeclarations, ModuleError,
        ModuleReloc, ModuleRelocTarget, ModuleResult,
    };
    use rustc_hash::FxHashMap;

    /// Default slab size (256 `KiB`) — a multiple of both 4 `KiB` Linux pages and
    /// 16 `KiB` Apple Silicon pages.
    pub(super) const DEFAULT_SLAB_SIZE: usize = 256 * 1024;

    const WRITABLE_DATA_ALIGNMENT: u64 = 8;
    const READONLY_DATA_ALIGNMENT: u64 = 1;
    const VENEER_SIZE: usize = 24;

    static CACHED_PAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *const libc::c_void, len: libc::size_t);
    }

    /// Allocation class mirroring `cranelift_jit::JITMemoryKind`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum MemoryKind {
        /// Code memory that becomes executable on finalize.
        Executable,
        /// Non-executable writable data memory.
        Writable,
        /// Non-executable data memory that becomes read-only on finalize.
        ReadOnly,
    }

    /// Return the host OS page size (guaranteed non-zero power of two).
    pub(super) fn page_size() -> usize {
        let cached = CACHED_PAGE_SIZE.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only POSIX query.
        let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let size = usize::try_from(raw)
            .ok()
            .filter(|&n| n > 0 && n.is_power_of_two())
            .unwrap_or(4096);
        CACHED_PAGE_SIZE.store(size, Ordering::Relaxed);
        size
    }

    fn align_up(value: usize, align: usize) -> Option<usize> {
        debug_assert!(align.is_power_of_two());
        let mask = align - 1;
        value.checked_add(mask).map(|v| v & !mask)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn jit_write_protect_supported() -> bool {
        use std::sync::atomic::AtomicU8;
        static SUPPORTED: AtomicU8 = AtomicU8::new(0);
        match SUPPORTED.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                // SAFETY: `pthread_jit_write_protect_supported_np` takes no
                // pointers and queries hardware/OS support for per-thread W^X.
                let supported = unsafe { libc::pthread_jit_write_protect_supported_np() } != 0;
                SUPPORTED.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
                supported
            }
        }
    }

    /// Toggle Apple Silicon per-thread `MAP_JIT` write protection:
    /// `enabled == false` (`0`) enables writes (disabling execution);
    /// `enabled == true` (`1`) enables execution (disabling writes).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn set_jit_write_protect(enabled: bool) {
        if jit_write_protect_supported() {
            // SAFETY: `pthread_jit_write_protect_np` toggles the calling
            // thread's hardware W^X permission state for `MAP_JIT` mappings.
            unsafe {
                libc::pthread_jit_write_protect_np(libc::c_int::from(enabled));
            }
        }
    }

    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    fn clear_icache(ptr: *const u8, len: usize) {
        use std::arch::asm;

        if len == 0 {
            return;
        }
        let start = ptr.addr();
        let end = start.saturating_add(len);

        let ctr: u64;
        // SAFETY: `ctr_el0` is readable from EL0 on Linux/Unix AArch64 and
        // reports the architectural minimum data/instruction cache line sizes.
        unsafe {
            asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        }
        let dline = 4usize << ((ctr >> 16) & 0xf);
        let iline = 4usize << (ctr & 0xf);

        let mut addr = start & !(dline - 1);
        while addr < end {
            // SAFETY: `ptr..ptr+len` is a valid mapped RW region; `dc cvau`
            // cleans the data cache line containing `addr` to Point of
            // Unification.
            unsafe {
                asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags));
            }
            addr = addr.saturating_add(dline);
        }
        // SAFETY: ensures all `dc cvau` operations complete before `ic ivau`.
        unsafe {
            asm!("dsb ish", options(nostack, preserves_flags));
        }

        let mut addr = start & !(iline - 1);
        while addr < end {
            // SAFETY: `ptr..ptr+len` is a valid mapped region; `ic ivau`
            // invalidates the instruction cache line containing `addr`.
            unsafe {
                asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags));
            }
            addr = addr.saturating_add(iline);
        }
        // SAFETY: synchronizes instruction cache invalidation and flushes the
        // local instruction pipeline.
        unsafe {
            asm!("dsb ish", "isb", options(nostack, preserves_flags));
        }
    }

    #[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
    const fn clear_icache(_ptr: *const u8, _len: usize) {
        // x86_64 and s390x maintain hardware-coherent I-cache and D-cache.
    }

    /// RAII guard that guarantees Apple Silicon per-thread W^X write-protect
    /// is restored to execute mode (`1`) if a finalization step errors or
    /// unwinds.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    struct WriteProtectGuard;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    impl Drop for WriteProtectGuard {
        fn drop(&mut self) {
            set_jit_write_protect(true);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MappingMode {
        /// Executable code slab (`MAP_JIT` on macOS; `RW` -> `RX` on other Unix).
        Executable,
        /// Non-executable data slab (`RW` -> `R` on finalize, or always `RW`).
        Data,
    }

    #[derive(Debug)]
    struct Slab {
        ptr: *mut u8,
        len: usize,
        used: usize,
        /// End offset already finalized:
        /// - macOS executable: byte offset up to which `sys_icache_invalidate`
        ///   has run (sub-page granularity; bumped continuously without waste).
        /// - non-macOS Unix executable: page-aligned offset up to which pages
        ///   are `PROT_READ | PROT_EXEC`.
        /// - `ReadOnly` data: page-aligned offset up to which pages are `PROT_READ`.
        /// - Writable data: always 0.
        finalized_end: usize,
    }

    impl Slab {
        fn mmap_anon(len: usize, mode: MappingMode) -> io::Result<Self> {
            debug_assert!(len > 0 && len.is_multiple_of(page_size()));

            #[cfg(target_os = "macos")]
            let (prot, flags) = match mode {
                MappingMode::Executable => (
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                ),
                MappingMode::Data => (
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                ),
            };

            #[cfg(not(target_os = "macos"))]
            let (prot, flags) = {
                let _ = mode;
                // Strict W^X: never map anonymous memory RWX simultaneously.
                (
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                )
            };

            // SAFETY: requesting an anonymous private mapping of `len` bytes
            // with `fd = -1` and `offset = 0`.
            let mapped = unsafe { libc::mmap(ptr::null_mut(), len, prot, flags, -1, 0) };
            if mapped == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }

            Ok(Self {
                ptr: mapped.cast::<u8>(),
                len,
                used: 0,
                finalized_end: 0,
            })
        }

        fn try_bump(&mut self, size: usize, align: usize) -> Option<*mut u8> {
            let base = self.ptr.addr();
            let cursor = base.checked_add(self.used)?;
            let aligned = align_up(cursor, align)?;
            let offset = aligned - base;
            let end = offset.checked_add(size)?;
            if end > self.len {
                return None;
            }
            self.used = end;
            // SAFETY: `offset + size <= self.len`, so `offset` is within the
            // allocated `mmap` region owned by `self`.
            Some(unsafe { self.ptr.add(offset) })
        }

        unsafe fn unmap(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: caller guarantees no live code or data pointers into
                // this slab remain; `(self.ptr, self.len)` came from `mmap`.
                let _ = unsafe { libc::munmap(self.ptr.cast::<libc::c_void>(), self.len) };
                self.ptr = ptr::null_mut();
                self.len = 0;
                self.used = 0;
                self.finalized_end = 0;
            }
        }
    }

    #[derive(Debug)]
    struct SlabPool {
        slabs: Vec<Slab>,
        mode: MappingMode,
    }

    impl SlabPool {
        const fn new(mode: MappingMode) -> Self {
            Self {
                slabs: Vec::new(),
                mode,
            }
        }

        fn allocate(&mut self, size: usize, align: u64) -> io::Result<*mut u8> {
            let align = usize::try_from(align)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "alignment too large"))?;
            let align = if align == 0 { 1 } else { align };
            if !align.is_power_of_two() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "alignment must be a power of two",
                ));
            }
            let alloc_size = size.max(1);

            if let Some(active) = self.slabs.last_mut()
                && let Some(ptr) = active.try_bump(alloc_size, align)
            {
                return Ok(ptr);
            }

            let pg = page_size();
            let extra_align = align.saturating_sub(pg);
            let min_len = alloc_size
                .checked_add(extra_align)
                .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "allocation overflow"))?;
            let oversized = min_len > DEFAULT_SLAB_SIZE;
            let raw_len = if oversized {
                min_len
            } else {
                DEFAULT_SLAB_SIZE
            };
            let slab_len = align_up(raw_len, pg)
                .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "slab size overflow"))?;

            let mut slab = Slab::mmap_anon(slab_len, self.mode)?;
            let ptr = slab.try_bump(alloc_size, align).ok_or_else(|| {
                // SAFETY: this slab was just mapped and has not been exposed.
                unsafe { slab.unmap() };
                io::Error::new(io::ErrorKind::OutOfMemory, "alignment exceeds slab size")
            })?;

            // Keep an oversized dedicated slab behind the active 256 KiB slab so
            // remaining capacity in the active slab is not wasted.
            if oversized && !self.slabs.is_empty() {
                let insert_at = self.slabs.len() - 1;
                self.slabs.insert(insert_at, slab);
            } else {
                self.slabs.push(slab);
            }

            #[cfg(test)]
            if self.mode == MappingMode::Executable {
                let _ = LIVE_EXECUTABLE_SLABS.try_with(|count| count.set(count.get() + 1));
            }

            Ok(ptr)
        }

        fn finalize_readonly(&mut self) -> io::Result<()> {
            let pg = page_size();
            for slab in &mut self.slabs {
                if slab.used <= slab.finalized_end {
                    continue;
                }
                let start = slab.finalized_end;
                let end = align_up(slab.used, pg).expect("used <= slab.len which is page-aligned");
                debug_assert!(end <= slab.len);
                let len = end - start;
                // SAFETY: `start` and `len` are page-aligned and within
                // `[0, slab.len]`, owned by `self`.
                let ptr = unsafe { slab.ptr.add(start) };
                // SAFETY: transitioning owned anonymous data pages from RW to R.
                if unsafe { libc::mprotect(ptr.cast::<libc::c_void>(), len, libc::PROT_READ) } != 0
                {
                    return Err(io::Error::last_os_error());
                }
                slab.finalized_end = end;
                slab.used = end;
            }
            Ok(())
        }

        #[cfg(target_os = "macos")]
        fn finalize_executable_macos(&mut self) {
            for slab in &mut self.slabs {
                if slab.used <= slab.finalized_end {
                    continue;
                }
                let start = slab.finalized_end;
                let len = slab.used - start;
                // SAFETY: `[start, slab.used)` lies within this slab's `MAP_JIT`
                // mapping.
                let ptr = unsafe { slab.ptr.add(start) };
                // SAFETY: `sys_icache_invalidate` cleans D-cache and invalidates
                // I-cache for the newly emitted machine code range.
                unsafe {
                    sys_icache_invalidate(ptr.cast::<libc::c_void>(), len);
                }
                slab.finalized_end = slab.used;
            }
        }

        #[cfg(not(target_os = "macos"))]
        fn finalize_executable_unix(
            &mut self,
            branch_protection: BranchProtection,
        ) -> io::Result<()> {
            let pg = page_size();
            let prot = libc::PROT_READ | libc::PROT_EXEC;

            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            let prot = if branch_protection == BranchProtection::BTI
                && std::arch::is_aarch64_feature_detected!("bti")
            {
                const PROT_BTI: libc::c_int = 0x10;
                prot | PROT_BTI
            } else {
                prot
            };
            #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
            let _ = branch_protection;

            for slab in &mut self.slabs {
                if slab.used <= slab.finalized_end {
                    continue;
                }
                let start = slab.finalized_end;
                let end = align_up(slab.used, pg).expect("used <= slab.len which is page-aligned");
                debug_assert!(end <= slab.len);
                let len = end - start;
                // SAFETY: `start` and `len` are page-aligned and within
                // `[0, slab.len]`, owned by `self`.
                let ptr = unsafe { slab.ptr.add(start) };

                // Clear caches while the pages are still RW to avoid ARM64 CPU
                // errata on read-only cache maintenance.
                clear_icache(ptr, len);

                // SAFETY: transitioning owned anonymous code pages from RW to RX.
                // Previously finalized pages `[0, start)` are never touched again.
                if unsafe { libc::mprotect(ptr.cast::<libc::c_void>(), len, prot) } != 0 {
                    return Err(io::Error::last_os_error());
                }

                slab.finalized_end = end;
                slab.used = end;
            }
            Ok(())
        }

        unsafe fn free_memory(&mut self) {
            #[cfg(test)]
            let freed = self.slabs.len();
            for slab in &mut self.slabs {
                // SAFETY: caller guarantees no live code or data pointers into
                // this pool remain.
                unsafe { slab.unmap() };
            }
            self.slabs.clear();
            #[cfg(test)]
            if self.mode == MappingMode::Executable && freed > 0 {
                let _ = LIVE_EXECUTABLE_SLABS
                    .try_with(|count| count.set(count.get().saturating_sub(freed)));
            }
        }
    }

    /// W^X slab-backed JIT memory provider for Unix targets.
    ///
    /// Matches Cranelift's memory lifetime contract: memory remains mapped on
    /// `Drop` unless [`Self::free_memory`] is explicitly invoked, while `Drop`
    /// unconditionally restores Apple Silicon execute mode if the provider is
    /// dropped while write mode is enabled.
    #[derive(Debug)]
    pub(super) struct WxSlabMemoryProvider {
        code: SlabPool,
        readonly: SlabPool,
        writable: SlabPool,
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        write_enabled: bool,
    }

    // SAFETY: `WxSlabMemoryProvider` exclusively owns all mapped slabs and has
    // no interior mutability. On Apple Silicon, `allocate(Executable)` enables
    // write mode on the calling thread and `finalize`/`free_memory`/`Drop`
    // restore execute mode on that thread before returning.
    unsafe impl Send for WxSlabMemoryProvider {}

    impl WxSlabMemoryProvider {
        /// Create an empty W^X slab memory provider.
        #[must_use]
        pub(super) const fn new() -> Self {
            Self {
                code: SlabPool::new(MappingMode::Executable),
                readonly: SlabPool::new(MappingMode::Data),
                writable: SlabPool::new(MappingMode::Data),
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                write_enabled: false,
            }
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        fn restore_execute_mode(&mut self) {
            if self.write_enabled {
                set_jit_write_protect(true);
                self.write_enabled = false;
            }
        }

        pub(super) fn allocate(
            &mut self,
            size: usize,
            align: u64,
            kind: MemoryKind,
        ) -> io::Result<*mut u8> {
            match kind {
                MemoryKind::Executable => {
                    let ptr = self.code.allocate(size, align)?;
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    {
                        set_jit_write_protect(false);
                        self.write_enabled = true;
                    }
                    Ok(ptr)
                }
                MemoryKind::ReadOnly => self.readonly.allocate(size, align),
                MemoryKind::Writable => self.writable.allocate(size, align),
            }
        }

        pub(super) fn finalize(&mut self, branch_protection: BranchProtection) -> io::Result<()> {
            #[cfg(target_os = "macos")]
            {
                let _ = branch_protection;
                #[cfg(target_arch = "aarch64")]
                self.restore_execute_mode();
                self.code.finalize_executable_macos();
                self.readonly.finalize_readonly()?;
                Ok(())
            }

            #[cfg(not(target_os = "macos"))]
            {
                self.readonly.finalize_readonly()?;
                self.code.finalize_executable_unix(branch_protection)
            }
        }

        /// Unmap all executable, readonly, and writable slabs.
        ///
        /// # Safety
        /// Caller must ensure no compiled code is executing and no pointers
        /// into this provider's slabs will be dereferenced afterwards.
        pub(super) unsafe fn free_memory(&mut self) {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            self.restore_execute_mode();

            // SAFETY: caller guarantees no code or data pointers remain live.
            unsafe {
                self.code.free_memory();
                self.readonly.free_memory();
                self.writable.free_memory();
            }
        }

        #[cfg(test)]
        pub(super) fn slab_counts(&self) -> (usize, usize, usize) {
            (
                self.code.slabs.len(),
                self.readonly.slabs.len(),
                self.writable.slabs.len(),
            )
        }
    }

    impl Drop for WxSlabMemoryProvider {
        fn drop(&mut self) {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            self.restore_execute_mode();
        }
    }

    struct PendingBlob {
        bytes: Vec<u8>,
        align: u64,
        relocs: Vec<ModuleReloc>,
        kind: MemoryKind,
    }

    #[derive(Clone, Copy)]
    struct CompiledEntry {
        ptr: *mut u8,
        #[cfg(test)]
        size: usize,
    }

    // SAFETY: `CompiledEntry` points into slabs owned by `WxJitModule`.
    unsafe impl Send for CompiledEntry {}

    struct RelocationJob {
        ptr: *mut u8,
        size: usize,
        relocs: Vec<ModuleReloc>,
        veneer_count: usize,
    }

    /// Reads a 32-bit instruction at `iptr`, alters it, and writes it back.
    ///
    /// # Safety
    /// `iptr` must point to 4 writable bytes inside an unfinalized slab.
    unsafe fn modify_inst32(iptr: *mut u8, modifier: impl FnOnce(u32) -> u32) {
        // SAFETY: caller guarantees `iptr` points to 4 valid writable bytes.
        unsafe {
            let bytes = iptr.cast::<[u8; 4]>().read();
            let inst = u32::from_ne_bytes(bytes);
            iptr.cast::<[u8; 4]>().write(modifier(inst).to_ne_bytes());
        }
    }

    impl RelocationJob {
        fn perform_relocations(&self, get_address: impl Fn(&ModuleRelocTarget) -> *const u8) {
            let mut next_veneer_idx = 0usize;

            for (
                i,
                &ModuleReloc {
                    kind,
                    offset,
                    ref name,
                    addend,
                },
            ) in self.relocs.iter().enumerate()
            {
                debug_assert!((offset as usize) < self.size);
                // SAFETY: `offset < self.size` lies within the allocated blob.
                let at = unsafe {
                    self.ptr
                        .offset(isize::try_from(offset).expect("reloc offset"))
                };
                match kind {
                    Reloc::Abs4 => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let val = u32::try_from(what.addr()).expect("Abs4 target fits u32");
                        // SAFETY: relocation site lies within writable blob.
                        unsafe { at.cast::<[u8; 4]>().write(val.to_ne_bytes()) };
                    }
                    Reloc::Abs8 => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let val = what.addr() as u64;
                        // SAFETY: relocation site lies within writable blob.
                        unsafe { at.cast::<[u8; 8]>().write(val.to_ne_bytes()) };
                    }
                    Reloc::X86PCRel4 | Reloc::X86CallPCRel4 => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let pcrel = i32::try_from(
                            what.addr()
                                .cast_signed()
                                .wrapping_sub(at.addr().cast_signed()),
                        )
                        .expect("x86 pcrel target fits i32");
                        // SAFETY: relocation site lies within writable blob.
                        unsafe { at.cast::<[u8; 4]>().write(pcrel.to_ne_bytes()) };
                    }
                    Reloc::X86GOTPCRel4 | Reloc::X86CallPLTRel4 => {
                        panic!("GOT/PLT relocation shouldn't be generated when !is_pic");
                    }
                    Reloc::S390xPCRel32Dbl | Reloc::S390xPLTRel32Dbl => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let pcrel = i32::try_from(
                            what.addr()
                                .cast_signed()
                                .wrapping_sub(at.addr().cast_signed())
                                >> 1,
                        )
                        .expect("s390x pcrel target fits i32");
                        // SAFETY: relocation site lies within writable blob.
                        unsafe { at.cast::<[u8; 4]>().write(pcrel.to_ne_bytes()) };
                    }
                    Reloc::Arm64Call => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let diff = what
                            .addr()
                            .cast_signed()
                            .wrapping_sub(at.addr().cast_signed())
                            >> 2;
                        if (diff >> 25 == -1) || (diff >> 25 == 0) {
                            let imm26 = (diff as u32) & 0x03ff_ffff;
                            // SAFETY: `at` points to a 32-bit `bl` instruction.
                            unsafe { modify_inst32(at, |inst| inst | imm26) };
                        } else {
                            let veneer_idx = next_veneer_idx;
                            next_veneer_idx += 1;
                            assert!(veneer_idx < self.veneer_count);
                            // SAFETY: `veneer_count * VENEER_SIZE` bytes were
                            // reserved directly after `self.size`.
                            let veneer =
                                unsafe { self.ptr.byte_add(self.size + veneer_idx * VENEER_SIZE) };
                            // SAFETY: writing 16-byte ARM64 call veneer (`ldr x16, #8; br x16; .quad target`)
                            // into reserved writable space.
                            unsafe {
                                veneer
                                    .cast::<[u8; 4]>()
                                    .write(0x5800_0050_u32.to_ne_bytes());
                                veneer
                                    .byte_add(4)
                                    .cast::<[u8; 4]>()
                                    .write(0xd61f_0200_u32.to_ne_bytes());
                                veneer
                                    .byte_add(8)
                                    .cast::<[u8; 8]>()
                                    .write((what.addr() as u64).to_ne_bytes());
                            }
                            let diff = veneer
                                .addr()
                                .cast_signed()
                                .wrapping_sub(at.addr().cast_signed())
                                >> 2;
                            assert!((diff >> 25 == -1) || (diff >> 25 == 0));
                            let imm26 = (diff as u32) & 0x03ff_ffff;
                            // SAFETY: `at` points to a 32-bit `bl` instruction.
                            unsafe { modify_inst32(at, |inst| inst | imm26) };
                        }
                    }
                    Reloc::Aarch64AdrGotPage21 | Reloc::Aarch64Ld64GotLo12Nc => {
                        panic!("GOT relocation shouldn't be generated when !is_pic");
                    }
                    Reloc::Aarch64AdrPrelPgHi21 => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let get_page = |x: isize| x & !0xfff;
                        let pcrel = i32::try_from(
                            get_page(what.addr().cast_signed()) - get_page(at.addr().cast_signed()),
                        )
                        .expect("adrp target fits i32");
                        let hi21 = (pcrel >> 12).cast_unsigned();
                        let lo = (hi21 & 0x3) << 29;
                        let hi = (hi21 & 0x1f_fffc) << 3;
                        // SAFETY: `at` points to a 32-bit `adrp` instruction.
                        unsafe { modify_inst32(at, |inst| inst | lo | hi) };
                    }
                    Reloc::Aarch64AddAbsLo12Nc => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let imm12 = ((what.addr() as u32) & 0xfff) << 10;
                        // SAFETY: `at` points to a 32-bit `add` instruction.
                        unsafe { modify_inst32(at, |inst| inst | imm12) };
                    }
                    Reloc::RiscvCallPlt => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let pcrel = i32::try_from(
                            what.addr()
                                .cast_signed()
                                .wrapping_sub(at.addr().cast_signed()),
                        )
                        .expect("riscv call target fits i32")
                        .cast_unsigned();
                        let hi20 = pcrel.wrapping_add(0x800) & 0xffff_f000;
                        let lo12 = pcrel.wrapping_sub(hi20) & 0xfff;
                        // SAFETY: `at` points to an `auipc` + `jalr` instruction pair.
                        unsafe {
                            modify_inst32(at, |auipc| (auipc & 0xfff) | hi20);
                            modify_inst32(at.add(4), |jalr| (jalr & 0xfffff) | (lo12 << 20));
                        }
                    }
                    Reloc::RiscvPCRelHi20 => {
                        let base = get_address(name);
                        let what =
                            base.wrapping_offset(isize::try_from(addend).expect("reloc addend"));
                        let pcrel = i32::try_from(
                            what.addr()
                                .cast_signed()
                                .wrapping_sub(at.addr().cast_signed())
                                + 0x800,
                        )
                        .expect("riscv pcrel hi20 fits i32")
                        .cast_unsigned();
                        // SAFETY: `at` points to a 32-bit `auipc` instruction.
                        unsafe { modify_inst32(at, |inst| inst | (pcrel & 0xffff_f000)) };
                    }
                    Reloc::RiscvPCRelLo12I => {
                        let prev = &self.relocs[i - 1];
                        assert_eq!(prev.kind, Reloc::RiscvPCRelHi20);
                        let lo_target = get_address(name);
                        // SAFETY: `prev.offset` lies within the allocated blob.
                        let hi_addr = unsafe {
                            self.ptr
                                .offset(isize::try_from(prev.offset).expect("reloc offset"))
                        };
                        assert_eq!(lo_target, hi_addr);
                        let hi_target = get_address(&prev.name);
                        let pcrel = i32::try_from(
                            hi_target
                                .addr()
                                .cast_signed()
                                .wrapping_sub(hi_addr.addr().cast_signed()),
                        )
                        .expect("riscv pcrel lo12 fits i32")
                        .cast_unsigned();
                        // SAFETY: `at` points to a 32-bit I-type instruction.
                        unsafe { modify_inst32(at, |inst| inst | ((pcrel & 0xfff) << 20)) };
                    }
                    other => unimplemented!("unsupported JIT relocation {other:?}"),
                }
            }
        }
    }

    fn lookup_with_dlsym(name: &str) -> Option<*const u8> {
        let c_str = CString::new(name).ok()?;
        // SAFETY: `c_str` is NUL-terminated; `dlsym(RTLD_DEFAULT, ...)` queries
        // host process/libc symbols for Cranelift libcalls.
        let sym = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_str.as_ptr()) };
        if sym.is_null() {
            None
        } else {
            Some(sym.cast::<u8>().cast_const())
        }
    }

    fn use_bti(isa_flags: &[settings::Value]) -> bool {
        isa_flags
            .iter()
            .find(|f| f.name == "use_bti")
            .is_some_and(|f| f.as_bool().unwrap_or(false))
    }

    fn record_function_for_perf(ptr: *const u8, size: usize, name: &str) {
        if std::env::var_os("PERF_BUILDID_DIR").is_some()
            && let Ok(mut map_file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(format!("/tmp/perf-{}.map", std::process::id()))
        {
            drop(writeln!(map_file, "{:x} {:x} {name}", ptr.addr(), size));
        }
    }

    /// Unix JIT [`Module`] backed directly by [`WxSlabMemoryProvider`].
    pub(crate) struct WxJitModule {
        isa: OwnedTargetIsa,
        libcall_names: Box<dyn Fn(ir::LibCall) -> String + Send + Sync>,
        symbols: RefCell<FxHashMap<String, *const u8>>,
        memory: WxSlabMemoryProvider,
        declarations: ModuleDeclarations,
        compiled_functions: SecondaryMap<FuncId, Option<CompiledEntry>>,
        compiled_data_objects: SecondaryMap<DataId, Option<CompiledEntry>>,
        pending_functions: Vec<(FuncId, PendingBlob)>,
        pending_data: Vec<(DataId, PendingBlob)>,
    }

    // SAFETY: `WxJitModule` owns all mapped slabs and `symbols` only caches
    // immutable process symbol addresses resolved via `dlsym`.
    unsafe impl Send for WxJitModule {}

    impl std::fmt::Debug for WxJitModule {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("WxJitModule")
                .field("memory", &self.memory)
                .field("pending_functions", &self.pending_functions.len())
                .field("pending_data", &self.pending_data.len())
                .finish_non_exhaustive()
        }
    }

    impl WxJitModule {
        /// Create a new W^X JIT module for `isa`.
        pub(super) fn new(isa: OwnedTargetIsa) -> Self {
            assert!(!isa.flags().is_pic(), "WxJitModule requires is_pic=false");
            Self {
                isa,
                libcall_names: cranelift_module::default_libcall_names(),
                symbols: RefCell::new(FxHashMap::default()),
                memory: WxSlabMemoryProvider::new(),
                declarations: ModuleDeclarations::default(),
                compiled_functions: SecondaryMap::new(),
                compiled_data_objects: SecondaryMap::new(),
                pending_functions: Vec::new(),
                pending_data: Vec::new(),
            }
        }

        fn lookup_symbol(&self, name: &str) -> Option<*const u8> {
            let mut cache = self.symbols.borrow_mut();
            if let Some(&ptr) = cache.get(name) {
                return Some(ptr);
            }
            let ptr = lookup_with_dlsym(name)?;
            cache.insert(name.to_owned(), ptr);
            Some(ptr)
        }

        fn resolve_address(&self, target: &ModuleRelocTarget) -> *const u8 {
            match target {
                ModuleRelocTarget::User { .. } => {
                    let (name, linkage) = if ModuleDeclarations::is_function(target) {
                        let func_id = FuncId::from_name(target);
                        if let Some(compiled) = &self.compiled_functions[func_id] {
                            return compiled.ptr.cast_const();
                        }
                        let decl = self.declarations.get_function_decl(func_id);
                        (&decl.name, decl.linkage)
                    } else {
                        let data_id = DataId::from_name(target);
                        if let Some(compiled) = &self.compiled_data_objects[data_id] {
                            return compiled.ptr.cast_const();
                        }
                        let decl = self.declarations.get_data_decl(data_id);
                        (&decl.name, decl.linkage)
                    };
                    let name = name
                        .as_ref()
                        .expect("anonymous symbol must be defined locally");
                    if let Some(ptr) = self.lookup_symbol(name) {
                        ptr
                    } else if linkage == Linkage::Preemptible {
                        ptr::null()
                    } else {
                        panic!("can't resolve JIT symbol {name}");
                    }
                }
                ModuleRelocTarget::LibCall(libcall) => {
                    let sym = (self.libcall_names)(*libcall);
                    self.lookup_symbol(&sym)
                        .unwrap_or_else(|| panic!("can't resolve JIT libcall {sym}"))
                }
                ModuleRelocTarget::FunctionOffset(func_id, offset) => {
                    let compiled = self.compiled_functions[*func_id]
                        .as_ref()
                        .expect("function offset target must be defined");
                    compiled.ptr.cast_const().wrapping_add(*offset as usize)
                }
                other @ ModuleRelocTarget::KnownSymbol(_) => {
                    panic!("unsupported JIT relocation target {other:?}");
                }
            }
        }

        /// Copy all pending compiled functions and data into W^X slabs, apply
        /// relocations, flush caches, and seal memory protections.
        #[expect(
            clippy::result_large_err,
            reason = "matches cranelift_jit::JITModule::finalize_definitions signature"
        )]
        pub(in crate::jit) fn finalize_definitions(&mut self) -> ModuleResult<()> {
            let pending_functions = std::mem::take(&mut self.pending_functions);
            let pending_data = std::mem::take(&mut self.pending_data);
            if pending_functions.is_empty() && pending_data.is_empty() {
                return Ok(());
            }

            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let _wx_guard = WriteProtectGuard;

            let mut reloc_jobs = Vec::with_capacity(pending_functions.len() + pending_data.len());
            for (id, pending) in pending_functions {
                let veneer_count = pending
                    .relocs
                    .iter()
                    .filter(|r| r.kind == Reloc::Arm64Call)
                    .count();
                let total_len = pending
                    .bytes
                    .len()
                    .checked_add(veneer_count * VENEER_SIZE)
                    .ok_or_else(|| ModuleError::Allocation {
                        err: io::Error::new(io::ErrorKind::OutOfMemory, "code size overflow"),
                    })?;
                let ptr = self
                    .memory
                    .allocate(total_len, pending.align, pending.kind)
                    .map_err(|err| ModuleError::Allocation { err })?;
                // SAFETY: `ptr` points to `total_len >= pending.bytes.len()`
                // freshly allocated writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(pending.bytes.as_ptr(), ptr, pending.bytes.len());
                }
                let size = pending.bytes.len();
                let decl = self.declarations.get_function_decl(id);
                record_function_for_perf(ptr.cast_const(), size, &decl.linkage_name(id));
                self.compiled_functions[id] = Some(CompiledEntry {
                    ptr,
                    #[cfg(test)]
                    size,
                });
                reloc_jobs.push(RelocationJob {
                    ptr,
                    size,
                    relocs: pending.relocs,
                    veneer_count,
                });
            }

            for (id, pending) in pending_data {
                let size = pending.bytes.len();
                let ptr = self
                    .memory
                    .allocate(size, pending.align, pending.kind)
                    .map_err(|err| ModuleError::Allocation { err })?;
                // SAFETY: `ptr` points to `size` writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(pending.bytes.as_ptr(), ptr, size);
                }
                self.compiled_data_objects[id] = Some(CompiledEntry {
                    ptr,
                    #[cfg(test)]
                    size,
                });
                reloc_jobs.push(RelocationJob {
                    ptr,
                    size,
                    relocs: pending.relocs,
                    veneer_count: 0,
                });
            }

            for job in &reloc_jobs {
                job.perform_relocations(|target| self.resolve_address(target));
            }

            let branch_protection =
                if cfg!(target_arch = "aarch64") && use_bti(&self.isa.isa_flags()) {
                    BranchProtection::BTI
                } else {
                    BranchProtection::None
                };
            self.memory
                .finalize(branch_protection)
                .map_err(|err| ModuleError::Allocation { err })?;
            Ok(())
        }

        /// Return the finalized machine-code entry pointer for `func_id`.
        pub(in crate::jit) fn get_finalized_function(&self, func_id: FuncId) -> *const u8 {
            assert!(
                !self.pending_functions.iter().any(|(id, _)| *id == func_id),
                "function not yet finalized"
            );
            self.compiled_functions[func_id]
                .as_ref()
                .expect("function must be compiled before it can be finalized")
                .ptr
                .cast_const()
        }

        /// Return the finalized address and byte length for `data_id`.
        #[cfg(test)]
        pub(super) fn get_finalized_data(&self, data_id: DataId) -> (*const u8, usize) {
            assert!(
                !self.pending_data.iter().any(|(id, _)| *id == data_id),
                "data object not yet finalized"
            );
            let blob = self.compiled_data_objects[data_id]
                .as_ref()
                .expect("data object must be compiled before it can be finalized");
            (blob.ptr.cast_const(), blob.size)
        }

        /// Unmap all memory owned by this module.
        ///
        /// # Safety
        /// Caller must ensure no functions from this module are executing and
        /// no retrieved pointers will be used afterwards.
        pub(in crate::jit) unsafe fn free_memory(mut self) {
            // SAFETY: caller upholds `free_memory` preconditions.
            unsafe { self.memory.free_memory() };
        }
    }

    impl Module for WxJitModule {
        fn isa(&self) -> &dyn TargetIsa {
            &*self.isa
        }

        fn declarations(&self) -> &ModuleDeclarations {
            &self.declarations
        }

        fn declare_function(
            &mut self,
            name: &str,
            linkage: Linkage,
            signature: &ir::Signature,
        ) -> ModuleResult<FuncId> {
            let (id, _linkage) = self
                .declarations
                .declare_function(name, linkage, signature)?;
            Ok(id)
        }

        fn declare_anonymous_function(
            &mut self,
            signature: &ir::Signature,
        ) -> ModuleResult<FuncId> {
            self.declarations.declare_anonymous_function(signature)
        }

        fn declare_data(
            &mut self,
            name: &str,
            linkage: Linkage,
            writable: bool,
            tls: bool,
        ) -> ModuleResult<DataId> {
            assert!(!tls, "JIT doesn't support TLS");
            let (id, _linkage) = self
                .declarations
                .declare_data(name, linkage, writable, tls)?;
            Ok(id)
        }

        fn declare_anonymous_data(&mut self, writable: bool, tls: bool) -> ModuleResult<DataId> {
            assert!(!tls, "JIT doesn't support TLS");
            self.declarations.declare_anonymous_data(writable, tls)
        }

        fn define_function_with_control_plane(
            &mut self,
            id: FuncId,
            ctx: &mut cranelift_codegen::Context,
            ctrl_plane: &mut ControlPlane,
        ) -> ModuleResult<()> {
            let decl = self.declarations.get_function_decl(id);
            if !decl.linkage.is_definable() {
                return Err(ModuleError::InvalidImportDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }
            if self.compiled_functions[id].is_some()
                || self.pending_functions.iter().any(|(fid, _)| *fid == id)
            {
                return Err(ModuleError::DuplicateDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }

            let res = ctx.compile(self.isa(), ctrl_plane)?;
            let alignment = u64::from(res.buffer.alignment);
            let compiled_code = ctx
                .compiled_code()
                .expect("successful compile populates compiled_code");

            let align = alignment
                .max(u64::from(self.isa.function_alignment().minimum))
                .max(self.isa.symbol_alignment());
            let relocs = compiled_code
                .buffer
                .relocs()
                .iter()
                .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &ctx.func, id))
                .collect();

            self.pending_functions.push((
                id,
                PendingBlob {
                    bytes: compiled_code.code_buffer().to_vec(),
                    align,
                    relocs,
                    kind: MemoryKind::Executable,
                },
            ));
            Ok(())
        }

        fn define_function_bytes(
            &mut self,
            id: FuncId,
            alignment: u64,
            bytes: &[u8],
            relocs: &[ModuleReloc],
        ) -> ModuleResult<()> {
            let decl = self.declarations.get_function_decl(id);
            if !decl.linkage.is_definable() {
                return Err(ModuleError::InvalidImportDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }
            if self.compiled_functions[id].is_some()
                || self.pending_functions.iter().any(|(fid, _)| *fid == id)
            {
                return Err(ModuleError::DuplicateDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }

            let align = alignment
                .max(u64::from(self.isa.function_alignment().minimum))
                .max(self.isa.symbol_alignment());

            self.pending_functions.push((
                id,
                PendingBlob {
                    bytes: bytes.to_vec(),
                    align,
                    relocs: relocs.to_vec(),
                    kind: MemoryKind::Executable,
                },
            ));
            Ok(())
        }

        fn define_data(&mut self, id: DataId, data: &DataDescription) -> ModuleResult<()> {
            let decl = self.declarations.get_data_decl(id);
            if !decl.linkage.is_definable() {
                return Err(ModuleError::InvalidImportDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }
            if self.compiled_data_objects[id].is_some()
                || self.pending_data.iter().any(|(did, _)| *did == id)
            {
                return Err(ModuleError::DuplicateDefinition(
                    decl.linkage_name(id).into_owned(),
                ));
            }
            assert!(!decl.tls, "JIT doesn't support TLS");

            let (align, kind) = if decl.writable {
                (
                    data.align.unwrap_or(WRITABLE_DATA_ALIGNMENT),
                    MemoryKind::Writable,
                )
            } else {
                (
                    data.align.unwrap_or(READONLY_DATA_ALIGNMENT),
                    MemoryKind::ReadOnly,
                )
            };

            let pointer_reloc = match self.isa.pointer_bytes() {
                4 => Reloc::Abs4,
                8 => Reloc::Abs8,
                other => panic!("unsupported JIT pointer width: {other} bytes"),
            };
            let relocs = data.all_relocs(pointer_reloc).collect::<Vec<_>>();
            let bytes = match data.init {
                Init::Uninitialized => panic!("data is not initialized yet"),
                Init::Zeros { size } => vec![0u8; size.max(1)],
                Init::Bytes { ref contents } => {
                    if contents.is_empty() {
                        vec![0u8]
                    } else {
                        contents.to_vec()
                    }
                }
            };

            self.pending_data.push((
                id,
                PendingBlob {
                    bytes,
                    align,
                    relocs,
                    kind,
                },
            ));
            Ok(())
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::unix::{DEFAULT_SLAB_SIZE, MemoryKind, WxSlabMemoryProvider};
    use super::*;
    use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_jit::BranchProtection;
    use cranelift_module::{DataDescription, Linkage, Module};

    fn make_test_module() -> JitModule {
        let mut flags = settings::builder();
        flags
            .set("use_colocated_libcalls", "false")
            .expect("valid flag");
        flags.set("is_pic", "false").expect("valid flag");
        let isa = cranelift_native::builder()
            .expect("host ISA supported")
            .finish(settings::Flags::new(flags))
            .expect("valid ISA");
        new_jit_module(isa)
    }

    fn compile_add_const(
        module: &mut JitModule,
        name: &str,
        delta: i64,
    ) -> extern "C" fn(i64) -> i64 {
        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(types::I64));
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        let mut fctx = FunctionBuilderContext::new();
        {
            let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let block = bcx.create_block();
            bcx.append_block_params_for_function_params(block);
            bcx.switch_to_block(block);
            bcx.seal_block(block);
            let arg = bcx.block_params(block)[0];
            let k = bcx.ins().iconst(types::I64, delta);
            let sum = bcx.ins().iadd(arg, k);
            bcx.ins().return_(&[sum]);
            bcx.finalize();
        }

        let id = module
            .declare_function(name, Linkage::Local, &ctx.func.signature)
            .expect("declare");
        module.define_function(id, &mut ctx).expect("define");
        module.clear_context(&mut ctx);
        module.finalize_definitions().expect("finalize");

        let code = module.get_finalized_function(id);
        // SAFETY: `code` was compiled with `extern "C" fn(i64) -> i64` ABI and
        // `module` stays alive for the duration of the test.
        unsafe { std::mem::transmute::<*const u8, extern "C" fn(i64) -> i64>(code) }
    }

    #[test]
    fn repeated_lazy_compilations_and_data_allocations_execute_and_free() {
        let mut module = make_test_module();

        let mut fns = Vec::new();
        for i in 0..32_i64 {
            let f = compile_add_const(&mut module, &format!("lazy_{i}"), i * 7);
            assert_eq!(f(10), 10 + i * 7);
            fns.push((i, f));
        }
        // Every earlier compiled function must remain callable after later
        // lazy `finalize_definitions()` calls.
        for &(i, f) in &fns {
            assert_eq!(f(100), 100 + i * 7);
        }

        // Readonly data object.
        let readonly_id = module
            .declare_data("ro_const", Linkage::Local, false, false)
            .expect("declare ro");
        let mut readonly_desc = DataDescription::new();
        readonly_desc.define(Box::from(*b"boa-jit-wx-ro"));
        module
            .define_data(readonly_id, &readonly_desc)
            .expect("define ro");

        // Writable data object.
        let writable_id = module
            .declare_data("rw_buf", Linkage::Local, true, false)
            .expect("declare rw");
        let mut writable_desc = DataDescription::new();
        writable_desc.define_zeroinit(64);
        module
            .define_data(writable_id, &writable_desc)
            .expect("define rw");

        module.finalize_definitions().expect("finalize data");

        let (readonly_ptr, readonly_len) = module.get_finalized_data(readonly_id);
        assert_eq!(readonly_len, b"boa-jit-wx-ro".len());
        // SAFETY: `readonly_ptr` points to `readonly_len` finalized readonly bytes.
        let readonly_slice = unsafe { std::slice::from_raw_parts(readonly_ptr, readonly_len) };
        assert_eq!(readonly_slice, b"boa-jit-wx-ro");

        let (writable_ptr, writable_len) = module.get_finalized_data(writable_id);
        assert_eq!(writable_len, 64);
        // SAFETY: `writable_ptr` is a finalized writable allocation of `writable_len` bytes.
        let writable_slice =
            unsafe { std::slice::from_raw_parts_mut(writable_ptr.cast_mut(), writable_len) };
        writable_slice[0] = 0xAB;
        writable_slice[63] = 0xCD;
        assert_eq!(writable_slice[0], 0xAB);
        assert_eq!(writable_slice[63], 0xCD);

        // SAFETY: no compiled function or data pointers are used after this.
        unsafe { module.free_memory() };
    }

    #[test]
    fn slab_bumping_multi_slab_growth_and_oversized_allocation() {
        let mut provider = WxSlabMemoryProvider::new();

        // Repeated small executable allocations stay within a single 256 KiB slab.
        let first = provider
            .allocate(64, 16, MemoryKind::Executable)
            .expect("first alloc");
        provider
            .finalize(BranchProtection::None)
            .expect("first finalize");
        let second = provider
            .allocate(64, 16, MemoryKind::Executable)
            .expect("second alloc");
        provider
            .finalize(BranchProtection::None)
            .expect("second finalize");

        assert_eq!(provider.slab_counts(), (1, 0, 0));
        let delta = second.addr().checked_sub(first.addr()).expect("monotonic");
        assert!(delta < DEFAULT_SLAB_SIZE);
        #[cfg(target_os = "macos")]
        assert_eq!(delta, 64, "macOS MAP_JIT bumps within the same page");

        // Oversized single allocation (> 256 KiB) gets its own dedicated region
        // without discarding remaining space in the active 256 KiB slab.
        let oversized_len = DEFAULT_SLAB_SIZE + 32 * 1024;
        let big = provider
            .allocate(oversized_len, 16, MemoryKind::Executable)
            .expect("oversized alloc");
        assert!(!big.is_null());
        provider
            .finalize(BranchProtection::None)
            .expect("oversized finalize");
        assert_eq!(provider.slab_counts(), (2, 0, 0));

        // Grow beyond 256 KiB across multiple normal allocations to trigger a
        // new 256 KiB slab.
        for _ in 0..10 {
            let ptr = provider
                .allocate(40 * 1024, 16, MemoryKind::Executable)
                .expect("growth alloc");
            assert_eq!(ptr.addr() % 16, 0);
        }
        provider
            .finalize(BranchProtection::None)
            .expect("growth finalize");
        assert!(provider.slab_counts().0 >= 3);

        // Readonly and writable allocations use separate non-executable pools.
        let readonly = provider
            .allocate(128, 8, MemoryKind::ReadOnly)
            .expect("ro alloc");
        // SAFETY: `readonly` is freshly mapped RW until `finalize`.
        unsafe { readonly.write(0x42) };
        let writable = provider
            .allocate(128, 8, MemoryKind::Writable)
            .expect("rw alloc");
        // SAFETY: `writable` is mapped RW.
        unsafe { writable.write(0x99) };
        provider
            .finalize(BranchProtection::None)
            .expect("data finalize");
        assert_eq!(provider.slab_counts().1, 1);
        assert_eq!(provider.slab_counts().2, 1);
        // SAFETY: `readonly` and `writable` remain valid until `free_memory`.
        unsafe {
            assert_eq!(readonly.read(), 0x42);
            writable.write(0x77);
            assert_eq!(writable.read(), 0x77);
            provider.free_memory();
        }
        assert_eq!(provider.slab_counts(), (0, 0, 0));
    }

    #[test]
    fn drop_mid_write_and_panic_restore_execute_mode() {
        struct FreeOnDrop(WxSlabMemoryProvider);
        impl Drop for FreeOnDrop {
            fn drop(&mut self) {
                // SAFETY: allocations inside `self.0` are never used after unwind.
                unsafe { self.0.free_memory() };
            }
        }

        // Compile a live JIT function in a separate module first. On Apple
        // Silicon, executing this `MAP_JIT` function traps if per-thread W^X
        // write-protect is ever left disabled (`0`).
        let mut live_module = make_test_module();
        let live_fn = compile_add_const(&mut live_module, "live_canary", 41);
        assert_eq!(live_fn(1), 42);

        // 1. Unwinding out of a mid-write provider restores execute mode.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut provider = WxSlabMemoryProvider::new();
            let ptr = provider
                .allocate(64, 16, MemoryKind::Executable)
                .expect("alloc");
            // SAFETY: `ptr` is writable until finalized or dropped.
            unsafe { ptr.write(0x00) };
            let _holder = FreeOnDrop(provider);
            panic!("simulated compiler panic mid-write");
        }));
        assert!(panicked.is_err());
        assert_eq!(live_fn(1), 42);

        // 2. Dropping a bare `WxSlabMemoryProvider` (exercising its `Drop`
        // without calling `free_memory`) also restores execute mode.
        let mut provider = WxSlabMemoryProvider::new();
        let _ptr = provider
            .allocate(64, 16, MemoryKind::Executable)
            .expect("alloc");
        drop(provider);
        assert_eq!(live_fn(2), 43);

        // 3. `define_function` without `finalize_definitions` never enters
        // write mode at all, so `live_fn` remains executable immediately.
        let mut aborted_module = make_test_module();
        let mut ctx = aborted_module.make_context();
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        let mut fctx = FunctionBuilderContext::new();
        {
            let mut bcx = FunctionBuilder::new(&mut ctx.func, &mut fctx);
            let block = bcx.create_block();
            bcx.switch_to_block(block);
            bcx.seal_block(block);
            let v = bcx.ins().iconst(types::I64, 7);
            bcx.ins().return_(&[v]);
            bcx.finalize();
        }
        let id = aborted_module
            .declare_function("aborted", Linkage::Local, &ctx.func.signature)
            .expect("declare");
        aborted_module
            .define_function(id, &mut ctx)
            .expect("define");
        // Do NOT call `finalize_definitions()`; live JIT code must still run.
        assert_eq!(live_fn(3), 44);
        // SAFETY: nothing from `aborted_module` was ever executed.
        unsafe { aborted_module.free_memory() };

        // SAFETY: `live_fn` is no longer called after this point.
        unsafe { live_module.free_memory() };
    }

    // Another test can map a new slab at the very same address between
    // munmap and the OS query. Run the mapping checks in their own process.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn slab_protections_and_free_memory_release() {
        const CHILD: &str = "BOA_TEST_SLAB_MAPPINGS";
        const DONE: &str = "slab mapping checks completed";
        if std::env::var_os(CHILD).is_some() {
            check_slab_mappings();
            eprintln!("{DONE}");
            return;
        }

        let module = module_path!().split_once("::").unwrap().1;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", "--nocapture"])
            .arg(format!(
                "{module}::slab_protections_and_free_memory_release"
            ))
            .output()
            .expect("run isolated slab mapping test");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stderr.contains(DONE),
            "isolated mapping test failed or did not run: {}\n{stderr}",
            String::from_utf8_lossy(&output.stdout)
        );
    }

    #[cfg(target_os = "macos")]
    fn check_slab_mappings() {
        const VM_REGION_BASIC_INFO_64: i32 = 9;
        const VM_PROT_READ: i32 = 0x01;
        const VM_PROT_WRITE: i32 = 0x02;
        const VM_PROT_EXECUTE: i32 = 0x04;
        const KERN_SUCCESS: i32 = 0;

        #[repr(C, packed(4))]
        #[derive(Default)]
        struct VmRegionBasicInfo64 {
            protection: i32,
            max_protection: i32,
            inheritance: u32,
            shared: u32,
            reserved: u32,
            offset: u64,
            behavior: i32,
            user_wired_count: u16,
        }

        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_region(
                target_task: u32,
                address: *mut u64,
                size: *mut u64,
                flavor: i32,
                info: *mut i32,
                info_cnt: *mut u32,
                object_name: *mut u32,
            ) -> i32;
        }

        fn query_region(addr: usize) -> Option<(u64, u64, i32)> {
            let mut region_addr = addr as u64;
            let mut region_size = 0_u64;
            let mut info = VmRegionBasicInfo64::default();
            let mut count = u32::try_from(size_of::<VmRegionBasicInfo64>() / size_of::<i32>())
                .expect("small struct");
            let mut object_name = 0_u32;
            // SAFETY: querying our own Mach task's VM map for `region_addr`
            // using the exact packed ABI of `vm_region_basic_info_data_64_t`.
            let kr = unsafe {
                mach_vm_region(
                    mach_task_self_,
                    &raw mut region_addr,
                    &raw mut region_size,
                    VM_REGION_BASIC_INFO_64,
                    (&raw mut info).cast::<i32>(),
                    &raw mut count,
                    &raw mut object_name,
                )
            };
            if kr != KERN_SUCCESS {
                return None;
            }
            Some((region_addr, region_size, info.protection))
        }

        let mut provider = WxSlabMemoryProvider::new();
        let code_ptr = provider
            .allocate(128, 16, MemoryKind::Executable)
            .expect("code alloc");
        let readonly_ptr = provider
            .allocate(128, 16, MemoryKind::ReadOnly)
            .expect("ro alloc");
        let writable_ptr = provider
            .allocate(128, 16, MemoryKind::Writable)
            .expect("rw alloc");
        provider.finalize(BranchProtection::None).expect("finalize");

        let code_addr = code_ptr.addr();
        let (r_start, r_size, code_prot) = query_region(code_addr).expect("code region");
        assert!(r_start <= code_addr as u64 && (code_addr as u64) < r_start + r_size);
        assert_ne!(
            code_prot & VM_PROT_EXECUTE,
            0,
            "code slab must be executable"
        );
        assert_ne!(code_prot & VM_PROT_READ, 0, "code slab must be readable");

        let readonly_addr = readonly_ptr.addr();
        let (r_start, r_size, readonly_prot) = query_region(readonly_addr).expect("ro region");
        assert!(r_start <= readonly_addr as u64 && (readonly_addr as u64) < r_start + r_size);
        assert_eq!(readonly_prot, VM_PROT_READ, "readonly slab must be R-only");

        let writable_addr = writable_ptr.addr();
        let (r_start, r_size, writable_prot) = query_region(writable_addr).expect("rw region");
        assert!(r_start <= writable_addr as u64 && (writable_addr as u64) < r_start + r_size);
        assert_eq!(
            writable_prot,
            VM_PROT_READ | VM_PROT_WRITE,
            "writable slab must be RW and non-executable"
        );

        // SAFETY: no code or data pointers are used after freeing.
        unsafe { provider.free_memory() };

        if let Some((after_start, _, _)) = query_region(code_addr) {
            assert!(
                after_start > code_addr as u64,
                "freed code slab address {code_addr:#x} should be unmapped (got region at {after_start:#x})"
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn check_slab_mappings() {
        fn perms_for(addr: usize) -> Option<String> {
            let maps = std::fs::read_to_string("/proc/self/maps").expect("read process mappings");
            for line in maps.lines() {
                let mut parts = line.split_whitespace();
                let range = parts.next()?;
                let perms = parts.next()?;
                let (start_hex, end_hex) = range.split_once('-')?;
                let start = usize::from_str_radix(start_hex, 16).ok()?;
                let end = usize::from_str_radix(end_hex, 16).ok()?;
                if start <= addr && addr < end {
                    return Some(perms.to_owned());
                }
            }
            None
        }

        let mut provider = WxSlabMemoryProvider::new();
        let code_ptr = provider
            .allocate(128, 16, MemoryKind::Executable)
            .expect("code alloc");
        let readonly_ptr = provider
            .allocate(128, 16, MemoryKind::ReadOnly)
            .expect("ro alloc");
        let writable_ptr = provider
            .allocate(128, 16, MemoryKind::Writable)
            .expect("rw alloc");

        // Before finalize: code pages must be RW (never RWX).
        assert_eq!(perms_for(code_ptr.addr()).as_deref(), Some("rw-p"));

        provider.finalize(BranchProtection::None).expect("finalize");

        // After finalize: code is RX (strict W^X), readonly is R, writable is RW.
        assert_eq!(perms_for(code_ptr.addr()).as_deref(), Some("r-xp"));
        assert_eq!(perms_for(readonly_ptr.addr()).as_deref(), Some("r--p"));
        assert_eq!(perms_for(writable_ptr.addr()).as_deref(), Some("rw-p"));

        let addresses = [code_ptr.addr(), readonly_ptr.addr(), writable_ptr.addr()];
        // SAFETY: no code or data pointers are used after freeing.
        unsafe { provider.free_memory() };
        for addr in addresses {
            assert_eq!(perms_for(addr), None);
        }
    }
}

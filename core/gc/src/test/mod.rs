use crate::BOA_GC;

mod allocation;
mod cell;
mod erased;
mod generations;
mod raw;
mod std_types;
mod trailing;
mod weak;
mod weak_map;

struct Harness;

impl Harness {
    #[track_caller]
    fn assert_collections(o: usize) {
        let collections = BOA_GC.with(|current| {
            let gc = current.borrow();
            gc.runtime.collections
        });

        assert_eq!(collections, o);
    }

    #[track_caller]
    fn assert_empty_gc() {
        let (is_empty, bytes_allocated) = BOA_GC.with(|current| {
            let gc = current.borrow();
            (
                gc.strongs.is_empty()
                    && gc.uncounted_young.is_empty()
                    && !gc.arena.has_nursery_pages()
                    && !gc.arena.has_dirty_uncounted_pages(),
                gc.runtime.bytes_allocated,
            )
        });

        assert!(is_empty);
        assert_eq!(bytes_allocated, 0);
    }

    #[track_caller]
    fn assert_bytes_allocated() {
        let bytes_allocated = BOA_GC.with(|current| {
            let gc = current.borrow();
            gc.runtime.bytes_allocated
        });

        assert!(bytes_allocated > 0);
    }

    #[track_caller]
    fn assert_exact_bytes_allocated(bytes: usize) {
        let bytes_allocated = BOA_GC.with(|current| {
            let gc = current.borrow();
            gc.runtime
                .bytes_allocated
                .saturating_sub(gc.arena.nursery_unused_bytes())
        });
        assert_eq!(bytes_allocated, bytes);
    }
}

/// Turns off the collections of `gc-stress` on this thread, for a test that sets the age of each
/// object with its own collections.
pub(super) fn without_stress() {
    #[cfg(feature = "gc-stress")]
    BOA_GC.with(|gc| gc.borrow_mut().stress = None);
}

#[track_caller]
pub(super) fn run_test(test: impl FnOnce() + Send + 'static) {
    let handle = std::thread::spawn(test);
    handle.join().unwrap();
}

#[test]
fn sweeping_only_blocks_finalization_on_the_sweeping_thread() {
    let sweep = crate::DropGuard::new();
    assert!(!crate::finalizer_safe());
    assert!(std::thread::spawn(crate::finalizer_safe).join().unwrap());
    drop(sweep);
    assert!(crate::finalizer_safe());
}

#[test]
fn concurrent_sweeps_track_each_thread_independently() {
    use std::sync::{Arc, Barrier};

    let barrier = Arc::new(Barrier::new(3));
    let b1 = Arc::clone(&barrier);
    let b2 = Arc::clone(&barrier);

    let t1 = std::thread::spawn(move || {
        assert!(crate::finalizer_safe());
        let sweep = crate::DropGuard::new();
        assert!(!crate::finalizer_safe());
        b1.wait();
        assert!(!crate::finalizer_safe());
        b1.wait();
        drop(sweep);
        assert!(crate::finalizer_safe());
        b1.wait();
        assert!(crate::finalizer_safe());
    });

    let t2 = std::thread::spawn(move || {
        assert!(crate::finalizer_safe());
        let sweep = crate::DropGuard::new();
        assert!(!crate::finalizer_safe());
        b2.wait();
        assert!(!crate::finalizer_safe());
        b2.wait();
        b2.wait();
        // t1 already dropped its guard, t2 is still sweeping.
        assert!(!crate::finalizer_safe());
        drop(sweep);
        assert!(crate::finalizer_safe());
    });

    // Third thread is never sweeping and must always observe finalizer_safe() == true.
    assert!(crate::finalizer_safe());
    barrier.wait();
    assert!(crate::finalizer_safe());
    barrier.wait();
    assert!(crate::finalizer_safe());
    barrier.wait();
    assert!(crate::finalizer_safe());

    t1.join().unwrap();
    t2.join().unwrap();
    assert!(crate::finalizer_safe());
}

#[cfg(all(target_vendor = "apple", target_arch = "aarch64", not(miri)))]
#[test]
fn apple_thread_token_is_nonzero_even_and_unique_per_thread() {
    use std::sync::{Arc, Barrier};

    let main_tok = crate::apple_thread_token();
    assert_ne!(main_tok, 0);
    assert_eq!(main_tok & 7, 0);
    assert_eq!(main_tok, crate::apple_thread_token());

    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..3)
        .map(|_| {
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let tok = crate::apple_thread_token();
                assert_ne!(tok, 0);
                assert_eq!(tok & 7, 0);
                b.wait();
                assert_eq!(tok, crate::apple_thread_token());
                tok
            })
        })
        .collect();

    barrier.wait();
    let mut tokens = vec![main_tok];
    for h in handles {
        tokens.push(h.join().unwrap());
    }
    tokens.sort_unstable();
    tokens.dedup();
    assert_eq!(tokens.len(), 4);
}

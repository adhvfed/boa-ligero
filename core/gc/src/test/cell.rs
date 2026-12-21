mod miri {
    use super::super::run_test;
    use crate::{Gc, GcRef, GcRefCell, GcRefMut};

    #[test]
    fn boa_borrow_mut_test() {
        run_test(|| {
            let v = Gc::new(GcRefCell::new(Vec::new()));

            for _ in 1..=259 {
                let cell = Gc::new(GcRefCell::new([0u8; 10]));
                v.borrow_mut().push(cell);
            }
        });
    }

    #[test]
    fn active_borrows_tracks_all_ref_and_mut_lifetimes() {
        run_test(|| {
            assert!(!crate::jit::has_active_borrows());
            let cell = Gc::new(GcRefCell::new((10_i32, 20_i32)));

            {
                let r1 = cell.borrow();
                assert!(crate::jit::has_active_borrows());
                let r2 = GcRef::clone(&r1);
                let (a, b) = GcRef::map_split(r2, |pair| (&pair.0, &pair.1));
                assert_eq!(*a + *b, 30);
                let mapped = GcRef::map(r1, |pair| &pair.0);
                assert_eq!(*mapped, 10);
                drop(a);
                assert!(crate::jit::has_active_borrows());
                drop(b);
                assert!(crate::jit::has_active_borrows());
                drop(mapped);
            }
            assert!(!crate::jit::has_active_borrows());

            {
                let m = cell.borrow_mut();
                assert!(crate::jit::has_active_borrows());
                let mut m2 = GcRefMut::map(m, |pair| &mut pair.1);
                *m2 = 99;
                assert!(crate::jit::has_active_borrows());
                drop(m2);
            }
            assert!(!crate::jit::has_active_borrows());
            assert_eq!(cell.borrow().1, 99);
            assert!(!crate::jit::has_active_borrows());
        });
    }
}

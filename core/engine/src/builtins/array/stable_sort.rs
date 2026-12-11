//! A stable sort for a comparison that a script supplies.
//!
//! The comparison of a script can contradict itself: it can say that `a` is
//! less than `b` and that `b` is less than `a`. The sorts of the standard
//! library panic when they find such a comparison. This sort returns some
//! order of the items for every comparison, and it stops at the first error.

use std::cmp::Ordering;

/// Sorts `items` with `compare`. Items that compare as equal keep their order.
///
/// The sort finds the runs of `items` that are in order already, and then
/// merges runs that are next to each other until one run is left. A list in
/// ascending or in descending order takes one comparison for each item.
///
/// # Errors
///
/// Returns the first error of `compare`. `items` then has its order from
/// before the call.
pub(super) fn stable_sort_by<T, E>(
    items: &mut Vec<T>,
    mut compare: impl FnMut(&T, &T) -> Result<Ordering, E>,
) -> Result<(), E> {
    let len = items.len();
    if len < 2 {
        return Ok(());
    }

    // The sort moves indices into `items`, and moves the items once at the end.
    let mut order: Vec<usize> = (0..len).collect();

    // Each run is `order[run_bounds[n]..run_bounds[n + 1]]`.
    let mut run_bounds = Vec::new();
    let mut start = 0;
    while start < len {
        run_bounds.push(start);
        let mut end = start + 1;
        if end < len {
            let descending = compare(&items[end], &items[end - 1])? == Ordering::Less;
            end += 1;
            while end < len
                && (compare(&items[end], &items[end - 1])? == Ordering::Less) == descending
            {
                end += 1;
            }
            // Each item of a descending run is less than the item before it,
            // so no two of them are equal, and the reverse keeps the sort stable.
            if descending {
                order[start..end].reverse();
            }
        }
        start = end;
    }
    run_bounds.push(len);

    let mut merged = Vec::with_capacity(len);
    while run_bounds.len() > 2 {
        merged.clear();
        let mut merged_bounds = Vec::with_capacity(run_bounds.len() / 2 + 2);
        // `run_bounds[first]` starts the left run of a pair, and the last
        // bound is the end of the list.
        for first in (0..run_bounds.len() - 1).step_by(2) {
            let (left_start, middle) = (run_bounds[first], run_bounds[first + 1]);
            merged_bounds.push(left_start);
            // The last run of an odd number of runs has no run to its right.
            let right_end = run_bounds.get(first + 2).copied().unwrap_or(middle);
            let (mut left, mut right) = (left_start, middle);
            while left < middle && right < right_end {
                // The right item goes first only when it is less, so that
                // equal items stay in their order.
                if compare(&items[order[right]], &items[order[left]])? == Ordering::Less {
                    merged.push(order[right]);
                    right += 1;
                } else {
                    merged.push(order[left]);
                    left += 1;
                }
            }
            merged.extend_from_slice(&order[left..middle]);
            merged.extend_from_slice(&order[right..right_end]);
        }
        merged_bounds.push(len);
        std::mem::swap(&mut order, &mut merged);
        run_bounds = merged_bounds;
    }

    let mut unsorted: Vec<Option<T>> = items.drain(..).map(Some).collect();
    items.extend(order.into_iter().filter_map(|index| unsorted[index].take()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::stable_sort_by;
    use std::cmp::Ordering;
    use std::convert::Infallible;

    /// A source of numbers that gives the same sequence in every run.
    struct Numbers(u64);

    impl Numbers {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }

    fn sorted<T: Clone>(items: &[T], compare: impl Fn(&T, &T) -> Ordering) -> Vec<T> {
        let mut items = items.to_vec();
        stable_sort_by(&mut items, |a, b| Ok::<_, Infallible>(compare(a, b))).unwrap();
        items
    }

    #[test]
    fn a_list_sorts_as_the_stable_sort_of_the_standard_library_does() {
        let mut numbers = Numbers(7);
        for len in (0..70).chain([257, 1000]) {
            for keys in [2, 10, 1_000_000] {
                // The second number tells equal keys apart.
                let items: Vec<(u64, usize)> = (0..len)
                    .map(|place| (numbers.next() % keys, place))
                    .collect();
                let mut expected = items.clone();
                expected.sort_by_key(|item| item.0);
                assert_eq!(sorted(&items, |a, b| a.0.cmp(&b.0)), expected);
            }
        }
    }

    #[test]
    fn a_list_in_order_takes_one_comparison_for_each_item() {
        for items in [(0..1000).collect::<Vec<_>>(), (0..1000).rev().collect()] {
            let mut items = items;
            let mut comparisons = 0;
            stable_sort_by(&mut items, |a, b| {
                comparisons += 1;
                Ok::<_, Infallible>(a.cmp(b))
            })
            .unwrap();
            assert_eq!(items, (0..1000).collect::<Vec<_>>());
            assert_eq!(comparisons, 999);
        }
    }

    #[test]
    fn a_comparison_that_contradicts_itself_gives_the_same_items_in_some_order() {
        let mut numbers = Numbers(11);
        let mut answers: [Box<dyn FnMut() -> Ordering>; 3] = [
            Box::new(|| Ordering::Less),
            Box::new(|| Ordering::Greater),
            Box::new(move || {
                [Ordering::Less, Ordering::Equal, Ordering::Greater][numbers.next() as usize % 3]
            }),
        ];
        for answer in &mut answers {
            for len in [2, 3, 21, 64, 1000] {
                let mut items: Vec<usize> = (0..len).collect();
                stable_sort_by(&mut items, |_, _| Ok::<_, Infallible>(answer())).unwrap();
                items.sort_unstable();
                assert_eq!(items, (0..len).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn an_error_of_the_comparison_stops_the_sort_and_keeps_the_order() {
        let mut numbers = Numbers(3);
        let items: Vec<u64> = (0..500).map(|_| numbers.next() % 100).collect();
        for comparisons_before_the_error in [0, 1, 250, 600, 2000] {
            let mut sorted = items.clone();
            let mut comparisons = 0;
            let result = stable_sort_by(&mut sorted, |a, b| {
                if comparisons == comparisons_before_the_error {
                    return Err("stop");
                }
                comparisons += 1;
                Ok(a.cmp(b))
            });
            assert_eq!(result, Err("stop"));
            assert_eq!(comparisons, comparisons_before_the_error);
            assert_eq!(sorted, items);
        }
    }
}

//! A sort that ends where the query it runs for is stopped.

use alloc::vec::Vec;
use core::cmp::Ordering;

use super::Meter;

/// Short enough to be sorted where they are, without allocating.
const RUN: usize = 16;

/// Bytes [`sort_metered`] allocates to sort `count` items of `T`.
pub const fn sort_bytes<T>(count: usize) -> u64 {
    if count <= RUN {
        return 0;
    }
    (count * core::mem::size_of::<T>()) as u64
}

/// Sorts `items` by `compare`, equal ones staying in the order they came. Each
/// comparison of a merge is a unit of work of `meter`, which `compare` is
/// given to report its own to. The caller pays for the [`sort_bytes`] of them.
///
/// The library's sorts cannot be left halfway, and a comparator that stopped
/// answering truly would break the order they rely on.
///
/// # Errors
///
/// What `meter` or `compare` stopped with; the items are left in no
/// particular order, some of them perhaps twice.
pub fn sort_metered<T: Copy, M: Meter>(
    items: &mut Vec<T>,
    meter: &mut M,
    mut compare: impl FnMut(&T, &T, &mut M) -> Result<Ordering, M::Stop>,
) -> Result<(), M::Stop> {
    for run in items.chunks_mut(RUN) {
        meter.work(run.len() as u64)?;
        for next in 1..run.len() {
            let item = run[next];
            let mut at = next;
            while at > 0 && compare(&item, &run[at - 1], meter)?.is_lt() {
                run[at] = run[at - 1];
                at -= 1;
            }
            run[at] = item;
        }
    }
    if items.len() <= RUN {
        return Ok(());
    }
    let mut merged: Vec<T> = Vec::with_capacity(items.len());
    let mut width = RUN;
    while width < items.len() {
        merged.clear();
        for pair in items.chunks(2 * width) {
            let (mut left, mut right) = pair.split_at(width.min(pair.len()));
            // Runs already in order, as of rows that came sorted, are not
            // compared through.
            let ordered = match (left.last(), right.first()) {
                (Some(last), Some(first)) => compare(last, first, meter)?.is_le(),
                _ => true,
            };
            meter.work(1)?;
            while !ordered && let (Some(one), Some(other)) = (left.first(), right.first()) {
                meter.work(1)?;
                if compare(other, one, meter)?.is_lt() {
                    merged.push(*other);
                    right = &right[1..];
                } else {
                    merged.push(*one);
                    left = &left[1..];
                }
            }
            merged.extend_from_slice(left);
            merged.extend_from_slice(right);
        }
        core::mem::swap(items, &mut merged);
        width *= 2;
    }
    Ok(())
}

/// Moves `items` so that each place `at` holds the one that was at
/// `order[at]`, a permutation; `order` is used up. Each item moves once, a
/// unit of work of `meter`.
///
/// # Errors
///
/// What `meter` stopped with; the items are left in no particular order.
pub fn put_in_order<T, M: Meter>(
    items: &mut [T],
    order: &mut [usize],
    meter: &mut M,
) -> Result<(), M::Stop> {
    for start in 0..order.len() {
        let mut at = start;
        loop {
            meter.work(1)?;
            let from = core::mem::replace(&mut order[at], at);
            if from == start {
                break;
            }
            // What was here waits at `from`, the place filled next.
            items.swap(at, from);
            at = from;
        }
    }
    Ok(())
}

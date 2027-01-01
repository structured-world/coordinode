//! Run-length coalescing of delete mutations into range deletes.
//!
//! A bulk delete ("delete all relationships between these nodes", drop an edge
//! type / index / shard keyspace) produces many [`Mutation::Delete`] of
//! consecutive keys. Recording each as its own point tombstone bloats the Raft
//! payload / oplog / PITR log and the LSM tombstone count. This pass folds a
//! proposal's deletes into a mix of point deletes and [`Mutation::RemoveRange`],
//! where a range covers a maximal run of bytewise-consecutive, equal-length keys
//! in one partition.
//!
//! Runs ONLY within a dense contiguous prefix — a range is emitted solely for a
//! run where each key is the immediate byte successor of the previous one and
//! all keys share the same length, so it never spans a gap holding a surviving
//! key. Each CoordiNode partition holds a single fixed-width key family, so a
//! per-partition run has no intermediate key of a different length: the range is
//! an exact encoding of "delete exactly these keys". Non-delete mutations and
//! short runs pass through unchanged, preserving order.

use super::proposal::{DerivedIndexWork, DerivedSource, Mutation};

/// Default minimum run length to coalesce into a range. Shorter runs stay point
/// deletes (a 2-3 key range tombstone is not worth its read cost).
pub const DEFAULT_MIN_RUN: usize = 4;

/// Turn `key` into its immediate same-length byte successor (big-endian + 1).
/// False, with `key` as it was, when every byte is `0xFF` (the successor
/// needs an extra byte).
fn advance(key: &mut [u8]) -> bool {
    let Some(at) = key.iter().rposition(|byte| *byte != 0xFF) else {
        return false;
    };
    key[at] += 1;
    key[at + 1..].fill(0x00);
    true
}

/// Is `b` the immediate same-length successor of `a`?
fn is_adjacent(a: &[u8], b: &[u8]) -> bool {
    let Some(at) = a.iter().rposition(|byte| *byte != 0xFF) else {
        return false;
    };
    a.len() == b.len()
        && b[at] == a[at] + 1
        && a[..at] == b[..at]
        && b[at + 1..].iter().all(|byte| *byte == 0x00)
}

/// The position after the run of deletes of consecutive keys in one partition
/// that starts at `start`; the one after `start` for any other mutation.
fn run_end(mutations: &[Mutation], start: usize) -> usize {
    let mut end = start + 1;
    if let Mutation::Delete { partition, key } = &mutations[start] {
        let mut last = key;
        while let Some(Mutation::Delete {
            partition: next_partition,
            key: next,
        }) = mutations.get(end)
            && next_partition == partition
            && is_adjacent(last, next)
        {
            last = next;
            end += 1;
        }
    }
    end
}

/// The range covering exactly the keys `run` deletes, made of its first and
/// last key. `None`, with `run` as it was, when the last key has no
/// same-length successor to end the range with.
fn range_of(run: &mut [Mutation]) -> Option<Mutation> {
    let [
        Mutation::Delete { partition, key },
        ..,
        Mutation::Delete { key: last, .. },
    ] = run
    else {
        return None;
    };
    advance(last).then(|| Mutation::RemoveRange {
        partition: *partition,
        start: core::mem::take(key),
        end: core::mem::take(last),
    })
}

/// Coalesce a proposal's mutations: dense runs of point deletes within a
/// partition become [`Mutation::RemoveRange`]; everything else is preserved in
/// order. `min_run <= 1` is treated as 2 (a single key is never a range).
///
/// Non-delete mutations (`Put` / `Merge` / existing `RemoveRange`) act as run
/// boundaries and pass through untouched, so deletes are only ever coalesced
/// among themselves and the proposal's apply order is preserved. DERIVED work
/// that names a record by its position is renumbered to that record's new
/// position.
///
/// What is kept is moved into its place, never copied: a unit holds every
/// record it writes whole.
pub fn coalesce_delete_mutations(mut mutations: Vec<Mutation>, min_run: usize) -> Vec<Mutation> {
    let min_run = min_run.max(2);
    // For each folded run, the input position after it and the positions
    // removed up to there; empty unless a run folds.
    let mut folded: Vec<(usize, usize)> = Vec::new();
    // Those before `kept` are the output so far; the ones from there to `at`
    // are what folded runs left.
    let (mut kept, mut at) = (0, 0);
    while at < mutations.len() {
        let end = run_end(&mutations, at);
        if end - at >= min_run
            && let Some(range) = range_of(&mut mutations[at..end])
        {
            mutations[kept] = range;
            kept += 1;
            folded.push((end, end - kept));
        } else {
            for from in at..end {
                if let Mutation::Derive(DerivedIndexWork {
                    new: DerivedSource::UnitRecord(ordinal),
                    ..
                }) = &mut mutations[from]
                {
                    *ordinal = renumbered(*ordinal, &folded);
                }
                mutations.swap(kept, from);
                kept += 1;
            }
        }
        at = end;
    }
    mutations.truncate(kept);
    mutations
}

/// The output position of the input position `ordinal`, given the runs
/// `folded` before it. A record source names a put, never a folded delete,
/// so the position is past every run it is shifted by and the result stays
/// non-negative.
fn renumbered(ordinal: u32, folded: &[(usize, usize)]) -> u32 {
    let at = ordinal as usize;
    let before = folded.partition_point(|&(after, _)| after <= at);
    let removed = before.checked_sub(1).map_or(0, |last| folded[last].1);
    // `removed` counts positions below `ordinal`, which is a u32.
    (at - removed) as u32
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

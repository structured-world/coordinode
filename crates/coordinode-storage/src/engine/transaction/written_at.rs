//! Looking a transaction's own writes up by a key that is lent, not copied.

use core::borrow::Borrow;
use core::cmp::Ordering;
use core::ops::Bound;

use super::{Partition, WriteBuffer};

/// Where a record is, whoever holds its key.
trait RecordAt {
    fn at(&self) -> (Partition, &[u8]);
}

impl RecordAt for (Partition, Vec<u8>) {
    fn at(&self) -> (Partition, &[u8]) {
        (self.0, &self.1)
    }
}

impl RecordAt for (Partition, &[u8]) {
    fn at(&self) -> (Partition, &[u8]) {
        *self
    }
}

// In the order of the owned keys, as `Borrow` asks.
impl Ord for dyn RecordAt + '_ {
    fn cmp(&self, other: &Self) -> Ordering {
        self.at().cmp(&other.at())
    }
}

impl PartialOrd for dyn RecordAt + '_ {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for dyn RecordAt + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.at() == other.at()
    }
}

impl Eq for dyn RecordAt + '_ {}

impl<'a> Borrow<dyn RecordAt + 'a> for (Partition, Vec<u8>) {
    fn borrow(&self) -> &(dyn RecordAt + 'a) {
        self
    }
}

/// The write under `key`: `None` when there is none, `Some(None)` for a
/// removal.
pub(super) fn written_at<'w>(
    writes: &'w WriteBuffer,
    part: Partition,
    key: &[u8],
) -> Option<&'w Option<Vec<u8>>> {
    writes.get(&(part, key) as &dyn RecordAt)
}

/// The writes of `part` from `start` on, and those of the partitions after it.
pub(super) fn written_from<'w>(
    writes: &'w WriteBuffer,
    part: Partition,
    start: &[u8],
) -> impl Iterator<Item = (&'w (Partition, Vec<u8>), &'w Option<Vec<u8>>)> + use<'w> {
    let start = (part, start);
    let from: &dyn RecordAt = &start;
    writes.range::<dyn RecordAt, _>((Bound::Included(from), Bound::Unbounded))
}

#[cfg(test)]
mod tests;

//! The document deltas a transaction stages for node records.

use core::mem::size_of;
use core::ops::Bound;
use std::collections::BTreeMap;

/// Bytes of the place a delta was staged at, which end its key in the map.
const PLACE: usize = size_of::<u64>();

/// Encoded document deltas by the record they change, a record's own in the
/// order they were staged: a reader finds those of the record it reads by its
/// key, however many others are staged.
#[derive(Debug, Default)]
pub struct NodeDeltas {
    /// Each operand under its record's key followed by its place, big-endian:
    /// the places of one record sort as they were given out, and the key ends
    /// where the last eight bytes begin.
    staged: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The place the next one takes.
    next: u64,
}

/// The record's key and the place a staged key is made of.
fn split(staged: &[u8]) -> (&[u8], u64) {
    match staged.split_last_chunk::<PLACE>() {
        Some((key, place)) => (key, u64::from_be_bytes(*place)),
        // Every key in the map ends in its place.
        None => (staged, 0),
    }
}

impl NodeDeltas {
    /// How many deltas are staged.
    pub fn len(&self) -> usize {
        self.staged.len()
    }

    /// Whether none is staged.
    pub fn is_empty(&self) -> bool {
        self.staged.is_empty()
    }

    /// The deltas of the record at `key`, in the order they were staged.
    pub fn of<'s>(&'s self, key: &'s [u8]) -> impl Iterator<Item = &'s [u8]> + Clone + 's {
        self.staged
            .range::<[u8], _>((Bound::Included(key), Bound::Unbounded))
            .take_while(move |(staged, _)| staged.starts_with(key))
            // A longer key that begins with this one is another record's.
            .filter(move |(staged, _)| staged.len() == key.len() + PLACE)
            .map(|(_, operand)| operand.as_slice())
    }

    /// Every delta with the key of its record: the records in key order, each
    /// one's deltas in the order they were staged.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        self.staged
            .iter()
            .map(|(staged, operand)| (split(staged).0, operand.as_slice()))
    }

    /// Bytes `key` takes once it is staged under.
    pub(crate) fn key_bytes(key: &Vec<u8>) -> usize {
        key.capacity().max(key.len() + PLACE)
    }

    /// The place the next delta takes, past that of every one staged.
    pub(crate) fn next_place(&self) -> u64 {
        self.next
    }

    /// Stage `operand` for the record at `key`, after every other one.
    pub(crate) fn push(&mut self, mut key: Vec<u8>, operand: Vec<u8>) {
        key.reserve_exact(PLACE);
        key.extend_from_slice(&self.next.to_be_bytes());
        // One a nanosecond takes centuries to run out of places.
        self.next += 1;
        self.staged.insert(key, operand);
    }

    /// Take out the deltas of the record at `key`, telling `gone` the place
    /// each was staged at, the bytes allocated for its key and operand, and
    /// the length of the operand.
    pub(crate) fn remove(&mut self, key: &[u8], mut gone: impl FnMut(u64, usize, usize)) {
        // The common write has none, and pays for no search bounds.
        if self.of(key).next().is_none() {
            return;
        }
        let last = [key, &[0xff; PLACE]].concat();
        for (staged, operand) in self.staged.extract_if(key.to_vec()..=last, |staged, _| {
            staged.len() == key.len() + PLACE
        }) {
            let allocated = staged.capacity() + operand.capacity();
            gone(split(&staged).1, allocated, operand.len());
        }
    }

    /// Every delta with the key of its record, as [`Self::iter`] orders them,
    /// leaving none.
    pub(crate) fn take(&mut self) -> impl Iterator<Item = (Vec<u8>, Vec<u8>)> + use<> {
        core::mem::take(&mut self.staged)
            .into_iter()
            .map(|(mut key, operand)| {
                key.truncate(split(&key).0.len());
                (key, operand)
            })
    }
}

#[cfg(test)]
mod tests;

//! The revision a stored record carries: the commit timestamp of the write
//! that produced its value, kept in the value's bytes.
//!
//! A record's physical sequence number does not name its write once storage
//! has rewritten the record: a bottommost compaction settles old entries to
//! sequence number zero, and installing a copy of a partition writes its rows
//! at a sequence number of the install's choosing. So every value of a key
//! outside the reserved namespace, in a partition whose records are replaced
//! rather than folded, ends with the eight little-endian bytes of the
//! timestamp of the commit that wrote it. A copy of the row copies the stamp;
//! an ordinary write stamps its own commit. Readers of values see the payload
//! only; [`super::core::StorageEngine::record_version`] reads the stamp.

use std::io::Read as _;

use lsm_tree::UserValue;

use super::coverage;
use super::partition::Partition;

/// The length of the stamp at the end of a stamped value.
pub(crate) const STAMP_LEN: usize = 8;

/// The revision of a record whose original commit timestamp is not known:
/// no commit is ever at timestamp zero, so it names none. As a write
/// condition it names that state of the record, which ends at its next write.
pub const UNKNOWN: u64 = 0;

/// What a reader of records keeps of each one's revision: nothing (`()`), or
/// the revision itself ([`Revision`]). A read generic over it is compiled
/// once for each, so a reader that asks for no revision takes none, stores
/// none and tests nothing per record.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not say what a reader keeps of a record's revision",
    label = "not a revision slot",
    note = "pass `()` for a reader that needs no revisions, `Revision` for one that does"
)]
pub trait KeepRevision: Copy {
    /// A record's value as a page of a scan holds it, copied out of storage.
    type Paged;

    /// Keep what `revision` gives, asked only by a reader that keeps it.
    fn keep(revision: impl FnOnce() -> u64) -> Self;

    /// The copy of `value` a page holds, with what this keeps of its
    /// revision.
    fn page(self, value: &[u8]) -> Self::Paged;

    /// The value in `paged`.
    fn value(paged: &Self::Paged) -> &[u8];

    /// What `paged` keeps of the value's revision.
    fn of_paged(paged: &Self::Paged) -> Self;
}

impl KeepRevision for () {
    type Paged = Vec<u8>;

    #[inline]
    fn keep(_: impl FnOnce() -> u64) -> Self {}

    #[inline]
    fn page(self, value: &[u8]) -> Vec<u8> {
        value.to_vec()
    }

    #[inline]
    fn value(paged: &Vec<u8>) -> &[u8] {
        paged
    }

    #[inline]
    fn of_paged(_: &Vec<u8>) -> Self {}
}

/// The revision a record was read with: the timestamp of the commit that
/// wrote the value read, or [`UNKNOWN`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Revision(pub u64);

impl KeepRevision for Revision {
    type Paged = (Vec<u8>, Revision);

    #[inline]
    fn keep(revision: impl FnOnce() -> u64) -> Self {
        Self(revision())
    }

    #[inline]
    fn page(self, value: &[u8]) -> Self::Paged {
        (value.to_vec(), self)
    }

    #[inline]
    fn value(paged: &Self::Paged) -> &[u8] {
        &paged.0
    }

    #[inline]
    fn of_paged(paged: &Self::Paged) -> Self {
        paged.1
    }
}

/// Whether the value stored at `key` of `part` carries a stamp.
#[inline]
pub(crate) fn stamped(part: Partition, key: &[u8]) -> bool {
    part.carries_revision() && !coverage::is_reserved(key)
}

/// `payload` followed by the stamp of `revision`: a stored value for a test
/// to compare with or to hand a merge.
#[cfg(test)]
pub(crate) fn stamp(payload: &[u8], revision: u64) -> Vec<u8> {
    let mut value = Vec::with_capacity(payload.len() + STAMP_LEN);
    value.extend_from_slice(payload);
    append_stamp(&mut value, revision);
    value
}

/// Stamp the payload in `value` with `revision`, in place.
#[inline]
pub(crate) fn append_stamp(value: &mut Vec<u8>, revision: u64) {
    value.extend_from_slice(&revision.to_le_bytes());
}

/// The bytes an ordinary write of `payload` at `key` of `part` stores: the
/// payload stamped with `revision`, the write's commit timestamp, when the
/// key carries one, and the payload itself otherwise. It is made in the
/// buffer the tree keeps: hand it over by value, and a second key written the
/// same value a clone, which shares it.
///
/// # Errors
///
/// None in practice: both parts lie in memory and are as long as told.
#[inline]
pub(crate) fn stored(
    part: Partition,
    key: &[u8],
    payload: &[u8],
    revision: u64,
) -> lsm_tree::Result<UserValue> {
    if !stamped(part, key) {
        return Ok(payload.into());
    }
    let stamp = revision.to_le_bytes();
    let mut parts = payload.chain(stamp.as_slice());
    Ok(UserValue::from_reader(
        &mut parts,
        payload.len() + STAMP_LEN,
    )?)
}

/// A stamped value's payload and revision, or `None` for a value too short
/// to hold a stamp, which no stamped write produces.
#[inline]
pub(crate) fn split(value: &[u8]) -> Option<(&[u8], u64)> {
    let at = value.len().checked_sub(STAMP_LEN)?;
    let (payload, stamp) = value.split_at(at);
    let stamp: [u8; STAMP_LEN] = stamp.try_into().ok()?;
    Some((payload, u64::from_le_bytes(stamp)))
}

/// A stamped value's payload.
///
/// # Errors
///
/// The value is too short to hold a stamp: the stored bytes are not a
/// record this engine wrote.
#[inline]
pub(crate) fn payload_of(value: &[u8]) -> lsm_tree::Result<&[u8]> {
    split(value)
        .map(|(payload, _)| payload)
        .ok_or(lsm_tree::Error::InvalidHeader(
            "a stored record is shorter than its revision stamp",
        ))
}

/// What `value`, stored at `key` of `part`, holds: its payload, in place, and
/// its revision, [`UNKNOWN`] for a key whose values carry none.
///
/// # Errors
///
/// As [`payload_of`].
#[inline]
pub(crate) fn record_of<'v>(
    part: Partition,
    key: &[u8],
    value: &'v [u8],
) -> lsm_tree::Result<(&'v [u8], u64)> {
    if !stamped(part, key) {
        return Ok((value, UNKNOWN));
    }
    split(value).ok_or(lsm_tree::Error::InvalidHeader(
        "a stored record is shorter than its revision stamp",
    ))
}

/// The payload of `value` read at `key` of `part`, copied out of the tree's
/// buffer: what a point read hands its caller.
///
/// # Errors
///
/// As [`payload_of`].
#[inline]
pub(crate) fn user_bytes(
    part: Partition,
    key: &[u8],
    value: Option<lsm_tree::UserValue>,
) -> lsm_tree::Result<Option<bytes::Bytes>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let payload = if stamped(part, key) {
        payload_of(&value)?
    } else {
        &value
    };
    Ok(Some(bytes::Bytes::copy_from_slice(payload)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

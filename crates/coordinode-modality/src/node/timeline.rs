//! A temporal node's timeline over valid time, as one transaction sees it:
//! the logical pieces each instant belongs to (a positive state, a deletion,
//! or nothing) and the end of the state active at an instant.
//!
//! Read from the canonical versions in the node history partition, the
//! transaction's own staged versions over its snapshot: the view is
//! complete whether or not any copy of the node exists elsewhere. Adjacent
//! pieces with the same observable state are one logical piece: a boundary
//! the storage keeps (a version start that changes nothing) is not a
//! logical end.

use coordinode_core::graph::node::{NodeId, NodeRecord, VersionBounds, temporal_node_id_prefix};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use crate::error::{StoreError, StoreResult};

/// The field ids of the properties that bound a version's valid time; `None`
/// for a name no record carries yet, which then sets nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TimelineFields {
    /// The exclusive valid end.
    pub valid_to: Option<u32>,
    /// The deletion mark.
    pub deleted: Option<u32>,
}

/// What a timeline holds over one piece of valid time.
#[derive(Debug, Clone, PartialEq)]
pub enum PieceState {
    /// A live state.
    Positive(NodeRecord),
    /// The node is deleted over the piece.
    Deleted,
    /// No version covers the piece: before the first, after the last one
    /// ended, or in a gap between two.
    Absent,
}

/// One piece of a timeline: a half-open valid-time interval over which the
/// timeline holds one state.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelinePiece {
    /// Where the piece starts; `None` from the beginning of time.
    pub from: Option<i64>,
    /// Where it ends, exclusive; `None` for good.
    pub until: Option<i64>,
    /// The version the piece's state is read from, by its valid start: the
    /// exact base a correction reconstructs it from. `None` for absence.
    pub base: Option<i64>,
    /// The state.
    pub state: PieceState,
}

/// Where the state active at an instant ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateEnd {
    /// The state is positive and holds for good: an ordinary SET without a
    /// range may apply from the instant on.
    Unbounded,
    /// The state is positive and ends here, exclusive: whatever follows
    /// (another state, a deletion or nothing) is a logical boundary.
    Ends(i64),
    /// The state at the instant is a deletion or nothing.
    NotPositive,
}

fn bounds_of(record: &NodeRecord, fields: TimelineFields) -> VersionBounds {
    VersionBounds::of(record, fields.valid_to, fields.deleted)
}

/// A piece's state over records held either by value or by reference.
enum RawState<R> {
    Positive(R),
    Deleted,
    Absent,
}

/// A piece over records held either by value or by reference.
struct RawPiece<R> {
    from: Option<i64>,
    until: Option<i64>,
    base: Option<i64>,
    state: RawState<R>,
}

/// Whether two pieces hold one observable state: the same kind, and for a
/// positive state the same record apart from the properties that bound the
/// version's valid time, which describe the piece rather than the state.
fn same_state<R: core::borrow::Borrow<NodeRecord>>(
    a: &RawState<R>,
    b: &RawState<R>,
    fields: TimelineFields,
) -> bool {
    match (a, b) {
        (RawState::Positive(a), RawState::Positive(b)) => {
            let observable = |record: &NodeRecord| {
                let mut record = record.clone();
                for field in [fields.valid_to, fields.deleted].into_iter().flatten() {
                    record.props.remove(&field);
                }
                record
            };
            observable(a.borrow()) == observable(b.borrow())
        }
        (RawState::Deleted, RawState::Deleted) | (RawState::Absent, RawState::Absent) => true,
        _ => false,
    }
}

/// The pieces of the timeline `versions` (`(valid_from, record)` in
/// ascending valid start order) over all of valid time, adjacent pieces of
/// one observable state merged.
pub fn pieces_of(versions: Vec<(i64, NodeRecord)>, fields: TimelineFields) -> Vec<TimelinePiece> {
    raw_pieces(versions, fields)
        .into_iter()
        .map(|p| TimelinePiece {
            from: p.from,
            until: p.until,
            base: p.base,
            state: match p.state {
                RawState::Positive(record) => PieceState::Positive(record),
                RawState::Deleted => PieceState::Deleted,
                RawState::Absent => PieceState::Absent,
            },
        })
        .collect()
}

/// The valid time a positive logical piece covers, and the version its state
/// is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coverage {
    /// Where the piece starts; `None` from the beginning of time.
    pub from: Option<i64>,
    /// Where it ends, exclusive; `None` for good.
    pub until: Option<i64>,
    /// The valid start of the version the state is read from.
    pub base: i64,
}

/// The coverage of the positive piece of `versions` holding `at`, read from
/// the versions in place; `None` when the state at `at` is a deletion or
/// nothing.
pub fn covering(
    versions: &[(i64, NodeRecord)],
    at: i64,
    fields: TimelineFields,
) -> Option<Coverage> {
    let by_ref = versions.iter().map(|(vf, record)| (*vf, record)).collect();
    raw_pieces(by_ref, fields)
        .into_iter()
        .find(|p| p.from.is_none_or(|f| f <= at) && p.until.is_none_or(|u| at < u))
        .and_then(|p| match (p.state, p.base) {
            (RawState::Positive(_), Some(base)) => Some(Coverage {
                from: p.from,
                until: p.until,
                base,
            }),
            _ => None,
        })
}

fn raw_pieces<R: core::borrow::Borrow<NodeRecord>>(
    versions: Vec<(i64, R)>,
    fields: TimelineFields,
) -> Vec<RawPiece<R>> {
    let mut pieces: Vec<RawPiece<R>> = Vec::with_capacity(versions.len() * 2 + 1);
    let mut push = |piece: RawPiece<R>| {
        // An empty interval holds no instant.
        if let (Some(from), Some(until)) = (piece.from, piece.until)
            && from >= until
        {
            return;
        }
        if let Some(last) = pieces.last_mut()
            && last.until == piece.from
            && same_state(&last.state, &piece.state, fields)
        {
            last.until = piece.until;
            return;
        }
        pieces.push(piece);
    };
    let starts: Vec<i64> = versions.iter().map(|(vf, _)| *vf).collect();
    let mut cursor: Option<i64> = None;
    for (at, (valid_from, record)) in versions.into_iter().enumerate() {
        // Absence before this version, from where the timeline last ended.
        push(RawPiece {
            from: cursor,
            until: Some(valid_from),
            base: None,
            state: RawState::Absent,
        });
        let next = starts.get(at + 1).copied();
        let bounds = bounds_of(record.borrow(), fields);
        let until = match (bounds.valid_to, next) {
            (Some(end), Some(next)) => Some(end.min(next)),
            (end, next) => end.or(next),
        };
        push(RawPiece {
            from: Some(valid_from),
            until,
            base: Some(valid_from),
            state: if bounds.deleted {
                RawState::Deleted
            } else {
                RawState::Positive(record)
            },
        });
        // A version ending at or before its own start holds nothing; the
        // timeline resumes from that start.
        let Some(until) = until else {
            return pieces;
        };
        cursor = Some(until.max(valid_from));
    }
    push(RawPiece {
        from: cursor,
        until: None,
        base: None,
        state: RawState::Absent,
    });
    pieces
}

/// The pieces of `pieces` within `[from, until)`, cut at its ends.
pub fn clip(
    pieces: Vec<TimelinePiece>,
    from: Option<i64>,
    until: Option<i64>,
) -> Vec<TimelinePiece> {
    let before = |a: Option<i64>, b: Option<i64>| match (a, b) {
        (Some(a), Some(b)) => a < b,
        _ => true,
    };
    pieces
        .into_iter()
        .filter(|p| before(p.from, until) && before(from, p.until))
        .map(|mut p| {
            if let Some(from) = from
                && p.from.is_none_or(|f| f < from)
            {
                p.from = Some(from);
            }
            if let Some(until) = until
                && p.until.is_none_or(|u| u > until)
            {
                p.until = Some(until);
            }
            p
        })
        .collect()
}

/// Where the state active at `at` ends, from the merged `pieces`.
pub fn end_at(pieces: &[TimelinePiece], at: i64) -> StateEnd {
    let covering = pieces
        .iter()
        .find(|p| p.from.is_none_or(|f| f <= at) && p.until.is_none_or(|u| at < u));
    match covering {
        Some(TimelinePiece {
            state: PieceState::Positive(_),
            until: None,
            ..
        }) => StateEnd::Unbounded,
        Some(TimelinePiece {
            state: PieceState::Positive(_),
            until: Some(end),
            ..
        }) => StateEnd::Ends(*end),
        _ => StateEnd::NotPositive,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;

fn decode_versions(
    rows: impl Iterator<Item = (Vec<u8>, Vec<u8>)>,
) -> StoreResult<Vec<(i64, NodeRecord)>> {
    let mut out = Vec::new();
    for (key, value) in rows {
        let Some((_, _, valid_from)) = coordinode_core::graph::node::decode_temporal_node_key(&key)
        else {
            return Err(StoreError::Decode {
                kind: "temporal node version",
                message: "a key under a node's versions names no version".into(),
            });
        };
        let record = NodeRecord::from_msgpack(&value).map_err(|e| StoreError::Decode {
            kind: "node record",
            message: e.to_string(),
        })?;
        out.push((valid_from, record));
    }
    Ok(out)
}

/// Every version of `node_id`, as `txn` sees them, in valid start order.
pub(crate) fn versions(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
) -> StoreResult<Vec<(i64, NodeRecord)>> {
    let rows = txn.prefix_scan(
        Partition::NodeHistory,
        &temporal_node_id_prefix(shard_id, node_id),
    )?;
    decode_versions(rows.into_iter())
}

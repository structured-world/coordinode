//! Restoring only the deployment's records a salvage lost.
//!
//! The open knows which tables of the records tree it could not recover, and
//! each says the keys it covered. What those keys ever held is told by the
//! latest checkpoint and the journal, read in those ranges alone; what the
//! tree lacks of it is written at its own commit timestamps, and the files
//! that were not damaged stay as they are.
//!
//! A row is not restored by adding the one version that is gone. A point read
//! stops at the first level that holds the key, so a version put above a newer
//! one would hide it, and a compaction moves the versions no snapshot tells
//! apart to seqno 0. Every version of such a key that can still be read is
//! written again, together, so the newest table answers for all of them.
//!
//! A removal of a range of keys that meets a lost one may be lost with it, and
//! with it what it did to keys outside: the lost range is widened by all it
//! spans, until none reaches out of it. A removal that meets none widens
//! nothing. What such a removal did is written record by record: written again
//! as one, it would hide a newer version a compaction moved to seqno 0.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lsm_tree::{AbstractTree as _, AnyTree, ScanSinceEvent, SeqNo};

use super::KeyRange;
use super::deployment_bootstrap::{MEMBER_RANGES, of_checkpoint};
use super::raft_coverage::is_node_local;
use crate::engine::config::StorageConfig;
use crate::engine::coverage::{self, Domain, TreeCoverage};
use crate::engine::oplog_journal::{apply_oplog_ops_at, op_partition};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{self, RebuildRefusal, tree_history_in};
use crate::engine::revision;
use crate::engine::scope::TreeId;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};

const RECORDS: Partition = Partition::Deployment;

/// The versions of one record by commit timestamp, as stored; `None` where it
/// was removed.
type Versions = BTreeMap<SeqNo, Option<Vec<u8>>>;

/// Keys from the first of the pair up to the second, not included.
type Span = (Vec<u8>, Vec<u8>);

/// The removals of a range of keys in one step, each at its commit timestamp.
type Removals = BTreeSet<(Span, SeqNo)>;

/// What some spans of keys held.
#[derive(Default)]
struct History {
    records: BTreeMap<Vec<u8>, Versions>,
    /// Every one that meets the spans, whole.
    removals: Removals,
}

impl History {
    /// Note the removals of a range under each record they took.
    fn settle_removals(&mut self) {
        for ((start, end), at) in &self.removals {
            for (_, versions) in self.records.range_mut::<[u8], _>(keys(start, end)) {
                if versions.range(..at).next().is_some() {
                    versions.entry(*at).or_insert(None);
                }
            }
        }
    }
}

/// The records of the ranges a salvage lost, as the checkpoint and the
/// journal tell them.
pub(super) struct LostRecords {
    /// In key order, apart from each other, and no removal of a range reaches
    /// out of them.
    spans: Vec<Span>,
    history: History,
    /// The checkpoint's retention floor: of a record's versions at or below
    /// it only the newest is served.
    floor: SeqNo,
}

impl LostRecords {
    /// Read `ranges` of `source`, the checkpoint's records tree, which holds
    /// the journal entries `held`, and follow `entries`, the whole journal,
    /// over them. `None` when these records are not restored one by one: a
    /// removal of a range reaches from the ranges into the member's own
    /// records, which the sources do not tell, or a write is neither that of
    /// one record nor a removal.
    ///
    /// # Errors
    ///
    /// [`StorageError::DeploymentRecoveryRefused`] when the checkpoint is
    /// damaged there. Otherwise a read failure.
    pub(super) fn read(
        source: &AnyTree,
        held: &TreeCoverage,
        entries: &[OplogEntry],
        ranges: Vec<KeyRange>,
    ) -> StorageResult<Option<Self>> {
        // What the checkpoint does not tell of the journal.
        let mut lacking: Vec<(SeqNo, Cow<'_, [OplogOp]>)> = Vec::new();
        let mut removals = Removals::new();
        for entry in entries.iter().filter(|e| !held.contains(e.index, 0)) {
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            for op in ops.iter().filter(|op| op_partition(op) == Some(RECORDS)) {
                match op {
                    OplogOp::Insert { .. } | OplogOp::Delete { .. } => {}
                    OplogOp::RemoveRange { start, end, .. } => {
                        removals.extend(span(start, end).map(|span| (span, entry.ts)));
                    }
                    _ => return Ok(None),
                }
            }
            if ops.iter().any(|op| op_partition(op) == Some(RECORDS)) {
                lacking.push((entry.ts, ops));
            }
        }

        let mut spans = widened(
            joined(ranges.into_iter().map(successor).collect()),
            &removals,
        );
        let mut history = loop {
            if spans.iter().any(reaches_member_records) {
                return Ok(None);
            }
            let Some(mut history) = of_checkpoint(history_of(source, &spans))? else {
                return Ok(None);
            };
            // Those the checkpoint tells can reach further, to where some of
            // the journal's reach further still.
            let told = removals.iter().filter(|(span, _)| meets(&spans, span));
            history.removals.extend(told.cloned());
            let wider = widened(spans.clone(), &history.removals);
            let wider = widened(wider, &removals);
            if wider == spans {
                break history;
            }
            spans = wider;
        };

        for (ts, ops) in &lacking {
            for op in ops.iter().filter(|op| op_partition(op) == Some(RECORDS)) {
                let (key, value) = match op {
                    OplogOp::Insert { key, value, .. } => (key, Some(value)),
                    OplogOp::Delete { key, .. } => (key, None),
                    _ => continue,
                };
                if holds(&spans, key) {
                    let stored = match value {
                        Some(value) => Some(revision::stored(RECORDS, key, value, *ts)?.to_vec()),
                        None => None,
                    };
                    let versions = history.records.entry(key.clone()).or_default();
                    versions.insert(*ts, stored);
                }
            }
        }
        history.settle_removals();
        Ok(Some(Self {
            spans,
            history,
            floor: source.retention_floor(),
        }))
    }

    /// Whether the tree's coverage record can have lost a part: it no longer
    /// says all the tree holds of the journal.
    pub(super) fn reaches_coverage(&self) -> bool {
        self.spans
            .iter()
            .any(|(start, _)| coverage::is_reserved(start))
    }

    /// Write into `records` what it lacks of the lost ranges, then what each of
    /// `entries` it does not hold did to the other keys. Returns how many
    /// records were written again and how many entries were replayed.
    ///
    /// # Errors
    ///
    /// The tree cannot be read or written, or an entry does not decode.
    pub(super) fn restore(
        &mut self,
        records: &AnyTree,
        entries: &[OplogEntry],
    ) -> StorageResult<(usize, usize)> {
        let held = TreeCoverage::read(records, Domain::Journal)?;
        // The markers above a base that lost some are no answer: an entry
        // replayed below one that is not would put an older version over a
        // newer one a compaction moved to seqno 0. From the base on, all are.
        let base = held.base().map_or(0, |(base, _)| base);
        let reaches_coverage = self.reaches_coverage();
        let is_held = |index| {
            if reaches_coverage {
                index < base
            } else {
                held.contains(index, 0)
            }
        };

        let mut standing = history_of(records, &self.spans)?.ok_or_else(|| {
            StorageError::Io("the deployment's records are not written one by one".into())
        })?;
        standing.settle_removals();
        self.follow_into(&standing);
        let mut written = 0;
        for (key, versions) in &self.history.records {
            let standing = standing.records.get(key);
            if self.stands(versions, standing) {
                continue;
            }
            // What stands goes with it: a version of the tree's own that
            // neither source tells must not end up below an older one.
            let mut whole: BTreeMap<&SeqNo, &Option<Vec<u8>>> =
                standing.into_iter().flatten().collect();
            whole.extend(self.readable(versions));
            for (&seqno, value) in whole {
                match value {
                    Some(value) => records.insert(key.as_slice(), value.as_slice(), seqno),
                    None => records.remove(key.as_slice(), seqno),
                };
            }
            written += 1;
        }

        let mut replayed = 0;
        for entry in entries.iter().filter(|entry| !is_held(entry.index)) {
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            let mut ops: Vec<&OplogOp> = ops
                .iter()
                .filter(|op| op_partition(op) == Some(RECORDS))
                .collect();
            if ops.is_empty() {
                continue;
            }
            // What was done in the spans is written above, a removal that
            // meets them included: it lies in them whole.
            ops.retain(|op| match op {
                OplogOp::Insert { key, .. } | OplogOp::Delete { key, .. } => {
                    !holds(&self.spans, key)
                }
                OplogOp::RemoveRange { start, end, .. } => {
                    span(start, end).is_some_and(|span| !meets(&self.spans, &span))
                }
                _ => true,
            });
            apply_oplog_ops_at(
                RECORDS,
                records,
                None,
                &ops,
                entry.ts,
                entry.index,
                Domain::Journal,
            )?;
            replayed += 1;
        }
        Ok((written, replayed))
    }

    /// Note the removals of a range the sources tell under the records of
    /// `standing` they took: with the removal lost, the tree shows them again.
    /// One settled at seqno 0 is left as it stands: its seqno does not say
    /// whether it came before the removal, and one that did the sources tell.
    fn follow_into(&mut self, standing: &History) {
        let History { records, removals } = &mut self.history;
        for ((start, end), at) in &*removals {
            for (key, versions) in standing.records.range::<[u8], _>(keys(start, end)) {
                if versions.range(1..*at).next().is_some() {
                    let told = records.entry(key.clone()).or_default();
                    told.entry(*at).or_insert(None);
                }
            }
        }
    }

    /// The versions a snapshot the checkpoint serves can read, newest first:
    /// down to the newest one at or below its floor.
    fn readable<'v>(
        &self,
        versions: &'v Versions,
    ) -> impl Iterator<Item = (&'v SeqNo, &'v Option<Vec<u8>>)> + use<'v> {
        let floor = self.floor;
        let settled = versions
            .range(..=floor)
            .next_back()
            .map_or(0, |(&seqno, _)| seqno);
        versions.range(settled..).rev()
    }

    /// Whether the tree, which holds `standing` of a record, answers for
    /// `versions` of it.
    fn stands(&self, versions: &Versions, standing: Option<&Versions>) -> bool {
        let Some(standing) = standing else {
            // Removed before any snapshot served: there is nothing to say.
            return versions
                .last_key_value()
                .is_none_or(|(&seqno, value)| value.is_none() && seqno <= self.floor);
        };
        for (seqno, value) in self.readable(versions) {
            if standing.get(seqno) == Some(value) {
                continue;
            }
            // A compaction settled it, and with it all that came before. The
            // stored bytes carry the commit's own timestamp, so no other
            // version is taken for it.
            return value.is_some() && standing.get(&0) == Some(value);
        }
        true
    }
}

/// The bounds of the keys from `start` up to `end`.
fn keys<'k>(
    start: &'k [u8],
    end: &'k [u8],
) -> (std::ops::Bound<&'k [u8]>, std::ops::Bound<&'k [u8]>) {
    use std::ops::Bound;
    (Bound::Included(start), Bound::Excluded(end))
}

/// What a removal from `start` up to `end` takes: the coverage record's own
/// keys are never in it. `None` when that is nothing.
fn span(start: &[u8], end: &[u8]) -> Option<Span> {
    let start = coverage::clamp_user_start(start);
    (start < end).then(|| (start.to_vec(), end.to_vec()))
}

/// The keys of a range given with both ends included.
fn successor((min, mut max): KeyRange) -> Span {
    // The key right after `max`.
    max.push(0);
    (min, max)
}

fn holds(spans: &[Span], key: &[u8]) -> bool {
    spans
        .iter()
        .any(|(start, end)| key >= start.as_slice() && key < end.as_slice())
}

fn meets(spans: &[Span], (start, end): &Span) -> bool {
    spans.iter().any(|(s, e)| start < e && s < end)
}

fn reaches_member_records((start, end): &Span) -> bool {
    MEMBER_RANGES
        .iter()
        .any(|&(s, e)| start.as_slice() < e && s < end.as_slice())
}

/// `spans` with all that every removal meeting them takes, until none of
/// `removals` reaches out of them.
fn widened(mut spans: Vec<Span>, removals: &Removals) -> Vec<Span> {
    loop {
        let met = removals.iter().map(|(span, _)| span);
        let met = met.filter(|span| meets(&spans, span)).cloned();
        let wider = joined(spans.iter().cloned().chain(met).collect());
        if wider == spans {
            return spans;
        }
        spans = wider;
    }
}

/// `spans` in key order, those that meet as one: tables damaged together
/// often cover the same keys, which are read once.
fn joined(mut spans: Vec<Span>) -> Vec<Span> {
    spans.sort_unstable();
    spans.dedup_by(|next, before| {
        let meet = next.0 <= before.1;
        if meet && next.1 > before.1 {
            before.1 = std::mem::take(&mut next.1);
        }
        meet
    });
    spans
}

/// Every version of the records in `spans` the tree holds, and every removal
/// of a range that meets them; `None` when it holds anything else there. What
/// the member the tree is of keeps for itself is left out.
fn history_of(tree: &AnyTree, spans: &[Span]) -> StorageResult<Option<History>> {
    let mut history = History::default();
    // A table of nothing but removals of ranges holds a weak removal of the
    // first key of one, at its seqno: it says nothing of its own.
    let mut placeholders = Vec::new();
    for (start, end) in spans {
        let start = coverage::clamp_user_start(start);
        if start >= end.as_slice() {
            continue;
        }
        for event in tree_history_in(tree, start, end)? {
            let (key, seqno, value) = match event {
                ScanSinceEvent::Insert { key, value, seqno } => (key, seqno, Some(value.to_vec())),
                ScanSinceEvent::PointTombstone { key, seqno } => (key, seqno, None),
                ScanSinceEvent::WeakTombstone { key, seqno } => {
                    placeholders.push((key, seqno));
                    continue;
                }
                // One of the coverage record's own keys spans nothing here.
                ScanSinceEvent::RangeTombstone {
                    start_key,
                    end_key,
                    seqno,
                } => {
                    let removed = span(&start_key, &end_key).filter(|span| meets(spans, span));
                    history.removals.extend(removed.map(|span| (span, seqno)));
                    continue;
                }
                _ => return Ok(None),
            };
            if !is_node_local(RECORDS, &key) {
                let versions = history.records.entry(key.to_vec()).or_default();
                versions.insert(seqno, value);
            }
        }
    }
    let explained = placeholders.iter().all(|(key, seqno)| {
        let mut removals = history.removals.iter();
        removals.any(|((start, _), at)| at == seqno && start.as_slice() == key.as_ref())
    });
    Ok(explained.then_some(history))
}

/// The records tree of `checkpoint`, read where it lies: nothing of it is
/// copied, and nothing on disk is changed.
///
/// # Errors
///
/// [`StorageError::DeploymentRecoveryRefused`] when the tree is damaged.
/// Otherwise a read failure.
pub(super) fn open_in_place(
    config: &StorageConfig,
    repair_policy: lsm_tree::RepairPolicy,
    checkpoint: &Path,
) -> StorageResult<AnyTree> {
    let opened = open_copy_in_place(config, repair_policy, checkpoint, TreeId::system(RECORDS));
    of_checkpoint(opened)?.ok_or(StorageError::DeploymentRecoveryRefused(
        RebuildRefusal::CheckpointDamaged,
    ))
}

/// [`open_in_place`] of tree `id` of `checkpoint`, `None` for one that opens
/// only with loss.
///
/// # Errors
///
/// The tree cannot be read; [`StorageError::is_data_damage`] tells a damaged
/// one.
pub(super) fn open_copy_in_place(
    config: &StorageConfig,
    repair_policy: lsm_tree::RepairPolicy,
    checkpoint: &Path,
    id: TreeId,
) -> StorageResult<Option<AnyTree>> {
    let seqno =
        lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::default());
    let (tree, repair) = rebuild::inspecting(config)
        .tree_config_at(id.part, &checkpoint.join(id.dir()), seqno, None)
        .open_or_repair(repair_policy)?;
    let whole = repair.is_none_or(|report| {
        matches!(
            report.wal_replay_scope(),
            lsm_tree::WalReplayScope::TailOnly
        )
    });
    Ok(whole.then_some(tree))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

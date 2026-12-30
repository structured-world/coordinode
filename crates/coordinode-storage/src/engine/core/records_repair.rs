//! Rebuilding the deployment's records while the store serves them.
//!
//! The catalog of namespaces, the grants and the outcomes of operations are
//! read by everything that runs, without a lock. So the rebuilt records are
//! made whole aside, from a copy of the checkpoint's and the journal, and take
//! the place of the damaged ones in one step: a reader finds the records
//! before it or after it, never a namespace missing in between.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use coordinode_core::group::DEPLOYMENT_KEY;
use lsm_tree::{AbstractTree as _, SeqNo};

use super::deployment_bootstrap::{
    StagedCopy, deployment_in, other_deployment, reaches_member_records, replay_lacking,
};
use super::replacement::Content;
use super::{KeyRange, Rows, StorageEngine, namespace_open};
use crate::engine::closed_sets;
use crate::engine::config::StorageConfig;
use crate::engine::coverage::{self, Coverage, Domain, TreeCoverage};
use crate::engine::footprint::{MaintenanceScope, footprint_of};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{self, Rebuild, RebuildExtent, RebuildRefusal};
use crate::engine::revision;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::scrub::HeldFiles;

const RECORDS: Partition = Partition::Deployment;

impl StorageEngine {
    /// [`Self::repair_partition_from_checkpoint`] of the deployment's records.
    ///
    /// Until the rebuilt records are installed the tree stands as it was, and
    /// a refusal or a failure changes nothing of it. The versions before the
    /// install go with it: a read at an older snapshot is refused, not
    /// answered without them.
    pub(super) fn rebuild_records(
        &self,
        coverage: &Coverage,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
    ) -> StorageResult<Rebuild> {
        // 1. Make the records aside, as far as the caller's part of the
        //    journal brings them. Alone from here: another rebuild would stage
        //    its copy in the same place. Commits go on meanwhile.
        let alone = self.rebuild_alone()?;
        let config = StorageConfig::single_directory(&self.data_dir).with_fs(Arc::clone(&self.fs));
        let policy = lsm_tree::RepairPolicy::default().salvage(true);
        // The copy can be made later: it takes no room promised to a write
        // already let in, and is refused, with nothing changed, without its own.
        let staged = {
            let _maintenance = MaintenanceScope::enter();
            StagedCopy::open(&config, &self.footprints, policy, checkpoint_dir)
        };
        let copy = match staged {
            Ok(copy) => copy,
            Err(StorageError::DeploymentRecoveryRefused(refusal)) => {
                return Ok(Rebuild::Refused(refusal));
            }
            Err(e) => return Err(e),
        };
        let id = self.tree_id(RECORDS);
        if self.copy_is_damaged(id, copy.records()) {
            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
        }
        let held = TreeCoverage::read(copy.records(), Domain::Journal)?;
        let mut replayed = replay_lacking(copy.records(), &held, oplog_since)?;

        // 2. Every unit that writes the records is decided over them, under
        //    one of these locks, held until it is applied: none is applied to
        //    the tree and then replaced with it. Taken after the set of trees,
        //    whose holders commit.
        let _operations = self.operation_decisions.lock_all();
        let _metadata = self.metadata_exclusive();
        // What is recorded of the closed namespaces, and the bound of the
        // last purge, change under the fold lock, at a close and at a purge:
        // neither comes between the reads below and what is written of them.
        let _folded = coverage.lock_folded();
        // This member's own records, which the checkpoint does not tell as
        // they are now. They say whose the checkpoint is: positions of
        // another store's journal can be the same.
        let Some(kept) = self.kept_of_damaged(coverage, RECORDS)? else {
            return Ok(Rebuild::Refused(RebuildRefusal::LocalStateLost));
        };
        if let Some(refusal) = other_deployment(deployment_in(&kept), copy.records())? {
            return Ok(Rebuild::Refused(refusal));
        }
        // Read once: the coverage written in step 4 is exactly what is proved.
        let (next, above) = coverage.applied_snapshot();
        // After the snapshot: whatever it counts as applied was journalled
        // before, so it is in the caller's part of the journal or in this one.
        let journalled_since = self.journal_past(checkpoint_dir, oplog_since)?;
        let entries = oplog_since.iter().chain(&journalled_since);
        if let Some(refusal) = rebuild::uncovered_entry(&held, entries, (next, &above)) {
            return Ok(Rebuild::Refused(refusal));
        }
        replayed += replay_lacking(copy.records(), &held, &journalled_since)?;

        // 3. The kept records go into the intent before the tree is replaced.
        let repair = self.begin_rebuild_keeping(id, &kept, alone)?;
        #[cfg(test)]
        if let Some(hook) = self.on_rows_kept.lock().take() {
            hook();
        }
        let mut own = Rows::with_capacity(kept.len());
        for (key, value) in kept {
            // Of a closed namespace dropped since there is nothing to keep.
            let stands = match closed_sets::namespace_of(&key) {
                Some(namespace) => namespace_open::live_at(copy.records(), namespace, SeqNo::MAX)?,
                None => true,
            };
            if stands {
                own.push((key, value));
            }
        }
        own.sort_by(|a, b| a.0.cmp(&b.0));

        // 4. Install the newest version of each, written beside the tree.
        let tree = self.tree(RECORDS)?;
        let mut versions = 0;
        {
            // Beside the old tree and the copy, the new files take only what
            // admitted writes leave. Refused for want of it, the old tree
            // stands and the rebuild stays owed. No room is made here:
            // reclaiming the journal waits for the fold lock held above.
            let _maintenance = MaintenanceScope::enter();
            let mut content = Content::of(tree, &own, copy.records().approximate_len())?;
            for guard in coverage::user_prefix(RECORDS, copy.records(), b"", SeqNo::MAX) {
                let (key, value) = guard.into_stored()?;
                if !super::is_node_local(RECORDS, &key) {
                    content.write(key, value)?;
                    versions += 1;
                }
            }
            content.finish()?;
        }
        drop(copy);
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_rebuild_cleared.lock().as_mut() {
            hook();
        }
        self.partition_tree_replaced(RECORDS, tree)?;
        self.rebind_coverage(RECORDS, next, &above)?;
        self.flush_memtables_in_order(tree)?;
        self.finish_rebuild(repair)?;
        // The rebuilt tree is on disk: whatever an open-time repair of it
        // lost is restored.
        self.acknowledge_open_repair(id)?;
        Ok(Rebuild::Rebuilt {
            versions,
            replayed,
            extent: RebuildExtent::Whole,
        })
    }

    /// [`Self::repair_partition_ranges_from_checkpoint`] of the deployment's
    /// records: only the rows of `ranges` that differ from what the
    /// checkpoint and the journal make of them are written, each over what
    /// the tree reads there. No row is taken out to be put back, so a reader
    /// finds every record the tree still has at each step. The other tables
    /// stay as they are, and so do the older versions they hold.
    pub(super) fn restore_record_ranges(
        &self,
        coverage: &Coverage,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
        ranges: &[KeyRange],
    ) -> StorageResult<Rebuild> {
        // The checkpoint does not tell this member's own records as they are
        // now, and nothing else holds the ones lost.
        if ranges
            .iter()
            .any(|(min, max)| reaches_member_records(min, max, true))
        {
            return Ok(Rebuild::Refused(RebuildRefusal::LocalStateLost));
        }
        match self.write_lost_records(coverage, checkpoint_dir, oplog_since, ranges)? {
            Some(repaired) => Ok(repaired),
            None => self.rebuild_records(coverage, checkpoint_dir, oplog_since),
        }
    }

    /// The repair [`Self::restore_record_ranges`] makes. `None`, changing
    /// nothing, when the tree is owed a whole rebuild by the time the repair
    /// has it.
    fn write_lost_records(
        &self,
        coverage: &Coverage,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
        ranges: &[KeyRange],
    ) -> StorageResult<Option<Rebuild>> {
        let refused = |refusal| Ok(Some(Rebuild::Refused(refusal)));
        let id = self.tree_id(RECORDS);
        let ranges = self.addressed_ranges(RECORDS, ranges)?;
        let checkpoint = StorageEngine::open_checkpoint(checkpoint_dir)?;
        if checkpoint
            .open_repairs()
            .iter()
            .any(|repair| repair.tree == id && repair.is_lossy())
        {
            return refused(RebuildRefusal::CheckpointDamaged);
        }
        let ours = self.tree(RECORDS)?.get(DEPLOYMENT_KEY, SeqNo::MAX)?;
        let base = (|| {
            let source = checkpoint.tree(RECORDS)?;
            // Positions of another store's journal can be the same.
            if let Some(refusal) = other_deployment(ours.as_deref(), source)? {
                return Ok(Err(refusal));
            }
            let held = TreeCoverage::read(source, Domain::Journal)?;
            Ok(Ok((checkpoint.rows_in(&ranges)?, held)))
        })();
        let (mut rows, held) = match base {
            Ok(Ok(base)) => base,
            Ok(Err(refusal)) => return refused(refusal),
            // Another source may be whole.
            Err(StorageError::Engine(err)) if rebuild::names_damage(&err) => {
                tracing::error!(tree = %id, %err, "the checkpoint's copy of a lost range is damaged");
                return refused(RebuildRefusal::CheckpointDamaged);
            }
            Err(err) => return Err(err),
        };
        let versions = rows.len();
        #[cfg(test)]
        if let Some(hook) = self.on_ranges_read.lock().take() {
            hook();
        }

        // No unit that writes the records is applied between the reads below
        // and the write, as in a whole rebuild. The fold lock is not taken:
        // what changes under it is in no range.
        let alone = self.rebuild_alone()?;
        let _operations = self.operation_decisions.lock_all();
        let _metadata = self.metadata_exclusive();
        let (next, above) = coverage.applied_snapshot();
        let journalled_since = self.journal_past(checkpoint_dir, oplog_since)?;
        let entries = || oplog_since.iter().chain(&journalled_since);
        if let Some(refusal) = rebuild::uncovered_entry(&held, entries(), (next, &above)) {
            return refused(refusal);
        }
        let mut replayed = 0;
        for entry in entries().filter(|entry| !held.contains(entry.index, 0)) {
            replayed += 1;
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            for op in super::ops_of_tree(&ops, self.namespace(), RECORDS) {
                follow(&mut rows, &ranges, op, entry.ts)?;
            }
        }

        let mut taken_out = Vec::new();
        for (key, stored) in self.rows_in(&ranges)? {
            match rows.get(&key) {
                Some(right) if *right == stored => {
                    rows.remove(&key);
                }
                Some(_) => {}
                None => taken_out.push(key),
            }
        }

        let tree = self.tree(RECORDS)?;
        let files = HeldFiles::of(tree);
        let written: usize = rows
            .iter()
            .map(|(key, stored)| key.len() + stored.len())
            .sum();
        let removed: usize = taken_out.iter().map(Vec::len).sum();
        let _admitted = self.admit_partition_write(
            [RECORDS],
            footprint_of((written + removed) as u64, rows.len() + taken_out.len()),
        )?;
        // The intent keeps no records: the store's own stay in the tree, and
        // an open after a repair cut short reads them there.
        let Some(repair) = self.begin_range_rebuild(id, alone)? else {
            return Ok(None);
        };
        #[cfg(test)]
        if let Some(hook) = self.on_rows_kept.lock().take() {
            hook();
        }
        self.apply_single(RECORDS, |_| {
            let mut batch = lsm_tree::WriteBatch::with_capacity(rows.len() + taken_out.len());
            for (key, stored) in &rows {
                batch.insert(key.as_slice(), stored.as_slice());
            }
            for key in &taken_out {
                batch.remove(key.as_slice());
            }
            batch
        })?;
        for key in rows.keys().chain(&taken_out) {
            self.write_taps.wrote(id, [key.as_slice()]);
            if let Some(cache) = &self.tiered_cache {
                cache.remove(id, key);
            }
        }
        self.flush_memtables_in_order(tree)?;
        self.finish_range_rebuild(repair, &files)?;
        self.acknowledge_open_repair(id)?;
        Ok(Some(Rebuild::Rebuilt {
            versions,
            replayed,
            extent: RebuildExtent::Ranges,
        }))
    }

    /// The newest version of every record in `ranges`, as stored.
    fn rows_in(&self, ranges: &[(Vec<u8>, Vec<u8>)]) -> StorageResult<RecordRows> {
        use std::ops::Bound;
        let mut rows = RecordRows::new();
        for (start, end) in ranges {
            let (start, end) = (Bound::Included(&start[..]), Bound::Excluded(&end[..]));
            for guard in self.scan_range_at(RECORDS, start, end, SeqNo::MAX)? {
                let (key, stored) = guard.into_stored()?;
                rows.insert(key.to_vec(), stored.to_vec());
            }
        }
        Ok(rows)
    }
}

/// Records by key, as stored.
type RecordRows = BTreeMap<Vec<u8>, Vec<u8>>;

/// Do to `rows`, the records in `ranges`, what `op` of a unit committed at
/// `commit_ts` did to them.
fn follow(
    rows: &mut RecordRows,
    ranges: &[(Vec<u8>, Vec<u8>)],
    op: &OplogOp,
    commit_ts: u64,
) -> StorageResult<()> {
    match op {
        OplogOp::Insert { key, value, .. } => {
            if ranges.iter().any(|(start, end)| key >= start && key < end) {
                let stored = revision::stored(RECORDS, key, value, commit_ts);
                rows.insert(key.clone(), stored.as_ref().to_vec());
            }
        }
        OplogOp::Delete { key, .. } => {
            rows.remove(key);
        }
        OplogOp::RemoveRange { start, end, .. } => {
            rows.retain(|key, _| key < start || key >= end);
        }
        other => {
            return Err(StorageError::InvalidConfig(format!(
                "the deployment's records are not written by {other:?}"
            )));
        }
    }
    Ok(())
}

//! Rebuilding the deployment's records while the store serves them.
//!
//! The catalog of namespaces, the grants and the outcomes of operations are
//! read by everything that runs, without a lock. So the rebuilt records are
//! made whole aside, from a copy of the checkpoint's and the journal, and take
//! the place of the damaged ones in one step: a reader finds the records
//! before it or after it, never a namespace missing in between.

use std::path::Path;
use std::sync::Arc;

use lsm_tree::{AbstractTree as _, SeqNo};

use super::deployment_bootstrap::{StagedCopy, replay_lacking};
use super::replacement::Content;
use super::{Rows, StorageEngine, namespace_open};
use crate::engine::closed_sets;
use crate::engine::config::StorageConfig;
use crate::engine::coverage::{self, Coverage, Domain, TreeCoverage};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{self, Rebuild, RebuildRefusal};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::OplogEntry;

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
        let copy = match StagedCopy::open(&config, &self.footprints, policy, checkpoint_dir) {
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

        // 3. This member's own records, which the checkpoint does not tell as
        //    they are now, go into the intent before the tree is replaced.
        let Some(kept) = self.kept_of_damaged(coverage, RECORDS)? else {
            return Ok(Rebuild::Refused(RebuildRefusal::LocalStateLost));
        };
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
        let mut content = Content::of(tree, &own, copy.records().approximate_len())?;
        for guard in coverage::user_prefix(RECORDS, copy.records(), b"", SeqNo::MAX) {
            let (key, value) = guard.into_stored()?;
            if !super::is_node_local(RECORDS, &key) {
                content.write(key, value)?;
                versions += 1;
            }
        }
        content.finish()?;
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
        Ok(Rebuild::Rebuilt { versions, replayed })
    }
}

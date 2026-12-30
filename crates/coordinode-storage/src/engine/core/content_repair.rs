//! Repairing the trees whose rows are written past the journal: the payloads
//! of the BlobStore and the exact vectors.
//!
//! The journal names none of those rows, so having all of it proves nothing
//! of them, and a checkpoint is no more than one more place a row may be
//! found in: it can lack rows the tree has kept, and hold older ones. What
//! the tree must hold is told by the records its rows are made for or from,
//! and those are journalled. The owner of the rows reads those records and
//! gives each row they name; here is only how the rows reach the tree.

use std::path::Path;

use lsm_tree::AnyIngestion;

use super::{KeyRange, RebuildTarget, StorageEngine, write_rebuild_intent};
use crate::engine::footprint::MaintenanceScope;
use crate::engine::partition::Partition;
use crate::engine::rebuild::{Rebuild, RebuildExtent, RebuildRefusal, names_damage};
use crate::engine::revision;
use crate::error::{StorageError, StorageResult};
use crate::scrub::HeldFiles;

/// What a tree reads at a key.
pub(crate) enum ContentRow {
    /// A value, with its revision.
    Read(bytes::Bytes, u64),
    /// A row whose bytes are damaged.
    Damaged,
    /// No row.
    Absent,
}

/// The rows a repair of a content tree gives, in key order.
pub struct ContentWriter<'t> {
    engine: &'t StorageEngine,
    partition: Partition,
    /// The new content being written beside the tree, or `None` when missing
    /// rows are added to the tree itself.
    replacing: Option<AnyIngestion<'t>>,
    /// The key ranges the loss is known to lie in, when it is.
    lost: Option<&'t [KeyRange]>,
    written: usize,
}

impl<'t> ContentWriter<'t> {
    /// Whether every row is wanted, those the tree still reads included: the
    /// tree is replaced by what is given. Otherwise only the rows it lacks,
    /// or reads otherwise, are.
    #[must_use]
    pub fn wants_all(&self) -> bool {
        self.replacing.is_some()
    }

    /// The key ranges to look for lost rows in, both ends of each included;
    /// `None` when rows are wanted from everywhere. That is so of any tree
    /// being replaced, whatever ranges the caller of the repair named: what
    /// is not given goes with the old one.
    #[must_use]
    pub fn ranges(&self) -> Option<&'t [KeyRange]> {
        self.lost.filter(|_| !self.wants_all())
    }

    /// The revision of the row at `key` when the tree still reads it, with
    /// exactly `value`.
    ///
    /// # Errors
    ///
    /// The read fails for another reason than damage.
    pub fn revision_of(&self, key: &[u8], value: &[u8]) -> StorageResult<Option<u64>> {
        Ok(match self.engine.content_row(self.partition, key)? {
            ContentRow::Read(held, revision) if held == value => Some(revision),
            _ => None,
        })
    }

    /// Give the row at `key`, above the last one given, as written with
    /// `revision`: `None` when nothing left tells it.
    ///
    /// # Errors
    ///
    /// The write fails.
    pub fn write(&mut self, key: &[u8], value: &[u8], revision: Option<u64>) -> StorageResult<()> {
        let revision = revision.unwrap_or(revision::UNKNOWN);
        let stored = revision::stored(self.partition, key, value, revision);
        match &mut self.replacing {
            Some(content) => {
                // Beside the old tree the new files take only what admitted
                // writes leave. For the write alone: what else runs while the
                // rows are given commits as usual.
                let _maintenance = MaintenanceScope::enter();
                content.write(key, stored.as_ref())?;
            }
            None => self.engine.put_stored(self.partition, key, &stored)?,
        }
        self.written += 1;
        Ok(())
    }
}

impl StorageEngine {
    /// Repair the tree of `partition`, one whose rows are written past the
    /// journal, with the rows `give` writes.
    ///
    /// A tree that reads whole but lost rows is only added to: nothing it
    /// kept is removed or written again. A `damaged` one, holding files that
    /// do not read, is replaced in one step by the rows given, written beside
    /// it first: until that step it stands as it was, and a refusal or a
    /// failure before it changes nothing. From the start of that step the
    /// rebuild is owed until it is done, whatever stops it. So is one owed a
    /// rebuild by the time the repair has it, whatever the caller knew.
    ///
    /// `lost` is where the caller knows the loss to lie. `give` asks the
    /// writer for it ([`ContentWriter::ranges`]), which answers for the repair
    /// being made and not for the one asked for.
    ///
    /// Commits go on while `give` runs. What writes rows of this tree holds
    /// the set of trees for it ([`Deployment::hold_tree_set`](super::Deployment::hold_tree_set)), so such a row lands
    /// before the repair begins, and `give` sees the records it was made for
    /// or from, or after it ends, over what was given: never in between, to
    /// be lost with the tree replaced.
    ///
    /// `give` answers with what it could not give: the repair is refused
    /// then, what the tree kept stays, and so do the rows added so far. A
    /// loss the open found stays owed; one the caller found it records with
    /// [`Self::owe_rebuild`](super::Deployment::owe_rebuild).
    ///
    /// # Errors
    ///
    /// [`StorageError::RebuildDamaged`] when what was written does not read
    /// back whole; the rebuild stays owed. A failure of `give` or of a write.
    pub fn repair_content(
        &self,
        partition: Partition,
        lost: Option<&[KeyRange]>,
        damaged: bool,
        give: impl FnOnce(&mut ContentWriter<'_>) -> StorageResult<Option<RebuildRefusal>>,
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        let alone = self.rebuild_alone()?;
        let id = self.tree_id(partition);
        // Found damaged, or left half repaired, since the caller looked: rows
        // added to such a tree do not make it whole. One found damaged after
        // this stays owed.
        let damaged = damaged || self.pending_rebuilds()?.contains(&id);
        let mut repair = self.enter_repair(id)?;
        repair._alone = Some(alone);
        let tree = self.tree(partition)?;
        let held = HeldFiles::of(tree);

        let given = (|| {
            let beside = || {
                let _maintenance = MaintenanceScope::enter();
                tree.replacing_ingestion()
            };
            let mut writer = ContentWriter {
                engine: self,
                partition,
                replacing: damaged.then(beside).transpose()?,
                lost,
                written: 0,
            };
            Ok::<_, StorageError>((give(&mut writer)?, writer.replacing, writer.written))
        })();
        let (content, written) = match given {
            Ok((None, content, written)) => (content, written),
            Ok((Some(refusal), ..)) => {
                self.leave_repair(id);
                return Ok(Rebuild::Refused(refusal));
            }
            Err(e) => {
                self.leave_repair(id);
                return Err(e);
            }
        };

        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_content_given.lock().as_mut() {
            hook();
        }
        if let Some(content) = content {
            write_rebuild_intent(&self.data_dir, RebuildTarget::Tree(id))?;
            {
                let _maintenance = MaintenanceScope::enter();
                content.finish()?;
            }
            self.partition_tree_replaced(partition, tree)?;
        }
        {
            // No entry writing rows here was applied since the repair began,
            // its writer waiting for the set of trees, so the tree has the
            // effect of every one applied by now. Under the fold's lock: a
            // fold may have let the journal go up to a later base, which an
            // earlier one written over it would ask for again.
            let _folded = coverage.lock_folded();
            let (next, above) = coverage.applied_snapshot();
            self.rebind_coverage(partition, next, &above)?;
        }
        self.flush_memtables_in_order(tree)?;
        if damaged {
            self.finish_rebuild(repair)?;
        } else {
            self.finish_range_rebuild(repair, &held).inspect_err(|e| {
                // The tree now holds a file that does not read, which only
                // replacing it removes: the next open is told so.
                if matches!(e, StorageError::RebuildDamaged { .. })
                    && let Err(intent) =
                        write_rebuild_intent(&self.data_dir, RebuildTarget::Tree(id))
                {
                    tracing::error!(tree = %id, error = %intent, "damaged repair not recorded");
                }
            })?;
        }
        self.acknowledge_open_repair(id)?;
        Ok(Rebuild::Rebuilt {
            versions: written,
            replayed: 0,
            extent: if damaged || lost.is_none() {
                RebuildExtent::Whole
            } else {
                RebuildExtent::Ranges
            },
        })
    }

    /// What the tree of `part` reads at `key`, damage being an answer. A row
    /// an earlier repair wrote may have no known revision, and reads with
    /// [`revision::UNKNOWN`].
    pub(crate) fn content_row(&self, part: Partition, key: &[u8]) -> StorageResult<ContentRow> {
        match self.get_conditioned(part, key) {
            Ok(Some((value, revision))) => Ok(ContentRow::Read(value, revision)),
            Ok(None) => Ok(ContentRow::Absent),
            Err(StorageError::Engine(e)) if names_damage(&e) => Ok(ContentRow::Damaged),
            Err(e) => Err(e),
        }
    }

    /// This namespace as the checkpoint at `dir` holds it, to look rows up
    /// in; `None` when the checkpoint has no such namespace.
    pub(crate) fn content_copy(&self, dir: &Path) -> StorageResult<Option<StorageEngine>> {
        self.checkpoint_view(dir)
    }
}

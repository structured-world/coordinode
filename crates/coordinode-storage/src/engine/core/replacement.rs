//! Replacing the whole content of trees from a copy taken elsewhere: a Raft
//! snapshot's trees of one set together, or one partition a peer sent.
//!
//! The rebuild intents of a group of trees go to disk together before the
//! first tree is replaced and leave together once all of them are bound, so
//! the group waits for the disk as often as one tree does. The rows of a copy
//! that is itself a store stream from its trees into the new tables, one row
//! in memory at a time.

use std::borrow::Cow;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use coordinode_core::group::{APPLIED_MEMBERSHIP_KEY, INSTALLED_MEMBERSHIP_KEY};
use coordinode_core::namespace::{NamespaceRecord, NamespaceState, decode_namespace_record_key};
use lsm_tree::fs::{Fs, FsFile, FsOpenOptions, StdFs, SyncMode, SyncTarget, WriteOrigin};
use lsm_tree::{AbstractTree as _, AnyIngestion, AnyTree, UserKey, UserValue};

use super::raft_coverage::node_local_prefixes;
use super::{
    Deployment, PartitionRepair, REBUILD_INTENT_DIR, RebuildTarget, RecordRoom, Rows,
    STAGED_INTENT_PREFIX, StorageEngine, encode_kept_rows, read_rebuild_intents,
};
use crate::engine::coverage;
use crate::engine::footprint::Footprints;
use crate::engine::installation::Addressing;
use crate::engine::partition::Partition;
use crate::engine::revision;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};

/// The rows a tree is replaced with.
#[derive(Clone, Copy)]
pub struct RowsCopy<'a> {
    source: Source<'a>,
    /// See [`Self::recording_membership`].
    membership: Option<&'a [u8]>,
}

#[derive(Clone, Copy)]
enum Source<'a> {
    /// A store holding the copy: each partition's replicated rows are read
    /// from its own tree as they are written.
    Store(&'a StorageEngine),
    /// One partition's rows, already in memory.
    Rows(&'a Rows),
}

impl<'a> RowsCopy<'a> {
    /// The replicated rows of each partition as `store` holds them.
    #[must_use]
    pub fn of_store(store: &'a StorageEngine) -> Self {
        Self {
            source: Source::Store(store),
            membership: None,
        }
    }

    /// The same rows, and `membership` as this member's
    /// [`INSTALLED_MEMBERSHIP_KEY`], encoded by the state machine that reads
    /// it. In the one step that replaces the deployment's records it takes
    /// the place of what they said of the applied membership, so it is
    /// durable with them, and never stands over the contents before.
    #[must_use]
    pub fn recording_membership(self, membership: Option<&'a [u8]>) -> Self {
        Self { membership, ..self }
    }

    /// `rows` for whichever partition is replaced, addressed as the
    /// application addresses them, values as stored.
    pub(crate) fn of_rows(rows: &'a Rows) -> Self {
        Self {
            source: Source::Rows(rows),
            membership: None,
        }
    }

    /// The namespaces the copy's catalog names, with the state of each.
    fn namespace_states(self) -> StorageResult<Vec<(NamespaceId, NamespaceState)>> {
        let rows = match self.source {
            Source::Store(store) => {
                let named = crate::engine::metadata::namespaces(store)?;
                return Ok(named.into_iter().map(|(id, r)| (id, r.state)).collect());
            }
            Source::Rows(rows) => rows,
        };
        let mut named = Vec::new();
        for (key, value) in rows {
            let Some(id) = decode_namespace_record_key(key) else {
                continue;
            };
            let record = NamespaceRecord::decode(crate::engine::revision::payload_of(value)?)
                .ok_or_else(|| {
                    StorageError::Serialization(format!(
                        "the copied catalog record of {id} does not decode"
                    ))
                })?;
            named.push((id, record.state));
        }
        Ok(named)
    }
}

/// A tree taken for a replacement, its intent on disk.
pub(super) struct Replacement<'e> {
    pub(super) repair: PartitionRepair<'e>,
    /// This member's own records in the tree, as its intent holds them.
    kept: Rows,
    /// Where the deployment's records stood when this began, for its intent
    /// ([`coverage::REBUILD_BOUND_KEY`]); `None` for another tree, and when
    /// nothing says.
    bound: Option<Vec<u8>>,
    /// Whether the tree was owed a rebuild before this replacement.
    owed_before: bool,
}

impl Deployment {
    /// Remove the rebuild intents of `trees`, whoever wrote them.
    pub(super) fn remove_tree_intents(&self, trees: &[TreeId]) -> StorageResult<()> {
        let targets: Vec<_> = trees.iter().map(|id| RebuildTarget::Tree(*id)).collect();
        remove_intents(&StdFs, &self.data_dir, &targets, &self.footprints)
    }
}

impl StorageEngine {
    /// Take the repair of each of `partitions` and record, durably, that
    /// their trees are about to be replaced, with this member's own records
    /// each keeps. A failure leaves every tree as it was, its repair ended.
    ///
    /// # Errors
    ///
    /// One of them is the node-local Raft partition, another repair of one
    /// runs, its own records cannot be read, or an intent cannot be written.
    pub(super) fn begin_replacements(
        &self,
        partitions: &[Partition],
    ) -> StorageResult<Vec<Replacement<'_>>> {
        if partitions.contains(&Partition::Raft) {
            return Err(StorageError::InvalidConfig(
                "the Raft partition holds this node's vote and log metadata; \
                 it is never rebuilt from another copy"
                    .into(),
            ));
        }
        let pending = read_rebuild_intents(&self.data_dir)?.trees;
        // Read before any intent of this group is written.
        let bound = if partitions.contains(&Partition::Deployment) {
            self.unused_bound(&self.owed_trees()?)?
        } else {
            None
        };
        let mut group = Vec::with_capacity(partitions.len());
        let begun = (|| {
            let mut intents = Vec::with_capacity(partitions.len());
            for &partition in partitions {
                let id = self.tree_id(partition);
                let owed_before = pending.contains(&id) || self.is_under_repair(id);
                // The repair is taken before anything changes: a second
                // repair of the tree is refused with it as it was.
                group.push(Replacement {
                    repair: self.enter_repair(id)?,
                    kept: Rows::new(),
                    bound: bound
                        .as_ref()
                        .filter(|_| partition == Partition::Deployment)
                        .map(|(next, payload)| coverage::encode_base(*next, payload)),
                    owed_before,
                });
                let kept = self.own_records(partition)?;
                let bound = group.last().and_then(|taken| taken.bound.as_deref());
                let intent = encode_replacement_intent(partition, &kept, bound)?;
                intents.push((RebuildTarget::Tree(id), intent));
                if let Some(taken) = group.last_mut() {
                    taken.kept = kept;
                }
            }
            write_intents(&StdFs, &self.data_dir, &intents, &self.footprints)
        })();
        match begun {
            Ok(()) => Ok(group),
            Err(e) => {
                self.withdraw_replacements(group);
                Err(e)
            }
        }
    }

    /// End the repairs of `group`, whose trees nothing has changed yet: each
    /// is owed no more than it was before. A tree owed a rebuild already
    /// stays so.
    pub(super) fn withdraw_replacements(&self, group: Vec<Replacement<'_>>) {
        let untouched: Vec<TreeId> = group
            .iter()
            .filter(|taken| !taken.owed_before)
            .map(|taken| taken.repair.tree())
            .collect();
        // An intent left behind asks for a rebuild the tree does not need,
        // which loses nothing: the repair stays with it.
        if let Err(e) = self.withdraw_own_intents(&untouched) {
            tracing::warn!(error = %e, "rebuild intents of unchanged trees stay");
            return;
        }
        for id in untouched {
            self.leave_repair(id);
        }
    }

    /// This member's own records in `partition`, as stored, revisions
    /// included: they are written back as they were. Read as they are now,
    /// not at a view: they belong to this node and to no commit, and a tree
    /// an unfinished install replaced answers no view from before it
    /// ([`super::Deployment::begin_install`]). Only their prefixes are read:
    /// a partition repaired because a table of it is corrupt would otherwise
    /// fail on that table before the repair could drop it.
    fn own_records(&self, partition: Partition) -> StorageResult<Rows> {
        let now = self.coordinator.current_seqno();
        let mut kept = Rows::new();
        for prefix in node_local_prefixes(partition) {
            kept.extend(self.snapshot_prefix_scan_stored(&now, partition, prefix)?);
        }
        if partition == Partition::Deployment {
            // A copy of the catalog does not tell what this member opened,
            // and the trees of its namespaces are replaced, if at all, after
            // the catalog: a crash in between finds them as they were.
            kept.extend(coverage::openings(self.tree(partition)?)?);
        }
        Ok(kept)
    }

    /// Replace the content of `partition`'s tree with its rows in `copy`,
    /// this member's own records and its installations, in one step: a reader
    /// finds the content before or the content after, never a tree cleared
    /// and half filled, and a failure or a crash before the step leaves the
    /// content as it was. The record of an index transfer may take `room`.
    /// Returns how many rows the copy gave.
    ///
    /// # Errors
    ///
    /// The copy cannot be read, or a write fails.
    pub(super) fn replace_tree(
        &self,
        partition: Partition,
        copy: RowsCopy<'_>,
        taken: &mut Replacement<'_>,
        room: &RecordRoom,
    ) -> StorageResult<u64> {
        let id = taken.repair.tree();
        // The trees of a group are replaced one after another, and replacing
        // one can write this member's record in another (the transfer of the
        // index tree is recorded in the Schema tree): what is put back is
        // what the tree holds now, and the intent never holds less.
        //
        // No namespace is opened first between the reading of what is
        // recorded of them and the replacement.
        let _none_opens = (partition == Partition::Deployment).then(|| self.first_openings());
        let kept = self.own_records(partition)?;
        if kept != taken.kept {
            let intent = encode_replacement_intent(partition, &kept, taken.bound.as_deref())?;
            let intent = (RebuildTarget::Tree(id), intent);
            write_intents(&StdFs, &self.data_dir, &[intent], &self.footprints)?;
            taken.kept = kept;
        }
        if partition == Partition::Deployment {
            self.disown_closure_ledger();
        }
        // The copies the index tree receives are qualified only by the
        // inventory the transfer brings, taken once they are in place.
        if partition == Partition::Idx {
            self.begin_index_transfer_taking(room)?;
        }

        let tree = self.tree(partition)?;
        let installations = self.installations_of(partition);
        // Every generation the copy holds rows of is bound before the first
        // row is written: the catalog goes in with the rows, and sorts below
        // them. Bound generations stay bound whatever happens after.
        if let (Source::Store(store), Some(installations)) = (copy.source, installations) {
            for generation in store.generations_with_rows(partition)? {
                installations.bind(tree, generation, self.next_seqno())?;
            }
        }
        // In the index tree each generation's rows go to this member's
        // installation of it, which stays the same while this is held.
        let mut addressing = Addressing::new(installations, tree, self.next_seqno());
        let mut listed = match copy.source {
            Source::Rows(rows) => stored_rows(rows, &mut addressing)?,
            Source::Store(_) => Vec::new(),
        };
        // Read after every binding the rows needed.
        let mut own = installations.map_or_else(Vec::new, |i| i.stored());
        let (unopened, dropped) = if partition == Partition::Deployment {
            self.openings_changed_by(&copy.namespace_states()?)?
        } else {
            Default::default()
        };
        let membership = copy
            .membership
            .filter(|_| partition == Partition::Deployment);
        let kept = taken.kept.iter();
        own.extend(
            kept.filter(|(key, _)| !dropped.iter().any(|gone| key == gone))
                .filter(|(key, _)| {
                    membership.is_none()
                        || (key != APPLIED_MEMBERSHIP_KEY && key != INSTALLED_MEMBERSHIP_KEY)
                })
                .cloned(),
        );
        if let Some(membership) = membership {
            let key = INSTALLED_MEMBERSHIP_KEY;
            let stored = revision::stored(partition, key, membership, self.next_seqno());
            own.push((key.to_vec(), stored.into_owned()));
        }
        own.extend(unopened);
        own.sort_by(|a, b| a.0.cmp(&b.0));

        let expected = match copy.source {
            Source::Rows(_) => listed.len(),
            Source::Store(store) => store.tree(partition)?.approximate_len(),
        };
        let mut content = Content::of(tree, &own, expected)?;
        match copy.source {
            Source::Rows(_) => {
                for (key, value) in listed.drain(..) {
                    content.write(UserKey::from(key.as_ref()), UserValue::from(value))?;
                }
            }
            Source::Store(store) => {
                let order = installations.map(|i| i.current());
                store.visit_replicated_rows(partition, order.as_deref(), |key, value| {
                    if installations.is_none() {
                        return content.write(key, value);
                    }
                    let stored = UserKey::from(addressing.point(&key)?);
                    content.write(stored, value)
                })?;
            }
        }
        // From the replacement on the tree serves no view the log settled,
        // until [`super::Deployment::serve_replaced_trees`] says from where
        // it does.
        self.trees_owed_at
            .store(0, std::sync::atomic::Ordering::Release);
        self.pending_commits().note_settled(0);
        let rows = content.finish()?;
        drop(addressing);
        coverage::write_replaced(tree, self.next_seqno());
        self.partition_tree_replaced(partition, tree)?;
        Ok(rows)
    }

    /// End the repairs of `group`, every tree of which a Raft image replaced,
    /// bound to its position and on disk: what each establishes last, then
    /// the intents of all of them. A failure leaves the trees it did not come
    /// to owed.
    ///
    /// # Errors
    ///
    /// A tree cannot establish what it owes, or the intents cannot be
    /// removed.
    pub(super) fn finish_replacements(
        &self,
        group: Vec<Replacement<'_>>,
        index_inventory: Option<&[u8]>,
    ) -> StorageResult<()> {
        let mut established = Vec::with_capacity(group.len());
        let mut outcome = Ok(());
        for taken in &group {
            let id = taken.repair.tree();
            outcome = self.establish_rebuilt(id.part, || {
                self.establish_replaced(id.part, index_inventory, &RecordRoom::WITHIN_LIMIT)
            });
            if outcome.is_err() {
                break;
            }
            established.push(id);
        }
        let removed = self.discharge_whole(&established);
        if removed.is_ok() {
            for id in established {
                self.end_rebuild(id);
            }
        } else if outcome.is_err() {
            // The first failure is the one returned.
            tracing::warn!(error = ?removed, "rebuild intents of finished trees stay");
        }
        outcome.and(removed)
    }
}

/// A row in memory under the key its tree stores it at.
type StoredRow<'r> = (Cow<'r, [u8]>, &'r [u8]);

/// `rows` under the keys the tree stores them at, in key order. Of two rows
/// at one key the later of the list stands.
fn stored_rows<'r>(
    rows: &'r Rows,
    addressing: &mut Addressing<'_>,
) -> StorageResult<Vec<StoredRow<'r>>> {
    let mut stored = Vec::with_capacity(rows.len());
    for (key, value) in rows {
        let at = addressing.point(key)?;
        let at = if at == key.as_slice() {
            Cow::Borrowed(key.as_slice())
        } else {
            Cow::Owned(at.to_vec())
        };
        stored.push((at, value.as_slice()));
    }
    // Stable, so of equal keys the later row comes last; reversed before the
    // duplicates go, which keeps the first of each run.
    stored.reverse();
    stored.sort_by(|a, b| a.0.cmp(&b.0));
    stored.dedup_by(|next, kept| next.0 == kept.0);
    Ok(stored)
}

/// The content of a tree being replaced: the rows of a copy, given in key
/// order, with the tree's own records merged in. An own record stands over a
/// row at its key.
pub(super) struct Content<'t, 'o> {
    ingestion: AnyIngestion<'t>,
    own: std::iter::Peekable<std::slice::Iter<'o, (Vec<u8>, Vec<u8>)>>,
    /// How many rows the copy gave.
    rows: u64,
}

impl<'t, 'o> Content<'t, 'o> {
    /// New content for `tree`, about `expected` rows of a copy with the
    /// records `own`, in key order.
    pub(super) fn of(tree: &'t AnyTree, own: &'o Rows, expected: usize) -> StorageResult<Self> {
        Ok(Self {
            ingestion: tree
                .replacing_ingestion()?
                .expected_entries((expected + own.len()) as u64),
            own: own.iter().peekable(),
            rows: 0,
        })
    }

    pub(super) fn write(&mut self, key: UserKey, value: UserValue) -> StorageResult<()> {
        self.rows += 1;
        while let Some((own, record)) = self.own.next_if(|(own, _)| own.as_slice() <= &*key) {
            self.ingestion.write(own.as_slice(), record.as_slice())?;
            if own.as_slice() == &*key {
                return Ok(());
            }
        }
        Ok(self.ingestion.write(key, value)?)
    }

    pub(super) fn finish(mut self) -> StorageResult<u64> {
        for (own, record) in self.own {
            self.ingestion.write(own.as_slice(), record.as_slice())?;
        }
        self.ingestion.finish()?;
        Ok(self.rows)
    }
}

/// What the rebuild intent of a tree of `partition` holds: the records of
/// this member it keeps. Only the Deployment and Schema trees have such
/// records outside the consensus partition, which no copy rebuilds.
pub(super) fn encode_intent(partition: Partition, kept: &Rows) -> StorageResult<Vec<u8>> {
    if matches!(partition, Partition::Deployment | Partition::Schema) {
        encode_kept_rows(kept)
    } else {
        Ok(Vec::new())
    }
}

/// [`encode_intent`] of a tree being replaced from a copy, with the `bound`
/// its content stood at before.
fn encode_replacement_intent(
    partition: Partition,
    kept: &Rows,
    bound: Option<&[u8]>,
) -> StorageResult<Vec<u8>> {
    let Some(bound) = bound else {
        return encode_intent(partition, kept);
    };
    let mut kept = kept.clone();
    kept.push((coverage::REBUILD_BOUND_KEY.to_vec(), bound.to_vec()));
    encode_intent(partition, &kept)
}

/// Write the rebuild intent of each tree with what it holds, all durable when
/// this returns. An intent that stood stays whole until the new one, whole
/// and synced aside, takes its name: the records it holds may be the only
/// proof of this member's own, and a tree with a torn intent is refused at the
/// next open. The files are synced together, their directory and the store's
/// once. Both directories are synced whether or not they stood before: one
/// that exists may be the leftover of a sync that failed.
pub(super) fn write_intents(
    fs: &dyn Fs,
    data_dir: &Path,
    intents: &[(RebuildTarget<'_>, Vec<u8>)],
    footprints: &Footprints,
) -> StorageResult<()> {
    let dir = data_dir.join(REBUILD_INTENT_DIR);
    let mut staged = Vec::with_capacity(intents.len());
    let written = write_staged(fs, &dir, intents, footprints, &mut staged);
    if written.is_err() {
        // Of no use, and named by no intent: one that stays is written over
        // by the next intent of its tree.
        for (aside, _) in &staged {
            // Charged before it is made: one that was never made gives its
            // bytes back as one removed does. One that may still be there
            // keeps them.
            match fs.remove_file(aside) {
                Err(e) if e.kind() != lsm_tree::io::ErrorKind::NotFound => tracing::warn!(
                    path = %aside.display(),
                    error = %e,
                    "a rebuild intent never published stays aside"
                ),
                _ => footprints.removed(aside),
            }
        }
        return written;
    }
    for dir in [dir.as_path(), data_dir] {
        fs.sync_directory(dir)
            .map_err(|e| intent_error("sync the directory of", e))?;
    }
    Ok(())
}

/// Write `intents` into `dir` aside, sync them together, then give each its
/// name. `staged` lists each file from before it is made: where it is written
/// and the name it takes.
fn write_staged(
    fs: &dyn Fs,
    dir: &Path,
    intents: &[(RebuildTarget<'_>, Vec<u8>)],
    footprints: &Footprints,
    staged: &mut Vec<(PathBuf, PathBuf)>,
) -> StorageResult<()> {
    fs.create_dir_all(dir)
        .map_err(|e| intent_error("create the directory of", e))?;
    let mut files: Vec<Box<dyn FsFile>> = Vec::with_capacity(intents.len());
    for (target, kept) in intents {
        let name = target.file_name();
        let aside = dir.join(format!("{STAGED_INTENT_PREFIX}{name}"));
        crate::engine::promise::charge_record(footprints, &aside, kept.len() as u64)?;
        staged.push((aside.clone(), dir.join(name)));
        let options = FsOpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .write_origin(WriteOrigin::Metadata);
        let mut file = fs
            .open(&aside, &options)
            .map_err(|e| intent_error("create", e))?;
        file.write_all(kept)
            .map_err(|e| intent_error("write", e.into()))?;
        files.push(file);
    }
    let targets: Vec<SyncTarget<'_>> = files
        .iter()
        .zip(staged.iter())
        .map(|(file, (aside, _))| SyncTarget::OpenFile {
            file: &**file,
            path: aside,
            origin: WriteOrigin::Metadata,
            mode: SyncMode::Full,
        })
        .collect();
    fs.sync_many(&targets)
        .map_err(|failure| intent_error("sync", failure.error))?;
    drop(targets);
    // Closed before they are renamed: Windows moves no open file.
    drop(files);
    for (aside, path) in staged.iter() {
        fs.rename(aside, path)
            .map_err(|e| intent_error("publish", e))?;
        footprints
            .renamed(aside, path)
            .map_err(|e| intent_error("charge", e.into()))?;
    }
    Ok(())
}

/// Drop the rebuild intents of `targets`, and what `footprints` was charged
/// for them, with one sync of their directory. One that is not there is
/// dropped already.
pub(super) fn remove_intents(
    fs: &dyn Fs,
    data_dir: &Path,
    targets: &[RebuildTarget<'_>],
    footprints: &Footprints,
) -> StorageResult<()> {
    let dir = data_dir.join(REBUILD_INTENT_DIR);
    let mut any = false;
    for target in targets {
        let path = dir.join(target.file_name());
        match fs.remove_file(&path) {
            Ok(()) => any = true,
            Err(e) if e.kind() == lsm_tree::io::ErrorKind::NotFound => {}
            Err(e) => return Err(intent_error("remove", e)),
        }
        footprints.removed(&path);
    }
    if any {
        fs.sync_directory(&dir)
            .map_err(|e| intent_error("sync the directory of", e))?;
    }
    Ok(())
}

/// A failure to `what` the rebuild intents. A full disk is kept typed: it is
/// waited out, not failed on.
fn intent_error(what: &str, e: lsm_tree::io::Error) -> StorageError {
    if e.kind() == lsm_tree::io::ErrorKind::StorageFull {
        StorageError::Engine(lsm_tree::Error::Io(e))
    } else {
        StorageError::Io(format!("{what} the rebuild intents: {e}"))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;

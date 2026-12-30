//! Settling the deployment's records before the open reads them.
//!
//! The deployment's records tree holds what the rest of the open depends on:
//! the routes of every other tree, the closure ledger, this member's own
//! records, the apply coverage the journal replay trusts. A tree the open
//! salvaged with loss, whose rebuild a crash cut short, or (where the open
//! finishes a rebuild a crash cut short) that fails its checksums is settled
//! in two steps. Before anything reads it, its own records are proved (from
//! the intent of the rebuild cut short, or from the tree when nothing it lost
//! can be one of them) and the open is refused otherwise: an absent key in
//! such a tree is not an answer. Then, once the journal is read and the other
//! trees say which of its entries they hold, the latest checkpoint and the
//! journal prove the rebuilt tree, and the open is refused where they do not.
//! Up to there nothing of the store is written. The rebuild is recorded as
//! owed next, and the tree is rebuilt before the journal is replayed.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::group::DeploymentId;
use coordinode_core::namespace::{NamespaceId, NamespaceRecord, NamespaceState};
use lsm_tree::fs::Fs;
use lsm_tree::{AbstractTree as _, AnyTree, Guard as _, ScanSinceEvent};

use super::namespace_open::catalog_at;
use super::{
    OpenRepair, RebuildIntents, RebuildTarget, Rows, encode_kept_rows, keeps_no_rows,
    read_kept_rows, read_rebuild_intents, remove_rebuild_intent, sealed_replay_floor,
    write_rebuild_intent_with,
};
use crate::engine::closed_sets::{self, PurgeProof};
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::coverage::{self, Domain, Opening, TreeCoverage};
use crate::engine::footprint::Footprints;
use crate::engine::oplog_journal::{apply_oplog_ops_at, op_partition};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{
    RebuildRefusal, checkpoint_root, latest_checkpoint, tree_history, uncovered_entry,
};
use crate::engine::scope::TreeId;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};

/// Where, under the data directory, the open stages its copy of a
/// checkpoint's deployment tree: the checkpoint itself is copied, never
/// opened, so it stays as it was.
const SOURCE_DIR: &str = "deployment-source";

/// The deployment's records tree, of the system set.
const RECORDS_TREE: TreeId = TreeId::system(Partition::Deployment);

/// The key ranges, `[start, end)`, of this member's own records in the
/// deployment tree: its routes and records (`meta:`) and its consensus state
/// machine's (`raft:`). The group's records (`group:`) are rebuilt as the
/// rest of the tree is.
const MEMBER_RANGES: [(&[u8], &[u8]); 2] = [(b"meta:", b"meta;"), (b"raft:", b"raft;")];

/// The closure ledger's records, the head and the breakpoints, as a range:
/// read at the open as well, on a store whose log is a group's.
pub(super) const CLOSURE_RANGE: (&[u8], &[u8]) = (b"\x00cl", b"\x00cm");

/// A rebuild of the deployment tree at the open fails right after its
/// clear.
#[cfg(any(test, feature = "test-faults"))]
pub static CUT_AFTER_CLEAR: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A step a test runs once, right before the open checks every block of the
/// deployment tree.
#[cfg(test)]
pub(super) static BEFORE_RECORDS_CHECK: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>> =
    parking_lot::Mutex::new(None);

/// What settling the deployment tree left for the rest of the open.
#[derive(Default)]
pub(super) struct Settled {
    /// The version of the tree whose blocks this open verified, changing
    /// nothing: a verification later in the open of the same version reuses
    /// the answer.
    pub(super) verified: Option<u64>,
    /// The rebuild the tree is owed, run once the journal is read.
    pub(super) rebuild: Option<DeploymentRebuild>,
    /// The intent the tree is owed and does not have on disk, encoded.
    pub(super) owed: Option<OwedIntent>,
    /// Whether the tree lost nothing, as far as this open knows: what it says
    /// of the closed namespaces' trees may be taken as it stands.
    pub(super) whole: bool,
}

/// The intent of a rebuild of the deployment tree, with the records it
/// keeps. Held in memory until the open is past every refusal: a refused
/// store is left without it.
pub(super) struct OwedIntent(Vec<u8>);

impl OwedIntent {
    /// Write the intent, durable when this returns: before the journal is
    /// repaired and before the tree is cleared.
    pub(super) fn write(self, data_dir: &Path, footprints: &Footprints) -> StorageResult<()> {
        write_rebuild_intent_with(
            data_dir,
            RebuildTarget::Tree(RECORDS_TREE),
            self.0,
            footprints,
        )
    }
}

/// The open's view of the deployment tree, before anything reads it.
pub(super) struct Bootstrap<'a> {
    pub(super) config: &'a StorageConfig,
    pub(super) records: &'a AnyTree,
    /// The repair the open ran on the tree, if any.
    pub(super) repair: Option<&'a OpenRepair>,
    pub(super) seqno: &'a lsm_tree::SharedSequenceNumberGenerator,
    /// Whether the store keeps a journal of its own, the source a rebuild
    /// replays.
    pub(super) journaled: bool,
    pub(super) maintenance: &'a Arc<lsm_tree::rate_limiter::RateLimiter>,
}

impl Bootstrap<'_> {
    /// Prove the tree's own records before anything reads the tree, and say
    /// which rebuild it is owed. Writes nothing to disk.
    ///
    /// # Errors
    ///
    /// [`StorageError::DeploymentRecoveryRefused`] when the tree's own
    /// records cannot be proved. Otherwise a read failure, that of the check
    /// of the tree's blocks included.
    pub(super) fn settle(self) -> StorageResult<Settled> {
        let data_dir = self.config.data_dir();
        let on_disk = data_dir.is_dir();
        let intents = if on_disk {
            read_rebuild_intents(data_dir)?
        } else {
            RebuildIntents::default()
        };
        // A tree known to be damaged and not touched since holds its own
        // records itself, or does not read them: it is settled as one this
        // open finds corrupt.
        let known_damaged =
            intents.trees.contains(&RECORDS_TREE) && keeps_no_rows(data_dir, RECORDS_TREE)?;
        let pending = intents.trees.contains(&RECORDS_TREE) && !known_damaged;
        let lossy = self.repair.filter(|repair| repair.is_lossy());
        let checkpoint = if self.journaled && on_disk {
            latest_checkpoint(&checkpoint_root(data_dir))?
        } else {
            None
        };

        // Where the open goes on to finish a rebuild a crash cut short, the
        // deployment tree that rebuild reads is verified first, here, and
        // only once. A checkpoint on disk alone verifies nothing: a healthy
        // open reads every block's checksum as it reads the block, and a full
        // pass is the scrub's, which is off unless asked for.
        let verifies = self.journaled && (!intents.trees.is_empty() || !intents.tables.is_empty());
        let mut verified = None;
        let mut corrupt = known_damaged;
        if verifies && !pending && !known_damaged && lossy.is_none() {
            #[cfg(test)]
            if let Some(hook) = BEFORE_RECORDS_CHECK.lock().take() {
                hook();
            }
            let report = self.records.verify_checksum_with(
                &lsm_tree::verify::VerifyOptions::default()
                    .rate_limiter(Arc::clone(self.maintenance)),
            );
            // A file the system would not read now may be whole: replacing the
            // tree over it would answer a passing refusal with a rebuild. The
            // open fails with nothing changed, and the next one looks again.
            if let Some(unread) = report
                .errors
                .iter()
                .find(|error| !crate::scrub::is_corruption(error))
            {
                return Err(StorageError::Io(format!(
                    "the deployment's records could not be checked in full: {unread}"
                )));
            }
            if report.errors.is_empty() {
                verified = Some(self.records.current_version().id());
            } else {
                for error in &report.errors {
                    tracing::error!(%error, "the deployment's records hold a corrupt block");
                }
                corrupt = true;
            }
        }
        // The journal replay trusts the tree's coverage record.
        let coverage_damaged = self.journaled
            && match TreeCoverage::read(self.records, Domain::Journal) {
                Ok(_) => false,
                Err(e) if e.is_data_damage() => true,
                Err(e) => return Err(e),
            };
        if !(pending || lossy.is_some() || corrupt || coverage_damaged) {
            return Ok(Settled {
                verified,
                rebuild: None,
                owed: None,
                whole: true,
            });
        }

        let kept = self.kept_records(data_dir, pending, lossy)?;
        if pending {
            self.put_back(&kept)?;
        }
        // Owed from here until a rebuild has it on disk, with the records it
        // keeps: the journal replay leaves the tree to the rebuild. A tree
        // whose coverage record is damaged is owed one even with nothing here
        // to run it, as the open owes any such tree one. The caller writes
        // the intent; that of a rebuild cut short stays on disk as it is.
        let owed = if !pending && (checkpoint.is_some() || coverage_damaged) {
            Some(OwedIntent(encode_kept_rows(&kept)?))
        } else {
            None
        };
        // With no checkpoint, nothing here rebuilds the tree: what it lost
        // stays owed to the repair that follows the open, and the records the
        // open reads from it are the ones proved above.
        Ok(Settled {
            verified: None,
            rebuild: checkpoint.map(|checkpoint| DeploymentRebuild { checkpoint, kept }),
            owed,
            whole: false,
        })
    }

    /// Put the records the intent `kept` back into the tree, whose clear may
    /// have taken them; read as the tree's from here on. What is recorded of
    /// a namespace's trees goes by the catalog the tree holds now, the one
    /// before the rebuild or the one it brought: a namespace that catalog
    /// shows dropped has no such record any more, and one it does not name
    /// keeps it, for the log brings the namespace again. That it was never
    /// opened is said only where the tree says nothing later.
    fn put_back(&self, kept: &Rows) -> StorageResult<()> {
        let mut dropped = BTreeSet::new();
        if kept
            .iter()
            .any(|(key, _)| coverage::opening_of(key).is_some())
        {
            for (id, record) in catalog_at(self.records, lsm_tree::SeqNo::MAX)? {
                if record.state == NamespaceState::Dropping {
                    dropped.insert(id);
                }
            }
        }
        let at = self.seqno.next();
        for (key, value) in kept {
            if let Some(namespace) = coverage::opening_of(key)
                && (dropped.contains(&namespace)
                    || (value.is_empty() && Opening::read(self.records, namespace)?.is_some()))
            {
                continue;
            }
            self.records.insert(key.as_slice(), value.as_slice(), at);
        }
        Ok(())
    }

    /// This member's own records in the tree, from what proves them: the
    /// intent of a rebuild cut short, which holds them as they were before
    /// its clear, or the tree itself when nothing it lost can be one of
    /// them.
    fn kept_records(
        &self,
        data_dir: &Path,
        pending: bool,
        lossy: Option<&OpenRepair>,
    ) -> StorageResult<Rows> {
        let lost = || StorageError::DeploymentRecoveryRefused(RebuildRefusal::LocalStateLost);
        if pending {
            return read_kept_rows(data_dir, RECORDS_TREE)?.ok_or_else(lost);
        }
        if let Some(repair) = lossy
            && !member_records_intact(repair, self.journaled)
        {
            tracing::error!(
                lost = ?repair.report.lost_coverage,
                unknowable = ?repair.report.unknowable_losses,
                "the deployment tree's salvage may have lost records the open reads first"
            );
            return Err(lost());
        }
        match member_rows(self.records) {
            Err(e) if e.is_data_damage() => Err(lost()),
            rows => rows,
        }
    }
}

/// A rebuild of the deployment tree from the latest checkpoint and the
/// journal, owed by the open: proved once the journal is read, before the
/// open changes anything.
pub(super) struct DeploymentRebuild {
    checkpoint: PathBuf,
    kept: Rows,
}

impl DeploymentRebuild {
    /// Open a copy of the checkpoint's tree and read what it proves of the
    /// journal's purged beginning. The copy is removed when what is returned,
    /// or the rebuild proved from it, drops.
    ///
    /// # Errors
    ///
    /// [`StorageError::DeploymentRecoveryRefused`] when the checkpoint's copy
    /// is damaged or is another deployment's. Otherwise a read or write
    /// failure of the copy.
    pub(super) fn stage(
        self,
        config: &StorageConfig,
        footprints: &Footprints,
        repair_policy: lsm_tree::RepairPolicy,
    ) -> StorageResult<StagedRebuild> {
        let copy = StagedCopy::open(config, footprints, repair_policy, &self.checkpoint)?;
        let held = TreeCoverage::read(copy.records(), Domain::Journal)?;
        if let Some(refusal) = self.other_deployment(copy.records())? {
            return Err(StorageError::DeploymentRecoveryRefused(refusal));
        }
        let mut proof = PurgeProof::read(copy.records(), &held)?;
        // The checkpoint folded every entry below its floor into the trees
        // it captured, and no namespace closed over that floor without its
        // own trees or a record here saying so. A purge since stays below the
        // floor or proves by itself.
        proof.below = proof.below.max(self.replay_floor()?);
        Ok(StagedRebuild {
            copy,
            held,
            proof,
            rebuild: self,
        })
    }

    /// The floor the checkpoint was sealed with; 0, which proves nothing,
    /// where it cannot be read or names another binding than the kept records
    /// do.
    fn replay_floor(&self) -> StorageResult<u64> {
        use coordinode_core::group::DEPLOYMENT_KEY;
        use coordinode_core::group::ENROLLED_DEPLOYMENT_KEY;
        let kept = |name: &[u8]| {
            self.kept
                .iter()
                .find(|(key, _)| key.as_slice() == name)
                .map(|(_, value)| crate::engine::revision::payload_of(value))
                .transpose()
        };
        let recorded = kept(DEPLOYMENT_KEY)?
            .map(|id| {
                DeploymentId::from_slice(id).ok_or_else(|| {
                    StorageError::Serialization("the deployment record does not decode".into())
                })
            })
            .transpose()?;
        let bound = crate::engine::metadata::binding_of(recorded, kept(ENROLLED_DEPLOYMENT_KEY)?)?;
        match sealed_replay_floor(&self.checkpoint, bound) {
            Ok(floor) => Ok(floor),
            Err(e) => {
                tracing::warn!(
                    checkpoint = %self.checkpoint.display(),
                    error = %e,
                    "the checkpoint's replay floor proves nothing of the purged journal"
                );
                Ok(0)
            }
        }
    }
}

/// A rebuild of the deployment tree with its source at hand and not proved
/// yet.
pub(super) struct StagedRebuild {
    copy: StagedCopy,
    /// The journal entries the copy holds.
    held: TreeCoverage,
    proof: PurgeProof,
    rebuild: DeploymentRebuild,
}

impl StagedRebuild {
    /// What the checkpoint proves of the entries the journal no longer
    /// holds. The live tree's own word for it is not taken: what it lost may
    /// be the removal of a record it still shows.
    pub(super) fn proof(&self) -> &PurgeProof {
        &self.proof
    }

    /// The namespaces the checkpoint's catalog holds, live and dropping.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub(super) fn catalog(&self) -> StorageResult<Vec<(NamespaceId, NamespaceRecord)>> {
        catalog_at(self.copy.records(), lsm_tree::SeqNo::MAX)
    }

    /// Prove that the checkpoint and `entries`, every entry the journal
    /// holds, bring the tree to `next`, one past the last entry applied. The
    /// proved rebuild keeps the copy; a refusal removes it and leaves the
    /// store as it was.
    ///
    /// # Errors
    ///
    /// [`StorageError::DeploymentRecoveryRefused`] when an applied entry is
    /// in neither the copy nor the journal.
    pub(super) fn prove(self, entries: &[OplogEntry], next: u64) -> StorageResult<ProvedRebuild> {
        match uncovered_entry(&self.held, entries, (next, &[])) {
            Some(refusal) => Err(StorageError::DeploymentRecoveryRefused(refusal)),
            None => Ok(ProvedRebuild { staged: self, next }),
        }
    }
}

/// A checkpoint's deployment tree, open from a copy under the data directory:
/// the checkpoint stays as it was, whatever is written into the copy. Closed
/// and removed when dropped, in that order: the fields drop as declared.
pub(super) struct StagedCopy {
    records: AnyTree,
    _staged: Staging,
}

impl StagedCopy {
    /// Copy and open the deployment tree of `checkpoint`.
    ///
    /// # Errors
    ///
    /// [`StorageError::DeploymentRecoveryRefused`] when the tree is damaged.
    /// Otherwise a read or write failure of the copy.
    pub(super) fn open(
        config: &StorageConfig,
        footprints: &Footprints,
        repair_policy: lsm_tree::RepairPolicy,
        checkpoint: &Path,
    ) -> StorageResult<Self> {
        let staged = Staging {
            dir: config.data_dir().join(SOURCE_DIR),
            fs: config.fs.clone().unwrap_or_else(super::default_filesystem),
        };
        // A copy a crash left behind is of no use.
        staged.clear()?;
        let records = open_source(config, footprints, repair_policy, checkpoint, &staged)?;
        Ok(Self {
            records,
            _staged: staged,
        })
    }

    /// The copied tree.
    pub(super) fn records(&self) -> &AnyTree {
        &self.records
    }
}

/// The directory of a staged copy, removed when dropped.
struct Staging {
    dir: PathBuf,
    /// The store's file system, which the copy is made, opened and removed
    /// through.
    fs: Arc<dyn Fs>,
}

impl Staging {
    fn clear(&self) -> StorageResult<()> {
        super::remove_dir_with(&*self.fs, &self.dir)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if let Err(e) = self.clear() {
            tracing::warn!(
                dir = %self.dir.display(),
                error = %e,
                "the copy of a checkpoint's records stays behind; the next rebuild removes it"
            );
        }
    }
}

/// A rebuild of the deployment tree with its source proved.
pub(super) struct ProvedRebuild {
    staged: StagedRebuild,
    /// One past the last entry applied.
    next: u64,
}

/// What a [`ProvedRebuild`] runs against.
pub(super) struct RebuildInputs<'a> {
    pub(super) config: &'a StorageConfig,
    pub(super) records: &'a AnyTree,
    /// The repair the open ran on the tree, if any: met by the rebuild.
    pub(super) repair: Option<&'a OpenRepair>,
    pub(super) seqno: &'a lsm_tree::SharedSequenceNumberGenerator,
    pub(super) footprints: &'a Footprints,
    /// Every entry the journal holds, as the rebuild was proved with.
    pub(super) entries: &'a [OplogEntry],
}

impl ProvedRebuild {
    /// Rebuild the tree: the checkpoint copy's history at its own seqnos,
    /// the kept records, every journal entry the copy lacks at its own
    /// timestamp, and the record that the tree holds every entry applied.
    /// The rebuild's intent is on disk already.
    ///
    /// # Errors
    ///
    /// A read or write failure, which leaves the rebuild owed.
    pub(super) fn run(self, inputs: RebuildInputs<'_>) -> StorageResult<()> {
        let Self { staged, next } = self;
        let StagedRebuild {
            copy,
            held,
            proof,
            rebuild,
        } = staged;
        let RebuildInputs {
            config,
            records,
            repair,
            seqno,
            footprints,
            entries,
        } = inputs;
        let data_dir = config.data_dir();
        let source_floor = copy.records().retention_floor();
        let reinstalled = reinstall_history(records, copy.records(), seqno);
        // Read to its end or not, the copy is closed and of no more use:
        // the replay and the flush below have its room.
        drop(copy);
        let versions = reinstalled?;

        // This member's own records, over the checkpoint's history. What the
        // closed namespaces held is the checkpoint's to say, as the open was
        // let through on.
        let at = seqno.next();
        for (key, value) in &rebuild.kept {
            if closed_sets::namespace_of(key).is_none() {
                records.insert(key.as_slice(), value.as_slice(), at);
            }
        }
        for (&namespace, held) in &proof.sets {
            records.insert(closed_sets::key(namespace), held.encode()?, at);
        }

        // The entries the copy lacks, each at its own timestamp with its
        // marker, then the record of every entry applied.
        let replayed = replay_lacking(records, &held, entries)?;
        records.insert(
            Domain::Journal.base_key(),
            // The bound a base carries never lies past it.
            coverage::encode_base(next, &proof.below.min(next).to_be_bytes()),
            seqno.next(),
        );

        // On disk, then served from the copy's floor, then no longer owed.
        flush(config, records)?;
        if source_floor < records.retention_floor() {
            records.lower_retention_floor(source_floor)?;
        }
        remove_rebuild_intent(data_dir, RebuildTarget::Tree(RECORDS_TREE), footprints)?;
        if let Some(repair) = repair {
            records.acknowledge_repair_report(repair.report.id)?;
        }
        tracing::warn!(
            versions,
            replayed,
            checkpoint = %rebuild.checkpoint.display(),
            "the deployment's records were rebuilt from the latest checkpoint and the journal"
        );
        Ok(())
    }
}

/// Write into the deployment tree `records` what each of `entries` that
/// `held` lacks did to it, at the entry's own timestamp with its marker.
/// Returns how many of them wrote to it.
pub(super) fn replay_lacking(
    records: &AnyTree,
    held: &TreeCoverage,
    entries: &[OplogEntry],
) -> StorageResult<usize> {
    let mut replayed = 0;
    for entry in entries {
        if held.contains(entry.index, 0) {
            continue;
        }
        let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
        let ops: Vec<&OplogOp> = ops
            .iter()
            .filter(|op| op_partition(op) == Some(Partition::Deployment))
            .collect();
        if ops.is_empty() {
            continue;
        }
        apply_oplog_ops_at(
            Partition::Deployment,
            records,
            None,
            &ops,
            entry.ts,
            entry.index,
            Domain::Journal,
        )?;
        replayed += 1;
    }
    Ok(replayed)
}

/// Clear `records` and write into it the history of `source` at its own
/// seqnos, but for its coverage record and the records of the member it was
/// taken on. Returns how many versions were written.
fn reinstall_history(
    records: &AnyTree,
    source: &AnyTree,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
) -> StorageResult<usize> {
    for tree in [records, source] {
        if let Some(max) = tree.get_highest_seqno() {
            seqno.fetch_max(max + 1);
        }
        if let Some(first_servable) = tree.retention_floor().checked_add(1) {
            seqno.fetch_max(first_servable);
        }
    }
    records.clear()?;
    #[cfg(any(test, feature = "test-faults"))]
    if CUT_AFTER_CLEAR.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return Err(StorageError::Io("cut short after the clear".into()));
    }
    let mut versions = 0usize;
    for event in tree_history(source)? {
        versions += usize::from(reinstall(records, event)?);
    }
    Ok(versions)
}

impl DeploymentRebuild {
    /// Refused when the checkpoint's copy names a deployment the kept
    /// records do not: the store's binding lands before any history it
    /// binds, so a checkpoint of this store holding one was taken by a store
    /// whose records name it too. A checkpoint taken before the binding
    /// names none.
    fn other_deployment(&self, source: &AnyTree) -> StorageResult<Option<RebuildRefusal>> {
        use coordinode_core::group::DEPLOYMENT_KEY;
        let Some(theirs) = source.get(DEPLOYMENT_KEY, lsm_tree::SeqNo::MAX)? else {
            return Ok(None);
        };
        // Both rows are as stored; the deployment they name is the payload.
        let payload = crate::engine::revision::payload_of;
        let theirs = payload(&theirs)?;
        let ours = match self
            .kept
            .iter()
            .find(|(key, _)| key.as_slice() == DEPLOYMENT_KEY)
        {
            Some((_, value)) => Some(payload(value)?),
            None => None,
        };
        Ok((ours != Some(theirs)).then_some(RebuildRefusal::OtherDeployment))
    }
}

/// The checkpoint's deployment tree, from a copy staged at `staged`. The
/// caller removes the copy, whole or cut short, whatever this returns.
fn open_source(
    config: &StorageConfig,
    footprints: &Footprints,
    repair_policy: lsm_tree::RepairPolicy,
    checkpoint: &Path,
    staged: &Staging,
) -> StorageResult<AnyTree> {
    let tree = TreeId::system(Partition::Deployment);
    let tree_dir = tree.dir();
    // Charged file by file before it is written.
    copy_dir(
        &*staged.fs,
        &checkpoint.join(&tree_dir),
        &staged.dir.join(&tree_dir),
        footprints,
    )?;
    let mut config = config.clone();
    config.endpoints = vec![EndpointConfig::new(
        "source",
        &staged.dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )];
    let seqno =
        lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::default());
    let (source, repair) = config
        .to_tree_config(tree, seqno)
        .open_or_repair(repair_policy)?;
    if repair.is_some_and(|report| {
        !matches!(
            report.wal_replay_scope(),
            lsm_tree::WalReplayScope::TailOnly
        )
    }) {
        return Err(StorageError::DeploymentRecoveryRefused(
            RebuildRefusal::CheckpointDamaged,
        ));
    }
    Ok(source)
}

/// Write `tree`'s memtables to tables, durable when this returns. No journal
/// entry is appended while the open runs, so none is owed a sync first.
fn flush(config: &StorageConfig, tree: &AnyTree) -> StorageResult<()> {
    let lock = tree.get_flush_lock();
    tree.rotate_memtable();
    tree.flush(&lock, 0)?;
    tree.persist_flushes()?;
    if config.oplog_sync_method.tree_sync_mode() == lsm_tree::fs::SyncMode::Barrier {
        tree.sync_devices()?;
    }
    Ok(())
}

/// Whether nothing a salvage lost from the deployment tree can be a record
/// the open reads before the store is anything: every lost table's key range
/// is known and misses them. A store with a journal of its own has no
/// closure ledger to lose.
fn member_records_intact(repair: &OpenRepair, journaled: bool) -> bool {
    if !repair.report.unknowable_losses.is_empty() {
        return false;
    }
    let closure = (!journaled).then_some(CLOSURE_RANGE);
    repair.report.lost_coverage.iter().all(|(_, min, max, _)| {
        MEMBER_RANGES
            .iter()
            .copied()
            .chain(closure)
            .all(|(start, end)| min.as_ref() >= end || max.as_ref() < start)
    })
}

/// This member's own records in the deployment tree, read at its newest
/// state.
fn member_rows(records: &AnyTree) -> StorageResult<Rows> {
    let mut rows = Rows::new();
    for (prefix, _) in MEMBER_RANGES {
        for guard in records.prefix(prefix, lsm_tree::SeqNo::MAX, None) {
            let (key, value) = guard.into_inner()?;
            rows.push((key.to_vec(), value.to_vec()));
        }
    }
    Ok(rows)
}

/// Write one event of the checkpoint copy's history into `records` at its
/// own seqno. Returns whether it belongs to the rebuilt tree: the copy's
/// coverage record does not (the rebuilt tree's is written once proved),
/// nor do the records of the member the copy was taken on.
///
/// # Errors
///
/// A row written as cells that `records` cannot keep, or its write fails.
fn reinstall(records: &AnyTree, event: ScanSinceEvent) -> StorageResult<bool> {
    let own = |key: &[u8]| {
        coverage::is_reserved(key)
            || super::raft_coverage::is_node_local(Partition::Deployment, key)
    };
    match event {
        ScanSinceEvent::RangeTombstone {
            start_key,
            end_key,
            seqno,
        } => {
            let start = coverage::clamp_user_start(&start_key);
            if start >= end_key.as_ref() {
                return Ok(false);
            }
            records.remove_range(start, end_key.as_ref(), seqno);
        }
        ScanSinceEvent::Insert { key, value, seqno } => {
            if own(&key) {
                return Ok(false);
            }
            records.insert(key, value, seqno);
        }
        ScanSinceEvent::InsertCells { key, cells, seqno } => {
            if own(&key) {
                return Ok(false);
            }
            crate::engine::rebuild::insert_cells(records, &key, &cells, seqno)?;
        }
        ScanSinceEvent::MergeOperand {
            key,
            operand,
            seqno,
        } => {
            if own(&key) {
                return Ok(false);
            }
            records.merge(key, operand, seqno);
        }
        ScanSinceEvent::PointTombstone { key, seqno } => {
            if own(&key) {
                return Ok(false);
            }
            records.remove(key, seqno);
        }
        ScanSinceEvent::WeakTombstone { key, seqno } => {
            if own(&key) {
                return Ok(false);
            }
            records.remove_weak(key, seqno);
        }
    }
    Ok(true)
}

/// Copy the directory `from` to `to` through `fs`, file by file, each
/// charged to `footprints` whole before it is made: a clone where the file
/// system offers one.
fn copy_dir(fs: &dyn Fs, from: &Path, to: &Path, footprints: &Footprints) -> StorageResult<()> {
    let io = |what: &str, path: &Path, e: lsm_tree::io::Error| {
        StorageError::Io(format!("{what} {path:?}: {e}"))
    };
    fs.create_dir_all(to).map_err(|e| io("create", to, e))?;
    let mut stack: Vec<(PathBuf, PathBuf)> = vec![(from.to_path_buf(), to.to_path_buf())];
    while let Some((from, to)) = stack.pop() {
        for entry in fs.read_dir(&from).map_err(|e| io("read", &from, e))? {
            let (source, target) = (entry.path, to.join(&entry.file_name));
            if entry.is_dir {
                fs.create_dir_all(&target)
                    .map_err(|e| io("create", &target, e))?;
                stack.push((source, target));
                continue;
            }
            // Charged here for the typed refusal: the file system's own
            // charge of the same bytes then changes nothing.
            if let Some(charge) = footprints.file(&target) {
                let len = fs
                    .metadata(&source)
                    .map_err(|e| io("inspect", &source, e))?
                    .len;
                charge.charge_to(len)?;
            }
            fs.reflink_file(&source, &target)
                .map_err(|e| io("copy to", &target, e))?;
        }
    }
    Ok(())
}

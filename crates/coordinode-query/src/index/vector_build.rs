//! Building HNSW vector indexes beside live writes.
//!
//! One procedure serves every place an index is built: a `CREATE VECTOR
//! INDEX`, the rebuild when a database opens, and a replica bringing up an
//! index another member defined. Each has live writes landing while it runs,
//! from local statements or from replicated applies, and each must end with
//! every vector of the label in the graph. Several indexes over one shard
//! share a build: one tap, one scan, one fold.

use std::sync::RwLock;

use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::graph::types::try_extract_vector;
use coordinode_modality::{LocalNodeStore, NodeStore as _, StoreError};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::tap::{Tapped, WriteTap};
use coordinode_storage::error::StorageError;
use coordinode_vector::health::HealthSignal;
use coordinode_vector::hnsw::HnswIndex;

use crate::index::BuildToken;

/// Nodes folded per hold of the graphs' write locks, bounding how long a fold
/// keeps a partial-recall search of a rebuilding index waiting.
const TAP_FOLD_CHUNK: usize = 1024;

/// Nodes scanned between two progress reports and cancellation checks.
const PROGRESS_INTERVAL: u64 = 1000;

/// Fresh snapshots a build takes in a row while the history under each one
/// is released before its scan reads it; each release is a clear or range
/// drop of the partition racing the scan, so a run this long means the
/// partition is being replaced faster than it can be read.
const RESCANS: usize = 16;

/// A step a test runs in a build once it has handed its indexes over and
/// before it takes the writes its tap delivered, given the build's token:
/// the window a newer build of the same index can start in.
#[cfg(any(test, feature = "test-hooks"))]
pub type BeforeTakeHook = Box<dyn FnOnce(&BuildToken) + Send>;

/// The step [`BeforeTakeHook`] names, taken by the next build to get there.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_TAKE: parking_lot::Mutex<Option<BeforeTakeHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_take(token: &BuildToken) {
    let hook = BEFORE_TAKE.lock().take();
    if let Some(hook) = hook {
        hook(token);
    }
}

/// The step a test runs in a build once it has scanned and before it hands
/// its indexes over, while writes are still left to it.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_HAND_OVER: parking_lot::Mutex<Option<BeforeTakeHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_hand_over(token: &BuildToken) {
    let hook = BEFORE_HAND_OVER.lock().take();
    if let Some(hook) = hook {
        hook(token);
    }
}

/// The step a test runs in a build once it folded what its tap delivered and
/// before it turns its indexes ready: a write landing here is the
/// maintainer's alone, and past the cut the build claims.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_READY: parking_lot::Mutex<Option<BeforeTakeHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_ready(token: &BuildToken) {
    let hook = BEFORE_READY.lock().take();
    if let Some(hook) = hook {
        hook(token);
    }
}

/// How many of the next reads of a label's carriers a build claims its
/// freshness by fail, as a catalog that cannot be read for a moment.
#[cfg(any(test, feature = "test-hooks"))]
pub static CLAIM_READS_FAILING: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(any(test, feature = "test-hooks"))]
fn claim_read_fails() -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    CLAIM_READS_FAILING
        .try_update(SeqCst, SeqCst, |left| left.checked_sub(1))
        .is_ok()
}

/// Why a scan did not complete.
enum ScanFailure {
    /// The history under the scan's snapshot was released: a scan from a
    /// fresh snapshot can succeed.
    Released(String),
    /// Anything else; the build fails with it.
    Failed(String),
}

/// How a build ended: it finished, or it was asked to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildOutcome {
    /// Every index holds every vector of its label; `scanned` of them came
    /// from the scan, the rest from the writes folded in after it.
    Complete {
        /// Vectors the (last) scan inserted, over all the indexes.
        scanned: u64,
    },
    /// Stopped on a cancellation. The graphs keep whatever was inserted:
    /// HNSW insert is an upsert, so a later build re-covers the same nodes
    /// without duplicating them.
    Cancelled,
}

/// One index a build fills.
pub struct BuildTarget<'a> {
    /// The graph being built.
    pub hnsw: &'a RwLock<HnswIndex>,
    /// Where progress, readiness and freshness are published.
    pub health: &'a HealthSignal,
    /// The indexed label's name.
    pub label: &'a str,
    /// The nodes carrying the indexed label
    /// ([`crate::index::membership::label_carriers`]); `None` while it has
    /// no identity, and no node carries it.
    pub carriers: Option<&'a crate::index::membership::LabelCarriers>,
    /// The interned id of the indexed property.
    pub field_id: u32,
}

impl BuildTarget<'_> {
    /// The vector `record` contributes to this index, if it is a member.
    fn member(&self, record: &NodeRecord) -> Option<Vec<f32>> {
        // The index covers every node carrying its label, its type's
        // implied ones included.
        if !self
            .carriers
            .is_some_and(|carriers| carriers.carried_by(&record.labels))
        {
            return None;
        }
        record
            .props
            .get(&self.field_id)
            .and_then(try_extract_vector)
    }
}

/// A build of one or more indexes over one shard.
pub struct VectorBuild<'a> {
    /// The store the labels live in.
    pub engine: &'a StorageEngine,
    /// Checked between batches; a cancelled build writes nothing further.
    pub token: &'a BuildToken,
    /// The shard whose node rows are indexed.
    pub shard_id: u16,
    /// The indexes filled.
    pub targets: &'a [BuildTarget<'a>],
}

impl VectorBuild<'_> {
    /// Build the indexes beside live writes: scan, hand maintenance to the
    /// writers, fold what the write tap delivered meanwhile, mark ready.
    ///
    /// Writes are selected by where they landed, not by timestamp: an entry
    /// applies at its own commit timestamp, which can sit below any snapshot
    /// the build took before it (a commit that reserved its timestamp early,
    /// a leader's entry reaching this node after a later one). The tap opened
    /// before the scan delivers every write that lands after it, and the
    /// scan's snapshot holds every one that landed before.
    ///
    /// While an index rebuilds, the index's maintainer (the worker that
    /// follows the applied commits) leaves each write to the build, which
    /// inserts the scan in batches far cheaper per vector than a write at a
    /// time. Once the scan is in, the build hands the indexes over: every
    /// write the maintainer takes from then on it inserts itself, and every
    /// one it left to the build landed before the next take of the tap,
    /// which the build then folds. The indexes are complete after that fold
    /// and turn ready; nothing after it is the build's, so no fold runs on a
    /// graph that serves searches. Nothing waits for the tap to run dry,
    /// which under writes that never pause it would not.
    ///
    /// Blocks until done, and on a Raft store pauses the applies for an
    /// instant at the start: call it off the async runtime.
    ///
    /// # Errors
    ///
    /// A storage failure, or a build snapshot already outside retention.
    pub fn run(&self) -> Result<BuildOutcome, String> {
        let (tap, at) = LocalNodeStore
            .tap_writes(self.engine)
            .map_err(|e| format!("open the write tap: {e}"))?;
        tracing::debug!(
            snapshot = at,
            indexes = self.targets.len(),
            "vector build: tap open"
        );
        let mut outcome = self.scan_from(&tap, at)?;
        tracing::debug!(?outcome, "vector build: scanned");
        loop {
            #[cfg(any(test, feature = "test-hooks"))]
            before_hand_over(self.token);
            if outcome == BuildOutcome::Cancelled || self.token.is_cancelled() {
                return Ok(BuildOutcome::Cancelled);
            }
            self.hand_over();
            #[cfg(any(test, feature = "test-hooks"))]
            before_take(self.token);
            // A cancelled build writes nothing further: whoever cancelled it
            // owns the indexes from here, and a fold judged by this build's
            // carriers would undo what a newer build writes.
            if self.token.is_cancelled() {
                return Ok(BuildOutcome::Cancelled);
            }
            // Every write at or below this cut landed before the take below:
            // in the scan or in the tap. It is the freshness the indexes have
            // once that take is folded.
            let fresh = self.engine.complete_cut();
            match tap.take() {
                // The partition was cleared or range-deleted: what it lost is
                // not listed, so start over from a fresh snapshot, which puts
                // the indexes back to rebuilding.
                Tapped::Replaced => {
                    let at = self
                        .engine
                        .rebase_tap(&tap)
                        .map_err(|e| format!("rebase the write tap: {e}"))?;
                    outcome = self.scan_from(&tap, at)?;
                }
                Tapped::Keys(keys) => {
                    if !keys.is_empty() {
                        tracing::debug!(keys = keys.len(), "vector build: folding tapped writes");
                        if !self.fold(&keys)? {
                            return Ok(BuildOutcome::Cancelled);
                        }
                    }
                    drop(tap);
                    #[cfg(any(test, feature = "test-hooks"))]
                    before_ready(self.token);
                    // This take came after the handover, so it held every
                    // write the maintainer left to the build. They are in the
                    // graphs now; the maintainer has every later one.
                    for target in self.targets {
                        if target.health.mark_ready_after_handover() {
                            self.claim(target, fresh);
                        }
                    }
                    return Ok(outcome);
                }
            }
        }
    }

    /// Raise the freshness of `target`, just turned ready: to `fresh`, the
    /// cut its last fold covers, and to what its maintainer claimed while the
    /// build was unfinished, those writes being in the graph now.
    ///
    /// Only when the label still has the carriers the build judged by: it
    /// left out the nodes only a change since carries, and the maintainer,
    /// told of the change, claims once the index holds them. The catalog is
    /// read after both cuts, so every change at or below them is in it.
    ///
    /// A read that fails is taken once more, for the same cut: no write need
    /// come after it for the maintainer to claim by. After a second failure
    /// the cut is left on the index ([`HealthSignal::claim_left`]) for the
    /// maintainer's next look at the catalog to publish.
    fn claim(&self, target: &BuildTarget<'_>, fresh: Option<u64>) {
        let cut = fresh.unwrap_or(0).max(target.health.claimed_unbuilt());
        let now = self
            .carriers_now(target.label)
            .or_else(|_| self.carriers_now(target.label));
        // Whoever cancelled the build owns the index, and claims for it.
        if self.token.is_cancelled() {
            return;
        }
        match now {
            Ok(now) if now.as_ref() == target.carriers => target.health.advance_indexed_hlc(cut),
            Ok(_) => tracing::debug!(
                label = target.label,
                "vector build: the label's carriers changed; no freshness claimed"
            ),
            Err(error) => {
                tracing::warn!(
                    label = target.label,
                    %error,
                    "vector build cannot read the carriers of its label; its freshness is left to the maintainer"
                );
                target.health.claim_once_built(cut);
            }
        }
    }

    /// The carriers of `label` in force, from the catalog as it stands.
    fn carriers_now(
        &self,
        label: &str,
    ) -> Result<Option<super::membership::LabelCarriers>, StoreError> {
        #[cfg(any(test, feature = "test-hooks"))]
        if claim_read_fails() {
            return Err(StoreError::Invariant("the catalog is unavailable".into()));
        }
        super::membership::carriers_in_force(self.engine, label)
    }

    /// Scan at `at`, starting over from a fresh snapshot while the history
    /// under the snapshot was released (a partition cleared or range-dropped
    /// since it was taken). The refusal itself says so: the tap is marked
    /// only after the history goes, so it can lag a scan that already failed.
    /// A fresh snapshot sits above every seqno handed out, the release's
    /// included, and the rebase restarts the tap with it.
    ///
    /// # Errors
    ///
    /// A scan failure of another kind, a failure to rebase the tap, or a
    /// history released under every one of [`RESCANS`] snapshots in a row.
    fn scan_from(&self, tap: &WriteTap, mut at: u64) -> Result<BuildOutcome, String> {
        for _ in 0..RESCANS {
            match self.scan(at) {
                Ok(outcome) => return Ok(outcome),
                Err(ScanFailure::Released(why)) => {
                    tracing::debug!(%why, "vector build: history released, scanning afresh");
                    at = self
                        .engine
                        .rebase_tap(tap)
                        .map_err(|e| format!("rebase the write tap: {e}"))?;
                }
                Err(ScanFailure::Failed(err)) => return Err(err),
            }
        }
        Err(format!(
            "the history under the build's snapshot was released {RESCANS} times in a row"
        ))
    }

    /// Hand the scanned graphs to their maintainer, which inserts what it
    /// takes from here on. What landed before stays with the build through
    /// the tap; the indexes turn ready after the fold that takes it, and only
    /// from the handed-over state, so a newer build that has started
    /// meanwhile is not overruled.
    fn hand_over(&self) {
        for target in self.targets {
            target.health.hand_over();
        }
        tracing::debug!("vector build: handed over to the maintainer");
    }

    /// Scan the shard at `snapshot` and insert every member of every index.
    ///
    /// Progress is published to each index's [`HealthSignal`], never to the
    /// persisted definition: the definition key belongs to DDL, and a
    /// background writer on it turns any later statement touching that index
    /// into a write conflict against a write the statement could not have
    /// seen. The denominator is the partition's approximate item count, so
    /// the fraction is an under-estimate that snaps to 1.0 at the end: honest
    /// for a progress bar, never a row count.
    fn scan(&self, snapshot: u64) -> Result<BuildOutcome, ScanFailure> {
        let _pin = self.engine.pin_snapshot_at(snapshot).ok_or_else(|| {
            ScanFailure::Released(format!(
                "the build snapshot {snapshot} is already outside retention"
            ))
        })?;
        let started = std::time::Instant::now();
        // Upper bound over every version and tombstone the levels hold, for
        // the whole partition rather than these labels: deliberately
        // generous, since a progress bar that overshoots and stalls at 100%
        // reads as a hang.
        let estimated_total = LocalNodeStore
            .approximate_count(self.engine)
            .unwrap_or(0)
            .max(1) as f64;
        let mut written = 0u64;
        let mut since_report = 0u64;
        let mut scanned = 0u64;
        let mut cancelled = false;
        LocalNodeStore
            .for_each_in_shard_at_snapshot(
                self.engine,
                Some(snapshot),
                self.shard_id,
                &mut |node_id, _key, record| {
                    scanned += 1;
                    for target in self.targets {
                        if let Some(vec_data) = target.member(record) {
                            // A stored vector the index cannot take fails the
                            // build with the reason rather than leave the node
                            // out of it.
                            super::vector_registry::insert_one(
                                target.hnsw,
                                node_id.as_raw(),
                                &vec_data,
                            )?;
                            written += 1;
                        }
                    }
                    since_report += 1;
                    if since_report >= PROGRESS_INTERVAL {
                        since_report = 0;
                        if self.token.is_cancelled() {
                            cancelled = true;
                            return Ok(std::ops::ControlFlow::Break(()));
                        }
                        let fraction = ((scanned as f64) / estimated_total).min(0.99) as f32;
                        let elapsed_ms = started.elapsed().as_millis() as u64;
                        let eta_ms = if fraction > 0.0 {
                            ((elapsed_ms as f64) * ((1.0 - fraction as f64) / fraction as f64))
                                as u64
                        } else {
                            0
                        };
                        for target in self.targets {
                            target.health.report_rebuild_progress(fraction, eta_ms);
                        }
                    }
                    Ok(std::ops::ControlFlow::Continue(()))
                },
            )
            .map_err(|e| match e {
                StoreError::Storage(StorageError::SnapshotOutsideRetention { .. }) => {
                    ScanFailure::Released(format!("shard scan: {e}"))
                }
                StoreError::VectorAdmission(refused) => ScanFailure::Failed(refused.to_string()),
                e => ScanFailure::Failed(format!("shard scan: {e}")),
            })?;
        if cancelled || self.token.is_cancelled() {
            return Ok(BuildOutcome::Cancelled);
        }
        Ok(BuildOutcome::Complete { scanned: written })
    }

    /// Fold the nodes behind `keys`, Node-partition keys the write tap
    /// delivered, into the graphs.
    ///
    /// Each node is re-read and reconciled rather than inserted as written:
    /// membership can be LOST while the node lives (its vector property
    /// removed, its label changed), and that is decidable from the current
    /// record alone. A node that is still a member is upserted; one that is
    /// not is removed from the graph, which repairs the links around it and
    /// later reuses its slot.
    ///
    /// Returns `false` when the build was cancelled before a chunk: checked
    /// under the graphs' write locks, so no chunk lands after a newer build
    /// has taken the indexes over.
    ///
    /// The read and the insert happen under the graphs' write locks. A writer
    /// that inserts its own vector after its record landed is ordered by the
    /// same lock; one that inserted before (an interactive statement, ahead
    /// of its commit) is delivered again by the tap when the commit lands,
    /// and that later fold reads the committed record.
    fn fold(&self, keys: &[Vec<u8>]) -> Result<bool, String> {
        // Other shards' rows and the per-version keys of temporal nodes
        // decode to nothing these indexes hold.
        let ids: Vec<NodeId> = keys
            .iter()
            .filter_map(|key| coordinode_core::graph::node::decode_node_key(key))
            .filter(|(shard, _)| *shard == self.shard_id)
            .map(|(_, id)| id)
            .collect();
        for chunk in ids.chunks(TAP_FOLD_CHUNK) {
            let mut graphs = self
                .targets
                .iter()
                .map(|t| t.hnsw.write())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| "vector index lock poisoned".to_string())?;
            if self.token.is_cancelled() {
                return Ok(false);
            }
            let read_txn = coordinode_storage::engine::transaction::Transaction::new(
                self.engine,
                None,
                coordinode_core::txn::timestamp::Timestamp::ZERO,
                None,
            );
            let records = LocalNodeStore
                .get_many(&read_txn, self.shard_id, chunk)
                .map_err(|e| format!("fold read: {e}"))?;
            let mut batches: Vec<Vec<(u64, Vec<f32>)>> = vec![Vec::new(); self.targets.len()];
            for (node_id, record) in chunk.iter().zip(records) {
                for ((target, graph), batch) in self.targets.iter().zip(&graphs).zip(&mut batches) {
                    match record.as_ref().and_then(|r| target.member(r)) {
                        Some(vec_data) => batch.push((node_id.as_raw(), vec_data)),
                        // Deleted, relabelled or stripped of its vector: out of
                        // the graph, if the graph holds it.
                        None => {
                            graph.remove(node_id.as_raw());
                        }
                    }
                }
            }
            for (graph, batch) in graphs.iter_mut().zip(batches) {
                if !batch.is_empty() {
                    graph.insert_batch(batch).map_err(|e| e.to_string())?;
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

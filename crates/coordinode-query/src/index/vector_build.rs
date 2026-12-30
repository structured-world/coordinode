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
use coordinode_vector::hnsw::{AdmissionError, HnswIndex};
use coordinode_vector::storage::VectorTierHandle;

use crate::index::BuildToken;

/// Nodes folded per hold of the graphs' write locks, bounding how long a fold
/// keeps a partial-recall search of a rebuilding index waiting.
const TAP_FOLD_CHUNK: usize = 1024;

/// Vectors a scan writes together: stored under one hold of the set of trees,
/// which a repair or a checkpoint waits for, then taken into the graphs.
const SCAN_GROUP: usize = 256;

/// Nodes scanned between two progress reports.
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

/// The step a test runs in a build before it reads the first stored vector.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_SCAN: parking_lot::Mutex<Option<BeforeTakeHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_scan(token: &BuildToken) {
    let hook = BEFORE_SCAN.lock().take();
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
    /// The truth tier was repaired since the scan's start, from nodes its
    /// snapshot may not have: a scan from a later one stores nothing older.
    Repaired,
    /// Anything else; the build fails with it.
    Failed(String),
}

/// Where a scan starts.
#[derive(Clone, Copy)]
struct ScanStart {
    snapshot: u64,
    /// The truth tier's [`VectorTierHandle::rewrites`] before the snapshot
    /// was taken.
    rewrites: u64,
}

/// What a scan brought to the indexes so far.
#[derive(Default)]
struct Taken {
    /// Vectors met, over all the indexes.
    vectors: u64,
    /// The first vector the graph refused while the survey went on.
    refused: Option<AdmissionError>,
    /// Vectors met and not yet written, each with its node and the index it
    /// is of, by position.
    group: Vec<(usize, u64, Vec<f32>)>,
    /// Whether a group was not stored for a repair of the truth tier since
    /// the scan's start.
    repaired: bool,
}

/// How far a scan is.
struct ScanProgress {
    started: std::time::Instant,
    /// The nodes there are to read, by an estimate that is never zero.
    total: f64,
    scanned: u64,
}

impl ScanProgress {
    /// A scan of about `total` nodes, starting now.
    fn of(total: usize) -> Self {
        Self {
            started: std::time::Instant::now(),
            total: total.max(1) as f64,
            scanned: 0,
        }
    }

    /// Count one node read. Returns whether a report is due.
    fn passed_one(&mut self) -> bool {
        self.scanned += 1;
        self.scanned.is_multiple_of(PROGRESS_INTERVAL)
    }

    /// The part of the nodes read, never the whole before the end, and the
    /// milliseconds the rest takes at that pace.
    fn fraction_and_eta(&self) -> (f32, u64) {
        let fraction = ((self.scanned as f64) / self.total).min(0.99) as f32;
        let elapsed_ms = self.started.elapsed().as_millis() as u64;
        let eta_ms = if fraction > 0.0 {
            ((elapsed_ms as f64) * ((1.0 - fraction as f64) / fraction as f64)) as u64
        } else {
            0
        };
        (fraction, eta_ms)
    }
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

/// The dimension the vectors stored for an index have, as one read of them
/// all finds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SurveyedDimension {
    /// No vector is stored for the index.
    None,
    /// The one all of them have.
    One(usize),
    /// They have more than one: the first met, and the first that differs.
    /// No index can hold them.
    Mixed(usize, usize),
}

impl SurveyedDimension {
    /// Take in a stored vector of `dimension`. An empty one is of none: the
    /// graph refuses it, whatever the index takes.
    pub(super) fn meet(&mut self, dimension: usize) {
        *self = match *self {
            Self::None if dimension > 0 => Self::One(dimension),
            Self::One(first) if dimension > 0 && dimension != first => {
                Self::Mixed(first, dimension)
            }
            unmoved => unmoved,
        };
    }
}

/// The survey of the vectors stored for one index, by the scan that fills its
/// graph or by one of its own.
pub(crate) struct Survey<'a> {
    /// What the vectors read so far have. Kept over a scan started afresh:
    /// commits were let through by the first one met.
    found: core::cell::Cell<SurveyedDimension>,
    /// Told the dimension of the first vector met.
    met: &'a dyn Fn(usize),
    /// Told the outcome once every stored vector was read, or two that differ
    /// were, and how many were read; never of a scan stopped or failed. A
    /// build filling the graph goes on while it returns `true`.
    concluded: &'a dyn Fn(SurveyedDimension, u64) -> bool,
}

impl<'a> Survey<'a> {
    pub(crate) fn new(
        met: &'a dyn Fn(usize),
        concluded: &'a dyn Fn(SurveyedDimension, u64) -> bool,
    ) -> Self {
        Self {
            found: core::cell::Cell::new(SurveyedDimension::None),
            met,
            concluded,
        }
    }

    /// Take in a stored vector of `dimension`. Returns whether the survey
    /// goes on: two that differ decide it.
    fn meet(&self, dimension: usize) -> bool {
        let before = self.found.get();
        let mut found = before;
        found.meet(dimension);
        if found != before {
            self.found.set(found);
            if let SurveyedDimension::One(first) = found {
                (self.met)(first);
            }
        }
        !matches!(found, SurveyedDimension::Mixed(..))
    }

    /// Read every vector the index has in `engine` for its dimension alone,
    /// no graph touched, and conclude. Not concluded when `stopped` came
    /// first.
    ///
    /// # Errors
    ///
    /// A storage failure, or a history released under every one of
    /// [`RESCANS`] snapshots in a row.
    pub(crate) fn read_stored(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        (carriers, field_id): (Option<&super::membership::LabelCarriers>, u32),
        stopped: &dyn Fn() -> bool,
    ) -> Result<(), StoreError> {
        for _ in 0..RESCANS {
            // Above everything landed: what a caller waited to land is in it.
            let snapshot = engine.snapshot_boundary();
            let Some(_pin) = engine.pin_snapshot_at(snapshot) else {
                continue;
            };
            let mut vectors = 0u64;
            if stopped() {
                return Ok(());
            }
            let scanned = LocalNodeStore.for_each_in_shard_at_snapshot(
                engine,
                Some(snapshot),
                shard_id,
                stopped,
                &mut |_, _, record| {
                    if let Some(vector) = member_vector(carriers, field_id, record) {
                        vectors += 1;
                        if !self.meet(vector.len()) {
                            return Ok(std::ops::ControlFlow::Break(()));
                        }
                    }
                    Ok(std::ops::ControlFlow::Continue(()))
                },
            );
            match scanned {
                Ok(std::ops::ControlFlow::Break(())) => return Ok(()),
                Ok(std::ops::ControlFlow::Continue(())) => {
                    (self.concluded)(self.found.get(), vectors);
                    return Ok(());
                }
                Err(StoreError::Storage(StorageError::SnapshotOutsideRetention { .. })) => {}
                Err(e) => return Err(e),
            }
        }
        Err(StoreError::Invariant(format!(
            "the history under the survey's snapshot was released {RESCANS} times in a row"
        )))
    }
}

/// The vector `record` has in property `field_id`, when it is of a node
/// carrying the label `carriers` are of, its type's implied ones included.
pub(super) fn member_vector(
    carriers: Option<&super::membership::LabelCarriers>,
    field_id: u32,
    record: &NodeRecord,
) -> Option<Vec<f32>> {
    if !carriers.is_some_and(|carriers| carriers.carried_by(&record.labels)) {
        return None;
    }
    record.props.get(&field_id).and_then(try_extract_vector)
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
    /// The index's truth tier, of the same registration as the graph
    /// ([`crate::index::VectorIndexRegistry::graph_to_fill`]); `None` for an
    /// index without one.
    pub tier: Option<&'a VectorTierHandle>,
}

impl BuildTarget<'_> {
    /// Store `vectors` in the truth tier, before the graph takes them. Once
    /// the index was let go of nothing is stored, and the graph filled on is
    /// nobody's.
    fn store<'v>(
        &self,
        vectors: impl IntoIterator<Item = (u64, &'v [f32])>,
    ) -> Result<(), StoreError> {
        let Some(tier) = self.tier else {
            return Ok(());
        };
        match tier.store(vectors) {
            Ok(_stored) => Ok(()),
            Err(e) => Err(match e.downcast::<StorageError>() {
                Ok(e) => StoreError::Storage(*e),
                Err(e) => StoreError::Invariant(format!("store the vectors of an index: {e}")),
            }),
        }
    }

    /// The vector `record` contributes to this index, if it is a member.
    fn member(&self, record: &NodeRecord) -> Option<Vec<f32>> {
        member_vector(self.carriers, self.field_id, record)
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
        self.run_with(None)
    }

    /// [`Self::run`] of one index declared without a dimension, telling
    /// `survey` the one its stored vectors have. A vector its graph refuses
    /// for itself (zero under cosine) fails the graph here, and only once the
    /// survey has concluded: that says nothing of the index.
    pub(crate) fn run_surveying(&self, survey: &Survey<'_>) -> Result<BuildOutcome, String> {
        debug_assert_eq!(self.targets.len(), 1, "a survey is of one index");
        self.run_with(Some(survey))
    }

    fn run_with(&self, survey: Option<&Survey<'_>>) -> Result<BuildOutcome, String> {
        let rewrites = self.tier_rewrites();
        let (tap, snapshot) = LocalNodeStore
            .tap_writes(self.engine)
            .map_err(|e| format!("open the write tap: {e}"))?;
        tracing::debug!(
            snapshot,
            indexes = self.targets.len(),
            "vector build: tap open"
        );
        let start = ScanStart { snapshot, rewrites };
        let mut outcome = self.scan_from(&tap, start, survey)?;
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
                    let start = self.rebase(&tap)?;
                    // A survey concluded with the first scan.
                    outcome = self.scan_from(&tap, start, None)?;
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

    /// How many times the indexes' truth tier, one store for all of them, was
    /// rewritten so far; a repair under way is waited for.
    fn tier_rewrites(&self) -> u64 {
        let Some(tier) = self.targets.iter().find_map(|target| target.tier) else {
            return 0;
        };
        let _held = self.engine.hold_tree_set();
        tier.rewrites()
    }

    /// Start over: empty `tap`, and take a snapshot above everything landed.
    fn rebase(&self, tap: &WriteTap) -> Result<ScanStart, String> {
        let rewrites = self.tier_rewrites();
        let snapshot = self
            .engine
            .rebase_tap(tap)
            .map_err(|e| format!("rebase the write tap: {e}"))?;
        Ok(ScanStart { snapshot, rewrites })
    }

    /// Scan from `start`, starting over from a fresh snapshot while the
    /// history under the snapshot was released (a partition cleared or
    /// range-dropped since it was taken) or the truth tier was repaired. The
    /// refusal itself says of the first: the tap is marked only after the
    /// history goes, so it can lag a scan that already failed. A fresh
    /// snapshot sits above every seqno handed out, the release's included,
    /// and the rebase restarts the tap with it. After a repair the tap goes
    /// on: the graphs have what the ended scan met, and a node that left them
    /// since is known by the tap alone.
    ///
    /// # Errors
    ///
    /// A scan failure of another kind, a failure to rebase the tap, or a scan
    /// ended so [`RESCANS`] times in a row.
    fn scan_from(
        &self,
        tap: &WriteTap,
        mut start: ScanStart,
        survey: Option<&Survey<'_>>,
    ) -> Result<BuildOutcome, String> {
        for _ in 0..RESCANS {
            match self.scan(start, survey) {
                Ok(outcome) => return Ok(outcome),
                Err(ScanFailure::Released(why)) => {
                    tracing::debug!(%why, "vector build: history released, scanning afresh");
                    start = self.rebase(tap)?;
                }
                Err(ScanFailure::Repaired) => {
                    tracing::debug!("vector build: truth tier repaired, scanning afresh");
                    // In this order: a repair counted later is noticed.
                    let rewrites = self.tier_rewrites();
                    let snapshot = self.engine.snapshot_boundary();
                    start = ScanStart { snapshot, rewrites };
                }
                Err(ScanFailure::Failed(err)) => return Err(err),
            }
        }
        Err(format!(
            "the build's scan lost its snapshot or met a repair {RESCANS} times in a row"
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

    /// Scan the shard from `start` and insert every member of every index.
    ///
    /// Progress is published to each index's [`HealthSignal`], never to the
    /// persisted definition: the definition key belongs to DDL, and a
    /// background writer on it turns any later statement touching that index
    /// into a write conflict against a write the statement could not have
    /// seen. The denominator is the partition's approximate item count, so
    /// the fraction is an under-estimate that snaps to 1.0 at the end: honest
    /// for a progress bar, never a row count.
    fn scan(
        &self,
        ScanStart { snapshot, rewrites }: ScanStart,
        survey: Option<&Survey<'_>>,
    ) -> Result<BuildOutcome, ScanFailure> {
        #[cfg(any(test, feature = "test-hooks"))]
        before_scan(self.token);
        let _pin = self.engine.pin_snapshot_at(snapshot).ok_or_else(|| {
            ScanFailure::Released(format!(
                "the build snapshot {snapshot} is already outside retention"
            ))
        })?;
        // Upper bound over every version and tombstone the levels hold, for
        // the whole partition rather than these labels: deliberately
        // generous, since a progress bar that overshoots and stalls at 100%
        // reads as a hang.
        let estimated_total = LocalNodeStore.approximate_count(self.engine).unwrap_or(0);
        let mut progress = ScanProgress::of(estimated_total);
        let mut taken = Taken::default();
        let cancelled = LocalNodeStore
            .for_each_in_shard_at_snapshot(
                self.engine,
                Some(snapshot),
                self.shard_id,
                &|| self.token.is_cancelled(),
                &mut |node_id, _key, record| {
                    if self
                        .take_node((node_id, record), survey, rewrites, &mut taken)?
                        .is_break()
                    {
                        return Ok(std::ops::ControlFlow::Break(()));
                    }
                    if progress.passed_one() {
                        self.report(&progress);
                    }
                    Ok(std::ops::ControlFlow::Continue(()))
                },
            )
            .and_then(|walked| {
                if walked.is_continue() && !self.token.is_cancelled() {
                    self.write_group(survey.is_some(), rewrites, &mut taken)?;
                }
                Ok(walked)
            })
            .map_err(|e| match e {
                _ if taken.repaired => ScanFailure::Repaired,
                StoreError::Storage(StorageError::SnapshotOutsideRetention { .. }) => {
                    ScanFailure::Released(format!("shard scan: {e}"))
                }
                StoreError::VectorAdmission(refused) => ScanFailure::Failed(refused.to_string()),
                e => ScanFailure::Failed(format!("shard scan: {e}")),
            })?
            .is_break();
        // Read to the end, the survey stands though the graph is no longer
        // this build's.
        if !cancelled
            && let Some(survey) = survey
            && !(survey.concluded)(survey.found.get(), taken.vectors)
        {
            return Ok(BuildOutcome::Cancelled);
        }
        if cancelled || self.token.is_cancelled() {
            return Ok(BuildOutcome::Cancelled);
        }
        if let Some(refused) = taken.refused {
            return Err(ScanFailure::Failed(refused.to_string()));
        }
        Ok(BuildOutcome::Complete {
            scanned: taken.vectors,
        })
    }

    /// Bring the scanned node `node_id` into every index it is a member of,
    /// and its vectors to `survey`. Breaks once two of them decided it: they
    /// differ in dimension.
    ///
    /// # Errors
    ///
    /// As [`Self::write_group`].
    fn take_node(
        &self,
        (node_id, record): (NodeId, &NodeRecord),
        survey: Option<&Survey<'_>>,
        rewrites: u64,
        taken: &mut Taken,
    ) -> Result<std::ops::ControlFlow<()>, StoreError> {
        for (at, target) in self.targets.iter().enumerate() {
            let Some(vector) = target.member(record) else {
                continue;
            };
            taken.vectors += 1;
            if survey.is_some_and(|survey| !survey.meet(vector.len())) {
                return Ok(std::ops::ControlFlow::Break(()));
            }
            // Of what the graph refused only the first counts, and the graph
            // takes no more: the survey alone reads on.
            if taken.refused.is_some() {
                continue;
            }
            taken.group.push((at, node_id.as_raw(), vector));
        }
        if taken.group.len() >= SCAN_GROUP {
            self.write_group(survey.is_some(), rewrites, taken)?;
        }
        Ok(std::ops::ControlFlow::Continue(()))
    }

    /// Store the vectors met since the last group, then take them into their
    /// graphs. What the scan's snapshot has of a node changed since is
    /// written over by the fold of that change, which the build ends with
    /// unless it is stopped. Only a repair stores a vector later than the
    /// snapshot meanwhile, and none is stored over one: once the truth tier
    /// was rewritten more than `rewrites` times, the scan ends
    /// ([`Taken::repaired`]).
    ///
    /// # Errors
    ///
    /// The truth tier was repaired, a failure to store them, or a stored
    /// vector the index cannot take, unless the scan is `surveying` and still
    /// to read the others: it fails the build with the reason rather than
    /// leave the node out of the index.
    fn write_group(
        &self,
        surveying: bool,
        rewrites: u64,
        taken: &mut Taken,
    ) -> Result<(), StoreError> {
        let group = std::mem::take(&mut taken.group);
        if let Some(tier) = self.targets.iter().find_map(|target| target.tier) {
            let _held = self.engine.hold_tree_set();
            if tier.rewrites() != rewrites {
                taken.repaired = true;
                return Err(StoreError::Invariant(
                    "the truth tier was repaired during the scan".to_string(),
                ));
            }
            for (at, target) in self.targets.iter().enumerate() {
                let of_target = group.iter().filter(|(of, ..)| *of == at);
                target.store(of_target.map(|(_, id, vector)| (*id, vector.as_slice())))?;
            }
        }
        for (at, id, vector) in group {
            if taken.refused.is_some() {
                break;
            }
            match super::vector_registry::insert_one(self.targets[at].hnsw, id, &vector) {
                Err(refused) if surveying => taken.refused = Some(refused),
                inserted => inserted?,
            }
        }
        Ok(())
    }

    /// Publish how far the scan is, unless the build was cancelled: the
    /// indexes are another's to report on then. The walk ends on the token by
    /// itself, never here, where it would pass for one read to the end.
    fn report(&self, progress: &ScanProgress) {
        if self.token.is_cancelled() {
            return;
        }
        let (fraction, eta_ms) = progress.fraction_and_eta();
        for target in self.targets {
            target.health.report_rebuild_progress(fraction, eta_ms);
        }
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
    ///
    /// The set of trees is held over the read and the write to the truth
    /// tier, since before the graphs are locked: a search never waits for a
    /// repair through them.
    fn fold(&self, keys: &[Vec<u8>]) -> Result<bool, String> {
        // Other shards' rows and the per-version keys of temporal nodes
        // decode to nothing these indexes hold.
        let ids: Vec<NodeId> = keys
            .iter()
            .filter_map(|key| coordinode_core::graph::node::decode_node_key(key))
            .filter(|(shard, _)| *shard == self.shard_id)
            .map(|(_, id)| id)
            .collect();
        let stores = self.targets.iter().any(|target| target.tier.is_some());
        for chunk in ids.chunks(TAP_FOLD_CHUNK) {
            let held = stores.then(|| self.engine.hold_tree_set());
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
            for (target, batch) in self.targets.iter().zip(&batches) {
                target
                    .store(batch.iter().map(|(id, vector)| (*id, vector.as_slice())))
                    .map_err(|e| e.to_string())?;
            }
            drop(held);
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

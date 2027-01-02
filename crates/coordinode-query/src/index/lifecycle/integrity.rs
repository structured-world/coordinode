//! Logical checks of B-tree index generations against the records their
//! entries are derived from.
//!
//! A generation is checked both ways: every stored record of the label for
//! the entries its own values give it, and every entry for a record that
//! holds its value. A disagreement is repaired entry by entry, each repair
//! committed only while the record and the entry are still as the check
//! read them and the index still serves from the checked generation; damage
//! too wide to repair that way rebuilds the index into a fresh generation.
//! Two records holding one unique value are reported, never resolved by
//! changing a record.
//!
//! The durable state is one [`IndexIntegrityRecord`] per generation: what is
//! known about it, the disagreements reported, and the latest check. Reads
//! and writes that meet a disagreement report it to the registry; the
//! maintenance thread of [`IndexBuildService`] records the report and admits
//! a check. A check moves through its states as a build does: every move is
//! a catalog commit conditioned on the record the mover read, and the
//! executor's token fences one that lost the check. Only a complete check
//! with no disagreement left, and no report arriving while it ran, marks
//! the generation verified; repairing one entry proves nothing about the
//! others.

use std::sync::Arc;
use std::time::{Duration, Instant};

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::index::derive::{EntryOwner, IndexInterpretation};
use coordinode_modality::{
    CheckState, IndexCheck, IndexIntegrityRecord, IndexStore as _, Integrity, LocalIndexStore,
    LocalNodeStore, Mismatch, NodeStore as _, StoreError,
};
use coordinode_storage::engine::transaction::Transaction;

use super::{
    IndexBuildService, Shared, WaitEnd, begin, begin_catalog_move, cannot_move_here,
    is_being_applied, is_contention, move_attempts, next_token, panic_message, text,
};
use crate::index::definition::{
    BuildFailure, GenerationId, IndexBuildRecord, IndexDefinition, IndexId, IndexState, IndexType,
};
use crate::index::membership::CatalogMembership;
use crate::index::registry::IntegrityReport;

mod verify;

/// Complete passes a check makes before it gives up repairing entry by
/// entry and rebuilds: a pass that repaired something is followed by one
/// that confirms the repairs, so two passes settle any damage the first one
/// found, and a third finding more means the index is being damaged as it is
/// checked.
const MAX_PASSES: u32 = 3;

/// How long the maintenance thread waits for a report before it looks at
/// the periodic checks again.
const MAINTENANCE_TICK: Duration = Duration::from_secs(1);

/// One admitted check as this process waits for it. Its waiters hold it, so
/// what a later check of the generation comes to is never taken for its
/// outcome.
struct AwaitedCheck {
    /// Which check of the generation: [`IndexCheck::admission`].
    admission: u64,
    /// How it ended, once it did.
    // no-std: once_cell::race::OnceBox
    ended: std::sync::OnceLock<Executed>,
}

impl AwaitedCheck {
    fn has_ended(&self) -> bool {
        self.ended.get().is_some()
    }
}

/// Where this process stands with the checks of one generation. Read and
/// moved under the lock of [`Shared::checks`].
#[derive(Default)]
pub(super) struct CheckSlot {
    /// The checks asked for here in the order they were admitted: the latest,
    /// and those before it that have not ended.
    awaited: Vec<Arc<AwaitedCheck>>,
    /// Whether the generation is queued or held by an executor, which takes
    /// whatever check the catalog has admitted by then.
    executing: bool,
    /// Whether this member's mark asked for a check meanwhile.
    marked: bool,
}

impl CheckSlot {
    /// Wait for the pending check `admission`. Whether an executor is to be
    /// started for it.
    fn ask(&mut self, admission: u64) -> bool {
        // One that ended here while the record shows it pending could not
        // record its end, and nothing holds it any more: it is run again.
        if !self.executing {
            self.awaited
                .retain(|check| check.admission != admission || !check.has_ended());
        }
        if self
            .awaited
            .last()
            .is_none_or(|latest| latest.admission < admission)
        {
            self.awaited.retain(|check| !check.has_ended());
            self.awaited.push(Arc::new(AwaitedCheck {
                admission,
                ended: std::sync::OnceLock::new(),
            }));
        }
        !core::mem::replace(&mut self.executing, true)
    }

    /// End the check `admission` with `executed`, unless it ended before.
    fn end(&mut self, admission: u64, executed: &Executed) {
        self.end_each(executed, |at| at == admission);
    }

    /// End every check `which` names with `executed`, unless it ended before.
    fn end_each(&mut self, executed: &Executed, which: impl Fn(u64) -> bool) {
        for check in self.awaited.iter().filter(|check| which(check.admission)) {
            check.ended.get_or_init(|| executed.clone());
        }
        let latest = self.awaited.last().map(|check| check.admission);
        self.awaited
            .retain(|check| Some(check.admission) == latest || !check.has_ended());
    }

    /// End the checks before `admission`, which the catalog holds by now.
    /// What one of them came to is known where this process cancelled it or
    /// admitted the one after it, and it ended then; of any other it is not.
    fn end_before(&mut self, admission: u64) {
        self.end_each(&Executed::Replaced, |at| at < admission);
    }

    /// End what an executor is done with. A check asked for after it came to
    /// the generation stays awaited.
    fn close(&mut self, ended: Ended) {
        let Some(admission) = ended.admission else {
            return self.end_each(&ended.executed, |at| at <= ended.asked);
        };
        self.end(admission, &ended.executed);
        // The catalog was read after those up to `asked` were admitted.
        self.end_before(admission.max(ended.asked + 1));
    }
}

/// The outcome of a check, as a waiter receives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    /// Every entry agrees with its record; the generation is verified.
    Verified {
        /// Records and entries checked.
        checked: u64,
        /// Disagreements repaired on the way.
        repaired: u64,
    },
    /// Records themselves break the unique constraint (two hold one value):
    /// no entry can represent them, the generation stays suspect, and the
    /// records are left as they are.
    SourceConflicts {
        /// The conflicts found.
        conflicts: Vec<Mismatch>,
    },
    /// The damage was too wide to repair entry by entry: the index is being
    /// rebuilt into `generation`.
    Rebuilding {
        /// The generation the rebuild fills.
        generation: GenerationId,
    },
    /// The check could not finish.
    Failed(String),
    /// The check was cancelled, or its generation stopped serving.
    Cancelled,
}

/// One check as inspection shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckStatus {
    /// The checked generation, the check's identity.
    pub generation: GenerationId,
    /// Its integrity record.
    pub record: IndexIntegrityRecord,
    /// Whether an executor of this process runs it now.
    pub running_here: bool,
    /// Why the record's check failed: as recorded, or, where the failure
    /// could not be recorded, as the executor of this process met it.
    pub failure: Option<String>,
    /// The index the record names, while its definition exists. `None`
    /// once the index is dropped.
    pub index: Option<super::BuildIndex>,
}

/// What an executor took: the definition it checks, which every repair is
/// bound to as stored, and its token.
struct Taken {
    def: IndexDefinition,
    token: u64,
    /// Which check of the generation it took.
    admission: u64,
}

/// What an executor is done with, and how it ended for this process.
struct Ended {
    /// The check that did; `None` for one the executor learned nothing of:
    /// then those up to `asked` did.
    admission: Option<u64>,
    /// The latest check asked for here when the executor came to the
    /// generation; 0 for one that took its check.
    asked: u64,
    executed: Executed,
}

/// How a check's executor ended.
#[derive(Clone)]
enum Executed {
    /// The check reached this outcome.
    Outcome(CheckOutcome),
    /// Another executor has the check: the record will carry its outcome.
    Lost,
    /// Another executor had the check and the record is of a later one by
    /// now: what it came to is not known here.
    Replaced,
}

/// What a waiter is told of a check that is [`Executed::Replaced`].
fn replaced_unread() -> CheckOutcome {
    CheckOutcome::Failed(
        "another check was admitted before the outcome of this one, run by another executor, \
         was read"
            .into(),
    )
}

/// Log how the check of `generation` ended and how long it took: lookups
/// read the records instead of the generation until it is verified.
fn log_check_end(generation: GenerationId, executed: &Executed, took: core::time::Duration) {
    let generation = generation.as_raw();
    let took_ms = took.as_millis();
    match executed {
        Executed::Outcome(CheckOutcome::Verified { checked, repaired }) => tracing::info!(
            generation,
            checked,
            repaired,
            took_ms,
            "index generation checked: verified"
        ),
        Executed::Outcome(CheckOutcome::SourceConflicts { conflicts }) => tracing::warn!(
            generation,
            conflicts = conflicts.len(),
            took_ms,
            "index generation checked: records break its constraint, it stays suspect"
        ),
        Executed::Outcome(CheckOutcome::Rebuilding { generation: into }) => tracing::warn!(
            generation,
            into = into.as_raw(),
            took_ms,
            "index generation checked: damage too wide to repair, rebuilding"
        ),
        Executed::Outcome(CheckOutcome::Failed(reason)) => tracing::warn!(
            generation,
            %reason,
            took_ms,
            "index generation check failed"
        ),
        Executed::Outcome(CheckOutcome::Cancelled) => {
            tracing::info!(generation, took_ms, "index generation check cancelled")
        }
        Executed::Lost => tracing::info!(
            generation,
            took_ms,
            "index generation check stopped: another executor holds it"
        ),
        Executed::Replaced => tracing::info!(
            generation,
            took_ms,
            "index generation check stopped: another check was admitted since"
        ),
    }
}

/// Log how the check of this member's own copy of `generation` ended.
fn log_local_end(generation: GenerationId, outcome: &Result<LocalOutcome, String>) {
    let generation = generation.as_raw();
    match outcome {
        Ok(LocalOutcome::Verified) => tracing::info!(
            generation,
            "this member's index copy agrees with its records; it serves again"
        ),
        Ok(LocalOutcome::Replaced) => tracing::info!(
            generation,
            "this member's index copy was replaced from a peer and agrees with its records; it \
             serves again"
        ),
        Ok(LocalOutcome::Disagrees { found }) => tracing::warn!(
            generation,
            found,
            "this member's index copy disagrees with its records; it answers from the records \
             until it is replaced"
        ),
        Ok(LocalOutcome::Stopped) => {}
        Err(e) => tracing::warn!(
            generation,
            error = %e,
            "the check of this member's index copy failed"
        ),
    }
}

/// Log what one pass over the records cost, for the generations it read.
fn log_pass(targets: &[verify::Target<'_>], stats: &verify::VerifyStats) {
    tracing::info!(
        generations = targets.len(),
        source_rows = stats.source_rows,
        source_bytes = stats.source_bytes,
        decoded_rows = stats.decoded_rows,
        decoded_bytes = stats.decoded_bytes,
        expected_entries = stats.expected_entries,
        stored_entries = stats.stored_entries,
        spilled_runs = stats.spilled_runs,
        spilled_bytes = stats.spilled_bytes,
        scan_ms = stats.scan.as_millis(),
        sort_ms = stats.sort.as_millis(),
        compare_ms = stats.compare.as_millis(),
        "index check pass read the records"
    );
    for (name, value) in [
        (
            "coordinode_index_check_source_rows_total",
            stats.source_rows,
        ),
        (
            "coordinode_index_check_source_bytes_total",
            stats.source_bytes,
        ),
        (
            "coordinode_index_check_decoded_rows_total",
            stats.decoded_rows,
        ),
        (
            "coordinode_index_check_decoded_bytes_total",
            stats.decoded_bytes,
        ),
        (
            "coordinode_index_check_expected_entries_total",
            stats.expected_entries,
        ),
        (
            "coordinode_index_check_stored_entries_total",
            stats.stored_entries,
        ),
        (
            "coordinode_index_check_spilled_runs_total",
            stats.spilled_runs,
        ),
        (
            "coordinode_index_check_spilled_bytes_total",
            stats.spilled_bytes,
        ),
    ] {
        metrics::counter!(name).increment(value);
    }
    for (phase, took) in [
        ("scan", stats.scan),
        ("sort", stats.sort),
        ("compare", stats.compare),
    ] {
        metrics::histogram!("coordinode_index_check_phase_seconds", "phase" => phase)
            .record(took.as_secs_f64());
    }
}

/// The directory under the data directory a check pass spills to. Its files
/// are unnamed and vanish with the process, so nothing there outlives one.
const CHECK_SCRATCH_DIR: &str = "index-check";

/// How a check of this member's own copy ended.
enum LocalOutcome {
    /// Every entry agrees with this member's records: the mark is lifted.
    Verified,
    /// The copy disagreed, a replacement filled from a peer was published,
    /// and it agrees: the mark is lifted.
    Replaced,
    /// Entries missing or wrong: the copy stays unfit here.
    Disagrees { found: u64 },
    /// The process is stopping, the generation stopped serving, or a finding
    /// arrived during the pass; nothing is concluded.
    Stopped,
}

/// Generations waiting for the next shared pass, and whether a thread runs
/// the passes.
#[derive(Default)]
pub(super) struct CheckQueue {
    pending: Vec<GenerationId>,
    running: bool,
}

/// A check the pass thread holds: one generation, carried from pass to pass
/// until it concludes.
struct Active {
    generation: GenerationId,
    taken: Taken,
    /// Disagreements repaired by this executor across its passes.
    repaired: u64,
    started: Instant,
    /// This member's evidence revision when the latest pass began reading.
    local_revision: u64,
}

/// What became of disagreements a read reported.
enum ReportFate {
    /// Recorded against the generation, with the check of this
    /// [`IndexCheck::admission`] pending.
    Recorded(u64),
    /// Not recorded: the index no longer serves from the generation, or this
    /// member takes no writes and checks its own copy instead.
    NotHere,
    /// Nothing to record: every one was resolved before it was looked at, or
    /// the check of the generation running here answers for this member's
    /// mark.
    Resolved,
}

/// Run `f`, a panic in it reported as its error.
fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .unwrap_or_else(|panic| Err(panic_message(&*panic)))
}

impl IndexBuildService {
    /// Start the maintenance thread: it records the disagreements reads and
    /// writes report, admits a check of each generation they name, and asks
    /// for the periodic check of every B-tree index. Stopped by
    /// [`Self::shutdown`].
    ///
    /// # Errors
    ///
    /// The thread could not be started.
    pub fn start_maintenance(&self) -> Result<(), String> {
        let shared = Arc::clone(&self.shared);
        let thread = std::thread::Builder::new()
            .name("index-integrity".into())
            .spawn(move || {
                let service = IndexBuildService { shared };
                while !service
                    .shared
                    .stopping
                    .load(core::sync::atomic::Ordering::Acquire)
                {
                    let env = service.shared.env.as_ref();
                    let reports = env.registry().take_reports(MAINTENANCE_TICK);
                    if !reports.is_empty() {
                        service.record_reports(reports);
                    }
                    if env.registry().take_overflow() {
                        service.admit_unfit_here();
                    }
                    service.sweep();
                }
            })
            .map_err(|e| format!("start the index maintenance thread: {e}"))?;
        self.shared.executors.lock().push(thread);
        Ok(())
    }

    /// Record `reports` in the integrity records of their generations, and
    /// admit and run a check of each. A member that takes no writes records
    /// nothing; its own reads keep answering from the records.
    pub(super) fn record_reports(&self, mut reports: Vec<IntegrityReport>) {
        // Grouped by generation where they lie, sorted in place: the batch
        // is not copied into groups.
        reports.sort_unstable_by_key(|report| report.generation);
        let mut rest = reports.as_mut_slice();
        while let Some(first) = rest.first() {
            let (index, generation) = (first.index, first.generation);
            let len = rest
                .iter()
                .take_while(|report| report.generation == generation)
                .count();
            let (found, tail) = core::mem::take(&mut rest).split_at_mut(len);
            rest = tail;
            match self.record(index, generation, found) {
                Ok(ReportFate::Recorded(admitted)) => {
                    if let Err(e) = self.run_admitted(generation, admitted) {
                        tracing::warn!(generation = generation.as_raw(), error = %e,
                            "could not start the check of a reported index generation");
                    }
                }
                // Not recorded here: this member's own copy is checked here.
                Ok(ReportFate::NotHere) => self.submit_local_check(generation),
                // Every reported disagreement was resolved before it was
                // recorded: by a check that ran meanwhile, or by a writer.
                Ok(ReportFate::Resolved) => {}
                Err(e) => tracing::warn!(generation = generation.as_raw(), error = %e,
                    "could not record an index disagreement; this member answers from the \
                     records until a check runs"),
            }
        }
    }

    /// Admit the check of every generation this member found its copy of
    /// unfit, as its marks name them: for findings whose reports were
    /// dropped at the queue's bound, and marks read back at open.
    fn admit_unfit_here(&self) {
        for generation in self.shared.env.registry().unfit_here() {
            self.admit_marked(generation);
        }
    }

    /// Admit the check of `generation` this member's mark of it asks for.
    fn admit_marked(&self, generation: GenerationId) {
        let registry = self.shared.env.registry();
        let Some(index) = registry.index_of_generation(generation) else {
            // A generation that left the catalog: nothing serves from it to
            // check.
            return;
        };
        if !registry.look_at(index, |d| d.is_some_and(|d| d.state == IndexState::Ready)) {
            // Still being built: nothing reads it, and its publication admits
            // the check.
            return;
        }
        match self.record(index, generation, &mut []) {
            Ok(ReportFate::Recorded(admitted)) => {
                if let Err(e) = self.run_admitted(generation, admitted) {
                    tracing::warn!(generation = generation.as_raw(), error = %e,
                        "could not start the check of an index generation found unfit");
                }
            }
            // A member that takes no writes checks its own copy itself: the
            // shared check another member runs proves only that member's
            // copy.
            Ok(ReportFate::NotHere) => self.submit_local_check(generation),
            // A check running here answers for the mark, or one lifted it.
            Ok(ReportFate::Resolved) => {}
            Err(e) => tracing::warn!(generation = generation.as_raw(), error = %e,
                "could not record an index generation found unfit"),
        }
    }

    /// Record the disagreements `found` reports against `generation` of
    /// `index` and admit a check unless one is pending. With nothing in
    /// `found`, the generation is recorded suspect on this member's mark
    /// alone. Those still disagreeing are moved to the front of `found`,
    /// where they lie; the record copies only those its evidence keeps.
    ///
    /// A reported disagreement is what a read saw earlier; one a check or a
    /// writer has resolved since no longer counts, or a check that verified
    /// the generation meanwhile would be undone by evidence it already
    /// covered. Each is looked at again as the entries and records stand.
    fn record(
        &self,
        index: IndexId,
        generation: GenerationId,
        found: &mut [IntegrityReport],
    ) -> Result<ReportFate, String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let Some(def) = store
            .load_definition(index)
            .map_err(text)?
            .filter(|d| d.generation == generation)
        else {
            return Ok(ReportFate::NotHere);
        };
        let found: &[IntegrityReport] = if found.is_empty() {
            found
        } else {
            let fields = env.fields()?;
            let field_of = |name: &str| fields.lookup(name);
            let interpretation = def.interpretation(&field_of);
            let mut live = 0;
            for at in 0..found.len() {
                if self
                    .shared
                    .still_disagrees(&def, &interpretation, &found[at].found)?
                {
                    found.swap(live, at);
                    live += 1;
                }
            }
            if live == 0 {
                return Ok(ReportFate::Resolved);
            }
            &found[..live]
        };
        for () in move_attempts() {
            let (mut record, version) = match store.load_integrity(generation).map_err(text)? {
                Some((record, version)) => (record, Some(version)),
                None => (IndexIntegrityRecord::new(index, generation), None),
            };
            // A mark is no evidence once a check has proved the copy it
            // names. That check lifts it after recording its conclusion, and
            // gives up its place here after that: looked at in this order,
            // after the record this move is conditioned on, a mark the check
            // answers for is never taken for a new finding.
            if found.is_empty()
                && (self.shared.left_to_running_check(generation)
                    || env.registry().local_revision(generation) == 0)
            {
                return Ok(ReportFate::Resolved);
            }
            // Before the reports change what the check they follow came to.
            let was_pending = record.check_pending();
            let admitted = self.pending_check(&mut record);
            let mut new = false;
            for report in found {
                new |= record.report(&report.found);
            }
            if found.is_empty() && record.integrity != Integrity::Suspect {
                // This member's mark alone: the revision moves, so a check
                // already running passes again before it verifies.
                record.integrity = Integrity::Suspect;
                record.evidence_revision += 1;
                new = true;
            }
            if !new && record.integrity == Integrity::Suspect && was_pending {
                return Ok(ReportFate::Recorded(admitted));
            }
            if !was_pending && let Some(check) = record.check.as_mut() {
                // Admitted with this evidence.
                check.started_revision = record.evidence_revision;
            }
            let committed = {
                let mut txn = begin(env);
                store
                    .put_integrity_txn(&mut txn, &record, version)
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    self.refresh_integrity()?;
                    return Ok(ReportFate::Recorded(admitted));
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) if cannot_move_here(&e) => return Ok(ReportFate::NotHere),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the integrity record of generation {} kept moving under a report",
            generation.as_raw()
        ))
    }

    /// Bring this process's registry in line with the integrity records.
    fn refresh_integrity(&self) -> Result<(), String> {
        let env = &self.shared.env;
        env.registry().load_integrity(env.engine()).map_err(text)
    }

    /// Ask for the check of every B-tree index whose generation has not been
    /// checked within the configured interval. The first sweep of a process
    /// waits one interval, so a restart does not check every index at once.
    fn sweep(&self) {
        let Some(interval) = self.shared.config.read().check_interval else {
            return;
        };
        {
            let mut last = self.shared.last_sweep.lock();
            match *last {
                Some(at) if at.elapsed() < interval => return,
                Some(_) => *last = Some(Instant::now()),
                None => {
                    *last = Some(Instant::now());
                    return;
                }
            }
        }
        let store = LocalIndexStore::new(self.shared.env.engine());
        let now = wall_clock_ms();
        let interval_ms = u64::try_from(interval.as_millis()).unwrap_or(u64::MAX);
        for def in self.shared.env.registry().all() {
            if def.index_type != IndexType::BTree || def.state != IndexState::Ready {
                continue;
            }
            let recent = match store.load_integrity(def.generation) {
                Ok(Some((record, _))) => record.check.as_ref().is_some_and(|c| {
                    !c.state.is_terminal()
                        || c.finished_at_ms
                            .is_some_and(|at| now.saturating_sub(at) < interval_ms)
                }),
                Ok(None) => false,
                Err(e) => {
                    tracing::warn!(index = %def, error = %e, "could not read an index's integrity record");
                    continue;
                }
            };
            if recent {
                continue;
            }
            match self.request_check(def.id) {
                Ok(_) => {}
                // Not this member's to check: the one that takes writes does.
                Err(CheckRequestError::NotHere) => return,
                Err(e) => {
                    tracing::warn!(index = %def, error = %e, "could not start a periodic index check")
                }
            }
        }
    }

    /// Admit a check of the generation the index `index` serves from and run
    /// it on an executor of this process; a check already admitted is run as
    /// it is. Returns the generation, which identifies the check.
    ///
    /// # Errors
    ///
    /// The index is not a ready B-tree index, this member takes no writes, or
    /// the catalog could not be read or written.
    pub fn request_check(&self, index: IndexId) -> Result<GenerationId, CheckRequestError> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let def = store
            .load_definition(index)
            .map_err(|e| CheckRequestError::Other(e.to_string()))?
            .ok_or(CheckRequestError::NoSuchIndex)?;
        if def.index_type != IndexType::BTree {
            return Err(CheckRequestError::NotChecked(def.to_string()));
        }
        if def.state != IndexState::Ready {
            return Err(CheckRequestError::NotReady(def.to_string()));
        }
        let generation = def.generation;
        for () in move_attempts() {
            let (mut record, version) = match store
                .load_integrity(generation)
                .map_err(|e| CheckRequestError::Other(e.to_string()))?
            {
                Some((record, version)) => (record, Some(version)),
                None => (IndexIntegrityRecord::new(index, generation), None),
            };
            let pending = record.check_pending();
            let admitted = self.pending_check(&mut record);
            if pending {
                self.run_admitted(generation, admitted)
                    .map_err(CheckRequestError::Other)?;
                return Ok(generation);
            }
            let committed = {
                let mut txn = begin(env);
                store
                    .put_integrity_txn(&mut txn, &record, version)
                    .map_err(|e| CheckRequestError::Other(e.to_string()))?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    self.run_admitted(generation, admitted)
                        .map_err(CheckRequestError::Other)?;
                    return Ok(generation);
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) if cannot_move_here(&e) => return Err(CheckRequestError::NotHere),
                Err(e) => return Err(CheckRequestError::Other(e.to_string())),
            }
        }
        Err(CheckRequestError::Other(format!(
            "the integrity record of generation {} kept moving under the request",
            generation.as_raw()
        )))
    }

    /// The [`IndexCheck::admission`] of the check pending in `record`,
    /// admitting one there when none is. What the check before it came to is
    /// told to its waiters at once, before the new one can be committed: once
    /// it is, nothing in the catalog tells of that any more.
    fn pending_check(&self, record: &mut IndexIntegrityRecord) -> u64 {
        if let Some(check) = &record.check {
            let Some(outcome) = check_outcome(record, check) else {
                return check.admission;
            };
            if let Some(slot) = self.shared.checks.lock().get_mut(&record.generation) {
                slot.end(check.admission, &Executed::Outcome(outcome));
                self.shared.check_done.changed();
            }
        }
        record.admit_check()
    }

    /// Have the check `admission` of `generation` run on an executor of this
    /// process. One that has the generation already runs it after the check
    /// it took, unless that is the one.
    ///
    /// # Errors
    ///
    /// The executor thread could not be started.
    fn run_admitted(&self, generation: GenerationId, admission: u64) -> Result<(), String> {
        if self
            .shared
            .stopping
            .load(core::sync::atomic::Ordering::Acquire)
        {
            return Err("the index build service is shutting down".into());
        }
        {
            let mut checks = self.shared.checks.lock();
            if !checks.entry(generation).or_default().ask(admission) {
                return Ok(());
            }
        }
        // Lookups that cannot use the generation meanwhile read the records,
        // so an operator needs to see the check run and end.
        tracing::info!(
            generation = generation.as_raw(),
            "checking an index generation"
        );
        self.shared.enqueue_check(generation)
    }

    /// Check this member's own copy of `generation` against this member's
    /// records, on an executor of this process, unless one already does: a
    /// read-only pass both ways that writes nothing shared. A copy that
    /// agrees has its local mark lifted; one that disagrees stays unfit here
    /// and answers from the records.
    pub fn submit_local_check(&self, generation: GenerationId) {
        if self
            .shared
            .stopping
            .load(core::sync::atomic::Ordering::Acquire)
            || !self.shared.local_checks.lock().insert(generation)
        {
            return;
        }
        let start = {
            let mut queue = self.shared.local_queue.lock();
            queue.pending.push(generation);
            !core::mem::replace(&mut queue.running, true)
        };
        if !start {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let spawned = std::thread::Builder::new()
            .name("index-local-check".into())
            .spawn(move || shared.local_rounds());
        match spawned {
            Ok(executor) => {
                let mut executors = self.shared.executors.lock();
                executors.retain(|e| !e.is_finished());
                executors.push(executor);
            }
            Err(e) => {
                let pending = {
                    let mut queue = self.shared.local_queue.lock();
                    queue.running = false;
                    core::mem::take(&mut queue.pending)
                };
                let mut local = self.shared.local_checks.lock();
                for generation in pending {
                    local.remove(&generation);
                    tracing::warn!(generation = generation.as_raw(), error = %e,
                        "could not start the check of this member's index copy");
                }
            }
        }
    }

    /// Whether a local check of `generation` runs on this member now.
    pub fn local_check_running(&self, generation: GenerationId) -> bool {
        self.shared.local_checks.lock().contains(&generation)
    }

    /// Fill replacements of this member's copies from `source`: a local
    /// check that finds a copy disagreeing with this member's records then
    /// replaces it, guarded before it serves and checked again before its
    /// mark is lifted. Without a source such a copy stays unfit here.
    pub fn set_copy_source(&self, source: Arc<dyn super::IndexCopySource>) {
        *self.shared.copy_source.write() = Some(source);
    }

    /// The outcome of the check of `generation`, waiting up to `timeout`
    /// (`None`: until it has one). `None` when it has none yet. Waiting
    /// cancels nothing.
    ///
    /// The check waited for is the latest one asked for here before the call:
    /// its outcome is returned whether or not another check of the generation
    /// follows it.
    ///
    /// # Errors
    ///
    /// The integrity record could not be read; a `timeout` whose end the
    /// clock cannot represent, refused before any wait.
    pub fn wait_check(
        &self,
        generation: GenerationId,
        timeout: Option<Duration>,
    ) -> Result<Option<CheckOutcome>, StoreError> {
        self.wait_check_to(generation, WaitEnd::after(timeout, None)?)
    }

    /// [`Self::wait_check`] up to `deadline` (`None`: until it has an
    /// outcome). The cancellation and the deadline of `statement` end it too,
    /// the check going on.
    ///
    /// # Errors
    ///
    /// [`StoreError::Budget`] when `statement` was stopped before the check
    /// had an outcome; the integrity record could not be read.
    pub fn wait_check_until(
        &self,
        generation: GenerationId,
        deadline: Option<Instant>,
        statement: Option<&QueryBudget>,
    ) -> Result<Option<CheckOutcome>, StoreError> {
        let end = WaitEnd {
            at: deadline,
            statement,
        };
        self.wait_check_to(generation, end)
    }

    /// The outcome of the check of `generation`, waited for up to `end`.
    fn wait_check_to(
        &self,
        generation: GenerationId,
        end: WaitEnd<'_>,
    ) -> Result<Option<CheckOutcome>, StoreError> {
        // The check waited for is chosen here, once: another one of the
        // generation, admitted later, has an outcome of its own.
        let awaited = {
            let checks = self.shared.checks.lock();
            let slot = checks.get(&generation);
            slot.and_then(|slot| slot.awaited.last().map(Arc::clone))
        };
        let mut admission = awaited.as_ref().map(|check| check.admission);
        if let Some(check) = awaited {
            let done = &self.shared.check_done;
            loop {
                // Before the check is looked at, as in `Self::wait_to`.
                let seen = done.seen();
                match check.ended.get() {
                    Some(Executed::Outcome(outcome)) => return Ok(Some(outcome.clone())),
                    Some(Executed::Replaced) => return Ok(Some(replaced_unread())),
                    Some(Executed::Lost) => break,
                    None => {}
                }
                #[cfg(any(test, feature = "test-hooks"))]
                super::on_operation_wait();
                if end.come()? {
                    return Ok(None);
                }
                end.wait(&[(done, seen)]);
            }
        }
        let store = LocalIndexStore::new(self.shared.env.engine());
        loop {
            let outcome = match store.load_integrity(generation)? {
                None => Some(CheckOutcome::Cancelled),
                Some((record, _)) => match &record.check {
                    Some(check) if *admission.get_or_insert(check.admission) != check.admission => {
                        Some(replaced_unread())
                    }
                    _ => terminal_outcome(&record),
                },
            };
            if outcome.is_some() {
                return Ok(outcome);
            }
            if end.come()? {
                return Ok(None);
            }
            end.rest();
        }
    }

    /// What a waiter for `generation` that came now holds: the outcome of the
    /// check it waits for, whenever it looks.
    #[cfg(test)]
    pub(crate) fn awaited_check(
        &self,
        generation: GenerationId,
    ) -> Option<impl Fn() -> Option<CheckOutcome> + Send + use<>> {
        let check = Arc::clone(self.shared.checks.lock().get(&generation)?.awaited.last()?);
        Some(move || match check.ended.get() {
            Some(Executed::Outcome(outcome)) => Some(outcome.clone()),
            Some(Executed::Replaced) => Some(replaced_unread()),
            Some(Executed::Lost) | None => None,
        })
    }

    /// Cancel the check of `generation`. `false` when it already had an
    /// outcome or none was admitted. An executor running it repairs nothing
    /// more once its current pass over the records ends.
    ///
    /// The check cancelled is the one admitted as the call first reads the
    /// record: once another took its place this cancels nothing, `false`.
    ///
    /// # Errors
    ///
    /// A storage failure, a commit failure other than a conflict, or moves
    /// kept winning for [`super::MOVE_PATIENCE`].
    pub fn cancel_check(&self, generation: GenerationId) -> Result<bool, String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let mut chosen = None;
        for () in move_attempts() {
            let Some((mut record, version)) = store.load_integrity(generation).map_err(text)?
            else {
                return Ok(false);
            };
            let Some(check) = record.check.as_mut() else {
                return Ok(false);
            };
            let admission = check.admission;
            if check.state.is_terminal() || *chosen.get_or_insert(admission) != admission {
                return Ok(false);
            }
            check.state = CheckState::Cancelled;
            check.finished_at_ms = Some(wall_clock_ms());
            let committed = {
                let mut txn = begin(env);
                store
                    .put_integrity_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    if let Some(slot) = self.shared.checks.lock().get_mut(&generation) {
                        slot.end(admission, &Executed::Outcome(CheckOutcome::Cancelled));
                        self.shared.check_done.changed();
                    }
                    return Ok(true);
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the check of generation {} kept moving under the cancellation",
            generation.as_raw()
        ))
    }

    /// Every integrity record, each with whether an executor of this
    /// process runs its check now.
    ///
    /// # Errors
    ///
    /// The records could not be read.
    pub fn checks(&self) -> Result<Vec<CheckStatus>, StoreError> {
        let budget = QueryBudget::new(u64::MAX);
        let mut out = Vec::new();
        self.visit_checks(&budget.empty_charge(), |status| {
            out.push(status);
            Ok::<_, StoreError>(())
        })?;
        Ok(out)
    }

    /// The checks [`Self::checks`] lists, handed to `visit` one at a time.
    /// Each is charged to the budget of `within` until `visit` returns; what
    /// a visitor keeps it pays for itself.
    ///
    /// # Errors
    ///
    /// As [`Self::checks`]; [`StoreError::Budget`] when the budget refuses;
    /// whatever `visit` refuses with.
    pub(crate) fn visit_checks<E: From<StoreError>>(
        &self,
        within: &MemoryCharge<'_>,
        mut visit: impl FnMut(CheckStatus) -> Result<(), E>,
    ) -> Result<(), E> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        store.visit_integrity(within, |record| {
            let mut shown = within.empty_like();
            visit(self.check_of(&store, record, &mut shown)?)
        })
    }

    /// The check of `generation` as [`Self::checks`] shows it, read without
    /// the others; `None` when the catalog records none.
    ///
    /// # Errors
    ///
    /// The record could not be read.
    pub fn check_status(
        &self,
        generation: GenerationId,
    ) -> Result<Option<CheckStatus>, StoreError> {
        let budget = QueryBudget::new(u64::MAX);
        self.check_status_within(generation, &mut budget.empty_charge())
    }

    /// [`Self::check_status`] charged to `held` before it is read: `held` is
    /// kept as long as the status is.
    ///
    /// # Errors
    ///
    /// As [`Self::check_status`]; [`StoreError::Budget`] when it does not
    /// fit.
    pub(crate) fn check_status_within(
        &self,
        generation: GenerationId,
        held: &mut MemoryCharge<'_>,
    ) -> Result<Option<CheckStatus>, StoreError> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        let Some(record) = store.integrity_within(generation, held)? else {
            return Ok(None);
        };
        self.check_of(&store, record, held).map(Some)
    }

    /// The check `record` keeps, as inspection shows it; the index it names
    /// is charged to `held`.
    fn check_of(
        &self,
        store: &LocalIndexStore<'_>,
        record: IndexIntegrityRecord,
        held: &mut MemoryCharge<'_>,
    ) -> Result<CheckStatus, StoreError> {
        let index = super::BuildIndex::read(store, record.index, held)?;
        let check = record.check.as_ref();
        let of_record = |awaited: &&Arc<AwaitedCheck>| {
            check.is_some_and(|check| check.admission == awaited.admission)
        };
        let (running_here, met) = {
            let checks = self.shared.checks.lock();
            let slot = checks.get(&record.generation);
            let met = slot.and_then(|slot| slot.awaited.iter().find(of_record));
            (slot.is_some_and(|slot| slot.executing), met.cloned())
        };
        let failure = match check.map(|check| &check.state) {
            Some(CheckState::Failed { reason }) => Some(reason),
            Some(CheckState::Accepted | CheckState::Running { .. }) => {
                match met.as_ref().and_then(|awaited| awaited.ended.get()) {
                    Some(Executed::Outcome(CheckOutcome::Failed(reason))) => Some(reason),
                    _ => None,
                }
            }
            Some(CheckState::Done | CheckState::Cancelled) | None => None,
        };
        if let Some(reason) = failure {
            held.grow(reason.len() as u64)?;
        }
        let failure = failure.cloned();
        Ok(CheckStatus {
            generation: record.generation,
            running_here,
            failure,
            index,
            record,
        })
    }

    /// Take up every check the catalog records without an outcome, as after
    /// a restart. Returns their generations.
    ///
    /// # Errors
    ///
    /// The records could not be read, or an executor could not start.
    pub fn resume_checks(&self) -> Result<Vec<GenerationId>, String> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        let mut resumed = Vec::new();
        for record in store.list_integrity().map_err(text)? {
            if let Some(check) = record.check.filter(|check| !check.state.is_terminal()) {
                self.run_admitted(record.generation, check.admission)?;
                resumed.push(record.generation);
            }
        }
        self.refresh_integrity()?;
        // Marks read back at open name generations no report will.
        self.admit_unfit_here();
        Ok(resumed)
    }

    /// Rebuild the B-tree index `def` from the records into a fresh
    /// generation of the same index, on an executor of this process: the
    /// definition is published building in the new generation, with the
    /// entries of the generation it served from removed and the build
    /// admitted, in one catalog commit conditioned on the definition as
    /// read. Writers maintain the new generation from then on, and unique
    /// values are proved free from the records until it is built. A build the
    /// records refuse keeps the index, marked failed, so its constraint
    /// still holds for new writes while lookups stop using it. Returns the
    /// definition as published.
    ///
    /// Another commit writing the same records, such as the publication of
    /// the index's own first build, is waited out. One that changed the
    /// definition is built on, while the index still serves from the
    /// generation of `def`: the rebuild is made again on what it wrote.
    ///
    /// # Errors
    ///
    /// The index no longer serves from the generation of `def`; the catalog
    /// could not be read or written, or kept changing for
    /// [`MOVE_PATIENCE`](super::MOVE_PATIENCE); the executor could not start.
    pub fn rebuild(&self, def: IndexDefinition) -> Result<IndexDefinition, String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let retired = def.generation;
        let mut attempts = move_attempts();
        while attempts.next().is_some() {
            // The definition as it stands, with its version: a rebuild
            // replaces only the generation it was asked to.
            let Some((mut next, replaced)) = store
                .definition_versioned(def.id)
                .map_err(text)?
                .filter(|(stored, _)| stored.generation == retired)
            else {
                return Err(format!(
                    "index '{def}' no longer serves from generation {}",
                    retired.as_raw()
                ));
            };
            let committed = {
                let mut txn = begin_catalog_move(env);
                match stage_rebuild(&store, &mut txn, &mut next, replaced) {
                    Err(e) if is_being_applied(&e) => continue,
                    staged => staged.map_err(text)?,
                }
                // Refused only for what a commit it waited for wrote.
                txn.wait_in_turn_for_overlapping_commits(attempts.left());
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    env.registry()
                        .register_published(env.engine(), next.id)
                        .map_err(|e| e.to_string())?;
                    self.submit(next.generation)?;
                    return Ok(next);
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "index '{def}' kept changing while its rebuild was being admitted"
        ))
    }
}

/// Stage in `txn` the move of `def`, stored at `version`, into a fresh
/// generation being built: the entries of the one it serves from cleared and
/// the build admitted with it.
fn stage_rebuild(
    store: &LocalIndexStore<'_>,
    txn: &mut Transaction<'_>,
    def: &mut IndexDefinition,
    version: u64,
) -> Result<(), StoreError> {
    store.expect_definition_txn(txn, def.id, Some(version))?;
    let retired = def.generation;
    def.layout = coordinode_modality::ENTRY_LAYOUT;
    def.state = IndexState::Building {
        written: 0,
        estimated_total: 0,
    };
    def.generation = store.allocate_generation_txn(txn)?;
    store.clear_txn(txn, retired)?;
    store.put_definition_txn(txn, def)?;
    store.put_build_txn(
        txn,
        &IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Keep),
        None,
    )
}

/// Why a check could not be admitted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CheckRequestError {
    /// No index has that identity.
    #[error("no such index")]
    NoSuchIndex,
    /// The index is of a kind a check does not cover.
    #[error("index '{0}' is not a B-tree index; only B-tree indexes are checked")]
    NotChecked(String),
    /// The index is still being built or its build failed.
    #[error("index '{0}' is not ready; it is checked once it is built")]
    NotReady(String),
    /// This member takes no writes; the member that does runs checks.
    #[error("this member takes no writes; the leader runs index checks")]
    NotHere,
    /// Any other failure.
    #[error("{0}")]
    Other(String),
}

/// The waiter's view of a record's latest check, `None` while it runs.
fn terminal_outcome(record: &IndexIntegrityRecord) -> Option<CheckOutcome> {
    check_outcome(record, record.check.as_ref()?)
}

/// The waiter's view of `check` on `record`, `None` while it runs.
fn check_outcome(record: &IndexIntegrityRecord, check: &IndexCheck) -> Option<CheckOutcome> {
    match &check.state {
        CheckState::Accepted | CheckState::Running { .. } => None,
        CheckState::Cancelled => Some(CheckOutcome::Cancelled),
        CheckState::Failed { reason } => Some(CheckOutcome::Failed(reason.clone())),
        CheckState::Done => Some(match (check.rebuilt_into, record.integrity) {
            (Some(generation), _) => CheckOutcome::Rebuilding { generation },
            (None, Integrity::Verified) => CheckOutcome::Verified {
                checked: check.checked,
                repaired: check.repaired,
            },
            (None, _) => CheckOutcome::SourceConflicts {
                conflicts: record
                    .evidence
                    .iter()
                    .filter(|m| matches!(m, Mismatch::SourceDuplicate { .. }))
                    .cloned()
                    .collect(),
            },
        }),
    }
}

/// Milliseconds since the epoch by the wall clock; 0 when the clock reads
/// before it.
fn wall_clock_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Whether `record`, a stored state of node `node` (or one version of it),
/// gives `def` an entry under `tuple`, by the index's own interpretation.
/// The record's tuples are charged to `budget` while they are compared.
fn record_holds(
    def: &IndexDefinition,
    interpretation: &IndexInterpretation,
    record: &NodeRecord,
    tuple: &[u8],
    (catalog, budget): (&mut CatalogMembership<'_>, &QueryBudget),
) -> Result<bool, StoreError> {
    if !catalog.carries_named(record, &def.label)? {
        return Ok(false);
    }
    let Some(held) = interpretation.record_membership(record) else {
        return Ok(false);
    };
    let mut compared = budget.empty_charge();
    Ok(
        coordinode_modality::index::charged_tuples(&held, &mut compared)?
            .iter()
            .any(|t| t.as_slice() == tuple),
    )
}

/// [`record_holds`] for a record that may be absent: an absent one holds
/// nothing.
fn maybe_holds(
    def: &IndexDefinition,
    interpretation: &IndexInterpretation,
    record: Option<&NodeRecord>,
    tuple: &[u8],
    reading: (&mut CatalogMembership<'_>, &QueryBudget),
) -> Result<bool, StoreError> {
    match record {
        Some(record) => record_holds(def, interpretation, record, tuple, reading),
        None => Ok(false),
    }
}

/// Whether node `node` holds `tuple` in `def`, as `txn` sees it: its own
/// record, or any version of a temporal node.
fn node_holds(
    txn: &Transaction<'_>,
    shard_id: u16,
    def: &IndexDefinition,
    interpretation: &IndexInterpretation,
    node: NodeId,
    tuple: &[u8],
    (catalog, budget): (&mut CatalogMembership<'_>, &QueryBudget),
) -> Result<bool, StoreError> {
    let own = LocalNodeStore.get(txn, shard_id, node)?;
    if maybe_holds(def, interpretation, own.as_ref(), tuple, (catalog, budget))? {
        return Ok(true);
    }
    for (_, record) in LocalNodeStore.versions(txn, shard_id, node)? {
        if record_holds(def, interpretation, &record, tuple, (catalog, budget))? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A node other than `node` with an entry holding `tuple` in the unique
/// `def` whose own record holds it too, as `txn` sees them: a pair of
/// records breaking the constraint. An owner whose entry is stale is passed
/// over.
fn other_holder(
    store: &LocalIndexStore<'_>,
    txn: &Transaction<'_>,
    def: &IndexDefinition,
    interpretation: &IndexInterpretation,
    (node, tuple): (u64, &[u8]),
    (shard_id, catalog, budget): (u16, &mut CatalogMembership<'_>, &QueryBudget),
) -> Result<Option<u64>, StoreError> {
    // The holders are charged while they are looked at.
    let mut found = budget.empty_charge();
    for holder in store.holders(txn, def, tuple, &mut found)? {
        if holder.as_raw() != node
            && node_holds(
                txn,
                shard_id,
                def,
                interpretation,
                holder,
                tuple,
                (catalog, budget),
            )?
        {
            return Ok(Some(holder.as_raw()));
        }
    }
    Ok(None)
}

/// The owner a mismatch names.
fn owner_of(node: u64, valid_from: Option<i64>) -> EntryOwner {
    EntryOwner {
        node_id: node,
        valid_from,
    }
}

impl Shared {
    /// Whether `mismatch` still holds between `def`'s entries and the
    /// records as they stand now. Records that hold one unique value twice
    /// stay a disagreement: no entry resolves them.
    fn still_disagrees(
        &self,
        def: &IndexDefinition,
        interpretation: &IndexInterpretation,
        mismatch: &Mismatch,
    ) -> Result<bool, String> {
        let engine = self.env.engine();
        let shard_id = self.env.shard_id();
        let store = LocalIndexStore::new(engine);
        let mut catalog = CatalogMembership::current(engine);
        let budget = self.maintenance_budget();
        Ok(match mismatch {
            Mismatch::Missing {
                node,
                valid_from,
                tuple,
            } => {
                let owner = owner_of(*node, *valid_from);
                let row = LocalNodeStore
                    .latest_row(engine, shard_id, owner)
                    .map_err(text)?;
                let holds = maybe_holds(
                    def,
                    interpretation,
                    row.as_ref().map(|(r, _)| r),
                    tuple,
                    (&mut catalog, &budget),
                )
                .map_err(text)?;
                holds
                    && store
                        .latest_entry(def, tuple, owner)
                        .map_err(text)?
                        .is_none()
            }
            Mismatch::Extra {
                node,
                valid_from,
                tuple,
            } => {
                let owner = owner_of(*node, *valid_from);
                match store.latest_entry(def, tuple, owner).map_err(text)? {
                    None => false,
                    Some(_) => {
                        let row = LocalNodeStore
                            .latest_row(engine, shard_id, owner)
                            .map_err(text)?;
                        !maybe_holds(
                            def,
                            interpretation,
                            row.as_ref().map(|(r, _)| r),
                            tuple,
                            (&mut catalog, &budget),
                        )
                        .map_err(text)?
                    }
                }
            }
            Mismatch::SourceDuplicate { .. } => true,
        })
    }

    /// Run local checks until none waits: each round reads this member's
    /// records once for every copy waiting, then concludes each.
    fn local_rounds(&self) {
        loop {
            let pending = {
                let mut queue = self.local_queue.lock();
                if queue.pending.is_empty() {
                    queue.running = false;
                    return;
                }
                core::mem::take(&mut queue.pending)
            };
            let ended = {
                let _seat = self.quiet_seat();
                guarded(|| Ok(self.local_round(&pending)))
            };
            let ended = ended.unwrap_or_else(|e| {
                pending
                    .iter()
                    .map(|&generation| (generation, Err(e.clone())))
                    .collect()
            });
            let mut local = self.local_checks.lock();
            for (generation, outcome) in ended {
                local.remove(&generation);
                log_local_end(generation, &outcome);
            }
        }
    }

    /// Read this member's copies of `pending` both ways against this
    /// member's records in one pass, writing nothing shared, and lift the
    /// local mark of each that agrees. Records breaking a unique constraint
    /// are the records' disagreement, not the copy's: the catalog keeps such
    /// a generation suspect on every member.
    fn local_round(
        &self,
        pending: &[GenerationId],
    ) -> Vec<(GenerationId, Result<LocalOutcome, String>)> {
        let env = self.env.as_ref();
        let registry = env.registry();
        let mut ended = Vec::with_capacity(pending.len());
        let mut defs = Vec::with_capacity(pending.len());
        for &generation in pending {
            match registry
                .index_of_generation(generation)
                .and_then(|id| registry.get_by_id(id))
                .filter(|d| {
                    d.generation == generation
                        && d.index_type == IndexType::BTree
                        && d.state == IndexState::Ready
                }) {
                Some(def) => defs.push(def),
                None => ended.push((generation, Ok(LocalOutcome::Stopped))),
            }
        }
        if defs.is_empty() {
            return ended;
        }
        let fields = match env.fields() {
            Ok(fields) => fields,
            Err(e) => {
                ended.extend(defs.iter().map(|d| (d.generation, Err(e.clone()))));
                return ended;
            }
        };
        let field_of = |name: &str| fields.lookup(name);
        let interpretations: Vec<IndexInterpretation> =
            defs.iter().map(|d| d.interpretation(&field_of)).collect();
        // Taken before anything is read: a finding after it keeps the copy
        // unfit whatever the pass concludes.
        let revisions: Vec<u64> = defs
            .iter()
            .map(|d| registry.local_revision(d.generation))
            .collect();
        let found = match self.local_pass(&defs, &interpretations) {
            Ok(Some(found)) => found,
            Ok(None) => {
                ended.extend(
                    defs.iter()
                        .map(|d| (d.generation, Ok(LocalOutcome::Stopped))),
                );
                return ended;
            }
            Err(e) => {
                ended.extend(defs.iter().map(|d| (d.generation, Err(e.clone()))));
                return ended;
            }
        };
        for (((def, interpretation), revision), found) in
            defs.iter().zip(&interpretations).zip(revisions).zip(found)
        {
            let outcome = guarded(|| self.local_conclude(def, interpretation, revision, found));
            ended.push((def.generation, outcome));
        }
        ended
    }

    /// Conclude the local check of `def`'s copy, which a pass taken at
    /// `revision` found `found` entries of missing or wrong: lift the mark,
    /// or replace the copy from a peer and lift it once the replacement is
    /// proved.
    fn local_conclude(
        &self,
        def: &IndexDefinition,
        interpretation: &IndexInterpretation,
        revision: u64,
        found: u64,
    ) -> Result<LocalOutcome, String> {
        let env = self.env.as_ref();
        let registry = env.registry();
        let generation = def.generation;
        if found == 0 {
            let lifted = registry
                .verified_here(env.engine(), def, revision, self.read_time())
                .map_err(|e| e.to_string())?;
            return Ok(if lifted {
                LocalOutcome::Verified
            } else {
                LocalOutcome::Stopped
            });
        }
        let source = self.copy_source.read().clone();
        let Some(source) = source else {
            return Ok(LocalOutcome::Disagrees { found });
        };
        let proof = self.replace_copy(generation, source.as_ref())?;
        // The replacement serves once proved: by the peer's proof of the copy
        // its history came from, under this generation's interpretation, or
        // else by a pass reading it agreeing. A finding after this revision,
        // or a disagreement in the pass, keeps the mark.
        let revision = registry.local_revision(generation);
        let proved_by_peer = proof
            .as_deref()
            .is_some_and(|proof| crate::index::transfer::import_proves(proof, def));
        if !proved_by_peer {
            let Some(found) = self.local_pass(
                core::slice::from_ref(def),
                core::slice::from_ref(interpretation),
            )?
            else {
                return Ok(LocalOutcome::Stopped);
            };
            let found = found.first().copied().unwrap_or(0);
            if found > 0 {
                return Ok(LocalOutcome::Disagrees { found });
            }
        }
        let lifted = registry
            .verified_here(env.engine(), def, revision, self.read_time())
            .map_err(|e| e.to_string())?;
        Ok(if lifted {
            LocalOutcome::Replaced
        } else {
            LocalOutcome::Stopped
        })
    }

    /// What a check's follow-up reads and repairs may hold in memory at once:
    /// the pass's own memory, charged before each allocation.
    fn maintenance_budget(&self) -> Arc<QueryBudget> {
        Arc::new(QueryBudget::new(self.config.read().check_memory as u64))
    }

    /// What a check pass may hold in memory, and where it spills the rest:
    /// a directory under the data directory, so scratch files never outgrow
    /// the volume the store already lives on.
    fn check_budget(&self) -> verify::Budget {
        verify::Budget {
            memory_bytes: self.config.read().check_memory,
            scratch: Some(self.env.engine().data_dir().join(CHECK_SCRATCH_DIR)),
        }
    }

    /// The snapshot a pass ending now has read up to: the oracle's time, or
    /// 0 on an engine without one.
    pub(super) fn read_time(&self) -> u64 {
        self.env
            .oracle()
            .map_or(0, |oracle| oracle.current().as_raw())
    }

    /// Replace this member's copy of `generation` with one `source` fills
    /// from a peer: guarded before it is published, so it never serves
    /// unguarded. The generation stays unfit here until its copy is proved.
    /// Returns the peer's proof of its copy, when its history carried one.
    fn replace_copy(
        &self,
        generation: GenerationId,
        source: &dyn super::IndexCopySource,
    ) -> Result<Option<Vec<u8>>, String> {
        let env = self.env.as_ref();
        let engine = env.engine();
        let proof = source.prepare(generation)?;
        let copy = match env.registry().arm_replacement(engine, generation) {
            Ok(copy) => copy,
            Err(e) => {
                if let Err(dropped) = engine.abandon_generation(generation) {
                    tracing::warn!(generation = generation.as_raw(), error = %dropped,
                        "an unguarded replacement was not dropped; the next open drops it");
                }
                return Err(format!("guard the replacement: {e}"));
            }
        };
        engine
            .publish_generation(generation)
            .map_err(|e| format!("publish the replacement: {e}"))?;
        env.registry().replacement_published(copy);
        Ok(proof)
    }

    /// One pass both ways over this member's copies of `defs` and this
    /// member's records, writing nothing: per generation, the entries
    /// missing or wrong. Records breaking a unique constraint are not
    /// counted. `None` when the process is stopping.
    fn local_pass(
        &self,
        defs: &[IndexDefinition],
        interpretations: &[IndexInterpretation],
    ) -> Result<Option<Vec<u64>>, String> {
        let targets: Vec<verify::Target<'_>> = defs
            .iter()
            .zip(interpretations)
            .map(|(def, interpretation)| verify::Target {
                def,
                interpretation,
            })
            .collect();
        let Some((findings, stats)) = self.read_pass(&targets)? else {
            return Ok(None);
        };
        log_pass(&targets, &stats);
        Ok(Some(
            findings
                .iter()
                .map(|found| {
                    // Disagreements of one pass, far below the type's range.
                    found
                        .mismatches
                        .iter()
                        .filter(|m| !matches!(m, Mismatch::SourceDuplicate { .. }))
                        .count() as u64
                })
                .collect(),
        ))
    }

    /// Read `targets` against this member's records in one pass at one
    /// snapshot. `None` when the process is stopping.
    fn read_pass(
        &self,
        targets: &[verify::Target<'_>],
    ) -> Result<Option<(Vec<verify::Findings>, verify::VerifyStats)>, String> {
        verify::verify(
            self.env.engine(),
            self.env.shard_id(),
            targets,
            &self.check_budget(),
            &self.stopping,
        )
        .map_err(|e| e.to_string())
    }

    /// Run checks until none waits or is held: each round reads the records
    /// once for every check this executor holds, then repairs and concludes
    /// each by what that pass found. One seat for the whole round: the
    /// checks share it as they share the read.
    fn check_rounds(self: &Arc<Self>) {
        let mut active: Vec<Active> = Vec::new();
        loop {
            let pending = {
                let mut queue = self.check_queue.lock();
                if queue.pending.is_empty() && active.is_empty() {
                    queue.running = false;
                    return;
                }
                core::mem::take(&mut queue.pending)
            };
            let _seat = self.quiet_seat();
            if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
                let started = Instant::now();
                for generation in pending {
                    let left = Ended {
                        admission: None,
                        asked: self.latest_asked(generation),
                        executed: Executed::Lost,
                    };
                    self.finish_check(generation, left, started, 0);
                }
                for held in active.drain(..) {
                    let executed = self
                        .lost_check(held.generation, &held.taken)
                        .unwrap_or_else(|e| Executed::Outcome(CheckOutcome::Failed(e)));
                    self.finish_active(&held, executed);
                }
                continue;
            }
            for generation in pending {
                let started = Instant::now();
                let asked = self.latest_asked(generation);
                match guarded(|| self.take_check(generation, asked)) {
                    Ok(Ok(taken)) => {
                        self.checks
                            .lock()
                            .entry(generation)
                            .or_default()
                            .end_before(taken.admission);
                        self.check_done.changed();
                        active.push(Active {
                            generation,
                            taken,
                            repaired: 0,
                            started,
                            local_revision: 0,
                        });
                    }
                    Ok(Err(ended)) => self.finish_check(generation, ended, started, 0),
                    Err(e) => {
                        let failed = Ended {
                            admission: None,
                            asked,
                            executed: Executed::Outcome(CheckOutcome::Failed(e)),
                        };
                        self.finish_check(generation, failed, started, 0);
                    }
                }
            }
            if !active.is_empty() {
                active = self.shared_pass(active);
            }
        }
    }

    /// One pass over the records for every check in `active`, then each
    /// repaired and concluded by what it found. Returns the checks that need
    /// another pass.
    fn shared_pass(self: &Arc<Self>, active: Vec<Active>) -> Vec<Active> {
        let env = self.env.as_ref();
        let mut held = Vec::with_capacity(active.len());
        for mut check in active {
            // Only checks still this executor's, of generations the index
            // still serves from, are read: repairs to a generation the index
            // left are refused at commit and would count as damage.
            let ready = guarded(|| {
                if self.held_record(check.generation, &check.taken)?.is_none() {
                    return self.lost_check(check.generation, &check.taken).map(Some);
                }
                if !self.still_serves(check.generation, &check.taken)? {
                    return self
                        .conclude_retired(check.generation, &check.taken)
                        .map(Some);
                }
                Ok(None)
            });
            match ready {
                Ok(None) => {
                    // Taken before the pass reads anything: a report after it
                    // keeps this member's copy unfit whatever the pass finds.
                    check.local_revision = env.registry().local_revision(check.generation);
                    held.push(check);
                }
                Ok(Some(executed)) => self.finish_active(&check, executed),
                Err(e) => self.fail_check(&check, &e),
            }
        }
        if held.is_empty() {
            return held;
        }
        let fields = match env.fields() {
            Ok(fields) => fields,
            Err(e) => {
                for check in &held {
                    self.fail_check(check, &e);
                }
                return Vec::new();
            }
        };
        let field_of = |name: &str| fields.lookup(name);
        let interpretations: Vec<IndexInterpretation> = held
            .iter()
            .map(|check| check.taken.def.interpretation(&field_of))
            .collect();
        let read = {
            let targets: Vec<verify::Target<'_>> = held
                .iter()
                .zip(&interpretations)
                .map(|(check, interpretation)| verify::Target {
                    def: &check.taken.def,
                    interpretation,
                })
                .collect();
            let read = guarded(|| self.read_pass(&targets));
            if let Ok(Some((_, stats))) = &read {
                log_pass(&targets, stats);
            }
            read
        };
        let findings = match read {
            Ok(Some((findings, _))) => findings,
            Ok(None) => {
                for check in &held {
                    let executed = self
                        .lost_check(check.generation, &check.taken)
                        .unwrap_or_else(|e| Executed::Outcome(CheckOutcome::Failed(e)));
                    self.finish_active(check, executed);
                }
                return Vec::new();
            }
            Err(e) => {
                for check in &held {
                    self.fail_check(check, &e);
                }
                return Vec::new();
            }
        };
        let generations = held.len();
        let recording = Instant::now();
        let syncs_before = env.engine().journal_syncs();
        let mut again = Vec::with_capacity(held.len());
        for ((mut check, interpretation), found) in
            held.into_iter().zip(&interpretations).zip(findings)
        {
            match guarded(|| self.after_pass(&mut check, interpretation, found)) {
                Ok(None) => again.push(check),
                Ok(Some(executed)) => self.finish_active(&check, executed),
                Err(e) => self.fail_check(&check, &e),
            }
        }
        // The counter only grows, so the later reading is never below the
        // earlier one.
        let journal_syncs = env
            .engine()
            .journal_syncs()
            .zip(syncs_before)
            .map(|(after, before)| after - before);
        let recorded = recording.elapsed();
        // Syncs of the whole member while the pass recorded: a concurrent
        // writer's count with them, so they bound the pass's own from above.
        tracing::info!(
            generations,
            record_ms = recorded.as_millis(),
            journal_syncs_meanwhile = journal_syncs,
            "index check pass recorded its repairs and outcomes"
        );
        metrics::histogram!("coordinode_index_check_phase_seconds", "phase" => "record")
            .record(recorded.as_secs_f64());
        again
    }

    /// Record that the check `check` holds failed with `reason`, and end it.
    fn fail_check(self: &Arc<Self>, check: &Active, reason: &str) {
        let executed = self
            .conclude_failed(check.generation, &check.taken, reason)
            .unwrap_or_else(|e| Executed::Outcome(CheckOutcome::Failed(e)));
        self.finish_active(check, executed);
    }

    /// [`Self::finish_check`] for a check this executor took.
    fn finish_active(self: &Arc<Self>, check: &Active, executed: Executed) {
        let ended = Ended {
            admission: Some(check.taken.admission),
            asked: 0,
            executed,
        };
        self.finish_check(check.generation, ended, check.started, check.local_revision);
    }

    /// Hand what a check of `generation` came to to its waiters, and take up
    /// what was asked for the generation meanwhile: a check admitted since, or
    /// one for a finding made on this member after its evidence revision
    /// `read_at`, which the ended check did not read (0 when none read
    /// anything).
    fn finish_check(
        self: &Arc<Self>,
        generation: GenerationId,
        ended: Ended,
        started: Instant,
        read_at: u64,
    ) {
        log_check_end(generation, &ended.executed, started.elapsed());
        let stopping = self.stopping.load(core::sync::atomic::Ordering::Acquire);
        let (followed, marked) = {
            let mut checks = self.checks.lock();
            let slot = checks.entry(generation).or_default();
            slot.close(ended);
            if stopping {
                // The next open takes up what the catalog holds.
                slot.end_each(&Executed::Lost, |_| true);
            }
            self.check_done.changed();
            let followed = slot.awaited.last().is_some_and(|check| !check.has_ended());
            slot.executing = followed;
            (followed, !followed && core::mem::take(&mut slot.marked))
        };
        if followed {
            if let Err(e) = self.enqueue_check(generation) {
                tracing::warn!(generation = generation.as_raw(), error = %e,
                    "could not run the check admitted while another one ran");
            }
        } else if marked && !stopping && self.env.registry().local_revision(generation) > read_at {
            let service = IndexBuildService {
                shared: Arc::clone(self),
            };
            service.admit_marked(generation);
        }
    }

    /// The latest check of `generation` asked for here, 0 when none was.
    fn latest_asked(&self, generation: GenerationId) -> u64 {
        let checks = self.checks.lock();
        let latest = checks.get(&generation).and_then(|slot| slot.awaited.last());
        latest.map_or(0, |check| check.admission)
    }

    /// Leave `generation` to the check of it that runs here, when one does:
    /// its executor looks at this member's mark once more when it ends.
    fn left_to_running_check(&self, generation: GenerationId) -> bool {
        match self.checks.lock().get_mut(&generation) {
            Some(slot) if slot.executing => {
                slot.marked = true;
                true
            }
            _ => false,
        }
    }

    /// Queue `generation`, whose slot says it is executing, with an executor
    /// to take its check.
    ///
    /// # Errors
    ///
    /// The executor thread could not be started: nothing queued is executing
    /// any more, and the record alone tells of the checks asked for.
    fn enqueue_check(self: &Arc<Self>, generation: GenerationId) -> Result<(), String> {
        let start = {
            let mut queue = self.check_queue.lock();
            queue.pending.push(generation);
            !core::mem::replace(&mut queue.running, true)
        };
        if !start {
            return Ok(());
        }
        let shared = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("index-check".into())
            .spawn(move || shared.check_rounds());
        match spawned {
            Ok(executor) => {
                let mut executors = self.executors.lock();
                executors.retain(|e| !e.is_finished());
                executors.push(executor);
                Ok(())
            }
            Err(e) => {
                let pending = {
                    let mut queue = self.check_queue.lock();
                    queue.running = false;
                    core::mem::take(&mut queue.pending)
                };
                let mut checks = self.checks.lock();
                for generation in pending {
                    if let Some(slot) = checks.get_mut(&generation) {
                        slot.end_each(&Executed::Lost, |_| true);
                        slot.executing = false;
                    }
                }
                drop(checks);
                self.check_done.changed();
                Err(format!("start the check executor: {e}"))
            }
        }
    }

    /// Take the check of `generation`: its state moves to running under a
    /// fresh token, conditioned on the record as read. A check whose index
    /// no longer serves from the generation is cancelled instead. `asked` is
    /// the latest one asked for here.
    fn take_check(
        &self,
        generation: GenerationId,
        asked: u64,
    ) -> Result<Result<Taken, Ended>, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let ended = |admission, executed| {
            Ok(Err(Ended {
                admission,
                asked,
                executed,
            }))
        };
        let cancelled = || Executed::Outcome(CheckOutcome::Cancelled);
        for () in move_attempts() {
            let Some((mut record, version)) = store.load_integrity(generation).map_err(text)?
            else {
                return ended(None, cancelled());
            };
            let admission = record.check.as_ref().map(|check| check.admission);
            if let Some(outcome) = terminal_outcome(&record) {
                return ended(admission, Executed::Outcome(outcome));
            }
            let def = store
                .load_definition(record.index)
                .map_err(text)?
                .filter(|d| {
                    d.generation == generation
                        && d.index_type == IndexType::BTree
                        && d.state == IndexState::Ready
                });
            let token = next_token();
            let Some(check) = record.check.as_mut() else {
                return ended(None, cancelled());
            };
            let taken = check.admission;
            if check.state == CheckState::Accepted {
                check.started_revision = record.evidence_revision;
            }
            check.state = match &def {
                Some(_) => CheckState::Running { executor: token },
                None => CheckState::Cancelled,
            };
            let committed = {
                let mut txn = begin(env);
                store
                    .put_integrity_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match (committed, def) {
                (Ok(()), Some(def)) => {
                    return Ok(Ok(Taken {
                        def,
                        token,
                        admission: taken,
                    }));
                }
                (Ok(()), None) => return ended(admission, cancelled()),
                (Err(e), _) if is_contention(&e) => continue,
                (Err(e), _) if cannot_move_here(&e) => return ended(admission, Executed::Lost),
                (Err(e), _) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the check of generation {} kept moving while it was being taken",
            generation.as_raw()
        ))
    }

    /// Repair and record what one pass found for the check `check` holds,
    /// and conclude it when the pass settles it. `None` when it needs
    /// another pass.
    fn after_pass(
        self: &Arc<Self>,
        check: &mut Active,
        interpretation: &IndexInterpretation,
        found: verify::Findings,
    ) -> Result<Option<Executed>, String> {
        let config = *self.config.read();
        let generation = check.generation;
        let taken = &check.taken;
        let Some((_, held_version)) = self.held_record(generation, taken)? else {
            return self.lost_check(generation, taken).map(Some);
        };
        let mut conflicts = Vec::new();
        let mut missing = Vec::new();
        let mut extra = Vec::new();
        for mismatch in found.mismatches {
            match mismatch {
                Mismatch::SourceDuplicate { .. } => conflicts.push(mismatch),
                Mismatch::Missing { .. } => missing.push(mismatch),
                Mismatch::Extra { .. } => extra.push(mismatch),
            }
        }
        // Disagreements one pass finds, far below the type's range.
        let found_count = (conflicts.len() + missing.len() + extra.len()) as u64;
        let mut repaired = 0u64;
        // Missing entries first and extra ones after, never in one commit: a
        // unique value whose entry names the wrong holder is both, and the
        // removal must not meet the replacement in the same write.
        for batch in missing
            .chunks(config.check_repair_batch)
            .chain(extra.chunks(config.check_repair_batch))
        {
            if check.repaired + repaired > config.check_max_repairs {
                break;
            }
            repaired += self.repair(taken, held_version, interpretation, batch, &mut conflicts)?;
        }
        check.repaired += repaired;
        let conflict_count = conflicts.len() as u64;
        // A generation found damaged, or repaired by this check, is proved
        // from the conclusion on; an older snapshot still reads the entries
        // as they were then. A direct-mode engine keeps no older snapshots to
        // protect.
        let now = self.env.oracle().map(|oracle| oracle.current().as_raw());
        // This member's mark the pass read the copy under: a finding the
        // record may hold no evidence of, as it was left to this check.
        let marked = check.local_revision > 0;
        let finished_at = wall_clock_ms();
        let mut passes = 0;
        let mut recorded = None;
        // The pass's progress and, when it settles the check, its conclusion
        // in one commit: a clean check costs the journal one write, not one
        // for its progress and another for its outcome.
        let moved = self.checkpoint(generation, taken, |rec, held| {
            held.checked += found.checked;
            held.mismatches += found_count;
            held.repaired += repaired;
            for conflict in &conflicts {
                rec.report(conflict);
            }
            held.passes += 1;
            passes = held.passes;
            recorded = None;
            if found_count == 0 {
                // Every disagreement repaired, none left: the generation
                // agrees with its records, unless a report arrived since the
                // pass began, which the next pass looks for.
                if rec.evidence_revision != held.started_revision {
                    held.started_revision = rec.evidence_revision;
                    return;
                }
                if rec.evidence_revision > 0 || held.repaired > 0 || marked {
                    rec.trusted_from = now.or(rec.trusted_from);
                }
                rec.integrity = Integrity::Verified;
                rec.evidence.clear();
            } else if found_count == conflict_count {
                // Only records breaking the constraint remain: no entry can
                // fix them.
                rec.integrity = Integrity::Suspect;
            } else {
                return;
            }
            held.state = CheckState::Done;
            held.finished_at_ms = Some(finished_at);
            recorded = check_outcome(rec, held);
        })?;
        if !moved {
            return self.lost_check(generation, taken).map(Some);
        }
        if let Some(outcome) = recorded {
            let env = self.env.as_ref();
            env.registry().load_integrity(env.engine()).map_err(text)?;
            // The pass read this member's copy whole, after the revision it
            // took: that copy is proved, unless a report found it disagreeing
            // since.
            if let CheckOutcome::Verified { .. } = &outcome {
                env.registry()
                    .verified_here(
                        env.engine(),
                        &taken.def,
                        check.local_revision,
                        now.unwrap_or(0),
                    )
                    .map_err(|e| e.to_string())?;
            }
            return Ok(Some(Executed::Outcome(outcome)));
        }
        if check.repaired > config.check_max_repairs || passes >= MAX_PASSES {
            // A check of a generation the index left must not rebuild the
            // index it now serves from.
            if !self.still_serves(generation, taken)? {
                return self.conclude_retired(generation, taken).map(Some);
            }
            return self.escalate(generation, taken).map(Some);
        }
        Ok(None)
    }

    /// Repair `mismatches` in one commit, each only while its record and its
    /// entry are still as found, the index still serves from the checked
    /// generation and the check is still this executor's (its record at
    /// `held_version`, as the page read it). A missing unique entry whose
    /// value another record holds is a conflict, appended to `conflicts`.
    /// Returns how many were repaired; a repair that met a concurrent change
    /// is left for the next pass, and one whose check another executor took
    /// over or a cancellation ended commits nothing.
    fn repair(
        &self,
        taken: &Taken,
        held_version: u64,
        interpretation: &IndexInterpretation,
        mismatches: &[Mismatch],
        conflicts: &mut Vec<Mismatch>,
    ) -> Result<u64, String> {
        let env = self.env.as_ref();
        let engine = env.engine();
        let shard_id = env.shard_id();
        let def = &taken.def;
        let store = LocalIndexStore::new(engine);
        // The reads and the repair's writes are charged to one budget.
        let budget = self.maintenance_budget();
        let mut latest = Transaction::new(
            engine,
            None,
            coordinode_core::txn::timestamp::Timestamp::ZERO,
            None,
        );
        latest.charge_writes_to(Some(std::sync::Arc::clone(&budget)));
        // The definition as it stands, still the one checked: an index
        // rebuilt, dropped or changed meanwhile takes no repair.
        let Some(def_version) = store.definition_version_as(def).map_err(text)? else {
            return Ok(0);
        };
        let mut txn = begin(env);
        txn.charge_writes_to(Some(std::sync::Arc::clone(&budget)));
        // Conditions before the writes they guard: a direct-mode engine
        // decides a condition when it is stated.
        store
            .expect_definition_txn(&mut txn, def.id, Some(def_version))
            .map_err(text)?;
        store
            .expect_integrity_txn(&mut txn, def.generation, held_version)
            .map_err(text)?;
        let mut repaired = 0u64;
        let mut catalog = CatalogMembership::current(engine);
        for mismatch in mismatches {
            match mismatch {
                Mismatch::Missing {
                    node,
                    valid_from,
                    tuple,
                } => {
                    let owner = owner_of(*node, *valid_from);
                    // The record as it stands now, not as the page read it:
                    // a record that moved off the value needs no entry.
                    let Some((record, row_version)) = LocalNodeStore
                        .latest_row(engine, shard_id, owner)
                        .map_err(text)?
                    else {
                        continue;
                    };
                    if !record_holds(def, interpretation, &record, tuple, (&mut catalog, &budget))
                        .map_err(text)?
                    {
                        continue;
                    }
                    let current = store.latest_entry(def, tuple, owner).map_err(text)?;
                    // The entry is there by now: nothing to repair.
                    if current.is_some() {
                        continue;
                    }
                    // A unique value another record holds is the records'
                    // conflict, which no entry resolves.
                    if def.unique
                        && let Some(h) = other_holder(
                            &store,
                            &latest,
                            def,
                            interpretation,
                            (*node, tuple),
                            (shard_id, &mut catalog, &budget),
                        )
                        .map_err(text)?
                    {
                        conflicts.push(Mismatch::SourceDuplicate {
                            nodes: [h.min(*node), h.max(*node)],
                            tuple: tuple.clone(),
                        });
                        continue;
                    }
                    LocalNodeStore
                        .expect_row_condition_txn(&mut txn, shard_id, owner, Some(row_version))
                        .map_err(text)?;
                    store
                        .repair_entry_txn(
                            &mut txn,
                            def,
                            tuple,
                            owner,
                            true,
                            current.map(|e| e.version),
                        )
                        .map_err(text)?;
                    repaired += 1;
                }
                Mismatch::Extra {
                    node,
                    valid_from,
                    tuple,
                } => {
                    let owner = owner_of(*node, *valid_from);
                    let Some(current) = store.latest_entry(def, tuple, owner).map_err(text)? else {
                        continue;
                    };
                    let row = LocalNodeStore
                        .latest_row(engine, shard_id, owner)
                        .map_err(text)?;
                    let holds = maybe_holds(
                        def,
                        interpretation,
                        row.as_ref().map(|(r, _)| r),
                        tuple,
                        (&mut catalog, &budget),
                    )
                    .map_err(text)?;
                    if holds {
                        continue;
                    }
                    // A writer giving the node the value back writes this
                    // same entry, which moves its version and refuses the
                    // removal.
                    store
                        .repair_entry_txn(&mut txn, def, tuple, owner, false, Some(current.version))
                        .map_err(text)?;
                    repaired += 1;
                }
                Mismatch::SourceDuplicate { .. } => {}
            }
        }
        if repaired == 0 {
            return Ok(0);
        }
        match env.commit_page(&mut txn) {
            Ok(()) => Ok(repaired),
            Err(e) if is_contention(&e) => Ok(0),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Whether the index `taken` checks still serves from `generation`, built.
    fn still_serves(&self, generation: GenerationId, taken: &Taken) -> Result<bool, String> {
        Ok(LocalIndexStore::new(self.env.engine())
            .load_definition(taken.def.id)
            .map_err(text)?
            .is_some_and(|d| d.generation == generation && d.state == IndexState::Ready))
    }

    /// Record that the held check ended because its index stopped serving
    /// from the checked generation: dropped, rebuilt or replaced.
    fn conclude_retired(
        &self,
        generation: GenerationId,
        taken: &Taken,
    ) -> Result<Executed, String> {
        self.conclude_check(generation, taken, |_, check| {
            check.state = CheckState::Cancelled;
        })
    }

    /// The integrity record of `generation` while its check is still the
    /// one `taken` holds.
    fn held_record(
        &self,
        generation: GenerationId,
        taken: &Taken,
    ) -> Result<Option<(IndexIntegrityRecord, u64)>, String> {
        let store = LocalIndexStore::new(self.env.engine());
        Ok(store
            .load_integrity(generation)
            .map_err(text)?
            .filter(|(record, _)| {
                record.check.as_ref().is_some_and(|c| {
                    c.state
                        == CheckState::Running {
                            executor: taken.token,
                        }
                })
            }))
    }

    /// Move the held check's record as `update` says, conditioned on the
    /// record as read and retried while the check is still this
    /// executor's. `false` when it no longer is.
    fn checkpoint(
        &self,
        generation: GenerationId,
        taken: &Taken,
        mut update: impl FnMut(&mut IndexIntegrityRecord, &mut IndexCheck),
    ) -> Result<bool, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        for () in move_attempts() {
            let Some((mut record, version)) = self.held_record(generation, taken)? else {
                return Ok(false);
            };
            let Some(mut check) = record.check.take() else {
                return Ok(false);
            };
            update(&mut record, &mut check);
            record.check = Some(check);
            let committed = {
                let mut txn = begin(env);
                store
                    .put_integrity_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => return Ok(true),
                Err(e) if is_contention(&e) => continue,
                Err(e) if cannot_move_here(&e) => return Ok(false),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the check of generation {} kept moving under its executor",
            generation.as_raw()
        ))
    }

    /// Record the held check's outcome as `update` sets it.
    fn conclude_check(
        &self,
        generation: GenerationId,
        taken: &Taken,
        mut update: impl FnMut(&mut IndexIntegrityRecord, &mut IndexCheck),
    ) -> Result<Executed, String> {
        let now = wall_clock_ms();
        // The outcome as this commit records it. Read back afterwards, the
        // record may already carry the next check, admitted by a report that
        // arrived meanwhile, and say nothing of this one.
        let mut recorded = None;
        let landed = self.checkpoint(generation, taken, |record, check| {
            update(record, check);
            check.finished_at_ms = Some(now);
            recorded = check_outcome(record, check);
        })?;
        let env = self.env.as_ref();
        env.registry().load_integrity(env.engine()).map_err(text)?;
        if !landed {
            return self.lost_check(generation, taken);
        }
        recorded.map(Executed::Outcome).ok_or_else(|| {
            format!(
                "the check of generation {} concluded without an outcome",
                generation.as_raw()
            )
        })
    }

    /// Record that the held check failed with `reason`.
    fn conclude_failed(
        &self,
        generation: GenerationId,
        taken: &Taken,
        reason: &str,
    ) -> Result<Executed, String> {
        self.conclude_check(generation, taken, |_, check| {
            check.state = CheckState::Failed {
                reason: reason.to_string(),
            };
        })
    }

    /// Rebuild the checked index into a fresh generation and record that as
    /// the check's outcome.
    fn escalate(
        self: &Arc<Self>,
        generation: GenerationId,
        taken: &Taken,
    ) -> Result<Executed, String> {
        let service = IndexBuildService {
            shared: Arc::clone(self),
        };
        let rebuilt = service.rebuild(taken.def.clone())?;
        tracing::warn!(
            index = %taken.def,
            from = generation.as_raw(),
            into = rebuilt.generation.as_raw(),
            "an index disagreed with its records too widely to repair entry by entry; \
             rebuilding it"
        );
        self.conclude_check(generation, taken, |rec, check| {
            rec.integrity = Integrity::Suspect;
            check.rebuilt_into = Some(rebuilt.generation);
            check.state = CheckState::Done;
        })
    }

    /// The outcome after the executor holding `taken` found its check moved:
    /// the outcome the record carries, or [`Executed::Lost`] while another
    /// executor runs it.
    fn lost_check(&self, generation: GenerationId, taken: &Taken) -> Result<Executed, String> {
        let store = LocalIndexStore::new(self.env.engine());
        let Some((record, _)) = store.load_integrity(generation).map_err(text)? else {
            return Ok(Executed::Outcome(CheckOutcome::Cancelled));
        };
        if record.check.as_ref().map(|check| check.admission) != Some(taken.admission) {
            return Ok(Executed::Replaced);
        }
        Ok(terminal_outcome(&record).map_or(Executed::Lost, Executed::Outcome))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

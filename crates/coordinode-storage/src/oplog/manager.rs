//! [`OplogManager`]: lifecycle management for oplog segment files.
//!
//! Responsibilities:
//! - Append entries to the active segment
//! - Auto-rotate when size/count limits are reached
//! - Scan entries across segments for a given index range
//! - Purge segments whose HLC timestamps fall outside the retention window
//! - Verify checksums of all sealed segments

use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::engine::config::SyncMethod;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, ShardId};
use crate::oplog::planned_read::{Part, PlannedRead};
use crate::oplog::segment::{
    SegmentFooter, SegmentReader, SegmentWriter, TailState, sealed_footer,
};

// ── Filename helpers ──────────────────────────────────────────────────────────

/// Segment filename: `oplog-{first_index:020}.bin`
///
/// Zero-padded so lexicographic order = index order.
fn segment_path(dir: &Path, first_index: u64) -> PathBuf {
    dir.join(format!("oplog-{first_index:020}.bin"))
}

/// Parse the `first_index` embedded in a segment filename.
fn parse_first_index(path: &Path) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    let idx_str = stem.strip_prefix("oplog-")?;
    idx_str.parse().ok()
}

// ── Recovery on open ──────────────────────────────────────────────────────────

/// A change recovery makes to one segment file.
enum Repair {
    /// Cut off what follows the complete entries and write their footer.
    Seal {
        path: PathBuf,
        end: u64,
        footer: SegmentFooter,
        discarded_bytes: u64,
    },
    /// No complete entry: the file goes.
    Remove(PathBuf),
    /// Complete entries past the end of the log: renamed out of the log.
    SetAside(PathBuf),
}

/// The segments `paths` (sorted by first index) once what a crash or a disk's
/// lost writes left of them is recovered.
///
/// Rotation seals every segment but the newest, so normally only the newest
/// can lack a footer. A failed `fsync` breaks that: the page cache can keep
/// writes the disk never got, a restart on the same kernel reads them back,
/// seals the segment and writes on, and once the cache is evicted the disk
/// shows zeros in a segment that is no longer the newest. So every segment
/// without a valid footer keeps its complete entries, and the log ends at the
/// first index it no longer holds: a later segment would continue it past
/// entries it lacks, which no reader may apply, so it is set aside under
/// another name rather than read or deleted.
///
/// Everything is decided before any file changes, so a refusal leaves the
/// segments as they were.
struct RecoveryPlan {
    /// The segments the log keeps, sorted by first index.
    kept: Vec<(u64, PathBuf, KeptAs)>,
    /// The changes to make.
    repairs: Vec<Repair>,
    /// What the log no longer holds, once a segment skips it: from the first
    /// index lost to the end of the segments past it, which are set aside.
    /// Every entry below one of those was in a segment synced whole before
    /// the later one was begun.
    lost: Option<Range<u64>>,
}

/// How a segment the log keeps after recovery holds its entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeptAs {
    /// Sealed: every entry its footer counts.
    Sealed,
    /// Its complete entries, which end at `end`; recovery seals it there.
    Unsealed { end: u64 },
}

/// The [`RecoveryPlan`] of the segments `paths`, made without changing a file.
///
/// # Errors
///
/// I/O failures, a segment header of another format or shard, and a log that
/// would end at or below `must_hold`.
fn plan_recovery(
    paths: Vec<(u64, PathBuf)>,
    shard_id: ShardId,
    must_hold: Option<u64>,
) -> StorageResult<RecoveryPlan> {
    let mut kept = Vec::with_capacity(paths.len());
    let mut repairs = Vec::new();
    // Where the next segment must start, known after a recovered one.
    let mut next: Option<u64> = None;
    let mut lost: Option<Range<u64>> = None;
    for (first, path) in paths {
        if lost.is_none()
            && let Some(next) = next
            && next != first
        {
            lost = Some(next..next);
        }
        if let Some(lost) = &mut lost {
            // Named after its first entry, so one without entries still shows
            // that the log had got that far.
            let (repair, end) = match sealed_footer(&path)? {
                Some(footer) => (
                    Repair::SetAside(path),
                    first + u64::from(footer.entry_count),
                ),
                None => match SegmentWriter::inspect_tail(&path, shard_id)? {
                    TailState::Unsealed { last_index, .. } => {
                        (Repair::SetAside(path), last_index + 1)
                    }
                    TailState::Sealed | TailState::Empty => (Repair::Remove(path), first),
                },
            };
            lost.end = lost.end.max(end);
            repairs.push(repair);
            continue;
        }
        let tail = match sealed_footer(&path)? {
            // A sealed segment is read whole only where it can hold entries
            // above what must be kept: below, a loss could not be cut, and
            // the reader refuses it as it refuses any damage. Its last index
            // is `first + count - 1`; log indexes stay far below `u64::MAX`.
            Some(footer)
                if must_hold.is_none_or(|must_hold| {
                    first + u64::from(footer.entry_count) > must_hold + 1
                }) =>
            {
                match SegmentWriter::inspect_lost_writes(&path, shard_id)? {
                    Some(lost) => lost,
                    None => TailState::Sealed,
                }
            }
            Some(_) => TailState::Sealed,
            None => SegmentWriter::inspect_tail(&path, shard_id)?,
        };
        match tail {
            TailState::Sealed => {
                next = None;
                kept.push((first, path, KeptAs::Sealed));
            }
            TailState::Unsealed {
                footer,
                end,
                discarded_bytes,
                last_index,
            } => {
                // A log index is a Raft index; it never reaches u64::MAX.
                next = Some(last_index + 1);
                repairs.push(Repair::Seal {
                    path: path.clone(),
                    end,
                    footer,
                    discarded_bytes,
                });
                kept.push((first, path, KeptAs::Unsealed { end }));
            }
            TailState::Empty => {
                // Named after the first index it was to hold.
                next = Some(next.unwrap_or(first));
                repairs.push(Repair::Remove(path));
            }
        }
    }

    // The log now ends below `next` when its last segment was recovered, and
    // below `lost` when a segment past the end was set aside.
    let ends_before = lost.as_ref().map(|lost| lost.start).or(next);
    if let (Some(ends_before), Some(must_hold)) = (ends_before, must_hold)
        && ends_before <= must_hold
    {
        return Err(StorageError::Io(format!(
            "the oplog no longer holds entries from index {ends_before}, but entries \
             through index {must_hold} were acknowledged"
        )));
    }
    Ok(RecoveryPlan {
        kept,
        repairs,
        lost,
    })
}

/// A shard's log as its files hold it, read and not repaired: what an open
/// decides on before it changes any of them.
pub(crate) struct FoundLog {
    dir: PathBuf,
    shard_id: ShardId,
    plan: RecoveryPlan,
    entries: Vec<OplogEntry>,
}

impl FoundLog {
    /// Read the log of shard `shard_id` in `dir`, which need not exist: the
    /// entries an open recovers, each file read as it is.
    ///
    /// # Errors
    ///
    /// The directory or a segment cannot be read, or two segments share a
    /// first index.
    pub(crate) fn read(dir: &Path, shard_id: ShardId) -> StorageResult<Self> {
        let paths = list_shard_segments(&[dir.to_path_buf()])?;
        let plan = plan_recovery(paths, shard_id, None)?;
        let mut entries = Vec::new();
        for (_, path, kept) in &plan.kept {
            entries.extend(kept_entries(path, *kept)?);
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            shard_id,
            plan,
            entries,
        })
    }

    /// The directory read.
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// The shard whose log it is.
    pub(crate) fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    /// The entries the log keeps, ascending by index.
    pub(crate) fn entries(&self) -> &[OplogEntry] {
        &self.entries
    }

    /// One past the last entry the files show the log to have held: the last
    /// one kept, or the end of the segments past a loss.
    pub(crate) fn end(&self) -> u64 {
        // Indices are far below u64::MAX: one per commit.
        let kept = self.entries.last().map_or(0, |entry| entry.index + 1);
        self.plan
            .lost
            .as_ref()
            .map_or(kept, |lost| kept.max(lost.end))
    }
}

/// The entries of the segment at `path`, which a plan keeps as `kept`.
fn kept_entries(path: &Path, kept: KeptAs) -> StorageResult<Vec<OplogEntry>> {
    match kept {
        KeptAs::Sealed => Ok(SegmentReader::open(path)?.into_entries()),
        KeptAs::Unsealed { end } => SegmentReader::complete_prefix(path, end),
    }
}

/// Make the changes [`plan_recovery`] decided.
fn apply_repairs(repairs: Vec<Repair>, lost: Option<Range<u64>>) -> StorageResult<()> {
    for repair in repairs {
        match repair {
            Repair::Seal {
                path,
                end,
                footer,
                discarded_bytes,
            } => {
                SegmentWriter::seal_at(&path, end, &footer)?;
                tracing::warn!(
                    segment = %path.display(),
                    entries = footer.entry_count,
                    discarded_bytes,
                    "oplog: sealed a segment an unclean shutdown or lost writes left incomplete"
                );
            }
            Repair::Remove(path) => {
                std::fs::remove_file(&path).map_err(|e| {
                    StorageError::Io(format!("remove empty segment {:?}: {e}", path))
                })?;
                tracing::warn!(
                    segment = %path.display(),
                    "oplog: removed a segment left without entries"
                );
            }
            Repair::SetAside(path) => {
                let mut name = path.file_name().unwrap_or_default().to_os_string();
                name.push(".beyond-gap");
                let aside = path.with_file_name(name);
                std::fs::rename(&path, &aside)
                    .map_err(|e| StorageError::Io(format!("set aside segment {:?}: {e}", path)))?;
                tracing::error!(
                    segment = %aside.display(),
                    log_ends_before = lost.as_ref().map(|lost| lost.start),
                    "oplog: a segment continues the log past entries the disk lost; \
                     it is set aside and not applied"
                );
            }
        }
    }
    Ok(())
}

/// Every segment of shard `shard_id` under `dirs`, as `(first index, path)`
/// ascending, the way an open of the log lists them: a directory that does
/// not exist holds none, two segments of one first index are refused.
///
/// # Errors
///
/// A directory or one of its entries cannot be read, or two segments share
/// a first index.
fn list_shard_segments(dirs: &[PathBuf]) -> StorageResult<Vec<(u64, PathBuf)>> {
    let mut paths: Vec<(u64, PathBuf)> = Vec::new();
    for dir in dirs {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(StorageError::Io(format!("read oplog dir {dir:?}: {e}"))),
        };
        for entry in entries {
            let entry =
                entry.map_err(|e| StorageError::Io(format!("read oplog dir {dir:?}: {e}")))?;
            let p = entry.path();
            if let Some(idx) = parse_first_index(&p) {
                paths.push((idx, p));
            }
        }
    }
    paths.sort_by_key(|&(idx, _)| idx);
    if let Some(window) = paths.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(StorageError::Io(format!(
            "duplicate oplog segment first_index={} across endpoints: {:?} and {:?}",
            window[0].0, window[0].1, window[1].1,
        )));
    }
    Ok(paths)
}

/// Hand `visit` every entry the log of shard `shard_id` under `dirs` keeps
/// once an open recovers it, in index order, changing no file: what recovery
/// would cut off, remove or set aside is not read, a sealed segment is read
/// with every checksum checked, and an unsealed one up to the end of its
/// complete entries. `visit` returns `false` to stop.
///
/// # Errors
///
/// A segment cannot be listed or read, or a kept entry fails its checksum
/// or does not decode; `visit`'s error.
pub(crate) fn visit_retained_entries(
    dirs: &[PathBuf],
    shard_id: ShardId,
    mut visit: impl FnMut(&OplogEntry) -> StorageResult<bool>,
) -> StorageResult<()> {
    let plan = plan_recovery(list_shard_segments(dirs)?, shard_id, None)?;
    for (_, path, kept) in plan.kept {
        for entry in &kept_entries(&path, kept)? {
            if !visit(entry)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

// ── RetainedFloor ─────────────────────────────────────────────────────────────

/// Stored when no segment exists; no log index takes this value.
const NO_SEGMENT: u64 = u64::MAX;

/// The first log index the segments of an [`OplogManager`] hold, published by
/// the manager on every change to them, so a reader learns where the log
/// starts without listing its directories.
///
/// A segment is published once its file exists and unpublished once it is
/// removed, so between the two a reader can see a floor lower than the disk
/// holds, never a higher one.
///
/// It also publishes how many times the log was cut back: a cut removes
/// entries whose indices, and the very segment names that held them, a later
/// append takes again with other contents, so what a reader learned of a
/// segment before a cut does not describe the one under that name after it.
#[derive(Clone, Debug)]
pub struct RetainedFloor(Arc<FloorState>);

#[derive(Debug)]
struct FloorState {
    first: AtomicU64,
    cuts: AtomicU64,
    purges: AtomicU64,
}

impl RetainedFloor {
    fn new(first: Option<u64>) -> Self {
        Self(Arc::new(FloorState {
            first: AtomicU64::new(first.unwrap_or(NO_SEGMENT)),
            cuts: AtomicU64::new(0),
            purges: AtomicU64::new(0),
        }))
    }

    /// How many purges began so far. A reader that finds a segment gone
    /// and this moved since it named the segment lost it to a purge.
    pub(crate) fn purges(&self) -> u64 {
        self.0.purges.load(Ordering::Acquire)
    }

    /// Record a purge, before it removes any segment.
    fn purging(&self) {
        self.0.purges.fetch_add(1, Ordering::AcqRel);
    }

    /// The first index the log holds; `None` when it holds no segment.
    pub fn get(&self) -> Option<u64> {
        match self.0.first.load(Ordering::Acquire) {
            NO_SEGMENT => None,
            first => Some(first),
        }
    }

    fn set(&self, first: Option<u64>) {
        self.0
            .first
            .store(first.unwrap_or(NO_SEGMENT), Ordering::Release);
    }

    /// How many times the log was cut back so far. A reader that took this
    /// before reading a segment and finds it unchanged after read the
    /// segment as no cut has rewritten it.
    pub fn cuts(&self) -> u64 {
        self.0.cuts.load(Ordering::Acquire)
    }

    /// Record a cut, before its first change to the segments: a reader whose
    /// read overlaps it sees the count move.
    fn cut(&self) {
        self.0.cuts.fetch_add(1, Ordering::AcqRel);
    }
}

// ── OplogManager ──────────────────────────────────────────────────────────────

/// Where a log ends at a moment ([`OplogManager::end_to_os`]): the files a
/// copy of it takes, and how much of each.
#[derive(Debug)]
pub struct LogEnd {
    /// The sealed segments, each whole.
    pub sealed: Vec<PathBuf>,
    /// The active segment and the length its last whole entry ends at.
    pub active: Option<(PathBuf, u64)>,
}

/// Manages the oplog segment lifecycle for one shard.
pub struct OplogManager {
    dir: PathBuf,
    shard_id: ShardId,
    /// Maximum entry bytes per segment before forced rotation.
    max_bytes: u64,
    /// Maximum entries per segment before forced rotation.
    max_entries: u32,
    /// Retention window in seconds. Segments with `last_ts` older than
    /// `now - retention_secs` are eligible for purge.
    retention_secs: u64,
    /// Currently-open writer. `None` between rotations.
    current: Option<SegmentWriter>,
    /// The first index of `current`'s segment, named after it.
    current_first: Option<u64>,
    /// `(first_index, path)` of sealed segments, sorted by first_index.
    pub(crate) sealed: Vec<(u64, PathBuf)>,
    /// How appends to new segments are made durable.
    sync: SyncMethod,
    /// Where the segments start, for readers outside the manager.
    floor: RetainedFloor,
    /// The owned footprints the segments are charged to.
    footprints: crate::engine::footprint::Footprints,
    /// The account of the writes coming to this log, once its owner asked
    /// for one ([`Self::account_coming_writes`]).
    room: Option<std::sync::Arc<super::LogRoom>>,
    /// The failure the log stopped at: after a write, flush, seal or sync
    /// fails, every later append, flush and rotation is refused, so nothing
    /// is written or acknowledged past an entry that may be lost. Cleared
    /// only by reopening, whose recovery cuts the log to what is durable.
    stopped: Option<String>,
    /// Whether the log's owner, on a clean close, syncs every entry handed to
    /// it before letting go of the log and stops it on a failed sync:
    /// closing such a log needs no sync of its own. Off unless the owner
    /// says so ([`Self::synced_by_owner_before_close`]).
    synced_by_owner: bool,
    /// Directory syncs made for created segments, for the tests that check
    /// a new segment's name is durable before its entries are.
    #[cfg(test)]
    dir_syncs: u64,
}

impl OplogManager {
    /// Open (or create) the oplog directory for `shard_id`.
    ///
    /// Scans existing `oplog-*.bin` files in `dir` and registers them as
    /// sealed segments. The active writer starts as `None`; it is created
    /// lazily on first [`append`](Self::append).
    ///
    /// New segments are written to `dir` only. For multi-endpoint setups
    /// where sealed segments may exist on additional endpoints (left over
    /// from a previous config-driven routing), use [`Self::open_multi`].
    pub fn open(
        dir: &Path,
        shard_id: ShardId,
        max_bytes: u64,
        max_entries: u32,
        retention_secs: u64,
    ) -> StorageResult<Self> {
        Self::open_multi(
            dir,
            &[],
            shard_id,
            max_bytes,
            max_entries,
            retention_secs,
            None,
        )
    }

    /// Open the oplog manager with an active write directory plus extra
    /// directories scanned for sealed segments at startup (segments written
    /// under an earlier endpoint routing).
    ///
    /// Segments a crash or a disk's lost writes left incomplete are recovered
    /// on open: the log keeps every complete entry and ends at the first index
    /// it no longer holds. `must_hold` is the last index known to have been
    /// acknowledged; a recovery that would end the log at or below it is
    /// refused before any file changes.
    ///
    /// `active_dir` receives all new segments. `recovery_dirs` are
    /// scanned at startup for `oplog-*.bin` files and merged into the
    /// `sealed` list in chronological order by `first_index`. The active
    /// dir is automatically included in the recovery scan — callers do
    /// NOT need to pass it twice.
    ///
    /// Use case: a config change re-routed the active oplog endpoint;
    /// sealed segments from the previous endpoint remain queryable
    /// through this scan-on-open without manual migration.
    pub fn open_multi(
        active_dir: &Path,
        recovery_dirs: &[PathBuf],
        shard_id: ShardId,
        max_bytes: u64,
        max_entries: u32,
        retention_secs: u64,
        must_hold: Option<u64>,
    ) -> StorageResult<Self> {
        std::fs::create_dir_all(active_dir)
            .map_err(|e| StorageError::Io(format!("create oplog dir {:?}: {e}", active_dir)))?;

        // Build the scan set: active_dir + recovery_dirs, deduplicated
        // by canonical path so callers can pass the active dir in the
        // recovery list without double-counting.
        let mut scan_dirs: Vec<PathBuf> = Vec::with_capacity(1 + recovery_dirs.len());
        scan_dirs.push(active_dir.to_path_buf());
        for d in recovery_dirs {
            if d != active_dir && !scan_dirs.contains(d) {
                scan_dirs.push(d.clone());
            }
        }

        let mut paths: Vec<(u64, PathBuf)> = Vec::new();
        for dir in &scan_dirs {
            // recovery dirs may not exist (operator pruned them) — skip
            // missing without error.
            if !dir.exists() {
                continue;
            }
            let entries = std::fs::read_dir(dir)
                .map_err(|e| StorageError::Io(format!("read oplog dir {:?}: {e}", dir)))?;
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(idx) = parse_first_index(&p) {
                    paths.push((idx, p));
                }
            }
        }

        paths.sort_by_key(|&(idx, _)| idx);

        // Reject duplicate first_index across endpoints — the operator
        // must clean up before the engine boots, since two segments at
        // the same first_index represent ambiguous fork history.
        if let Some(window) = paths.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(StorageError::Io(format!(
                "duplicate oplog segment first_index={} across endpoints: {:?} and {:?} \
                 — operator must reconcile (likely leftover from a previous \
                 config-driven oplog endpoint re-route)",
                window[0].0, window[0].1, window[1].1,
            )));
        }

        let plan = plan_recovery(paths, shard_id, must_hold)?;
        Self::recovered(
            active_dir,
            shard_id,
            max_bytes,
            max_entries,
            retention_secs,
            plan,
        )
    }

    /// Open the log `found` was read from, repairing what its reading decided
    /// to, and hand back the entries read. The caller holds the directory
    /// against every other writer since the reading.
    ///
    /// # Errors
    ///
    /// The directory cannot be created or a segment cannot be repaired.
    pub(crate) fn open_found(
        found: FoundLog,
        max_bytes: u64,
        max_entries: u32,
        retention_secs: u64,
    ) -> StorageResult<(Self, Vec<OplogEntry>)> {
        let FoundLog {
            dir,
            shard_id,
            plan,
            entries,
        } = found;
        std::fs::create_dir_all(&dir)
            .map_err(|e| StorageError::Io(format!("create oplog dir {dir:?}: {e}")))?;
        let manager =
            Self::recovered(&dir, shard_id, max_bytes, max_entries, retention_secs, plan)?;
        Ok((manager, entries))
    }

    /// Carry out `plan` and open the log it leaves.
    fn recovered(
        active_dir: &Path,
        shard_id: ShardId,
        max_bytes: u64,
        max_entries: u32,
        retention_secs: u64,
        plan: RecoveryPlan,
    ) -> StorageResult<Self> {
        apply_repairs(plan.repairs, plan.lost)?;
        let paths: Vec<(u64, PathBuf)> = plan
            .kept
            .into_iter()
            .map(|(first, path, _)| (first, path))
            .collect();
        Ok(Self {
            dir: active_dir.to_path_buf(),
            shard_id,
            max_bytes,
            max_entries,
            retention_secs,
            current: None,
            current_first: None,
            floor: RetainedFloor::new(paths.first().map(|&(first, _)| first)),
            sealed: paths,
            sync: SyncMethod::default(),
            footprints: crate::engine::footprint::Footprints::default(),
            room: None,
            stopped: None,
            synced_by_owner: false,
            #[cfg(test)]
            dir_syncs: 0,
        })
    }

    /// Mark this log's owner as one that, on a clean close, writes and syncs
    /// every entry handed to it before it lets go of the log, and stops the
    /// log ([`Self::stop_after_failed_sync`]) when a sync fails: the log then
    /// closes without a sync of its own. Its acknowledgements are unchanged:
    /// an entry may be answered once written, its sync still owed.
    #[must_use]
    pub fn synced_by_owner_before_close(mut self) -> Self {
        self.synced_by_owner = true;
        self
    }

    /// Stop the log after a sync its owner ran outside it failed: what of
    /// the segment reached the medium is unknown, so nothing more is written
    /// to it, and closing leaves it for the open to recover rather than seal.
    pub fn stop_after_failed_sync(&mut self, cause: &str) {
        self.stopped
            .get_or_insert_with(|| format!("a sync of the log failed: {cause}"));
    }

    /// Refused once the log stopped.
    fn check_running(&self) -> StorageResult<()> {
        match &self.stopped {
            Some(cause) => Err(StorageError::LogStopped {
                cause: cause.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Stop the log at `result`'s failure when `stops` says it left the
    /// log's state unknown; pass `result` on either way.
    fn stop_on<T>(&mut self, result: StorageResult<T>, stops: bool) -> StorageResult<T> {
        if let Err(e) = &result
            && stops
        {
            tracing::error!(
                error = %e,
                dir = %self.dir.display(),
                "oplog: a write failed; the log stops here and appends nothing more until reopened"
            );
            self.stopped = Some(e.to_string());
        }
        result
    }

    /// Whether the log stopped at a failed write.
    pub fn is_stopped(&self) -> bool {
        self.stopped.is_some()
    }

    /// Make every later write of the active segment fail, as a full disk
    /// does.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn fail_writes(&mut self) {
        if let Some(writer) = &mut self.current {
            writer.fail_writes();
        }
    }

    /// Charge the segments to `footprints` from here on. The segments open
    /// found are charged as the file system holds them after its recovery,
    /// which may have cut some short.
    ///
    /// # Errors
    ///
    /// A segment cannot be measured.
    pub fn with_footprints(
        mut self,
        footprints: crate::engine::footprint::Footprints,
    ) -> StorageResult<Self> {
        for (_, path) in &self.sealed {
            if let Some(charge) = footprints.file(path) {
                let meta = std::fs::metadata(path)
                    .map_err(|e| StorageError::Io(format!("measure segment {path:?}: {e}")))?;
                charge.settle(crate::engine::footprint::allocated_bytes(&meta));
            }
        }
        self.footprints = footprints;
        Ok(self)
    }

    /// Account from here on for the room of the writes coming to this log,
    /// so they are admitted by what its segments grow by
    /// ([`super::room`]). Asked for after [`Self::with_footprints`]; `None`
    /// on an endpoint without a hard limit.
    pub fn account_coming_writes(&mut self) -> Option<std::sync::Arc<super::LogRoom>> {
        let footprint = self.footprints.for_path(&self.dir)?;
        let room = super::LogRoom::new(
            std::sync::Arc::clone(footprint),
            self.max_bytes,
            self.max_entries,
        );
        self.room = Some(std::sync::Arc::clone(&room));
        Some(room)
    }

    /// Remove the segment file at `path` and give back what it was charged.
    fn remove_segment(&self, path: &Path) -> std::io::Result<()> {
        let removed = std::fs::remove_file(path);
        if removed.is_ok() {
            self.footprints.removed(path);
        }
        removed
    }

    /// Where this manager's segments start, kept current as they change.
    pub fn retained_floor(&self) -> RetainedFloor {
        self.floor.clone()
    }

    /// The directory this manager keeps its segments in.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Publish where the segments start now. Sealed segments all lie below
    /// the active one, which `append` enforces.
    fn publish_floor(&self) {
        self.floor.set(
            self.sealed
                .first()
                .map(|&(first, _)| first)
                .or(self.current_first),
        );
    }

    /// Make appends durable under `sync` from the next segment on; the
    /// default is [`SyncMethod::Full`]. Set it right after opening.
    #[must_use]
    pub fn with_sync_method(mut self, sync: SyncMethod) -> Self {
        self.sync = sync;
        self
    }

    /// Append an entry to the active segment.
    ///
    /// Rotates to a new segment automatically when either `max_bytes` or
    /// `max_entries` is reached, and when the endpoint's limit has no room
    /// left to append to a segment this large: a file is charged ahead by as
    /// much as it holds, a new one by the least.
    pub fn append(&mut self, entry: &OplogEntry) -> StorageResult<()> {
        let _room = crate::engine::footprint::TakingConsensusRoom::enter();
        let appended = self.append_to_active(entry);
        let large = self
            .current
            .as_ref()
            .is_some_and(|w| w.total_bytes() > crate::engine::footprint::MIN_AHEAD);
        if large && matches!(appended, Err(StorageError::CapacityExhausted { .. })) {
            // Sealing takes no room: the footer was charged with the entries.
            self.rotate()?;
            return self.append_to_active(entry);
        }
        appended
    }

    /// [`Self::append`] to the active segment, or to a new one when none is
    /// active or the active one is at its limit.
    fn append_to_active(&mut self, entry: &OplogEntry) -> StorageResult<()> {
        self.check_running()?;
        // Auto-rotate if the current segment is over limit
        if let Some(ref w) = self.current
            && (w.total_bytes() >= self.max_bytes || w.entry_count() >= self.max_entries)
        {
            self.rotate()?;
        }

        // Open a new segment on the entry's index
        if self.current.is_none() {
            let path = segment_path(&self.dir, entry.index);
            // Reads locate a segment by its first index, so a new segment
            // must start above every earlier one. A header-only leftover at
            // this very index is replaced below and does not count.
            if let Some((first, earlier)) = self.sealed.last()
                && entry.index <= *first
                && *earlier != path
            {
                return Err(StorageError::Io(format!(
                    "oplog entry {} appended below segment {:?}",
                    entry.index, earlier
                )));
            }
            // The header is charged before the file is made.
            let charge = self.footprints.file(&path);
            if let Some(charge) = &charge {
                charge.charge_to(crate::oplog::segment::HEADER_SIZE)?;
            }
            let created = SegmentWriter::create_or_replace_empty(
                &path,
                self.shard_id,
                entry.index,
                self.sync,
            );
            let writer = match (created, charge) {
                (Ok(writer), Some(charge)) => writer.with_charge(charge),
                (Ok(writer), None) => writer,
                (Err(e), _) => {
                    if !path.exists() {
                        self.footprints.removed(&path);
                    }
                    return Err(e);
                }
            };
            // Syncing a new file does not make its name durable (POSIX
            // fsync(2)): without its directory synced, a power cut could
            // take the segment and every entry already acknowledged from
            // it. Once per segment, before any of its entries is synced.
            let synced = sync_dir(&self.dir);
            self.stop_on(synced, true)?;
            #[cfg(test)]
            {
                self.dir_syncs += 1;
            }
            // `open` registers every file it finds as sealed, including a
            // header-only leftover from a crash. That file has just been
            // replaced by the active writer, so drop the stale registration or
            // reads would visit the same path twice and return each entry
            // twice.
            self.sealed.retain(|(_, sealed_path)| sealed_path != &path);
            self.current = Some(writer);
            self.current_first = Some(entry.index);
            self.publish_floor();
        }

        let writer = self
            .current
            .as_mut()
            .ok_or_else(|| StorageError::Io("no active segment writer after create".to_string()))?;
        let appended = writer.append(entry);
        // A refusal that wrote nothing leaves the log running; a write that
        // failed part way stops it.
        let broken = writer.is_broken();
        if let Some(room) = &self.room
            && appended.is_ok()
            && let Some(charge) = writer.charge()
        {
            room.written(
                entry.index,
                writer.total_bytes(),
                writer.entry_count(),
                charge,
            );
        }
        self.stop_on(appended, broken)
    }

    /// Flush user-space buffer and fsync the active segment to storage.
    ///
    /// Must be called after each batch of appends to ensure entries are
    /// durable before `io_completed` is sent to the caller.
    ///
    /// If there is no active segment (nothing appended yet), this is a no-op.
    pub fn flush(&mut self) -> StorageResult<()> {
        self.check_running()?;
        let flushed = match self.current.as_mut() {
            Some(writer) => writer.flush_and_sync(),
            None => Ok(()),
        };
        self.stop_on(flushed, true)
    }

    /// [`flush`](Self::flush) split in two: hand the active segment's
    /// appends to the kernel now and return what makes them durable, to sync
    /// without holding this manager. Entries in segments rotated out since
    /// the last sync are already durable (sealing syncs them). `None` when
    /// no segment is active.
    ///
    /// # Errors
    ///
    /// The flush fails, or the segment cannot be duplicated for the handle.
    pub fn flush_to_os(&mut self) -> StorageResult<Option<crate::oplog::SyncHandle>> {
        self.check_running()?;
        let flushed = self
            .current
            .as_mut()
            .map(crate::oplog::SegmentWriter::flush_to_os)
            .transpose();
        self.stop_on(flushed, true)
    }

    /// Where the journal ends now: its sealed segments, each whole, and the
    /// active one up to its last whole entry, handed to the operating
    /// system so a copy of the files reads it. Not synced, sealed or
    /// rotated. A segment made after this is past the end.
    ///
    /// # Errors
    ///
    /// The log stopped, or the active segment's buffer cannot be flushed.
    pub fn end_to_os(&mut self) -> StorageResult<LogEnd> {
        self.check_running()?;
        let active = self
            .current
            .as_mut()
            .map(crate::oplog::SegmentWriter::end_to_os)
            .transpose();
        let active = self.stop_on(active, true)?;
        let sealed = self.sealed.iter().map(|(_, path)| path.clone()).collect();
        Ok(LogEnd { sealed, active })
    }

    /// The active segment's path and the length a power cut leaves it at
    /// when no entry from `index` on was synced; `None` when it holds none.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn power_cut_at(&self, index: u64) -> Option<(PathBuf, u64)> {
        self.current.as_ref()?.power_cut_at(index)
    }

    /// The active segment's path and the length a killed process leaves it
    /// at; `None` when no segment is active.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) fn kill_point(&self) -> Option<(PathBuf, u64)> {
        self.current
            .as_ref()
            .map(crate::oplog::SegmentWriter::kill_point)
    }

    /// Seal and close the active segment.
    ///
    /// The sealed file is added to the manager's sealed list. The next
    /// [`append`](Self::append) will create a fresh segment.
    pub fn rotate(&mut self) -> StorageResult<()> {
        self.check_running()?;
        let Some(writer) = self.current.take() else {
            return Ok(());
        };
        self.current_first = None;
        let path = match writer.seal() {
            Ok(path) => path,
            Err(e) => {
                // The segment's tail may be lost: a next segment opened past
                // it would leave a hole under the entries written there. The
                // log stops; reopening seals what of it is durable.
                self.publish_floor();
                return self.stop_on(Err(e), true);
            }
        };
        if let Some(room) = &self.room {
            room.sealed();
        }
        if let Some(idx) = parse_first_index(&path) {
            self.sealed.push((idx, path));
            self.sealed.sort_by_key(|&(idx, _)| idx);
        }
        self.publish_floor();
        Ok(())
    }

    /// Seal the active segment and shut down.
    pub fn close(mut self) -> StorageResult<()> {
        self.rotate()
    }
}

impl Drop for OplogManager {
    /// Seal the active segment on drop so a restart reads it as it reads any
    /// sealed one. A log whose owner synced every entry before letting go of
    /// it ([`Self::synced_by_owner_before_close`]) seals without a sync: its
    /// entries are durable, and an open that finds the footer lost to a
    /// crash cuts it away and seals the segment again. Any other log syncs,
    /// so a clean close makes durable what it holds. A stopped log is left as
    /// it is: its tail is unknown, and the open cuts it back to what is
    /// durable. Errors are ignored: `Drop` cannot report them, and the open
    /// recovers the same way.
    fn drop(&mut self) {
        if self.stopped.is_some() {
            return;
        }
        if self.synced_by_owner {
            if let Some(writer) = self.current.take() {
                let _ = writer.seal_at_close();
            }
        } else if self.current.is_some() {
            let _ = self.rotate();
        }
    }
}

impl OplogManager {
    /// Return all entries with `index ∈ [from_index, to_index)`, ascending,
    /// read through the standard file system while this manager is held.
    /// A reader that must not hold it takes [`Self::plan_read`] instead.
    ///
    /// # Errors
    ///
    /// As [`Self::plan_read`] and [`PlannedRead::read`].
    pub fn read_range(&mut self, from_index: u64, to_index: u64) -> StorageResult<Vec<OplogEntry>> {
        // Nothing cuts the log back while this manager is held.
        self.plan_read(from_index, to_index)?
            .read_std()?
            .ok_or_else(|| StorageError::Io("the journal was cut back under its manager".into()))
    }

    /// What a read of the entries with `index ∈ [from_index, to_index)`
    /// takes, named without reading any of it: the reader carries it out
    /// with [`PlannedRead::read`] once it let go of this manager, which
    /// meanwhile goes on appending.
    ///
    /// Only the segments that can hold the range are named, and of the
    /// active segment only the frames in range: a read of the tail costs
    /// what it returns, however long the log is.
    ///
    /// # Errors
    ///
    /// The active segment's buffer cannot be handed to the kernel; the log
    /// stops then.
    pub fn plan_read(&mut self, from_index: u64, to_index: u64) -> StorageResult<PlannedRead> {
        let mut parts = Vec::new();

        // Segments are ordered by first index and each holds the indexes up
        // to the next one's first, so the range starts in the last segment
        // that begins at or before `from_index`.
        let start = match self
            .sealed
            .partition_point(|&(first_idx, _)| first_idx <= from_index)
        {
            // Every segment begins after `from_index`: read from the first.
            0 => 0,
            n => n - 1,
        };
        let active_first = self
            .current
            .as_ref()
            .and_then(SegmentWriter::first_entry_index);
        for (n, (first_idx, path)) in self.sealed.iter().enumerate().skip(start) {
            if *first_idx >= to_index {
                break;
            }
            // A segment ends where the next one begins. One that ends at or
            // before `from_index` holds nothing of the range, and opening it
            // would decode and checksum all of it: the last sealed segment,
            // on every read of the active tail.
            let next_first = self.sealed.get(n + 1).map(|&(i, _)| i).or(active_first);
            if next_first.is_some_and(|end| end <= from_index) {
                continue;
            }
            parts.push(Part::Sealed { path: path.clone() });
        }

        if let Some(writer) = &mut self.current {
            let span = writer.span_of(from_index, to_index);
            let broken = writer.is_broken();
            if let Some(span) = self.stop_on(span, broken)? {
                parts.push(Part::Active(span));
            }
        }
        Ok(PlannedRead {
            shard_id: self.shard_id,
            from: from_index,
            to: to_index,
            parts,
            floor: self.floor.clone(),
            cuts: self.floor.cuts(),
            purges: self.floor.purges(),
        })
    }

    /// Delete segments that are outside the time window, fully below the
    /// consumer oplog-retention floor, and hold only durable entries
    /// (logical OR keep):
    ///
    /// ```text
    /// keep segment  iff  last_ts within retention_secs   (time safety net)
    ///                OR  last_index >= oplog_index_floor  (a consumer needs it)
    ///                OR  any entry !is_durable(entry)      (crash recovery needs it)
    /// purge         iff  NOT kept
    /// ```
    ///
    /// `oplog_index_floor` is the minimum over registered consumers'
    /// checkpoints (index space): CDC consumers, and the WAL-replay-repair
    /// floor (the latest checkpoint's replay cursor). `u64::MAX` when no
    /// consumer is registered.
    ///
    /// `is_durable` answers whether one entry's writes are all persisted in
    /// their partition trees. A record whose only copy is the journal (its
    /// write still lives in a memtable) must survive any purge, or a crash
    /// after the purge silently loses it. The predicate is consulted only for
    /// segments the other two conditions would drop, so its cost is bounded
    /// by the data actually about to be deleted. Pass `&|_| true` when every
    /// journaled write is known durable (tests, post-persist maintenance).
    ///
    /// `now_secs` — current Unix time in seconds. An entry's timestamp is HLC
    /// wall-clock microseconds, so the cutoff is `(now_secs - retention_secs)
    /// * 1_000_000`.
    pub fn purge_with_floor(
        &mut self,
        now_secs: u64,
        oplog_index_floor: u64,
        is_durable: &dyn Fn(&OplogEntry) -> bool,
    ) -> StorageResult<usize> {
        // A window longer than the clock reaches back keeps everything.
        let cutoff_hlc = match now_secs.checked_sub(self.retention_secs) {
            Some(secs) => secs.checked_mul(1_000_000).ok_or_else(|| {
                StorageError::Io(format!("oplog purge: {secs} s past any timestamp"))
            })?,
            None => 0,
        };

        let mut purged = 0usize;
        let mut remaining = Vec::with_capacity(self.sealed.len());
        let mut failed = None;

        let mut segments = std::mem::take(&mut self.sealed).into_iter();
        for (first_idx, path) in segments.by_ref() {
            let reader = match SegmentReader::open(&path) {
                Ok(reader) => reader,
                Err(e) => {
                    remaining.push((first_idx, path));
                    failed = Some(e);
                    break;
                }
            };
            let within_window = reader.footer.last_ts >= cutoff_hlc;
            // last_index = first_idx + entry_count - 1; a segment with at least
            // one entry whose last index reaches the floor is still needed.
            let last_index =
                first_idx.saturating_add(u64::from(reader.footer.entry_count).saturating_sub(1));
            let needed_by_consumer = last_index >= oplog_index_floor;
            // Only a segment already outside both keep conditions pays for
            // the entry scan; SegmentReader::open loaded the entries above.
            let holds_non_durable = !within_window
                && !needed_by_consumer
                && reader.entries().iter().any(|e| !is_durable(e));
            if within_window || needed_by_consumer || holds_non_durable {
                remaining.push((first_idx, path));
                continue;
            }
            self.floor.purging();
            if let Err(e) = self.remove_segment(&path) {
                failed = Some(StorageError::Io(format!(
                    "remove expired segment {:?}: {e}",
                    path
                )));
                remaining.push((first_idx, path));
                break;
            }
            purged += 1;
        }

        // A failure keeps every segment not yet removed, so the list still
        // matches the disk.
        remaining.extend(segments);
        self.sealed = remaining;
        self.publish_floor();
        match failed {
            Some(e) => Err(e),
            None => Ok(purged),
        }
    }

    /// `true` if any segments (sealed or partial) are present on disk.
    pub fn has_segments(&self) -> bool {
        !self.sealed.is_empty()
    }

    /// Scan all segments from last to first and return the last valid
    /// [`OplogEntry`] found.
    ///
    /// Used during crash recovery: when the persisted `last_log_id` LSM key is
    /// missing (process died after fsync but before the LSM write), this method
    /// reconstructs the last entry from the segment files — including segments
    /// that were never sealed (no footer) but whose entries were fsynced.
    ///
    /// Returns `Ok(None)` if no valid entries are found in any segment.
    pub fn recover_last_entry(&self) -> StorageResult<Option<OplogEntry>> {
        for (_, path) in self.sealed.iter().rev() {
            // Fast path: normal sealed segment with a valid footer.
            let entries = match SegmentReader::open(path) {
                Ok(r) => r.into_entries(),
                // Slow path: unsealed/partial segment (crashed before seal).
                Err(_) => {
                    SegmentReader::scan_without_footer(path, self.shard_id).unwrap_or_default()
                }
            };
            if let Some(last) = entries.into_iter().last() {
                return Ok(Some(last));
            }
        }
        Ok(None)
    }

    /// The newest complete entry the segments in `dir` hold, read without
    /// changing a file: recovering a damaged segment is left to the log's own
    /// open, which alone knows which entries must not be cut away.
    ///
    /// # Errors
    ///
    /// A segment cannot be listed or read.
    pub fn peek_last_entry(dir: &Path, shard_id: ShardId) -> StorageResult<Option<OplogEntry>> {
        let listing = match std::fs::read_dir(dir) {
            Ok(listing) => listing,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(StorageError::Io(format!("read oplog dir {:?}: {e}", dir))),
        };
        let mut paths = Vec::new();
        for item in listing {
            let path = item
                .map_err(|e| StorageError::Io(format!("read oplog dir {:?}: {e}", dir)))?
                .path();
            if path.extension().is_some_and(|ext| ext == "bin")
                && let Some(first) = parse_first_index(&path)
            {
                paths.push((first, path));
            }
        }
        paths.sort_by_key(|&(first, _)| first);
        for (_, path) in paths.iter().rev() {
            if let Some(last) = SegmentReader::scan_without_footer(path, shard_id)?
                .into_iter()
                .last()
            {
                return Ok(Some(last));
            }
        }
        Ok(None)
    }

    /// Number of sealed segments on disk.
    pub fn sealed_segment_count(&self) -> usize {
        self.sealed.len()
    }

    /// The first index of the newest sealed segment: it moves up only when a
    /// segment is sealed, never when old ones are removed.
    pub fn newest_sealed(&self) -> Option<u64> {
        self.sealed.last().map(|&(first, _)| first)
    }

    /// Paths of all sealed segments in ascending index order.
    pub fn sealed_segment_paths(&self) -> Vec<&std::path::Path> {
        self.sealed.iter().map(|(_, p)| p.as_path()).collect()
    }

    /// Verify checksums of all sealed segments.
    ///
    /// Returns the number of segments verified. Returns the first error
    /// encountered if any segment is corrupt.
    pub fn verify_all(&self) -> StorageResult<usize> {
        for (_, path) in &self.sealed {
            // SegmentReader::open validates header magic, all entry crc32s, and footer crc32.
            let _ = SegmentReader::open(path)?;
        }
        Ok(self.sealed.len())
    }

    /// Delete the sealed segments whose every entry is below `below`.
    ///
    /// The caller decides what `below` may be: for the Raft log, the lowest
    /// index every partition tree durably records as applied (its coverage
    /// base on disk), capped by what openraft asked to purge. Segment
    /// granularity keeps a segment that straddles the bound.
    ///
    /// Returns the number of segments removed.
    pub fn purge_before(&mut self, below: u64) -> StorageResult<usize> {
        let (purgeable, _) = self.purgeable_before(below)?;

        if purgeable > 0 {
            self.floor.purging();
        }
        for removed in 0..purgeable {
            let path = &self.sealed[removed].1;
            if let Err(e) = self.remove_segment(path) {
                let message = format!("remove purged segment {:?}: {e}", path);
                // Forget only what is gone, so the list still matches the disk.
                self.sealed.drain(..removed);
                self.publish_floor();
                return Err(StorageError::Io(message));
            }
        }
        self.sealed.drain(..purgeable);
        self.publish_floor();
        Ok(purgeable)
    }

    /// The index just past the last entry [`Self::purge_before`] would remove
    /// at `below`; `None` when it would remove no segment.
    ///
    /// # Errors
    ///
    /// The newest sealed segment's footer cannot be read.
    pub fn purge_end(&self, below: u64) -> StorageResult<Option<u64>> {
        let (purgeable, end) = self.purgeable_before(below)?;
        Ok((purgeable > 0).then_some(end))
    }

    /// How many sealed segments [`Self::purge_before`] removes at `below`,
    /// those holding only entries under it, and the index just past them.
    ///
    /// # Errors
    ///
    /// The newest sealed segment's footer cannot be read.
    fn purgeable_before(&self, below: u64) -> StorageResult<(usize, u64)> {
        // Segments hold ascending indexes, so the purgeable ones are a prefix.
        let mut purgeable = 0usize;
        let mut end = 0u64;
        for (i, (first_idx, path)) in self.sealed.iter().enumerate() {
            // Exclusive upper bound of this segment's entries: the next
            // segment starts above every one of them, so its first index
            // bounds them without reading this one. Only the newest segment,
            // with nothing after it, has its footer read.
            let successor = match self.sealed.get(i + 1) {
                Some(&(next_first, _)) => Some(next_first),
                None => self
                    .current
                    .as_ref()
                    .and_then(SegmentWriter::first_entry_index),
            };
            let next_index = match successor {
                Some(next_first) => next_first,
                None => first_idx + u64::from(SegmentReader::open(path)?.footer.entry_count),
            };
            if next_index > below {
                break;
            }
            purgeable += 1;
            end = next_index;
        }
        Ok((purgeable, end))
    }

    /// Delete all sealed segments.
    ///
    /// If there is an active writer it is sealed first, then all sealed
    /// segments (including the newly sealed one) are removed. The manager is
    /// left in a clean empty state, ready for new appends.
    ///
    /// Used when the whole log is retired; a log that keeps a prefix is cut
    /// with [`Self::truncate_from`] instead.
    pub fn truncate_all(&mut self) -> StorageResult<()> {
        self.floor.cut();
        if self.current.is_some() {
            self.rotate()?;
        }
        for removed in 0..self.sealed.len() {
            let path = &self.sealed[removed].1;
            if let Err(e) = self.remove_segment(path) {
                let message = format!("remove segment during truncate_all {:?}: {e}", path);
                // Forget only what is gone, so the list still matches the disk.
                self.sealed.drain(..removed);
                self.publish_floor();
                return Err(StorageError::Io(message));
            }
        }
        self.sealed.clear();
        self.publish_floor();
        Ok(())
    }

    /// Remove every entry from index `from` on, in place: the segments
    /// wholly at or above it are deleted, newest first, and the segment the
    /// cut falls in is cut short and sealed again. The entries below `from`
    /// are never rewritten, so a crash at any step leaves them all, possibly
    /// with part of the removed suffix still after them; the next call
    /// removes that too. Returns once the removal is durable, so entries
    /// appended afterwards at the same indices cannot be overtaken by old
    /// ones a crash brings back.
    ///
    /// # Errors
    ///
    /// Reading, cutting or removing a segment fails, or a directory cannot be
    /// synced.
    pub fn truncate_from(&mut self, from: u64) -> StorageResult<()> {
        self.floor.cut();
        self.rotate()?;
        let mut touched_dirs: Vec<PathBuf> = Vec::new();
        let mut note_dir = |path: &Path| {
            if let Some(dir) = path.parent()
                && !touched_dirs.iter().any(|d| d == dir)
            {
                touched_dirs.push(dir.to_path_buf());
            }
        };
        // Newest first: what remains is the log's prefix at every step.
        while let Some((first, path)) = self.sealed.last() {
            if *first < from {
                break;
            }
            self.remove_segment(path)
                .map_err(|e| StorageError::Io(format!("remove truncated segment {path:?}: {e}")))?;
            note_dir(path);
            self.sealed.pop();
        }
        if let Some((_, path)) = self.sealed.last() {
            let frames = crate::oplog::segment::read_frames_from(path, 0)?;
            if frames.iter().any(|(entry, _)| entry.index >= from) {
                let kept: Vec<&(OplogEntry, u64)> = frames
                    .iter()
                    .take_while(|(entry, _)| entry.index < from)
                    .collect();
                let end = kept
                    .last()
                    .map_or(crate::oplog::segment::HEADER_SIZE, |&(_, end)| *end);
                let footer = crate::oplog::segment::SegmentFooter {
                    entry_count: u32::try_from(kept.len()).map_err(|_| {
                        StorageError::Io(format!("segment {path:?} holds too many entries"))
                    })?,
                    first_ts: kept.first().map_or(0, |(entry, _)| entry.ts),
                    last_ts: kept.last().map_or(0, |(entry, _)| entry.ts),
                    total_bytes: end - crate::oplog::segment::HEADER_SIZE,
                };
                SegmentWriter::seal_at(path, end, &footer)?;
                // Cut short: it holds less than it was charged.
                if let Some(charge) = self.footprints.file(path) {
                    charge.truncate_to(end + crate::oplog::segment::FOOTER_SIZE);
                }
                note_dir(path);
            }
        }
        for dir in &touched_dirs {
            sync_dir(dir)?;
        }
        self.publish_floor();
        Ok(())
    }
}

/// Make the removals and length changes in `dir` durable. Windows has no
/// directory sync; there a removal is as durable as the file system makes it.
fn sync_dir(dir: &Path) -> StorageResult<()> {
    #[cfg(unix)]
    std::fs::File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| StorageError::Io(format!("sync oplog dir {dir:?}: {e}")))?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic, clippy::cloned_ref_to_slice_refs)]
mod tests;

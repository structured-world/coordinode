//! The total owned footprint of an endpoint, held to its hard limit.
//!
//! Every byte the database's files take on an endpoint with a hard limit is
//! charged here before it is written: journal segments, tables, value files,
//! manifests, text indexes, captures and scratch files. A file's charge is
//! the space the file system allocates to it, in whole allocation units, so
//! the account bounds what `st_blocks` reports, not only file lengths. One
//! file reached under several names (a hard link) is charged once.
//!
//! Two kinds of growth meet the limit differently:
//!
//! - A file growing is checked and charged in one atomic step: it lands only
//!   if the charged total stays within the limit, whoever writes it, while
//!   the store opens as after.
//! - A client write is admitted before it is journaled, against the limit
//!   less the recovery reserve: what it adds to the journal must fit beside
//!   what is charged and what other admitted writes hold.
//!
//! The recovery reserve is the part of the limit client writes never take:
//! flushes, compactions that reclaim space, and the store's own recovery
//! records run in it. It is inside the limit, not beside it, and it is a
//! margin rather than a promise: a flush that still meets the limit fails
//! with its journal kept and runs again once room comes back.
//!
//! An endpoint that keeps a member's consensus records keeps them room too
//! ([`Footprint::consensus_room`]): a consensus cannot be refused a
//! record, it stops for good. Whatever else grows there leaves that room, and
//! the room promised to the entries coming to the log, flushes included.
//!
//! Bytes other processes write to the same file system are outside this
//! account; the free-space reserve ([`crate::engine::space`]) guards the
//! volume as a whole.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Weak};

use crate::engine::config::EndpointConfig;
use crate::error::StorageError;

/// The allocation unit a file system without a reported one is taken to use.
const DEFAULT_UNIT: u64 = 4096;

/// Whose growth an admission is: it decides how much of the limit it may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admit {
    /// A client write: the limit less the recovery reserve.
    Client,
    /// The store's own recovery records: the whole limit.
    Recovery,
}

impl Admit {
    /// The class a write asked for as `self` is admitted as on this thread: a
    /// client write made inside a [`ReclaimScope`] is the store's own work
    /// that gives room back, admitted as a recovery record.
    #[must_use]
    pub fn on_this_thread(self) -> Self {
        if RECLAIMING.get() {
            Self::Recovery
        } else {
            self
        }
    }
}

/// The smallest journal segment a hard limit brings the configured size down
/// to: below it the per-segment header, footer and file cost outweigh the
/// finer reclamation.
const MIN_LIMITED_SEGMENT: u64 = 1024 * 1024;

/// The journal segment size on an endpoint with hard limit `limit`: the
/// configured size, or a sixteenth of the limit when that is smaller (never
/// below 1 MiB). Space is reclaimed a whole sealed segment at a time and the
/// segment being appended to holds its allowance ahead of the writer, so a
/// segment large beside the limit holds space the store could otherwise use.
#[must_use]
pub fn journal_segment_bytes(limit: u64, configured: u64) -> u64 {
    match limit {
        0 => configured,
        limit => configured.min((limit / 16).max(MIN_LIMITED_SEGMENT)),
    }
}

/// The least room the store's own work has beside client writes, which
/// always leave it inside the limit: for flushes, compactions, the journal
/// and the manifests an open rewrites. A store holding more than its limit
/// (the operator lowered it) may grow at least this much past what it holds,
/// for the flushes and compactions that bring it back under the limit. A
/// store that fits its limit never grows past it, while it opens or later.
pub const OVER_LIMIT_ALLOWANCE: u64 = 1024 * 1024;

std::thread_local! {
    /// Whether this thread runs maintenance ([`MaintenanceScope`]).
    static MAINTENANCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether this thread runs work that gives room back ([`ReclaimScope`]).
    static RECLAIMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether this thread leaves the next open its room
    /// ([`LeavingRoomToOpen`]).
    static LEAVING_ROOM_TO_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether this thread writes what the consensus room is kept for
    /// ([`TakingConsensusRoom`]).
    static TAKING_CONSENSUS_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread runs work that gives room back ([`ReclaimScope`]):
/// a commit it proposes is the store's own work, admitted from the recovery
/// reserve on every member that takes it.
#[must_use]
pub fn reclaiming() -> bool {
    RECLAIMING.get()
}

/// Held while the thread runs work whose commits give room back, the orphan
/// blob collector's: they are admitted as the store's own recovery records
/// ([`Admit::on_this_thread`]), so a disk below its free-space reserve or an
/// endpoint at its limit, which refuse client writes, still lets the
/// collection that frees them finish. They take the upper half of the reserve
/// only, as every recovery record does; the lower half stays for the flushes
/// and compactions that complete them.
#[must_use = "the scope lasts until it drops"]
pub struct ReclaimScope {
    was: bool,
}

impl ReclaimScope {
    /// Enter reclamation on this thread until the scope drops.
    pub fn enter() -> Self {
        Self {
            was: RECLAIMING.replace(true),
        }
    }
}

impl Drop for ReclaimScope {
    fn drop(&mut self) {
        RECLAIMING.set(self.was);
    }
}

/// Held while the thread runs a compaction: the files it grows may take only
/// the room admitted writes leave ([`Footprint::room`]), so a compaction
/// does not take the journal room of a write already let in. A compaction
/// refused this way leaves its inputs in place and is tried again.
#[must_use = "the scope lasts until it drops"]
pub struct MaintenanceScope {
    was: bool,
}

impl MaintenanceScope {
    /// Enter maintenance on this thread until the scope drops.
    pub fn enter() -> Self {
        Self {
            was: MAINTENANCE.replace(true),
        }
    }
}

impl Drop for MaintenanceScope {
    fn drop(&mut self) {
        MAINTENANCE.set(self.was);
    }
}

/// Held while the thread writes to tables what a journal holds as well: the
/// files it grows leave the room the store's next open needs
/// ([`Footprint::publish_room_to_open`]). Such a write can wait, its journal
/// stands in for it, while a store without room to open serves nothing. What
/// the thread is refused this way depends on the bytes charged, and on what a
/// consensus log was promised here, so a change of either or of the limit is
/// what lets it go on ([`FlushAttempt::failed`]). The scope is the thread's
/// own: work handed to other threads enters it on each of them.
#[must_use = "the scope lasts until it drops"]
pub(crate) struct LeavingRoomToOpen {
    was: bool,
}

impl LeavingRoomToOpen {
    /// Leave the next open its room on this thread until the scope drops.
    pub(crate) fn enter() -> Self {
        Self {
            was: LEAVING_ROOM_TO_OPEN.replace(true),
        }
    }
}

impl Drop for LeavingRoomToOpen {
    fn drop(&mut self) {
        LEAVING_ROOM_TO_OPEN.set(self.was);
    }
}

/// Held while the thread appends to a log or writes a record of the consensus:
/// the files it grows are held to the limit alone, and may take the room every
/// other growth leaves them ([`Footprint::keep_consensus_room`]).
#[must_use = "the scope lasts until it drops"]
pub(crate) struct TakingConsensusRoom {
    was: bool,
}

impl TakingConsensusRoom {
    /// Take the consensus room on this thread until the scope drops.
    pub(crate) fn enter() -> Self {
        Self {
            was: TAKING_CONSENSUS_ROOM.replace(true),
        }
    }
}

impl Drop for TakingConsensusRoom {
    fn drop(&mut self) {
        TAKING_CONSENSUS_ROOM.set(self.was);
    }
}

/// The files a consensus may have to begin at once when its endpoint is full:
/// a segment of its log, one of the member-local journal, and the second copy
/// of its promise.
const CONSENSUS_FILES: u64 = 3;

/// A file of a tree's manifest: the snapshot `v{N}` of generation `N`, or its
/// edit log `edits-{N}`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ManifestFile {
    Snapshot,
    Edits,
}

/// The tree directory, the generation and the part `path` is of a tree's
/// manifest, or `None` for any other file.
fn manifest_file(path: &Path) -> Option<(&Path, u64, ManifestFile)> {
    let name = path.file_name()?.to_str()?;
    let (id, file) = match name.strip_prefix("edits-") {
        Some(id) => (id, ManifestFile::Edits),
        None => (name.strip_prefix('v')?, ManifestFile::Snapshot),
    };
    if !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((path.parent()?, id.parse().ok()?, file))
}

/// Whether `path` names a file of a tree's manifest.
pub(crate) fn is_manifest(path: &Path) -> bool {
    manifest_file(path).is_some()
}

/// Whether `dir` holds a tree: an installed snapshot of its manifest, which
/// every tree has, an empty one too. Where there is none, an open makes a new
/// empty tree or rebuilds one from the files it finds.
///
/// # Errors
///
/// The directory is there and cannot be listed.
pub(crate) fn holds_tree(dir: &Path) -> std::io::Result<bool> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    for entry in entries {
        if let Some((_, _, ManifestFile::Snapshot)) = manifest_file(&entry?.path()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// What one generation of a tree's manifest takes.
#[derive(Clone, Copy)]
struct Generation {
    id: u64,
    snapshot: u64,
    edits: u64,
}

impl Generation {
    fn bytes(self) -> u64 {
        // Bounded by what the endpoint can hold.
        self.snapshot + self.edits
    }
}

/// The sizes of the trees' manifests, with the largest at hand: a change of
/// one costs the same however many trees and files the endpoint holds. A tree
/// has one generation, and a second while it installs the next; an open folds
/// one of them, so they are not added up.
#[derive(Default)]
struct Manifests {
    trees: HashMap<PathBuf, smallvec::SmallVec<[Generation; 2]>>,
    /// How many generations take each size.
    sizes: BTreeMap<u64, usize>,
}

impl Manifests {
    /// The file at `path` takes `bytes`; `0` when it is gone. Nothing unless
    /// it is a manifest's.
    fn set(&mut self, path: &Path, bytes: u64) {
        let Some((tree, id, file)) = manifest_file(path) else {
            return;
        };
        if !self.trees.contains_key(tree) {
            if bytes == 0 {
                return;
            }
            self.trees.insert(tree.to_path_buf(), <_>::default());
        }
        let Some(generations) = self.trees.get_mut(tree) else {
            return;
        };
        let at = generations.iter().position(|g| g.id == id);
        let mut generation = at.map_or(
            Generation {
                id,
                snapshot: 0,
                edits: 0,
            },
            |at| generations.swap_remove(at),
        );
        let before = generation.bytes();
        match file {
            ManifestFile::Snapshot => generation.snapshot = bytes,
            ManifestFile::Edits => generation.edits = bytes,
        }
        let after = generation.bytes();
        if after > 0 {
            generations.push(generation);
        } else if generations.is_empty() {
            self.trees.remove(tree);
        }
        if before == after {
            return;
        }
        if before > 0
            && let std::collections::btree_map::Entry::Occupied(mut count) =
                self.sizes.entry(before)
        {
            if *count.get() == 1 {
                count.remove();
            } else {
                *count.get_mut() -= 1;
            }
        }
        if after > 0 {
            *self.sizes.entry(after).or_default() += 1;
        }
    }

    /// What the largest generation takes, or `None` without a manifest.
    fn largest(&self) -> Option<u64> {
        self.sizes.last_key_value().map(|(&bytes, _)| bytes)
    }
}

/// The files under an endpoint's root.
#[derive(Default)]
struct Files {
    /// The charge of every file, by every name it has.
    charges: HashMap<PathBuf, Arc<FileCharge>>,
    /// The manifests among them, sized as they were last settled.
    manifests: Manifests,
}

impl Files {
    /// `charge` is the file `path` names now; returns the one it named.
    fn insert(&mut self, path: &Path, charge: Arc<FileCharge>) -> Option<Arc<FileCharge>> {
        self.manifests.set(path, charge.bytes());
        self.charges.insert(path.to_path_buf(), charge)
    }

    /// The name `path` is gone; returns the charge of the file it named.
    fn remove(&mut self, path: &Path) -> Option<Arc<FileCharge>> {
        self.manifests.set(path, 0);
        self.charges.remove(path)
    }
}

/// The owned footprint of one endpoint with a hard limit.
pub struct Footprint {
    id: String,
    root: PathBuf,
    /// The hard limit; `0` for none, which charges without refusing.
    limit: AtomicU64,
    /// The ceiling the store's own work is held to instead of the limit,
    /// `0` for none, while the endpoint holds or was promised more than its
    /// limit (the limit was lowered below it, or the store opened under a
    /// smaller one): what it held and was promised then and
    /// [`Footprint::over_limit_room`], lowered as the promises land and space
    /// is freed, until it meets the limit.
    pending: AtomicU64,
    /// The part of the limit client writes leave to recovery work.
    reserve: AtomicU64,
    /// The file system's allocation unit under `root`.
    unit: u64,
    /// The bytes the endpoint's files hold, as charged.
    charged: AtomicU64,
    /// What admitted client writes hold until they land. Raised only under
    /// [`Self::promising`].
    admitted: AtomicU64,
    /// The part of [`Self::admitted`] held for the entries coming to a log.
    /// Raised only under [`Self::promising`].
    log_promised: AtomicU64,
    /// The room kept for the consensus records of a member, `0` on an
    /// endpoint that has none: see [`Self::keep_consensus_room`].
    consensus_room: AtomicU64,
    /// Held while an admission, or growth judged by what is admitted (inside
    /// a [`MaintenanceScope`], and any but the consensus's own on an endpoint
    /// with a consensus room), is judged and taken under a limit. Each is
    /// judged by the bytes the other raises, so neither may be let in between
    /// the other's check and its hold. Other growth and an endpoint without a
    /// limit never take it; nothing under it does I/O or takes another lock.
    // no-std: spin::Mutex
    promising: parking_lot::Mutex<()>,
    /// The room an open needs, kept to the manifests as they change
    /// ([`Self::publish_room_to_open`]).
    room_to_open: AtomicU64,
    /// The files under `root`.
    files: parking_lot::Mutex<Files>,
    /// Handed to file charges, which give their bytes back when they go.
    this: Weak<Footprint>,
    /// The flush requests of the footprints this one belongs to, told when
    /// room comes back or the limit changes.
    squeeze: std::sync::OnceLock<Arc<Squeeze>>,
    /// Test hook: see [`Footprint::on_removed_partly_checking`].
    #[cfg(test)]
    on_checking: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: see [`Footprint::on_next_taking`].
    #[cfg(test)]
    on_taking: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Run once in the next admission that fits, between its check and its
    /// hold.
    #[cfg(test)]
    on_admitting: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Test hook: see [`Footprint::on_next_waiting`].
    #[cfg(test)]
    on_waiting: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Test hook: see [`Footprint::on_next_counting`].
    #[cfg(test)]
    on_counting: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl std::fmt::Debug for Footprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Footprint")
            .field("id", &self.id)
            .field("root", &self.root)
            .field("limit", &self.limit())
            .field("charged", &self.charged())
            .field("admitted", &self.admitted())
            .finish_non_exhaustive()
    }
}

impl Footprint {
    /// The footprint of `endpoint`, charged with the files already under its
    /// root. A store already past the limit opens: nothing is deleted to fit
    /// it, and growth is refused until it fits again.
    ///
    /// # Errors
    ///
    /// The root cannot be listed.
    pub fn open(endpoint: &EndpointConfig) -> io::Result<Arc<Self>> {
        let limit = endpoint.hard_limit_bytes;
        let unit = allocation_unit(&endpoint.path);
        let footprint = Arc::new_cyclic(|this| Self {
            id: endpoint.id.clone(),
            root: endpoint.path.clone(),
            limit: AtomicU64::new(limit),
            pending: AtomicU64::new(0),
            reserve: AtomicU64::new(endpoint.recovery_reserve()),
            unit,
            charged: AtomicU64::new(0),
            admitted: AtomicU64::new(0),
            log_promised: AtomicU64::new(0),
            consensus_room: AtomicU64::new(0),
            promising: parking_lot::Mutex::new(()),
            room_to_open: AtomicU64::new(0),
            files: parking_lot::Mutex::new(Files::default()),
            this: this.clone(),
            squeeze: std::sync::OnceLock::new(),
            #[cfg(test)]
            on_checking: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_taking: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_admitting: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_waiting: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_counting: parking_lot::Mutex::new(None),
        });
        footprint.charge_existing()?;
        if let Some((committed, ceiling)) = footprint.pend_if_over(limit) {
            footprint.note_pending(committed, ceiling);
        }
        Ok(footprint)
    }

    /// The limit the endpoint's own growth is held to: the hard limit, or
    /// while the endpoint holds more than it, the pending ceiling. Opening
    /// the store raises neither. `0` for none.
    pub fn enforced_limit(&self) -> u64 {
        match self.limit() {
            0 => 0,
            limit => limit.max(self.pending.load(Ordering::Acquire)),
        }
    }

    /// The ceiling the store's own work is held to instead of the limit
    /// while the endpoint holds more than its limit; `None` otherwise.
    pub fn pending_limit(&self) -> Option<u64> {
        match self.pending.load(Ordering::Acquire) {
            0 => None,
            pending => Some(pending),
        }
    }

    /// How far past what it holds the store's own work may grow while the
    /// endpoint holds more than its limit: the reserve, or
    /// [`OVER_LIMIT_ALLOWANCE`] when the reserve of a small limit is less.
    pub fn over_limit_room(&self) -> u64 {
        self.reserve().max(OVER_LIMIT_ALLOWANCE)
    }

    /// Hold the store's own growth to what the endpoint holds and was
    /// promised now and the room it needs beside ([`Self::ceiling_over`]),
    /// when that is more than `limit`: the limit is then pending. Nothing is
    /// removed to meet it; client writes are refused until the footprint
    /// fits, and the ceiling follows the space freed down to it. Returns what
    /// is committed and the ceiling, when it is pending.
    fn pend_if_over(&self, limit: u64) -> Option<(u64, u64)> {
        // What admitted writes hold is promised already: the ceiling leaves
        // it room to land.
        let committed = self.committed();
        let ceiling = match limit {
            0 => None,
            limit => self.ceiling_over(limit, committed),
        };
        self.pending.store(ceiling.unwrap_or(0), Ordering::Release);
        ceiling.map(|ceiling| (committed, ceiling))
    }

    /// The pending ceiling `committed` bytes need over `limit`. Past the
    /// limit the store's own work has [`Self::over_limit_room`], beside the
    /// room kept for the consensus. At a limit that leaves less than the
    /// latter the consensus alone has its room; `None` when the limit leaves
    /// it.
    fn ceiling_over(&self, limit: u64, committed: u64) -> Option<u64> {
        // Bounded by what the endpoint can hold.
        let kept = committed + self.consensus_room();
        if committed > limit {
            Some(kept + self.over_limit_room())
        } else {
            (kept > limit).then_some(kept)
        }
    }

    /// Keep room here from now on for the consensus records of a member: its
    /// own log entries, its votes and its commit and purge points. A
    /// consensus cannot be refused one, it stops for good, and none of them
    /// is admitted beforehand. Each such file is small or begun anew when the
    /// endpoint is full, so the room is the same whatever the log holds. All
    /// other growth leaves it, with what the log was promised.
    pub(crate) fn keep_consensus_room(&self) {
        // A file begun anew: its header and a record, in two units at most.
        let room = CONSENSUS_FILES * (2 * self.unit + MIN_AHEAD);
        let _promising = self.promising();
        if self.consensus_room.swap(room, Ordering::AcqRel) != room
            && self.pending_limit().is_some()
        {
            // The ceiling gets the room on top. None is raised for a store
            // within its limit: what of the room its consensus has taken is
            // not given again at every open.
            self.pend_if_over(self.limit());
        }
    }

    /// The room kept here for the consensus records of a member, which
    /// nothing else takes; `0` where there are none.
    pub fn consensus_room(&self) -> u64 {
        self.consensus_room.load(Ordering::Acquire)
    }

    /// What growth and admissions on this thread leave to the consensus
    /// whatever the log was promised.
    fn left_to_consensus(&self) -> u64 {
        if TAKING_CONSENSUS_ROOM.get() {
            0
        } else {
            self.consensus_room()
        }
    }

    /// Say that the limit is pending.
    fn note_pending(&self, committed: u64, ceiling: u64) {
        tracing::warn!(
            endpoint = %self.id,
            charged_bytes = self.charged(),
            committed_bytes = committed,
            hard_limit_bytes = self.limit(),
            pending_ceiling_bytes = ceiling,
            "the endpoint holds more than its hard limit leaves room for: client writes \
             are refused until reclamation brings it under the limit; nothing is \
             deleted to meet it"
        );
    }

    /// Lower the pending ceiling to what the endpoint needs now
    /// ([`Self::ceiling_over`]), ending it once the endpoint fits its limit.
    fn follow_pending(&self) {
        if self.pending.load(Ordering::Acquire) == 0 {
            return;
        }
        // No write is let in under the ceiling between the count and the new
        // one: it would land past it.
        let promising = self.promising();
        let pending = self.pending.load(Ordering::Acquire);
        if pending == 0 {
            return;
        }
        let limit = self.limit();
        let committed = self.committed();
        if let Some(ceiling) = self.ceiling_over(limit, committed) {
            self.pending.store(pending.min(ceiling), Ordering::Release);
            return;
        }
        self.pending.store(0, Ordering::Release);
        drop(promising);
        tracing::info!(endpoint = %self.id, hard_limit_bytes = limit, "the endpoint fits its hard limit again");
    }

    /// The endpoint's id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The endpoint's root.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The hard limit; `0` for none.
    pub fn limit(&self) -> u64 {
        self.limit.load(Ordering::Acquire)
    }

    /// The recovery reserve inside the limit.
    pub fn reserve(&self) -> u64 {
        self.reserve.load(Ordering::Acquire)
    }

    /// The part of the limit client writes may take: the limit less the
    /// recovery reserve, and at least less [`OVER_LIMIT_ALLOWANCE`], so the
    /// flushes, compactions and manifests of a store full of client writes
    /// have room inside its limit. A reserve read past a limit lowered at the
    /// same moment leaves client writes no room until the next read: none,
    /// not an error.
    pub fn client_ceiling(&self) -> u64 {
        // Floored at zero on purpose: no room is the answer, see above.
        self.limit()
            .saturating_sub(self.reserve().max(OVER_LIMIT_ALLOWANCE))
    }

    /// The bytes the endpoint's files hold, as charged.
    pub fn charged(&self) -> u64 {
        self.charged.load(Ordering::Acquire)
    }

    /// What admitted client writes hold until they land.
    pub fn admitted(&self) -> u64 {
        self.admitted.load(Ordering::Acquire)
    }

    /// Everything the endpoint holds or has let in: charged and admitted.
    /// A write that lands is charged before it gives back what it was admitted
    /// for, so the admitted bytes are read first: one landing between the two
    /// reads counts twice, never not at all.
    pub fn committed(&self) -> u64 {
        let admitted = self.admitted();
        #[cfg(test)]
        Self::run_hook(&self.on_counting);
        self.charged() + admitted
    }

    /// Change the limit and the reserve without a restart. A limit below what
    /// the endpoint already holds deletes nothing: growth is refused until
    /// reclamation brings the footprint under it. Writes let in before the
    /// change land all through it.
    pub fn set_limit(&self, limit: u64, reserve: u64) {
        // No write is let in under the limit from before, past the new one.
        let promising = self.promising();
        self.reserve.store(reserve.min(limit), Ordering::Release);
        let before = self.limit();
        if before == 0 || limit < before {
            // The ceiling stands before the limit falls: a write let in that
            // landed between the two would be refused.
            self.pend_if_over(limit);
        }
        self.limit.store(limit, Ordering::Release);
        // Growth is either in the count below or sees the new limit once it
        // is charged: pairs with the fence in `take`.
        fence(Ordering::SeqCst);
        let pending = self.pend_if_over(limit);
        drop(promising);
        if let Some((committed, ceiling)) = pending {
            self.note_pending(committed, ceiling);
        }
        self.room_changed();
        // A changed limit may let the journal reclaimer remove what it held
        // back, with no flush running or failed to say so; it decides
        // whether a round is due.
        if let Some(squeeze) = self.squeeze.get()
            && let Some(wake) = squeeze.reclaim_wake.read().as_ref()
        {
            wake.notify();
        }
    }

    /// Wake a flush that failed for want of room, if any.
    fn room_changed(&self) {
        if let Some(squeeze) = self.squeeze.get() {
            squeeze.room_changed();
        }
    }

    /// The room growth that leaves admitted writes theirs may still take:
    /// what compactions and other maintenance see as free. `u64::MAX`
    /// without a limit.
    pub fn room(&self) -> u64 {
        match self.enforced_limit() {
            0 => u64::MAX,
            // A footprint past its limit has no room: none, not an error.
            limit => limit
                .saturating_sub(self.committed() + self.left_to_open() + self.left_to_consensus()),
        }
    }

    /// The bytes files may still grow by before the limit refuses them, what
    /// admitted writes hold not counted but for the promises of a consensus
    /// log: the room of growth outside a [`MaintenanceScope`]. `u64::MAX`
    /// without a limit.
    pub fn growth_room(&self) -> u64 {
        // Read before the charged bytes, as in `committed`, and those before
        // the limit, as in `admission_room`.
        let left = match self.left_to_consensus() {
            0 => 0,
            kept => kept + self.log_promised.load(Ordering::Acquire),
        };
        let charged = self.charged();
        match self.enforced_limit() {
            0 => u64::MAX,
            // A footprint past its limit has no room: none, not an error.
            limit => limit.saturating_sub(charged + left),
        }
    }

    /// The bytes a write of `class` may still be admitted for, beside what is
    /// charged and what admitted writes hold. `u64::MAX` without a limit.
    pub(crate) fn admission_room(&self, class: Admit) -> u64 {
        match self.limit() {
            0 => u64::MAX,
            _ => {
                // Read before the ceiling, which follows the bytes given back
                // while the limit is pending: never a ceiling from before them
                // against what is left after.
                let committed = self.committed();
                // A footprint past the ceiling has no room: none, not an error.
                self.ceiling(class).saturating_sub(committed)
            }
        }
    }

    /// How much of the endpoint, which has a limit, a write of `class` may
    /// find taken and still be admitted.
    fn ceiling(&self, class: Admit) -> u64 {
        match class {
            Admit::Client => self.client_ceiling(),
            // Floored at zero on purpose: no room is the answer.
            Admit::Recovery => self
                .enforced_limit()
                .saturating_sub(self.left_to_consensus()),
        }
    }

    /// Publish the room the store's next open needs here, from the manifests
    /// `files` names now; every change of those is published before the lock
    /// is released. An open writes the manifest of every tree anew, one tree
    /// after another, and removes a tree's old one once the new one is
    /// installed. So the most it holds beside what is stored is one manifest,
    /// with what a file is charged ahead of its writer: the largest
    /// generation's snapshot and edit log folded into one, and an edit of a
    /// unit appended to it meanwhile.
    fn publish_room_to_open(&self, files: &Files) {
        let room = files.manifests.largest().map_or(0, |held| {
            // Bounded by what the endpoint can hold.
            let manifest = held + self.unit;
            self.allocation(manifest) + allocation_ahead(manifest)
        });
        self.room_to_open.store(room, Ordering::Release);
    }

    /// What growth on this thread leaves for the next open
    /// ([`LeavingRoomToOpen`]). Nothing while the endpoint holds more than
    /// its limit: the next open gets its room past what is held then.
    fn left_to_open(&self) -> u64 {
        if LEAVING_ROOM_TO_OPEN.get() && self.pending_limit().is_none() {
            self.room_to_open.load(Ordering::Acquire)
        } else {
            0
        }
    }

    /// The space a file of `len` bytes takes: whole allocation units.
    pub fn allocation(&self, len: u64) -> u64 {
        len.div_ceil(self.unit) * self.unit
    }

    /// Admit a write that adds about `bytes` to the footprint, or refuse it
    /// while it does not fit beside what is charged and admitted. The
    /// admission holds its bytes until it is dropped, by when what it wrote
    /// is charged to its files.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] when the write does not fit.
    pub fn admit(&self, bytes: u64, class: Admit) -> Result<Admission, StorageError> {
        self.admit_for(bytes, class, false)
    }

    /// [`Self::admit`] for entries coming to a log: on an endpoint with a
    /// consensus room every other growth leaves them what is admitted.
    ///
    /// # Errors
    ///
    /// As [`Self::admit`].
    pub(crate) fn admit_to_log(&self, bytes: u64, class: Admit) -> Result<Admission, StorageError> {
        self.admit_for(bytes, class, true)
    }

    fn admit_for(&self, bytes: u64, class: Admit, to_log: bool) -> Result<Admission, StorageError> {
        let limit = self.limit();
        if limit == 0 {
            return Ok(self.admission(0, to_log));
        }
        let promising = self.promising();
        // Changed only under what is held here.
        let ceiling = self.ceiling(class);
        // Read before the charged bytes: a write landing between the two
        // counts twice, never not at all.
        let admitted = self.admitted();
        let charged = self.charged();
        // Each term is bounded by the bytes the endpoint can hold.
        let need = charged + admitted + bytes;
        if need > ceiling {
            drop(promising);
            metrics::counter!("coordinode_footprint_refusals_total").increment(1);
            // What the refusal was judged on, at the moment it was taken:
            // a later reading has moved with flushes and admissions.
            tracing::debug!(
                endpoint = %self.id,
                class = ?class,
                bytes,
                charged,
                admitted,
                ceiling,
                limit,
                "footprint refused a write"
            );
            self.note_refused(bytes, Some(class));
            return Err(StorageError::CapacityExhausted {
                endpoint_id: self.id.clone(),
                used_bytes: need - bytes,
                hard_limit_bytes: limit,
            });
        }
        #[cfg(test)]
        Self::run_hook(&self.on_admitting);
        self.admitted.fetch_add(bytes, Ordering::AcqRel);
        if to_log {
            self.log_promised.fetch_add(bytes, Ordering::AcqRel);
        }
        // Bounded by the bytes the endpoint can hold.
        self.note_since_refused(|refusal| refusal.admitted_since += bytes);
        Ok(self.admission(bytes, to_log))
    }

    /// See the field: what is held while a promise is judged against growth
    /// or growth against the promises.
    fn promising(&self) -> parking_lot::MutexGuard<'_, ()> {
        #[cfg(test)]
        if let Some(held) = self.promising.try_lock() {
            return held;
        }
        #[cfg(test)]
        Self::run_hook(&self.on_waiting);
        self.promising.lock()
    }

    /// Whether a write of `class` would find any room now: what is charged
    /// and admitted is below the ceiling the class may use. Always without a
    /// limit.
    pub fn has_room(&self, class: Admit) -> bool {
        self.admission_room(class) > 0
    }

    /// The refusal of a write that found no room.
    pub fn refusal(&self) -> StorageError {
        StorageError::CapacityExhausted {
            endpoint_id: self.id.clone(),
            used_bytes: self.committed(),
            hard_limit_bytes: self.limit(),
        }
    }

    /// An admission to a log holding nothing yet, for a caller that holds
    /// more or less as it goes ([`Admission::join`],
    /// [`Admission::give_back`]).
    pub(crate) fn nothing_admitted_to_log(&self) -> Admission {
        self.admission(0, true)
    }

    fn admission(&self, bytes: u64, to_log: bool) -> Admission {
        Admission {
            footprint: self.this.clone(),
            bytes,
            to_log,
        }
    }

    /// Charge `bytes` of growth, or refuse it when the charged total would
    /// pass the limit. Checked and charged in one step, so concurrent growth
    /// cannot pass the limit together. Growth inside a [`MaintenanceScope`]
    /// is held to [`Self::room`] instead: what admitted writes were let in
    /// for stays theirs. Growth on a thread [`LeavingRoomToOpen`] stops that
    /// much short of the limit, and all but the consensus's own short of what
    /// is kept for it and promised to its log.
    fn take(&self, bytes: u64) -> io::Result<()> {
        if self.pending.load(Ordering::Acquire) != 0 {
            // Admissions landing lower what is promised without giving
            // bytes back.
            self.follow_pending();
        }
        let mut limit = self.enforced_limit();
        if limit == 0 {
            self.charged.fetch_add(bytes, Ordering::AcqRel);
            return Ok(());
        }
        let maintenance = MAINTENANCE.get();
        let mut charged = self.charged.load(Ordering::Acquire);
        loop {
            // Held from here to the charge: a write admitted in between would
            // be let into the room this growth takes.
            let to_consensus = self.left_to_consensus();
            let promising = (maintenance || to_consensus > 0).then(|| self.promising());
            let promised = match &promising {
                None => 0,
                Some(_) if maintenance => self.admitted(),
                Some(_) => self.log_promised.load(Ordering::Acquire),
            };
            if promising.is_some() {
                // It may have fallen while this waited, and does not change
                // while this is held: the promises are judged by it.
                limit = self.enforced_limit();
            }
            // Read after the charged bytes: a manifest that grew publishes
            // the larger room before it gives back what it was charged ahead,
            // so bytes seen given back come with the room they leave.
            let left_to_open = self.left_to_open();
            // Bounded by the bytes the endpoint can hold.
            let next = charged + bytes;
            // No limit, once it is lifted meanwhile, refuses nothing.
            if limit != 0 && next + promised + left_to_open + to_consensus > limit {
                let now = self.charged.load(Ordering::Acquire);
                if now != charged {
                    // Bytes read before the room are not refused against it.
                    charged = now;
                    continue;
                }
                drop(promising);
                metrics::counter!("coordinode_footprint_growth_refusals_total").increment(1);
                // Bounded by the bytes the endpoint can hold.
                self.note_refused(bytes + left_to_open, maintenance.then_some(Admit::Recovery));
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    format!(
                        "endpoint {:?} footprint limit reached: {charged} charged, \
                         {promised} promised, {left_to_open} left for the next open, \
                         {to_consensus} left to the consensus, {bytes} more asked, \
                         limit {limit}",
                        self.id
                    ),
                ));
            }
            #[cfg(test)]
            Self::run_hook(&self.on_taking);
            match self.charged.compare_exchange_weak(
                charged,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                // The total may have come back to the bytes it was judged at
                // with a larger manifest among them: judged again then.
                Ok(_) if self.left_to_open() > left_to_open => {
                    // Giving back tells whoever watches the room.
                    drop(promising);
                    self.give(bytes);
                    charged = self.charged.load(Ordering::Acquire);
                }
                Ok(_) => {
                    // The limit may have fallen since it was read: judged
                    // again by the new one, past which this would take the
                    // room of writes let in. Pairs with the fence in
                    // `set_limit`.
                    fence(Ordering::SeqCst);
                    let now = self.enforced_limit();
                    if now == 0 || next <= now {
                        return Ok(());
                    }
                    drop(promising);
                    self.give(bytes);
                    limit = now;
                    charged = self.charged.load(Ordering::Acquire);
                }
                Err(now) => charged = now,
            }
        }
    }

    /// Run `hook` once, in the next growth that fits, between its check and
    /// its charge.
    #[cfg(test)]
    pub(crate) fn on_next_taking(&self, hook: impl FnOnce() + Send + 'static) {
        *self.on_taking.lock() = Some(Box::new(hook));
    }

    /// Run `hook` once, in the next admission that fits, between its check
    /// and its hold.
    #[cfg(test)]
    pub(crate) fn on_next_admitting(&self, hook: impl FnOnce() + Send + 'static) {
        *self.on_admitting.lock() = Some(Box::new(hook));
    }

    /// Run `hook` once, on the next thread that is about to wait for another
    /// one's admission or maintenance growth to be judged and held.
    #[cfg(test)]
    pub(crate) fn on_next_waiting(&self, hook: impl FnOnce() + Send + 'static) {
        *self.on_waiting.lock() = Some(Box::new(hook));
    }

    /// Run `hook` once, in the next look at what is committed, between its
    /// two reads.
    #[cfg(test)]
    pub(crate) fn on_next_counting(&self, hook: impl FnOnce() + Send + 'static) {
        *self.on_counting.lock() = Some(Box::new(hook));
    }

    /// The hook is taken out first: it may charge and admit itself.
    #[cfg(test)]
    fn run_hook(hook: &parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>) {
        let hook = hook.lock().take();
        if let Some(hook) = hook {
            hook();
        }
    }

    /// Record growth that already happened (the file system allocated past
    /// what was asked), unchecked.
    fn record(&self, bytes: u64) {
        self.charged.fetch_add(bytes, Ordering::AcqRel);
    }

    /// Give back `bytes` a file no longer takes.
    fn give(&self, bytes: u64) {
        // Ordered before the look at who waits, as `watch_room` orders the
        // other side.
        let before = self.charged.fetch_sub(bytes, Ordering::SeqCst);
        debug_assert!(
            before >= bytes,
            "a footprint gives back only what it charged"
        );
        self.follow_pending();
        if bytes > 0 {
            self.note_given_back(bytes);
            self.room_changed();
        }
    }

    /// Tell this thread's [`LackProbe`], if it runs one, that `room` was
    /// refused here: to growth held to the charged bytes alone, or to a write
    /// or growth held to what admitted writes leave `beside` them too.
    fn note_refused(&self, room: u64, beside: Option<Admit>) {
        if !matches!(PROBED.get(), Probed::Off) {
            PROBED.set(Probed::Refused(Refusal {
                endpoint: self.this.as_ptr().addr(),
                room,
                beside,
                admitted_since: 0,
            }));
        }
    }

    /// Change what this thread's [`LackProbe`] holds of a refusal here, if it
    /// was refused here.
    fn note_since_refused(&self, change: impl FnOnce(&mut Refusal)) {
        if let Probed::Refused(mut refusal) = PROBED.get()
            && refusal.endpoint == self.this.as_ptr().addr()
        {
            change(&mut refusal);
            PROBED.set(Probed::Refused(refusal));
        }
    }

    /// Tell this thread's [`LackProbe`], if one was refused here, that the
    /// work it follows gave `bytes` of files back since: its next run takes
    /// them anew.
    fn note_given_back(&self, bytes: u64) {
        // Bounded by the bytes the endpoint can hold.
        self.note_since_refused(|refusal| refusal.room += bytes);
    }

    /// Give back `bytes` an admitted write held. No file gave anything: only
    /// work held to what admitted writes leave has more room, and only it is
    /// told. Where a consensus room is kept every growth leaves a log its
    /// promises, so those given back are room for a flush as well.
    fn end_admission(&self, bytes: u64, to_log: bool) {
        // Ordered before the look at who waits, as in `give`.
        self.admitted.fetch_sub(bytes, Ordering::SeqCst);
        if to_log {
            self.log_promised.fetch_sub(bytes, Ordering::SeqCst);
            if self.consensus_room() > 0 {
                self.room_changed();
            }
        }
        self.note_since_refused(|refusal| {
            let since = refusal.admitted_since.min(bytes);
            refusal.admitted_since -= since;
            if refusal.beside.is_some() {
                // Bounded by the bytes the endpoint can hold.
                refusal.room += bytes - since;
            }
        });
        if let Some(squeeze) = self.squeeze.get() {
            squeeze.admission_ended();
        }
    }

    /// The charge of the file at `path`, made at none when the file is new.
    pub fn file(&self, path: &Path) -> Arc<FileCharge> {
        self.charge_of(&mut self.files.lock(), path)
    }

    /// [`Self::file`], the file table locked. A charge made here holds
    /// nothing yet, so it changes no manifest's size.
    fn charge_of(&self, files: &mut Files, path: &Path) -> Arc<FileCharge> {
        Arc::clone(
            files
                .charges
                .entry(path.to_path_buf())
                .or_insert_with(|| self.new_charge(0)),
        )
    }

    /// Record that the manifest file at `path` takes `bytes` now. Called
    /// before its charge settles to them, so growth checked meanwhile sees
    /// the room it is to leave no later than the bytes that settling gives
    /// back. A file no longer under that name changes nothing.
    pub(crate) fn manifest_takes(&self, path: &Path, bytes: u64) {
        let mut files = self.files.lock();
        if files.charges.contains_key(path) {
            files.manifests.set(path, bytes);
            self.publish_room_to_open(&files);
        }
    }

    /// Every name with its charge. What [`Self::charged`] holds beyond their
    /// sum belongs to files whose names are gone and an open handle keeps.
    #[cfg(test)]
    pub(crate) fn charges(&self) -> Vec<(PathBuf, u64)> {
        let mut charges: Vec<(PathBuf, u64)> = self
            .files
            .lock()
            .charges
            .iter()
            .map(|(path, charge)| (path.clone(), charge.bytes()))
            .collect();
        charges.sort_unstable();
        charges
    }

    fn new_charge(&self, bytes: u64) -> Arc<FileCharge> {
        Arc::new(FileCharge {
            footprint: self.this.clone(),
            bytes: AtomicU64::new(bytes),
        })
    }

    /// The name `path` is gone. Its bytes are given back once no other name
    /// and no open handle reaches the file.
    pub fn removed(&self, path: &Path) {
        let gone = {
            let mut files = self.files.lock();
            let gone = files.remove(path);
            self.publish_room_to_open(&files);
            gone
        };
        drop(gone);
    }

    /// Every name under `dir` is gone.
    pub fn removed_tree(&self, dir: &Path) {
        let gone: Vec<Arc<FileCharge>> = {
            let mut files = self.files.lock();
            let names: Vec<PathBuf> = files
                .charges
                .keys()
                .filter(|name| name.starts_with(dir))
                .cloned()
                .collect();
            let gone = names
                .into_iter()
                .filter_map(|name| files.remove(&name))
                .collect();
            self.publish_room_to_open(&files);
            gone
        };
        drop(gone);
    }

    /// A removal of the directory `dir` stopped partway: give back the files
    /// under it that are gone, and keep charging those still on disk or
    /// whose state cannot be read. The disk is read without the file table
    /// locked; a name charged again meanwhile keeps its new charge.
    pub fn removed_partly(&self, dir: &Path) {
        let under: Vec<(PathBuf, Arc<FileCharge>)> = self
            .files
            .lock()
            .charges
            .iter()
            .filter(|(name, _)| name.starts_with(dir))
            .map(|(name, charge)| (name.clone(), Arc::clone(charge)))
            .collect();
        #[cfg(test)]
        if let Some(hook) = self.on_checking.lock().as_mut() {
            hook();
        }
        let gone: Vec<(PathBuf, Arc<FileCharge>)> = under
            .into_iter()
            .filter(|(name, _)| {
                std::fs::symlink_metadata(name).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
            })
            .collect();
        let released: Vec<Arc<FileCharge>> = {
            let mut files = self.files.lock();
            let released = gone
                .into_iter()
                .filter_map(|(name, charge)| {
                    files
                        .charges
                        .get(&name)
                        .is_some_and(|now| Arc::ptr_eq(now, &charge))
                        .then(|| files.remove(&name))
                        .flatten()
                })
                .collect();
            self.publish_room_to_open(&files);
            released
        };
        drop(released);
    }

    /// Run `hook` in [`Self::removed_partly`] between reading the file table
    /// and reading the disk.
    #[cfg(test)]
    pub(crate) fn on_removed_partly_checking(&self, hook: impl FnMut() + Send + 'static) {
        *self.on_checking.lock() = Some(Box::new(hook));
    }

    /// The file `from` is now named `to`, replacing whatever `to` named.
    pub fn renamed(&self, from: &Path, to: &Path) {
        let replaced = {
            let mut files = self.files.lock();
            let replaced = match files.remove(from) {
                Some(charge) => files.insert(to, charge),
                None => files.remove(to),
            };
            self.publish_room_to_open(&files);
            replaced
        };
        drop(replaced);
    }

    /// `dst` is a second name of the file `src`: the same bytes, charged once.
    pub fn linked(&self, src: &Path, dst: &Path) {
        let replaced = {
            let mut files = self.files.lock();
            let charge = self.charge_of(&mut files, src);
            let replaced = files.insert(dst, charge);
            self.publish_room_to_open(&files);
            replaced
        };
        drop(replaced);
    }

    /// Charge every file already under the root with the space the file
    /// system allocated to it, each file once however many names it has.
    fn charge_existing(&self) -> io::Result<()> {
        let mut files = self.files.lock();
        let files = &mut *files;
        let mut seen = HashMap::new();
        let mut pending = vec![self.root.clone()];
        while let Some(dir) = pending.pop() {
            let entries = match std::fs::read_dir(&dir) {
                Ok(entries) => entries,
                // A root not created yet holds nothing.
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            for entry in entries {
                let path = entry?.path();
                let meta = match std::fs::symlink_metadata(&path) {
                    Ok(meta) => meta,
                    // Removed between the listing and the look.
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e),
                };
                if meta.is_dir() {
                    pending.push(path);
                    continue;
                }
                if !meta.is_file() {
                    continue;
                }
                let charged = || {
                    let bytes = allocated(&meta, self.unit);
                    self.record(bytes);
                    self.new_charge(bytes)
                };
                let charge = match file_id(&path, &meta) {
                    Ok(id) => Arc::clone(seen.entry(id).or_insert_with(charged)),
                    // Removed since the look.
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    // A file system that tells no files apart: each name is
                    // charged as a file, never less than the files take.
                    Err(_) => charged(),
                };
                files.insert(&path, charge);
            }
        }
        self.publish_room_to_open(files);
        Ok(())
    }
}

/// The device and inode of the file `meta` describes: the same for each of
/// its names.
#[cfg(unix)]
fn file_id(_: &Path, meta: &std::fs::Metadata) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Ok((meta.dev(), meta.ino()))
}

/// The volume and 128-bit id of the file at `path`: the same for each of its
/// names. The 64-bit index is not unique on ReFS (`GetFileInformationByHandle`),
/// so a file system without the wide one tells no files apart. The file is
/// open only while it is asked.
#[cfg(windows)]
fn file_id(path: &Path, _: &std::fs::Metadata) -> io::Result<file_id::FileId> {
    file_id::get_high_res_file_id(path)
}

/// Bytes the file system allocated to the file `meta` describes, for a file
/// written outside the engine's file system and measured after.
#[must_use]
pub fn allocated_bytes(meta: &std::fs::Metadata) -> u64 {
    allocated(meta, DEFAULT_UNIT)
}

/// Bytes the file system allocated to the file `meta` describes.
#[cfg(unix)]
fn allocated(meta: &std::fs::Metadata, _unit: u64) -> u64 {
    use std::os::unix::fs::MetadataExt;
    // st_blocks counts 512-byte units on every unix (POSIX <sys/stat.h>).
    meta.blocks() * 512
}

/// Bytes the file system allocated to the file `meta` describes: its length
/// in whole allocation units, where no block count is reported.
#[cfg(not(unix))]
fn allocated(meta: &std::fs::Metadata, unit: u64) -> u64 {
    meta.len().div_ceil(unit) * unit
}

/// The allocation unit of the file system holding `path`, or of the nearest
/// existing ancestor.
fn allocation_unit(path: &Path) -> u64 {
    let mut at = Some(path);
    while let Some(dir) = at {
        if let Ok(unit) = fs4::allocation_granularity(dir)
            && unit > 0
        {
            return unit;
        }
        at = dir.parent();
    }
    DEFAULT_UNIT
}

/// The least a file being appended to is charged past its length.
pub(crate) const MIN_AHEAD: u64 = 64 * 1024;

/// The most a file being appended to is charged past its length.
const MAX_AHEAD: u64 = 4 * 1024 * 1024;

/// Space a file system may allocate ahead of a writer appending to a file of
/// `len` bytes, beyond its length in whole units: as much as the file holds,
/// at least 64 KiB and at most 4 MiB. APFS was measured allocating a quarter
/// to a third past a journal segment's length, and rounding a 1.45 MB
/// compaction output up to 2 MiB, both kept after the file was closed; XFS
/// preallocates speculatively past the end of a growing file in proportion
/// to its size. The charge comes down to what the file system allocated when
/// the file is synced or closed.
#[must_use]
pub fn allocation_ahead(len: u64) -> u64 {
    len.clamp(MIN_AHEAD, MAX_AHEAD)
}

/// What the file system allocated to the file at `path` now, or `None` when
/// it cannot tell (a file system in memory, a file already gone).
#[must_use]
pub fn allocated_at(path: &Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| allocated_bytes(&meta))
}

/// What one file is charged: the space allocated to it, shared by its names
/// and its open handles, given back when the last of them goes.
pub struct FileCharge {
    footprint: Weak<Footprint>,
    bytes: AtomicU64,
}

impl std::fmt::Debug for FileCharge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileCharge")
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl FileCharge {
    /// The bytes charged to the file.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Acquire)
    }

    /// Charge the file up to `len` bytes of content before they are written,
    /// or refuse when the footprint has no room for them. A file already
    /// charged that far is not charged again.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::StorageFull`] when the limit would be passed.
    pub fn grow_to(&self, len: u64) -> io::Result<()> {
        let Some(footprint) = self.footprint.upgrade() else {
            return Ok(());
        };
        self.reserve(&footprint, footprint.allocation(len))
    }

    /// Charge a file being appended to up to `end` bytes of content and the
    /// space a file system may allocate past them ([`allocation_ahead`]),
    /// before the bytes are written. What the file system actually allocated
    /// settles the charge at the next [`Self::settle`].
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::StorageFull`] when the limit would be passed.
    pub fn grow_appending(&self, end: u64) -> io::Result<()> {
        let Some(footprint) = self.footprint.upgrade() else {
            return Ok(());
        };
        // Both bounded by what the endpoint can hold.
        self.reserve(
            &footprint,
            footprint.allocation(end) + allocation_ahead(end),
        )
    }

    /// [`Self::grow_appending`], refused as the endpoint's capacity being
    /// exhausted.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] when the limit would be passed.
    pub fn charge_appending(&self, end: u64) -> Result<(), StorageError> {
        self.grow_appending(end).map_err(|_| self.exhausted())
    }

    /// Charge the file `want` bytes in all, checked against the limit.
    fn reserve(&self, footprint: &Footprint, want: u64) -> io::Result<()> {
        let mut have = self.bytes();
        while want > have {
            footprint.take(want - have)?;
            match self
                .bytes
                .compare_exchange(have, want, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(now) => {
                    // Another handle charged the file meanwhile.
                    footprint.give(want - have);
                    have = now;
                }
            }
        }
        Ok(())
    }

    /// [`Self::grow_to`], refused as the endpoint's capacity being exhausted.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] when the limit would be passed.
    pub fn charge_to(&self, len: u64) -> Result<(), StorageError> {
        self.grow_to(len).map_err(|_| self.exhausted())
    }

    /// The refusal of growth on this file's endpoint.
    fn exhausted(&self) -> StorageError {
        match self.footprint.upgrade() {
            Some(footprint) => StorageError::CapacityExhausted {
                endpoint_id: footprint.id.clone(),
                used_bytes: footprint.charged(),
                hard_limit_bytes: footprint.limit(),
            },
            None => StorageError::Io("the footprint of a closed store".into()),
        }
    }

    /// Raise the charge to `allocated` when the file system reports the file
    /// takes more than it was charged: an allocation ahead of the writer past
    /// the allowance. Recorded, since it already happened; growth after it is
    /// checked against the footprint that counts it.
    pub fn observe(&self, allocated: u64) {
        let Some(footprint) = self.footprint.upgrade() else {
            return;
        };
        let mut have = self.bytes();
        while allocated > have {
            match self
                .bytes
                .compare_exchange(have, allocated, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    footprint.record(allocated - have);
                    return;
                }
                Err(now) => have = now,
            }
        }
    }

    /// Set the charge to `allocated`, what the file system reports the file
    /// takes now: after a truncation, a hole punched, or once a writer is done
    /// and what it was charged ahead is no longer needed. Growth recorded this
    /// way already happened.
    pub fn settle(&self, allocated: u64) {
        let Some(footprint) = self.footprint.upgrade() else {
            return;
        };
        let had = self.bytes.swap(allocated, Ordering::AcqRel);
        if allocated > had {
            footprint.record(allocated - had);
        } else {
            footprint.give(had - allocated);
        }
    }

    /// Set the charge to `len` bytes of content, the file's new length after
    /// a truncation.
    pub fn truncate_to(&self, len: u64) {
        let Some(footprint) = self.footprint.upgrade() else {
            return;
        };
        let want = footprint.allocation(len);
        if want < self.bytes() {
            self.settle(want);
        }
    }
}

impl Drop for FileCharge {
    fn drop(&mut self) {
        if let Some(footprint) = self.footprint.upgrade() {
            footprint.give(*self.bytes.get_mut());
        }
    }
}

/// An admitted write's hold on the footprint, given back when it drops.
#[must_use = "an admission holds its bytes until it drops"]
pub struct Admission {
    footprint: Weak<Footprint>,
    bytes: u64,
    /// Held for entries coming to a log.
    to_log: bool,
}

impl Admission {
    /// The bytes held.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Hold what `other`, an admission of the same endpoint, held too.
    pub(crate) fn join(&mut self, mut other: Admission) {
        debug_assert!(self.footprint.ptr_eq(&other.footprint) && self.to_log == other.to_log);
        self.bytes += std::mem::take(&mut other.bytes);
    }

    /// Give back `bytes` of those held.
    pub(crate) fn give_back(&mut self, bytes: u64) {
        debug_assert!(bytes <= self.bytes);
        self.bytes -= bytes;
        drop(Admission {
            footprint: self.footprint.clone(),
            bytes,
            to_log: self.to_log,
        });
    }
}

impl std::fmt::Debug for Admission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Admission")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        if let Some(footprint) = self.footprint.upgrade() {
            footprint.end_admission(self.bytes, self.to_log);
        }
    }
}

/// Bytes a mutation whose effects are decided at apply (a metadata command,
/// a derived index change, an operation record) is taken to write.
const DECIDED_MUTATION_BYTES: u64 = 1024;

/// Bytes each mutation adds past its key and value in the journal: framing,
/// sequence number and type.
const MUTATION_OVERHEAD: u64 = 64;

/// The room a client write is admitted for, bounded from above: its journal
/// entry.
#[must_use]
pub fn write_footprint(mutations: &[coordinode_core::txn::proposal::Mutation]) -> u64 {
    use coordinode_core::txn::proposal::Mutation;
    // Bounded by the bytes the mutations hold in memory: no overflow.
    let data: u64 = mutations
        .iter()
        .map(|mutation| match mutation {
            Mutation::Put { key, value, .. } => (key.len() + value.len()) as u64,
            Mutation::Delete { key, .. } => key.len() as u64,
            Mutation::Merge { key, operand, .. } => (key.len() + operand.len()) as u64,
            Mutation::RemoveRange { start, end, .. } => (start.len() + end.len()) as u64,
            Mutation::Command(_) | Mutation::Derive(_) | Mutation::Operation(_) => {
                DECIDED_MUTATION_BYTES
            }
            // Journaled with the unit; its encoded bytes are bounded by its
            // estimate.
            Mutation::Effects(effects) => effects.size_estimate() as u64,
            Mutation::Namespace(_) | Mutation::Actor(_) | Mutation::TableRow { .. } => {
                mutation.size_estimate() as u64
            }
        })
        .sum::<u64>();
    footprint_of(data, mutations.len())
}

/// The room `count` writes of `data` key and value bytes in all are admitted
/// for, bounded from above: their journal entries.
#[must_use]
pub fn footprint_of(data: u64, count: usize) -> u64 {
    // Bounded by the bytes the writes hold in memory: no overflow.
    data + count as u64 * MUTATION_OVERHEAD
}

/// A write's admissions on every capped endpoint, given back when it drops:
/// held across the journal append, by when what the write added is charged
/// to the journal. A write to a log that accounts for its coming writes
/// holds its share of that account on the log's endpoint instead
/// ([`crate::oplog::room`]).
#[derive(Debug, Default)]
#[must_use = "an admission holds its bytes until it drops"]
pub struct Admitted {
    /// Held for their drop, which gives the bytes back. Inline for the one
    /// or two capped endpoints a store has: a write allocates nothing here.
    held: smallvec::SmallVec<[Admission; 2]>,
    /// Held for its drop too.
    _log: Option<crate::oplog::room::LogHold>,
}

impl Admitted {
    /// The bytes held on each capped endpoint (the same on every one); `0`
    /// with no limit.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.held
            .iter()
            .map(|admission| admission.bytes)
            .max()
            .unwrap_or(0)
    }
}

/// The footprints of every endpoint with a hard limit, found by path.
#[derive(Debug, Default, Clone)]
pub struct Footprints {
    /// Deepest root first, so a path finds the endpoint that holds it.
    endpoints: Arc<Vec<Arc<Footprint>>>,
    /// Asks the flush monitor to flush every memtable holding data.
    squeeze: Arc<Squeeze>,
}

/// A request, raised by a write a hard limit refused, that the memtables be
/// flushed now rather than when their size or age makes them due: a flush
/// lets the journal segments it covers go, which hands room back. Whoever
/// met the limit raises it, so room comes back without that caller owning
/// a flush.
#[derive(Default)]
struct Squeeze {
    requested: AtomicBool,
    wake: parking_lot::RwLock<Option<Arc<coordinode_core::txn::wake::Wake>>>,
    /// The journal reclaimer's wake: a failed reclamation waits for room
    /// as a failed flush does, and may have no flush left to land for it.
    reclaim_wake: parking_lot::RwLock<Option<Arc<coordinode_core::txn::wake::Wake>>>,
    /// Told of every squeeze: see [`Footprints::on_squeeze`].
    heard: parking_lot::RwLock<Option<Box<dyn Fn() + Send + Sync>>>,
    /// A flush failed; the monitor is woken to try it again once room comes
    /// back on an endpoint or a limit changes, not before.
    stalled: AtomicBool,
    /// Flushes running now, whose failure must see a change of room that
    /// happened while they ran ([`FlushAttempt`]), and the [`RoomWatch`]es
    /// for what files give back.
    attempts: AtomicU32,
    /// Told of every change of room while they are held: see
    /// [`Footprints::watch_room`].
    watches: parking_lot::Mutex<Vec<(RoomInterest, Weak<ToldOfRoom>)>>,
    /// How many of the watches held are for admissions: the one load an
    /// admission that ends costs while there is none.
    watching_admissions: AtomicU32,
    /// Counts the changes of room seen while a flush ran or one was stalled.
    epoch: AtomicU64,
    /// Run when a flush failed, before it is registered as stalled.
    #[cfg(test)]
    on_failed: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
}

impl std::fmt::Debug for Squeeze {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Squeeze")
            .field("stalled", &self.stalled.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

std::thread_local! {
    /// Whether this thread runs a flush attempt ([`FlushAttempt`]): room its
    /// own output gives back is no reason to try it again.
    static ATTEMPTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// What the [`LackProbe`] of this thread saw.
    static PROBED: std::cell::Cell<Probed> = const { std::cell::Cell::new(Probed::Off) };
}

/// What a [`LackProbe`] has seen on its thread.
#[derive(Clone, Copy)]
enum Probed {
    /// No probe runs.
    Off,
    /// Nothing was refused, or the work got past what was.
    Clear,
    /// The endpoint at this address refused growth or a write last, and its
    /// room has to be this large for the same work to get past that point:
    /// the room of growth, or of a write of the class `beside`.
    Refused(Refusal),
}

/// What an endpoint refused the work a [`LackProbe`] follows.
#[derive(Clone, Copy)]
struct Refusal {
    endpoint: usize,
    room: u64,
    beside: Option<Admit>,
    /// What the work was admitted for after it and still holds, cleaning up:
    /// none of the room it held when it was refused.
    admitted_since: u64,
}

/// Follows the work of one thread to learn what room it lacked, if a lack of
/// room stops it ([`Footprints::probe_lack`]).
#[must_use = "a probe ends when it drops"]
pub struct LackProbe<'f> {
    footprints: &'f Footprints,
    /// The probe belongs to the thread it follows.
    _here: std::marker::PhantomData<*const ()>,
}

/// The room work that ran out of it lacked.
#[derive(Debug, Clone)]
pub enum Lack {
    /// An endpoint's limit: the same work gets past what it was refused once
    /// the endpoint has `need` bytes of room. What the work held when it was
    /// refused and gave back since is counted in, so its own cleanup never
    /// looks like room coming back.
    Endpoint {
        /// The endpoint that refused it.
        footprint: Arc<Footprint>,
        /// The bytes it needs.
        need: u64,
        /// `None` when only files take the room it needs. Otherwise admitted
        /// writes hold it too, and it is the room of a write of this class.
        beside: Option<Admit>,
    },
    /// The disk itself, which does not say how much was missing.
    Disk,
}

impl LackProbe<'_> {
    /// What the work lacked. Called once it failed and has cleaned up.
    pub fn found(self) -> Lack {
        let Probed::Refused(refusal) = PROBED.get() else {
            return Lack::Disk;
        };
        self.footprints
            .iter()
            .find(|footprint| Arc::as_ptr(footprint).addr() == refusal.endpoint)
            .map_or(Lack::Disk, |footprint| Lack::Endpoint {
                footprint: Arc::clone(footprint),
                need: refusal.room,
                beside: refusal.beside,
            })
    }
}

impl Drop for LackProbe<'_> {
    fn drop(&mut self) {
        PROBED.set(Probed::Off);
    }
}

/// What a [`RoomWatch`] is told of, besides every new reading of the disk's
/// free space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoomInterest {
    /// Files give bytes back and limits change.
    pub endpoints: bool,
    /// Admitted writes end: for work held to what they leave.
    pub admissions: bool,
}

impl RoomInterest {
    fn covers(self, change: RoomChange) -> bool {
        match change {
            RoomChange::Endpoint => self.endpoints,
            RoomChange::Admission => self.admissions,
            RoomChange::DiskRead => true,
        }
    }
}

/// How the room changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoomChange {
    /// A file gave bytes back or a limit changed.
    Endpoint,
    /// An admitted write gave back what it held. No file did, so growth has
    /// no more room than before; work held to what admitted writes leave has.
    Admission,
    /// The disk's free space was read anew.
    DiskRead,
}

impl Squeeze {
    /// Room came back or a limit changed: wake the monitor for a flush that
    /// failed, once. Nothing to do, two loads, while no flush runs or waits.
    /// An admission given back is not room for a flush, which is held to
    /// what is charged only ([`Footprint::take`]), and wakes nothing, but for
    /// a promise to a consensus log ([`Footprint::end_admission`]).
    fn room_changed(&self) {
        if ATTEMPTING.get()
            || (self.attempts.load(Ordering::SeqCst) == 0 && !self.stalled.load(Ordering::SeqCst))
        {
            return;
        }
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.stalled.swap(false, Ordering::SeqCst) {
            self.wake();
        }
        self.tell_watches(RoomChange::Endpoint);
    }

    /// An admitted write gave back what it held. One load while nobody waits
    /// for that.
    fn admission_ended(&self) {
        if self.watching_admissions.load(Ordering::SeqCst) != 0 {
            self.tell_watches(RoomChange::Admission);
        }
    }

    /// Tell every [`RoomWatch`] held now for `change` to look at the room
    /// again.
    fn tell_watches(&self, change: RoomChange) {
        for (interest, changed) in self.watches.lock().iter() {
            if interest.covers(change)
                && let Some(changed) = changed.upgrade()
            {
                changed();
            }
        }
    }

    /// Wake whatever failed for room: the flush monitor and the journal
    /// reclaimer. One that has nothing to retry goes back to sleep.
    fn wake(&self) {
        if let Some(wake) = self.wake.read().as_ref() {
            wake.notify();
        }
        if let Some(wake) = self.reclaim_wake.read().as_ref() {
            wake.notify();
        }
    }
}

/// Word of the changes of room it is for while it is held
/// ([`Footprints::watch_room`]).
#[must_use = "a watch is told of nothing once it drops"]
pub struct RoomWatch {
    squeeze: Arc<Squeeze>,
    interest: RoomInterest,
    changed: Arc<ToldOfRoom>,
}

/// What a [`RoomWatch`] runs on every change of room it is for.
type ToldOfRoom = dyn Fn() + Send + Sync;

impl Drop for RoomWatch {
    fn drop(&mut self) {
        let own = Arc::downgrade(&self.changed);
        self.squeeze
            .watches
            .lock()
            .retain(|(_, watch)| !watch.ptr_eq(&own));
        if self.interest.admissions {
            self.squeeze
                .watching_admissions
                .fetch_sub(1, Ordering::SeqCst);
        }
        if self.interest.endpoints {
            self.squeeze.attempts.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// One flush run under the footprints: started before the flush, so a
/// change of room while it runs is not lost if it then fails.
#[must_use = "an attempt ends when it fails or drops"]
pub(crate) struct FlushAttempt {
    squeeze: Option<Arc<Squeeze>>,
    /// The room changes counted when it started.
    started_at: u64,
    was: bool,
}

impl FlushAttempt {
    /// The flush failed. Called once whoever asks for flushes can see it is
    /// not queued: registers it as stalled, so the next change of room wakes
    /// the monitor, and wakes it at once if room changed while it ran.
    pub(crate) fn failed(mut self) {
        ATTEMPTING.set(self.was);
        let Some(squeeze) = self.squeeze.take() else {
            return;
        };
        #[cfg(test)]
        if let Some(hook) = squeeze.on_failed.lock().as_mut() {
            hook();
        }
        squeeze.stalled.store(true, Ordering::SeqCst);
        squeeze.attempts.fetch_sub(1, Ordering::SeqCst);
        if squeeze.epoch.load(Ordering::SeqCst) != self.started_at
            && squeeze.stalled.swap(false, Ordering::SeqCst)
        {
            squeeze.wake();
        }
    }
}

impl Drop for FlushAttempt {
    fn drop(&mut self) {
        if let Some(squeeze) = self.squeeze.take() {
            ATTEMPTING.set(self.was);
            squeeze.attempts.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Footprints {
    /// The footprints of `endpoints` that carry a hard limit, each charged
    /// with what its root already holds.
    ///
    /// # Errors
    ///
    /// A root cannot be listed.
    pub fn open(endpoints: &[EndpointConfig]) -> io::Result<Self> {
        let mut capped = Vec::new();
        for endpoint in endpoints {
            if endpoint.hard_limit_bytes > 0 {
                capped.push(Footprint::open(endpoint)?);
            }
        }
        capped.sort_by_key(|footprint| std::cmp::Reverse(footprint.root.components().count()));
        let squeeze: Arc<Squeeze> = Arc::default();
        for footprint in &capped {
            // Each footprint is new here: nothing set it before.
            drop(footprint.squeeze.set(Arc::clone(&squeeze)));
        }
        Ok(Self {
            endpoints: Arc::new(capped),
            squeeze,
        })
    }

    /// The flush monitor's wake, which a squeeze notifies.
    pub(crate) fn set_flush_wake(&self, wake: Arc<coordinode_core::txn::wake::Wake>) {
        *self.squeeze.wake.write() = Some(wake);
    }

    /// The journal reclaimer's wake, notified with the flush monitor's when
    /// room comes back after a failure.
    pub(crate) fn set_reclaim_wake(&self, wake: Arc<coordinode_core::txn::wake::Wake>) {
        *self.squeeze.reclaim_wake.write() = Some(wake);
    }

    /// Start a flush; see [`FlushAttempt`]. Without a hard limit nothing is
    /// tracked.
    pub(crate) fn flush_attempt(&self) -> FlushAttempt {
        if self.endpoints.is_empty() {
            return FlushAttempt {
                squeeze: None,
                started_at: 0,
                was: false,
            };
        }
        self.squeeze.attempts.fetch_add(1, Ordering::SeqCst);
        FlushAttempt {
            squeeze: Some(Arc::clone(&self.squeeze)),
            started_at: self.squeeze.epoch.load(Ordering::SeqCst),
            was: ATTEMPTING.replace(true),
        }
    }

    /// Call `changed` on every change of room `interest` names, and whenever
    /// the disk's free space was read, until the returned watch drops: for
    /// work that waits for more room than a flush does. It only passes the
    /// word on: it runs on the thread that gave the room back, and says
    /// nothing of how much there is. While no watch held is for admissions,
    /// it costs a write that ends one load.
    pub fn watch_room(
        &self,
        interest: RoomInterest,
        changed: impl Fn() + Send + Sync + 'static,
    ) -> RoomWatch {
        let changed: Arc<ToldOfRoom> = Arc::new(changed);
        self.squeeze
            .watches
            .lock()
            .push((interest, Arc::downgrade(&changed)));
        // Listed before it is counted: a change that sees the count finds it.
        if interest.endpoints {
            self.squeeze.attempts.fetch_add(1, Ordering::SeqCst);
        }
        if interest.admissions {
            self.squeeze
                .watching_admissions
                .fetch_add(1, Ordering::SeqCst);
        }
        // Whoever looks at the room from here on sees what a change that
        // missed the count gave back.
        core::sync::atomic::fence(Ordering::SeqCst);
        RoomWatch {
            squeeze: Arc::clone(&self.squeeze),
            interest,
            changed,
        }
    }

    /// The disk's free space was read anew: whoever watches the room looks.
    pub(crate) fn free_space_read(&self) {
        self.squeeze.tell_watches(RoomChange::DiskRead);
    }

    /// Follow the work this thread does until the probe is asked or drops,
    /// to learn what room it lacks if it runs out. One at a time on a thread.
    pub fn probe_lack(&self) -> LackProbe<'_> {
        PROBED.set(Probed::Clear);
        LackProbe {
            footprints: self,
            _here: std::marker::PhantomData,
        }
    }

    /// Work on this thread got past the refusal it met last: what stops it
    /// later is not that. For whoever made room itself and asked again.
    pub(crate) fn refusal_overcome(&self) {
        if matches!(PROBED.get(), Probed::Refused(_)) {
            PROBED.set(Probed::Clear);
        }
    }

    /// Room came back on this thread through work that is not a flush
    /// attempt's own cleanup: wake a flush waiting for it.
    pub(crate) fn room_given_back(&self) {
        if !self.endpoints.is_empty() {
            self.squeeze.room_changed();
        }
    }

    /// Whether a failed flush waits for room to come back.
    #[cfg(test)]
    pub(crate) fn flush_stalled(&self) -> bool {
        self.squeeze.stalled.load(Ordering::SeqCst)
    }

    /// Run `hook` when a flush failed, before it is registered as stalled.
    #[cfg(test)]
    pub(crate) fn on_flush_failed(&self, hook: impl FnMut() + Send + 'static) {
        *self.squeeze.on_failed.lock() = Some(Box::new(hook));
    }

    /// Ask for every memtable holding data to be flushed: a write met a hard
    /// limit, and the journal the memtables hold comes back once they are.
    pub fn squeeze(&self) {
        if self.endpoints.is_empty() {
            return;
        }
        self.squeeze.requested.store(true, Ordering::Release);
        if let Some(wake) = self.squeeze.wake.read().as_ref() {
            wake.notify();
        }
        if let Some(heard) = self.squeeze.heard.read().as_ref() {
            heard();
        }
    }

    /// Call `heard` on every squeeze, in place of whoever was called before:
    /// the owner of a consensus log, which gives back the part its tables
    /// hold. Called on the thread of the refused write, so it only passes
    /// the word on. Without a hard limit nothing is refused and it is never
    /// called.
    pub fn on_squeeze(&self, heard: impl Fn() + Send + Sync + 'static) {
        *self.squeeze.heard.write() = Some(Box::new(heard));
    }

    /// Whether a squeeze was asked for since the last call, clearing it.
    pub(crate) fn take_squeeze(&self) -> bool {
        self.squeeze.requested.swap(false, Ordering::AcqRel)
    }

    /// Whether any endpoint has a hard limit.
    pub fn is_empty(&self) -> bool {
        self.endpoints.is_empty()
    }

    /// The footprint of the endpoint holding `path`, if it has a hard limit.
    pub fn for_path(&self, path: &Path) -> Option<&Arc<Footprint>> {
        self.endpoints
            .iter()
            .find(|footprint| path.starts_with(&footprint.root))
    }

    /// The footprint of the endpoint `id`, if it has a hard limit.
    pub fn get(&self, id: &str) -> Option<&Arc<Footprint>> {
        self.endpoints.iter().find(|footprint| footprint.id == id)
    }

    /// Every footprint.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<Footprint>> {
        self.endpoints.iter()
    }

    /// Admit a write of about `bytes` on every capped endpoint it may grow:
    /// all of them, since its journal entry and its tables may land on any.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] from the first endpoint it does not
    /// fit on.
    pub fn admit(&self, bytes: u64, class: Admit) -> Result<Admitted, StorageError> {
        let admitted = self
            .endpoints
            .iter()
            .map(|footprint| footprint.admit(bytes, class))
            .collect::<Result<smallvec::SmallVec<_>, _>>()
            .map(|held| Admitted { held, _log: None });
        if admitted.is_err() {
            self.squeeze();
        }
        admitted
    }

    /// [`Self::admit`] for writes to the log `room` accounts for: its
    /// endpoint admits what the log grows by to hold `writes`, the others
    /// the write's own `bytes`. `cuts` as for [`LogRoom::reserve`].
    ///
    /// # Errors
    ///
    /// As [`Self::admit`].
    ///
    /// [`LogRoom::reserve`]: crate::oplog::LogRoom
    pub fn admit_to_log(
        &self,
        bytes: u64,
        class: Admit,
        room: &Arc<crate::oplog::LogRoom>,
        writes: &[(crate::oplog::LogWrite, u64)],
        cuts: bool,
    ) -> Result<Admitted, StorageError> {
        let admit = || {
            let held = self
                .endpoints
                .iter()
                .filter(|footprint| !Arc::ptr_eq(footprint, room.footprint()))
                .map(|footprint| footprint.admit(bytes, class))
                .collect::<Result<_, _>>()?;
            let log = room.reserve(writes, class, cuts)?;
            Ok(Admitted {
                held,
                _log: Some(log),
            })
        };
        let admitted = admit();
        if admitted.is_err() {
            self.squeeze();
        }
        admitted
    }

    /// Refuse a write of `class` that some endpoint's hard limit has no room
    /// for, asking for the flushes that give room back.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] for the first endpoint without
    /// room.
    pub fn has_room(&self, class: Admit) -> Result<(), StorageError> {
        let room = self.look_for_room(class);
        if room.is_err() {
            self.squeeze();
        }
        room
    }

    /// The answer of [`Self::has_room`] without asking for anything: for
    /// whoever refused no write now and only waits for room.
    ///
    /// # Errors
    ///
    /// As [`Self::has_room`].
    pub fn look_for_room(&self, class: Admit) -> Result<(), StorageError> {
        match self.endpoints.iter().find(|f| !f.has_room(class)) {
            Some(full) => Err(full.refusal()),
            None => Ok(()),
        }
    }

    /// The charge of the file at `path`, or `None` on an endpoint without a
    /// hard limit.
    pub fn file(&self, path: &Path) -> Option<Arc<FileCharge>> {
        self.for_path(path).map(|footprint| footprint.file(path))
    }

    /// The charge of a file without a name in the folder `dir` (a scratch
    /// file unlinked at creation), or `None` on an endpoint without a hard
    /// limit. Its bytes are given back when the charge drops, with the file.
    pub fn unnamed(&self, dir: &Path) -> Option<Arc<FileCharge>> {
        self.for_path(dir).map(|footprint| footprint.new_charge(0))
    }

    /// See [`Footprint::removed`].
    pub fn removed(&self, path: &Path) {
        if let Some(footprint) = self.for_path(path) {
            footprint.removed(path);
        }
    }

    /// See [`Footprint::removed_tree`]: on every endpoint, since `dir` may
    /// hold another endpoint's root.
    pub fn removed_tree(&self, dir: &Path) {
        for footprint in self.endpoints.iter() {
            if footprint.root.starts_with(dir) || dir.starts_with(&footprint.root) {
                footprint.removed_tree(dir);
            }
        }
    }

    /// See [`Footprint::removed_partly`].
    pub fn removed_partly(&self, dir: &Path) {
        for footprint in self.endpoints.iter() {
            if footprint.root.starts_with(dir) || dir.starts_with(&footprint.root) {
                footprint.removed_partly(dir);
            }
        }
    }

    /// See [`Footprint::renamed`]. A move across endpoints gives the bytes
    /// back on one and charges them on the other.
    ///
    /// # Errors
    ///
    /// The destination endpoint has no room for the file.
    pub fn renamed(&self, from: &Path, to: &Path) -> io::Result<()> {
        match (self.for_path(from), self.for_path(to)) {
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {
                a.renamed(from, to);
                Ok(())
            }
            (source, target) => {
                let bytes = source.map_or(0, |a| a.file(from).bytes());
                if let Some(b) = target {
                    b.removed(to);
                    b.file(to).grow_to(bytes)?;
                }
                if let Some(a) = source {
                    a.removed(from);
                }
                Ok(())
            }
        }
    }

    /// See [`Footprint::linked`].
    ///
    /// # Errors
    ///
    /// A link across endpoints is a copy there, refused without room.
    pub fn linked(&self, src: &Path, dst: &Path) -> io::Result<()> {
        match (self.for_path(src), self.for_path(dst)) {
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {
                a.linked(src, dst);
                Ok(())
            }
            (source, Some(b)) => {
                let bytes = source.map_or(0, |a| a.file(src).bytes());
                b.file(dst).grow_to(bytes)
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

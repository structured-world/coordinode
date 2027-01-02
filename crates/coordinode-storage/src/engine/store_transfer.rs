//! A copy of the whole store for another member, made from pinned versions of
//! its trees.
//!
//! [`Deployment::pin_store`] pins every replicated tree (each partition but
//! the node-local Raft one, and every `STORAGE COLUMNAR` table) while no Raft
//! entry applies, and returns a [`StoreTransfer`]: a byte stream of known
//! length that reads the pinned files in place as it is consumed. Nothing is
//! copied, linked or synced to take it, so its cost does not grow with the
//! store, and the files stay unchanged until the transfer drops.
//!
//! [`receive_store`] reads such a stream into a directory, rebuilds each tree
//! there from its files and its memtable contents, and leaves a store that
//! is read with [`ReceivedStore::read`]. Installing it into a live store is the
//! receiver's business; the engine's own install reads it as rows.
//!
//! The stream, all integers little-endian:
//!
//! ```text
//! [magic "CNST"][version u8]
//! [tree_count u32]
//! tree*:
//!   [name: u16 len + UTF-8]            "<partition>" or "tables/<table id>"
//!   [position: u8 flag (+ next u64, payload u32 len + bytes)]
//!   [layout: u32 len + bytes]
//!   [file_count u32]
//!   file*: [kind u8][id u64][attestation: u8 flag (+ u32 len + bytes)][len u64][bytes]
//!   [entry_count u64]
//!   entry*: [key u32 len + bytes][value u32 len + bytes][seqno u64][value type u8]
//!   [range_tombstone_count u32]
//!   tombstone*: [start u32 len + bytes][end u32 len + bytes][seqno u64]
//! [inventory: u8 flag (+ u32 len + bytes)]
//! [checksum u64: xxh3 of every byte before it]
//! ```
//!
//! A tree's position is present only for a partition installed from a peer
//! further along the Raft log than the applies: it holds every entry below
//! that position, not only the ones the transfer's own position names.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::namespace::NamespaceState;
use lsm_tree::{AbstractTree, PinnedEntry, PinnedFile, PinnedRangeTombstone, PinnedVersion};
use xxhash_rust::xxh3::Xxh3;

use crate::engine::config::StorageConfig;
use crate::engine::core::{
    ColumnarTable, Deployment, RaftApplyState, RaftPosition, RowsCopy, StorageEngine,
};
use crate::engine::coverage::{Domain, TreeCoverage};
use crate::engine::local_journal::{CopiedBound, RECORDING, copied_bound};
use crate::engine::open_sets::SetTrees;
use crate::engine::partition::Partition;
use crate::engine::scope::{NAMESPACES_DIR, NamespaceId, Scope, TreeId};
use crate::error::{StorageError, StorageResult};

/// What a transfer stream starts with.
const MAGIC: [u8; 4] = *b"CNST";
/// The stream's shape after its magic; a receiver refuses any other.
const VERSION: u8 = 1;
use crate::engine::scope::{TABLES_DIR, table_file_name, table_of_file_name};
/// The name prefix of a `STORAGE COLUMNAR` table's tree within its
/// namespace.
const TABLE_PREFIX: &str = "tables/";
/// How long a checkpoint of a store no Raft log orders waits for the commits
/// below its cut to land before it is refused as not ready: they are
/// already applying, and a commit takes milliseconds, not seconds.
pub(crate) const CHECKPOINT_CUT_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Which folder of its tree a pinned file belongs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileKind {
    Table,
    Blob,
    Dictionary,
}

impl FileKind {
    fn tag(self) -> u8 {
        match self {
            Self::Table => 0,
            Self::Blob => 1,
            Self::Dictionary => 2,
        }
    }

    fn from_tag(tag: u8) -> StorageResult<Self> {
        match tag {
            0 => Ok(Self::Table),
            1 => Ok(Self::Blob),
            2 => Ok(Self::Dictionary),
            other => Err(malformed(format!("file kind {other}"))),
        }
    }

    /// The folder `Config::restore_pinned` expects the file in.
    fn folder(self) -> &'static str {
        match self {
            Self::Table => "tables",
            Self::Blob => "blobs",
            Self::Dictionary => "dicts",
        }
    }
}

/// Which tree of the store a pin is of.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TreeName {
    Partition(TreeId),
    /// A `STORAGE COLUMNAR` table of a namespace, by its id.
    Table(NamespaceId, String),
}

impl TreeName {
    fn encode(&self) -> String {
        match self {
            Self::Partition(tree) => tree.name(),
            Self::Table(ns, id) => {
                let table = table_file_name(id);
                format!("{NAMESPACES_DIR}/{}/{TABLE_PREFIX}{table}", ns.dir_name())
            }
        }
    }

    /// The tree a received name stands for: a partition or a table named
    /// with its set, so a stream naming bare partitions or tables, made
    /// before trees had sets, is refused before anything is written. The
    /// node-local consensus log never travels. A table is named as its
    /// directory is, one path component: the stream decides where its files
    /// land.
    fn decode(name: &str) -> StorageResult<Self> {
        let table = name
            .strip_prefix(NAMESPACES_DIR)
            .and_then(|rest| rest.strip_prefix('/'))
            .and_then(|rest| rest.split_once('/'))
            .and_then(|(ns, rest)| Some((NamespaceId::from_dir_name(ns)?, rest)))
            .and_then(|(ns, rest)| Some((ns, rest.strip_prefix(TABLE_PREFIX)?)));
        if let Some((ns, table)) = table {
            return table_of_file_name(table)
                .map(|id| Self::Table(ns, id))
                .ok_or_else(|| malformed(format!("table name {name:?}")));
        }
        TreeId::parse(name)
            .filter(|tree| tree.part != Partition::Raft)
            .map(Self::Partition)
            .ok_or_else(|| malformed(format!("tree name {name:?}")))
    }

    /// Where the tree lies in a directory laid out as a checkpoint.
    fn dir(&self, root: &Path) -> PathBuf {
        match self {
            Self::Partition(tree) => root.join(tree.dir()),
            Self::Table(ns, id) => root
                .join(Scope::Namespace(*ns).dir())
                .join(TABLES_DIR)
                .join(table_file_name(id)),
        }
    }
}

/// Which trees a pin of the store takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PinScope {
    /// The replicated store another member installs: the node-local Raft
    /// partition stays behind.
    Replicated,
    /// Every tree, the Raft partition included: this store's own checkpoint.
    /// Each table's tree is held open with its pin, so a drop of the table
    /// waits until the pin's files are captured.
    Whole,
}

/// One pinned tree of a transfer.
struct PinnedTree {
    name: TreeName,
    /// Where the tree stands when it is past the transfer's position.
    position: Option<RaftPosition>,
    pin: PinnedVersion,
    /// A table's tree held open under [`PinScope::Whole`]: its drop removes
    /// the folder the pinned files lie in, and waits for this handle.
    _held: Option<lsm_tree::AnyTree>,
}

impl PinnedTree {
    fn files(&self) -> impl Iterator<Item = (FileKind, &PinnedFile)> {
        let pin = &self.pin;
        pin.tables()
            .iter()
            .map(|f| (FileKind::Table, f))
            .chain(pin.blob_files().iter().map(|f| (FileKind::Blob, f)))
            .chain(pin.dictionaries().iter().map(|f| (FileKind::Dictionary, f)))
    }
}

/// The sets of the live namespaces, held open.
type LiveSets = std::collections::BTreeMap<NamespaceId, Arc<SetTrees>>;

/// The trees of a store pinned at one cut.
struct PinnedStore {
    trees: Vec<PinnedTree>,
    /// The sealed inventory of the index copies, for a transfer.
    inventory: Option<Vec<u8>>,
    /// What a checkpoint's own [`RECORDING`] tree holds beside what was
    /// pinned of it ([`copied_bound`]); `None` for a transfer, and on a store
    /// whose member-local journal took nothing or that keeps none.
    local: Option<CopiedBound>,
    /// The deployment a checkpoint's trees record; `None` for a transfer,
    /// which names its own.
    deployment: Option<coordinode_core::group::DeploymentId>,
    /// The sets the trees belong to, held as long as the pins: a pin keeps
    /// its tree's directory taken, so a namespace closed for being idle
    /// meanwhile could not open again before the copy is done.
    sets: Vec<Arc<SetTrees>>,
}

/// The namespaces the catalog in `records` holds live below `at`.
fn live_in(
    records: &lsm_tree::AnyTree,
    at: lsm_tree::SeqNo,
) -> StorageResult<impl Iterator<Item = NamespaceId> + use<>> {
    let catalog = crate::engine::core::namespace_open::catalog_at(records, at)?;
    Ok(catalog
        .into_iter()
        .filter(|(_, record)| record.state == NamespaceState::Live)
        .map(|(id, _)| id))
}

/// Every `STORAGE COLUMNAR` table's tree in `sets`, with its namespace and
/// its id; none without columnar support.
fn table_trees<'a>(
    sets: impl IntoIterator<Item = &'a Arc<SetTrees>>,
) -> Vec<(NamespaceId, String, lsm_tree::AnyTree)> {
    #[cfg(feature = "columnar")]
    return sets
        .into_iter()
        .filter_map(|set| match (set.scope(), set.columnar()) {
            (Scope::Namespace(namespace), Some(registry)) => Some((namespace, registry)),
            _ => None,
        })
        .flat_map(|(namespace, registry)| {
            registry
                .table_ids()
                .into_iter()
                .filter_map(move |table| registry.get(&table).map(|tree| (namespace, table, tree)))
        })
        .collect();
    #[cfg(not(feature = "columnar"))]
    {
        drop(sets);
        Vec::new()
    }
}

/// Whether a copy begun at `started` may look again after a namespace was
/// created between the opening of the live sets and the cut.
///
/// # Errors
///
/// [`StorageError::CutNotReady`] once it did so for [`CHECKPOINT_CUT_WAIT`].
fn retry_changed_catalog(started: std::time::Instant) -> StorageResult<()> {
    if started.elapsed() < CHECKPOINT_CUT_WAIT {
        return Ok(());
    }
    Err(StorageError::CutNotReady {
        reason: "namespaces are created faster than their trees are opened for the copy".into(),
    })
}

/// One piece of the stream, in order.
enum Part {
    /// Bytes encoded when the transfer was taken.
    Bytes(Vec<u8>),
    /// A pinned file, `len` bytes, read when reached.
    File { tree: usize, file: usize, len: u64 },
    /// A tree's memtable entries, `len` bytes once encoded, encoded when
    /// reached: they are held once, by the pin, until then.
    Entries { tree: usize, len: u64 },
    /// The checksum of everything before it.
    Checksum,
}

/// What the stream is handing out now.
enum Cursor {
    Buffer {
        bytes: Vec<u8>,
        at: usize,
        hashed: bool,
    },
    File {
        file: Box<dyn lsm_tree::fs::FsFile>,
        left: u64,
    },
}

/// The whole replicated store, pinned, as one byte stream of
/// [`Self::len`] bytes; see the [module docs](self) for its shape.
///
/// The pinned files stay on disk unchanged, whatever flushes and compactions
/// do meanwhile, until this drops. Reads block on file I/O.
pub struct StoreTransfer {
    trees: Vec<PinnedTree>,
    parts: Vec<Part>,
    next_part: usize,
    cursor: Option<Cursor>,
    /// Boxed: its state is most of the transfer's size, which moves around
    /// with the snapshot that holds it.
    hasher: Box<Xxh3>,
    len: u64,
    /// See [`PinnedStore::sets`]; declared after the pins it outlives.
    _sets: Vec<Arc<SetTrees>>,
}

impl std::fmt::Debug for StoreTransfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreTransfer")
            .field("trees", &self.trees.len())
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl StoreTransfer {
    fn new(pinned: PinnedStore) -> StorageResult<Self> {
        let PinnedStore {
            trees,
            inventory,
            // A transfer has neither: the receiver keeps its own journal, and
            // its records name the deployment.
            local: _,
            deployment: _,
            sets,
        } = pinned;
        let mut parts = Vec::new();
        let mut head = Vec::new();
        head.extend_from_slice(&MAGIC);
        head.push(VERSION);
        put_u32(&mut head, trees.len())?;
        for (t, tree) in trees.iter().enumerate() {
            let name = tree.name.encode();
            put_u16(&mut head, name.len())?;
            head.extend_from_slice(name.as_bytes());
            match &tree.position {
                Some(position) => {
                    head.push(1);
                    head.extend_from_slice(&position.next.to_le_bytes());
                    put_bytes(&mut head, &position.payload)?;
                }
                None => head.push(0),
            }
            put_bytes(&mut head, &tree.pin.layout()?)?;
            let files: Vec<(FileKind, &PinnedFile)> = tree.files().collect();
            put_u32(&mut head, files.len())?;
            for (f, (kind, file)) in files.into_iter().enumerate() {
                head.push(kind.tag());
                head.extend_from_slice(&file.id().to_le_bytes());
                match file.heal_attestation()? {
                    Some(path) => {
                        head.push(1);
                        put_bytes(&mut head, &read_whole(file, &path)?)?;
                    }
                    None => head.push(0),
                }
                let len = file.file_size()?;
                head.extend_from_slice(&len.to_le_bytes());
                parts.push(Part::Bytes(std::mem::take(&mut head)));
                parts.push(Part::File {
                    tree: t,
                    file: f,
                    len,
                });
            }
            let len = entries_len(tree.pin.memtable_entries())?;
            parts.push(Part::Bytes(std::mem::take(&mut head)));
            parts.push(Part::Entries { tree: t, len });
            let tombstones = tree.pin.memtable_range_tombstones();
            put_u32(&mut head, tombstones.len())?;
            for tombstone in &tombstones {
                put_bytes(&mut head, &tombstone.start)?;
                put_bytes(&mut head, &tombstone.end)?;
                head.extend_from_slice(&tombstone.seqno.to_le_bytes());
            }
        }
        match &inventory {
            Some(bytes) => {
                head.push(1);
                put_bytes(&mut head, bytes)?;
            }
            None => head.push(0),
        }
        parts.push(Part::Bytes(head));
        parts.push(Part::Checksum);

        let len = parts
            .iter()
            .map(|part| match part {
                Part::Bytes(bytes) => bytes.len() as u64,
                Part::File { len, .. } | Part::Entries { len, .. } => *len,
                Part::Checksum => 8,
            })
            .sum();
        Ok(Self {
            trees,
            parts,
            next_part: 0,
            cursor: None,
            hasher: Box::new(Xxh3::new()),
            len,
            _sets: sets,
        })
    }

    /// The stream's length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the stream is empty; it never is, it carries at least its
    /// header and checksum.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Start the next part of the stream; `false` once there is none.
    fn advance(&mut self) -> io::Result<bool> {
        let Some(part) = self.parts.get_mut(self.next_part) else {
            return Ok(false);
        };
        self.next_part += 1;
        self.cursor = Some(match part {
            Part::Bytes(bytes) => Cursor::Buffer {
                bytes: std::mem::take(bytes),
                at: 0,
                hashed: true,
            },
            Part::File { tree, file, len } => {
                let pinned = self
                    .trees
                    .get(*tree)
                    .and_then(|t| t.files().nth(*file))
                    .map(|(_, f)| f)
                    .ok_or_else(|| io::Error::other("a transfer part names no pinned file"))?;
                Cursor::File {
                    file: pinned.open().map_err(io::Error::other)?,
                    left: *len,
                }
            }
            Part::Entries { tree, len } => {
                let pin = &self
                    .trees
                    .get(*tree)
                    .ok_or_else(|| io::Error::other("a transfer part names no pinned tree"))?
                    .pin;
                let bytes = encode_entries(pin.memtable_entries(), *len)?;
                if bytes.len() as u64 != *len {
                    return Err(io::Error::other(
                        "a pinned memtable changed between its sizing and its encoding",
                    ));
                }
                Cursor::Buffer {
                    bytes,
                    at: 0,
                    hashed: true,
                }
            }
            Part::Checksum => Cursor::Buffer {
                bytes: self.hasher.digest().to_le_bytes().to_vec(),
                at: 0,
                hashed: false,
            },
        });
        Ok(true)
    }
}

impl Read for StoreTransfer {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            match &mut self.cursor {
                Some(Cursor::Buffer { bytes, at, hashed }) if *at < bytes.len() => {
                    let n = buf.len().min(bytes.len() - *at);
                    let chunk = &bytes[*at..*at + n];
                    buf[..n].copy_from_slice(chunk);
                    if *hashed {
                        self.hasher.update(chunk);
                    }
                    *at += n;
                    return Ok(n);
                }
                Some(Cursor::File { file, left }) if *left > 0 => {
                    // Below `buf.len()` whenever it is the smaller, so a usize.
                    let want = if *left < buf.len() as u64 {
                        *left as usize
                    } else {
                        buf.len()
                    };
                    let n = file.read(&mut buf[..want])?;
                    if n == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "a pinned file is shorter than when it was pinned",
                        ));
                    }
                    self.hasher.update(&buf[..n]);
                    *left -= n as u64;
                    return Ok(n);
                }
                _ => {
                    if !self.advance()? {
                        return Ok(0);
                    }
                }
            }
        }
    }
}

impl Deployment {
    /// Pin the whole replicated store for a transfer to another member:
    /// every partition but the node-local Raft one, and every `STORAGE
    /// COLUMNAR` table, with the inventory of its index copies.
    ///
    /// On a store a Raft state machine runs over, the trees are pinned with
    /// the applies paused, so they hold exactly the applied entries, and a
    /// partition installed from a peer further along carries its own
    /// position. Call it where the caller knows the applies' position (the
    /// state machine, between two applies). A namespace closed for being idle
    /// is opened first, which reads its files and may repair a tree: a state
    /// machine waiting for the pin applies nothing meanwhile. The pins
    /// themselves flush nothing.
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] while a tree or a table is under repair
    /// or owed one: a copy would hand on its loss as whole. It can be asked
    /// for again. Otherwise a tree, a coverage record or the index inventory
    /// cannot be read, or a header field exceeds the stream's limits.
    pub fn pin_store(&self) -> StorageResult<StoreTransfer> {
        let started = std::time::Instant::now();
        loop {
            let held = self.hold_live_sets()?;
            if let Some(pinned) = self.pin_fenced(PinScope::Replicated, &held)? {
                return StoreTransfer::new(pinned);
            }
            retry_changed_catalog(started)?;
        }
    }

    /// Open every live namespace's set that is closed and hold each: a set
    /// held is not closed for being idle, so the trees a copy is made of are
    /// the ones held here whatever the idle passes do meanwhile. Done before
    /// the applies pause or a flush lock is taken, since an open reads files,
    /// may repair a tree and waits for one still closing.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read or a namespace's trees cannot be opened.
    fn hold_live_sets(&self) -> StorageResult<LiveSets> {
        let mut held = LiveSets::new();
        for (namespace, _) in self.live_namespaces()? {
            match self.namespace_set(namespace) {
                Ok(set) => {
                    held.insert(namespace, set);
                }
                // Dropped since the catalog was read.
                Err(StorageError::UnknownNamespace { .. }) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(held)
    }

    /// The system set and the set of every namespace the catalog holds live
    /// below `at`, taken from `held`; `None` when one of them is not there.
    fn sets_at(
        &self,
        held: &LiveSets,
        at: lsm_tree::SeqNo,
    ) -> StorageResult<Option<Vec<Arc<SetTrees>>>> {
        let mut sets = vec![Arc::clone(self.coordinator().sets().system())];
        for namespace in live_in(self.system_tree(Partition::Deployment)?, at)? {
            let Some(set) = held.get(&namespace) else {
                return Ok(None);
            };
            sets.push(Arc::clone(set));
        }
        Ok(Some(sets))
    }

    /// [`Self::pin_trees`] of `scope`, with the applies paused when a Raft
    /// state machine runs over the store. `None` when a namespace live by then
    /// is not in `held`.
    ///
    /// A pause of the applies does not stop this member's own records, so a
    /// checkpoint also holds back their appends while it pins, and has its
    /// copy record the index it was taken at. That record's seqno is drawn
    /// after the pins, so it hides any base they hold; the checkpoint's
    /// position stays what the pins say. A transfer leaves the records out.
    fn pin_fenced(&self, scope: PinScope, held: &LiveSets) -> StorageResult<Option<PinnedStore>> {
        let pin = |applies: Option<&RaftApplyState>| {
            let Some(sets) = self.sets_at(held, lsm_tree::SeqNo::MAX)? else {
                return Ok(None);
            };
            // A transfer says it holds every applied entry. Asked with the
            // applies paused: no repair installs its result meanwhile. A
            // checkpoint has asked while it holds the set of trees alone.
            if scope == PinScope::Replicated {
                self.refuse_while_repairing()?;
            }
            let mut pinned = match self.local_journal() {
                Some(local) if scope == PinScope::Whole => {
                    local.at_cut(CHECKPOINT_CUT_WAIT, |next| {
                        let mut pinned = self.pin_trees(applies, scope, sets)?;
                        pinned.local = copied_bound(next, self.next_seqno());
                        Ok(pinned)
                    })?
                }
                _ => self.pin_trees(applies, scope, sets),
            }?;
            if scope == PinScope::Whole {
                // The log's applies alone bind a store in a group.
                pinned.deployment = crate::engine::metadata::bound_deployment(self)?;
            }
            Ok(Some(pinned))
        };
        match self.raft_fence() {
            Some(fence) => {
                let mut pinned = None;
                fence.with_applies_paused(&mut |applies, _| {
                    pinned = Some(pin(Some(applies))?);
                    Ok(())
                })?;
                pinned.ok_or_else(|| {
                    StorageError::InvalidConfig("the Raft apply fence never ran the pin".into())
                })
            }
            None => pin(None),
        }
    }

    /// Pin every tree at one cut of a store no Raft log orders: a commit is
    /// in the pinned trees whole or not at all. The trees are pinned in
    /// turn, so a commit landing between two pins would be in one tree and
    /// not the other. So the cut is a timestamp `bound` drawn from the clock
    /// every commit takes its own from: each commit and direct write below it
    /// is waited for until it has landed in every tree it writes (each
    /// registers before it draws its timestamp), and each one at or above it
    /// is left out of the copy. The caller has the set of trees alone, so no
    /// operation that changes the trees outside one commit (a table's rows,
    /// its creation or drop, a repair) is under way: each finished before,
    /// below `bound`, or starts after the pins.
    ///
    /// A write at or above `bound` is in no pinned table file: no tree is
    /// flushed from the moment `bound` is drawn until it is pinned (its
    /// flush lock is held), a table flushed before held only earlier writes,
    /// and a compaction only rewrites what tables already hold. So it is
    /// only in the pinned memtables, which the copy is built from below
    /// `bound`. Returns the trees and `bound`, or `None` when a namespace
    /// live below it is not in `held`: its flushes were not held back.
    ///
    /// With a member's own journal, `bound` is drawn while none of its
    /// entries is appended or applying. An entry draws its seqno under the
    /// same lock, so the ones below the index read there lie below `bound`
    /// and every later one above it; so does a base covering a later one,
    /// written at a seqno drawn after that entry applied.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] when a write below the cut is still in
    /// flight after [`CHECKPOINT_CUT_WAIT`]; a tree cannot be read.
    fn pin_at_cut(&self, held: &LiveSets) -> StorageResult<Option<(PinnedStore, u64)>> {
        let sets = || std::iter::once(self.coordinator().sets().system()).chain(held.values());
        let tables = table_trees(sets());
        let _no_flush: Vec<_> = sets()
            .flat_map(|set| set.iter())
            .map(|(_, tree)| tree.get_flush_lock())
            .chain(tables.iter().map(|(_, _, tree)| tree.get_flush_lock()))
            .collect();
        // The copy's own record takes `bound` as its seqno: nothing else is
        // written at it.
        let (local, bound) = match self.local_journal() {
            Some(local) => local.at_cut(CHECKPOINT_CUT_WAIT, |next| {
                let bound = self.next_seqno();
                (copied_bound(next, bound), bound)
            })?,
            None => (None, self.next_seqno()),
        };
        let below = bound
            .checked_sub(1)
            .ok_or_else(|| StorageError::Io("the commit clock drew 0".into()))?;
        self.pending_commits()
            .await_complete_at(below, CHECKPOINT_CUT_WAIT)
            .map_err(|ts| StorageError::CutNotReady {
                reason: format!("a commit at {ts} below the checkpoint is in flight"),
            })?;
        let Some(sets) = self.sets_at(held, bound)? else {
            return Ok(None);
        };
        let mut pinned = self.pin_trees(None, PinScope::Whole, sets)?;
        pinned.local = local;
        // At the cut, as the copy holds it: one founded since is left out.
        pinned.deployment = crate::engine::metadata::bound_deployment_at(self, bound)?;
        Ok(Some((pinned, bound)))
    }

    /// Pin the trees of `scope` in `sets`, their tables' included, with the
    /// applies at `applies` when a Raft state machine runs, and for a
    /// transfer take the sealed index inventory.
    fn pin_trees(
        &self,
        applies: Option<&RaftApplyState>,
        scope: PinScope,
        sets: Vec<Arc<SetTrees>>,
    ) -> StorageResult<PinnedStore> {
        let mut trees = Vec::new();
        for (id, tree) in sets.iter().flat_map(|set| set.iter()) {
            let part = id.part;
            if part == Partition::Raft && scope == PinScope::Replicated {
                continue;
            }
            // A checkpoint's trees carry their own coverage: a position
            // travels only with a transfer to another member.
            let position = match applies {
                Some(applies)
                    if scope == PinScope::Replicated && applies.floor(id) > applies.next() =>
                {
                    TreeCoverage::read(tree, Domain::Raft)?
                        .base()
                        .map(|(next, payload)| RaftPosition {
                            next,
                            payload: payload.to_vec(),
                        })
                }
                _ => None,
            };
            trees.push(PinnedTree {
                name: TreeName::Partition(id),
                position,
                pin: tree.pin(),
                _held: None,
            });
            #[cfg(test)]
            if let Some(hook) = self.on_tree_pinned.lock().as_mut() {
                hook(part);
            }
        }
        for (namespace, table_id, tree) in table_trees(&sets) {
            // Ahead of the applies after a restart that found it flushed
            // further than the other trees.
            let position = match applies {
                Some(applies) if scope == PinScope::Replicated => {
                    TreeCoverage::read(&tree, Domain::Raft)?
                        .base()
                        .filter(|(next, _)| *next > applies.next())
                        .map(|(next, payload)| RaftPosition {
                            next,
                            payload: payload.to_vec(),
                        })
                }
                _ => None,
            };
            trees.push(PinnedTree {
                name: TreeName::Table(namespace, table_id),
                position,
                pin: tree.pin(),
                _held: (scope == PinScope::Whole).then_some(tree),
            });
        }
        let mut pinned = PinnedStore {
            trees,
            inventory: None,
            local: None,
            deployment: None,
            sets,
        };
        if scope == PinScope::Whole {
            return Ok(pinned);
        }
        // Taken while nothing applies, as the trees are, and sealed at once:
        // the receiver keeps the evidence of what this member proved. An
        // inventory names the copies of one namespace's index, the one the
        // receiver serves: with several namespaces none is sent, and the
        // receiver checks every copy before it serves.
        let namespace = match self.sole_namespace() {
            Ok(namespace) => namespace,
            Err(StorageError::NoNamespace { .. } | StorageError::SeveralNamespaces { .. }) => {
                return Ok(pinned);
            }
            Err(e) => return Err(e),
        };
        let store = self.engine(namespace)?;
        if let Some(captured) = store.capture_index_inventory()? {
            pinned.inventory = store.seal_index_inventory(&captured)?;
        }
        Ok(pinned)
    }

    /// Build every tree of the store in `target`, as it is now, from pinned
    /// versions: no tree is flushed and nothing is written under the store's
    /// own endpoints for it. A pinned file is hard-linked into `target` (copied
    /// where a link cannot be made), each tree's memtable contents are written
    /// there, and the pins are released once every tree stands. On a store a
    /// Raft state machine runs over, the trees are pinned with the applies
    /// paused; otherwise at one cut every commit is in whole or not at all
    /// ([`Self::pin_at_cut`]), and a journal copied beside the trees replays
    /// the commits past it.
    ///
    /// This member's own journal is not copied: the copy's trees hold every
    /// entry of it below the cut, and the copy, never the store, records so.
    ///
    /// With the trees pinned, and the set of trees still held, it reads where
    /// the journal under `journal` ends and returns it: the copy of the
    /// journal stops there, so no operation that starts after the pins
    /// reaches the copy through the journal, while every commit the pins hold
    /// or cover was journalled before it. With it comes the deployment the
    /// pins record.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] when a commit below the cut does not
    /// land in time; a tree cannot be read, a file cannot be linked or
    /// copied, or a tree cannot be rebuilt in `target`.
    pub(crate) fn checkpoint_pinned(
        &self,
        target: &Path,
        journal: Option<&Path>,
        summary: &mut crate::engine::core::CheckpointSummary,
    ) -> StorageResult<crate::engine::core::CapturedState> {
        // Held alone until every tree is pinned: no table's rows, creation or
        // drop and no repair is half done in what the pins hold. The copy is
        // built from the pins after it is released.
        let busy = || StorageError::TreeSetBusy {
            operation: "checkpoint",
            waited_ms: u64::try_from(CHECKPOINT_CUT_WAIT.as_millis()).unwrap_or(u64::MAX),
        };
        let started = std::time::Instant::now();
        let (alone, mut pinned, bound) = loop {
            // Before the set of trees is held: opening one takes no turn from
            // the operations that change it.
            let held = self.hold_live_sets()?;
            let alone = self
                .tree_set_gate()
                .exclusive(CHECKPOINT_CUT_WAIT)
                .ok_or_else(busy)?;
            self.refuse_while_repairing()?;
            let cut = match self.raft_fence() {
                Some(_) => self
                    .pin_fenced(PinScope::Whole, &held)?
                    .map(|pinned| (pinned, None)),
                None => self
                    .pin_at_cut(&held)?
                    .map(|(pinned, bound)| (pinned, Some(bound))),
            };
            if let Some((pinned, bound)) = cut {
                break (alone, pinned, bound);
            }
            drop(alone);
            retry_changed_catalog(started)?;
        };
        let mut local = pinned.local.take();
        let trees = &pinned.trees;
        if bound.is_some() {
            self.check_catalog(trees)?;
        }
        let end = journal.map(|src| self.journal_end(src)).transpose()?;
        drop(alone);
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_trees_pinned.lock().as_mut() {
            hook();
        }
        for tree in trees {
            let added = if tree.name == TreeName::Partition(RECORDING) {
                local.take()
            } else {
                None
            };
            summary.total_bytes += self.materialize(tree, target, bound, added)?;
            let held = bound.map_or(tree.pin.seqno(), |bound| tree.pin.seqno().min(bound));
            summary.max_seqno = summary.max_seqno.max(held);
            if matches!(tree.name, TreeName::Partition(_)) {
                summary.partitions += 1;
            }
        }
        Ok(crate::engine::core::CapturedState {
            journal_end: end,
            deployment: pinned.deployment,
        })
    }

    /// Refuse a capture while a repair has not installed its result: its
    /// tree may be cleared or only partly filled, whether the repair is
    /// running or stopped short (its intent is still on disk). So may one the
    /// store's open salvaged with a loss, but for the consensus log's own,
    /// whose records have a second copy.
    fn refuse_while_repairing(&self) -> StorageResult<()> {
        let not_ready = |what: String| StorageError::CutNotReady {
            reason: format!("the repair of {what} has not installed its result"),
        };
        if let Some(repair) = self
            .owed_open_repairs()
            .iter()
            .find(|repair| repair.tree.part != Partition::Raft)
        {
            return Err(not_ready(format!("the {} tree", repair.tree)));
        }
        if let Some((namespace, table)) = self.lossy_tables().first() {
            return Err(not_ready(format!("table {table} of {namespace}")));
        }
        if let Some(id) = self.any_under_repair() {
            return Err(not_ready(format!("the {id} tree")));
        }
        if let Some(id) = self.pending_rebuilds()?.first() {
            return Err(not_ready(format!("the {id} tree")));
        }
        if let Some((namespace, table)) = self.pending_table_rebuilds()?.first() {
            return Err(not_ready(format!("table {table} of {namespace}")));
        }
        Ok(())
    }

    /// Refuse a capture whose table trees disagree with the tables the
    /// catalog declares, when the catalog is named
    /// ([`Deployment::set_catalog_inventory`](crate::engine::core::Deployment::set_catalog_inventory)).
    /// Read with the set of trees
    /// held, so no creation or drop is under way: a disagreement is one a
    /// failed creation or drop left in the store, and a copy of it would open
    /// as a table without its rows or rows without their table.
    fn check_catalog(&self, trees: &[PinnedTree]) -> StorageResult<()> {
        let Some(catalog) = self.catalog_inventory() else {
            return Ok(());
        };
        // Each namespace's catalog declares its own tables.
        for (namespace, _) in self.live_namespaces()? {
            let engine = self.engine(namespace)?;
            let tables = catalog.columnar_tables(&engine)?;
            #[cfg(feature = "columnar")]
            let declared = tables
                .iter()
                .map(|table| engine.table_tree_id(table))
                .collect::<StorageResult<std::collections::BTreeSet<String>>>()?;
            #[cfg(not(feature = "columnar"))]
            let declared: std::collections::BTreeSet<String> = tables.into_iter().collect();
            let pinned: std::collections::BTreeSet<String> = trees
                .iter()
                .filter_map(|tree| match &tree.name {
                    TreeName::Table(of, id) if *of == namespace => Some(id.clone()),
                    TreeName::Table(..) | TreeName::Partition(_) => None,
                })
                .collect();
            if declared != pinned {
                return Err(StorageError::CatalogMismatch {
                    namespace,
                    declared_only: declared.difference(&pinned).cloned().collect(),
                    trees_only: pinned.difference(&declared).cloned().collect(),
                });
            }
        }
        Ok(())
    }

    /// Lay `tree`'s pinned files into its folder under `root` and rebuild it
    /// there with its memtable contents, those below `bound` when one is
    /// given, and with `added`, a record only the copy holds. Returns the
    /// bytes copied: none for files hard-linked.
    fn materialize(
        &self,
        tree: &PinnedTree,
        root: &Path,
        bound: Option<u64>,
        added: Option<CopiedBound>,
    ) -> StorageResult<u64> {
        let dir = tree.name.dir(root);
        let mut copied = 0;
        for (kind, file) in tree.files() {
            let folder = dir.join(kind.folder());
            self.tree_fs()
                .create_dir_all(&folder)
                .map_err(|e| StorageError::Io(format!("create {folder:?}: {e}")))?;
            let dst = folder.join(file.id().to_string());
            copied += self.link_or_copy(file.path(), &dst, || file.open())?;
            if let Some(attestation) = file.heal_attestation()? {
                let mut name = dst.clone().into_os_string();
                name.push(".heal-attest");
                let open = || {
                    self.tree_fs()
                        .open(&attestation, &lsm_tree::fs::FsOpenOptions::new().read(true))
                        .map_err(lsm_tree::Error::from)
                };
                copied += self.link_or_copy(&attestation, &PathBuf::from(name), open)?;
            }
        }
        let seqno = lsm_tree::SharedSequenceNumberGenerator::from(
            lsm_tree::SequenceNumberCounter::default(),
        );
        let config = match &tree.name {
            TreeName::Partition(tree) => StorageConfig::single_directory(root)
                .with_fs(std::sync::Arc::clone(self.tree_fs()))
                .to_tree_config(*tree, seqno),
            TreeName::Table(..) => {
                lsm_tree::Config::new_with_generators(&dir, seqno.clone(), seqno)
                    .with_shared_fs(std::sync::Arc::clone(self.tree_fs()))
            }
        };
        // A checkpoint is a base other code reads file by file: no empty
        // table file created ahead lies beside its tables.
        let config = config.table_file_pool(0);
        // The engine error as it is, so a rebuild refused for room stays a
        // refusal for room.
        let below = |seqno: u64| bound.is_none_or(|bound| seqno < bound);
        let (added, removed) = added.unzip();
        let rebuilt = config.restore_pinned(
            &tree.pin.layout()?,
            tree.pin
                .memtable_entries()
                .filter(|entry| below(entry.seqno))
                .chain(added),
            tree.pin
                .memtable_range_tombstones()
                .into_iter()
                .filter(|tombstone| below(tombstone.seqno))
                .chain(removed),
        )?;
        // Closed before the checkpoint is opened as a store of its own.
        drop(rebuilt);
        Ok(copied)
    }

    /// Hard-link `src` as `dst`, or where a link cannot be made (another
    /// volume, a file system without links) copy it through `open` and sync
    /// the copy. Returns the bytes copied.
    fn link_or_copy(
        &self,
        src: &Path,
        dst: &Path,
        open: impl FnOnce() -> lsm_tree::Result<Box<dyn lsm_tree::fs::FsFile>>,
    ) -> StorageResult<u64> {
        use lsm_tree::io::ErrorKind;
        // Kept as the engine error it is: a copy refused for room stays a
        // refusal for room.
        let failed = |e: lsm_tree::io::Error| StorageError::from(lsm_tree::Error::Io(e));
        let fs = self.tree_fs();
        match fs.hard_link(src, dst) {
            Ok(()) => return Ok(0),
            Err(e) if matches!(e.kind(), ErrorKind::CrossesDevices | ErrorKind::Unsupported) => {}
            Err(e) => return Err(failed(e)),
        }
        let mut from = open()?;
        let mut to = fs
            .open(
                dst,
                &lsm_tree::fs::FsOpenOptions::new()
                    .write(true)
                    .create_new(true),
            )
            .map_err(failed)?;
        let copied = io::copy(&mut from, &mut to).map_err(|e| failed(e.into()))?;
        to.flush().map_err(|e| failed(e.into()))?;
        to.sync_all_with(self.tree_sync()).map_err(failed)?;
        Ok(copied)
    }
}

/// A store received with [`receive_store`]: a directory read through
/// [`Self::read`], removed when this drops.
#[derive(Debug)]
pub struct ReceivedStore {
    dir: PathBuf,
    /// How its trees are built and opened. Boxed: the store is moved about
    /// by value, the configuration read twice.
    config: Box<StorageConfig>,
    inventory: Option<Vec<u8>>,
    positions: Vec<(TreeId, RaftPosition)>,
    /// As `positions`, of the columnar tables.
    table_positions: Vec<(NamespaceId, String, RaftPosition)>,
    /// The bytes installing each partition's tree is taken to write at most:
    /// what was received of it, until [`Self::measure_rows`] finds less.
    sizes: Vec<(TreeId, u64)>,
    /// Whether [`Self::measure_rows`] ran.
    measured: bool,
    /// The bytes received of the columnar tables.
    tables: u64,
}

impl ReceivedStore {
    /// The bytes installing each partition's tree is taken to write.
    #[must_use]
    pub fn sizes(&self) -> &[(TreeId, u64)] {
        &self.sizes
    }

    /// The bytes received of the columnar tables.
    #[must_use]
    pub fn table_bytes(&self) -> u64 {
        self.tables
    }

    /// Lower [`Self::sizes`] to the rows an install writes: a tree received
    /// also holds the versions they replaced, which it does not. Reads every
    /// row, once however often it is called, so it is asked only when what
    /// was received does not fit.
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// The received store cannot be opened or read.
    pub fn measure_rows(&mut self) -> StorageResult<()> {
        if self.measured {
            return Ok(());
        }
        let source = Deployment::open_read_base(&self.config)?;
        for (tree, size) in &mut self.sizes {
            let engine = match tree.scope {
                Scope::System => source.member_engine(),
                Scope::Namespace(namespace) => source.engine(namespace)?,
            };
            *size = (*size).min(engine.replicated_bytes(tree.part)?);
        }
        self.measured = true;
        Ok(())
    }

    /// Open the received trees to read what an install takes from them.
    ///
    /// The store itself is never handed out: its files are not synced, so a
    /// checkpoint taken of it, or a file linked out of it, would be kept
    /// without ever having been made durable.
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// The errors of [`Deployment::open`].
    pub fn read(&self) -> StorageResult<ReceivedRows<'_>> {
        let deployment = Deployment::open_read_base(&self.config)?;
        Ok(ReceivedRows {
            records: deployment.member_engine(),
            deployment,
            store: core::marker::PhantomData,
        })
    }

    /// The sender's inventory of the index copies the store carries; `None`
    /// leaves every copy unknown to the receiver.
    #[must_use]
    pub fn index_inventory(&self) -> Option<&[u8]> {
        self.inventory.as_deref()
    }

    /// The trees that stand past the transfer's position, each with its own.
    #[must_use]
    pub fn positions(&self) -> &[(TreeId, RaftPosition)] {
        &self.positions
    }

    /// The columnar tables that stand past the transfer's position, by
    /// namespace and tree id, each with its own.
    #[must_use]
    pub fn table_positions(&self) -> &[(NamespaceId, String, RaftPosition)] {
        &self.table_positions
    }

    /// Where the columnar table with the tree `id` of `namespace` stands,
    /// when that is past the transfer's position.
    #[must_use]
    pub fn table_position(&self, namespace: NamespaceId, id: &str) -> Option<&RaftPosition> {
        self.table_positions
            .iter()
            .find(|(of, table, _)| *of == namespace && table == id)
            .map(|(_, _, position)| position)
    }
}

impl Drop for ReceivedStore {
    fn drop(&mut self) {
        remove_quietly(&self.dir);
    }
}

/// What an install reads of a [`ReceivedStore`], which it keeps from being
/// removed meanwhile.
pub struct ReceivedRows<'a> {
    /// Reads the deployment's records, which no namespace holds.
    records: StorageEngine,
    deployment: std::sync::Arc<Deployment>,
    store: core::marker::PhantomData<&'a ReceivedStore>,
}

impl ReceivedRows<'_> {
    /// The live namespaces of the received catalog.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn live_namespaces(&self) -> StorageResult<Vec<(NamespaceId, String)>> {
        self.deployment.live_namespaces()
    }

    /// The deployment the received history belongs to, if it names one.
    ///
    /// # Errors
    ///
    /// The record cannot be read.
    pub fn history_domain(&self) -> StorageResult<Option<coordinode_core::group::DeploymentId>> {
        crate::engine::metadata::bound_deployment(&self.deployment)
    }

    /// The replicated rows of the deployment's own partitions, for an install
    /// to read as it writes them.
    #[must_use]
    pub fn records(&self) -> RowsCopy<'_> {
        RowsCopy::of_store(&self.records)
    }

    /// The rows of `namespace`.
    ///
    /// # Errors
    ///
    /// The namespace is not one of the received store.
    pub fn namespace(&self, namespace: NamespaceId) -> StorageResult<ReceivedNamespace<'_>> {
        Ok(ReceivedNamespace {
            engine: self.deployment.engine(namespace)?,
            rows: core::marker::PhantomData,
        })
    }
}

/// One namespace of a [`ReceivedRows`].
pub struct ReceivedNamespace<'a> {
    engine: StorageEngine,
    rows: core::marker::PhantomData<&'a ()>,
}

impl ReceivedNamespace<'_> {
    /// Which namespace this is.
    #[must_use]
    pub fn id(&self) -> NamespaceId {
        self.engine.namespace()
    }

    /// The replicated rows of the namespace's partitions, for an install to
    /// read as it writes them, values as they are stored.
    #[must_use]
    pub fn rows(&self) -> RowsCopy<'_> {
        RowsCopy::of_store(&self.engine)
    }

    /// The records that bind field names to ids, by id and by name, as a
    /// reader of the store sees them: without what the engine stores beside a
    /// value, which [`Self::rows`] keeps. The rest of the schema is not read.
    ///
    /// # Errors
    ///
    /// The schema cannot be read.
    pub fn field_dictionary(&self) -> StorageResult<Vec<(Vec<u8>, bytes::Bytes)>> {
        use coordinode_core::graph::intern::{FIELD_ID_KEY_PREFIX, FIELD_NAME_KEY_PREFIX};
        let at = self.engine.snapshot();
        let scan = |prefix| {
            self.engine
                .snapshot_prefix_scan(&at, Partition::Schema, prefix)
        };
        let mut records = scan(FIELD_ID_KEY_PREFIX)?;
        records.extend(scan(FIELD_NAME_KEY_PREFIX)?);
        Ok(records)
    }

    /// Whether the namespace holds versions of nodes since replaced.
    ///
    /// # Errors
    ///
    /// The history cannot be read.
    pub fn holds_history(&self) -> StorageResult<bool> {
        let mut history = self.engine.prefix_scan(Partition::NodeHistory, &[])?;
        Ok(history.next().is_some())
    }

    /// The `STORAGE COLUMNAR` tables with their rows.
    ///
    /// # Errors
    ///
    /// A table cannot be read.
    pub fn columnar_tables(&self) -> StorageResult<Vec<ColumnarTable>> {
        self.engine.columnar_tables_at(self.engine.snapshot())
    }
}

/// The buffer the files of a received store are written and read through.
/// `io::copy` empties a buffer with less than 8 KiB left before it copies
/// into it, so one of the default 8 KiB would hold nothing back.
const RECEIVE_BUFFER: usize = 128 << 10;

/// One tree read from the stream, its files already in place.
struct ReceivedTree {
    name: TreeName,
    position: Option<RaftPosition>,
    layout: Vec<u8>,
    /// Where its memtable entries wait for the stream's checksum; `None`
    /// when it has none.
    entries: Option<PathBuf>,
    tombstones: Vec<PinnedRangeTombstone>,
    /// The bytes of its files and entries.
    bytes: u64,
}

/// Read a [`StoreTransfer`] stream from `reader` into `dir`, which must not
/// exist, and rebuild every tree it carries there. The stream's checksum is
/// verified before any tree is rebuilt, and the reader must end right after
/// it. A failure removes `dir`. Nothing in `dir` is synced: it is a source to
/// read while the receiver lives, never a store to keep.
///
/// `given_up` is asked before each tree is rebuilt: nobody waits for the
/// store any more once it says so. While the stream is read it is the reader
/// that ends the receive, by an error.
///
/// Blocks; call it off the async runtime.
///
/// # Errors
///
/// `dir` exists or cannot be written, the stream is malformed, truncated or
/// fails its checksum, a tree cannot be rebuilt from it, a tree of a
/// namespace its catalog holds live or of a table it declares is missing, or
/// the receive was given up.
pub fn receive_store(
    reader: &mut impl Read,
    dir: &Path,
    given_up: impl Fn() -> bool,
) -> StorageResult<ReceivedStore> {
    let fs = crate::engine::core::default_filesystem();
    receive_store_on(fs, reader, dir, given_up)
}

/// [`receive_store`], the trees built and opened on `fs`.
fn receive_store_on(
    fs: std::sync::Arc<dyn lsm_tree::fs::Fs>,
    reader: &mut impl Read,
    dir: &Path,
    given_up: impl Fn() -> bool,
) -> StorageResult<ReceivedStore> {
    crate::engine::core::claim_checkpoint_dir(dir)?;
    let mut received = ReceivedStore {
        dir: dir.to_path_buf(),
        // Removed with its receiver and cleared at the next open after a
        // crash: the install that reads it makes its rows durable.
        config: Box::new(Deployment::read_base_config(dir).disposable_on(fs)),
        inventory: None,
        positions: Vec::new(),
        table_positions: Vec::new(),
        sizes: Vec::new(),
        measured: false,
        tables: 0,
    };
    let mut hashing = HashingReader {
        inner: reader,
        hasher: Xxh3::new(),
    };
    let (trees, names) = read_trees(&mut hashing, dir)?;
    received.inventory = match read_u8(&mut hashing)? {
        0 => None,
        1 => Some(read_bytes(&mut hashing)?),
        other => return Err(malformed(format!("inventory flag {other}"))),
    };
    let actual = hashing.hasher.digest();
    let mut checksum = [0u8; 8];
    hashing
        .inner
        .read_exact(&mut checksum)
        .map_err(read_error)?;
    if u64::from_le_bytes(checksum) != actual {
        return Err(malformed("checksum mismatch".into()));
    }
    if hashing.inner.read(&mut [0u8; 1]).map_err(read_error)? != 0 {
        return Err(malformed("bytes past the checksum".into()));
    }

    let mut live = Vec::new();
    for tree in trees {
        if given_up() {
            return Err(StorageError::Io(
                "the receive of a store was given up".into(),
            ));
        }
        if let Some(position) = &tree.position {
            let position = position.clone();
            match &tree.name {
                TreeName::Partition(id) => received.positions.push((*id, position)),
                TreeName::Table(namespace, id) => {
                    let table = (*namespace, id.clone(), position);
                    received.table_positions.push(table);
                }
            }
        }
        match &tree.name {
            TreeName::Partition(id) => received.sizes.push((*id, tree.bytes)),
            // Bounded by the bytes on this disk: no overflow.
            TreeName::Table(..) => received.tables += tree.bytes,
        }
        let name = tree.name.clone();
        let rebuilt = restore_tree(&received.config, tree)?;
        match name {
            TreeName::Partition(id) if id == TreeId::system(Partition::Deployment) => {
                live.extend(live_in(&rebuilt, lsm_tree::SeqNo::MAX)?);
            }
            #[cfg(feature = "columnar")]
            TreeName::Partition(TreeId {
                scope: Scope::Namespace(namespace),
                part: Partition::Schema,
            }) => check_tables(&names, namespace, &rebuilt)?,
            _ => {}
        }
    }
    check_complete(&names, &live)?;
    // A received store is measured by the engine that opens it; the transfer
    // writes beside the member's store unheld by its footprint. What a peer
    // sent is not judged here: the open of the received store reads its
    // layout before anything installs it.
    crate::format::write_disposable_marker(dir, crate::format::MarkerLayout::Unverified)?;
    Ok(received)
}

/// Refuse a transfer without the tree of every replicated partition of the
/// deployment and of each namespace in `live`, the ones its own catalog holds
/// live. The checksum says only that the stream is the one sent: an open of
/// the received store would make an absent tree empty, and an install would
/// replace the member's rows with none. A tree sent empty is a tree sent.
fn check_complete(received: &ReceivedNames, live: &[NamespaceId]) -> StorageResult<()> {
    let scopes = std::iter::once(Scope::System).chain(live.iter().map(|&id| Scope::Namespace(id)));
    for scope in scopes {
        for part in scope.partitions().filter(|&part| part != Partition::Raft) {
            let tree = TreeName::Partition(TreeId { scope, part });
            if !received.contains(&tree) {
                return Err(malformed(format!("tree {} is missing", tree.encode())));
            }
        }
    }
    Ok(())
}

/// Refuse a transfer without the tree of a table that `schema`, the received
/// Schema tree of `namespace`, declares: an install makes the member's tables
/// exactly the ones sent, so it would drop that table with its rows. The tree
/// of an earlier table of the name does not stand for it. A tree no table is
/// declared for is what a drop cut short left, and no error.
#[cfg(feature = "columnar")]
fn check_tables(
    received: &ReceivedNames,
    namespace: NamespaceId,
    schema: &lsm_tree::AnyTree,
) -> StorageResult<()> {
    let missing = crate::engine::table_trees::first_table_without_tree(schema, |tree| {
        received.contains(&TreeName::Table(namespace, tree))
    })?;
    match missing {
        Some((table, _)) => Err(malformed(format!(
            "the tree of table {table} of {namespace} is missing"
        ))),
        None => Ok(()),
    }
}

/// The names of the trees a stream carries, each once.
type ReceivedNames = std::collections::BTreeSet<TreeName>;

/// Read every tree of the stream, writing its files into place under `dir`,
/// and return the trees with their names.
fn read_trees(
    reader: &mut impl Read,
    dir: &Path,
) -> StorageResult<(Vec<ReceivedTree>, ReceivedNames)> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(read_error)?;
    if magic != MAGIC {
        return Err(malformed("not a store transfer".into()));
    }
    let version = read_u8(reader)?;
    if version != VERSION {
        return Err(malformed(format!("version {version}")));
    }
    let count = read_u32(reader)?;
    let mut trees: Vec<ReceivedTree> = Vec::new();
    let mut names = ReceivedNames::new();
    for _ in 0..count {
        let name = String::from_utf8(read_short(reader)?)
            .map_err(|_| malformed("a tree name is not UTF-8".into()))?;
        let name = TreeName::decode(&name)?;
        if !names.insert(name.clone()) {
            return Err(malformed(format!("tree {} twice", name.encode())));
        }
        let position = match read_u8(reader)? {
            0 => None,
            1 => Some(RaftPosition {
                next: read_u64(reader)?,
                payload: read_bytes(reader)?,
            }),
            other => return Err(malformed(format!("position flag {other}"))),
        };
        let layout = read_bytes(reader)?;
        let root = name.dir(dir);
        // Bounded by what the disk and the memory took: no overflow.
        let mut bytes = 0u64;
        for _ in 0..read_u32(reader)? {
            let kind = FileKind::from_tag(read_u8(reader)?)?;
            let id = read_u64(reader)?;
            let folder = root.join(kind.folder());
            std::fs::create_dir_all(&folder)
                .map_err(|e| StorageError::Io(format!("create {folder:?}: {e}")))?;
            let path = folder.join(id.to_string());
            match read_u8(reader)? {
                0 => {}
                1 => {
                    let attestation = read_bytes(reader)?;
                    let mut name = path.clone().into_os_string();
                    name.push(".heal-attest");
                    write_new(&PathBuf::from(name), &mut attestation.as_slice(), None)?;
                }
                other => return Err(malformed(format!("attestation flag {other}"))),
            }
            let len = read_u64(reader)?;
            write_new(&path, reader, Some(len))?;
            bytes += len;
        }
        // Beside the trees' folders, whose names hold no dot.
        let entries = dir.join(format!("memtable.{}", trees.len()));
        let entry_bytes = store_entries(reader, &entries)?;
        bytes += entry_bytes.unwrap_or(0);
        let entries = entry_bytes.map(|_| entries);
        let mut tombstones = Vec::new();
        for _ in 0..read_u32(reader)? {
            tombstones.push(PinnedRangeTombstone {
                start: read_bytes(reader)?.into(),
                end: read_bytes(reader)?.into(),
                seqno: read_u64(reader)?,
            });
        }
        trees.push(ReceivedTree {
            name,
            position,
            layout,
            entries,
            tombstones,
            bytes,
        });
    }
    Ok((trees, names))
}

/// Copy the entries of one tree, as the stream encodes them, into a new file
/// at `path`: the memtables of a whole store are not held in memory until its
/// checksum is read. Returns the bytes of their keys and values, or `None`,
/// with no file made, when the tree has no entry.
fn store_entries(reader: &mut impl Read, path: &Path) -> StorageResult<Option<u64>> {
    let count = read_u64(reader)?;
    if count == 0 {
        return Ok(None);
    }
    let io = |e: io::Error| StorageError::Io(format!("write {path:?}: {e}"));
    let file = std::fs::File::create_new(path).map_err(io)?;
    copy_entries(count, reader, file, io).map(Some)
}

/// Copy `count` entries and that number itself to `to`, `io` telling what of
/// it failed. Returns the bytes of their keys and values.
fn copy_entries(
    count: u64,
    reader: &mut impl Read,
    to: impl Write,
    io: impl Fn(io::Error) -> StorageError + Copy,
) -> StorageResult<u64> {
    let mut file = io::BufWriter::with_capacity(RECEIVE_BUFFER, to);
    file.write_all(&count.to_le_bytes()).map_err(io)?;
    // Bounded by what the disk took: no overflow.
    let mut bytes = 0u64;
    for _ in 0..count {
        for _field in ["key", "value"] {
            let len = read_u32(reader)?;
            file.write_all(&len.to_le_bytes()).map_err(io)?;
            let copied = io::copy(&mut reader.take(u64::from(len)), &mut file).map_err(io)?;
            if copied != u64::from(len) {
                return Err(malformed("truncated".into()));
            }
            bytes += copied;
        }
        file.write_all(&read_u64(reader)?.to_le_bytes())
            .map_err(io)?;
        let value_type = read_u8(reader)?;
        entry_type(value_type)?;
        file.write_all(&[value_type]).map_err(io)?;
    }
    file.flush().map_err(io)?;
    Ok(bytes)
}

fn entry_type(tag: u8) -> StorageResult<lsm_tree::ValueType> {
    lsm_tree::ValueType::try_from(tag).map_err(|_| malformed("an entry's value type".into()))
}

/// The entries [`store_entries`] stored, one in memory at a time. It ends at
/// the first that cannot be read, and says why in `failed`: whoever reads
/// them asks there before trusting what it read.
struct StoredEntries {
    file: io::BufReader<std::fs::File>,
    left: u64,
    failed: Option<StorageError>,
}

impl StoredEntries {
    fn open(path: &Path) -> StorageResult<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| StorageError::Io(format!("open {path:?}: {e}")))?;
        let mut file = io::BufReader::with_capacity(RECEIVE_BUFFER, file);
        Ok(Self {
            left: read_u64(&mut file)?,
            file,
            failed: None,
        })
    }

    fn read(&mut self) -> StorageResult<PinnedEntry> {
        Ok(PinnedEntry {
            key: read_bytes(&mut self.file)?.into(),
            value: read_bytes(&mut self.file)?.into(),
            seqno: read_u64(&mut self.file)?,
            value_type: entry_type(read_u8(&mut self.file)?)?,
        })
    }
}

impl Iterator for StoredEntries {
    type Item = PinnedEntry;

    fn next(&mut self) -> Option<PinnedEntry> {
        self.left = self.left.checked_sub(1)?;
        match self.read() {
            Ok(entry) => Some(entry),
            Err(e) => {
                self.left = 0;
                self.failed = Some(e);
                None
            }
        }
    }
}

/// Rebuild `tree` in its folder of the store `store` configures, as the
/// engine opens that tree, and return it open.
fn restore_tree(store: &StorageConfig, tree: ReceivedTree) -> StorageResult<lsm_tree::AnyTree> {
    let seqno =
        lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::default());
    let config = match &tree.name {
        TreeName::Partition(id) => store.to_tree_config(*id, seqno),
        // A columnar table's memtable contents land as row tables beside its
        // columnar ones; its projected scan reads both.
        TreeName::Table(..) => {
            let dir = tree.name.dir(store.data_dir());
            let config = lsm_tree::Config::new_with_generators(dir, seqno.clone(), seqno);
            match &store.fs {
                Some(fs) => config.with_shared_fs(std::sync::Arc::clone(fs)),
                None => config,
            }
        }
    };
    let mut entries = tree
        .entries
        .as_deref()
        .map(StoredEntries::open)
        .transpose()?;
    // Each tree is closed again at once: it needs no empty table files made
    // ahead of tables it never writes.
    let rebuilt = config
        .table_file_pool(0)
        .restore_pinned(&tree.layout, entries.iter_mut().flatten(), tree.tombstones)
        .map_err(|e| StorageError::Io(format!("rebuild {}: {e}", tree.name.encode())))?;
    // A tree given only part of its entries is no copy.
    if let Some(e) = entries.and_then(|entries| entries.failed) {
        return Err(e);
    }
    if let Some(path) = &tree.entries {
        std::fs::remove_file(path)
            .map_err(|e| StorageError::Io(format!("remove {path:?}: {e}")))?;
    }
    Ok(rebuilt)
}

/// The encoded size of `entries`.
fn entries_len(entries: impl Iterator<Item = PinnedEntry>) -> StorageResult<u64> {
    let mut len = 8u64;
    for entry in entries {
        check_u32(entry.key.len())?;
        check_u32(entry.value.len())?;
        len += 4 + entry.key.len() as u64 + 4 + entry.value.len() as u64 + 8 + 1;
    }
    Ok(len)
}

/// `entries` as the stream carries them, `len` bytes in all: one tree's
/// memtables at a time, which their flush threshold bounds.
fn encode_entries(entries: impl Iterator<Item = PinnedEntry>, len: u64) -> io::Result<Vec<u8>> {
    let len = usize::try_from(len).map_err(io::Error::other)?;
    let mut out = Vec::with_capacity(len);
    // The count goes first and is known last.
    out.extend_from_slice(&[0; 8]);
    let mut count = 0u64;
    for entry in entries {
        put_bytes(&mut out, &entry.key).map_err(io::Error::other)?;
        put_bytes(&mut out, &entry.value).map_err(io::Error::other)?;
        out.extend_from_slice(&entry.seqno.to_le_bytes());
        out.push(u8::from(entry.value_type));
        count += 1;
    }
    out[..8].copy_from_slice(&count.to_le_bytes());
    Ok(out)
}

/// The whole of a small file lying beside a pinned one.
fn read_whole(file: &PinnedFile, path: &Path) -> StorageResult<Vec<u8>> {
    std::fs::read(path).map_err(|e| {
        StorageError::Io(format!(
            "read the attestation of pinned file {}: {e}",
            file.id()
        ))
    })
}

/// Write a new file at `path` from `reader`: exactly `len` bytes, or all of
/// it when `len` is `None`. Not synced, as nothing of a received store is.
fn write_new(path: &Path, reader: &mut impl Read, len: Option<u64>) -> StorageResult<()> {
    let io = |e: io::Error| StorageError::Io(format!("write {path:?}: {e}"));
    let file = std::fs::File::create_new(path).map_err(io)?;
    let copied = copy_file(reader, file, len).map_err(io)?;
    if len.is_some_and(|len| copied != len) {
        return Err(malformed(format!("{path:?} is truncated")));
    }
    Ok(())
}

/// Copy `len` bytes of `reader` to `to`, or all there are when `len` is
/// `None`. Returns how many there were.
fn copy_file(reader: &mut impl Read, to: impl Write, len: Option<u64>) -> io::Result<u64> {
    // No more than a small file fills.
    let room = len.and_then(|len| usize::try_from(len).ok());
    let room = room.map_or(RECEIVE_BUFFER, |len| len.min(RECEIVE_BUFFER));
    let mut to = io::BufWriter::with_capacity(room, to);
    let copied = match len {
        Some(len) => io::copy(&mut reader.take(len), &mut to)?,
        None => io::copy(reader, &mut to)?,
    };
    to.flush()?;
    Ok(copied)
}

/// Remove `dir` and everything under it; a failure only leaves it behind.
fn remove_quietly(dir: &Path) {
    if let Err(e) = std::fs::remove_dir_all(dir)
        && e.kind() != io::ErrorKind::NotFound
    {
        tracing::warn!(?dir, %e, "could not remove a received store");
    }
}

fn malformed(what: String) -> StorageError {
    StorageError::Serialization(format!("store transfer: {what}"))
}

fn read_error(e: io::Error) -> StorageError {
    if e.kind() == io::ErrorKind::UnexpectedEof {
        malformed("truncated".into())
    } else {
        StorageError::Io(format!("read a store transfer: {e}"))
    }
}

fn check_u32(n: usize) -> StorageResult<u32> {
    u32::try_from(n).map_err(|_| malformed(format!("a field of {n} bytes exceeds u32")))
}

fn put_u16(out: &mut Vec<u8>, n: usize) -> StorageResult<()> {
    let n = u16::try_from(n).map_err(|_| malformed(format!("a name of {n} bytes")))?;
    out.extend_from_slice(&n.to_le_bytes());
    Ok(())
}

fn put_u32(out: &mut Vec<u8>, n: usize) -> StorageResult<()> {
    out.extend_from_slice(&check_u32(n)?.to_le_bytes());
    Ok(())
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) -> StorageResult<()> {
    put_u32(out, bytes.len())?;
    out.extend_from_slice(bytes);
    Ok(())
}

fn read_u8(reader: &mut impl Read) -> StorageResult<u8> {
    let mut buf = [0u8; 1];
    reader.read_exact(&mut buf).map_err(read_error)?;
    Ok(buf[0])
}

fn read_u32(reader: &mut impl Read) -> StorageResult<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).map_err(read_error)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(reader: &mut impl Read) -> StorageResult<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).map_err(read_error)?;
    Ok(u64::from_le_bytes(buf))
}

/// A length-prefixed byte string. The buffer grows with the bytes actually
/// read rather than trusting the length up front: a corrupt length ends in a
/// truncation error, not a huge allocation.
fn read_sized(reader: &mut impl Read, len: u64) -> StorageResult<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(len)
        .read_to_end(&mut bytes)
        .map_err(read_error)?;
    if bytes.len() as u64 != len {
        return Err(malformed("truncated".into()));
    }
    Ok(bytes)
}

fn read_bytes(reader: &mut impl Read) -> StorageResult<Vec<u8>> {
    let len = read_u32(reader)?;
    read_sized(reader, u64::from(len))
}

fn read_short(reader: &mut impl Read) -> StorageResult<Vec<u8>> {
    let mut buf = [0u8; 2];
    reader.read_exact(&mut buf).map_err(read_error)?;
    read_sized(reader, u64::from(u16::from_le_bytes(buf)))
}

/// Hands `inner`'s bytes through, folding each into the stream checksum.
struct HashingReader<'a, R> {
    inner: &'a mut R,
    hasher: Xxh3,
}

impl<R: Read> Read for HashingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

//! Storage engine error types.

/// Errors from the storage engine layer.
#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    /// Underlying storage error.
    ///
    /// Converted from [`lsm_tree::Error`] by the hand-written `From` below
    /// rather than a derive, so the engine's own retention refusal is lifted
    /// into [`StorageError::SnapshotOutsideRetention`] instead of arriving as
    /// an opaque engine error.
    #[error("storage engine error: {0}")]
    Engine(lsm_tree::Error),

    /// Partition not found.
    #[error("partition not found: {name}")]
    PartitionNotFound { name: String },

    /// Invalid configuration.
    #[error("invalid storage config: {0}")]
    InvalidConfig(String),

    /// Serialization/deserialization error.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Transaction conflict (OCC retry needed).
    #[error("transaction conflict, retry")]
    Conflict,

    /// I/O error (file read/write, directory operations).
    #[error("I/O error: {0}")]
    Io(String),

    /// A checkpoint or capture target already exists, possibly claimed by a
    /// concurrent call; nothing was written into it.
    #[error("target {path} already exists; refusing to overwrite")]
    TargetExists { path: String },

    /// CRC32 checksum mismatch — data corruption detected.
    #[error("checksum mismatch in {context}: expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch {
        expected: u32,
        actual: u32,
        context: String,
    },

    /// The write does not fit the named endpoint's owned footprint: what its
    /// files hold, what admitted writes and unflushed memtables have been
    /// promised, and the write itself would pass `hard_limit_bytes`. Refused
    /// before anything of it was written; retryable once reclamation, a
    /// cascade or the operator makes room.
    #[error(
        "endpoint {endpoint_id:?} capacity exhausted (used={used_bytes}, \
         hard_limit={hard_limit_bytes}); writes are refused until reclamation, \
         cascade eviction or operator cleanup makes room"
    )]
    CapacityExhausted {
        endpoint_id: String,
        used_bytes: u64,
        hard_limit_bytes: u64,
    },

    /// A snapshot read below the MVCC retention horizon. History at that seqno
    /// may already be collected, so the read is refused instead of answering
    /// from whatever survived. Raise `retention_window_secs` or read at or
    /// above the horizon.
    ///
    /// Raised by this engine's own policy guard (the configured time-travel
    /// window, see `StorageEngine::set_retention_window`) and, as a backstop,
    /// lifted from the tree's `SnapshotBelowRetention` when the physical
    /// history was pruned past the requested seqno, which a `clear`, the
    /// tables a range tombstone spans being dropped, or a filtering
    /// compaction can do independently of the window.
    #[error(
        "snapshot {snapshot} is below the MVCC retention horizon {watermark}: \
         history that old may already be collected"
    )]
    SnapshotOutsideRetention { snapshot: u64, watermark: u64 },

    /// The journal no longer holds entries a tree does not record as its own:
    /// the tree may have lost them, and replaying the rest would leave an
    /// acknowledged write out. A journal segment, a tree or a tree's coverage
    /// record is gone, or a release that did not record what every tree holds
    /// removed the entries. The journal's files and the store's marker are
    /// left as they were.
    #[error(
        "the journal at {path} no longer holds entries {from} to {to} (the last one not \
         included), and the tree {tree} does not record having taken them: refusing to open over \
         a write that may be lost. The journal is unchanged. Keep this directory as it is, and \
         restore into an empty one from a source known to hold every write: a backup of the whole \
         store, or another member of its group"
    )]
    CoverageUnprovable {
        /// The journal's directory.
        path: String,
        /// The tree that cannot account for the missing entries.
        tree: String,
        /// The first missing entry.
        from: u64,
        /// One past the last missing entry.
        to: u64,
    },

    /// A tree or a table lost part of what it held, or of what it records of
    /// it, and neither a checkpoint nor the store's journal proves its state:
    /// what it would answer could leave acknowledged writes out. The damaged
    /// tree, the report of its damage and the journal are kept, so every later
    /// open refuses too until a source that proves the state is there.
    #[error(
        "{tree} of the store at {path} is damaged and cannot be rebuilt: {reason}. Refusing to \
         open over writes that may be lost. Keep this directory as it is; restore the store from \
         a backup into an empty directory"
    )]
    TreeUnrecoverable {
        /// The store's data directory.
        path: String,
        /// The damaged tree or table.
        tree: String,
        /// Why nothing at hand rebuilds it.
        reason: crate::engine::rebuild::RebuildRefusal,
    },

    /// A tree or a table was rebuilt, and reading the result back found damage
    /// in it: it is not put in use. The rebuild stays owed and what it was made
    /// from stays as it was, so the next open runs it again.
    #[error(
        "{tree} of the store at {path} was rebuilt, but does not read back whole: {damage}. The \
         rebuild is still owed and is run again by the next open; check the device the store is \
         on first"
    )]
    RebuildDamaged {
        /// The store's data directory.
        path: String,
        /// The rebuilt tree or table.
        tree: String,
        /// The first damage found in it.
        damage: String,
    },

    /// A tree lost part of what it held and is owed a rebuild that this open
    /// does not run. Nothing is answered from it.
    #[error(
        "a tree of the store at {path} is damaged and is owed a rebuild, which opening the \
         store as a database runs, or refuses, saying why; nothing is read from it before that"
    )]
    RebuildOwed {
        /// The store's data directory.
        path: String,
    },

    /// The store keeps a replicated group's history, and was opened with a
    /// journal of its own, as a store outside any group is: it would write
    /// outside the group's log. It opens only as a member of its group, in a
    /// build with the replication capability.
    #[error(
        "the store at {path} is a member of a replicated group ({evidence}); open it as a \
         member of its group, in a build with replication"
    )]
    GroupMemberStore {
        /// The store's data directory.
        path: String,
        /// What shows the store keeps a group's history.
        evidence: &'static str,
    },

    /// A copy of a partition stands behind this node's Raft applies, or
    /// behind what the partition itself holds past them: installing it would
    /// lose the entries in between, which this node will not apply to the
    /// partition again. A peer further along, or the same one a moment later,
    /// serves a usable copy.
    #[error(
        "the copy of {partition} holds the Raft log up to {source_next}, behind this \
         node's {local_next}"
    )]
    PositionBehind {
        partition: String,
        source_next: u64,
        local_next: u64,
    },

    /// The stored field dictionary is not one consistent set of bindings, or
    /// a registration could not be applied: stored data cannot be interpreted
    /// safely, so nothing is served from it.
    #[error("field dictionary: {0}")]
    FieldDictionary(#[from] coordinode_core::graph::intern::DictionaryError),

    /// A unit's DERIVED index work cannot be derived as it was sealed: its
    /// interpretation is unsupported or its inputs are missing or corrupt.
    /// Nothing of the unit is applied; the index is not guessed at.
    #[error("index derivation: {0}")]
    IndexDerivation(#[from] coordinode_core::index::derive::DeriveError),

    /// A unit frame that cannot be written or read: it exceeds a frame
    /// bound, or its bytes are not a frame this build accepts.
    #[error("unit frame: {0}")]
    Frame(#[from] coordinode_core::txn::frame::FrameError),

    /// A log reader's position is below what the oplog still holds: the
    /// entries from `requested` up to `first_retained` were purged, and a
    /// reader resuming there cannot be given them. Never answered by reading
    /// on from `first_retained`, which would hide the gap.
    #[error(
        "retention lost: oplog position {requested} was purged; the log now starts at {first_retained}"
    )]
    RetentionLost {
        /// The next index the reader asked for.
        requested: u64,
        /// The first index the oplog still holds.
        first_retained: u64,
    },

    /// The filesystem under a durable endpoint has less free space than the
    /// reserve, so writes are refused before any reaches the disk; reads go
    /// on. Writes are admitted again once space is freed.
    #[error(
        "no space: {available_bytes} bytes free under {path}, below the {min_free_bytes}-byte \
         reserve; writes are refused until space is freed, reads continue"
    )]
    OutOfSpace {
        /// The endpoint path with the least free space.
        path: String,
        /// Free bytes there at the last reading.
        available_bytes: u64,
        /// The reserve writes need.
        min_free_bytes: u64,
    },

    /// The data directory was written in an engine format this release
    /// cannot open. Opening it changes nothing.
    #[error(
        "data directory {path} is in engine format {found}; this release opens only engine \
         format {runs}"
    )]
    UnsupportedFormat {
        /// The directory refused.
        path: String,
        /// The engine format its marker names.
        found: u32,
        /// The engine format this release runs.
        runs: u32,
    },

    /// A tree's history holds a row written as cells where only whole
    /// values can be carried: a tree that keeps no cells, or a step that
    /// reads or rewrites one value per version. Nothing was written for it.
    #[error("a row written as cells cannot be carried here: {0}")]
    RowAsCells(&'static str),

    /// The data directory keeps a tree outside the system set and the
    /// namespace sets: it was written before trees had sets, a layout this
    /// release does not open. Opening it changes nothing.
    #[error(
        "data directory {path} keeps the tree {tree} at its top level; this release opens only \
         stores whose trees lie in the system set and the namespace sets"
    )]
    UnsupportedLayout {
        /// The endpoint directory refused.
        path: String,
        /// The tree directory found at its top level.
        tree: String,
    },

    /// The store, its retained log or an image of it holds a row in the
    /// layout of temporal nodes that releases before 0.14 wrote, which this
    /// release neither reads nor converts. Refusing it changes nothing.
    #[error(
        "{path} holds {row} in {place}; this release reads temporal nodes only from their \
         timeline and does not convert the earlier layout, so the store stays with the release \
         that reads it"
    )]
    PreTimelineLayout {
        /// The directory or image refused.
        path: String,
        /// Where the row was found: a tree of a namespace, a log entry.
        place: String,
        /// What the row is.
        row: coordinode_core::graph::node_history::PreTimelineRow,
    },

    /// The store or its retained log declares an `IMPLIES` that is not
    /// recorded under the label it implies, as a release keeping no such records wrote it.
    /// This release judges a change of a label by those records and derives
    /// none for a store written without them. Refusing it changes nothing.
    #[error(
        "{path} declares :{label} IMPLIES :{implied} in {place} without recording it under \
         :{implied}; this release judges changes of :{implied} by that record and does not \
         derive it, so the store stays with the release that wrote it: export a logical \
         backup there and restore it here"
    )]
    ImplicationUnrecorded {
        /// The directory refused.
        path: String,
        /// Where the definition was found: a schema tree, a log entry.
        place: String,
        /// The type declaring the implication.
        label: String,
        /// The label it implies.
        implied: String,
    },

    /// The directory that would keep the store's catalog is empty while
    /// another endpoint of the same configuration keeps one: the endpoints
    /// were reordered, or the one that kept it was declared volatile or gave
    /// way to a new one. No new store is made beside it, and nothing is
    /// changed.
    #[error(
        "{path} is empty, but {found}, another endpoint of this configuration, holds {holds} of a \
         store: no new store is made beside it. {remedy}"
    )]
    PrimaryMoved {
        /// The empty directory of the configuration's primary endpoint.
        path: String,
        /// The endpoint directory that keeps a store.
        found: String,
        /// What was found there.
        holds: &'static str,
        /// How the store there is opened again.
        remedy: &'static str,
    },

    /// A restore into the data directory began and has not finished: the
    /// image there may be partial, so nothing opens it but the restore of
    /// the same image, run again. Opening it changes nothing.
    #[error(
        "data directory {path} holds an unfinished restore of image {image:#018x}; run that \
         restore again to finish it"
    )]
    RestoreIncomplete {
        /// The directory refused.
        path: String,
        /// The checksum of the image being restored.
        image: u64,
    },

    /// A fixed-cut handoff could not qualify its view or join in time: a
    /// commit below the cut is still in flight, or not yet durable. Nothing
    /// is handed off; the caller may try again.
    #[error("the cut is not ready: {reason}")]
    CutNotReady {
        /// What the cut is waiting for.
        reason: String,
    },

    /// The store's catalog and the `STORAGE COLUMNAR` table trees it holds
    /// disagree, so no copy of it is consistent: a table the catalog declares
    /// has no tree, or a tree has no table in the catalog (the process ended
    /// between a drop's commit and the removal of its tree, or before a
    /// creation committed). Nothing is taken; the table is dropped or created
    /// again, and the copy then taken.
    #[error(
        "the catalog and the table trees of {namespace} disagree: declared without a tree \
         {declared_only:?}, a tree without a declaration {trees_only:?}"
    )]
    CatalogMismatch {
        /// The namespace whose catalog and trees disagree.
        namespace: coordinode_core::namespace::NamespaceId,
        /// Tables the catalog declares that have no tree.
        declared_only: Vec<String>,
        /// Trees whose table the catalog does not declare.
        trees_only: Vec<String>,
    },

    /// A `STORAGE COLUMNAR` table the caller's view declares has no tree: it
    /// was removed by other means than the table's drop, or the table was
    /// dropped since the view was taken. Its rows are neither read as none
    /// nor written to a new tree, which would hold none of the earlier ones.
    #[error(
        "table {table} has no tree: its rows cannot be read or written; run the statement again \
         if the table was dropped meanwhile, else open the store again, which restores the table \
         or refuses the store"
    )]
    TableTreeMissing {
        /// The table.
        table: String,
    },

    /// The store keeps a `STORAGE COLUMNAR` table in a tree whose name does
    /// not say which declaration of the table it is of, and has none that
    /// does. Whether the rows are the declared table's or an earlier one's is
    /// not told, so they are not served.
    /// Refusing it changes nothing.
    #[error(
        "{path} lacks {tree}, the tree of table {table} of {namespace}, and nothing it holds gives \
         the rows back; a tree under the bare name of the table is there, but nothing tells which \
         declaration of the table its rows are of, so they are not served in its place. The store \
         is unchanged. Keep this directory as it is, and restore into an empty one from a source \
         known to hold the table's rows; a logical backup does not hold them"
    )]
    TableTreeUndeclared {
        /// The data directory refused.
        path: String,
        /// The namespace of the table.
        namespace: coordinode_core::namespace::NamespaceId,
        /// The table.
        table: String,
        /// The tree the declared table has.
        tree: String,
    },

    /// A `STORAGE COLUMNAR` table was dropped and created again under its
    /// name after the transaction writing a row to it read its definition:
    /// the row belongs to the table that was dropped, and is refused before
    /// it is written. The transaction is run again, against the new table.
    #[error("table {table} was created again since this transaction read it: run it again")]
    TableCreatedSinceRead {
        /// The table.
        table: String,
    },

    /// The set of trees stayed held by operations for longer than a capture
    /// or a repair waits for it alone. Nothing was done; it is tried again.
    #[error("the set of trees is busy: {operation} waited {waited_ms} ms")]
    TreeSetBusy {
        /// What waited: a checkpoint or a repair.
        operation: &'static str,
        /// How long it waited.
        waited_ms: u64,
    },

    /// The cut's view is not held by this store: the store it was taken of
    /// was closed since, or a tree of its scope was replaced. The view is
    /// gone; a new cut is taken.
    #[error("the view of the cut below {bound} is no longer held; take a new cut")]
    CutLost {
        /// The cut's exclusive bound.
        bound: u64,
    },

    /// A cut cannot hand over what was asked: a scope it does not recover,
    /// or an effect inside its scope it cannot carry. Nothing is handed over
    /// and the continuation stays where it was.
    #[error("the cut cannot hand this over: {reason}")]
    CutUnsupported {
        /// What is not supported.
        reason: String,
    },

    /// The change feed cannot read an entry of the journal: a data change
    /// recorded without the unit context that says what it means. Nothing
    /// is handed over and the reader stays where it was.
    #[error("the change feed cannot read this: {reason}")]
    ChangeFeedUnsupported {
        /// What is not supported.
        reason: String,
    },

    /// A change cursor this store cannot continue from: malformed, of
    /// another history, or of another interpretation.
    #[error(transparent)]
    ChangeCursor(#[from] crate::engine::change_feed::CursorError),

    /// No cut of the store can be shown complete for a whole-store capture;
    /// nothing is captured.
    #[error("the store cannot be captured: {reason}")]
    CaptureRefused {
        /// Why no cut qualifies.
        reason: String,
    },

    /// Another open engine or a restore holds the data directory.
    #[error("data directory {path} is in use by another open store or a restore")]
    StoreInUse {
        /// The directory held.
        path: String,
    },

    /// A restore was refused its target, which was left as it was: a
    /// directory already holding a store, or an unfinished restore of
    /// another image.
    #[error("cannot restore into {path}: {reason}")]
    RestoreTarget {
        /// The directory refused.
        path: String,
        /// What it holds.
        reason: String,
    },

    /// A catalog record (an index definition, an index build) does not
    /// decode in this build. Nothing is served without it: skipping it would
    /// serve the database without that index and the uniqueness it enforces.
    #[error(
        "the {kind} record {key} does not decode in this build ({detail}); the data \
         directory was written by another build or is damaged, and is not opened"
    )]
    UnreadableCatalog {
        /// What the record is.
        kind: &'static str,
        /// The record's key, printable ([`printable_key`]).
        key: String,
        /// Why it does not decode.
        detail: String,
    },

    /// The index partition's record of which local installation holds each
    /// generation is missing, contradictory or malformed, or entries sit
    /// under an installation it does not name. Nothing in the affected range
    /// is read or written: its keys could belong to another generation.
    #[error("index installation catalog: {0}")]
    InstallationCatalog(String),

    /// The query reading or writing through the engine spent its budget:
    /// memory, deadline or cancellation. Nothing past the refusal was done.
    #[error(transparent)]
    Budget(#[from] coordinode_core::budget::BudgetStop),

    /// Values an index cannot hold: an entry key longer than a key may be,
    /// or lists making too many entries. Nothing of the write was staged.
    #[error(transparent)]
    IndexEntry(#[from] coordinode_core::index::derive::EntryError),

    /// A write keyed by its commit timestamp, staged by a transaction that
    /// commits at none: one writing straight to the engine has no commit to
    /// name it. Nothing was written.
    #[error("a write keyed by its commit needs a transaction that commits at a timestamp")]
    NoCommitTimestamp,

    /// A live record of `partition` whose original commit timestamp is not
    /// known, so its revision cannot be named: it came from a store that did
    /// not keep it. Its value still reads; a write conditioned on its
    /// revision is refused, nothing written, until a write replaces it.
    #[error(
        "the revision of a record of the {partition} partition is not known; \
         its value reads, but a write cannot be conditioned on its revision"
    )]
    RevisionUnavailable { partition: &'static str },

    /// A directory of this engine format whose records were written by a
    /// build that kept no record revisions. Nothing in it was read or
    /// changed; a store of the release before this one is brought here by
    /// the offline migration, any other is not opened.
    #[error(
        "{path} holds records written without their revisions by a build this one does not open"
    )]
    RevisionsMissing { path: String },

    /// The store holds history but no binding of the domain it belongs to:
    /// the binding was lost or removed, and founding a new domain now would
    /// claim that history for another. Refused; the binding is recovered
    /// from qualified recovery material, never minted.
    #[error(
        "the store holds history but its deployment binding is missing; \
         restore the binding from a backup of this store rather than founding a new one"
    )]
    HistoryDomainMissing,

    /// The log stopped at its first failed write, flush or sync, for
    /// instance on a full disk. What reached the medium after that point is
    /// unknown, so nothing more is appended or acknowledged after it: a later
    /// write landing past a lost one would leave a hole under entries already
    /// acknowledged. Reopening the store recovers the log to what is durable.
    #[error("the log stopped at a failed write ({cause}); reopen the store to recover")]
    LogStopped {
        /// The failure the log stopped at.
        cause: String,
    },

    /// The store's deployment record and the deployment it was enrolled in
    /// disagree: which domain its history and operations belong to has no
    /// single answer. Refused, never settled by preferring one record.
    #[error(
        "the store records deployment {recorded} but was enrolled in deployment {enrolled}: \
         its domain is ambiguous"
    )]
    DeploymentConflict {
        /// The deployment the store's own record names.
        recorded: coordinode_core::group::DeploymentId,
        /// The deployment the store was enrolled in.
        enrolled: coordinode_core::group::DeploymentId,
    },

    /// The deployment's records the open reads first (the routes of every
    /// other tree, the closure ledger, the member's own records) cannot be
    /// shown to hold the store's state, and nothing at hand rebuilds them.
    /// Nothing was read from them as an answer and nothing was initialised;
    /// the store, its checkpoints and its journal are left as they are.
    #[error("the deployment's records cannot be qualified for the open: {0}")]
    DeploymentRecoveryRefused(crate::engine::rebuild::RebuildRefusal),

    /// A commit ceiling read from the stored closure records was selected
    /// from a ledger a rebuild of the deployment's records replaced while it was read: what it
    /// read may belong to neither ledger. Nothing is answered; a new lookup
    /// answers from the ledger in place, or is refused while a rebuild is
    /// owed.
    #[error("the closure ledger was replaced while a commit ceiling was read from it")]
    ClosureLedgerReplaced,

    /// The catalog holds no live namespace of this id: none was created
    /// under it, or it was dropped.
    #[error("{namespace} is not a live namespace of this store")]
    UnknownNamespace {
        /// The namespace named.
        namespace: crate::engine::scope::NamespaceId,
    },

    /// A change of the mutable catalog decided at a timestamp at or below
    /// the last accepted change's: refused, writing nothing.
    #[error("catalog change at {commit_ts} is not above the last accepted one at {last}")]
    CatalogBehind {
        /// The refused change's commit timestamp.
        commit_ts: u64,
        /// The last accepted change's commit timestamp.
        last: u64,
    },

    /// No live namespace has this name.
    #[error("no live namespace is named {name:?}")]
    NoSuchNamespace {
        /// The name asked for.
        name: String,
    },

    /// A store holds no live namespace and none is created for it: its
    /// namespaces were dropped, and its own is not created again behind the
    /// catalog's back, or it is a member whose group's catalog has not
    /// reached it yet.
    #[error(
        "the store at {path} holds no live namespace: its namespaces were dropped, or, on a \
         member, its group's catalog has not reached it yet; none is created for it here"
    )]
    NoNamespace {
        /// The store's data directory.
        path: String,
    },

    /// A store opened as a store of one namespace holds several: which one a
    /// reader or writer means has to be named.
    #[error("the store at {path} holds several namespaces ({names:?}); name the one to open")]
    SeveralNamespaces {
        /// The store's data directory.
        path: String,
        /// The live namespaces' names.
        names: Vec<String>,
    },

    /// A namespace creation was refused: the name is taken by a live
    /// namespace, or it is not one a namespace may have.
    #[error("namespace {name:?} was not created: {reason}")]
    NamespaceRefused {
        /// The name asked for.
        name: String,
        /// Why.
        reason: String,
    },

    /// A unit writes a namespace's data before naming any namespace. Nothing
    /// of the unit is applied.
    #[error(transparent)]
    Unscoped(#[from] coordinode_core::txn::proposal::Unscoped),

    /// The unit's principal lacked a right at the unit's place in the log:
    /// it was applied as a refusal and changed nothing.
    #[error("access refused: {0}")]
    AccessRefused(coordinode_core::access::AccessRefusal),
}

/// `key` as text for a message: printable ASCII as it is, every other byte
/// escaped.
pub fn printable_key(key: &[u8]) -> String {
    key.escape_ascii().to_string()
}

impl From<lsm_tree::Error> for StorageError {
    fn from(err: lsm_tree::Error) -> Self {
        match err {
            // The tree refuses a snapshot whose version history it no longer
            // holds. That is the same condition our policy guard raises, so it
            // carries the same typed error the whole stack already maps to
            // OUT_OF_RANGE / OUTSIDE_RETENTION, not an opaque engine failure.
            // A snapshot is servable iff it is strictly above `oldest_retained`,
            // so the first readable seqno — our `watermark` — is one past it.
            lsm_tree::Error::SnapshotBelowRetention {
                requested,
                oldest_retained,
            } => {
                // `oldest_retained` is a retained version's install seqno, and
                // an install takes its seqno from the generator: HLC
                // microseconds or a counter, both far below the top of the
                // range. `SeqNo::MAX` is the read-latest sentinel a caller
                // passes to a read, never a value a version is installed at,
                // so the increment cannot overflow.
                debug_assert!(
                    oldest_retained < u64::MAX,
                    "retained version installed at the read-latest sentinel"
                );
                Self::SnapshotOutsideRetention {
                    snapshot: requested,
                    // A snapshot is servable strictly above the oldest retained
                    // version, so the first readable seqno is one past it.
                    watermark: oldest_retained + 1,
                }
            }
            other => Self::Engine(other),
        }
    }
}

impl StorageError {
    /// Whether this is a refusal for room under a hard limit: either the
    /// typed refusal or a file's growth refused inside the engine. A retry
    /// once room comes back can succeed; nothing else in the error changed.
    #[must_use]
    pub fn is_out_of_room(&self) -> bool {
        match self {
            Self::CapacityExhausted { .. } => true,
            Self::Engine(lsm_tree::Error::Io(e)) => {
                e.kind() == lsm_tree::io::ErrorKind::StorageFull
            }
            _ => false,
        }
    }

    /// Whether this is damage to bytes a tree stored (a block that fails its
    /// checksum or does not decode), as opposed to the environment, the
    /// configuration or a missing capability: the reading tree needs a
    /// rebuild, and nothing a retry or another call could change.
    #[must_use]
    pub fn is_data_damage(&self) -> bool {
        use lsm_tree::Error;
        matches!(
            self,
            Self::Engine(
                Error::ChecksumMismatch { .. }
                    | Error::HeaderCrcMismatch { .. }
                    | Error::Decompress(_)
                    | Error::DecompressedSizeTooLarge { .. }
                    | Error::InvalidHeader(_)
                    | Error::InvalidTag(_)
                    | Error::InvalidTrailer
                    | Error::RangeTombstoneDecode { .. }
                    | Error::PageEccUnrecoverable { .. }
                    | Error::Excised { .. }
            )
        )
    }
}

/// Result type alias for storage operations.
pub type StorageResult<T> = Result<T, StorageError>;

impl From<coordinode_core::index::derive::FanOut> for StorageError {
    fn from(e: coordinode_core::index::derive::FanOut) -> Self {
        Self::IndexEntry(e.into())
    }
}
